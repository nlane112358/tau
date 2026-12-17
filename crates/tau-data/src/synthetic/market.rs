use super::{Expiry, MarketConfig, PricingSlice, rng::Rng};
use tau::{domain::MarketSnapshot, engine::DataFeed, error::TauError, vol::OptionKind};

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Contract {
    /// Unique within a path; combine with path ID in training datasets.
    pub id: u64,
    pub listed_step: u32,
    pub expiry_step: u32,
    pub expiry_ts_ns: i64,
    pub strike: f64,
    pub kind: OptionKind,
    pub multiplier: u32,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Quote {
    pub contract: Contract,
    pub bid: f64,
    pub ask: f64,
    pub bid_size: u32,
    pub ask_size: u32,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Settlement {
    pub contract: Contract,
    /// Cash payoff in index points; multiply by contract multiplier and quantity.
    pub payoff: f64,
}

/// Observable information only. Quotes are not emitted on/after expiration.
#[derive(Debug, Clone, PartialEq)]
pub struct MarketFrame {
    pub path_id: u64,
    pub step: u32,
    pub ts_ns: i64,
    pub spot: f64,
    pub rate: f64,
    pub dividend_yield: f64,
    pub quotes: Vec<Quote>,
    pub settlements: Vec<Settlement>,
}

/// Simulator-only information. Never pass this to a trading policy by default.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LatentState {
    pub path_id: u64,
    pub step: u32,
    pub variance: f64,
    pub physical_regime: usize,
    pub jump_count: u32,
    pub stress_shock: bool,
}

#[derive(Debug)]
struct Series {
    expiry: Expiry,
    contracts: Vec<(Contract, Contract)>,
}

/// Streaming market path. Memory is proportional to active contracts, not history.
pub struct MarketPath {
    config: MarketConfig,
    rng: Rng,
    path_id: u64,
    next_step: u32,
    spot: f64,
    raw_variance: f64,
    regime: usize,
    next_shock: usize,
    next_listing: usize,
    next_contract: u64,
    active: Vec<Series>,
    truth: Option<LatentState>,
    failed: bool,
}

impl MarketPath {
    pub fn new(config: MarketConfig, seed: u64, path_id: u64) -> Result<Self, TauError> {
        config.validate()?;
        Ok(Self {
            spot: config.initial_spot,
            raw_variance: config.initial_variance,
            config,
            rng: Rng::new(seed, path_id),
            path_id,
            next_step: 0,
            regime: 0,
            next_shock: 0,
            next_listing: 0,
            next_contract: 1,
            active: Vec::new(),
            truth: None,
            failed: false,
        })
    }

    pub fn last_truth(&self) -> Option<LatentState> {
        self.truth
    }

    fn evolve(&mut self, step: u32) -> Result<LatentState, TauError> {
        let mut jump_count = 0;
        let mut stress_shock = false;
        if step > 0 {
            if self
                .config
                .regimes
                .get(self.regime)
                .is_some_and(|r| r.start_step == step)
            {
                self.regime += 1;
            }
            let p = if self.regime == 0 {
                self.config.physical
            } else {
                self.config.regimes[self.regime - 1].model
            };
            let dt = self.config.dt_years();
            let v = self.raw_variance.max(0.0);
            let (zs, independent) = self.rng.normal_pair();
            let zv =
                p.correlation * zs + (1.0 - p.correlation.powi(2)).max(0.0).sqrt() * independent;
            jump_count = self.rng.poisson(p.jump_intensity * dt);
            let mut log_return = (p.drift - 0.5 * v - p.jump_intensity * p.jump_log_size.exp_m1())
                * dt
                + (v * dt).sqrt() * zs
                + f64::from(jump_count) * p.jump_log_size;
            // Full truncation Euler: use positive variance in coefficients, retain raw state.
            self.raw_variance += p.mean_reversion * (p.long_run_variance - v) * dt
                + p.vol_of_vol * (v * dt).sqrt() * zv;
            if let Some(shock) = self
                .config
                .shocks
                .get(self.next_shock)
                .filter(|s| s.step == step)
            {
                log_return += shock.log_return;
                self.raw_variance += shock.variance_add;
                self.next_shock += 1;
                stress_shock = true;
            }
            self.spot *= log_return.exp();
        }
        if !self.spot.is_finite() || self.spot <= 0.0 || !self.raw_variance.is_finite() {
            return Err(TauError::InvalidMarketData(
                "simulation became nonfinite".into(),
            ));
        }
        Ok(LatentState {
            path_id: self.path_id,
            step,
            variance: self.raw_variance.max(0.0),
            physical_regime: self.regime,
            jump_count,
            stress_shock,
        })
    }

    fn list_contracts(&mut self, step: u32) -> Result<(), TauError> {
        while let Some(&expiry) = self.config.expiries.get(self.next_listing) {
            if expiry.listed_step != step {
                break;
            }
            let center = (self.spot / self.config.strike_spacing).round().max(1.0);
            if !center.is_finite() || center > 1e12 {
                return Err(TauError::InvalidMarketData(
                    "strike grid out of range".into(),
                ));
            }
            let radius = i64::from(self.config.strikes_each_side);
            let center = center as i64;
            let mut contracts = Vec::new();
            for index in (center - radius).max(1)..=center + radius {
                let strike = index as f64 * self.config.strike_spacing;
                let call = Contract {
                    id: self.next_contract,
                    listed_step: step,
                    expiry_step: expiry.expiry_step,
                    expiry_ts_ns: self.config.timestamp(expiry.expiry_step),
                    strike,
                    kind: OptionKind::Call,
                    multiplier: self.config.contract_multiplier,
                };
                let put = Contract {
                    id: self.next_contract + 1,
                    kind: OptionKind::Put,
                    ..call
                };
                self.next_contract += 2;
                contracts.push((call, put));
            }
            self.active.push(Series { expiry, contracts });
            self.next_listing += 1;
        }
        Ok(())
    }

    fn quote(&self, contract: Contract, price: f64, variance: f64) -> Result<Quote, TauError> {
        let l = self.config.liquidity;
        let factor = 1.0
            + l.volatility_loading * variance.sqrt()
            + l.moneyness_loading * (contract.strike.ln() - self.spot.ln()).abs();
        let half = (l.relative_half_spread * price * factor).max(l.tick * 0.5);
        let bid = ((price - half).max(0.0) / l.tick).floor() * l.tick;
        let ask = (((price + half) / l.tick).ceil() * l.tick).max(bid + l.tick);
        let size = (f64::from(l.base_size) / factor).floor().max(1.0) as u32;
        if !bid.is_finite() || !ask.is_finite() || ask <= bid {
            return Err(TauError::InvalidMarketData(
                "invalid synthetic quote".into(),
            ));
        }
        Ok(Quote {
            contract,
            bid,
            ask,
            bid_size: size,
            ask_size: size,
        })
    }

    fn frame(&mut self, step: u32) -> Result<MarketFrame, TauError> {
        let truth = self.evolve(step)?;
        self.list_contracts(step)?;
        let mut quotes = Vec::new();
        let mut settlements = Vec::new();
        for series in &self.active {
            if series.expiry.expiry_step == step {
                for &(call, put) in &series.contracts {
                    settlements.push(Settlement {
                        contract: call,
                        payoff: (self.spot - call.strike).max(0.0),
                    });
                    settlements.push(Settlement {
                        contract: put,
                        payoff: (put.strike - self.spot).max(0.0),
                    });
                }
            } else {
                let maturity = f64::from(series.expiry.expiry_step - step) * self.config.dt_years();
                let slice =
                    PricingSlice::new(self.spot, truth.variance, maturity, self.config.pricing)?;
                for &(call, put) in &series.contracts {
                    let prices = slice.prices(call.strike)?;
                    quotes.push(self.quote(call, prices.call, truth.variance)?);
                    quotes.push(self.quote(put, prices.put, truth.variance)?);
                }
            }
        }
        self.active.retain(|s| s.expiry.expiry_step > step);
        self.truth = Some(truth);
        Ok(MarketFrame {
            path_id: self.path_id,
            step,
            ts_ns: self.config.timestamp(step),
            spot: self.spot,
            rate: self.config.pricing.rate,
            dividend_yield: self.config.pricing.dividend_yield,
            quotes,
            settlements,
        })
    }

    /// Emits one causal snapshot. After an error, the path is fused.
    pub fn next_frame(&mut self) -> Result<Option<MarketFrame>, TauError> {
        if self.failed || self.next_step > self.config.steps {
            return Ok(None);
        }
        match self.frame(self.next_step) {
            Ok(frame) => {
                self.next_step += 1;
                Ok(Some(frame))
            }
            Err(error) => {
                self.failed = true;
                Err(error)
            }
        }
    }
}

/// Adapter to Tau's current fixed-universe engine. Does NOT replay options.
pub struct UnderlyingFeed(MarketPath);

impl UnderlyingFeed {
    pub fn new(mut config: MarketConfig, seed: u64, path_id: u64) -> Result<Self, TauError> {
        config.validate()?;
        config.expiries.clear();
        Ok(Self(MarketPath::new(config, seed, path_id)?))
    }
}

impl DataFeed for UnderlyingFeed {
    fn next_snapshot(&mut self) -> Result<Option<MarketSnapshot>, TauError> {
        Ok(self.0.next_frame()?.map(|frame| MarketSnapshot {
            ts_ns: frame.ts_ns,
            prices: vec![frame.spot],
        }))
    }
}

/// Convert only observable data to the options replay engine. Use a fresh session per path.
impl From<MarketFrame> for tau::options::Frame {
    fn from(frame: MarketFrame) -> Self {
        fn contract(c: Contract) -> tau::options::Contract {
            tau::options::Contract {
                id: c.id,
                strike: c.strike,
                expiry_ns: c.expiry_ts_ns,
                kind: c.kind,
                multiplier: c.multiplier,
            }
        }
        Self {
            ts_ns: frame.ts_ns,
            spot: frame.spot,
            rate: frame.rate,
            dividend_yield: frame.dividend_yield,
            quotes: frame
                .quotes
                .into_iter()
                .map(|q| tau::options::Quote {
                    contract: contract(q.contract),
                    bid: q.bid,
                    ask: q.ask,
                    bid_size: q.bid_size,
                    ask_size: q.ask_size,
                })
                .collect(),
            settlements: frame
                .settlements
                .into_iter()
                .map(|s| tau::options::Settlement {
                    contract: contract(s.contract),
                    payoff: s.payoff,
                })
                .collect(),
        }
    }
}
