use tau::error::TauError;

pub(crate) const YEAR_SECONDS: f64 = 365.0 * 86_400.0;

/// Physical-measure parameters. Zero vol-of-vol and zero mean reversion give GBM.
#[derive(Debug, Clone, Copy)]
pub struct PhysicalModel {
    pub drift: f64,
    pub mean_reversion: f64,
    pub long_run_variance: f64,
    pub vol_of_vol: f64,
    pub correlation: f64,
    /// Poisson intensity per calendar year; log jumps have fixed size.
    pub jump_intensity: f64,
    pub jump_log_size: f64,
}

impl Default for PhysicalModel {
    fn default() -> Self {
        Self {
            drift: 0.06,
            mean_reversion: 3.0,
            long_run_variance: 0.04,
            vol_of_vol: 0.35,
            correlation: -0.65,
            jump_intensity: 0.5,
            jump_log_size: -0.07,
        }
    }
}

/// Conditional risk-neutral Merton pricing model, distinct from physical dynamics.
#[derive(Debug, Clone, Copy)]
pub struct PricingModel {
    pub rate: f64,
    pub dividend_yield: f64,
    /// Conditional Q diffusion variance = max(floor, scale * current P variance + shift).
    pub variance_scale: f64,
    pub variance_shift: f64,
    pub variance_floor: f64,
    pub jump_intensity: f64,
    pub jump_log_size: f64,
}

impl Default for PricingModel {
    fn default() -> Self {
        Self {
            rate: 0.03,
            dividend_yield: 0.015,
            variance_scale: 1.0,
            variance_shift: 0.01,
            variance_floor: 0.0001,
            jump_intensity: 1.0,
            jump_log_size: -0.10,
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct LiquidityModel {
    /// Price tick in index points (not currency per contract).
    pub tick: f64,
    pub relative_half_spread: f64,
    pub volatility_loading: f64,
    pub moneyness_loading: f64,
    pub base_size: u32,
}

impl Default for LiquidityModel {
    fn default() -> Self {
        Self {
            tick: 0.05,
            relative_half_spread: 0.003,
            volatility_loading: 2.0,
            moneyness_loading: 4.0,
            base_size: 100,
        }
    }
}

/// List a fixed chain at `listed_step`; never roll the identity of a contract.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Expiry {
    pub listed_step: u32,
    pub expiry_step: u32,
}

/// A regime takes effect for the transition arriving at `start_step`.
#[derive(Debug, Clone, Copy)]
pub struct Regime {
    pub start_step: u32,
    pub model: PhysicalModel,
}

/// Deterministic stress shock applied to the transition arriving at `step`.
#[derive(Debug, Clone, Copy)]
pub struct Shock {
    pub step: u32,
    pub log_return: f64,
    pub variance_add: f64,
}

#[derive(Debug, Clone)]
pub struct MarketConfig {
    pub initial_spot: f64,
    pub initial_variance: f64,
    pub start_ts_ns: i64,
    pub step_seconds: u32,
    /// Number of transitions; emits steps 0 through `steps`, inclusive.
    pub steps: u32,
    pub physical: PhysicalModel,
    pub pricing: PricingModel,
    pub liquidity: LiquidityModel,
    pub strike_spacing: f64,
    /// Number of strikes on each side of ATM at listing time (plus ATM).
    pub strikes_each_side: u32,
    pub contract_multiplier: u32,
    pub expiries: Vec<Expiry>,
    pub regimes: Vec<Regime>,
    pub shocks: Vec<Shock>,
}

impl Default for MarketConfig {
    fn default() -> Self {
        Self {
            initial_spot: 5000.0,
            initial_variance: 0.04,
            start_ts_ns: 0,
            step_seconds: 86_400,
            steps: 90,
            physical: PhysicalModel::default(),
            pricing: PricingModel::default(),
            liquidity: LiquidityModel::default(),
            strike_spacing: 50.0,
            strikes_each_side: 10,
            contract_multiplier: 100,
            expiries: vec![
                Expiry {
                    listed_step: 0,
                    expiry_step: 30,
                },
                Expiry {
                    listed_step: 0,
                    expiry_step: 60,
                },
                Expiry {
                    listed_step: 0,
                    expiry_step: 90,
                },
                Expiry {
                    listed_step: 30,
                    expiry_step: 120,
                },
            ],
            regimes: vec![],
            shocks: vec![],
        }
    }
}

fn require(ok: bool, message: &str) -> Result<(), TauError> {
    if ok {
        Ok(())
    } else {
        Err(TauError::InvalidConfig(message.into()))
    }
}

fn in_range(x: f64, lo: f64, hi: f64) -> bool {
    x.is_finite() && (lo..=hi).contains(&x)
}

impl PhysicalModel {
    fn validate(&self, dt: f64) -> Result<(), TauError> {
        require(
            in_range(self.drift, -5.0, 5.0)
                && in_range(self.mean_reversion, 0.0, 100.0)
                && self.mean_reversion * dt <= 1.0
                && in_range(self.long_run_variance, 0.0, 4.0)
                && in_range(self.vol_of_vol, 0.0, 5.0)
                && in_range(self.correlation, -1.0, 1.0)
                && in_range(self.jump_intensity, 0.0, 100.0)
                && self.jump_intensity * dt <= 20.0
                && in_range(self.jump_log_size, -1.0, 1.0),
            "physical model parameters outside supported bounds",
        )
    }
}

impl PricingModel {
    pub(crate) fn validate(&self) -> Result<(), TauError> {
        require(
            in_range(self.rate, -1.0, 1.0)
                && in_range(self.dividend_yield, -1.0, 1.0)
                && in_range(self.variance_scale, 0.0, 10.0)
                && in_range(self.variance_shift, -4.0, 4.0)
                && in_range(self.variance_floor, 1e-8, 4.0)
                && in_range(self.jump_intensity, 0.0, 100.0)
                && in_range(self.jump_log_size, -1.0, 1.0),
            "pricing model parameters outside supported bounds",
        )
    }
}

impl MarketConfig {
    pub fn dt_years(&self) -> f64 {
        f64::from(self.step_seconds) / YEAR_SECONDS
    }

    pub fn validate(&self) -> Result<(), TauError> {
        require(
            in_range(self.initial_spot, 1e-6, 1e9)
                && in_range(self.initial_variance, 0.0, 4.0)
                && self.step_seconds > 0
                && self.steps > 0
                && self.steps < u32::MAX
                && in_range(self.strike_spacing, 1e-6, 1e9)
                && self.strikes_each_side <= 1000
                && self.contract_multiplier > 0,
            "invalid spot, variance, time grid or contract parameters",
        )?;
        let dt = self.dt_years();
        self.physical.validate(dt)?;
        self.pricing.validate()?;
        let l = self.liquidity;
        require(
            in_range(l.tick, 1e-8, 1e6)
                && in_range(l.relative_half_spread, 0.0, 1.0)
                && in_range(l.volatility_loading, 0.0, 100.0)
                && in_range(l.moneyness_loading, 0.0, 100.0)
                && l.base_size > 0,
            "invalid liquidity parameters",
        )?;
        let mut last_expiry = self.steps;
        for expiry in &self.expiries {
            require(
                expiry.listed_step <= self.steps && expiry.expiry_step > expiry.listed_step,
                "each expiry must follow listing, and listing must be within the simulation",
            )?;
            let maturity = f64::from(expiry.expiry_step - expiry.listed_step) * dt;
            require(
                maturity <= 10.0 && self.pricing.jump_intensity * maturity <= 20.0,
                "option maturity must be <= 10 years and Q Poisson mean <= 20",
            )?;
            last_expiry = last_expiry.max(expiry.expiry_step);
        }
        require(
            self.expiries
                .windows(2)
                .all(|w| w[0].listed_step <= w[1].listed_step),
            "expiries must be sorted by listing step",
        )?;
        let mut expiry_steps: Vec<_> = self.expiries.iter().map(|e| e.expiry_step).collect();
        expiry_steps.sort_unstable();
        require(
            expiry_steps.windows(2).all(|w| w[0] != w[1]),
            "duplicate expiry",
        )?;
        let end_ns = i128::from(self.start_ts_ns)
            + i128::from(last_expiry) * i128::from(self.step_seconds) * 1_000_000_000;
        require(end_ns <= i128::from(i64::MAX), "timestamp overflow")?;
        require(
            self.regimes
                .windows(2)
                .all(|w| w[0].start_step < w[1].start_step)
                && self
                    .regimes
                    .iter()
                    .all(|r| r.start_step > 0 && r.start_step <= self.steps),
            "regime steps must be unique, increasing and within 1..=steps",
        )?;
        for regime in &self.regimes {
            regime.model.validate(dt)?;
        }
        require(
            self.shocks.windows(2).all(|w| w[0].step < w[1].step)
                && self.shocks.iter().all(|s| {
                    s.step > 0
                        && s.step <= self.steps
                        && in_range(s.log_return, -5.0, 5.0)
                        && in_range(s.variance_add, -4.0, 4.0)
                }),
            "shock steps must be unique, increasing and within 1..=steps",
        )
    }

    pub(crate) fn timestamp(&self, step: u32) -> i64 {
        (i128::from(self.start_ts_ns)
            + i128::from(step) * i128::from(self.step_seconds) * 1_000_000_000) as i64
    }
}
