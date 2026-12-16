use crate::domain::{Fill, MarketSnapshot, Order, PortfolioState, PriceHistory};
use crate::error::TauError;
use crate::optimiser::{Optimiser, RebalanceContext};
use crate::risk::{RiskDecision, RiskGuard};
use crate::signals::SignalBlender;

/// Serialized mutable state for resuming a session with the same strategy configuration.
#[cfg(feature = "serde")]
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct TradingSessionSnapshot {
    version: u32,
    history: PriceHistory,
    portfolio: PortfolioState,
    min_trade_notional: f64,
    rebalance_every: usize,
    flatten_events: u64,
    kill_switch_latched: bool,
    ready_bars: usize,
}

/// Strategy, risk and portfolio state shared by backtests and live sessions.
///
/// Call `update_market` once for each bar, apply any fills due at that bar, then
/// call `orders_for_current_bar` to create risk-approved target orders. This
/// ordering lets delayed executions update the portfolio before new targets are
/// calculated.
pub struct TradingSession<O> {
    blender: SignalBlender,
    optimiser: O,
    risk_guard: RiskGuard,
    history: PriceHistory,
    portfolio: PortfolioState,
    min_trade_notional: f64,
    rebalance_every: usize,
    flatten_events: u64,
    kill_switch_latched: bool,
    ready_bars: usize,
    zero_weights: Vec<f64>,
}

impl<O: Optimiser> TradingSession<O> {
    pub fn new(
        blender: SignalBlender,
        optimiser: O,
        risk_guard: RiskGuard,
        portfolio: PortfolioState,
        min_trade_notional: f64,
        rebalance_every: usize,
    ) -> Result<Self, TauError> {
        if !min_trade_notional.is_finite() || min_trade_notional <= 0.0 {
            return Err(TauError::InvalidConfig(
                "min_trade_notional must be finite and positive".into(),
            ));
        }
        if rebalance_every == 0 {
            return Err(TauError::InvalidConfig(
                "rebalance_every must be at least 1".into(),
            ));
        }
        if let Some(groups) = blender.group_ids() {
            if groups.len() != portfolio.asset_count() {
                return Err(TauError::DimensionMismatch {
                    expected: portfolio.asset_count(),
                    actual: groups.len(),
                });
            }
        }
        let required_bars = blender.min_bars().max(optimiser.min_bars()).max(2);
        let asset_count = portfolio.asset_count();
        let history = PriceHistory::new(asset_count, required_bars)?;
        Ok(Self {
            blender,
            optimiser,
            risk_guard,
            history,
            portfolio,
            min_trade_notional,
            rebalance_every,
            flatten_events: 0,
            kill_switch_latched: false,
            ready_bars: 0,
            zero_weights: vec![0.0; asset_count],
        })
    }

    pub fn update_market(&mut self, snapshot: &MarketSnapshot) -> Result<(), TauError> {
        self.update_market_with_context(snapshot, &RebalanceContext::default())
    }

    pub fn update_market_with_context(
        &mut self,
        snapshot: &MarketSnapshot,
        ctx: &RebalanceContext<'_>,
    ) -> Result<(), TauError> {
        self.begin_market_bar(snapshot, ctx)?;
        self.finish_market_bar();
        Ok(())
    }

    pub fn settle_delisted(
        &mut self,
        asset_idx: usize,
        settlement_price: f64,
    ) -> Result<(), TauError> {
        self.portfolio.settle_delisted(asset_idx, settlement_price)
    }

    pub(crate) fn begin_market_bar(
        &mut self,
        snapshot: &MarketSnapshot,
        ctx: &RebalanceContext<'_>,
    ) -> Result<(), TauError> {
        if let Some(mask) = ctx.tradable_mask {
            if mask.len() != self.portfolio.asset_count() {
                return Err(TauError::DimensionMismatch {
                    expected: self.portfolio.asset_count(),
                    actual: mask.len(),
                });
            }
        }
        if snapshot.prices.len() != self.portfolio.asset_count() {
            return Err(TauError::DimensionMismatch {
                expected: self.portfolio.asset_count(),
                actual: snapshot.prices.len(),
            });
        }
        for (i, &price) in snapshot.prices.iter().enumerate() {
            if price.is_nan() {
                if ctx.tradable_mask.is_some_and(|mask| mask[i]) {
                    return Err(TauError::InvalidMarketData(format!(
                        "missing price for asset index {i} marked tradable"
                    )));
                }
                if self.portfolio.shares()[i].abs() > 1e-12 {
                    return Err(TauError::InvalidMarketData(format!(
                        "asset index {i} is held without a price; call settle_delisted with its recovery price first"
                    )));
                }
            }
        }
        self.history.push(snapshot)?;
        self.portfolio
            .set_market_prices_with_status(snapshot, self.history.is_ready())
    }

    pub(crate) fn finish_market_bar(&mut self) {
        self.portfolio.finish_market_bar();
    }

    pub(crate) fn kill_switch_latched(&self) -> bool {
        self.kill_switch_latched
    }

    pub fn orders_for_current_bar(
        &mut self,
        snapshot: &MarketSnapshot,
        external_z: Option<&[f64]>,
        ctx: &RebalanceContext<'_>,
    ) -> Result<Vec<Order>, TauError> {
        if !self.history.is_ready() {
            return Ok(Vec::new());
        }

        let should_rebalance = self.ready_bars % self.rebalance_every == 0;
        self.ready_bars += 1;

        if self.kill_switch_latched {
            return self.flatten_orders(snapshot, ctx);
        }

        let target_weights = if should_rebalance {
            let composite_z = match external_z {
                Some(ext) => {
                    if ext.len() != self.portfolio.asset_count() {
                        return Err(TauError::DimensionMismatch {
                            expected: self.portfolio.asset_count(),
                            actual: ext.len(),
                        });
                    }
                    if ext.iter().any(|x| !x.is_finite()) {
                        return Err(TauError::InvalidMarketData(
                            "external signal contains non-finite value".into(),
                        ));
                    }
                    if self.blender.is_empty() {
                        ext.to_vec()
                    } else {
                        self.blender
                            .score_with_mask(&self.history, ctx.tradable_mask)
                            .into_iter()
                            .zip(ext)
                            .map(|(a, &b)| a + b)
                            .collect()
                    }
                }
                None => self
                    .blender
                    .score_with_mask(&self.history, ctx.tradable_mask),
            };
            let previous_weights = self.portfolio.current_weights();
            let proposed = self.optimiser.rebalance_with_context(
                &composite_z,
                &self.history,
                &previous_weights,
                ctx,
            )?;
            match self.risk_guard.evaluate(&proposed, &self.portfolio)? {
                RiskDecision::Approved(weights) => Some(weights),
                RiskDecision::Flatten { .. } => {
                    self.latch_kill_switch();
                    return self.flatten_orders(snapshot, ctx);
                }
            }
        } else if let Some(RiskDecision::Flatten { .. }) =
            self.risk_guard.check_drawdown(&self.portfolio)?
        {
            self.latch_kill_switch();
            return self.flatten_orders(snapshot, ctx);
        } else {
            None
        };

        match target_weights {
            Some(weights) => self.portfolio.diff_to_orders_with_mask(
                &weights,
                snapshot,
                self.min_trade_notional,
                ctx.tradable_mask,
            ),
            None => Ok(Vec::new()),
        }
    }

    pub fn apply_fill(&mut self, fill: &Fill) -> Result<(), TauError> {
        self.portfolio.apply_fill(fill)
    }

    pub fn apply_fill_with_reference(
        &mut self,
        fill: &Fill,
        reference_price: f64,
    ) -> Result<(), TauError> {
        self.portfolio
            .apply_fill_with_reference(fill, reference_price)
    }

    pub(crate) fn apply_fill_deferred_with_reference(
        &mut self,
        fill: &Fill,
        reference_price: f64,
    ) -> Result<(), TauError> {
        self.portfolio
            .apply_fill_deferred_with_reference(fill, reference_price)
    }

    pub fn apply_carry(
        &mut self,
        cash_rate_annual: f64,
        short_borrow_bps_annual: f64,
        bars_per_year: f64,
    ) -> Result<(), TauError> {
        self.portfolio
            .apply_carry(cash_rate_annual, short_borrow_bps_annual, bars_per_year)
    }

    pub fn portfolio(&self) -> &PortfolioState {
        &self.portfolio
    }

    pub fn flatten_events(&self) -> u64 {
        self.flatten_events
    }

    #[cfg(feature = "serde")]
    pub fn snapshot_state(&self) -> TradingSessionSnapshot {
        TradingSessionSnapshot {
            version: 1,
            history: self.history.clone(),
            portfolio: self.portfolio.clone(),
            min_trade_notional: self.min_trade_notional,
            rebalance_every: self.rebalance_every,
            flatten_events: self.flatten_events,
            kill_switch_latched: self.kill_switch_latched,
            ready_bars: self.ready_bars,
        }
    }

    #[cfg(feature = "serde")]
    pub fn restore_state(&mut self, snapshot: TradingSessionSnapshot) -> Result<(), TauError> {
        if snapshot.version != 1 {
            return Err(TauError::InvalidConfig(format!(
                "unsupported trading session snapshot version {}",
                snapshot.version
            )));
        }
        if !snapshot.history.snapshot_is_valid()
            || !snapshot.portfolio.snapshot_is_valid()
            || snapshot.history.asset_count() != self.portfolio.asset_count()
            || snapshot.history.capacity() != self.history.capacity()
            || snapshot.portfolio.symbols() != self.portfolio.symbols()
            || !snapshot.min_trade_notional.is_finite()
            || snapshot.min_trade_notional <= 0.0
            || snapshot.rebalance_every == 0
        {
            return Err(TauError::InvalidConfig(
                "snapshot state is invalid or does not match this session's universe and warm-up window"
                    .into(),
            ));
        }

        self.history = snapshot.history;
        self.portfolio = snapshot.portfolio;
        self.min_trade_notional = snapshot.min_trade_notional;
        self.rebalance_every = snapshot.rebalance_every;
        self.flatten_events = snapshot.flatten_events;
        self.kill_switch_latched = snapshot.kill_switch_latched;
        self.ready_bars = snapshot.ready_bars;
        Ok(())
    }

    fn latch_kill_switch(&mut self) {
        if !self.kill_switch_latched {
            self.kill_switch_latched = true;
            self.flatten_events += 1;
        }
    }

    fn flatten_orders(
        &self,
        snapshot: &MarketSnapshot,
        ctx: &RebalanceContext<'_>,
    ) -> Result<Vec<Order>, TauError> {
        self.portfolio.diff_to_orders_with_mask(
            &self.zero_weights,
            snapshot,
            self.min_trade_notional,
            ctx.tradable_mask,
        )
    }
}
