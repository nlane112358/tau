use crate::domain::{Fill, MarketSnapshot, Order, PortfolioState, PriceHistory};
use crate::error::TauError;
use crate::optimiser::{Optimiser, RebalanceContext};
use crate::risk::{RiskDecision, RiskGuard};
use crate::signals::SignalBlender;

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
    ready_bars: usize,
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
        let history = PriceHistory::new(portfolio.asset_count(), required_bars)?;
        Ok(Self {
            blender,
            optimiser,
            risk_guard,
            history,
            portfolio,
            min_trade_notional,
            rebalance_every,
            flatten_events: 0,
            ready_bars: 0,
        })
    }

    pub fn update_market(&mut self, snapshot: &MarketSnapshot) -> Result<(), TauError> {
        self.history.push(snapshot)?;
        self.portfolio.mark_to_market(snapshot)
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
                            .score(&self.history)
                            .into_iter()
                            .zip(ext)
                            .map(|(a, &b)| a + b)
                            .collect()
                    }
                }
                None => self.blender.score(&self.history),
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
                    self.flatten_events += 1;
                    Some(vec![0.0; self.portfolio.asset_count()])
                }
            }
        } else if let Some(RiskDecision::Flatten { .. }) =
            self.risk_guard.check_drawdown(&self.portfolio)?
        {
            self.flatten_events += 1;
            Some(vec![0.0; self.portfolio.asset_count()])
        } else {
            None
        };

        match target_weights {
            Some(weights) => {
                self.portfolio
                    .diff_to_orders(&weights, snapshot, self.min_trade_notional)
            }
            None => Ok(Vec::new()),
        }
    }

    pub fn apply_fill(&mut self, fill: &Fill) -> Result<(), TauError> {
        self.portfolio.apply_fill(fill)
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
}
