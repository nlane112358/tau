use std::collections::VecDeque;

use crate::domain::{Fill, MarketSnapshot, Order, PerformanceStats, PortfolioState, PriceHistory};
use crate::error::TauError;
use crate::optimiser::{Optimiser, RebalanceContext};
use crate::risk::{RiskDecision, RiskGuard};
use crate::signals::SignalBlender;

/// Port for historical or live market snapshots.
pub trait DataFeed {
    fn next_snapshot(&mut self) -> Result<Option<MarketSnapshot>, TauError>;
}

/// Port for simulated or live order execution.
pub trait Broker {
    fn submit_orders(
        &mut self,
        orders: &[Order],
        snapshot: &MarketSnapshot,
    ) -> Result<Vec<Fill>, TauError>;
}

#[derive(Debug, Clone)]
pub struct EngineConfig {
    /// Minimum dollar order size to avoid dust orders.
    pub min_trade_notional: f64,
    /// Annualisation factor for Sharpe ratio (e.g., 252.0 for daily bars).
    pub bars_per_year: f64,
    /// Number of ready bars between optimiser rebalances (`1` = every bar).
    pub rebalance_every: usize,
    /// Bar delay before orders submitted on signal bar `t` are filled (`0` = same bar, `1` = next bar).
    pub execution_delay_bars: usize,
    /// Annualized interest rate paid on positive cash balances (e.g., `0.04` for 4%).
    pub cash_rate_annual: f64,
    /// Annualized short borrow fee in basis points on gross short notional.
    pub short_borrow_bps_annual: f64,
}

impl Default for EngineConfig {
    fn default() -> Self {
        Self {
            min_trade_notional: 50.0,
            bars_per_year: 252.0,
            rebalance_every: 1,
            execution_delay_bars: 0,
            cash_rate_annual: 0.0,
            short_borrow_bps_annual: 0.0,
        }
    }
}

pub struct TradingEngine<F, B, O> {
    feed: F,
    broker: B,
    blender: SignalBlender,
    optimiser: O,
    risk_guard: RiskGuard,
    history: PriceHistory,
    portfolio: PortfolioState,
    config: EngineConfig,
    flatten_events: u64,
    bar_idx: usize,
    ready_bars: usize,
    pending_orders: VecDeque<(usize, Vec<Order>)>,
}

impl<F: DataFeed, B: Broker, O: Optimiser> TradingEngine<F, B, O> {
    pub fn new(
        feed: F,
        broker: B,
        blender: SignalBlender,
        optimiser: O,
        risk_guard: RiskGuard,
        portfolio: PortfolioState,
        config: EngineConfig,
    ) -> Result<Self, TauError> {
        if config.rebalance_every == 0 {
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
            feed,
            broker,
            blender,
            optimiser,
            risk_guard,
            history,
            portfolio,
            config,
            flatten_events: 0,
            bar_idx: 0,
            ready_bars: 0,
            pending_orders: VecDeque::new(),
        })
    }

    pub fn portfolio(&self) -> &PortfolioState {
        &self.portfolio
    }

    pub fn flatten_events(&self) -> u64 {
        self.flatten_events
    }

    /// Overrides the annualized cash interest rate used on subsequent `step` calls.
    pub fn set_cash_rate_annual(&mut self, rate: f64) -> Result<(), TauError> {
        if !rate.is_finite() {
            return Err(TauError::InvalidConfig(
                "cash_rate_annual must be finite".into(),
            ));
        }
        self.config.cash_rate_annual = rate;
        Ok(())
    }

    fn execute_orders(
        &mut self,
        orders: &[Order],
        snapshot: &MarketSnapshot,
    ) -> Result<(), TauError> {
        if !orders.is_empty() {
            let fills = self.broker.submit_orders(orders, snapshot)?;
            for fill in &fills {
                self.portfolio.apply_fill(fill)?;
            }
        }
        Ok(())
    }

    /// Processes a single snapshot. Returns `Ok(false)` when the feed is exhausted.
    pub fn step(&mut self) -> Result<bool, TauError> {
        self.step_with_signal(None)
    }

    /// Processes a single snapshot, optionally incorporating externally computed
    /// causal alpha scores (e.g., OHLCV, fundamental, or ML features).
    /// When the engine's `SignalBlender` is empty, `external_z` is used directly;
    /// otherwise it is added to the blended internal z-scores.
    pub fn step_with_signal(&mut self, external_z: Option<&[f64]>) -> Result<bool, TauError> {
        self.step_with_context(external_z, &RebalanceContext::default())
    }

    /// Processes a single snapshot with external scores and per-bar rebalance constraints
    /// (per-asset `tc_bps`, factor/sector weight neutralization, and volatility targeting).
    pub fn step_with_context(
        &mut self,
        external_z: Option<&[f64]>,
        ctx: &RebalanceContext<'_>,
    ) -> Result<bool, TauError> {
        let Some(snapshot) = self.feed.next_snapshot()? else {
            return Ok(false);
        };
        let current_bar = self.bar_idx;
        self.bar_idx += 1;

        self.history.push(&snapshot)?;
        self.portfolio.apply_carry(
            self.config.cash_rate_annual,
            self.config.short_borrow_bps_annual,
            self.config.bars_per_year,
        )?;
        self.portfolio.mark_to_market(&snapshot)?;

        while let Some((exec_bar, _)) = self.pending_orders.front() {
            if *exec_bar > current_bar {
                break;
            }
            if let Some((_, queued)) = self.pending_orders.pop_front() {
                self.execute_orders(&queued, &snapshot)?;
            }
        }

        if !self.history.is_ready() {
            return Ok(true);
        }

        let should_rebalance = self.ready_bars % self.config.rebalance_every == 0;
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
            let prev_weights = self.portfolio.current_weights();
            let proposed = self.optimiser.rebalance_with_context(
                &composite_z,
                &self.history,
                &prev_weights,
                ctx,
            )?;
            match self.risk_guard.evaluate(&proposed, &self.portfolio)? {
                RiskDecision::Approved(w) => Some(w),
                RiskDecision::Flatten { .. } => {
                    self.flatten_events += 1;
                    Some(vec![0.0; self.portfolio.asset_count()])
                }
            }
        } else if let Some(RiskDecision::Flatten { .. }) =
            self.risk_guard.check_drawdown(&self.portfolio)?
        {
            // Still enforce the drawdown kill switch between rebalance dates.
            self.flatten_events += 1;
            Some(vec![0.0; self.portfolio.asset_count()])
        } else {
            None
        };

        if let Some(target_weights) = target_weights {
            let orders = self.portfolio.diff_to_orders(
                &target_weights,
                &snapshot,
                self.config.min_trade_notional,
            )?;
            if !orders.is_empty() {
                if self.config.execution_delay_bars == 0 {
                    self.execute_orders(&orders, &snapshot)?;
                } else {
                    self.pending_orders
                        .push_back((current_bar + self.config.execution_delay_bars, orders));
                }
            }
        }

        Ok(true)
    }

    /// Runs until the feed ends or a halting error occurs.
    pub fn run(&mut self) -> Result<PerformanceStats, TauError> {
        while self.step()? {}
        Ok(self.portfolio.stats(self.config.bars_per_year))
    }
}
