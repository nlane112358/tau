use std::collections::VecDeque;

use crate::domain::{Fill, MarketSnapshot, Order, PerformanceStats, PortfolioState};
use crate::error::TauError;
use crate::optimiser::{Optimiser, RebalanceContext};
use crate::risk::RiskGuard;
use crate::signals::SignalBlender;

mod session;
pub use session::TradingSession;
#[cfg(feature = "serde")]
pub use session::TradingSessionSnapshot;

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
    session: TradingSession<O>,
    config: EngineConfig,
    bar_idx: usize,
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
        let session = TradingSession::new(
            blender,
            optimiser,
            risk_guard,
            portfolio,
            config.min_trade_notional,
            config.rebalance_every,
        )?;

        Ok(Self {
            feed,
            broker,
            session,
            config,
            bar_idx: 0,
            pending_orders: VecDeque::new(),
        })
    }

    pub fn portfolio(&self) -> &PortfolioState {
        self.session.portfolio()
    }

    pub fn flatten_events(&self) -> u64 {
        self.session.flatten_events()
    }

    /// Applies an explicit recovery value to a held asset that has delisted.
    pub fn settle_delisted(
        &mut self,
        asset_idx: usize,
        settlement_price: f64,
    ) -> Result<(), TauError> {
        self.session.settle_delisted(asset_idx, settlement_price)?;
        for (_, orders) in &mut self.pending_orders {
            orders.retain(|order| order.asset_idx != asset_idx);
        }
        self.pending_orders.retain(|(_, orders)| !orders.is_empty());
        Ok(())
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
        allowed_assets: &[bool],
    ) -> Result<(), TauError> {
        let executable: Vec<Order> = orders
            .iter()
            .filter(|order| {
                allowed_assets
                    .get(order.asset_idx)
                    .copied()
                    .unwrap_or(false)
            })
            .cloned()
            .collect();
        if !executable.is_empty() {
            let fills = self.broker.submit_orders(&executable, snapshot)?;
            for fill in &fills {
                let reference = snapshot.prices.get(fill.asset_idx).copied().ok_or(
                    TauError::DimensionMismatch {
                        expected: snapshot.prices.len(),
                        actual: fill.asset_idx + 1,
                    },
                )?;
                self.session
                    .apply_fill_deferred_with_reference(fill, reference)?;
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

        self.session.apply_carry(
            self.config.cash_rate_annual,
            self.config.short_borrow_bps_annual,
            self.config.bars_per_year,
        )?;
        self.session.begin_market_bar(&snapshot, ctx)?;
        let mut allowed_assets: Vec<bool> = snapshot
            .prices
            .iter()
            .map(|price| price.is_finite())
            .collect();
        if let Some(mask) = ctx.tradable_mask {
            if mask.len() != allowed_assets.len() {
                return Err(TauError::DimensionMismatch {
                    expected: allowed_assets.len(),
                    actual: mask.len(),
                });
            }
            for (allowed, &tradable) in allowed_assets.iter_mut().zip(mask) {
                *allowed &= tradable;
            }
        }

        while let Some((exec_bar, _)) = self.pending_orders.front() {
            if *exec_bar > current_bar {
                break;
            }
            if let Some((_, queued)) = self.pending_orders.pop_front() {
                let mut executable = Vec::with_capacity(queued.len());
                let mut deferred = Vec::new();
                for order in queued {
                    if allowed_assets
                        .get(order.asset_idx)
                        .copied()
                        .unwrap_or(false)
                    {
                        executable.push(order);
                    } else {
                        deferred.push(order);
                    }
                }
                self.execute_orders(&executable, &snapshot, &allowed_assets)?;
                if !deferred.is_empty() {
                    self.pending_orders.push_back((current_bar + 1, deferred));
                }
            }
        }

        let was_latched = self.session.kill_switch_latched();
        let orders = self
            .session
            .orders_for_current_bar(&snapshot, external_z, ctx)?;
        let is_latched = self.session.kill_switch_latched();
        if !was_latched && is_latched {
            // Orders created before the kill switch must not re-open the portfolio
            // after its flatten order executes.
            self.pending_orders.clear();
        }
        if !orders.is_empty() {
            let flatten_already_pending = is_latched && !self.pending_orders.is_empty();
            if !flatten_already_pending {
                if self.config.execution_delay_bars == 0 {
                    self.execute_orders(&orders, &snapshot, &allowed_assets)?;
                } else {
                    self.pending_orders
                        .push_back((current_bar + self.config.execution_delay_bars, orders));
                }
            }
        }

        self.session.finish_market_bar();

        Ok(true)
    }

    /// Runs until the feed ends or a halting error occurs.
    pub fn run(&mut self) -> Result<PerformanceStats, TauError> {
        while self.step()? {}
        Ok(self.session.portfolio().stats(self.config.bars_per_year))
    }
}
