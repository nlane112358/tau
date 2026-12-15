use crate::domain::{
    Fill, MarketSnapshot, Order, PerformanceStats, PortfolioState, PriceHistory,
};
use crate::error::TauError;
use crate::optimiser::Optimiser;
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
}

impl Default for EngineConfig {
    fn default() -> Self {
        Self {
            min_trade_notional: 50.0,
            bars_per_year: 252.0,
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
        })
    }

    pub fn portfolio(&self) -> &PortfolioState {
        &self.portfolio
    }

    pub fn flatten_events(&self) -> u64 {
        self.flatten_events
    }

    /// Processes a single snapshot. Returns `Ok(false)` when the feed is exhausted.
    pub fn step(&mut self) -> Result<bool, TauError> {
        let Some(snapshot) = self.feed.next_snapshot()? else {
            return Ok(false);
        };

        self.history.push(&snapshot)?;
        self.portfolio.mark_to_market(&snapshot)?;

        if !self.history.is_ready() {
            return Ok(true);
        }

        let composite_z = self.blender.score(&self.history);
        let prev_weights = self.portfolio.current_weights();
        let proposed = self
            .optimiser
            .rebalance(&composite_z, &self.history, &prev_weights)?;

        let target_weights = match self.risk_guard.evaluate(&proposed, &self.portfolio)? {
            RiskDecision::Approved(w) => w,
            RiskDecision::Flatten { .. } => {
                self.flatten_events += 1;
                vec![0.0; self.portfolio.asset_count()]
            }
        };

        let orders = self.portfolio.diff_to_orders(
            &target_weights,
            &snapshot,
            self.config.min_trade_notional,
        )?;

        if !orders.is_empty() {
            let fills = self.broker.submit_orders(&orders, &snapshot)?;
            for fill in &fills {
                self.portfolio.apply_fill(fill)?;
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
