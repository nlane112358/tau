pub mod domain; 
pub mod engine; 
pub mod error; 
pub mod optimiser; 
pub mod risk; 
pub mod signals; 

pub mod prelude {
    pub use crate::domain::{
        Fill, MarketSnapshot, Order, PerformanceStats, PortfolioState, PriceHistory, Side,
    };
    pub use crate::engine::{Broker, DataFeed, EngineConfig, TradingEngine};
    pub use crate::error::TauError;
    pub use crate::optimiser::{
        DiagonalVolModel, L1NeutralConfig, L1NeutralOptimiser, Optimiser, RiskModel,
    };
    pub use crate::risk::{KillSwitchMode, RiskDecision, RiskGuard, RiskLimits};
    pub use crate::signals::{
        AlphaSignal, MediumTermDrift, ShortTermReversion, SignalBlender, VolAdjustedZScore,
    };
}
