pub mod data;
pub mod domain;
pub mod engine;
pub mod error;
pub mod optimiser;
pub mod options;
pub mod risk;
pub mod runtime;
pub mod signals;
pub mod vol;

pub mod prelude {
    pub use crate::domain::{
        Fill, MarketSnapshot, Order, PerformanceStats, PortfolioState, PriceHistory, Side,
    };
    #[cfg(feature = "serde")]
    pub use crate::engine::TradingSessionSnapshot;
    pub use crate::engine::{Broker, DataFeed, EngineConfig, TradingEngine, TradingSession};
    pub use crate::error::TauError;
    pub use crate::optimiser::{
        DiagonalVolModel, EwmaVolModel, FactorCovConfig, FactorCovOptimiser, FlatExposureMatrix,
        L1NeutralConfig, L1NeutralOptimiser, Optimiser, RebalanceContext, RiskModel,
        ShrunkCovConfig, ShrunkCovOptimiser,
    };
    pub use crate::risk::{KillSwitchMode, RiskDecision, RiskGuard, RiskLimits};
    pub use crate::signals::{
        AlphaSignal, MediumTermDrift, ShortTermReversion, SignalBlender, SkipMonthMomentum,
        VolAdjustedZScore, VolScaledMomentum, group_zscore,
    };
}
