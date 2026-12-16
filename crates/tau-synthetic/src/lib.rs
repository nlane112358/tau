//! Reproducible synthetic European options markets for controlled research.
//! Simulations are model assumptions, not evidence of real-market alpha.
mod config;
mod export;
mod market;
mod pricing;
mod rng;
mod runtime;

pub use config::{
    Expiry, LiquidityModel, MarketConfig, PhysicalModel, PricingModel, Regime, Shock,
};
pub use export::CsvExporter;
pub use market::{
    Contract, LatentState, MarketFrame, MarketPath, Quote, Settlement, UnderlyingFeed,
};
pub use pricing::{PricePair, PricingSlice};
pub use tau::vol::OptionKind;

pub use runtime::{Synthetic, SyntheticEvents};
