//! Single-underlying European cash-settled options research and replay.
//! Prices are in index points; cash is in currency units. No live routing or margin model.
mod analytics;
mod forecast;
mod session;

pub use analytics::{Exposure, Scenario, quote_greeks};
pub use forecast::{EwmaVariance, ModelEdge, model_edge};
pub use session::{Execution, Limits, OptionsSession, Portfolio, Report};
use crate::vol::OptionKind;

#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Contract {
    pub id: u64,
    pub strike: f64,
    pub expiry_ns: i64,
    pub kind: OptionKind,
    pub multiplier: u32,
}

#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Quote {
    pub contract: Contract,
    pub bid: f64,
    pub ask: f64,
    pub bid_size: u32,
    pub ask_size: u32,
}

impl Quote {
    pub fn mid(&self) -> f64 {
        self.bid + (self.ask - self.bid) * 0.5
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Settlement {
    pub contract: Contract,
    /// Official cash payoff per index point, not necessarily computed from current spot.
    pub payoff: f64,
}

#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Frame {
    pub ts_ns: i64,
    pub spot: f64,
    pub rate: f64,
    pub dividend_yield: f64,
    pub quotes: Vec<Quote>,
    pub settlements: Vec<Settlement>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Leg {
    pub contract_id: u64,
    /// Signed number of contracts to trade, not target holdings.
    pub quantity: i32,
}

#[derive(Debug, Clone, Default, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Basket {
    pub legs: Vec<Leg>,
    /// Signed units of a hypothetical tradable spot hedge (not futures contracts).
    pub hedge_units: f64,
}

#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Fill {
    pub leg: Leg,
    pub price: f64,
    pub multiplier: u32,
    pub fee: f64,
}

#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum Outcome {
    NoOrder,
    Filled {
        fills: Vec<Fill>,
        hedge_units: f64,
        hedge_price: f64,
    },
    Rejected(String),
}
