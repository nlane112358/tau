//! Market-data providers and their shared acquisition interface.
//!
//! Canonical events can enter Tau's runtime directly; raw broker observations
//! must be normalised first, without inventing exchange or availability times.
#[cfg(feature = "ibkr")]
pub mod ibkr;
pub mod features;
mod source;
pub mod synthetic;

pub use source::{DataSource, IbkrTick, SourcePoll, SourceRecord};
pub use tau::data;
pub use tau::runtime::{DataBackend, DataPoll, EventTime, MarketEnvelope, MarketEvent};
