//! Shared observable features. Offline labels are deliberately separate.
mod pipeline;
mod normalise;
mod dataset;
pub use pipeline::{Feature, FeatureConfig, FeaturePipeline, FeatureRow, FeatureSchema};
pub use normalise::{Normaliser, NormaliserFit};
pub use dataset::{DatasetBuilder, ForwardVariance, LabelledRow, PathSplit, ChronologicalSplit, Split};
use tau::error::TauError;

pub const YEAR_NS: f64 = 365.0 * 86_400.0 * 1e9;
fn invalid(msg: &str) -> TauError { TauError::InvalidMarketData(msg.into()) }
fn config_error(msg: &str) -> TauError { TauError::InvalidConfig(msg.into()) }
fn elapsed(a: i64, b: i64) -> f64 { (i128::from(b) - i128::from(a)) as f64 / YEAR_NS }
