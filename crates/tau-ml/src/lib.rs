//! Offline learning and immutable variance inference. The Tau runtime remains
//! independent of Burn; labels and normalisation live in tau-data.
mod artifact;
mod dataset;
mod forecast;
mod model;
mod train;

pub use dataset::VarianceDataset;
pub use forecast::{EwmaForecaster, NeuralForecaster, VarianceForecast, VarianceForecaster};
pub use train::{Metrics, TrainingConfig, TrainingReport, TrainingResult, train};

use tau::error::TauError;

fn invalid(message: impl Into<String>) -> TauError {
    TauError::InvalidConfig(message.into())
}
