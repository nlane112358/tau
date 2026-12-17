use crate::{dataset::{baseline, prepare}, invalid, model::VarianceNet};
use burn::{backend::NdArray, prelude::*};
use tau::error::TauError;
use tau_data::features::{FeatureRow, FeatureSchema, ForwardVariance, Normaliser};

pub(crate) type Cpu = NdArray<f32>;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VarianceForecast {
    pub annual_variance: f64,
    /// Subsequent accepted spot observations, not calendar days.
    pub horizon: usize,
    pub decision_ns: i64,
}

impl VarianceForecast {
    pub fn volatility(&self) -> f64 { self.annual_variance.sqrt() }
}

pub trait VarianceForecaster {
    fn forecast(&self, schema: &FeatureSchema, row: &FeatureRow) -> Result<VarianceForecast, TauError>;
}

pub struct EwmaForecaster {
    horizon: ForwardVariance,
}

impl EwmaForecaster {
    pub fn new(horizon: ForwardVariance) -> Self { Self { horizon } }
}

impl VarianceForecaster for EwmaForecaster {
    fn forecast(&self, schema: &FeatureSchema, row: &FeatureRow) -> Result<VarianceForecast, TauError> {
        ForwardVariance::new(self.horizon.observations())?;
        Ok(VarianceForecast { annual_variance: f64::from(baseline(schema, row)?), horizon: self.horizon.observations(), decision_ns: row.decision_ns })
    }
}

/// Frozen CPU inference. Training, replay and live use the same normaliser.
pub struct NeuralForecaster {
    pub(crate) model: VarianceNet<Cpu>,
    pub(crate) normaliser: Normaliser,
    pub(crate) horizon: ForwardVariance,
}

impl NeuralForecaster {
    pub fn schema(&self) -> &FeatureSchema { self.normaliser.schema() }
    pub fn horizon(&self) -> ForwardVariance { self.horizon }
}

impl VarianceForecaster for NeuralForecaster {
    fn forecast(&self, schema: &FeatureSchema, row: &FeatureRow) -> Result<VarianceForecast, TauError> {
        let (features, base) = prepare(&self.normaliser, schema, row)?;
        let device = self.model.hidden.weight.val().device();
        let width = features.len();
        let x = Tensor::from_data(TensorData::new(features, [1, width]), &device);
        let b = Tensor::from_data(TensorData::new(vec![base], [1, 1]), &device);
        let value = f64::from(self.model.forward(x, b).into_scalar());
        if !value.is_finite() || value <= 0.0 {
            return Err(invalid("non-finite or non-positive neural forecast"));
        }
        Ok(VarianceForecast { annual_variance: value, horizon: self.horizon.observations(), decision_ns: row.decision_ns })
    }
}
