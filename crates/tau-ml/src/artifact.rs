//! Small, versioned, backend-independent JSON inference artifact. The four
//! arrays are Burn linear weights in row-major [input, output] order and biases.
use crate::{forecast::{Cpu, NeuralForecaster}, invalid, model::{BOUND, FLOOR, HIDDEN, VarianceNet}};
use burn::{module::Param, nn::Linear, prelude::*};
use serde::{Deserialize, Serialize};
use std::path::Path;
use tau::error::TauError;
use tau_data::features::{FeatureSchema, ForwardVariance, Normaliser};

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Artifact {
    version: u32,
    model: String,
    annualisation: String,
    horizon: usize,
    residual_bound: f64,
    variance_floor: f64,
    normaliser: Normaliser,
    hidden_weight: Vec<f32>,
    hidden_bias: Vec<f32>,
    residual_weight: Vec<f32>,
    residual_bias: Vec<f32>,
}

fn values<const D: usize>(tensor: Tensor<Cpu, D>) -> Result<Vec<f32>, TauError> {
    tensor.into_data().to_vec::<f32>().map_err(|e| invalid(format!("invalid tensor data: {e:?}")))
}

impl Artifact {
    fn validate(&self, expected: &FeatureSchema) -> Result<(), TauError> {
        self.normaliser.validate()?;
        ForwardVariance::new(self.horizon)?;
        if self.version != 1 || self.model != "residual-variance-gelu" || self.annualisation != "ACT/365"
            || self.residual_bound != BOUND || self.variance_floor != FLOOR || self.normaliser.schema() != expected {
            return Err(invalid("incompatible variance model artifact"));
        }
        for (weights, size) in [(&self.hidden_weight, expected.names.len() * HIDDEN), (&self.hidden_bias, HIDDEN), (&self.residual_weight, HIDDEN), (&self.residual_bias, 1)] {
            if weights.len() != size || weights.iter().any(|x| !x.is_finite()) {
                return Err(invalid("invalid variance model weights"));
            }
        }
        Ok(())
    }
}

impl NeuralForecaster {
    /// Serialize weights and the full frozen normaliser as a single artifact.
    pub fn to_json(&self) -> Result<String, TauError> {
        let a = Artifact {
            version: 1, model: "residual-variance-gelu".into(), annualisation: "ACT/365".into(),
            horizon: self.horizon.observations(), residual_bound: BOUND, variance_floor: FLOOR,
            normaliser: self.normaliser.clone(),
            hidden_weight: values(self.model.hidden.weight.val())?,
            hidden_bias: values(self.model.hidden.bias.as_ref().ok_or_else(|| invalid("missing hidden bias"))?.val())?,
            residual_weight: values(self.model.residual.weight.val())?,
            residual_bias: values(self.model.residual.bias.as_ref().ok_or_else(|| invalid("missing residual bias"))?.val())?,
        };
        a.validate(self.schema())?;
        serde_json::to_string_pretty(&a).map_err(|e| invalid(e.to_string()))
    }

    pub fn from_json(json: &str, expected: &FeatureSchema, horizon: ForwardVariance) -> Result<Self, TauError> {
        let a: Artifact = serde_json::from_str(json).map_err(|e| invalid(e.to_string()))?;
        a.validate(expected)?;
        if a.horizon != horizon.observations() { return Err(invalid("forecast horizon mismatch")); }
        let device = Default::default();
        let width = expected.names.len();
        let model = VarianceNet::<Cpu> {
            hidden: Linear {
                weight: Param::from_data(TensorData::new(a.hidden_weight, [width, HIDDEN]), &device),
                bias: Some(Param::from_data(TensorData::new(a.hidden_bias, [HIDDEN]), &device)),
            },
            residual: Linear {
                weight: Param::from_data(TensorData::new(a.residual_weight, [HIDDEN, 1]), &device),
                bias: Some(Param::from_data(TensorData::new(a.residual_bias, [1]), &device)),
            },
        };
        Ok(Self { model, normaliser: a.normaliser, horizon })
    }

    pub fn save(&self, path: impl AsRef<Path>) -> Result<(), TauError> {
        std::fs::write(path, self.to_json()?).map_err(|e| invalid(e.to_string()))
    }

    pub fn load(path: impl AsRef<Path>, expected: &FeatureSchema, horizon: ForwardVariance) -> Result<Self, TauError> {
        let json = std::fs::read_to_string(path).map_err(|e| invalid(e.to_string()))?;
        Self::from_json(&json, expected, horizon)
    }
}
