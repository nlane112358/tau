use crate::{invalid, model::{BOUND, FLOOR}};
use burn::prelude::*;
use tau::error::TauError;
use tau_data::features::{FeatureRow, FeatureSchema, ForwardVariance, LabelledRow, Normaliser, NormaliserFit, PathSplit, Split};

pub(crate) struct Sample {
    pub features: Vec<f32>,
    pub baseline: f32,
    pub target: f32,
}

pub(crate) fn baseline(schema: &FeatureSchema, row: &FeatureRow) -> Result<f32, TauError> {
    schema.validate_values(&row.values)?;
    if row.schema_id != schema.id() || row.exchange_ns > row.decision_ns {
        return Err(invalid("incompatible feature row"));
    }
    let i = schema.names.iter().position(|name| name == "ewma_variance_act365")
        .ok_or_else(|| invalid("EWMA column missing"))?;
    let v = row.values[i];
    if v < 0.0 || v * BOUND.exp() > f32::MAX as f64 {
        return Err(invalid("EWMA variance outside model range"));
    }
    Ok(v.max(FLOOR) as f32)
}

pub(crate) fn prepare(normaliser: &Normaliser, schema: &FeatureSchema, row: &FeatureRow) -> Result<(Vec<f32>, f32), TauError> {
    let base = baseline(schema, row)?;
    let features = normaliser.transform(schema, row)?;
    Ok((features, base))
}

/// Owns the frozen training normaliser and three independently assigned path
/// partitions. Test rows never participate in fitting or epoch selection.
pub struct VarianceDataset {
    pub(crate) normaliser: Normaliser,
    pub(crate) horizon: ForwardVariance,
    pub(crate) train: Vec<Sample>,
    pub(crate) validation: Vec<Sample>,
    pub(crate) test: Vec<Sample>,
}

impl VarianceDataset {
    pub fn new(schema: FeatureSchema, horizon: ForwardVariance, rows: Vec<LabelledRow>, split: PathSplit) -> Result<Self, TauError> {
        ForwardVariance::new(horizon.observations())?;
        let mut fit = NormaliserFit::new(schema.clone())?;
        for row in &rows {
            row.validate()?;
            if row.target_observations != horizon.observations() {
                return Err(invalid("mixed forecast horizons"));
            }
            if split.assign(row.path_id) == Split::Train {
                fit.observe(row, Split::Train)?;
            }
        }
        let normaliser = fit.finish()?;
        let mut data = Self { normaliser, horizon, train: vec![], validation: vec![], test: vec![] };
        for row in rows {
            let (features, baseline) = prepare(&data.normaliser, &schema, &row.features)?;
            let target = row.target_annual_variance as f32;
            if !target.is_finite() {
                return Err(invalid("target exceeds f32 range"));
            }
            let sample = Sample { features, baseline, target };
            match split.assign(row.path_id) {
                Split::Train => data.train.push(sample),
                Split::Validation => data.validation.push(sample),
                Split::Test => data.test.push(sample),
            }
        }
        if data.train.is_empty() || data.validation.is_empty() || data.test.is_empty() {
            return Err(invalid("all three path partitions must contain rows"));
        }
        Ok(data)
    }

    pub fn normaliser(&self) -> &Normaliser { &self.normaliser }
    pub fn counts(&self) -> [usize; 3] { [self.train.len(), self.validation.len(), self.test.len()] }
}

pub(crate) struct Batch<B: Backend> {
    pub features: Tensor<B, 2>,
    pub baseline: Tensor<B, 2>,
    pub target: Tensor<B, 2>,
}

impl<B: Backend> Batch<B> {
    pub fn new<'a>(samples: impl ExactSizeIterator<Item = &'a Sample>, width: usize, device: &B::Device) -> Self {
        let n = samples.len();
        let mut features = Vec::with_capacity(n * width);
        let mut baseline = Vec::with_capacity(n);
        let mut target = Vec::with_capacity(n);
        for sample in samples {
            features.extend_from_slice(&sample.features);
            baseline.push(sample.baseline);
            target.push(sample.target);
        }
        Self {
            features: Tensor::from_data(TensorData::new(features, [n, width]), device),
            baseline: Tensor::from_data(TensorData::new(baseline, [n, 1]), device),
            target: Tensor::from_data(TensorData::new(target, [n, 1]), device),
        }
    }
}
