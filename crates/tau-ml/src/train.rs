use crate::{dataset::{Batch, Sample, VarianceDataset}, forecast::{Cpu, NeuralForecaster}, invalid, model::{VarianceNet, qlike}};
use burn::{backend::Autodiff, module::AutodiffModule, optim::{AdamConfig, GradientsParams, Optimizer}, prelude::*};
use serde::{Deserialize, Serialize};
use tau::error::TauError;

type TrainingBackend = Autodiff<Cpu>;

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct TrainingConfig {
    pub epochs: usize,
    pub batch_size: usize,
    pub learning_rate: f64,
    pub patience: usize,
    pub seed: u64,
}

impl Default for TrainingConfig {
    fn default() -> Self { Self { epochs: 50, batch_size: 256, learning_rate: 1e-3, patience: 8, seed: 42 } }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct Metrics {
    pub rows: usize,
    pub qlike: f64,
    pub ewma_qlike: f64,
    pub rmse: f64,
    pub ewma_rmse: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TrainingReport {
    pub config: TrainingConfig,
    pub best_epoch: usize,
    pub partition_counts: [usize; 3],
    /// Includes epoch zero (the EWMA initialisation).
    pub validation_history: Vec<Metrics>,
    pub test: Metrics,
}

pub struct TrainingResult {
    pub forecaster: NeuralForecaster,
    pub report: TrainingReport,
}

fn evaluate(model: &VarianceNet<Cpu>, samples: &[Sample], width: usize, batch_size: usize) -> Result<Metrics, TauError> {
    let device = Default::default();
    let (mut q, mut bq, mut mse, mut bmse) = (0.0, 0.0, 0.0, 0.0);
    for chunk in samples.chunks(batch_size) {
        let batch = Batch::<Cpu>::new(chunk.iter(), width, &device);
        let predictions = model.forward(batch.features, batch.baseline).into_data().to_vec::<f32>()
            .map_err(|e| invalid(format!("invalid prediction tensor: {e:?}")))?;
        if predictions.len() != chunk.len() {
            return Err(invalid("unexpected prediction batch shape"));
        }
        for (s, &p) in chunk.iter().zip(&predictions) {
            let (p, b, y) = (f64::from(p), f64::from(s.baseline), f64::from(s.target));
            if !p.is_finite() || p <= 0.0 { return Err(invalid("invalid evaluation prediction")); }
            q += p.ln() + y / p;
            bq += b.ln() + y / b;
            mse += (p - y).powi(2);
            bmse += (b - y).powi(2);
        }
    }
    let n = samples.len() as f64;
    Ok(Metrics { rows: samples.len(), qlike: q / n, ewma_qlike: bq / n, rmse: (mse / n).sqrt(), ewma_rmse: (bmse / n).sqrt() })
}

// Seeded Fisher-Yates without a separate RNG dependency.
fn shuffle(indices: &mut [usize], state: &mut u64) {
    for i in (1..indices.len()).rev() {
        *state = state.wrapping_add(0x9e3779b97f4a7c15);
        let mut z = *state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        z ^= z >> 31;
        indices.swap(i, (z % (i as u64 + 1)) as usize);
    }
}

/// CPU training with Adam, QLIKE, deterministic shuffle, validation-only early
/// stopping, and one held-out test evaluation after epoch selection. Epoch zero
/// is a candidate, so validation QLIKE cannot be worse than floored EWMA.
/// Burn's backend seed is global; run reproducibility experiments sequentially.
pub fn train(data: &VarianceDataset, config: TrainingConfig) -> Result<TrainingResult, TauError> {
    if config.epochs == 0 || config.batch_size == 0 || config.patience == 0 || !config.learning_rate.is_finite() || config.learning_rate <= 0.0 {
        return Err(invalid("invalid training configuration"));
    }
    TrainingBackend::seed(config.seed);
    let device = Default::default();
    let width = data.normaliser.schema().names.len();
    let mut model = VarianceNet::<TrainingBackend>::new(width, &device);
    let mut optimizer = AdamConfig::new().init();
    let mut best = model.valid();
    let initial = evaluate(&best, &data.validation, width, config.batch_size)?;
    let mut history = vec![initial];
    let mut best_epoch = 0;
    let mut best_loss = initial.qlike;
    let mut indices: Vec<_> = (0..data.train.len()).collect();
    let mut state = config.seed;
    for epoch in 1..=config.epochs {
        shuffle(&mut indices, &mut state);
        for chunk in indices.chunks(config.batch_size) {
            let batch = Batch::<TrainingBackend>::new(chunk.iter().map(|&i| &data.train[i]), width, &device);
            let loss = qlike(model.forward(batch.features, batch.baseline), batch.target);
            if !loss.clone().into_scalar().is_finite() { return Err(invalid("non-finite training loss")); }
            let grads = GradientsParams::from_grads(loss.backward(), &model);
            model = optimizer.step(config.learning_rate, model, grads);
        }
        let candidate = model.valid();
        let metrics = evaluate(&candidate, &data.validation, width, config.batch_size)?;
        history.push(metrics);
        if metrics.qlike < best_loss {
            best_loss = metrics.qlike;
            best_epoch = epoch;
            best = candidate;
        }
        if epoch - best_epoch >= config.patience { break; }
    }
    let test = evaluate(&best, &data.test, width, config.batch_size)?;
    let forecaster = NeuralForecaster { model: best, normaliser: data.normaliser.clone(), horizon: data.horizon };
    // Check all saved parameters, including weights not exercised by the dataset.
    forecaster.to_json()?;
    Ok(TrainingResult { forecaster, report: TrainingReport { config, best_epoch, partition_counts: data.counts(), validation_history: history, test } })
}
