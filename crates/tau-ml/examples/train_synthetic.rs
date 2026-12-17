//! Run with: cargo run -p tau-ml --release --example train_synthetic -- 128 variance.json
use std::{env, error::Error, path::PathBuf};
use tau_data::{
    features::{DatasetBuilder, FeatureConfig, FeatureSchema, ForwardVariance, PathSplit},
    synthetic::{MarketConfig, Regime, Synthetic},
};
use tau_ml::{TrainingConfig, VarianceDataset, train};

fn uniform(state: &mut u64) -> f64 {
    *state = state.wrapping_add(0x9e3779b97f4a7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
    ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 53) as f64
}

fn scenario(seed: u64, path: u64) -> MarketConfig {
    let mut rng = seed ^ path.wrapping_mul(0x9e3779b97f4a7c15);
    let mut c = MarketConfig::default();
    c.initial_variance = (0.12 + 0.30 * uniform(&mut rng)).powi(2);
    c.physical.long_run_variance = (0.12 + 0.30 * uniform(&mut rng)).powi(2);
    c.physical.mean_reversion = 1.0 + 5.0 * uniform(&mut rng);
    c.physical.vol_of_vol = 0.15 + 0.45 * uniform(&mut rng);
    c.physical.correlation = -0.85 + 0.75 * uniform(&mut rng);
    c.physical.jump_intensity = 2.0 * uniform(&mut rng);
    c.physical.jump_log_size = -0.03 - 0.08 * uniform(&mut rng);
    c.pricing.variance_scale = 0.8 + 0.5 * uniform(&mut rng);
    c.pricing.variance_shift = 0.002 + 0.02 * uniform(&mut rng);
    c.liquidity.relative_half_spread *= 0.5 + 2.0 * uniform(&mut rng);
    let mut regime = c.physical;
    regime.long_run_variance *= 0.5 + 1.5 * uniform(&mut rng);
    c.regimes.push(Regime { start_step: 25 + (40.0 * uniform(&mut rng)) as u32, model: regime });
    c
}

fn main() -> Result<(), Box<dyn Error>> {
    let mut args = env::args().skip(1);
    let paths: u64 = args.next().unwrap_or_else(|| "128".into()).parse()?;
    let output = PathBuf::from(args.next().unwrap_or_else(|| "variance.json".into()));
    if args.next().is_some() || !(32..=10_000).contains(&paths) {
        return Err("usage: train_synthetic [paths: 32..10000] [artifact.json]".into());
    }
    let seed = 42;
    let features = FeatureConfig::default();
    let schema = FeatureSchema::new(features.clone())?;
    let horizon = ForwardVariance::new(10)?;
    let split = PathSplit::new(0.7, 0.15, seed)?;
    let mut rows = Vec::new();
    for path in 0..paths {
        let mut feed = Synthetic::new(scenario(seed, path), seed, path)?;
        let mut builder = DatasetBuilder::new(path, features.clone(), horizon)?;
        builder.stream(&mut feed, |row| {
            rows.push(row);
            Ok(())
        })?;
    }
    let dataset = VarianceDataset::new(schema, horizon, rows, split)?;
    let result = train(&dataset, TrainingConfig::default())?;
    result.forecaster.save(&output)?;
    let report = serde_json::json!({
        "scenario": "randomised-default-v1", "scenario_seed": seed,
        "paths": paths, "split_seed": seed, "train_fraction": 0.7,
        "validation_fraction": 0.15, "horizon_observations": horizon.observations(),
        "training": result.report,
    });
    let report_path = output.with_file_name(format!("{}.metrics.json", output.file_name().ok_or("missing artifact filename")?.to_string_lossy()));
    std::fs::write(report_path, serde_json::to_string_pretty(&report)?)?;
    println!("{}", serde_json::to_string_pretty(&report)?);
    Ok(())
}
