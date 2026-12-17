//! Streaming native feature dataset with path-disjoint splits and training-only scaler.
use std::{
    fs::{self, File},
    io::{BufWriter, Write},
    path::Path,
};
use tau::error::TauError;
use tau_features::{
    DatasetBuilder, FeatureConfig, FeatureSchema, ForwardVariance, NormaliserFit, PathSplit, Split,
};
use tau_synthetic::{MarketConfig, Synthetic};
fn io(e: impl std::fmt::Display) -> TauError {
    TauError::FeedError(e.to_string())
}
fn main() -> Result<(), TauError> {
    let output = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "feature-run".into());
    let paths: u64 = std::env::args()
        .nth(2)
        .unwrap_or_else(|| "100".into())
        .parse()
        .map_err(io)?;
    let seed: u64 = std::env::args()
        .nth(3)
        .unwrap_or_else(|| "42".into())
        .parse()
        .map_err(io)?;
    if paths == 0 {
        return Err(TauError::InvalidConfig("zero paths".into()));
    }
    let output = Path::new(&output);
    fs::create_dir(output).map_err(io)?; // never silently overwrite an experiment
    let cfg = FeatureConfig::default();
    let schema = FeatureSchema::new(cfg.clone())?;
    let horizon = ForwardVariance::new(5)?;
    let split = PathSplit::new(0.7, 0.15, seed)?;
    let mut fit = NormaliserFit::new(schema.clone())?;
    let mut writers = vec![];
    for name in ["train", "validation", "test"] {
        let mut w = BufWriter::new(File::create(output.join(format!("{name}.csv"))).map_err(io)?);
        writeln!(w,"path_id,schema_id,sequence,exchange_ns,decision_ns,target_start_ns,target_end_ns,target_available_ns,target_annual_variance,{}",schema.names.join(",")).map_err(io)?;
        writers.push(w);
    }
    let mut counts = [0u64; 3];
    for path_id in 0..paths {
        let mut source = Synthetic::new(MarketConfig::default(), seed, path_id)?;
        let mut dataset = DatasetBuilder::new(path_id, cfg.clone(), horizon)?;
        let group = split.assign(path_id);
        let i = match group {
            Split::Train => 0,
            Split::Validation => 1,
            Split::Test => 2,
        };
        dataset.stream(&mut source, |row| {
            if group == Split::Train {
                fit.observe(&row, group)?;
            }
            let f = &row.features;
            write!(
                writers[i],
                "{},{},{},{},{},{},{},{},{}",
                row.path_id,
                f.schema_id,
                f.sequence,
                f.exchange_ns,
                f.decision_ns,
                row.target_start_ns,
                row.target_end_ns,
                row.target_available_ns,
                row.target_annual_variance
            )
            .map_err(io)?;
            for value in &f.values {
                write!(writers[i], ",{value}").map_err(io)?;
            }
            writeln!(writers[i]).map_err(io)?;
            counts[i] += 1;
            Ok(())
        })?;
    }
    for w in &mut writers {
        w.flush().map_err(io)?;
    }
    if counts.contains(&0) {
        return Err(TauError::InvalidConfig(
            "empty split; increase number of paths".into(),
        ));
    }
    let normaliser = fit.finish()?;
    fs::write(output.join("normalisation.json"), normaliser.to_json()?).map_err(io)?;
    // Last file is a completion marker: incomplete output directories must not train.
    fs::write(output.join("manifest.txt"),format!("schema_version=1\nseed={seed}\npaths={paths}\nhorizon=5\nmarket_config=default\ntrain_rows={}\nvalidation_rows={}\ntest_rows={}\n",counts[0],counts[1],counts[2])).map_err(io)?;
    Ok(())
}
