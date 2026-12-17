//! Causal inference on a new synthetic path, without constructing labels.
use std::{env, error::Error};
use tau::runtime::{DataBackend, DataPoll};
use tau_data::{
    features::{Feature, FeatureConfig, FeaturePipeline, ForwardVariance},
    synthetic::{MarketConfig, Synthetic},
};
use tau_ml::{EwmaForecaster, NeuralForecaster, VarianceForecaster};

fn main() -> Result<(), Box<dyn Error>> {
    let path = env::args().nth(1).unwrap_or_else(|| "variance.json".into());
    let mut features = FeaturePipeline::new(FeatureConfig::default())?;
    let horizon = ForwardVariance::new(10)?;
    let neural = NeuralForecaster::load(path, features.schema(), horizon)?;
    let ewma = EwmaForecaster::new(horizon);
    let mut feed = Synthetic::new(MarketConfig::default(), 123, 10_001)?;
    println!("decision_ns,ewma_volatility,neural_volatility");
    loop {
        match feed.poll()? {
            DataPoll::Event(event) => {
                if let Some(row) = features.update(&event)? {
                    let baseline = ewma.forecast(features.schema(), &row)?;
                    let learned = neural.forecast(features.schema(), &row)?;
                    println!("{},{},{}", row.decision_ns, baseline.volatility(), learned.volatility());
                }
            }
            DataPoll::End => break,
            DataPoll::Idle => return Err("unexpected idle in synthetic replay".into()),
        }
    }
    Ok(())
}
