use tau_data::features::{FeatureConfig, FeatureRow, FeatureSchema, ForwardVariance, LabelledRow, PathSplit, Split};
use tau_ml::{EwmaForecaster, NeuralForecaster, TrainingConfig, VarianceDataset, VarianceForecaster, train};

fn row(schema: &FeatureSchema, path: u64, horizon: usize) -> LabelledRow {
    let mut values = vec![0.0; schema.names.len()];
    values[3] = 0.04;
    LabelledRow {
        path_id: path,
        features: FeatureRow { schema_id: schema.id(), sequence: 1, exchange_ns: 1, decision_ns: 1, values },
        target_annual_variance: 0.08, target_start_ns: 1, target_end_ns: 2,
        target_available_ns: 2, target_observations: horizon,
    }
}

#[test]
fn learns_correction_and_roundtrips() {
    let schema = FeatureSchema::new(FeatureConfig::default()).unwrap();
    let horizon = ForwardVariance::new(10).unwrap();
    let split = PathSplit::new(0.7, 0.15, 42).unwrap();
    let rows = (0..100).map(|p| row(&schema, p, 10)).collect();
    let dataset = VarianceDataset::new(schema.clone(), horizon, rows, split).unwrap();
    let expected = (0..100).filter(|&p| split.assign(p) == Split::Train).count();
    assert_eq!(dataset.normaliser().training_rows(), expected as u64);
    assert_eq!(dataset.counts().iter().sum::<usize>(), 100);
    let result = train(&dataset, TrainingConfig { epochs: 80, batch_size: 16, learning_rate: 0.01, patience: 12, seed: 42 }).unwrap();
    let initial = result.report.validation_history[0];
    assert!((initial.qlike - initial.ewma_qlike).abs() < 1e-5);
    assert!(result.report.test.qlike < result.report.test.ewma_qlike);
    let sample = row(&schema, 101, 10).features;
    let prediction = result.forecaster.forecast(&schema, &sample).unwrap();
    assert!(prediction.annual_variance > 0.04 && prediction.annual_variance <= 0.04 * 2.0_f64.exp() + 1e-6);
    let json = result.forecaster.to_json().unwrap();
    let loaded = NeuralForecaster::from_json(&json, &schema, horizon).unwrap();
    assert_eq!(prediction, loaded.forecast(&schema, &sample).unwrap());
    let wrong = FeatureSchema::new(FeatureConfig { lookback: 4, ..Default::default() }).unwrap();
    assert!(NeuralForecaster::from_json(&json, &wrong, horizon).is_err());
    assert!(NeuralForecaster::from_json(&json, &schema, ForwardVariance::new(5).unwrap()).is_err());
    let mut invalid_json: serde_json::Value = serde_json::from_str(&json).unwrap();
    invalid_json["hidden_weight"] = serde_json::json!([]);
    assert!(NeuralForecaster::from_json(&invalid_json.to_string(), &schema, horizon).is_err());
    let mut invalid = sample.clone();
    invalid.values[3] = -1.0;
    assert!(loaded.forecast(&schema, &invalid).is_err());
    let base = EwmaForecaster::new(horizon).forecast(&schema, &sample).unwrap();
    assert!((base.annual_variance - 0.04).abs() < 1e-8);
}

#[test]
fn rejects_mixed_horizons_and_empty_partitions() {
    let schema = FeatureSchema::new(FeatureConfig::default()).unwrap();
    let horizon = ForwardVariance::new(10).unwrap();
    let split = PathSplit::new(0.7, 0.15, 42).unwrap();
    assert!(VarianceDataset::new(schema.clone(), horizon, vec![row(&schema, 0, 5)], split).is_err());
    assert!(VarianceDataset::new(schema.clone(), horizon, vec![row(&schema, 0, 10)], split).is_err());
}
