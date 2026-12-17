use tau::{
    data::{ChainFeed, ChainPolicy},
    runtime::{DataBackend, DataPoll},
};
use tau_data::synthetic::{MarketConfig, Synthetic, SyntheticEvents};
use tau_data::features::{Feature, FeatureConfig, FeaturePipeline};

fn rows<D: DataBackend>(mut feed: D) -> Vec<(i64, i64, Vec<f64>)> {
    let mut features = FeaturePipeline::new(FeatureConfig::default()).unwrap();
    let mut rows = vec![];
    loop {
        match feed.poll().unwrap() {
            DataPoll::Event(e) => {
                if let Some(r) = features.update(&e).unwrap() {
                    rows.push((r.exchange_ns, r.decision_ns, r.values));
                }
            }
            DataPoll::End => break,
            DataPoll::Idle => panic!("unexpected idle"),
        }
    }
    rows
}
#[test]
fn atomic_and_reconstructed_features_match() {
    let cfg = MarketConfig::default();
    let a = rows(Synthetic::new(cfg.clone(), 42, 0).unwrap());
    let b = rows(
        ChainFeed::new(
            SyntheticEvents::new(cfg, 42, 0).unwrap(),
            ChainPolicy {
                max_quote_age_ns: 0,
                max_reference_age_ns: 0,
            },
        )
        .unwrap(),
    );
    assert!(!a.is_empty());
    assert_eq!(a, b);
}
