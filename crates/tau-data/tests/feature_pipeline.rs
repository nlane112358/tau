use std::collections::BTreeMap;
use tau::{
    options::{Contract, Frame, Quote},
    runtime::{EventTime, MarketEnvelope, MarketEvent, SnapshotProvenance},
    vol::{OptionKind, black_scholes},
};
use tau_data::features::{
    ChronologicalSplit, DatasetBuilder, Feature, FeatureConfig, FeaturePipeline, ForwardVariance,
    Normaliser, NormaliserFit, PathSplit, Split, YEAR_NS,
};
const DAY: i64 = 86_400_000_000_000;
fn config() -> FeatureConfig {
    FeatureConfig {
        lookback: 1,
        ..Default::default()
    }
}
fn snapshot(i: u64, spot: f64) -> MarketEnvelope {
    let ts = i as i64 * DAY;
    MarketEnvelope::snapshot(
        i + 1,
        Frame {
            ts_ns: ts,
            spot,
            rate: 0.0,
            dividend_yield: 0.0,
            quotes: vec![],
            settlements: vec![],
        },
    )
}
fn close(a: f64, b: f64) {
    assert!((a - b).abs() < 1e-9 * (1.0 + b.abs()), "{a} != {b}");
}
fn chain(i: u64) -> MarketEnvelope {
    let mut e = snapshot(i, 100.0);
    let MarketEvent::MarketSnapshot(ref mut f) = e.event else {
        unreachable!()
    };
    for (id, days, strike, kind, iv) in [
        (1, 30, 100.0, OptionKind::Call, 0.2),
        (2, 30, 92.0, OptionKind::Put, 0.25),
        (3, 30, 108.0, OptionKind::Call, 0.18),
        (4, 60, 100.0, OptionKind::Call, 0.23),
    ] {
        let p = black_scholes(100.0, strike, days as f64 / 365.0, 0.0, 0.0, iv, kind)
            .unwrap()
            .price;
        f.quotes.push(Quote {
            contract: Contract {
                id,
                strike,
                expiry_ns: f.ts_ns + days * DAY,
                kind,
                multiplier: 100,
            },
            bid: p * 0.99,
            ask: p * 1.01,
            bid_size: 10,
            ask_size: 20,
        });
    }
    e
}
#[test]
fn rolling_variance_and_reset() {
    let mut p = FeaturePipeline::new(config()).unwrap();
    assert!(p.update(&snapshot(0, 100.0)).unwrap().is_none());
    let row = p.update(&snapshot(1, 101.0)).unwrap().unwrap();
    close(row.values[0], 1.01_f64.ln());
    close(row.values[2], 365.0 * 1.01_f64.ln().powi(2));
    assert_eq!(row.values[5], 0.0);
    p.reset();
    assert!(p.update(&snapshot(0, 100.0)).unwrap().is_none());
    assert_eq!(row, p.update(&snapshot(1, 101.0)).unwrap().unwrap());
}
#[test]
fn surface_features_have_expected_signs_and_units() {
    let mut p = FeaturePipeline::new(config()).unwrap();
    p.update(&chain(0)).unwrap();
    let r = p.update(&chain(1)).unwrap().unwrap();
    for i in [5, 7, 9, 11, 13, 15] {
        assert_eq!(r.values[i], 1.0);
    }
    assert!((r.values[4] - 0.2).abs() < 1e-5);
    assert!((r.values[6] - 0.07).abs() < 1e-5);
    assert!((r.values[12] - 0.03).abs() < 1e-5);
    close(r.values[16], 0.02);
    close(r.values[19], 30.0);
}
#[test]
fn stale_chain_quotes_masked_and_repeated_spot_skipped() {
    let mut p = FeaturePipeline::new(config()).unwrap();
    p.update(&snapshot(0, 100.0)).unwrap();
    let mut e = chain(1);
    let MarketEvent::MarketSnapshot(f) = e.event else {
        unreachable!()
    };
    let quotes: BTreeMap<_, _> = f.quotes.iter().map(|q| (q.contract.id, 0)).collect();
    e.event = MarketEvent::ChainSnapshot {
        frame: f,
        provenance: SnapshotProvenance {
            spot_exchange_ns: DAY,
            quote_exchange_ns: quotes,
        },
    };
    let r = p.update(&e).unwrap().unwrap();
    assert_eq!(r.values[5], 0.0);
    let mut e = snapshot(2, 100.0);
    let MarketEvent::MarketSnapshot(f) = e.event else {
        unreachable!()
    };
    e.event = MarketEvent::ChainSnapshot {
        frame: f,
        provenance: SnapshotProvenance {
            spot_exchange_ns: DAY,
            quote_exchange_ns: BTreeMap::new(),
        },
    };
    assert!(p.update(&e).unwrap().is_none());
}
#[test]
fn labels_use_future_returns_and_prefix_features_unchanged() {
    let mut a = DatasetBuilder::new(7, config(), ForwardVariance::new(2).unwrap()).unwrap();
    let mut b = DatasetBuilder::new(7, config(), ForwardVariance::new(2).unwrap()).unwrap();
    let mut x = Vec::new();
    let mut y = Vec::new();
    for (i, s) in [100., 101., 102., 105.].into_iter().enumerate() {
        x.extend(a.push(&snapshot(i as u64, s)).unwrap());
        y.extend(
            b.push(&snapshot(i as u64, if i == 3 { 90.0 } else { s }))
                .unwrap(),
        );
    }
    assert_eq!(x.len(), 1);
    assert_eq!(y.len(), 1);
    assert_eq!(x[0].features, y[0].features);
    assert_ne!(x[0].target_annual_variance, y[0].target_annual_variance);
    close(
        x[0].target_annual_variance,
        365.0 / 2.0 * ((102.0_f64 / 101.0).ln().powi(2) + (105.0_f64 / 102.0).ln().powi(2)),
    );
    assert_eq!(x[0].target_start_ns, DAY);
    assert_eq!(x[0].target_end_ns, 3 * DAY);
}
#[test]
fn delayed_labels_exclude_predecision_returns() {
    let cfg = FeatureConfig {
        max_reference_age_ns: DAY / 2,
        ..config()
    };
    let mut d = DatasetBuilder::new(0, cfg, ForwardVariance::new(1).unwrap()).unwrap();
    let mut rows = Vec::new();
    for (i, s) in [100., 101., 200., 202.].into_iter().enumerate() {
        let mut e = snapshot(i as u64, s);
        e.time = EventTime {
            received_ns: e.time.exchange_ns + DAY / 2,
            ..e.time
        };
        rows.extend(d.push(&e).unwrap());
    }
    assert_eq!(rows.len(), 1);
    assert_eq!(rows[0].target_start_ns, 2 * DAY);
    close(
        rows[0].target_annual_variance,
        365.0 * 1.01_f64.ln().powi(2),
    );
}
#[test]
fn unordered_input_fails_closed() {
    let mut p = FeaturePipeline::new(config()).unwrap();
    p.update(&snapshot(1, 100.0)).unwrap();
    assert!(p.update(&snapshot(0, 100.0)).is_err());
    assert!(p.update(&snapshot(2, 100.0)).is_err());
}
#[test]
fn splits_purge_overlapping_labels() {
    let mut d = DatasetBuilder::new(42, config(), ForwardVariance::new(1).unwrap()).unwrap();
    let rows: Vec<_> = (0..7)
        .flat_map(|i| d.push(&snapshot(i, 100.0 + i as f64)).unwrap())
        .collect();
    let s = ChronologicalSplit::new(3 * DAY, 5 * DAY, 0).unwrap();
    assert_eq!(s.assign(&rows[0]), Some(Split::Train));
    assert_eq!(s.assign(&rows[1]), None);
    assert_eq!(s.assign(&rows[2]), Some(Split::Validation));
    assert_eq!(s.assign(&rows[3]), None);
    assert_eq!(s.assign(&rows[4]), Some(Split::Test));
    let p = PathSplit::new(0.7, 0.15, 42).unwrap();
    assert!(rows.iter().all(|r| p.assign(r.path_id) == p.assign(42)));
}
#[test]
fn normalisation_train_only_and_roundtrip() {
    let mut d = DatasetBuilder::new(42, config(), ForwardVariance::new(1).unwrap()).unwrap();
    let rows: Vec<_> = (0..4)
        .flat_map(|i| d.push(&snapshot(i, 100.0 + i as f64)).unwrap())
        .collect();
    let schema = d.schema().clone();
    let mut fit = NormaliserFit::new(schema.clone()).unwrap();
    assert!(fit.observe(&rows[0], Split::Validation).is_err());
    for row in &rows {
        fit.observe(row, Split::Train).unwrap();
    }
    let n = fit.finish().unwrap();
    let m = Normaliser::from_json(&n.to_json().unwrap(), &schema).unwrap();
    assert_eq!(m, n);
    let z = m.transform(&schema, &rows[0].features).unwrap();
    assert_eq!(z[4], 0.0);
    assert_eq!(z[5], 0.0);
    assert!((z[0] - 1.0).abs() < 1e-5);
    let wrong = tau_data::features::FeatureSchema::new(FeatureConfig {
        lookback: 2,
        ..config()
    })
    .unwrap();
    assert!(m.transform(&wrong, &rows[0].features).is_err());
    let mut unseen = rows[0].features.clone();
    unseen.values[5] = 1.0;
    unseen.values[4] = 0.2;
    assert!(m.transform(&schema, &unseen).is_err());
}
#[test]
fn elapsed_calendar_time_not_assumed_daily() {
    let mut p = FeaturePipeline::new(config()).unwrap();
    p.update(&snapshot(0, 100.0)).unwrap();
    let r = p.update(&snapshot(2, 102.0)).unwrap().unwrap();
    close(
        r.values[2],
        1.02_f64.ln().powi(2) / (2.0 * DAY as f64 / YEAR_NS),
    );
}
