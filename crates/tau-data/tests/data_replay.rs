use tau::{
    data::{
        ChainFeed, ChainPolicy, DataQuery, IngestProgress, MemoryStorage, StorageBackend,
        ingest_batch,
    },
    runtime::{DataBackend, DataPoll},
};
use tau_data::synthetic::{Expiry, MarketConfig, Synthetic, SyntheticEvents};

#[test]
fn incremental_synthetic_roundtrip_matches_atomic_frames() {
    let config = MarketConfig {
        steps: 4,
        expiries: vec![Expiry {
            listed_step: 0,
            expiry_step: 4,
        }],
        ..MarketConfig::default()
    };
    let mut raw = SyntheticEvents::new(config.clone(), 42, 0).unwrap();
    let mut memory = MemoryStorage::new();
    loop {
        match ingest_batch(&mut raw, &mut memory, 16).unwrap() {
            IngestProgress::Batch(_) => {}
            IngestProgress::End(_) => break,
            _ => panic!("idle"),
        }
    }
    let mut rebuilt = ChainFeed::new(
        memory.scan(&DataQuery::all()).unwrap(),
        ChainPolicy {
            max_quote_age_ns: 0,
            max_reference_age_ns: 0,
        },
    )
    .unwrap();
    let mut direct = Synthetic::new(config, 42, 0).unwrap();
    let mut count = 0;
    loop {
        match rebuilt.poll().unwrap() {
            DataPoll::Event(e) => {
                if let Some(frame) = e.event.frame() {
                    let DataPoll::Event(atomic) = direct.poll().unwrap() else {
                        panic!("missing direct frame")
                    };
                    let mut a = atomic.event.frame().unwrap().clone();
                    let mut b = frame.clone();
                    a.quotes.sort_by_key(|q| q.contract.id);
                    b.quotes.sort_by_key(|q| q.contract.id);
                    a.settlements.sort_by_key(|s| s.contract.id);
                    b.settlements.sort_by_key(|s| s.contract.id);
                    assert_eq!(a, b);
                    count += 1;
                }
            }
            DataPoll::End => break,
            DataPoll::Idle => panic!("idle"),
        }
    }
    assert_eq!(count, 5);
    assert!(matches!(direct.poll().unwrap(), DataPoll::End));
}
