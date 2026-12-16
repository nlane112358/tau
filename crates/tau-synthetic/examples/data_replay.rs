//! Generate, persist, reconstruct and inspect synthetic options chains.
use tau::{
    data::{
        ChainFeed, ChainPolicy, DataQuery, IngestProgress, JsonlStorage, StorageBackend,
        ingest_batch,
    },
    error::TauError,
    runtime::{DataBackend, DataPoll},
};
use tau_synthetic::{MarketConfig, SyntheticEvents};

fn main() -> Result<(), TauError> {
    let path = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "synthetic-events.jsonl".into());
    let mut store = JsonlStorage::create(&path)?;
    let mut source = SyntheticEvents::new(MarketConfig::default(), 42, 0)?;
    loop {
        match ingest_batch(&mut source, &mut store, 1024)? {
            IngestProgress::Batch(_) => {}
            IngestProgress::End(_) => break,
            IngestProgress::Idle(_) => {
                return Err(TauError::FeedError("unexpected synthetic idle".into()));
            }
        }
    }
    drop(store);
    let store = JsonlStorage::open(&path)?;
    let mut feed = ChainFeed::new(
        store.scan(&DataQuery::all())?,
        ChainPolicy {
            max_quote_age_ns: 0,
            max_reference_age_ns: 0,
        },
    )?;
    println!("ts_ns,spot,contracts,settlements");
    loop {
        match feed.poll()? {
            DataPoll::Event(e) => {
                if let Some(f) = e.event.frame() {
                    println!(
                        "{},{},{},{}",
                        f.ts_ns,
                        f.spot,
                        f.quotes.len(),
                        f.settlements.len()
                    );
                }
            }
            DataPoll::End => break,
            DataPoll::Idle => {
                return Err(TauError::FeedError("unexpected stored feed idle".into()));
            }
        }
    }
    Ok(())
}
