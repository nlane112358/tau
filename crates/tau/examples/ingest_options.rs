//! Convert strict normalised CSV into an append-only canonical market archive.
use std::{
    fs::File,
    io::{BufRead, BufReader},
};
use tau::{
    data::{CsvIngestion, DecodeFeed, IngestProgress, JsonlStorage, ingest_batch},
    error::TauError,
};

fn main() -> Result<(), TauError> {
    let args: Vec<_> = std::env::args().collect();
    if args.len() != 3 {
        return Err(TauError::InvalidConfig(
            "usage: ingest_options INPUT.csv OUTPUT.jsonl".into(),
        ));
    }
    let file = File::open(&args[1]).map_err(|e| TauError::FeedError(e.to_string()))?;
    let lines = BufReader::new(file)
        .lines()
        .map(|r| r.map_err(|e| TauError::FeedError(e.to_string())));
    let mut source = DecodeFeed::new(lines, CsvIngestion);
    let mut store = JsonlStorage::create(&args[2])?;
    let mut total = 0usize;
    loop {
        match ingest_batch(&mut source, &mut store, 1024)? {
            IngestProgress::Batch(n) => total += n,
            IngestProgress::End(n) => {
                total += n;
                break;
            }
            IngestProgress::Idle(_) => {
                return Err(TauError::FeedError("unexpected CSV idle".into()));
            }
        }
    }
    println!("ingested {total} events");
    Ok(())
}
