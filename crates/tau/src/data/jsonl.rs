//! Canonical JSON Lines storage, schema version 1. Raw DBN remains vendor-owned.
use super::{DataQuery, OrderGuard, StorageBackend};
use crate::{
    error::TauError,
    runtime::{DataBackend, DataPoll, MarketEnvelope},
};
use std::{
    fs::{File, OpenOptions},
    io::{BufRead, BufReader, Read, Write},
    path::{Path, PathBuf},
};

const HEADER: &[u8] = b"TAU-MARKET-JSONL-1\n";
const MAX_LINE: u64 = 64 * 1024 * 1024;

fn io_error(e: impl std::fmt::Display) -> TauError {
    TauError::FeedError(format!("market storage: {e}"))
}

/// Single writer, append-only. Create refuses overwrite. Open is read-only.
/// Successful writes are synced on flush; a failed write poisons the writer.
/// Not a transactional database: an interrupted append can leave a partial tail.
pub struct JsonlStorage {
    path: PathBuf,
    writer: Option<File>,
    order: OrderGuard,
    failed: bool,
}

impl JsonlStorage {
    pub fn create(path: impl AsRef<Path>) -> Result<Self, TauError> {
        let path = path.as_ref().to_path_buf();
        let mut writer = OpenOptions::new()
            .create_new(true)
            .write(true)
            .open(&path)
            .map_err(io_error)?;
        writer.write_all(HEADER).map_err(io_error)?;
        Ok(Self {
            path,
            writer: Some(writer),
            order: OrderGuard::default(),
            failed: false,
        })
    }
    pub fn open(path: impl AsRef<Path>) -> Result<Self, TauError> {
        let path = path.as_ref().to_path_buf();
        JsonlReader::open(&path, DataQuery::all())?;
        Ok(Self {
            path,
            writer: None,
            order: OrderGuard::default(),
            failed: false,
        })
    }
}

impl StorageBackend for JsonlStorage {
    type Reader = JsonlReader;
    fn append(&mut self, events: &[MarketEnvelope]) -> Result<(), TauError> {
        if self.failed {
            return Err(io_error("writer failed"));
        }
        let writer = self
            .writer
            .as_mut()
            .ok_or_else(|| io_error("store is read-only"))?;
        let mut order = self.order;
        for event in events {
            order.accept(event)?;
        }
        // Pre-encode one bounded batch so validation errors cannot write a prefix.
        let mut bytes = Vec::new();
        for event in events {
            let line = serde_json::to_vec(event).map_err(io_error)?;
            if line.len() as u64 >= MAX_LINE {
                return Err(io_error("record too large"));
            }
            bytes.extend(line);
            bytes.push(b'\n');
        }
        if let Err(e) = writer.write_all(&bytes) {
            self.failed = true;
            return Err(io_error(e));
        }
        self.order = order;
        Ok(())
    }
    fn scan(&self, query: &DataQuery) -> Result<Self::Reader, TauError> {
        if self.failed {
            return Err(io_error("writer failed"));
        }
        JsonlReader::open(&self.path, *query)
    }
    fn flush(&mut self) -> Result<(), TauError> {
        if self.failed {
            return Err(io_error("writer failed"));
        }
        if let Some(writer) = &mut self.writer {
            if let Err(e) = writer.sync_all() {
                self.failed = true;
                return Err(io_error(e));
            }
        }
        Ok(())
    }
}

/// Streaming scan over a fixed byte prefix captured at open. Subsequent appends
/// are not visible. External file modification and concurrent writers unsupported.
pub struct JsonlReader {
    reader: BufReader<std::io::Take<File>>,
    query: DataQuery,
    order: OrderGuard,
    line: Vec<u8>,
    failed: bool,
    ended: bool,
}

impl JsonlReader {
    pub fn open(path: impl AsRef<Path>, query: DataQuery) -> Result<Self, TauError> {
        let file = File::open(path).map_err(io_error)?;
        let len = file.metadata().map_err(io_error)?.len();
        let mut reader = BufReader::new(file.take(len));
        let mut header = vec![0; HEADER.len()];
        reader.read_exact(&mut header).map_err(io_error)?;
        if header != HEADER {
            return Err(io_error("unsupported storage schema"));
        }
        Ok(Self {
            reader,
            query,
            order: OrderGuard::default(),
            line: Vec::new(),
            failed: false,
            ended: false,
        })
    }

    fn next_record(&mut self) -> Result<DataPoll, TauError> {
        loop {
            self.line.clear();
            let n = (&mut self.reader)
                .take(MAX_LINE)
                .read_until(b'\n', &mut self.line)
                .map_err(io_error)?;
            if n == 0 {
                if self.reader.get_ref().limit() != 0 {
                    return Err(io_error("file truncated during scan"));
                }
                self.ended = true;
                return Ok(DataPoll::End);
            }
            if self.line.last() != Some(&b'\n') {
                return Err(io_error("truncated or oversized record"));
            }
            let event: MarketEnvelope = serde_json::from_slice(&self.line).map_err(io_error)?;
            self.order.accept(&event)?;
            if self.query.contains(&event) {
                return Ok(DataPoll::Event(event));
            }
        }
    }
}

impl DataBackend for JsonlReader {
    fn poll(&mut self) -> Result<DataPoll, TauError> {
        if self.failed {
            return Err(io_error("reader failed"));
        }
        if self.ended {
            return Ok(DataPoll::End);
        }
        let result = self.next_record();
        if result.is_err() {
            self.failed = true;
        }
        result
    }
}
