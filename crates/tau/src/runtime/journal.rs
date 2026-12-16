//! Optional streaming JSON Lines journal. No implicit restart or live recovery.
use super::{Journal, Record};
use crate::error::TauError;
use std::{
    fs::{File, OpenOptions},
    io::{BufRead, BufReader, BufWriter, Write},
    path::Path,
};

fn io_error(e: impl std::fmt::Display) -> TauError {
    TauError::FeedError(format!("event journal: {e}"))
}

pub struct FileJournal {
    writer: BufWriter<File>,
}

impl FileJournal {
    /// Refuses to overwrite an existing journal. Flushes every record; optional
    /// explicit sync is available, but broker actions and disk are not atomic.
    pub fn create(path: impl AsRef<Path>) -> Result<Self, TauError> {
        let file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(path)
            .map_err(io_error)?;
        Ok(Self {
            writer: BufWriter::new(file),
        })
    }

    pub fn sync(&mut self) -> Result<(), TauError> {
        self.writer.flush().map_err(io_error)?;
        self.writer.get_ref().sync_all().map_err(io_error)
    }
}

impl Journal for FileJournal {
    fn append(&mut self, record: Record) -> Result<(), TauError> {
        serde_json::to_writer(&mut self.writer, &record).map_err(io_error)?;
        self.writer.write_all(b"\n").map_err(io_error)?;
        self.writer.flush().map_err(io_error)
    }
}

/// Read a journal and validate contiguous journal sequence numbers. A partial
/// final record is an error. A valid prefix without Ended is not a completed run.
pub fn read_records(path: impl AsRef<Path>) -> Result<Vec<Record>, TauError> {
    let reader = BufReader::new(File::open(path).map_err(io_error)?);
    let mut records = Vec::new();
    let mut expected = 1u64;
    for line in reader.lines() {
        let record: Record = serde_json::from_str(&line.map_err(io_error)?).map_err(io_error)?;
        if record.sequence != expected {
            return Err(io_error("non-contiguous sequence"));
        }
        expected = expected
            .checked_add(1)
            .ok_or_else(|| io_error("sequence overflow"))?;
        records.push(record);
    }
    Ok(records)
}
