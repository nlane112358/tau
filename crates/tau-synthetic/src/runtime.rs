//! Stream synthetic observable frames directly into Tau's common event interface.
use crate::{MarketConfig, MarketPath};
use tau::{error::TauError, runtime::{DataBackend, DataPoll, MarketEnvelope}};

pub struct Synthetic {
    path: MarketPath,
    sequence: u64,
}

impl Synthetic {
    pub fn new(config: MarketConfig, seed: u64, path_id: u64) -> Result<Self, TauError> {
        Ok(Self { path: MarketPath::new(config, seed, path_id)?, sequence: 0 })
    }
}

impl DataBackend for Synthetic {
    fn poll(&mut self) -> Result<DataPoll, TauError> {
        let Some(frame) = self.path.next_frame()? else { return Ok(DataPoll::End); };
        self.sequence = self.sequence.checked_add(1).ok_or_else(|| TauError::FeedError("synthetic sequence overflow".into()))?;
        Ok(DataPoll::Event(MarketEnvelope::snapshot(self.sequence, frame.into())))
    }
}
