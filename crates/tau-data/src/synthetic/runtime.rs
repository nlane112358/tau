//! Stream synthetic observable frames directly into Tau's common event interface.
use super::{MarketConfig, MarketPath};
use tau::{
    error::TauError,
    runtime::{DataBackend, DataPoll, MarketEnvelope},
};

pub struct Synthetic {
    path: MarketPath,
    sequence: u64,
}

impl Synthetic {
    pub fn new(config: MarketConfig, seed: u64, path_id: u64) -> Result<Self, TauError> {
        Ok(Self {
            path: MarketPath::new(config, seed, path_id)?,
            sequence: 0,
        })
    }
}

impl DataBackend for Synthetic {
    fn poll(&mut self) -> Result<DataPoll, TauError> {
        let Some(frame) = self.path.next_frame()? else {
            return Ok(DataPoll::End);
        };
        self.sequence = self
            .sequence
            .checked_add(1)
            .ok_or_else(|| TauError::FeedError("synthetic sequence overflow".into()))?;
        Ok(DataPoll::Event(MarketEnvelope::snapshot(
            self.sequence,
            frame.into(),
        )))
    }
}

/// Emit the same synthetic market as incremental canonical records. Every
/// observation in a synthetic frame is simultaneous; no latent state exported.
pub struct SyntheticEvents {
    source: Synthetic,
    pending: std::collections::VecDeque<tau::runtime::MarketEvent>,
    known: std::collections::BTreeSet<u64>,
    time: tau::runtime::EventTime,
    sequence: u64,
    failed: bool,
    ended: bool,
}

impl SyntheticEvents {
    pub fn new(config: MarketConfig, seed: u64, path_id: u64) -> Result<Self, TauError> {
        Ok(Self {
            source: Synthetic::new(config, seed, path_id)?,
            pending: Default::default(),
            known: Default::default(),
            time: tau::runtime::EventTime::simultaneous(0),
            sequence: 0,
            failed: false,
            ended: false,
        })
    }
    fn next(&mut self) -> Result<DataPoll, TauError> {
        use tau::runtime::MarketEvent;
        if self.pending.is_empty() {
            let envelope = match self.source.poll()? {
                DataPoll::Event(event) => event,
                DataPoll::End => {
                    self.ended = true;
                    return Ok(DataPoll::End);
                }
                DataPoll::Idle => return Ok(DataPoll::Idle),
            };
            let MarketEvent::MarketSnapshot(frame) = envelope.event else {
                return Err(TauError::FeedError(
                    "expected synthetic atomic frame".into(),
                ));
            };
            self.time = envelope.time;
            for contract in frame
                .quotes
                .iter()
                .map(|q| q.contract)
                .chain(frame.settlements.iter().map(|s| s.contract))
            {
                if self.known.insert(contract.id) {
                    self.pending
                        .push_back(MarketEvent::InstrumentDefined(contract));
                }
            }
            self.pending.push_back(MarketEvent::Reference {
                spot: frame.spot,
                rate: frame.rate,
                dividend_yield: frame.dividend_yield,
            });
            self.pending
                .extend(frame.quotes.into_iter().map(MarketEvent::Quote));
            self.pending
                .extend(frame.settlements.into_iter().map(MarketEvent::Settlement));
            self.pending.push_back(MarketEvent::ChainBoundary);
        }
        let event = self
            .pending
            .pop_front()
            .ok_or_else(|| TauError::FeedError("empty synthetic event buffer".into()))?;
        self.sequence = self
            .sequence
            .checked_add(1)
            .ok_or_else(|| TauError::FeedError("synthetic event sequence overflow".into()))?;
        Ok(DataPoll::Event(MarketEnvelope {
            sequence: self.sequence,
            time: self.time,
            event,
        }))
    }
}

impl DataBackend for SyntheticEvents {
    fn poll(&mut self) -> Result<DataPoll, TauError> {
        if self.failed {
            return Err(TauError::FeedError("synthetic event feed failed".into()));
        }
        if self.ended {
            return Ok(DataPoll::End);
        }
        let result = self.next();
        if result.is_err() {
            self.failed = true;
        }
        result
    }
}
