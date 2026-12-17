use tau::{
    error::TauError,
    runtime::{DataBackend, DataPoll, MarketEnvelope},
};

/// Receipt-only observation from IBKR. No exchange or availability timestamp
/// is implied, and a price/size tick is not an executable quote or frame.
#[derive(Debug, Clone, PartialEq)]
pub struct IbkrTick {
    pub received_ns: i64,
    pub conid: i32,
    pub kind: String,
    pub price: Option<f64>,
    pub size: Option<f64>,
    pub payload: String,
}

/// Shared acquisition vocabulary. Raw data and canonical events are separate
/// variants so callers must explicitly handle the normalisation boundary.
#[derive(Debug, Clone, PartialEq)]
pub enum SourceRecord {
    Canonical(MarketEnvelope),
    IbkrTick(IbkrTick),
}

impl SourceRecord {
    pub fn received_ns(&self) -> i64 {
        match self {
            Self::Canonical(event) => event.time.received_ns,
            Self::IbkrTick(tick) => tick.received_ns,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum SourcePoll {
    Record(SourceRecord),
    /// No observation is currently ready; the source may produce more later.
    Idle,
    /// The source is exhausted or has been closed.
    End,
}

/// Synchronous acquisition contract shared by live and replay providers.
/// Transport failures are errors, not clean EOF. Canonical runtime consumers
/// should continue to use `DataBackend`, which accepts only `MarketEnvelope`.
pub trait DataSource {
    fn poll_record(&mut self) -> Result<SourcePoll, TauError>;
}

// All existing canonical feeds, including Synthetic and SyntheticEvents,
// automatically implement the acquisition interface without changing runtime.
impl<D: DataBackend + ?Sized> DataSource for D {
    fn poll_record(&mut self) -> Result<SourcePoll, TauError> {
        Ok(match self.poll()? {
            DataPoll::Event(event) => SourcePoll::Record(SourceRecord::Canonical(event)),
            DataPoll::Idle => SourcePoll::Idle,
            DataPoll::End => SourcePoll::End,
        })
    }
}
