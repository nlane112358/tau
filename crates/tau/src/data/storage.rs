use super::OrderGuard;
use crate::{
    error::TauError,
    runtime::{DataBackend, MarketEnvelope, Replay},
};

/// Half-open receipt-time interval. No reordering or implicit warm-up.
/// Scan the prefix explicitly when reconstructing state at a later start time.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DataQuery {
    start_ns: Option<i64>,
    end_ns: Option<i64>,
}

impl DataQuery {
    pub fn all() -> Self {
        Self::default()
    }
    pub fn received_between(start_ns: i64, end_ns: i64) -> Result<Self, TauError> {
        if start_ns >= end_ns {
            return Err(TauError::InvalidConfig(
                "invalid half-open data query".into(),
            ));
        }
        Ok(Self {
            start_ns: Some(start_ns),
            end_ns: Some(end_ns),
        })
    }
    pub fn contains(&self, event: &MarketEnvelope) -> bool {
        let ts = event.time.received_ns;
        self.start_ns.is_none_or(|start| ts >= start) && self.end_ns.is_none_or(|end| ts < end)
    }
}

/// Append-only, receipt-ordered canonical storage. Separate stores are used for
/// separate underlyings/streams. Readers are independent of the writer.
pub trait StorageBackend {
    type Reader: DataBackend;
    fn append(&mut self, events: &[MarketEnvelope]) -> Result<(), TauError>;
    fn scan(&self, query: &DataQuery) -> Result<Self::Reader, TauError>;
    fn flush(&mut self) -> Result<(), TauError>;
}

#[derive(Default)]
pub struct MemoryStorage {
    events: Vec<MarketEnvelope>,
    order: OrderGuard,
}

impl MemoryStorage {
    pub fn new() -> Self {
        Self::default()
    }
    pub fn len(&self) -> usize {
        self.events.len()
    }
    pub fn is_empty(&self) -> bool {
        self.events.is_empty()
    }
}

impl StorageBackend for MemoryStorage {
    type Reader = Replay;
    fn append(&mut self, events: &[MarketEnvelope]) -> Result<(), TauError> {
        let mut order = self.order;
        for event in events {
            order.accept(event)?;
        }
        self.events.extend_from_slice(events);
        self.order = order;
        Ok(())
    }
    fn scan(&self, query: &DataQuery) -> Result<Self::Reader, TauError> {
        Ok(Replay::new(
            self.events
                .iter()
                .filter(|e| query.contains(e))
                .cloned()
                .collect(),
        ))
    }
    fn flush(&mut self) -> Result<(), TauError> {
        Ok(())
    }
}
