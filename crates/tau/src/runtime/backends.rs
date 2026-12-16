//! Small, purpose-specific interfaces; no network or ML dependencies.
use super::events::*;
use crate::{error::TauError, options::Frame};

/// Idle is not EOF: a live adapter may temporarily have no new data.
pub enum DataPoll {
    Event(MarketEnvelope),
    Idle,
    End,
}

pub trait DataBackend {
    fn poll(&mut self) -> Result<DataPoll, TauError>;
}

pub trait ExecutionBackend {
    fn account(&self) -> Account;
    /// Apply market information and return execution/account events before the strategy sees it.
    fn on_market(&mut self, event: &MarketEnvelope) -> Result<Vec<ExecutionEvent>, TauError>;
    fn submit(&mut self, order: OrderRequest) -> Result<Vec<ExecutionEvent>, TauError>;
    fn cancel(&mut self, id: OrderId) -> Result<Vec<ExecutionEvent>, TauError>;
    /// End-of-feed policy. Live adapters must not silently abandon open orders.
    fn finish(&mut self) -> Result<Vec<ExecutionEvent>, TauError>;
}

/// Strategy receives only the current causal observation and current account.
/// No feed handle, future data, clock access or broker handle is provided.
pub struct Context<'a> {
    pub market: &'a MarketEnvelope,
    pub account: &'a Account,
    pub frame: Option<&'a Frame>,
    /// Execution/account updates applied before this strategy callback.
    pub execution_events: &'a [ExecutionEvent],
}

pub trait Strategy {
    fn on_event(&mut self, ctx: &Context<'_>) -> Result<Vec<Intent>, TauError>;
}

pub trait RiskBackend {
    /// RiskBreach means reject this order; other errors stop the runtime.
    fn check(&mut self, ctx: &Context<'_>, order: &OrderRequest) -> Result<(), TauError>;
}

/// A caller can implement a durable append-only sink. Returning an error stops
/// further processing. This interface does not promise crash-atomic execution.
pub trait Journal {
    fn append(&mut self, record: Record) -> Result<(), TauError>;
}

#[derive(Debug, Default)]
pub struct MemoryJournal {
    records: Vec<Record>,
}

impl MemoryJournal {
    pub fn records(&self) -> &[Record] {
        &self.records
    }
    pub fn into_records(self) -> Vec<Record> {
        self.records
    }
}

impl Journal for MemoryJournal {
    fn append(&mut self, record: Record) -> Result<(), TauError> {
        self.records.push(record);
        Ok(())
    }
}

/// Replay in recorded receipt order, not exchange-time order.
pub struct Replay {
    events: std::vec::IntoIter<MarketEnvelope>,
}

impl Replay {
    pub fn new(events: Vec<MarketEnvelope>) -> Self {
        Self {
            events: events.into_iter(),
        }
    }

    pub fn from_records(records: &[Record]) -> Self {
        Self::new(
            records
                .iter()
                .filter_map(|r| match &r.event {
                    Event::MarketReceived(e) => Some(e.clone()),
                    _ => None,
                })
                .collect(),
        )
    }
}

impl DataBackend for Replay {
    fn poll(&mut self) -> Result<DataPoll, TauError> {
        Ok(self.events.next().map_or(DataPoll::End, DataPoll::Event))
    }
}

// Dynamic dispatch is opt-in at a configuration boundary; concrete types use
// the same generic runtime with no virtual dispatch.
impl<T: DataBackend + ?Sized> DataBackend for Box<T> {
    fn poll(&mut self) -> Result<DataPoll, TauError> {
        (**self).poll()
    }
}
impl<T: ExecutionBackend + ?Sized> ExecutionBackend for Box<T> {
    fn account(&self) -> Account {
        (**self).account()
    }
    fn on_market(&mut self, event: &MarketEnvelope) -> Result<Vec<ExecutionEvent>, TauError> {
        (**self).on_market(event)
    }
    fn submit(&mut self, order: OrderRequest) -> Result<Vec<ExecutionEvent>, TauError> {
        (**self).submit(order)
    }
    fn cancel(&mut self, id: OrderId) -> Result<Vec<ExecutionEvent>, TauError> {
        (**self).cancel(id)
    }
    fn finish(&mut self) -> Result<Vec<ExecutionEvent>, TauError> {
        (**self).finish()
    }
}
impl<T: Strategy + ?Sized> Strategy for Box<T> {
    fn on_event(&mut self, ctx: &Context<'_>) -> Result<Vec<Intent>, TauError> {
        (**self).on_event(ctx)
    }
}
impl<T: RiskBackend + ?Sized> RiskBackend for Box<T> {
    fn check(&mut self, ctx: &Context<'_>, order: &OrderRequest) -> Result<(), TauError> {
        (**self).check(ctx, order)
    }
}
impl<T: Journal + ?Sized> Journal for Box<T> {
    fn append(&mut self, record: Record) -> Result<(), TauError> {
        (**self).append(record)
    }
}
