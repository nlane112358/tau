//! Shared event vocabulary. All timestamps are signed UTC nanoseconds.
use crate::options::{Basket, Contract, Frame, Outcome, Quote, Report, Settlement};
use std::collections::BTreeMap;

/// Exchange time is when the observation occurred; availability is the earliest
/// time the observation may be used; receipt is when this runtime sees it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct EventTime {
    pub exchange_ns: i64,
    pub available_ns: i64,
    pub received_ns: i64,
}

impl EventTime {
    pub fn simultaneous(ts_ns: i64) -> Self {
        Self {
            exchange_ns: ts_ns,
            available_ns: ts_ns,
            received_ns: ts_ns,
        }
    }

    pub fn is_valid(self) -> bool {
        self.exchange_ns <= self.available_ns && self.available_ns <= self.received_ns
    }
}

/// Snapshot is the atomic executable observation for the initial options adapter.
/// Other messages are informational; standalone quotes/settlements do not mutate
/// the options account. A feed must assemble complete executable frames itself.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum MarketEvent {
    InstrumentDefined(Contract),
    Quote(Quote),
    Trade {
        contract_id: u64,
        price: f64,
        quantity: u32,
    },
    MarketSnapshot(Frame),
    /// Point-in-time reference inputs (one underlying per stream).
    Reference {
        spot: f64,
        rate: f64,
        dividend_yield: f64,
    },
    /// Explicit exchange-time snapshot boundary, not a wall-clock timer.
    ChainBoundary,
    /// Reconstructed frame with independent exchange times for execution safety.
    ChainSnapshot {
        frame: Frame,
        provenance: SnapshotProvenance,
    },
    ModelPrediction {
        model_id: String,
        values: Vec<f64>,
    },
    Settlement(Settlement),
    Timer,
}

#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct SnapshotProvenance {
    pub spot_exchange_ns: i64,
    pub quote_exchange_ns: BTreeMap<u64, i64>,
}

impl MarketEvent {
    pub fn frame(&self) -> Option<&Frame> {
        match self {
            Self::MarketSnapshot(frame) | Self::ChainSnapshot { frame, .. } => Some(frame),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct MarketEnvelope {
    /// Strictly increasing across the merged feed, including equal receipt times.
    pub sequence: u64,
    pub time: EventTime,
    pub event: MarketEvent,
}

impl MarketEnvelope {
    /// Structural validation shared by storage, chain reconstruction and runtime.
    pub fn validate_time(&self) -> Result<(), crate::error::TauError> {
        let invalid = || {
            crate::error::TauError::InvalidMarketData(
                "invalid event timestamps or snapshot provenance".into(),
            )
        };
        if !self.time.is_valid() {
            return Err(invalid());
        }
        if let Some(frame) = self.event.frame() {
            if frame.ts_ns != self.time.exchange_ns {
                return Err(invalid());
            }
        }
        if let MarketEvent::ChainSnapshot { frame, provenance } = &self.event {
            if provenance.spot_exchange_ns > frame.ts_ns
                || provenance.quote_exchange_ns.len() != frame.quotes.len()
                || frame.quotes.iter().any(|q| {
                    provenance
                        .quote_exchange_ns
                        .get(&q.contract.id)
                        .is_none_or(|&t| t > frame.ts_ns)
                })
            {
                return Err(invalid());
            }
        }
        Ok(())
    }

    pub fn snapshot(sequence: u64, frame: Frame) -> Self {
        Self {
            sequence,
            time: EventTime::simultaneous(frame.ts_ns),
            event: MarketEvent::MarketSnapshot(frame),
        }
    }
}

pub type OrderId = u64;

#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum Intent {
    Submit(Basket),
    Cancel(OrderId),
}

#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct OrderRequest {
    pub id: OrderId,
    pub decision_ns: i64,
    pub basket: Basket,
}

/// Transport-independent account view; execution owns authoritative accounting.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Account {
    pub cash: f64,
    pub hedge_units: f64,
    pub positions: BTreeMap<u64, i32>,
    pub pending: Vec<OrderId>,
}

#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum ExecutionEvent {
    OrderAccepted(OrderId),
    OrderFilled { id: OrderId, outcome: Outcome },
    OrderRejected { id: OrderId, reason: String },
    OrderCancelled(OrderId),
    CancelRejected { id: OrderId, reason: String },
    AccountMarked(Report),
    RiskBreach(String),
}

/// Inputs and outputs are distinct: replay consumes only MarketReceived records,
/// never orders/fills emitted by a previous execution of the strategy.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum Event {
    Started {
        run_id: String,
        model_id: Option<String>,
        account: Account,
    },
    MarketReceived(MarketEnvelope),
    Intent(Intent),
    OrderSubmitted(OrderRequest),
    RiskRejected {
        id: OrderId,
        reason: String,
    },
    Execution(ExecutionEvent),
    Failed(String),
    Ended,
}

#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Record {
    pub sequence: u64,
    pub decision_ns: Option<i64>,
    pub event: Event,
}
