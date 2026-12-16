use super::{OrderGuard, StorageBackend};
use crate::{
    error::TauError,
    runtime::{DataBackend, DataPoll, MarketEnvelope},
};

/// Provider adapters decode a record into a canonical event. A provider with
/// multi-event records can flatten them in its input iterator. Never sort by
/// exchange time or invent availability timestamps in the generic adapter.
pub trait IngestionBackend {
    type Record;
    fn decode(&mut self, record: Self::Record) -> Result<MarketEnvelope, TauError>;
}

#[derive(Default)]
pub struct CanonicalIngestion;
impl IngestionBackend for CanonicalIngestion {
    type Record = MarketEnvelope;
    fn decode(&mut self, record: Self::Record) -> Result<MarketEnvelope, TauError> {
        Ok(record)
    }
}

/// Finite streaming adapter, without a whole-file allocation. Fail-stop after
/// an invalid record: do not continue past a missing market observation.
pub struct DecodeFeed<I, D> {
    records: I,
    decoder: D,
    order: OrderGuard,
    failed: bool,
    ended: bool,
}

impl<I, D> DecodeFeed<I, D> {
    pub fn new(records: I, decoder: D) -> Self {
        Self {
            records,
            decoder,
            order: OrderGuard::default(),
            failed: false,
            ended: false,
        }
    }
}

impl<I, D> DataBackend for DecodeFeed<I, D>
where
    D: IngestionBackend,
    I: Iterator<Item = Result<D::Record, TauError>>,
{
    fn poll(&mut self) -> Result<DataPoll, TauError> {
        if self.failed {
            return Err(TauError::FeedError("decoder failed".into()));
        }
        if self.ended {
            return Ok(DataPoll::End);
        }
        let Some(record) = self.records.next() else {
            self.ended = true;
            return Ok(DataPoll::End);
        };
        let result = record.and_then(|r| self.decoder.decode(r)).and_then(|e| {
            self.order.accept(&e)?;
            Ok(DataPoll::Event(e))
        });
        if result.is_err() {
            self.failed = true;
        }
        result
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IngestProgress {
    Batch(usize),
    Idle(usize),
    End(usize),
}

/// Transfer at most `limit` events, preserving Idle versus End. On any error
/// abort this ingestion run: the feed may already have advanced. Successful
/// batches are flushed; use an immutable source to restart into a new store.
pub fn ingest_batch<D: DataBackend, S: StorageBackend>(
    source: &mut D,
    store: &mut S,
    limit: usize,
) -> Result<IngestProgress, TauError> {
    if limit == 0 {
        return Err(TauError::InvalidConfig("zero ingestion batch limit".into()));
    }
    let mut events = Vec::with_capacity(limit.min(4096));
    let progress = loop {
        if events.len() == limit {
            break IngestProgress::Batch(events.len());
        }
        match source.poll()? {
            DataPoll::Event(event) => events.push(event),
            DataPoll::Idle => break IngestProgress::Idle(events.len()),
            DataPoll::End => break IngestProgress::End(events.len()),
        }
    };
    store.append(&events)?;
    store.flush()?;
    Ok(progress)
}

/// Strict, headerless numeric CSV exchange format for normalised option feeds.
/// Not a general CSV parser (no quoting), nor a direct vendor DBN decoder.
#[derive(Default)]
pub struct CsvIngestion;

impl IngestionBackend for CsvIngestion {
    type Record = String;
    fn decode(&mut self, record: String) -> Result<MarketEnvelope, TauError> {
        use crate::{
            options::{Contract, Quote, Settlement},
            runtime::{EventTime, MarketEvent},
            vol::OptionKind,
        };
        fn bad() -> TauError {
            TauError::InvalidMarketData("invalid normalised CSV record".into())
        }
        fn parse<T: std::str::FromStr>(s: &str) -> Result<T, TauError> {
            s.parse().map_err(|_| bad())
        }
        fn contract(fields: &[&str]) -> Result<Contract, TauError> {
            if fields.len() != 5 {
                return Err(bad());
            }
            Ok(Contract {
                id: parse(fields[0])?,
                strike: parse(fields[1])?,
                expiry_ns: parse(fields[2])?,
                kind: match fields[3] {
                    "C" => OptionKind::Call,
                    "P" => OptionKind::Put,
                    _ => return Err(bad()),
                },
                multiplier: parse(fields[4])?,
            })
        }
        let f: Vec<_> = record.trim().split(',').map(str::trim).collect();
        if f.len() < 5 {
            return Err(bad());
        }
        let sequence = parse(f[0])?;
        let time = EventTime {
            exchange_ns: parse(f[1])?,
            available_ns: parse(f[2])?,
            received_ns: parse(f[3])?,
        };
        let args = &f[5..];
        let event = match (f[4], args) {
            ("definition", a) => MarketEvent::InstrumentDefined(contract(a)?),
            ("quote", a) if a.len() == 9 => MarketEvent::Quote(Quote {
                contract: contract(&a[..5])?,
                bid: parse(a[5])?,
                ask: parse(a[6])?,
                bid_size: parse(a[7])?,
                ask_size: parse(a[8])?,
            }),
            ("settlement", a) if a.len() == 6 => MarketEvent::Settlement(Settlement {
                contract: contract(&a[..5])?,
                payoff: parse(a[5])?,
            }),
            ("reference", [spot, rate, dividend]) => MarketEvent::Reference {
                spot: parse(spot)?,
                rate: parse(rate)?,
                dividend_yield: parse(dividend)?,
            },
            ("trade", [id, price, quantity]) => MarketEvent::Trade {
                contract_id: parse(id)?,
                price: parse(price)?,
                quantity: parse(quantity)?,
            },
            ("boundary", []) => MarketEvent::ChainBoundary,
            ("timer", []) => MarketEvent::Timer,
            _ => return Err(bad()),
        };
        let envelope = MarketEnvelope {
            sequence,
            time,
            event,
        };
        super::validate_event(&envelope)?;
        Ok(envelope)
    }
}
