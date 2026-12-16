//! Vendor-independent market data. One ordered stream represents one underlying.
mod chain;
mod ingestion;
#[cfg(feature = "data-json")]
mod jsonl;
mod storage;

pub use chain::{ChainFeed, ChainPolicy, OptionsMarketState};
pub use ingestion::{
    CanonicalIngestion, CsvIngestion, DecodeFeed, IngestProgress, IngestionBackend, ingest_batch,
};
#[cfg(feature = "data-json")]
pub use jsonl::{JsonlReader, JsonlStorage};
pub use storage::{DataQuery, MemoryStorage, StorageBackend};

use crate::{
    error::TauError,
    options::{Contract, Quote, Settlement},
    runtime::{MarketEnvelope, MarketEvent},
};

fn invalid(message: &str) -> TauError {
    TauError::InvalidMarketData(message.into())
}

fn valid_contract(c: Contract) -> bool {
    c.strike.is_finite() && c.strike > 0.0 && c.multiplier > 0
}

fn valid_quote(q: Quote, ts: i64) -> bool {
    valid_contract(q.contract)
        && q.contract.expiry_ns > ts
        && q.bid.is_finite()
        && q.ask.is_finite()
        && q.bid >= 0.0
        && q.ask > 0.0
        && q.bid <= q.ask
}

fn valid_settlement(s: Settlement, ts: i64) -> bool {
    valid_contract(s.contract)
        && s.contract.expiry_ns == ts
        && s.payoff.is_finite()
        && s.payoff >= 0.0
}

fn valid_reference(spot: f64, rate: f64, dividend_yield: f64) -> bool {
    spot.is_finite() && spot > 0.0 && rate.is_finite() && dividend_yield.is_finite()
}

/// Validate canonical records before persistence or state mutation. This is
/// structural validation, not a guarantee of exchange data quality.
pub fn validate_event(e: &MarketEnvelope) -> Result<(), TauError> {
    e.validate_time()?;
    let ts = e.time.exchange_ns;
    let valid = match &e.event {
        MarketEvent::InstrumentDefined(c) => valid_contract(*c),
        MarketEvent::Quote(q) => valid_quote(*q, ts),
        MarketEvent::Trade {
            price, quantity, ..
        } => price.is_finite() && *price > 0.0 && *quantity > 0,
        MarketEvent::Reference {
            spot,
            rate,
            dividend_yield,
        } => valid_reference(*spot, *rate, *dividend_yield),
        MarketEvent::Settlement(s) => valid_settlement(*s, ts),
        MarketEvent::ModelPrediction { model_id, values } => {
            !model_id.trim().is_empty() && values.iter().all(|x| x.is_finite())
        }
        MarketEvent::Timer | MarketEvent::ChainBoundary => true,
        MarketEvent::MarketSnapshot(f) | MarketEvent::ChainSnapshot { frame: f, .. } => {
            let mut ids = std::collections::BTreeSet::new();
            valid_reference(f.spot, f.rate, f.dividend_yield)
                && f.quotes
                    .iter()
                    .all(|q| valid_quote(*q, ts) && ids.insert(q.contract.id))
                && f.settlements
                    .iter()
                    .all(|s| valid_settlement(*s, ts) && ids.insert(s.contract.id))
        }
    };
    if !valid {
        return Err(invalid("invalid canonical market event"));
    }
    Ok(())
}

#[derive(Clone, Copy, Default)]
pub(crate) struct OrderGuard(Option<(u64, i64)>);

impl OrderGuard {
    fn accept(&mut self, e: &MarketEnvelope) -> Result<(), TauError> {
        validate_event(e)?;
        if self
            .0
            .is_some_and(|(seq, ts)| e.sequence <= seq || e.time.received_ns < ts)
        {
            return Err(invalid("non-increasing sequence or receipt time"));
        }
        self.0 = Some((e.sequence, e.time.received_ns));
        Ok(())
    }
}
