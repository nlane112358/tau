use super::{OrderGuard, invalid};
use crate::{
    error::TauError,
    options::{Contract, Frame, Quote, Settlement},
    runtime::{DataBackend, DataPoll, MarketEnvelope, MarketEvent, SnapshotProvenance},
};
use std::collections::BTreeMap;

#[derive(Debug, Clone, Copy)]
pub struct ChainPolicy {
    /// Maximum age at receipt of a boundary, measured from quote exchange time.
    pub max_quote_age_ns: i64,
    pub max_reference_age_ns: i64,
}

#[derive(Clone, Copy)]
struct Reference {
    ts: i64,
    spot: f64,
    rate: f64,
    dividend_yield: f64,
}

/// Single-underlying incremental state. Contract IDs must be stable within this
/// stream; the upstream normaliser is responsible for vendor symbology mapping.
/// Equal exchange timestamps use receipt order; older updates never roll back state.
pub struct OptionsMarketState {
    policy: ChainPolicy,
    order: OrderGuard,
    definitions: BTreeMap<u64, Contract>,
    quotes: BTreeMap<u64, (i64, Quote)>,
    settlements: BTreeMap<u64, Settlement>,
    reference: Option<Reference>,
    last_boundary: Option<i64>,
    latest_observation: Option<i64>,
    failed: bool,
}

impl OptionsMarketState {
    pub fn new(policy: ChainPolicy) -> Result<Self, TauError> {
        if policy.max_quote_age_ns < 0 || policy.max_reference_age_ns < 0 {
            return Err(TauError::InvalidConfig(
                "negative chain freshness limit".into(),
            ));
        }
        Ok(Self {
            policy,
            order: OrderGuard::default(),
            definitions: BTreeMap::new(),
            quotes: BTreeMap::new(),
            settlements: BTreeMap::new(),
            reference: None,
            last_boundary: None,
            latest_observation: None,
            failed: false,
        })
    }

    fn known(&self, c: Contract) -> Result<(), TauError> {
        if self.definitions.get(&c.id) != Some(&c) {
            return Err(invalid("unknown or changed contract definition"));
        }
        Ok(())
    }

    /// Apply a single ordered observation. Only explicit boundaries emit frames.
    /// Errors poison state; restart from an ordered input prefix rather than skip.
    pub fn apply(&mut self, envelope: &MarketEnvelope) -> Result<Option<MarketEvent>, TauError> {
        if self.failed {
            return Err(invalid("chain state failed"));
        }
        let result = self.apply_inner(envelope);
        if result.is_err() {
            self.failed = true;
        }
        result
    }

    fn apply_inner(&mut self, e: &MarketEnvelope) -> Result<Option<MarketEvent>, TauError> {
        self.order.accept(e)?;
        let ts = e.time.exchange_ns;
        match &e.event {
            MarketEvent::InstrumentDefined(c) => {
                if self.definitions.get(&c.id).is_some_and(|old| old != c) {
                    return Err(invalid("changed contract definition"));
                }
                self.definitions.insert(c.id, *c);
            }
            MarketEvent::Reference {
                spot,
                rate,
                dividend_yield,
            } => {
                if self.reference.is_none_or(|r| ts >= r.ts) {
                    self.reference = Some(Reference {
                        ts,
                        spot: *spot,
                        rate: *rate,
                        dividend_yield: *dividend_yield,
                    });
                }
            }
            MarketEvent::Quote(q) => {
                self.known(q.contract)?;
                if self
                    .last_boundary
                    .is_some_and(|t| q.contract.expiry_ns <= t)
                {
                    return Ok(None);
                }
                if self
                    .quotes
                    .get(&q.contract.id)
                    .is_none_or(|(old, _)| ts >= *old)
                {
                    self.quotes.insert(q.contract.id, (ts, *q));
                }
            }
            MarketEvent::Settlement(s) => {
                self.known(s.contract)?;
                if self.last_boundary.is_some_and(|t| ts <= t)
                    || self.settlements.contains_key(&s.contract.id)
                {
                    return Err(invalid("late or duplicate settlement"));
                }
                self.settlements.insert(s.contract.id, *s);
            }
            MarketEvent::ChainBoundary => return self.snapshot(e).map(Some),
            MarketEvent::MarketSnapshot(_) | MarketEvent::ChainSnapshot { .. } => {
                return Err(invalid(
                    "atomic snapshots cannot be mixed with incremental chain inputs",
                ));
            }
            _ => return Ok(None),
        }
        self.latest_observation = Some(self.latest_observation.map_or(ts, |old| old.max(ts)));
        Ok(None)
    }

    fn snapshot(&mut self, e: &MarketEnvelope) -> Result<MarketEvent, TauError> {
        let ts = e.time.exchange_ns;
        let now = e.time.received_ns;
        if self.last_boundary.is_some_and(|old| ts <= old)
            || self.latest_observation.is_some_and(|t| t > ts)
        {
            return Err(invalid(
                "non-increasing boundary or future observation in chain",
            ));
        }
        let reference = self
            .reference
            .ok_or_else(|| invalid("missing underlying reference"))?;
        if now.saturating_sub(reference.ts) > self.policy.max_reference_age_ns {
            return Err(invalid("stale underlying reference"));
        }
        if self
            .settlements
            .values()
            .any(|s| s.contract.expiry_ns != ts)
        {
            return Err(invalid("settlement requires matching expiry boundary"));
        }
        let mut quotes = Vec::new();
        let mut quote_exchange_ns = BTreeMap::new();
        for (&id, &(quote_ts, quote)) in &self.quotes {
            if quote.contract.expiry_ns > ts
                && quote.contract.expiry_ns > now
                && now.saturating_sub(quote_ts) <= self.policy.max_quote_age_ns
            {
                quotes.push(quote);
                quote_exchange_ns.insert(id, quote_ts);
            }
        }
        // OptionsSession deliberately fails closed if an open position has no
        // mark or settlement. Never fabricate an expiry payoff or forward-fill it.
        let settlements = std::mem::take(&mut self.settlements)
            .into_values()
            .collect();
        self.quotes.retain(|_, (_, q)| q.contract.expiry_ns > ts);
        self.last_boundary = Some(ts);
        Ok(MarketEvent::ChainSnapshot {
            frame: Frame {
                ts_ns: ts,
                spot: reference.spot,
                rate: reference.rate,
                dividend_yield: reference.dividend_yield,
                quotes,
                settlements,
            },
            provenance: SnapshotProvenance {
                spot_exchange_ns: reference.ts,
                quote_exchange_ns,
            },
        })
    }

    fn finish(&self) -> Result<(), TauError> {
        if !self.settlements.is_empty() {
            return Err(invalid("unconsumed settlements at end of feed"));
        }
        Ok(())
    }
}

/// Pass raw events through unchanged, replacing each ChainBoundary with a
/// reconstructed snapshot. Sequence, receipt time and Idle/End are preserved.
pub struct ChainFeed<D> {
    source: D,
    state: OptionsMarketState,
    failed: bool,
    ended: bool,
}

impl<D> ChainFeed<D> {
    pub fn new(source: D, policy: ChainPolicy) -> Result<Self, TauError> {
        Ok(Self {
            source,
            state: OptionsMarketState::new(policy)?,
            failed: false,
            ended: false,
        })
    }
}

impl<D: DataBackend> DataBackend for ChainFeed<D> {
    fn poll(&mut self) -> Result<DataPoll, TauError> {
        if self.failed {
            return Err(invalid("chain feed failed"));
        }
        if self.ended {
            return Ok(DataPoll::End);
        }
        let result = (|| match self.source.poll()? {
            DataPoll::Event(mut envelope) => {
                if let Some(snapshot) = self.state.apply(&envelope)? {
                    envelope.event = snapshot;
                }
                Ok(DataPoll::Event(envelope))
            }
            DataPoll::Idle => Ok(DataPoll::Idle),
            DataPoll::End => {
                self.state.finish()?;
                self.ended = true;
                Ok(DataPoll::End)
            }
        })();
        if result.is_err() {
            self.failed = true;
        }
        result
    }
}
