//! Bridge the existing OptionsSession accounting into the generic runtime.
use super::{
    Account, Context, ExecutionBackend, ExecutionEvent, MarketEnvelope, MarketEvent, OrderId,
    OrderRequest, RiskBackend,
};
use crate::{
    error::TauError,
    options::{Execution, Limits, OptionsSession, Outcome},
};
use std::collections::BTreeSet;

pub struct SimulatedBroker {
    session: OptionsSession,
    pending: Option<OrderRequest>,
    decision_ns: Option<i64>,
}

impl SimulatedBroker {
    pub fn new(cash: f64, execution: Execution, limits: Limits) -> Result<Self, TauError> {
        Ok(Self {
            session: OptionsSession::new(cash, execution, limits)?,
            pending: None,
            decision_ns: None,
        })
    }
}

impl ExecutionBackend for SimulatedBroker {
    fn account(&self) -> Account {
        let p = self.session.portfolio();
        Account {
            cash: p.cash(),
            hedge_units: p.hedge_units(),
            positions: p.positions().clone(),
            pending: self.pending.iter().map(|o| o.id).collect(),
        }
    }

    fn on_market(&mut self, event: &MarketEnvelope) -> Result<Vec<ExecutionEvent>, TauError> {
        self.decision_ns = Some(event.time.received_ns);
        let Some(frame) = event.event.frame() else {
            return Ok(vec![]);
        };
        let mut events = vec![];
        // A later *receipt* is not enough: a delayed quote observed before the
        // order's decision time cannot serve as a simulated fill.
        let eligible = self
            .pending
            .as_ref()
            .is_some_and(|o| frame.ts_ns > o.decision_ns);
        let attempted = if eligible { self.pending.take() } else { None };
        let submitted = if let Some(order) = attempted {
            let fresh = match &event.event {
                MarketEvent::ChainSnapshot { provenance, .. } => {
                    (order.basket.hedge_units == 0.0
                        || provenance.spot_exchange_ns > order.decision_ns)
                        && order.basket.legs.iter().all(|leg| {
                            provenance
                                .quote_exchange_ns
                                .get(&leg.contract_id)
                                .is_some_and(|&t| t > order.decision_ns)
                        })
                }
                _ => true,
            };
            if !fresh {
                events.push(ExecutionEvent::OrderRejected {
                    id: order.id,
                    reason: "missing or pre-decision execution quote".into(),
                });
                None
            } else {
                match self.session.submit(order.basket) {
                    Ok(()) => Some(order.id),
                    Err(TauError::BrokerError(reason)) => {
                        events.push(ExecutionEvent::OrderRejected {
                            id: order.id,
                            reason,
                        });
                        None
                    }
                    Err(e) => return Err(e),
                }
            }
        } else {
            None
        };
        let report = self.session.advance(frame.clone())?;
        match (submitted, &report.outcome) {
            (Some(id), Outcome::Filled { .. }) => events.push(ExecutionEvent::OrderFilled {
                id,
                outcome: report.outcome.clone(),
            }),
            (Some(id), Outcome::Rejected(reason)) => events.push(ExecutionEvent::OrderRejected {
                id,
                reason: reason.clone(),
            }),
            (None, Outcome::NoOrder) => {}
            _ => {
                return Err(TauError::BrokerError(
                    "unexpected simulated order outcome".into(),
                ));
            }
        }
        if report.risk_breach {
            events.push(ExecutionEvent::RiskBreach(
                "portfolio limits exceeded at current marks".into(),
            ));
        }
        events.push(ExecutionEvent::AccountMarked(report));
        Ok(events)
    }

    fn submit(&mut self, order: OrderRequest) -> Result<Vec<ExecutionEvent>, TauError> {
        if self.pending.is_some() || self.decision_ns != Some(order.decision_ns) {
            return Ok(vec![ExecutionEvent::OrderRejected {
                id: order.id,
                reason: "pending order or invalid decision time".into(),
            }]);
        }
        // Reuse OptionsSession validation, but hold the request outside it until
        // the first strictly post-decision exchange observation arrives.
        match self.session.submit(order.basket.clone()) {
            Ok(()) => {
                let _ = self.session.cancel_pending();
                let id = order.id;
                self.pending = Some(order);
                Ok(vec![ExecutionEvent::OrderAccepted(id)])
            }
            Err(TauError::BrokerError(reason)) => Ok(vec![ExecutionEvent::OrderRejected {
                id: order.id,
                reason,
            }]),
            Err(e) => Err(e),
        }
    }

    fn cancel(&mut self, id: OrderId) -> Result<Vec<ExecutionEvent>, TauError> {
        if self.pending.as_ref().is_some_and(|o| o.id == id) {
            self.pending = None;
            Ok(vec![ExecutionEvent::OrderCancelled(id)])
        } else {
            Ok(vec![ExecutionEvent::CancelRejected {
                id,
                reason: "no matching pending order".into(),
            }])
        }
    }

    fn finish(&mut self) -> Result<Vec<ExecutionEvent>, TauError> {
        Ok(self
            .pending
            .take()
            .map(|o| vec![ExecutionEvent::OrderCancelled(o.id)])
            .unwrap_or_default())
    }
}

/// Independent pre-trade check. Estimated using the observed quote; the simulated
/// broker independently rechecks limits, price and liquidity at actual execution.
/// Neither check is an exchange margin model.
pub struct OptionsRisk {
    limits: Limits,
    execution: Execution,
}

impl OptionsRisk {
    pub fn new(limits: Limits, execution: Execution) -> Result<Self, TauError> {
        if !limits.min_cash.is_finite()
            || !limits.max_abs_hedge_notional.is_finite()
            || limits.max_abs_hedge_notional < 0.0
            || !execution.fee_per_contract.is_finite()
            || execution.fee_per_contract < 0.0
            || !(0.0..10_000.0).contains(&execution.hedge_half_spread_bps)
        {
            return Err(TauError::InvalidConfig(
                "invalid options risk configuration".into(),
            ));
        }
        Ok(Self { limits, execution })
    }
}

fn deny(reason: &str) -> TauError {
    TauError::RiskBreach(reason.into())
}

impl RiskBackend for OptionsRisk {
    fn check(&mut self, ctx: &Context<'_>, order: &OrderRequest) -> Result<(), TauError> {
        let f = ctx.frame.ok_or_else(|| deny("missing market frame"))?;
        let b = &order.basket;
        if !ctx.account.pending.is_empty()
            || !b.hedge_units.is_finite()
            || (b.legs.is_empty() && b.hedge_units == 0.0)
        {
            return Err(deny("invalid basket or outstanding order"));
        }
        let mut positions = ctx.account.positions.clone();
        let mut cash = ctx.account.cash;
        let mut ids = BTreeSet::new();
        for leg in &b.legs {
            if leg.quantity == 0 || !ids.insert(leg.contract_id) {
                return Err(deny("zero or duplicate leg"));
            }
            let q = f
                .quotes
                .iter()
                .find(|q| q.contract.id == leg.contract_id)
                .ok_or_else(|| deny("missing option quote"))?;
            let (price, size) = if leg.quantity > 0 {
                (q.ask, q.ask_size)
            } else {
                (q.bid, q.bid_size)
            };
            if !price.is_finite()
                || price <= 0.0
                || leg.quantity.unsigned_abs() > size
                || q.contract.expiry_ns <= order.decision_ns
            {
                return Err(deny("unexecutable, expired or illiquid quote"));
            }
            let n = positions.entry(leg.contract_id).or_default();
            *n = n
                .checked_add(leg.quantity)
                .ok_or_else(|| deny("position overflow"))?;
            cash -= f64::from(leg.quantity) * f64::from(q.contract.multiplier) * price
                + f64::from(leg.quantity.unsigned_abs()) * self.execution.fee_per_contract;
        }
        let hedge = ctx.account.hedge_units + b.hedge_units;
        cash -= b.hedge_units
            * f.spot
            * (1.0 + b.hedge_units.signum() * self.execution.hedge_half_spread_bps / 10_000.0);
        let gross = positions
            .values()
            .map(|n| u64::from(n.unsigned_abs()))
            .sum::<u64>();
        let short = positions
            .values()
            .filter(|n| **n < 0)
            .map(|n| u64::from(n.unsigned_abs()))
            .sum::<u64>();
        if !cash.is_finite()
            || !(hedge * f.spot).is_finite()
            || cash < self.limits.min_cash
            || (hedge * f.spot).abs() > self.limits.max_abs_hedge_notional
            || gross > self.limits.max_gross_contracts
            || short > self.limits.max_short_contracts
        {
            return Err(deny("projected portfolio exceeds limits"));
        }
        Ok(())
    }
}
