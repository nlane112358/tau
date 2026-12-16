use super::{Basket, Contract, Fill, Frame, Outcome, Quote};
use crate::error::TauError;
use std::collections::{BTreeMap, BTreeSet};

#[derive(Debug, Clone, Copy)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Execution {
    pub fee_per_contract: f64,
    pub hedge_half_spread_bps: f64,
}

impl Default for Execution {
    fn default() -> Self {
        Self {
            fee_per_contract: 1.0,
            hedge_half_spread_bps: 1.0,
        }
    }
}

/// Research guardrails, NOT exchange or broker margin requirements.
#[derive(Debug, Clone, Copy)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Limits {
    pub max_gross_contracts: u64,
    pub max_short_contracts: u64,
    pub max_abs_hedge_notional: f64,
    pub min_cash: f64,
}

impl Default for Limits {
    fn default() -> Self {
        Self {
            max_gross_contracts: 20,
            max_short_contracts: 0,
            max_abs_hedge_notional: 1_000_000.0,
            min_cash: 0.0,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Portfolio {
    cash: f64,
    hedge_units: f64,
    positions: BTreeMap<u64, i32>,
}

impl Portfolio {
    pub fn cash(&self) -> f64 {
        self.cash
    }
    pub fn hedge_units(&self) -> f64 {
        self.hedge_units
    }
    pub fn positions(&self) -> &BTreeMap<u64, i32> {
        &self.positions
    }
}

#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Report {
    pub ts_ns: i64,
    pub cash: f64,
    pub option_value: f64,
    pub hedge_value: f64,
    pub nav: f64,
    pub settlement_cashflow: f64,
    pub outcome: Outcome,
    /// May be true after a market move or settlement even without a new trade.
    pub risk_breach: bool,
}

/// Orders submitted after frame t can execute only on the next accepted frame.
/// One basket per frame; all legs fill in full or none fill. No stale marks.
pub struct OptionsSession {
    portfolio: Portfolio,
    execution: Execution,
    limits: Limits,
    last: Option<Frame>,
    definitions: BTreeMap<u64, Contract>,
    pending: Option<Basket>,
}

fn invalid(message: &str) -> TauError {
    TauError::InvalidMarketData(message.into())
}

fn valid_contract(c: Contract) -> bool {
    c.strike.is_finite() && c.strike > 0.0 && c.multiplier > 0
}

fn register(definitions: &mut BTreeMap<u64, Contract>, c: Contract) -> Result<(), TauError> {
    if !valid_contract(c) || definitions.get(&c.id).is_some_and(|old| *old != c) {
        return Err(invalid("invalid or changed contract definition"));
    }
    definitions.insert(c.id, c);
    Ok(())
}

fn marks(
    p: &Portfolio,
    frame: &Frame,
    quotes: &BTreeMap<u64, &Quote>,
) -> Result<(f64, f64, f64), TauError> {
    let mut options = 0.0;
    for (&id, &n) in &p.positions {
        let q = quotes
            .get(&id)
            .ok_or_else(|| invalid("held option has no current quote or settlement"))?;
        options += f64::from(n) * f64::from(q.contract.multiplier) * q.mid();
    }
    let hedge = p.hedge_units * frame.spot;
    let nav = p.cash + options + hedge;
    if !options.is_finite() || !hedge.is_finite() || !nav.is_finite() {
        return Err(invalid("nonfinite portfolio valuation"));
    }
    Ok((options, hedge, nav))
}

fn breach(p: &Portfolio, limits: Limits, spot: f64) -> bool {
    let gross = p
        .positions
        .values()
        .map(|n| u64::from(n.unsigned_abs()))
        .sum::<u64>();
    let short = p
        .positions
        .values()
        .filter(|n| **n < 0)
        .map(|n| u64::from(n.unsigned_abs()))
        .sum::<u64>();
    gross > limits.max_gross_contracts
        || short > limits.max_short_contracts
        || (p.hedge_units * spot).abs() > limits.max_abs_hedge_notional
        || p.cash < limits.min_cash
}

impl OptionsSession {
    pub fn new(initial_cash: f64, execution: Execution, limits: Limits) -> Result<Self, TauError> {
        if !initial_cash.is_finite()
            || initial_cash <= 0.0
            || !execution.fee_per_contract.is_finite()
            || execution.fee_per_contract < 0.0
            || !(0.0..10_000.0).contains(&execution.hedge_half_spread_bps)
            || !limits.min_cash.is_finite()
            || initial_cash < limits.min_cash
            || !limits.max_abs_hedge_notional.is_finite()
            || limits.max_abs_hedge_notional < 0.0
        {
            return Err(TauError::InvalidConfig(
                "invalid options session configuration".into(),
            ));
        }
        Ok(Self {
            portfolio: Portfolio {
                cash: initial_cash,
                hedge_units: 0.0,
                positions: BTreeMap::new(),
            },
            execution,
            limits,
            last: None,
            definitions: BTreeMap::new(),
            pending: None,
        })
    }

    pub fn portfolio(&self) -> &Portfolio {
        &self.portfolio
    }
    pub fn frame(&self) -> Option<&Frame> {
        self.last.as_ref()
    }
    pub fn cancel_pending(&mut self) -> Option<Basket> {
        self.pending.take()
    }

    pub fn submit(&mut self, basket: Basket) -> Result<(), TauError> {
        let frame = self
            .last
            .as_ref()
            .ok_or_else(|| TauError::BrokerError("observe a frame before submitting".into()))?;
        let mut ids = BTreeSet::new();
        if self.pending.is_some()
            || !basket.hedge_units.is_finite()
            || (basket.legs.is_empty() && basket.hedge_units == 0.0)
            || basket.legs.iter().any(|l| {
                l.quantity == 0
                    || !ids.insert(l.contract_id)
                    || !frame.quotes.iter().any(|q| q.contract.id == l.contract_id)
            })
        {
            return Err(TauError::BrokerError(
                "invalid, unknown, duplicate or already pending basket".into(),
            ));
        }
        self.pending = Some(basket);
        Ok(())
    }

    /// Validation is transactional: on error the previous frame, positions and pending order remain intact.
    pub fn advance(&mut self, frame: Frame) -> Result<Report, TauError> {
        if !frame.spot.is_finite()
            || frame.spot <= 0.0
            || !frame.rate.is_finite()
            || !frame.dividend_yield.is_finite()
            || self.last.as_ref().is_some_and(|f| f.ts_ns >= frame.ts_ns)
        {
            return Err(invalid("invalid or non-increasing options frame"));
        }
        let mut definitions = self.definitions.clone();
        let mut quotes = BTreeMap::new();
        for q in &frame.quotes {
            register(&mut definitions, q.contract)?;
            if q.contract.expiry_ns <= frame.ts_ns
                || !q.bid.is_finite()
                || !q.ask.is_finite()
                || q.bid < 0.0
                || q.ask <= 0.0
                || q.ask < q.bid
                || quotes.insert(q.contract.id, q).is_some()
            {
                return Err(invalid("invalid, expired or duplicate quote"));
            }
        }
        let mut settled = BTreeSet::new();
        let mut p = self.portfolio.clone();
        let mut settlement_cashflow = 0.0;
        for s in &frame.settlements {
            register(&mut definitions, s.contract)?;
            if s.contract.expiry_ns != frame.ts_ns
                || !s.payoff.is_finite()
                || s.payoff < 0.0
                || !settled.insert(s.contract.id)
            {
                return Err(invalid("invalid or duplicate settlement"));
            }
            if let Some(n) = p.positions.remove(&s.contract.id) {
                settlement_cashflow += f64::from(n) * f64::from(s.contract.multiplier) * s.payoff;
            }
        }
        p.cash += settlement_cashflow;
        marks(&p, &frame, &quotes)?;
        let outcome = match &self.pending {
            None => Outcome::NoOrder,
            Some(basket) => match self.execute(&p, basket, &frame, &quotes) {
                Ok((next, outcome)) => {
                    p = next;
                    outcome
                }
                Err(reason) => Outcome::Rejected(reason),
            },
        };
        let (option_value, hedge_value, nav) = marks(&p, &frame, &quotes)?;
        let report = Report {
            ts_ns: frame.ts_ns,
            cash: p.cash,
            option_value,
            hedge_value,
            nav,
            settlement_cashflow,
            outcome,
            risk_breach: breach(&p, self.limits, frame.spot),
        };
        self.portfolio = p;
        self.definitions = definitions;
        self.last = Some(frame);
        self.pending = None;
        Ok(report)
    }

    fn execute(
        &self,
        prior: &Portfolio,
        basket: &Basket,
        frame: &Frame,
        quotes: &BTreeMap<u64, &Quote>,
    ) -> Result<(Portfolio, Outcome), String> {
        let mut p = prior.clone();
        let mut fills = Vec::with_capacity(basket.legs.len());
        for &leg in &basket.legs {
            let q = quotes
                .get(&leg.contract_id)
                .ok_or("missing or expired execution quote")?;
            let (price, size) = if leg.quantity > 0 {
                (q.ask, q.ask_size)
            } else {
                (q.bid, q.bid_size)
            };
            if leg.quantity.unsigned_abs() > size || price <= 0.0 {
                return Err("insufficient executable liquidity".into());
            }
            let quantity = p
                .positions
                .get(&leg.contract_id)
                .copied()
                .unwrap_or(0)
                .checked_add(leg.quantity)
                .ok_or("position overflow")?;
            if quantity == 0 {
                p.positions.remove(&leg.contract_id);
            } else {
                p.positions.insert(leg.contract_id, quantity);
            }
            let fee = f64::from(leg.quantity.unsigned_abs()) * self.execution.fee_per_contract;
            p.cash -= f64::from(leg.quantity) * f64::from(q.contract.multiplier) * price + fee;
            fills.push(Fill {
                leg,
                price,
                multiplier: q.contract.multiplier,
                fee,
            });
        }
        let hedge_price = frame.spot
            * (1.0
                + (if basket.hedge_units == 0.0 {
                    0.0
                } else {
                    basket.hedge_units.signum()
                }) * self.execution.hedge_half_spread_bps
                    / 10_000.0);
        p.cash -= basket.hedge_units * hedge_price;
        p.hedge_units += basket.hedge_units;
        // Refuse new baskets outside limits. A breach is reported, not auto-liquidated.
        if breach(&p, self.limits, frame.spot) {
            return Err("portfolio limits exceeded".into());
        }
        marks(&p, frame, quotes).map_err(|e| e.to_string())?;
        Ok((
            p,
            Outcome::Filled {
                fills,
                hedge_units: basket.hedge_units,
                hedge_price,
            },
        ))
    }
}
