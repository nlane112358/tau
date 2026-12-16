//! Causal, calendar-time variance estimation and single-option model comparisons.
use super::{Frame, Quote};
use crate::{error::TauError, vol::black_scholes};

const YEAR_NS: f64 = 365.0 * 86_400.0 * 1e9;

/// EWMA of squared log returns per calendar year. Half-life is in calendar days.
/// This is a simple forecast baseline, not a calibrated volatility model.
#[derive(Debug, Clone)]
pub struct EwmaVariance {
    half_life_days: f64,
    previous: Option<(i64, f64)>,
    variance: f64,
    observations: u64,
}

impl EwmaVariance {
    pub fn new(half_life_days: f64, initial_annual_variance: f64) -> Result<Self, TauError> {
        if !half_life_days.is_finite()
            || half_life_days <= 0.0
            || !initial_annual_variance.is_finite()
            || initial_annual_variance <= 0.0
        {
            return Err(TauError::InvalidConfig(
                "invalid EWMA variance configuration".into(),
            ));
        }
        Ok(Self {
            half_life_days,
            previous: None,
            variance: initial_annual_variance,
            observations: 0,
        })
    }

    pub fn annual_variance(&self) -> f64 {
        self.variance
    }
    pub fn observations(&self) -> u64 {
        self.observations
    }

    /// Use a consistent observation cadence; irregular elapsed calendar time is accounted for.
    /// Invalid observations leave the state unchanged.
    pub fn observe(&mut self, ts_ns: i64, spot: f64) -> Result<f64, TauError> {
        if !spot.is_finite() || spot <= 0.0 {
            return Err(TauError::InvalidMarketData(
                "invalid spot observation".into(),
            ));
        }
        if let Some((previous_ts, previous_spot)) = self.previous {
            if ts_ns <= previous_ts {
                return Err(TauError::InvalidMarketData(
                    "non-increasing variance observation".into(),
                ));
            }
            let dt = (i128::from(ts_ns) - i128::from(previous_ts)) as f64 / YEAR_NS;
            let r = spot.ln() - previous_spot.ln();
            let weight = -(-std::f64::consts::LN_2 * dt * 365.0 / self.half_life_days).exp_m1();
            let next = (1.0 - weight) * self.variance + weight * r * r / dt;
            if !next.is_finite() || next < 0.0 {
                return Err(TauError::InvalidMarketData(
                    "invalid updated variance".into(),
                ));
            }
            self.variance = next;
            self.observations = self.observations.saturating_add(1);
        }
        self.previous = Some((ts_ns, spot));
        Ok(self.variance)
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ModelEdge {
    /// Model value in currency per contract, not an expected realised P&L.
    pub model_value: f64,
    /// Model value less current ask and one entry fee, per contract.
    pub buy_edge: f64,
    /// Current bid less model value and one entry fee, per contract.
    pub sell_edge: f64,
}

/// A frozen-volatility Black–Scholes model comparison, not an arbitrage guarantee.
/// Forecast variance and risk-neutral variance are different concepts. The caller
/// chooses the pricing volatility, including any risk premium adjustment.
/// This screen excludes future hedging, exit costs, margin and tail risk.
pub fn model_edge(
    frame: &Frame,
    quote: &Quote,
    pricing_variance: f64,
    fee: f64,
) -> Result<ModelEdge, TauError> {
    if !pricing_variance.is_finite()
        || pricing_variance <= 0.0
        || !fee.is_finite()
        || fee < 0.0
        || !quote.bid.is_finite()
        || !quote.ask.is_finite()
        || quote.bid < 0.0
        || quote.ask <= 0.0
        || quote.ask < quote.bid
        || quote.contract.multiplier == 0
        || quote.contract.expiry_ns <= frame.ts_ns
    {
        return Err(TauError::InvalidMarketData(
            "invalid option model comparison inputs".into(),
        ));
    }
    let c = quote.contract;
    let t = (i128::from(c.expiry_ns) - i128::from(frame.ts_ns)) as f64 / YEAR_NS;
    let price = black_scholes(
        frame.spot,
        c.strike,
        t,
        frame.rate,
        frame.dividend_yield,
        pricing_variance.sqrt(),
        c.kind,
    )?
    .price;
    let multiplier = f64::from(c.multiplier);
    let result = ModelEdge {
        model_value: price * multiplier,
        buy_edge: (price - quote.ask) * multiplier - fee,
        sell_edge: (quote.bid - price) * multiplier - fee,
    };
    if [result.model_value, result.buy_edge, result.sell_edge]
        .iter()
        .any(|x| !x.is_finite())
    {
        return Err(TauError::InvalidMarketData(
            "nonfinite model comparison".into(),
        ));
    }
    Ok(result)
}
