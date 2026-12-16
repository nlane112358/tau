use super::{Frame, Portfolio, Quote};
use crate::{
    error::TauError,
    vol::{Greeks, black_scholes, implied_vol},
};

/// ACT/365 fixed; sensitivities use a frozen contract-specific implied volatility.
pub fn quote_greeks(frame: &Frame, quote: &Quote) -> Result<(f64, Greeks), TauError> {
    let t = (i128::from(quote.contract.expiry_ns) - i128::from(frame.ts_ns)) as f64
        / (365.0 * 86_400.0 * 1e9);
    let c = quote.contract;
    let iv = implied_vol(
        quote.mid(),
        frame.spot,
        c.strike,
        t,
        frame.rate,
        frame.dividend_yield,
        c.kind,
    )?;
    let g = black_scholes(
        frame.spot,
        c.strike,
        t,
        frame.rate,
        frame.dividend_yield,
        iv,
        c.kind,
    )?;
    Ok((iv, g))
}

#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Exposure {
    /// Currency P&L per one-point underlying move, including hedge units.
    pub delta: f64,
    pub gamma: f64,
    /// Currency P&L per 1.0 change in annualised volatility.
    pub vega: f64,
    pub theta_per_day: f64,
    pub vanna: f64,
}

impl Portfolio {
    /// Returns an error rather than silently treating invalid or missing IVs as zero risk.
    pub fn exposure(&self, frame: &Frame) -> Result<Exposure, TauError> {
        let mut e = Exposure {
            delta: self.hedge_units(),
            ..Exposure::default()
        };
        for (&id, &quantity) in self.positions() {
            let q = frame
                .quotes
                .iter()
                .find(|q| q.contract.id == id)
                .ok_or_else(|| {
                    TauError::InvalidMarketData(format!("missing quote for position {id}"))
                })?;
            let (_, g) = quote_greeks(frame, q)?;
            let n = f64::from(quantity) * f64::from(q.contract.multiplier);
            e.delta += n * g.delta;
            e.gamma += n * g.gamma;
            e.vega += n * g.vega;
            e.theta_per_day += n * g.theta_per_day;
            e.vanna += n * g.vanna;
        }
        if [e.delta, e.gamma, e.vega, e.theta_per_day, e.vanna]
            .iter()
            .any(|x| !x.is_finite())
        {
            return Err(TauError::InvalidMarketData("nonfinite exposure".into()));
        }
        Ok(e)
    }
}

/// One instantaneous scenario: relative spot return and absolute volatility shift.
#[derive(Debug, Clone, Copy)]
pub struct Scenario {
    pub spot_return: f64,
    pub vol_shift: f64,
}

impl Portfolio {
    /// Reprice held European options at frozen-strike shifted IV, relative to their
    /// current mid marks. No elapsed time, liquidity shock, or margin calculation.
    pub fn scenario_pnl(&self, frame: &Frame, scenario: Scenario) -> Result<f64, TauError> {
        let spot = frame.spot * (1.0 + scenario.spot_return);
        if !spot.is_finite() || spot <= 0.0 || !scenario.vol_shift.is_finite() {
            return Err(TauError::InvalidConfig("invalid stress scenario".into()));
        }
        let mut pnl = self.hedge_units() * (spot - frame.spot);
        for (&id, &quantity) in self.positions() {
            let q = frame
                .quotes
                .iter()
                .find(|q| q.contract.id == id)
                .ok_or_else(|| {
                    TauError::InvalidMarketData(format!("missing quote for position {id}"))
                })?;
            let (iv, _) = quote_greeks(frame, q)?;
            let c = q.contract;
            let t = (i128::from(c.expiry_ns) - i128::from(frame.ts_ns)) as f64
                / (365.0 * 86_400.0 * 1e9);
            let shifted = iv + scenario.vol_shift;
            let price = black_scholes(
                spot,
                c.strike,
                t,
                frame.rate,
                frame.dividend_yield,
                shifted,
                c.kind,
            )?
            .price;
            pnl += f64::from(quantity) * f64::from(c.multiplier) * (price - q.mid());
        }
        if !pnl.is_finite() {
            return Err(TauError::InvalidMarketData("nonfinite scenario P&L".into()));
        }
        Ok(pnl)
    }
}
