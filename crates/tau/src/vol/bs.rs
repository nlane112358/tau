use std::f64::consts::{FRAC_1_SQRT_2, PI};

use crate::error::TauError;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum OptionKind {
    Call,
    Put,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct Greeks {
    pub price: f64,
    pub delta: f64,
    pub gamma: f64,
    /// Per 1.00 (100 vol points) change in annualized volatility.
    pub vega: f64,
    /// Calendar daily time decay (annualized theta / 365).
    pub theta_per_day: f64,
    /// Sensitivity of delta to volatility (dDelta / dVol).
    pub vanna: f64,
    /// Calendar daily delta decay (-dDelta / dT / 365).
    pub charm_per_day: f64,
}

#[inline]
fn norm_pdf(x: f64) -> f64 {
    (-0.5 * x * x).exp() / (2.0 * PI).sqrt()
}

/// Standard normal CDF via Abramowitz & Stegun 7.1.26 (max error ~1.5e-7).
#[inline]
fn norm_cdf(x: f64) -> f64 {
    let sign = if x < 0.0 { -1.0 } else { 1.0 };
    let z = x.abs() * FRAC_1_SQRT_2;
    let t = 1.0 / (1.0 + 0.3275911 * z);
    let erf = 1.0
        - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t
            + 0.254829592)
            * t
            * (-z * z).exp();
    0.5 * (1.0 + sign * erf)
}

/// Black-Scholes-Merton European price and first/second-order Greeks.
/// `div_yield` handles index dividend yields (e.g., ~0.013 for SPX/XSP).
pub fn black_scholes(
    spot: f64,
    strike: f64,
    t_years: f64,
    rate: f64,
    div_yield: f64,
    vol: f64,
    kind: OptionKind,
) -> Result<Greeks, TauError> {
    if !spot.is_finite() || spot <= 0.0 || !strike.is_finite() || strike <= 0.0 {
        return Err(TauError::InvalidMarketData(
            "spot and strike must be finite and positive".into(),
        ));
    }
    if !t_years.is_finite()
        || t_years < 0.0
        || !vol.is_finite()
        || vol <= 0.0
        || !rate.is_finite()
        || !div_yield.is_finite()
    {
        return Err(TauError::InvalidMarketData(
            "t_years must be finite and >= 0, vol finite and > 0, and rates finite".into(),
        ));
    }

    // Exact payoff at expiration
    if t_years <= 1e-10 {
        let (price, delta) = match kind {
            OptionKind::Call => (
                (spot - strike).max(0.0),
                if spot > strike { 1.0 } else { 0.0 },
            ),
            OptionKind::Put => (
                (strike - spot).max(0.0),
                if spot < strike { -1.0 } else { 0.0 },
            ),
        };
        return Ok(Greeks {
            price,
            delta,
            gamma: 0.0,
            vega: 0.0,
            theta_per_day: 0.0,
            vanna: 0.0,
            charm_per_day: 0.0,
        });
    }

    let sqrt_t = t_years.sqrt();
    let sigma_sqrt_t = vol * sqrt_t;
    let d1 = ((spot / strike).ln() + (rate - div_yield + 0.5 * vol * vol) * t_years) / sigma_sqrt_t;
    let d2 = d1 - sigma_sqrt_t;

    let disc_q = (-div_yield * t_years).exp();
    let disc_r = (-rate * t_years).exp();
    let pdf_d1 = norm_pdf(d1);
    let cdf_d1 = norm_cdf(d1);
    let cdf_d2 = norm_cdf(d2);

    let charm_common = disc_q * pdf_d1 * (2.0 * (rate - div_yield) * t_years - d2 * sigma_sqrt_t)
        / (2.0 * t_years * sigma_sqrt_t);

    let (price, delta, theta_ann, charm_ann) = match kind {
        OptionKind::Call => {
            let p = spot * disc_q * cdf_d1 - strike * disc_r * cdf_d2;
            let d = disc_q * cdf_d1;
            let th = -(spot * disc_q * pdf_d1 * vol) / (2.0 * sqrt_t)
                - rate * strike * disc_r * cdf_d2
                + div_yield * spot * disc_q * cdf_d1;
            let ch = div_yield * disc_q * cdf_d1 - charm_common;
            (p, d, th, ch)
        }
        OptionKind::Put => {
            let cdf_neg_d1 = norm_cdf(-d1);
            let cdf_neg_d2 = norm_cdf(-d2);
            let p = strike * disc_r * cdf_neg_d2 - spot * disc_q * cdf_neg_d1;
            let d = disc_q * (cdf_d1 - 1.0);
            let th = -(spot * disc_q * pdf_d1 * vol) / (2.0 * sqrt_t)
                + rate * strike * disc_r * cdf_neg_d2
                - div_yield * spot * disc_q * cdf_neg_d1;
            let ch = -div_yield * disc_q * cdf_neg_d1 - charm_common;
            (p, d, th, ch)
        }
    };

    Ok(Greeks {
        price,
        delta,
        gamma: (disc_q * pdf_d1) / (spot * sigma_sqrt_t),
        vega: spot * disc_q * pdf_d1 * sqrt_t,
        theta_per_day: theta_ann / 365.0,
        vanna: -disc_q * pdf_d1 * (d2 / vol),
        charm_per_day: charm_ann / 365.0,
    })
}

/// Safeguarded Newton-Raphson + bisection implied volatility solver.
/// Returns `Err` if `market_price` violates static no-arbitrage bounds.
pub fn implied_vol(
    market_price: f64,
    spot: f64,
    strike: f64,
    t_years: f64,
    rate: f64,
    div_yield: f64,
    kind: OptionKind,
) -> Result<f64, TauError> {
    if !market_price.is_finite()
        || market_price <= 0.0
        || !spot.is_finite()
        || spot <= 0.0
        || !strike.is_finite()
        || strike <= 0.0
        || !t_years.is_finite()
        || t_years <= 1e-10
        || !rate.is_finite()
        || !div_yield.is_finite()
    {
        return Err(TauError::InvalidMarketData(
            "market price, spot, strike, and t_years must be positive and rates finite to invert IV"
                .into(),
        ));
    }

    let s_disc = spot * (-div_yield * t_years).exp();
    let k_disc = strike * (-rate * t_years).exp();
    let (lower_bound, upper_bound) = match kind {
        OptionKind::Call => ((s_disc - k_disc).max(0.0), s_disc),
        OptionKind::Put => ((k_disc - s_disc).max(0.0), k_disc),
    };
    if !lower_bound.is_finite() || !upper_bound.is_finite() {
        return Err(TauError::InvalidMarketData(
            "discounted option bounds are not finite".into(),
        ));
    }

    if market_price <= lower_bound + 1e-12 || market_price >= upper_bound - 1e-12 {
        return Err(TauError::InvalidMarketData(format!(
            "price {market_price:.6} outside no-arbitrage bounds ({lower_bound:.6}, {upper_bound:.6})"
        )));
    }

    let mut lo = 1e-8;
    let mut p_lo = black_scholes(spot, strike, t_years, rate, div_yield, lo, kind)?.price;
    while p_lo > market_price && lo > 1e-14 {
        lo *= 0.1;
        p_lo = black_scholes(spot, strike, t_years, rate, div_yield, lo, kind)?.price;
    }
    if !p_lo.is_finite() || p_lo > market_price {
        return Err(TauError::InvalidMarketData(
            "could not bracket implied volatility above zero".into(),
        ));
    }

    let mut hi = 5.0;
    let mut p_hi = black_scholes(spot, strike, t_years, rate, div_yield, hi, kind)?.price;
    while p_hi < market_price && hi < 1_000.0 {
        hi *= 2.0;
        p_hi = black_scholes(spot, strike, t_years, rate, div_yield, hi, kind)?.price;
    }
    if !p_hi.is_finite() || p_hi < market_price {
        return Err(TauError::InvalidMarketData(
            "could not bracket implied volatility below 100,000%".into(),
        ));
    }

    // Brenner-Subrahmanyam ATM seed, clamped strictly inside the bracket.
    let seed = ((2.0 * PI / t_years).sqrt() * (market_price / spot)).clamp(0.05, hi * 0.5);
    let mut vol = seed.clamp(lo, hi);

    for _ in 0..128 {
        let g = black_scholes(spot, strike, t_years, rate, div_yield, vol, kind)?;
        let diff = g.price - market_price;
        if diff == 0.0 {
            return Ok(vol);
        }
        if hi - lo < 1e-9 {
            return Ok(0.5 * (lo + hi));
        }

        if diff > 0.0 {
            hi = vol;
        } else {
            lo = vol;
        }

        // Take Newton step when well-conditioned inside (lo, hi); otherwise bisect.
        let next_vol = if g.vega > 1e-10 {
            let candidate = vol - diff / g.vega;
            let margin = 0.25 * (hi - lo);
            if candidate > lo + margin && candidate < hi - margin {
                candidate
            } else {
                0.5 * (lo + hi)
            }
        } else {
            0.5 * (lo + hi)
        };
        vol = next_vol;
    }

    Ok(0.5 * (lo + hi))
}
