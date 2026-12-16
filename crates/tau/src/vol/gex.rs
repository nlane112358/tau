use crate::error::TauError;
use crate::vol::bs::{OptionKind, black_scholes};

/// One option series with an *estimated signed dealer position*.
///
/// Positive `dealer_contracts` means dealers are long the option. Open interest
/// alone does not reveal this sign; a call-long/put-short convention must be
/// applied by the caller if that is the desired assumption. Intraday estimates
/// may instead be supplied from classified flow.
#[derive(Debug, Clone, Copy)]
pub struct ChainContract {
    pub kind: OptionKind,
    pub strike: f64,
    pub t_years: f64,
    pub iv: f64,
    pub dealer_contracts: f64,
    pub multiplier: f64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct GexProfile {
    /// Estimated dealer dollar delta change for a 1% spot move.
    pub net_gex_per_1pct: f64,
    /// Strike with the largest gross call gamma concentration, if present.
    pub call_wall: Option<f64>,
    /// Strike with the largest gross put gamma concentration, if present.
    pub put_wall: Option<f64>,
    /// Nearest sampled zero crossing within +/-10% of spot, if found.
    pub zero_gamma_flip: Option<f64>,
}

fn validate(chain: &[ChainContract], spot: f64, rate: f64, div_yield: f64) -> Result<(), TauError> {
    if !spot.is_finite() || spot <= 0.0 || !rate.is_finite() || !div_yield.is_finite() {
        return Err(TauError::InvalidMarketData(
            "spot must be finite and positive; rates must be finite".into(),
        ));
    }
    for c in chain {
        if !c.strike.is_finite()
            || c.strike <= 0.0
            || !c.t_years.is_finite()
            || c.t_years < 0.0
            || !c.iv.is_finite()
            || c.iv <= 0.0
            || !c.dealer_contracts.is_finite()
            || !c.multiplier.is_finite()
            || c.multiplier <= 0.0
        {
            return Err(TauError::InvalidMarketData(
                "option strike, IV, and multiplier must be finite and positive; time and dealer contracts must be finite".into(),
            ));
        }
    }
    Ok(())
}

fn exposure(c: &ChainContract, spot: f64, rate: f64, div_yield: f64) -> Result<f64, TauError> {
    if c.t_years <= 1e-10 || c.dealer_contracts == 0.0 {
        return Ok(0.0);
    }
    let gamma = black_scholes(spot, c.strike, c.t_years, rate, div_yield, c.iv, c.kind)?.gamma;
    let value = gamma * spot * spot * 0.01 * c.dealer_contracts * c.multiplier;
    if !value.is_finite() {
        return Err(TauError::InvalidMarketData(
            "gamma exposure overflowed".into(),
        ));
    }
    Ok(value)
}

fn net_unchecked(
    chain: &[ChainContract],
    spot: f64,
    rate: f64,
    div_yield: f64,
) -> Result<f64, TauError> {
    let mut net = 0.0;
    for c in chain {
        net += exposure(c, spot, rate, div_yield)?;
    }
    if !net.is_finite() {
        return Err(TauError::InvalidMarketData(
            "net gamma exposure overflowed".into(),
        ));
    }
    Ok(net)
}

/// Estimated dealer dollar gamma exposure per 1% spot move.
pub fn net_dealer_gex_at_spot(
    chain: &[ChainContract],
    spot: f64,
    rate: f64,
    div_yield: f64,
) -> Result<f64, TauError> {
    validate(chain, spot, rate, div_yield)?;
    net_unchecked(chain, spot, rate, div_yield)
}

/// Aggregates gross gamma by strike and finds the nearest sampled gamma flip.
///
/// The spot slide holds IV, time, and dealer positions fixed. A coarse grid can
/// miss a narrow or tangential crossing; `None` means none was detected.
pub fn analyze_gex_profile(
    chain: &[ChainContract],
    spot: f64,
    rate: f64,
    div_yield: f64,
) -> Result<GexProfile, TauError> {
    validate(chain, spot, rate, div_yield)?;

    let mut call_by_strike = Vec::new();
    let mut put_by_strike = Vec::new();
    for c in chain {
        let gross = exposure(c, spot, rate, div_yield)?.abs();
        if gross > 0.0 {
            match c.kind {
                OptionKind::Call => call_by_strike.push((c.strike, gross)),
                OptionKind::Put => put_by_strike.push((c.strike, gross)),
            }
        }
    }
    let call_wall = largest_strike_sum(&mut call_by_strike);
    let put_wall = largest_strike_sum(&mut put_by_strike);
    let current = net_unchecked(chain, spot, rate, div_yield)?;

    let lo = spot * 0.9;
    let hi = spot * 1.1;
    let steps = 80;
    let mut prev_s = lo;
    let mut prev_g = net_unchecked(chain, prev_s, rate, div_yield)?;
    let mut closest = None;
    for step in 1..=steps {
        let s = lo + (hi - lo) * step as f64 / steps as f64;
        let g = net_unchecked(chain, s, rate, div_yield)?;
        if (prev_g < 0.0 && g > 0.0) || (prev_g > 0.0 && g < 0.0) {
            let (mut a, mut b, mut ga) = (prev_s, s, prev_g);
            for _ in 0..32 {
                let mid = 0.5 * (a + b);
                let gm = net_unchecked(chain, mid, rate, div_yield)?;
                if gm == 0.0 {
                    a = mid;
                    b = mid;
                    break;
                }
                if ga.signum() == gm.signum() {
                    a = mid;
                    ga = gm;
                } else {
                    b = mid;
                }
            }
            let root = 0.5 * (a + b);
            if closest.is_none_or(|old: f64| (root - spot).abs() < (old - spot).abs()) {
                closest = Some(root);
            }
        } else if g == 0.0 && prev_g != 0.0 {
            if closest.is_none_or(|old: f64| (s - spot).abs() < (old - spot).abs()) {
                closest = Some(s);
            }
        }
        prev_s = s;
        prev_g = g;
    }

    Ok(GexProfile {
        net_gex_per_1pct: current,
        call_wall,
        put_wall,
        zero_gamma_flip: closest,
    })
}

fn largest_strike_sum(exposures: &mut [(f64, f64)]) -> Option<f64> {
    exposures.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
    let mut best = None;
    let mut best_sum = 0.0;
    let mut i = 0;
    while i < exposures.len() {
        let strike = exposures[i].0;
        let mut sum = 0.0;
        while i < exposures.len() && exposures[i].0 == strike {
            sum += exposures[i].1;
            i += 1;
        }
        if sum > best_sum {
            best = Some(strike);
            best_sum = sum;
        }
    }
    best
}
