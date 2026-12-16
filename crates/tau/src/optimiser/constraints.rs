use crate::domain::PriceHistory;
use crate::error::TauError;

/// Optional per-bar constraints and overrides supplied during rebalancing.
#[derive(Debug, Clone, Default)]
pub struct RebalanceContext<'a> {
    /// Per-asset transaction costs in bps; overrides `config.tc_bps` when provided.
    pub tc_bps: Option<&'a [f64]>,
    /// Factor exposure rows (`M x N`) constrained to `row · w = 0` (e.g., rolling market beta).
    pub neutral_exposures: Option<&'a [Vec<f64>]>,
    /// Row-major factor exposure matrix, used to avoid per-row allocations at FFI boundaries.
    pub flat_neutral_exposures: Option<FlatExposureMatrix<'a>>,
    /// Per-asset group/sector IDs constrained to `sum_{i in g} w_i = 0` for each group `g`.
    pub neutral_groups: Option<&'a [usize]>,
    /// Target portfolio volatility per bar (e.g., `0.10 / 252.0_f64.sqrt()`).
    pub target_bar_vol: Option<f64>,
    /// Per-bar tradability flags. False assets are pinned to zero by the optimiser
    /// and cannot receive orders for that bar.
    pub tradable_mask: Option<&'a [bool]>,
}

#[derive(Debug, Clone, Copy)]
pub struct FlatExposureMatrix<'a> {
    pub data: &'a [f64],
    pub rows: usize,
    pub cols: usize,
}

/// Maps composite alpha forecasts and current positions to target portfolio weights.
pub trait Optimiser: Send + Sync {
    fn min_bars(&self) -> usize;
    fn rebalance(
        &self,
        z_scores: &[f64],
        history: &PriceHistory,
        prev_weights: &[f64],
    ) -> Result<Vec<f64>, TauError>;

    fn rebalance_with_context(
        &self,
        z_scores: &[f64],
        history: &PriceHistory,
        prev_weights: &[f64],
        _ctx: &RebalanceContext<'_>,
    ) -> Result<Vec<f64>, TauError> {
        self.rebalance(z_scores, history, prev_weights)
    }
}

impl Optimiser for Box<dyn Optimiser> {
    fn min_bars(&self) -> usize {
        (**self).min_bars()
    }

    fn rebalance(
        &self,
        z_scores: &[f64],
        history: &PriceHistory,
        prev_weights: &[f64],
    ) -> Result<Vec<f64>, TauError> {
        (**self).rebalance(z_scores, history, prev_weights)
    }

    fn rebalance_with_context(
        &self,
        z_scores: &[f64],
        history: &PriceHistory,
        prev_weights: &[f64],
        ctx: &RebalanceContext<'_>,
    ) -> Result<Vec<f64>, TauError> {
        (**self).rebalance_with_context(z_scores, history, prev_weights, ctx)
    }
}

pub(super) fn resolve_tc_vec(
    n: usize,
    default_tc_bps: f64,
    override_bps: Option<&[f64]>,
) -> Result<Vec<f64>, TauError> {
    match override_bps {
        Some(arr) => {
            if arr.len() != n {
                return Err(TauError::DimensionMismatch {
                    expected: n,
                    actual: arr.len(),
                });
            }
            if let Some((i, &v)) = arr
                .iter()
                .enumerate()
                .find(|(_, v)| !v.is_finite() || **v < 0.0)
            {
                return Err(TauError::InvalidConfig(format!(
                    "tc_bps[{i}] must be finite and non-negative, got {v}"
                )));
            }
            Ok(arr.iter().map(|&v| v * 1e-4).collect())
        }
        None => Ok(vec![default_tc_bps * 1e-4; n]),
    }
}

pub(super) fn validate_target_vol(target_bar_vol: Option<f64>) -> Result<Option<f64>, TauError> {
    match target_bar_vol {
        Some(tv) if !tv.is_finite() || tv <= 0.0 => Err(TauError::InvalidConfig(
            "target_bar_vol must be finite and positive".into(),
        )),
        other => Ok(other),
    }
}

pub(super) fn resolve_tradable_mask(
    n: usize,
    mask: Option<&[bool]>,
) -> Result<Vec<bool>, TauError> {
    match mask {
        Some(mask) if mask.len() != n => Err(TauError::DimensionMismatch {
            expected: n,
            actual: mask.len(),
        }),
        Some(mask) => Ok(mask.to_vec()),
        None => Ok(vec![true; n]),
    }
}

pub(super) fn resolve_market_tradability(
    history: &PriceHistory,
    mask: Option<&[bool]>,
) -> Result<Vec<bool>, TauError> {
    let n = history.asset_count();
    let mut tradable = resolve_tradable_mask(n, mask)?;
    for (i, series) in history.series().iter().enumerate() {
        if series.back().is_some_and(|price| !price.is_finite()) {
            if mask.is_some_and(|values| values[i]) {
                return Err(TauError::InvalidMarketData(format!(
                    "asset index {i} is marked tradable without a current price"
                )));
            }
            tradable[i] = false;
        }
    }
    Ok(tradable)
}

/// Re-solves the proximal portfolio objective at different risk-aversion values
/// until its modeled volatility is as close as possible to the requested target.
/// The L1 transaction-cost term stays inside every solve, preserving its no-trade
/// regions around the previous book.
pub(super) fn target_vol_by_risk_aversion(
    base_gamma: f64,
    target_vol: f64,
    solve: impl Fn(f64) -> Vec<f64>,
    portfolio_vol: impl Fn(&[f64]) -> f64,
) -> Vec<f64> {
    let base_w = solve(base_gamma);
    let base_vol = portfolio_vol(&base_w);
    if !base_vol.is_finite() || (base_vol - target_vol).abs() <= target_vol * 1e-6 {
        return base_w;
    }

    // Keep the best candidate if leverage, turnover costs, or position bounds make
    // the requested volatility unreachable.
    let mut best_w = base_w.clone();
    let mut best_error = (base_vol - target_vol).abs();

    if base_vol > target_vol {
        let mut lo = base_gamma;
        let mut hi = base_gamma;
        let mut hi_w = base_w;
        let mut hi_vol = base_vol;
        for _ in 0..48 {
            hi *= 2.0;
            if !hi.is_finite() || hi > 1e14 {
                break;
            }
            hi_w = solve(hi);
            hi_vol = portfolio_vol(&hi_w);
            consider_vol_candidate(
                &mut best_w,
                &mut best_error,
                hi_w.clone(),
                target_vol,
                &portfolio_vol,
            );
            if hi_vol <= target_vol {
                break;
            }
        }
        if hi_vol > target_vol {
            return best_w;
        }
        for _ in 0..48 {
            let mid = 0.5 * (lo + hi);
            let w = solve(mid);
            let vol = portfolio_vol(&w);
            consider_vol_candidate(
                &mut best_w,
                &mut best_error,
                w.clone(),
                target_vol,
                &portfolio_vol,
            );
            if vol > target_vol {
                lo = mid;
            } else {
                hi = mid;
                hi_w = w;
            }
            if hi - lo <= hi.max(1.0) * 1e-10 {
                break;
            }
        }
        consider_vol_candidate(
            &mut best_w,
            &mut best_error,
            hi_w,
            target_vol,
            &portfolio_vol,
        );
    } else {
        let mut hi = base_gamma;
        let mut lo = base_gamma;
        let mut lo_w = base_w;
        let mut lo_vol = base_vol;
        for _ in 0..48 {
            lo *= 0.5;
            if lo < 1e-12 {
                lo = 1e-12;
            }
            lo_w = solve(lo);
            lo_vol = portfolio_vol(&lo_w);
            consider_vol_candidate(
                &mut best_w,
                &mut best_error,
                lo_w.clone(),
                target_vol,
                &portfolio_vol,
            );
            if lo_vol >= target_vol || lo == 1e-12 {
                break;
            }
        }
        if lo_vol < target_vol {
            return best_w;
        }
        for _ in 0..48 {
            let mid = 0.5 * (lo + hi);
            let w = solve(mid);
            let vol = portfolio_vol(&w);
            consider_vol_candidate(
                &mut best_w,
                &mut best_error,
                w.clone(),
                target_vol,
                &portfolio_vol,
            );
            if vol < target_vol {
                hi = mid;
            } else {
                lo = mid;
                lo_w = w;
            }
            if hi - lo <= hi.max(1.0) * 1e-10 {
                break;
            }
        }
        consider_vol_candidate(
            &mut best_w,
            &mut best_error,
            lo_w,
            target_vol,
            &portfolio_vol,
        );
    }
    best_w
}

fn consider_vol_candidate(
    best_w: &mut Vec<f64>,
    best_error: &mut f64,
    candidate: Vec<f64>,
    target_vol: f64,
    portfolio_vol: &impl Fn(&[f64]) -> f64,
) {
    let vol = portfolio_vol(&candidate);
    let error = (vol - target_vol).abs();
    if vol.is_finite() && error < *best_error {
        *best_error = error;
        *best_w = candidate;
    }
}

pub(super) fn build_group_indices(
    n: usize,
    neutral_groups: Option<&[usize]>,
) -> Result<Vec<Vec<usize>>, TauError> {
    match neutral_groups {
        None => Ok(vec![(0..n).collect()]),
        Some(groups) => {
            if groups.len() != n {
                return Err(TauError::DimensionMismatch {
                    expected: n,
                    actual: groups.len(),
                });
            }
            let mut keys = Vec::<usize>::new();
            let mut buckets = Vec::<Vec<usize>>::new();
            for (i, &g) in groups.iter().enumerate() {
                if let Some(pos) = keys.iter().position(|&k| k == g) {
                    buckets[pos].push(i);
                } else {
                    keys.push(g);
                    buckets.push(vec![i]);
                }
            }
            Ok(buckets)
        }
    }
}

pub(super) fn normalize_exposures(
    n: usize,
    neutral_exposures: Option<&[Vec<f64>]>,
    flat_exposures: Option<FlatExposureMatrix<'_>>,
) -> Result<Vec<Vec<f64>>, TauError> {
    if neutral_exposures.is_some() && flat_exposures.is_some() {
        return Err(TauError::InvalidConfig(
            "provide either nested or flat neutral exposures, not both".into(),
        ));
    }
    let flat_rows;
    let rows = if let Some(rows) = neutral_exposures {
        rows
    } else if let Some(matrix) = flat_exposures {
        if matrix.cols != n || matrix.data.len() != matrix.rows.saturating_mul(matrix.cols) {
            return Err(TauError::DimensionMismatch {
                expected: matrix.rows.saturating_mul(n),
                actual: matrix.data.len(),
            });
        }
        flat_rows = matrix
            .data
            .chunks_exact(matrix.cols)
            .map(<[f64]>::to_vec)
            .collect::<Vec<_>>();
        &flat_rows
    } else {
        return Ok(Vec::new());
    };
    let mut out = Vec::with_capacity(rows.len());
    for (r_idx, row) in rows.iter().enumerate() {
        if row.len() != n {
            return Err(TauError::DimensionMismatch {
                expected: n,
                actual: row.len(),
            });
        }
        if row.iter().any(|x| !x.is_finite()) {
            return Err(TauError::InvalidConfig(format!(
                "neutral_exposures[{r_idx}] contains non-finite value"
            )));
        }
        let rms = (row.iter().map(|x| x * x).sum::<f64>() / n as f64).sqrt();
        if rms > 1e-12 {
            out.push(row.iter().map(|x| x / rms).collect());
        }
    }
    Ok(out)
}
