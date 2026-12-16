use crate::domain::PriceHistory;
use crate::error::TauError;

/// Optional per-bar constraints and overrides supplied during rebalancing.
#[derive(Debug, Clone, Default)]
pub struct RebalanceContext<'a> {
    /// Per-asset transaction costs in bps; overrides `config.tc_bps` when provided.
    pub tc_bps: Option<&'a [f64]>,
    /// Factor exposure rows (`M x N`) constrained to `row · w = 0` (e.g., rolling market beta).
    pub neutral_exposures: Option<&'a [Vec<f64>]>,
    /// Per-asset group/sector IDs constrained to `sum_{i in g} w_i = 0` for each group `g`.
    pub neutral_groups: Option<&'a [usize]>,
    /// Target portfolio volatility per bar (e.g., `0.10 / 252.0_f64.sqrt()`).
    pub target_bar_vol: Option<f64>,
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
) -> Result<Vec<Vec<f64>>, TauError> {
    let Some(rows) = neutral_exposures else {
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

pub(super) fn apply_vol_target(
    w: &mut [f64],
    port_vol: f64,
    target_bar_vol: f64,
    max_gross: f64,
    max_w: f64,
) {
    if port_vol <= 1e-12 {
        return;
    }
    let gross: f64 = w.iter().map(|x| x.abs()).sum();
    let max_abs: f64 = w.iter().map(|x| x.abs()).fold(0.0_f64, f64::max);
    if gross <= 1e-12 || max_abs <= 1e-12 {
        return;
    }
    let desired = target_bar_vol / port_vol;
    let max_scale = (max_gross / gross).min(max_w / max_abs);
    let scale = desired.min(max_scale);
    for x in w.iter_mut() {
        *x *= scale;
    }
}
