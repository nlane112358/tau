use crate::domain::PriceHistory;
use crate::error::TauError;

/// Estimates per-asset return volatility for risk scaling.
pub trait RiskModel: Send + Sync {
    fn min_bars(&self) -> usize;
    fn volatilities(&self, history: &PriceHistory) -> Vec<f64>;
}

#[derive(Debug, Clone)]
pub struct DiagonalVolModel {
    window: usize,
    floor: f64,
}

impl DiagonalVolModel {
    pub fn new(window: usize, floor: f64) -> Result<Self, TauError> {
        if window < 2 {
            return Err(TauError::InvalidConfig(
                "volatility window must be at least 2".into(),
            ));
        }
        if !floor.is_finite() || floor <= 0.0 {
            return Err(TauError::InvalidConfig(
                "volatility floor must be positive".into(),
            ));
        }
        Ok(Self { window, floor })
    }
}

impl RiskModel for DiagonalVolModel {
    fn min_bars(&self) -> usize {
        self.window + 1
    }

    fn volatilities(&self, history: &PriceHistory) -> Vec<f64> {
        history
            .series()
            .iter()
            .map(|s| {
                let n = s.len();
                if n <= self.window {
                    return self.floor;
                }
                let rets: Vec<f64> = (n - self.window..n)
                    .map(|i| (s[i] / s[i - 1]).ln())
                    .collect();
                let mean = rets.iter().sum::<f64>() / rets.len() as f64;
                let var = rets.iter().map(|r| (r - mean).powi(2)).sum::<f64>()
                    / (rets.len() as f64 - 1.0);
                var.sqrt().max(self.floor)
            })
            .collect()
    }
}

/// Exponentially weighted moving volatility model (RiskMetrics style, zero-mean).
#[derive(Debug, Clone)]
pub struct EwmaVolModel {
    window: usize,
    decay: f64,
    floor: f64,
}

impl EwmaVolModel {
    pub fn new(window: usize, decay: f64, floor: f64) -> Result<Self, TauError> {
        if window < 2 {
            return Err(TauError::InvalidConfig(
                "volatility window must be at least 2".into(),
            ));
        }
        if !decay.is_finite() || decay <= 0.0 || decay >= 1.0 {
            return Err(TauError::InvalidConfig(
                "ewma decay must lie strictly between 0 and 1".into(),
            ));
        }
        if !floor.is_finite() || floor <= 0.0 {
            return Err(TauError::InvalidConfig(
                "volatility floor must be positive".into(),
            ));
        }
        Ok(Self {
            window,
            decay,
            floor,
        })
    }

    pub fn from_span(window: usize, span: f64, floor: f64) -> Result<Self, TauError> {
        if !span.is_finite() || span < 1.0 {
            return Err(TauError::InvalidConfig(
                "ewma span must be finite and at least 1".into(),
            ));
        }
        let decay = 1.0 - 2.0 / (span + 1.0);
        Self::new(window, decay, floor)
    }
}

impl RiskModel for EwmaVolModel {
    fn min_bars(&self) -> usize {
        self.window + 1
    }

    fn volatilities(&self, history: &PriceHistory) -> Vec<f64> {
        history
            .series()
            .iter()
            .map(|s| {
                let n = s.len();
                if n <= self.window {
                    return self.floor;
                }
                let mut weight = 1.0;
                let mut w_sum = 0.0;
                let mut v_sum = 0.0;
                for offset in 0..self.window {
                    let i = n - 1 - offset;
                    let r = (s[i] / s[i - 1]).ln();
                    v_sum += weight * r * r;
                    w_sum += weight;
                    weight *= self.decay;
                }
                if w_sum <= 0.0 {
                    self.floor
                } else {
                    (v_sum / w_sum).sqrt().max(self.floor)
                }
            })
            .collect()
    }
}

/// Exact minimizer of:
/// `0.5 * diag * w^2 - rhs * w + lambda * |w| + tc * |w - prev|`
/// subject to `|w| <= max_w`.
fn solve_1d_l1(rhs: f64, diag: f64, prev: f64, lambda: f64, tc: f64, max_w: f64) -> f64 {
    let k1 = 0.0_f64.min(prev);
    let k2 = 0.0_f64.max(prev);

    let s_lo = (rhs + lambda + tc) / diag;
    let w = if s_lo < k1 {
        s_lo
    } else if k1 < k2 {
        let c_mid = if prev > 0.0 {
            lambda - tc
        } else {
            -lambda + tc
        };
        let s_mid = (rhs - c_mid) / diag;
        if s_mid <= k1 {
            k1
        } else if s_mid < k2 {
            s_mid
        } else {
            let s_hi = (rhs - lambda - tc) / diag;
            if s_hi > k2 { s_hi } else { k2 }
        }
    } else {
        let s_hi = (rhs - lambda - tc) / diag;
        if s_hi > k2 { s_hi } else { k2 }
    };

    w.clamp(-max_w, max_w)
}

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

fn resolve_tc_vec(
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

fn validate_target_vol(target_bar_vol: Option<f64>) -> Result<Option<f64>, TauError> {
    match target_bar_vol {
        Some(tv) if !tv.is_finite() || tv <= 0.0 => Err(TauError::InvalidConfig(
            "target_bar_vol must be finite and positive".into(),
        )),
        other => Ok(other),
    }
}

fn build_group_indices(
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

fn normalize_exposures(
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

fn apply_vol_target(w: &mut [f64], port_vol: f64, target_bar_vol: f64, max_gross: f64, max_w: f64) {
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

#[derive(Debug, Clone)]
pub struct L1NeutralConfig {
    pub risk_aversion: f64,
    pub expected_ic: f64,
    pub tc_bps: f64,
    pub max_single_weight: f64,
    pub max_gross_leverage: f64,
}

/// Solves the dollar-neutral, gross-capped, L1-cost-penalised allocation problem
/// jointly via exact 1D piecewise-quadratic subproblems and dual bisection on
/// neutrality (`mu`) and gross leverage (`lambda`).
pub struct L1NeutralOptimiser<R: RiskModel = DiagonalVolModel> {
    config: L1NeutralConfig,
    risk_model: R,
}

impl<R: RiskModel> L1NeutralOptimiser<R> {
    pub fn new(config: L1NeutralConfig, risk_model: R) -> Result<Self, TauError> {
        validate_neutral_config(&config)?;
        Ok(Self { config, risk_model })
    }
}

fn validate_neutral_config(config: &L1NeutralConfig) -> Result<(), TauError> {
    if !config.risk_aversion.is_finite()
        || !config.expected_ic.is_finite()
        || !config.tc_bps.is_finite()
        || !config.max_single_weight.is_finite()
        || !config.max_gross_leverage.is_finite()
        || config.risk_aversion <= 0.0
        || config.expected_ic <= 0.0
        || config.tc_bps < 0.0
        || config.max_single_weight <= 0.0
        || config.max_gross_leverage <= 0.0
    {
        return Err(TauError::InvalidConfig(
            "optimiser parameters must be finite and positive (tc_bps >= 0)".into(),
        ));
    }
    Ok(())
}

impl<R: RiskModel> Optimiser for L1NeutralOptimiser<R> {
    fn min_bars(&self) -> usize {
        self.risk_model.min_bars()
    }

    fn rebalance(
        &self,
        z_scores: &[f64],
        history: &PriceHistory,
        prev_weights: &[f64],
    ) -> Result<Vec<f64>, TauError> {
        self.rebalance_with_context(
            z_scores,
            history,
            prev_weights,
            &RebalanceContext::default(),
        )
    }

    fn rebalance_with_context(
        &self,
        z_scores: &[f64],
        history: &PriceHistory,
        prev_weights: &[f64],
        ctx: &RebalanceContext<'_>,
    ) -> Result<Vec<f64>, TauError> {
        let n = history.asset_count();
        if z_scores.len() != n {
            return Err(TauError::DimensionMismatch {
                expected: n,
                actual: z_scores.len(),
            });
        }
        if prev_weights.len() != n {
            return Err(TauError::DimensionMismatch {
                expected: n,
                actual: prev_weights.len(),
            });
        }

        let tc_vec = resolve_tc_vec(n, self.config.tc_bps, ctx.tc_bps)?;
        let target_bar_vol = validate_target_vol(ctx.target_bar_vol)?;
        let groups = build_group_indices(n, ctx.neutral_groups)?;
        let exposures = normalize_exposures(n, ctx.neutral_exposures)?;

        let vols = self.risk_model.volatilities(history);
        let alpha: Vec<f64> = (0..n)
            .map(|i| self.config.expected_ic * vols[i] * z_scores[i])
            .collect();
        let denoms: Vec<f64> = (0..n)
            .map(|i| (self.config.risk_aversion * vols[i] * vols[i]).max(1e-10))
            .collect();
        let max_w = self.config.max_single_weight;
        let max_gross = self.config.max_gross_leverage;

        let max_a = alpha.iter().map(|x| x.abs()).fold(0.0_f64, f64::max);
        let max_tc = tc_vec.iter().copied().fold(0.0_f64, f64::max);
        let max_d = denoms.iter().copied().fold(1e-10_f64, f64::max);
        let max_exp = exposures
            .iter()
            .flat_map(|row| row.iter())
            .map(|x| x.abs())
            .fold(0.0_f64, f64::max);
        let base_span = max_a + max_tc + max_d * max_w + 0.5;

        let solve_groups = |nu: &[f64], lambda: f64| -> Vec<f64> {
            let mut w = vec![0.0; n];
            let mut adj = alpha.clone();
            for (row, &nu_m) in exposures.iter().zip(nu) {
                for (a, &e) in adj.iter_mut().zip(row) {
                    *a -= nu_m * e;
                }
            }
            let nu_span = nu.iter().map(|x| x.abs()).sum::<f64>() * max_exp;
            for g in &groups {
                if g.len() < 2 {
                    continue;
                }
                let mut hi = base_span + lambda + nu_span;
                let mut lo = -hi;
                let net_at = |mu: f64| -> f64 {
                    g.iter()
                        .map(|&i| {
                            solve_1d_l1(
                                adj[i] - mu,
                                denoms[i],
                                prev_weights[i],
                                lambda,
                                tc_vec[i],
                                max_w,
                            )
                        })
                        .sum()
                };
                while net_at(lo) < 0.0 && lo > -1e12 {
                    lo *= 2.0;
                }
                while net_at(hi) > 0.0 && hi < 1e12 {
                    hi *= 2.0;
                }
                let mut mu = 0.0;
                for _ in 0..50 {
                    mu = 0.5 * (lo + hi);
                    let net = net_at(mu);
                    if net.abs() < 1e-10 {
                        break;
                    }
                    if net > 0.0 {
                        lo = mu;
                    } else {
                        hi = mu;
                    }
                }
                for &i in g {
                    w[i] = solve_1d_l1(
                        adj[i] - mu,
                        denoms[i],
                        prev_weights[i],
                        lambda,
                        tc_vec[i],
                        max_w,
                    );
                }
            }
            w
        };

        let solve_for_lambda = |lambda: f64| -> Vec<f64> {
            if exposures.is_empty() {
                return solve_groups(&[], lambda);
            }
            if exposures.len() == 1 {
                let row = &exposures[0];
                let dot_at = |nu: f64| -> (f64, Vec<f64>) {
                    let w = solve_groups(&[nu], lambda);
                    let dot = w.iter().zip(row).map(|(wi, ei)| wi * ei).sum();
                    (dot, w)
                };
                let (dot0, w0) = dot_at(0.0);
                if dot0.abs() < 1e-7 {
                    return w0;
                }
                let mut hi = (base_span + lambda).max(1e-4);
                let mut lo = -hi;
                while dot_at(lo).0 < 0.0 && lo > -1e9 {
                    lo *= 2.0;
                }
                while dot_at(hi).0 > 0.0 && hi < 1e9 {
                    hi *= 2.0;
                }
                // Guard when exposure is constant within every group (dot == 0 for any nu).
                if dot_at(lo).0 < 0.0 || dot_at(hi).0 > 0.0 {
                    return w0;
                }
                let mut best_w = w0;
                for _ in 0..40 {
                    let mid = 0.5 * (lo + hi);
                    let (dot, w) = dot_at(mid);
                    best_w = w;
                    if dot.abs() < 1e-7 {
                        break;
                    }
                    if dot > 0.0 {
                        lo = mid;
                    } else {
                        hi = mid;
                    }
                }
                return best_w;
            }

            // General multi-exposure damped dual ascent (convex dual is concave in nu).
            let mut nu = vec![0.0; exposures.len()];
            let step = (max_d * 0.5).max(1e-6);
            let mut w = solve_groups(&nu, lambda);
            for iter in 0..120 {
                let mut max_res = 0.0_f64;
                let alpha_step = step / (1.0 + 0.02 * iter as f64);
                for (m, row) in exposures.iter().enumerate() {
                    let res: f64 = w.iter().zip(row).map(|(wi, ei)| wi * ei).sum();
                    nu[m] += alpha_step * res;
                    if res.abs() > max_res {
                        max_res = res.abs();
                    }
                }
                w = solve_groups(&nu, lambda);
                if max_res < 1e-6 {
                    break;
                }
            }
            w
        };

        let mut target_w = solve_for_lambda(0.0);
        let gross0: f64 = target_w.iter().map(|w| w.abs()).sum();
        if gross0 > max_gross {
            let mut lam_lo = 0.0_f64;
            let mut lam_hi = base_span.max(1e-4);
            while solve_for_lambda(lam_hi)
                .iter()
                .map(|w| w.abs())
                .sum::<f64>()
                > max_gross
                && lam_hi < 1e9
            {
                lam_hi *= 2.0;
            }
            let mut feasible_w = solve_for_lambda(lam_hi);
            for _ in 0..40 {
                let lam_mid = 0.5 * (lam_lo + lam_hi);
                let w = solve_for_lambda(lam_mid);
                let gross: f64 = w.iter().map(|x| x.abs()).sum();
                if gross > max_gross {
                    lam_lo = lam_mid;
                } else {
                    lam_hi = lam_mid;
                    feasible_w = w;
                    if (max_gross - gross).abs() < 1e-5 {
                        break;
                    }
                }
            }
            target_w = feasible_w;
        }

        if let Some(tv) = target_bar_vol {
            let port_vol = target_w
                .iter()
                .zip(&vols)
                .map(|(w, v)| (w * v).powi(2))
                .sum::<f64>()
                .sqrt();
            apply_vol_target(&mut target_w, port_vol, tv, max_gross, max_w);
        }

        Ok(target_w)
    }
}

#[derive(Debug, Clone)]
pub struct ShrunkCovConfig {
    pub neutral: L1NeutralConfig,
    /// Number of return observations used for sample covariance estimation.
    pub window: usize,
    /// Shrinkage intensity toward the diagonal variance matrix in `[0.0, 1.0]`.
    pub shrinkage: f64,
    /// Lower bound on per-asset volatility.
    pub vol_floor: f64,
    /// Optional EWMA decay in `(0.0, 1.0)`; `None` uses equal-weight sample covariance.
    pub ewma_decay: Option<f64>,
}

/// Dollar-neutral, gross-capped, L1-cost-penalised optimiser with shrunk covariance.
///
/// Solves `min_w 0.5 * gamma * w^T Sigma w - alpha^T w + tc * ||w - w_prev||_1`
/// subject to `sum(w) = 0`, `||w||_1 <= max_gross_leverage`, and `|w_i| <= max_single_weight`
/// via augmented-Lagrangian cyclic coordinate descent reusing `solve_1d_l1`.
pub struct ShrunkCovOptimiser {
    config: ShrunkCovConfig,
}

impl ShrunkCovOptimiser {
    pub fn new(config: ShrunkCovConfig) -> Result<Self, TauError> {
        validate_neutral_config(&config.neutral)?;
        if config.window < 2 {
            return Err(TauError::InvalidConfig(
                "covariance window must be at least 2".into(),
            ));
        }
        if !config.shrinkage.is_finite() || !(0.0..=1.0).contains(&config.shrinkage) {
            return Err(TauError::InvalidConfig(
                "covariance shrinkage must lie in [0, 1]".into(),
            ));
        }
        if !config.vol_floor.is_finite() || config.vol_floor <= 0.0 {
            return Err(TauError::InvalidConfig(
                "volatility floor must be positive".into(),
            ));
        }
        if let Some(decay) = config.ewma_decay {
            if !decay.is_finite() || decay <= 0.0 || decay >= 1.0 {
                return Err(TauError::InvalidConfig(
                    "ewma decay must lie strictly between 0 and 1".into(),
                ));
            }
        }
        Ok(Self { config })
    }

    fn estimate_covariance(&self, history: &PriceHistory) -> Vec<f64> {
        let n = history.asset_count();
        let w = self.config.window;
        let floor2 = self.config.vol_floor * self.config.vol_floor;
        let series = history.series();
        let s_len = series.first().map_or(0, |d| d.len());
        if s_len <= w {
            let mut cov = vec![0.0; n * n];
            for i in 0..n {
                cov[i * n + i] = floor2;
            }
            return cov;
        }

        let mut rets = vec![0.0; n * w];
        let mut means = vec![0.0; n];
        let mut weights = vec![1.0 / w as f64; w];
        if let Some(decay) = self.config.ewma_decay {
            let mut wt = 1.0;
            let mut total = 0.0;
            for t in (0..w).rev() {
                weights[t] = wt;
                total += wt;
                wt *= decay;
            }
            for wt_i in &mut weights {
                *wt_i /= total;
            }
        }

        for i in 0..n {
            let s = &series[i];
            let mut mean = 0.0;
            for t in 0..w {
                let idx = s_len - w + t;
                let r = (s[idx] / s[idx - 1]).ln();
                rets[i * w + t] = r;
                mean += weights[t] * r;
            }
            means[i] = mean;
        }

        let eff_denom = if self.config.ewma_decay.is_some() {
            let sum_w2: f64 = weights.iter().map(|wt| wt * wt).sum();
            (1.0 - sum_w2).max(1e-9)
        } else {
            (w as f64 - 1.0) / w as f64
        };

        let mut cov = vec![0.0; n * n];
        for i in 0..n {
            for j in i..n {
                let mut acc = 0.0;
                for t in 0..w {
                    acc += weights[t] * (rets[i * w + t] - means[i]) * (rets[j * w + t] - means[j]);
                }
                let val = acc / eff_denom;
                if i == j {
                    cov[i * n + i] = val.max(floor2);
                } else {
                    let shrunk = (1.0 - self.config.shrinkage) * val;
                    cov[i * n + j] = shrunk;
                    cov[j * n + i] = shrunk;
                }
            }
        }
        cov
    }
}

impl Optimiser for ShrunkCovOptimiser {
    fn min_bars(&self) -> usize {
        self.config.window + 1
    }

    fn rebalance(
        &self,
        z_scores: &[f64],
        history: &PriceHistory,
        prev_weights: &[f64],
    ) -> Result<Vec<f64>, TauError> {
        self.rebalance_with_context(
            z_scores,
            history,
            prev_weights,
            &RebalanceContext::default(),
        )
    }

    fn rebalance_with_context(
        &self,
        z_scores: &[f64],
        history: &PriceHistory,
        prev_weights: &[f64],
        ctx: &RebalanceContext<'_>,
    ) -> Result<Vec<f64>, TauError> {
        let n = history.asset_count();
        if z_scores.len() != n {
            return Err(TauError::DimensionMismatch {
                expected: n,
                actual: z_scores.len(),
            });
        }
        if prev_weights.len() != n {
            return Err(TauError::DimensionMismatch {
                expected: n,
                actual: prev_weights.len(),
            });
        }

        let cov = self.estimate_covariance(history);
        let gamma = self.config.neutral.risk_aversion;
        let tc_vec = resolve_tc_vec(n, self.config.neutral.tc_bps, ctx.tc_bps)?;
        let target_bar_vol = validate_target_vol(ctx.target_bar_vol)?;
        let max_w = self.config.neutral.max_single_weight;
        let max_gross = self.config.neutral.max_gross_leverage;

        let alpha: Vec<f64> = (0..n)
            .map(|i| self.config.neutral.expected_ic * cov[i * n + i].sqrt() * z_scores[i])
            .collect();

        let avg_diag = ((0..n).map(|i| cov[i * n + i]).sum::<f64>() / n as f64 * gamma).max(1e-8);
        let mut rho_eq = 2.0 * avg_diag;
        let mut rho_gr = 0.5 * avg_diag;
        let max_rho_eq = 1_000.0 * avg_diag;
        let max_rho_gr = 100.0 * avg_diag;

        let mut w: Vec<f64> = prev_weights
            .iter()
            .map(|&x| x.clamp(-max_w, max_w))
            .collect();
        let mut net: f64 = w.iter().sum();
        let mut sigma_w = vec![0.0; n];
        for (i, sw) in sigma_w.iter_mut().enumerate() {
            let mut acc = 0.0;
            let row = i * n;
            for j in 0..n {
                acc += cov[row + j] * w[j];
            }
            *sw = acc;
        }

        let mut mu = 0.0_f64;
        let mut lambda = 0.0_f64;
        let mut gross = 0.0_f64;

        for outer in 0..800 {
            let mut max_dw = 0.0_f64;
            for i in 0..n {
                let old = w[i];
                let row = i * n;
                let off_diag = sigma_w[i] - cov[row + i] * old;
                let other_net = net - old;
                let diag = (gamma * cov[row + i] + rho_eq).max(1e-10);
                let rhs = alpha[i] - mu - gamma * off_diag - rho_eq * other_net;
                let new_w = solve_1d_l1(rhs, diag, prev_weights[i], lambda, tc_vec[i], max_w);
                let delta = new_w - old;
                if delta.abs() > 0.0 {
                    w[i] = new_w;
                    net += delta;
                    for k in 0..n {
                        sigma_w[k] += cov[row + k] * delta;
                    }
                    if delta.abs() > max_dw {
                        max_dw = delta.abs();
                    }
                }
            }

            // Recompute exact sums to avoid floating-point drift.
            net = w.iter().sum();
            gross = w.iter().map(|x| x.abs()).sum();

            mu += rho_eq * net;
            lambda = (lambda + rho_gr * (gross - max_gross)).max(0.0);

            if max_dw < 1e-8 && net.abs() < 1e-6 && gross <= max_gross + 1e-6 {
                break;
            }
            if (outer + 1) % 40 == 0 {
                if net.abs() > 1e-4 {
                    rho_eq = (rho_eq * 1.5).min(max_rho_eq);
                }
                if gross > max_gross + 1e-4 {
                    rho_gr = (rho_gr * 1.5).min(max_rho_gr);
                }
            }
        }

        // Guard against tiny residual violations from finite augmented-Lagrangian iterations.
        if gross > max_gross && gross > 0.0 {
            let scale = max_gross / gross;
            for x in &mut w {
                *x *= scale;
            }
        }

        if let Some(tv) = target_bar_vol {
            let mut p_var = 0.0_f64;
            for i in 0..n {
                let row = i * n;
                let mut sw = 0.0;
                for j in 0..n {
                    sw += cov[row + j] * w[j];
                }
                p_var += w[i] * sw;
            }
            apply_vol_target(&mut w, p_var.max(0.0).sqrt(), tv, max_gross, max_w);
        }

        Ok(w)
    }
}
