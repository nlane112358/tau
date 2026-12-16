use crate::domain::PriceHistory;
use crate::error::TauError;
use rayon::prelude::*;

use super::diagonal::validate_neutral_config;
use super::{
    L1NeutralConfig, Optimiser, RebalanceContext, resolve_market_tradability, resolve_tc_vec,
    solve_1d_l1, target_vol_by_risk_aversion, validate_target_vol,
};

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
        let s_len = history.len();
        if s_len <= w {
            let mut cov = vec![0.0; n * n];
            for i in 0..n {
                cov[i * n + i] = floor2;
            }
            return cov;
        }

        let mut rets = vec![f64::NAN; n * w];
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
            for t in 0..w {
                let idx = s_len - w + t;
                let previous = history.price(i, idx - 1).unwrap_or(f64::NAN);
                let current = history.price(i, idx).unwrap_or(f64::NAN);
                if previous.is_finite() && current.is_finite() && previous > 0.0 && current > 0.0 {
                    rets[i * w + t] = (current / previous).ln();
                }
            }
        }

        let compute_upper_row = |i: usize| {
            let mut row = Vec::with_capacity(n - i);
            for j in i..n {
                let valid_weight: f64 = (0..w)
                    .filter(|&t| rets[i * w + t].is_finite() && rets[j * w + t].is_finite())
                    .map(|t| weights[t])
                    .sum();
                let count = (0..w)
                    .filter(|&t| rets[i * w + t].is_finite() && rets[j * w + t].is_finite())
                    .count();
                if count < 2 || valid_weight <= 0.0 {
                    row.push(if i == j { floor2 } else { 0.0 });
                    continue;
                }
                let mean_i = (0..w)
                    .filter(|&t| rets[i * w + t].is_finite() && rets[j * w + t].is_finite())
                    .map(|t| weights[t] * rets[i * w + t])
                    .sum::<f64>()
                    / valid_weight;
                let mean_j = (0..w)
                    .filter(|&t| rets[i * w + t].is_finite() && rets[j * w + t].is_finite())
                    .map(|t| weights[t] * rets[j * w + t])
                    .sum::<f64>()
                    / valid_weight;
                let mut acc = 0.0;
                for t in 0..w {
                    let ri = rets[i * w + t];
                    let rj = rets[j * w + t];
                    if ri.is_finite() && rj.is_finite() {
                        acc += weights[t] * (ri - mean_i) * (rj - mean_j);
                    }
                }
                let sum_w2: f64 = (0..w)
                    .filter(|&t| rets[i * w + t].is_finite() && rets[j * w + t].is_finite())
                    .map(|t| (weights[t] / valid_weight).powi(2))
                    .sum();
                let denom = (1.0 - sum_w2).max(1e-9);
                let val = (acc / valid_weight) / denom;
                if i == j {
                    row.push(val.max(floor2));
                } else {
                    row.push((1.0 - self.config.shrinkage) * val);
                }
            }
            row
        };

        // Keep Rayon overhead out of small universes or short covariance windows.
        let work = n.saturating_mul(n).saturating_mul(w);
        let upper_rows: Vec<Vec<f64>> = if work >= 16_384 {
            (0..n).into_par_iter().map(&compute_upper_row).collect()
        } else {
            (0..n).map(compute_upper_row).collect()
        };

        let mut cov = vec![0.0; n * n];
        for (i, row) in upper_rows.into_iter().enumerate() {
            for (offset, value) in row.into_iter().enumerate() {
                let j = i + offset;
                cov[i * n + j] = value;
                cov[j * n + i] = value;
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
        if ctx.neutral_groups.is_some()
            || ctx.neutral_exposures.is_some()
            || ctx.flat_neutral_exposures.is_some()
        {
            return Err(TauError::InvalidConfig(
                "ShrunkCovOptimiser does not support group or factor neutrality".into(),
            ));
        }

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
        let tc_vec = resolve_tc_vec(n, self.config.neutral.tc_bps, ctx.tc_bps)?;
        let target_bar_vol = validate_target_vol(ctx.target_bar_vol)?;
        let tradable = resolve_market_tradability(history, ctx.tradable_mask)?;
        let max_w = self.config.neutral.max_single_weight;
        let max_gross = self.config.neutral.max_gross_leverage;

        let alpha: Vec<f64> = (0..n)
            .map(|i| self.config.neutral.expected_ic * cov[i * n + i].sqrt() * z_scores[i])
            .collect();

        let solve_at_gamma = |gamma: f64| -> Vec<f64> {
            let avg_diag =
                ((0..n).map(|i| cov[i * n + i]).sum::<f64>() / n as f64 * gamma).max(1e-8);
            let mut rho_eq = 2.0 * avg_diag;
            let mut rho_gr = 0.5 * avg_diag;
            let max_rho_eq = 1_000.0 * avg_diag;
            let max_rho_gr = 100.0 * avg_diag;

            let mut w: Vec<f64> = prev_weights
                .iter()
                .enumerate()
                .map(|(i, &x)| {
                    if tradable[i] {
                        x.clamp(-max_w, max_w)
                    } else {
                        0.0
                    }
                })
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
            let mut gross: f64;

            for outer in 0..800 {
                let mut max_dw = 0.0_f64;
                for i in 0..n {
                    let old = w[i];
                    let row = i * n;
                    let off_diag = sigma_w[i] - cov[row + i] * old;
                    let other_net = net - old;
                    let diag = (gamma * cov[row + i] + rho_eq).max(1e-10);
                    let rhs = alpha[i] - mu - gamma * off_diag - rho_eq * other_net;
                    let new_w = solve_1d_l1(
                        rhs,
                        diag,
                        prev_weights[i],
                        lambda,
                        tc_vec[i],
                        if tradable[i] { max_w } else { 0.0 },
                    );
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

            w
        };

        let portfolio_vol = |weights: &[f64]| {
            let mut p_var = 0.0_f64;
            for i in 0..n {
                let row = i * n;
                let mut sw = 0.0;
                for j in 0..n {
                    sw += cov[row + j] * weights[j];
                }
                p_var += weights[i] * sw;
            }
            p_var.max(0.0).sqrt()
        };
        let w = match target_bar_vol {
            Some(tv) => target_vol_by_risk_aversion(
                self.config.neutral.risk_aversion,
                tv,
                solve_at_gamma,
                portfolio_vol,
            ),
            None => solve_at_gamma(self.config.neutral.risk_aversion),
        };

        Ok(w)
    }
}

/// Configuration for a PCA factor covariance model.
#[derive(Debug, Clone)]
pub struct FactorCovConfig {
    pub neutral: L1NeutralConfig,
    pub window: usize,
    pub factor_count: usize,
    pub vol_floor: f64,
    pub ewma_decay: Option<f64>,
}

struct FactorRiskModel {
    factor_count: usize,
    loadings: Vec<f64>,
    specific_var: Vec<f64>,
    diagonal: Vec<f64>,
}

/// Dollar-neutral L1 optimizer using a PCA factor covariance (`B Bᵀ + D`).
/// Its coordinate updates cost O(NK), where K is the configured number of factors.
pub struct FactorCovOptimiser {
    config: FactorCovConfig,
}

impl FactorCovOptimiser {
    pub fn new(config: FactorCovConfig) -> Result<Self, TauError> {
        validate_neutral_config(&config.neutral)?;
        if config.window < 2 {
            return Err(TauError::InvalidConfig(
                "factor covariance window must be at least 2".into(),
            ));
        }
        if config.factor_count == 0 {
            return Err(TauError::InvalidConfig(
                "factor_count must be at least 1".into(),
            ));
        }
        if !config.vol_floor.is_finite() || config.vol_floor <= 0.0 {
            return Err(TauError::InvalidConfig(
                "volatility floor must be positive".into(),
            ));
        }
        if config
            .ewma_decay
            .is_some_and(|decay| !decay.is_finite() || decay <= 0.0 || decay >= 1.0)
        {
            return Err(TauError::InvalidConfig(
                "ewma decay must lie strictly between 0 and 1".into(),
            ));
        }
        Ok(Self { config })
    }

    fn estimate_factor_model(&self, history: &PriceHistory) -> FactorRiskModel {
        let n = history.asset_count();
        let w = self.config.window;
        let floor2 = self.config.vol_floor.powi(2);
        let k = self.config.factor_count.min(n).min(w);
        let mut weights = vec![1.0 / w as f64; w];
        if let Some(decay) = self.config.ewma_decay {
            let mut value = 1.0;
            let mut total = 0.0;
            for t in (0..w).rev() {
                weights[t] = value;
                total += value;
                value *= decay;
            }
            for weight in &mut weights {
                *weight /= total;
            }
        }
        let sum_w2 = weights.iter().map(|weight| weight * weight).sum::<f64>();
        let denom = (1.0 - sum_w2).max(1e-9);
        let mut returns = vec![f64::NAN; n * w];
        let mut counts = vec![0usize; n];
        let mut means = vec![0.0; n];
        let history_len = history.len();
        if history_len > w {
            for i in 0..n {
                let mut weight_sum = 0.0;
                for t in 0..w {
                    let idx = history_len - w + t;
                    let p0 = history.price(i, idx - 1).unwrap_or(f64::NAN);
                    let p1 = history.price(i, idx).unwrap_or(f64::NAN);
                    if p0.is_finite() && p1.is_finite() && p0 > 0.0 && p1 > 0.0 {
                        let ret = (p1 / p0).ln();
                        returns[i * w + t] = ret;
                        means[i] += weights[t] * ret;
                        weight_sum += weights[t];
                        counts[i] += 1;
                    }
                }
                if weight_sum > 0.0 {
                    means[i] /= weight_sum;
                }
            }
        }

        let min_observations = w;
        let mut observations = vec![0.0; n * w];
        let mut diagonal = vec![floor2; n];
        for i in 0..n {
            if counts[i] < min_observations {
                continue;
            }
            for t in 0..w {
                let ret = returns[i * w + t];
                if ret.is_finite() {
                    observations[i * w + t] = (weights[t] / denom).sqrt() * (ret - means[i]);
                }
            }
            diagonal[i] = observations[i * w..(i + 1) * w]
                .iter()
                .map(|value| value * value)
                .sum::<f64>()
                .max(floor2);
        }

        let covariance_times = |vector: &[f64]| -> Vec<f64> {
            let mut projections = vec![0.0; w];
            for i in 0..n {
                for t in 0..w {
                    projections[t] += observations[i * w + t] * vector[i];
                }
            }
            let mut result = vec![0.0; n];
            for i in 0..n {
                for t in 0..w {
                    result[i] += observations[i * w + t] * projections[t];
                }
            }
            result
        };

        let mut vectors: Vec<Vec<f64>> = Vec::with_capacity(k);
        let mut eigenvalues: Vec<f64> = Vec::with_capacity(k);
        for factor in 0..k {
            let mut vector: Vec<f64> = (0..n)
                .map(|i| (((i + 1) * (factor + 3)) as f64).sin())
                .collect();
            normalize_vector(&mut vector);
            for _ in 0..64 {
                let mut next = covariance_times(&vector);
                for (previous, &eigenvalue) in vectors.iter().zip(&eigenvalues) {
                    let projection = dot_product(&next, previous);
                    for (value, &basis) in next.iter_mut().zip(previous) {
                        *value -= eigenvalue * projection * basis;
                    }
                }
                if normalize_vector(&mut next) <= 1e-14 {
                    break;
                }
                let alignment = dot_product(&next, &vector).abs();
                vector = next;
                if 1.0 - alignment < 1e-10 {
                    break;
                }
            }
            let mut transformed = covariance_times(&vector);
            for (previous, &eigenvalue) in vectors.iter().zip(&eigenvalues) {
                let projection = dot_product(&vector, previous);
                for (value, &basis) in transformed.iter_mut().zip(previous) {
                    *value -= eigenvalue * projection * basis;
                }
            }
            let eigenvalue = dot_product(&vector, &transformed).max(0.0);
            if eigenvalue <= floor2 * 1e-8 {
                break;
            }
            vectors.push(vector);
            eigenvalues.push(eigenvalue);
        }

        let factor_count = vectors.len();
        let mut loadings = vec![0.0; n * factor_count];
        let mut specific_var = vec![floor2; n];
        for i in 0..n {
            let explained: f64 = (0..factor_count)
                .map(|factor| {
                    let loading = vectors[factor][i] * eigenvalues[factor].sqrt();
                    loadings[i * factor_count + factor] = loading;
                    loading * loading
                })
                .sum();
            specific_var[i] = (diagonal[i] - explained).max(floor2);
            diagonal[i] = explained + specific_var[i];
        }

        FactorRiskModel {
            factor_count,
            loadings,
            specific_var,
            diagonal,
        }
    }
}

fn dot_product(left: &[f64], right: &[f64]) -> f64 {
    left.iter().zip(right).map(|(a, b)| a * b).sum()
}

fn normalize_vector(vector: &mut [f64]) -> f64 {
    let norm = dot_product(vector, vector).sqrt();
    if norm > 0.0 {
        for value in vector {
            *value /= norm;
        }
    }
    norm
}

impl Optimiser for FactorCovOptimiser {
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
        if ctx.neutral_groups.is_some()
            || ctx.neutral_exposures.is_some()
            || ctx.flat_neutral_exposures.is_some()
        {
            return Err(TauError::InvalidConfig(
                "FactorCovOptimiser does not support group or factor neutrality".into(),
            ));
        }
        let risk = self.estimate_factor_model(history);
        let tc = resolve_tc_vec(n, self.config.neutral.tc_bps, ctx.tc_bps)?;
        let target_vol = validate_target_vol(ctx.target_bar_vol)?;
        let tradable = resolve_market_tradability(history, ctx.tradable_mask)?;
        let max_w = self.config.neutral.max_single_weight;
        let max_gross = self.config.neutral.max_gross_leverage;
        let alpha: Vec<f64> = (0..n)
            .map(|i| self.config.neutral.expected_ic * risk.diagonal[i].sqrt() * z_scores[i])
            .collect();

        let solve_at_gamma = |gamma: f64| -> Vec<f64> {
            let avg_diag = (risk.diagonal.iter().sum::<f64>() / n as f64 * gamma).max(1e-8);
            let mut rho_eq = 2.0 * avg_diag;
            let mut rho_gr = 0.5 * avg_diag;
            let max_rho_eq = 1_000.0 * avg_diag;
            let max_rho_gr = 100.0 * avg_diag;
            let mut weights: Vec<f64> = prev_weights
                .iter()
                .enumerate()
                .map(|(i, &weight)| {
                    if tradable[i] {
                        weight.clamp(-max_w, max_w)
                    } else {
                        0.0
                    }
                })
                .collect();
            let mut factor_exposure = vec![0.0; risk.factor_count];
            for i in 0..n {
                for factor in 0..risk.factor_count {
                    factor_exposure[factor] +=
                        risk.loadings[i * risk.factor_count + factor] * weights[i];
                }
            }
            let mut net: f64 = weights.iter().sum();
            let mut mu = 0.0;
            let mut lambda = 0.0;
            let mut gross: f64;

            for outer in 0..800 {
                let mut max_delta = 0.0_f64;
                for i in 0..n {
                    let old = weights[i];
                    let base = i * risk.factor_count;
                    let mut sigma_i = risk.specific_var[i] * old;
                    for factor in 0..risk.factor_count {
                        sigma_i += risk.loadings[base + factor] * factor_exposure[factor];
                    }
                    let off_diagonal = sigma_i - risk.diagonal[i] * old;
                    let other_net = net - old;
                    let diag = (gamma * risk.diagonal[i] + rho_eq).max(1e-10);
                    let rhs = alpha[i] - mu - gamma * off_diagonal - rho_eq * other_net;
                    let new_weight = solve_1d_l1(
                        rhs,
                        diag,
                        prev_weights[i],
                        lambda,
                        tc[i],
                        if tradable[i] { max_w } else { 0.0 },
                    );
                    let delta = new_weight - old;
                    if delta != 0.0 {
                        weights[i] = new_weight;
                        net += delta;
                        for factor in 0..risk.factor_count {
                            factor_exposure[factor] += risk.loadings[base + factor] * delta;
                        }
                        max_delta = max_delta.max(delta.abs());
                    }
                }
                net = weights.iter().sum();
                gross = weights.iter().map(|weight| weight.abs()).sum();
                mu += rho_eq * net;
                lambda = (lambda + rho_gr * (gross - max_gross)).max(0.0);
                if max_delta < 1e-8 && net.abs() < 1e-6 && gross <= max_gross + 1e-6 {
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
            weights
        };

        let portfolio_vol = |weights: &[f64]| {
            let mut factor_exposure = vec![0.0; risk.factor_count];
            let mut variance = 0.0;
            for i in 0..n {
                variance += risk.specific_var[i] * weights[i] * weights[i];
                for factor in 0..risk.factor_count {
                    factor_exposure[factor] +=
                        risk.loadings[i * risk.factor_count + factor] * weights[i];
                }
            }
            variance += factor_exposure
                .iter()
                .map(|value| value * value)
                .sum::<f64>();
            variance.max(0.0).sqrt()
        };
        Ok(match target_vol {
            Some(target) => target_vol_by_risk_aversion(
                self.config.neutral.risk_aversion,
                target,
                solve_at_gamma,
                portfolio_vol,
            ),
            None => solve_at_gamma(self.config.neutral.risk_aversion),
        })
    }
}
