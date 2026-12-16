use crate::domain::PriceHistory;
use crate::error::TauError;

use super::diagonal::validate_neutral_config;
use super::{
    L1NeutralConfig, Optimiser, RebalanceContext, resolve_tc_vec, resolve_tradable_mask,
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
            let mut mean = 0.0;
            for t in 0..w {
                let idx = s_len - w + t;
                let r = (history.price(i, idx).unwrap() / history.price(i, idx - 1).unwrap()).ln();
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
        if ctx.neutral_groups.is_some() || ctx.neutral_exposures.is_some() {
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
        let mut tradable = resolve_tradable_mask(n, ctx.tradable_mask)?;
        for (i, series) in history.series().iter().enumerate() {
            if series.back().is_some_and(|price| !price.is_finite()) {
                tradable[i] = false;
            }
        }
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
