use crate::domain::PriceHistory;
use crate::error::TauError;

use super::{
    DiagonalVolModel, Optimiser, RebalanceContext, RiskModel, build_group_indices,
    normalize_exposures, resolve_tc_vec, resolve_tradable_mask, solve_1d_l1,
    target_vol_by_risk_aversion, validate_target_vol,
};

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

pub(super) fn validate_neutral_config(config: &L1NeutralConfig) -> Result<(), TauError> {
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
        let mut tradable = resolve_tradable_mask(n, ctx.tradable_mask)?;
        for (i, series) in history.series().iter().enumerate() {
            if series.back().is_some_and(|price| !price.is_finite()) {
                tradable[i] = false;
            }
        }
        let groups = build_group_indices(n, ctx.neutral_groups)?;
        let exposures = normalize_exposures(n, ctx.neutral_exposures)?;

        let vols = self.risk_model.volatilities(history);
        let alpha: Vec<f64> = (0..n)
            .map(|i| self.config.expected_ic * vols[i] * z_scores[i])
            .collect();
        let max_w = self.config.max_single_weight;
        let max_gross = self.config.max_gross_leverage;
        let max_exp = exposures
            .iter()
            .flat_map(|row| row.iter())
            .map(|x| x.abs())
            .fold(0.0_f64, f64::max);
        let solve_at_gamma = |gamma: f64| -> Vec<f64> {
            let denoms: Vec<f64> = (0..n)
                .map(|i| (gamma * vols[i] * vols[i]).max(1e-10))
                .collect();
            let max_a = alpha.iter().map(|x| x.abs()).fold(0.0_f64, f64::max);
            let max_tc = tc_vec.iter().copied().fold(0.0_f64, f64::max);
            let max_d = denoms.iter().copied().fold(1e-10_f64, f64::max);
            let min_d = denoms.iter().copied().fold(f64::INFINITY, f64::min);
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
                                    if tradable[i] { max_w } else { 0.0 },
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
                            if tradable[i] { max_w } else { 0.0 },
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
                // Each normalized exposure row has squared norm N, so the dual gradient's
                // Lipschitz constant is bounded by M*N/min_d. Keep the step below its
                // reciprocal to avoid the universe-size-dependent overshoot.
                let mut nu = vec![0.0; exposures.len()];
                let step = min_d / (2.0 * n as f64 * exposures.len() as f64);
                let mut w = solve_groups(&nu, lambda);
                for _ in 0..120 {
                    let mut max_res = 0.0_f64;
                    for (m, row) in exposures.iter().enumerate() {
                        let res: f64 = w.iter().zip(row).map(|(wi, ei)| wi * ei).sum();
                        nu[m] += step * res;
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

            target_w
        };

        let portfolio_vol = |weights: &[f64]| {
            weights
                .iter()
                .zip(&vols)
                .map(|(w, v)| (w * v).powi(2))
                .sum::<f64>()
                .sqrt()
        };
        let target_w = match target_bar_vol {
            Some(tv) => target_vol_by_risk_aversion(
                self.config.risk_aversion,
                tv,
                solve_at_gamma,
                portfolio_vol,
            ),
            None => solve_at_gamma(self.config.risk_aversion),
        };

        Ok(target_w)
    }
}
