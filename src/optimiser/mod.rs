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

/// Maps composite alpha forecasts and current positions to target portfolio weights.
pub trait Optimiser: Send + Sync {
    fn min_bars(&self) -> usize;
    fn rebalance(
        &self,
        z_scores: &[f64],
        history: &PriceHistory,
        prev_weights: &[f64],
    ) -> Result<Vec<f64>, TauError>;
}

#[derive(Debug, Clone)]
pub struct L1NeutralConfig {
    pub risk_aversion: f64,
    pub expected_ic: f64,
    pub tc_bps: f64,
    pub max_single_weight: f64,
    pub max_gross_leverage: f64,
}

/// Solves the dollar-neutral, L1-cost-penalized allocation problem via soft-thresholding.
pub struct L1NeutralOptimiser<R: RiskModel = DiagonalVolModel> {
    config: L1NeutralConfig,
    risk_model: R,
}

impl<R: RiskModel> L1NeutralOptimiser<R> {
    pub fn new(config: L1NeutralConfig, risk_model: R) -> Result<Self, TauError> {
        if config.risk_aversion <= 0.0
            || config.expected_ic <= 0.0
            || config.tc_bps < 0.0
            || config.max_single_weight <= 0.0
            || config.max_gross_leverage <= 0.0
        {
            return Err(TauError::InvalidConfig(
                "optimiser parameters must be positive (tc_bps >= 0)".into(),
            ));
        }
        Ok(Self { config, risk_model })
    }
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

        let vols = self.risk_model.volatilities(history);
        let alpha: Vec<f64> = (0..n)
            .map(|i| self.config.expected_ic * vols[i] * z_scores[i])
            .collect();
        let tc = self.config.tc_bps * 1e-4;

        let solve_for_mu = |mu: f64| -> Vec<f64> {
            (0..n)
                .map(|i| {
                    let denom = (self.config.risk_aversion * vols[i] * vols[i]).max(1e-10);
                    let grad_at_prev = (alpha[i] - mu) - denom * prev_weights[i];

                    let w_star = if grad_at_prev > tc {
                        (alpha[i] - mu - tc) / denom
                    } else if grad_at_prev < -tc {
                        (alpha[i] - mu + tc) / denom
                    } else {
                        prev_weights[i] // L1 no-trade band
                    };
                    w_star.clamp(
                        -self.config.max_single_weight,
                        self.config.max_single_weight,
                    )
                })
                .collect()
        };

        let max_a = alpha.iter().map(|x| x.abs()).fold(0.0_f64, f64::max);
        let max_v2 = vols.iter().map(|v| v * v).fold(1e-6_f64, f64::max);
        let span = max_a + tc + self.config.risk_aversion * max_v2 * self.config.max_single_weight
            + 0.5;

        let (mut lo, mut hi) = (-span, span);
        for _ in 0..50 {
            let mid = 0.5 * (lo + hi);
            let net: f64 = solve_for_mu(mid).iter().sum();
            if net > 0.0 {
                lo = mid;
            } else {
                hi = mid;
            }
        }

        let mut target_w = solve_for_mu(0.5 * (lo + hi));

        let gross: f64 = target_w.iter().map(|w| w.abs()).sum();
        if gross > self.config.max_gross_leverage {
            let scale = self.config.max_gross_leverage / gross;
            for w in &mut target_w {
                *w *= scale;
            }
        }

        Ok(target_w)
    }
}
