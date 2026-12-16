use crate::domain::PortfolioState;
use crate::error::TauError;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KillSwitchMode {
    /// Permanently latch zero target weights after a drawdown breach.
    Flatten,
    /// Abort engine execution immediately with TauError::RiskBreach.
    Halt,
}

#[derive(Debug, Clone)]
pub struct RiskLimits {
    pub max_drawdown: f64,
    pub max_single_weight: f64,
    pub max_gross_leverage: f64,
    pub max_net_exposure: f64,
}

#[derive(Debug, Clone, PartialEq)]
pub enum RiskDecision {
    Approved(Vec<f64>),
    Flatten { reason: String },
}

#[derive(Debug, Clone)]
pub struct RiskGuard {
    limits: RiskLimits,
    mode: KillSwitchMode,
}

impl RiskGuard {
    pub fn new(limits: RiskLimits, mode: KillSwitchMode) -> Result<Self, TauError> {
        if limits.max_drawdown <= 0.0
            || limits.max_single_weight <= 0.0
            || limits.max_gross_leverage <= 0.0
            || limits.max_net_exposure < 0.0
        {
            return Err(TauError::InvalidConfig(
                "risk limits must be positive (max_net_exposure >= 0)".into(),
            ));
        }
        Ok(Self { limits, mode })
    }

    pub fn check_drawdown(
        &self,
        portfolio: &PortfolioState,
    ) -> Result<Option<RiskDecision>, TauError> {
        let dd = portfolio.current_drawdown();
        if dd >= self.limits.max_drawdown {
            let reason = format!(
                "drawdown {:.4} breached limit {:.4}",
                dd, self.limits.max_drawdown
            );
            return match self.mode {
                KillSwitchMode::Flatten => Ok(Some(RiskDecision::Flatten { reason })),
                KillSwitchMode::Halt => Err(TauError::RiskBreach(reason)),
            };
        }
        Ok(None)
    }

    pub fn evaluate(
        &self,
        proposed_weights: &[f64],
        portfolio: &PortfolioState,
    ) -> Result<RiskDecision, TauError> {
        if proposed_weights.len() != portfolio.asset_count() {
            return Err(TauError::DimensionMismatch {
                expected: portfolio.asset_count(),
                actual: proposed_weights.len(),
            });
        }

        if let Some(decision) = self.check_drawdown(portfolio)? {
            return Ok(decision);
        }

        let mut gross = 0.0;
        let mut net = 0.0;
        for (i, &w) in proposed_weights.iter().enumerate() {
            if !w.is_finite() {
                return Err(TauError::RiskBreach(format!(
                    "non-finite target weight at index {i}"
                )));
            }
            if w.abs() > self.limits.max_single_weight + 1e-9 {
                return Err(TauError::RiskBreach(format!(
                    "asset {i} weight {:.4} exceeds cap {:.4}",
                    w.abs(),
                    self.limits.max_single_weight
                )));
            }
            gross += w.abs();
            net += w;
        }

        if gross > self.limits.max_gross_leverage + 1e-9 {
            return Err(TauError::RiskBreach(format!(
                "gross leverage {gross:.4} exceeds cap {:.4}",
                self.limits.max_gross_leverage
            )));
        }

        if net.abs() > self.limits.max_net_exposure + 1e-9 {
            return Err(TauError::RiskBreach(format!(
                "net exposure {:.4} exceeds tolerance {:.4}",
                net.abs(),
                self.limits.max_net_exposure
            )));
        }

        Ok(RiskDecision::Approved(proposed_weights.to_vec()))
    }
}
