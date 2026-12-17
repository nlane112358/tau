//! Conditional European pricing under a fixed-log-jump Merton model.
use super::PricingModel;
use tau::{
    error::TauError,
    vol::{OptionKind, black_scholes},
};

#[derive(Debug, Clone, Copy)]
pub struct PricePair {
    pub call: f64,
    pub put: f64,
}

/// Risk-neutral pricing slice at a single observation time and maturity.
/// The jump law is a truncated, renormalised Poisson mixture; the component
/// spot factors are renormalised to preserve the forward exactly.
#[derive(Debug, Clone)]
pub struct PricingSlice {
    spot: f64,
    maturity: f64,
    model: PricingModel,
    vol: f64,
    components: Vec<(f64, f64)>, // probability, component spot
}

impl PricingSlice {
    pub fn new(
        spot: f64,
        variance: f64,
        maturity: f64,
        model: PricingModel,
    ) -> Result<Self, TauError> {
        model.validate()?;
        if !spot.is_finite()
            || spot <= 0.0
            || !variance.is_finite()
            || variance < 0.0
            || !maturity.is_finite()
            || !(0.0..=10.0).contains(&maturity)
            || model.jump_intensity * maturity > 20.0
        {
            return Err(TauError::InvalidMarketData("invalid pricing state".into()));
        }
        let vol = (model.variance_scale * variance + model.variance_shift)
            .max(model.variance_floor)
            .sqrt();
        if !vol.is_finite() {
            return Err(TauError::InvalidMarketData(
                "nonfinite pricing variance".into(),
            ));
        }
        let mean = model.jump_intensity * maturity;
        let mut components = Vec::new();
        if mean == 0.0 || model.jump_log_size == 0.0 {
            components.push((1.0, spot));
        } else {
            let jump = model.jump_log_size;
            let tilted_mean = mean * jump.exp();
            let compensation = -mean * jump.exp_m1();
            let mut weight = (-mean).exp();
            let mut mass = 0.0;
            let mut first_moment = 0.0;
            for n in 0..=160 {
                let factor = (compensation + f64::from(n) * jump).exp();
                mass += weight;
                first_moment += weight * factor;
                components.push((weight, factor));
                if f64::from(n) >= mean.max(tilted_mean)
                    && weight < 1e-17
                    && weight * factor < 1e-17
                {
                    break;
                }
                weight *= mean / f64::from(n + 1);
            }
            if (mass - 1.0).abs() > 1e-12 || (first_moment - 1.0).abs() > 1e-12 {
                return Err(TauError::InvalidMarketData(
                    "Poisson pricing tail too large".into(),
                ));
            }
            for (weight, factor) in &mut components {
                *weight /= mass;
                *factor *= spot * mass / first_moment;
                if !factor.is_finite() || *factor <= 0.0 {
                    return Err(TauError::InvalidMarketData("invalid component spot".into()));
                }
            }
        }
        Ok(Self {
            spot,
            maturity,
            model,
            vol,
            components,
        })
    }

    /// Prices in underlying index points. Deep ITM legs use put-call parity.
    pub fn prices(&self, strike: f64) -> Result<PricePair, TauError> {
        if !strike.is_finite() || strike <= 0.0 {
            return Err(TauError::InvalidMarketData("invalid strike".into()));
        }
        if self.maturity == 0.0 {
            return Ok(PricePair {
                call: (self.spot - strike).max(0.0),
                put: (strike - self.spot).max(0.0),
            });
        }
        let s = self.spot * (-self.model.dividend_yield * self.maturity).exp();
        let k = strike * (-self.model.rate * self.maturity).exp();
        let parity = s - k;
        let kind = if parity >= 0.0 {
            OptionKind::Put
        } else {
            OptionKind::Call
        };
        let mut otm = 0.0;
        for &(weight, component_spot) in &self.components {
            let g = black_scholes(
                component_spot,
                strike,
                self.maturity,
                self.model.rate,
                self.model.dividend_yield,
                self.vol,
                kind,
            )?;
            otm += weight * g.price.max(0.0);
        }
        if !otm.is_finite() || !s.is_finite() || !k.is_finite() {
            return Err(TauError::InvalidMarketData("nonfinite option price".into()));
        }
        otm = otm.min(s.min(k));
        Ok(if parity >= 0.0 {
            PricePair {
                call: otm + parity,
                put: otm,
            }
        } else {
            PricePair {
                call: otm,
                put: otm - parity,
            }
        })
    }
}
