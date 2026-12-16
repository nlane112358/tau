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
        let n = history.len();
        (0..history.asset_count())
            .map(|asset| {
                if n <= self.window {
                    return self.floor;
                }
                if (n - self.window - 1..n).any(|i| {
                    history
                        .price(asset, i)
                        .is_none_or(|price| !price.is_finite() || price <= 0.0)
                }) {
                    return self.floor;
                }
                let rets: Vec<f64> = (n - self.window..n)
                    .map(|i| {
                        (history.price(asset, i).unwrap() / history.price(asset, i - 1).unwrap())
                            .ln()
                    })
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
        let n = history.len();
        (0..history.asset_count())
            .map(|asset| {
                if n <= self.window {
                    return self.floor;
                }
                if (n - self.window - 1..n).any(|i| {
                    history
                        .price(asset, i)
                        .is_none_or(|price| !price.is_finite() || price <= 0.0)
                }) {
                    return self.floor;
                }
                let mut weight = 1.0;
                let mut w_sum = 0.0;
                let mut v_sum = 0.0;
                for offset in 0..self.window {
                    let i = n - 1 - offset;
                    let r = (history.price(asset, i).unwrap()
                        / history.price(asset, i - 1).unwrap())
                    .ln();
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
