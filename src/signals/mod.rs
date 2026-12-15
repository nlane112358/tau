use crate::domain::PriceHistory;
use crate::error::TauError;

/// Polymorphic contract for any weak alpha source.
pub trait AlphaSignal: Send + Sync {
    fn name(&self) -> &str;
    fn min_bars(&self) -> usize;
    /// Produces one raw score per asset using only causal history.
    fn score(&self, history: &PriceHistory) -> Vec<f64>;
}

/// Combines multiple orthogonal signals into one winsorized composite z-score vector.
pub struct SignalBlender {
    z_clip: f64,
    signals: Vec<(f64, Box<dyn AlphaSignal>)>,
}

impl SignalBlender {
    pub fn new(z_clip: f64) -> Result<Self, TauError> {
        if !z_clip.is_finite() || z_clip <= 0.0 {
            return Err(TauError::InvalidConfig(
                "z_clip must be finite and positive".into(),
            ));
        }
        Ok(Self {
            z_clip,
            signals: Vec::new(),
        })
    }

    pub fn add_signal(mut self, weight: f64, signal: impl AlphaSignal + 'static) -> Self {
        self.signals.push((weight, Box::new(signal)));
        self
    }

    pub fn len(&self) -> usize {
        self.signals.len()
    }

    pub fn is_empty(&self) -> bool {
        self.signals.is_empty()
    }

    pub fn min_bars(&self) -> usize {
        self.signals
            .iter()
            .map(|(_, s)| s.min_bars())
            .max()
            .unwrap_or(2)
    }

    pub fn score(&self, history: &PriceHistory) -> Vec<f64> {
        let n_assets = history.asset_count();
        if self.signals.is_empty() {
            return vec![0.0; n_assets];
        }

        let mut combined = vec![0.0; n_assets];
        for (weight, signal) in &self.signals {
            let z = cross_sectional_zscore(&signal.score(history), self.z_clip);
            for i in 0..n_assets {
                combined[i] += weight * z[i];
            }
        }
        cross_sectional_zscore(&combined, self.z_clip)
    }
}

pub fn cross_sectional_zscore(raw: &[f64], clip: f64) -> Vec<f64> {
    let n = raw.len() as f64;
    if n < 2.0 {
        return vec![0.0; raw.len()];
    }
    let mean = raw.iter().sum::<f64>() / n;
    let var = raw.iter().map(|&x| (x - mean).powi(2)).sum::<f64>() / (n - 1.0);
    let std = var.sqrt();
    if std < 1e-12 {
        return vec![0.0; raw.len()];
    }
    raw.iter()
        .map(|&x| ((x - mean) / std).clamp(-clip, clip))
        .collect()
}

/// Signal 1: Short-horizon cross-sectional mean reversion.
pub struct ShortTermReversion {
    lookback: usize,
}

impl ShortTermReversion {
    pub fn new(lookback: usize) -> Result<Self, TauError> {
        if lookback == 0 {
            return Err(TauError::InvalidConfig(
                "lookback must be at least 1".into(),
            ));
        }
        Ok(Self { lookback })
    }
}

impl AlphaSignal for ShortTermReversion {
    fn name(&self) -> &str {
        "short_term_reversion"
    }

    fn min_bars(&self) -> usize {
        self.lookback + 1
    }

    fn score(&self, history: &PriceHistory) -> Vec<f64> {
        history
            .series()
            .iter()
            .map(|s| {
                let n = s.len();
                if n <= self.lookback {
                    return 0.0;
                }
                -(s[n - 1] / s[n - 1 - self.lookback]).ln()
            })
            .collect()
    }
}

/// Signal 2: Volatility-scaled deviation from rolling price mean.
pub struct VolAdjustedZScore {
    window: usize,
}

impl VolAdjustedZScore {
    pub fn new(window: usize) -> Result<Self, TauError> {
        if window < 2 {
            return Err(TauError::InvalidConfig(
                "window must be at least 2".into(),
            ));
        }
        Ok(Self { window })
    }
}

impl AlphaSignal for VolAdjustedZScore {
    fn name(&self) -> &str {
        "vol_adjusted_zscore"
    }

    fn min_bars(&self) -> usize {
        self.window
    }

    fn score(&self, history: &PriceHistory) -> Vec<f64> {
        history
            .series()
            .iter()
            .map(|s| {
                let n = s.len();
                if n < self.window {
                    return 0.0;
                }
                let start = n - self.window;
                let mean = (start..n).map(|i| s[i]).sum::<f64>() / self.window as f64;
                let var = (start..n).map(|i| (s[i] - mean).powi(2)).sum::<f64>()
                    / (self.window as f64 - 1.0);
                let std = var.sqrt();
                if std < 1e-12 {
                    0.0
                } else {
                    -(s[n - 1] - mean) / std
                }
            })
            .collect()
    }
}

/// Signal 3: Medium-term drift filter.
pub struct MediumTermDrift {
    lookback: usize,
}

impl MediumTermDrift {
    pub fn new(lookback: usize) -> Result<Self, TauError> {
        if lookback == 0 {
            return Err(TauError::InvalidConfig(
                "lookback must be at least 1".into(),
            ));
        }
        Ok(Self { lookback })
    }
}

impl AlphaSignal for MediumTermDrift {
    fn name(&self) -> &str {
        "medium_term_drift"
    }

    fn min_bars(&self) -> usize {
        self.lookback + 1
    }

    fn score(&self, history: &PriceHistory) -> Vec<f64> {
        history
            .series()
            .iter()
            .map(|s| {
                let n = s.len();
                if n <= self.lookback {
                    return 0.0;
                }
                (s[n - 1] / s[n - 1 - self.lookback]).ln()
            })
            .collect()
    }
}
