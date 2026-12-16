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
    cross_sectional: bool,
    group_ids: Option<Vec<usize>>,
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
            cross_sectional: true,
            group_ids: None,
            signals: Vec::new(),
        })
    }

    pub fn add_signal(mut self, weight: f64, signal: impl AlphaSignal + 'static) -> Self {
        self.signals.push((weight, Box::new(signal)));
        self
    }

    /// Toggles cross-sectional z-scoring (`true`, default) vs raw winsorized time-series scoring (`false`).
    pub fn with_cross_sectional(mut self, enabled: bool) -> Self {
        self.cross_sectional = enabled;
        self
    }

    /// Assigns each asset to a group (e.g., sector or asset class) for within-group z-scoring.
    pub fn with_groups(mut self, group_ids: Vec<usize>) -> Result<Self, TauError> {
        if group_ids.is_empty() {
            return Err(TauError::InvalidConfig("group_ids cannot be empty".into()));
        }
        self.group_ids = Some(group_ids);
        Ok(self)
    }

    pub fn group_ids(&self) -> Option<&[usize]> {
        self.group_ids.as_deref()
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

    fn normalize(&self, raw: &[f64]) -> Vec<f64> {
        if !self.cross_sectional {
            return raw
                .iter()
                .map(|&x| {
                    if x.is_finite() {
                        x.clamp(-self.z_clip, self.z_clip)
                    } else {
                        0.0
                    }
                })
                .collect();
        }
        if let Some(groups) = &self.group_ids {
            if groups.len() == raw.len() {
                return group_zscore(raw, groups, self.z_clip);
            }
        }
        cross_sectional_zscore(raw, self.z_clip)
    }

    pub fn score(&self, history: &PriceHistory) -> Vec<f64> {
        self.score_with_mask(history, None)
    }

    pub fn score_with_mask(
        &self,
        history: &PriceHistory,
        tradable_mask: Option<&[bool]>,
    ) -> Vec<f64> {
        let n_assets = history.asset_count();
        let latest = history.len().checked_sub(1);
        let eligible: Vec<bool> = (0..n_assets)
            .map(|asset| {
                let has_price = latest
                    .and_then(|bar| history.price(asset, bar))
                    .is_some_and(|price| price.is_finite() && price > 0.0);
                has_price
                    && tradable_mask.is_none_or(|mask| mask.get(asset).copied().unwrap_or(false))
            })
            .collect();
        if let Some(mask) = tradable_mask {
            if mask.len() != n_assets {
                return vec![0.0; n_assets];
            }
        }
        if self.signals.is_empty() {
            return vec![0.0; n_assets];
        }

        let mut combined = vec![f64::NAN; n_assets];
        for (weight, signal) in &self.signals {
            let mut raw = signal.score(history);
            for i in 0..n_assets {
                if !eligible[i] {
                    raw[i] = f64::NAN;
                }
            }
            let z = self.normalize(&raw);
            for i in 0..n_assets {
                if eligible[i] {
                    if !combined[i].is_finite() {
                        combined[i] = 0.0;
                    }
                    combined[i] += weight * z[i];
                }
            }
        }
        self.normalize(&combined)
    }
}

pub fn cross_sectional_zscore(raw: &[f64], clip: f64) -> Vec<f64> {
    let valid: Vec<f64> = raw.iter().copied().filter(|x| x.is_finite()).collect();
    let n = valid.len() as f64;
    if n < 2.0 {
        return vec![0.0; raw.len()];
    }
    let mean = valid.iter().sum::<f64>() / n;
    let var = valid.iter().map(|&x| (x - mean).powi(2)).sum::<f64>() / (n - 1.0);
    let std = var.sqrt();
    if std < 1e-12 {
        return vec![0.0; raw.len()];
    }
    raw.iter()
        .map(|&x| {
            if x.is_finite() {
                ((x - mean) / std).clamp(-clip, clip)
            } else {
                0.0
            }
        })
        .collect()
}

fn has_finite_window(history: &PriceHistory, asset: usize, start: usize, end: usize) -> bool {
    (start..end).all(|i| {
        history
            .price(asset, i)
            .is_some_and(|price| price.is_finite() && price > 0.0)
    })
}

/// Computes winsorized z-scores independently within each group ID.
/// Groups with fewer than 2 assets receive score `0.0`.
pub fn group_zscore(raw: &[f64], groups: &[usize], clip: f64) -> Vec<f64> {
    if raw.len() != groups.len() {
        return vec![0.0; raw.len()];
    }
    let mut out = vec![0.0; raw.len()];
    let mut seen = Vec::<usize>::new();
    for &g in groups {
        if !seen.contains(&g) {
            seen.push(g);
        }
    }
    for g in seen {
        let idxs: Vec<usize> = groups
            .iter()
            .enumerate()
            .filter_map(|(i, &gid)| if gid == g { Some(i) } else { None })
            .collect();
        if idxs.len() < 2 {
            continue;
        }
        let vals: Vec<f64> = idxs.iter().map(|&i| raw[i]).collect();
        let zs = cross_sectional_zscore(&vals, clip);
        for (idx, z) in idxs.into_iter().zip(zs) {
            out[idx] = z;
        }
    }
    out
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
        let n = history.len();
        (0..history.asset_count())
            .map(|asset| {
                if n <= self.lookback {
                    return 0.0;
                }
                if !has_finite_window(history, asset, n - self.lookback - 1, n) {
                    return f64::NAN;
                }
                -(history.price(asset, n - 1).unwrap()
                    / history.price(asset, n - 1 - self.lookback).unwrap())
                .ln()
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
            return Err(TauError::InvalidConfig("window must be at least 2".into()));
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
        let n = history.len();
        (0..history.asset_count())
            .map(|asset| {
                if n < self.window {
                    return 0.0;
                }
                let start = n - self.window;
                if !has_finite_window(history, asset, start, n) {
                    return f64::NAN;
                }
                let mean = (start..n)
                    .map(|i| history.price(asset, i).unwrap())
                    .sum::<f64>()
                    / self.window as f64;
                let var = (start..n)
                    .map(|i| (history.price(asset, i).unwrap() - mean).powi(2))
                    .sum::<f64>()
                    / (self.window as f64 - 1.0);
                let std = var.sqrt();
                if std < 1e-12 {
                    0.0
                } else {
                    -(history.price(asset, n - 1).unwrap() - mean) / std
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
        let n = history.len();
        (0..history.asset_count())
            .map(|asset| {
                if n <= self.lookback {
                    return 0.0;
                }
                if !has_finite_window(history, asset, n - self.lookback - 1, n) {
                    return f64::NAN;
                }
                (history.price(asset, n - 1).unwrap()
                    / history.price(asset, n - 1 - self.lookback).unwrap())
                .ln()
            })
            .collect()
    }
}

/// Signal 4: Skip-period cross-sectional momentum (e.g., 12-1 or 6-1 months),
/// avoiding short-term reversal contamination in the most recent `skip` bars.
pub struct SkipMonthMomentum {
    lookback: usize,
    skip: usize,
}

impl SkipMonthMomentum {
    pub fn new(lookback: usize, skip: usize) -> Result<Self, TauError> {
        if skip == 0 {
            return Err(TauError::InvalidConfig("skip must be at least 1".into()));
        }
        if lookback <= skip {
            return Err(TauError::InvalidConfig(
                "lookback must be greater than skip".into(),
            ));
        }
        Ok(Self { lookback, skip })
    }
}

impl AlphaSignal for SkipMonthMomentum {
    fn name(&self) -> &str {
        "skip_month_momentum"
    }

    fn min_bars(&self) -> usize {
        self.lookback + 1
    }

    fn score(&self, history: &PriceHistory) -> Vec<f64> {
        let n = history.len();
        (0..history.asset_count())
            .map(|asset| {
                if n <= self.lookback {
                    return 0.0;
                }
                if !has_finite_window(history, asset, n - self.lookback - 1, n) {
                    return f64::NAN;
                }
                (history.price(asset, n - 1 - self.skip).unwrap()
                    / history.price(asset, n - 1 - self.lookback).unwrap())
                .ln()
            })
            .collect()
    }
}

/// Signal 5: Volatility-scaled (risk-adjusted) momentum over `[t - lookback, t - skip]`,
/// preventing high-beta assets from dominating cross-sectional rankings.
pub struct VolScaledMomentum {
    lookback: usize,
    skip: usize,
}

impl VolScaledMomentum {
    pub fn new(lookback: usize, skip: usize) -> Result<Self, TauError> {
        if lookback < skip + 2 {
            return Err(TauError::InvalidConfig(
                "lookback must exceed skip by at least 2 bars".into(),
            ));
        }
        Ok(Self { lookback, skip })
    }
}

impl AlphaSignal for VolScaledMomentum {
    fn name(&self) -> &str {
        "vol_scaled_momentum"
    }

    fn min_bars(&self) -> usize {
        self.lookback + 1
    }

    fn score(&self, history: &PriceHistory) -> Vec<f64> {
        let count = self.lookback - self.skip;
        let n = history.len();
        (0..history.asset_count())
            .map(|asset| {
                if n <= self.lookback {
                    return 0.0;
                }
                let start = n - self.lookback;
                let end = n - self.skip;
                if !has_finite_window(history, asset, start - 1, end) {
                    return f64::NAN;
                }
                let mut sum = 0.0;
                let mut sum_sq = 0.0;
                for i in start..end {
                    let r = (history.price(asset, i).unwrap()
                        / history.price(asset, i - 1).unwrap())
                    .ln();
                    sum += r;
                    sum_sq += r * r;
                }
                let mean = sum / count as f64;
                let var = ((sum_sq - sum * sum / count as f64) / (count as f64 - 1.0)).max(0.0);
                let std = var.sqrt();
                if std < 1e-12 {
                    0.0
                } else {
                    (mean / std) * (count as f64).sqrt()
                }
            })
            .collect()
    }
}
