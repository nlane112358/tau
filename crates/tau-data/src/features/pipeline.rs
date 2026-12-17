use super::{config_error, elapsed, invalid};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, VecDeque};
use tau::{
    error::TauError,
    options::{EwmaVariance, Frame, quote_greeks},
    runtime::{MarketEnvelope, MarketEvent},
    vol::OptionKind,
};

pub trait Feature {
    type Input;
    type Output;
    fn update(&mut self, input: &Self::Input) -> Result<Option<Self::Output>, TauError>;
    fn reset(&mut self);
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FeatureConfig {
    pub lookback: usize,
    pub ewma_half_life_days: f64,
    pub initial_annual_variance: f64,
    pub max_quote_age_ns: i64,
    pub max_reference_age_ns: i64,
    /// Target expiries and maximum distance to them, in calendar days.
    pub near_days: f64,
    pub far_days: f64,
    pub maturity_tolerance_days: f64,
    /// Maximum absolute log forward moneyness for the ATM proxy.
    pub atm_tolerance: f64,
    /// Target absolute log forward moneyness for wing proxies.
    pub wing_moneyness: f64,
    pub wing_tolerance: f64,
}
impl Default for FeatureConfig {
    fn default() -> Self {
        Self {
            lookback: 20,
            ewma_half_life_days: 10.0,
            initial_annual_variance: 0.04,
            max_quote_age_ns: 0,
            max_reference_age_ns: 0,
            near_days: 30.0,
            far_days: 60.0,
            maturity_tolerance_days: 15.0,
            atm_tolerance: 0.025,
            wing_moneyness: 0.08,
            wing_tolerance: 0.04,
        }
    }
}
impl FeatureConfig {
    pub fn validate(&self) -> Result<(), TauError> {
        let positive = [
            self.ewma_half_life_days,
            self.initial_annual_variance,
            self.near_days,
            self.far_days,
            self.maturity_tolerance_days,
            self.atm_tolerance,
            self.wing_moneyness,
            self.wing_tolerance,
        ];
        if !(1..=100_000).contains(&self.lookback)
            || positive.iter().any(|x| !x.is_finite() || *x <= 0.0)
            || self.far_days <= self.near_days
            || self.wing_tolerance >= self.wing_moneyness
            || self.max_quote_age_ns < 0
            || self.max_reference_age_ns < 0
        {
            return Err(config_error("invalid feature configuration"));
        }
        Ok(())
    }
}

const NAMES: &[&str] = &[
    "log_return",
    "rolling_log_return",
    "realised_variance_act365",
    "ewma_variance_act365",
    "near_atm_iv",
    "near_atm_present",
    "near_put_minus_call_iv",
    "skew_present",
    "near_curvature_iv",
    "curvature_present",
    "far_atm_iv",
    "far_atm_present",
    "far_minus_near_iv",
    "term_present",
    "near_iv2_minus_ewma",
    "premium_present",
    "near_atm_relative_spread",
    "near_atm_log_size",
    "near_atm_quote_age_seconds",
    "near_atm_days",
];
// Value columns whose missing values are encoded as zero, with their validity mask.
pub(crate) const MASKS: &[(usize, usize)] = &[
    (4, 5),
    (6, 7),
    (8, 9),
    (10, 11),
    (12, 13),
    (14, 15),
    (16, 5),
    (17, 5),
    (18, 5),
    (19, 5),
];
pub(crate) const MASK_COLUMNS: &[usize] = &[5, 7, 9, 11, 13, 15];

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FeatureSchema {
    pub version: u32,
    pub names: Vec<String>,
    pub config: FeatureConfig,
}
impl FeatureSchema {
    pub fn new(config: FeatureConfig) -> Result<Self, TauError> {
        config.validate()?;
        Ok(Self {
            version: 1,
            names: NAMES.iter().map(|s| (*s).to_owned()).collect(),
            config,
        })
    }
    pub fn validate(&self) -> Result<(), TauError> {
        if *self != Self::new(self.config.clone())? {
            return Err(config_error("feature schema mismatch"));
        }
        Ok(())
    }
    /// Stable compatibility identifier (not a cryptographic hash). Full schema
    /// equality is still required when loading a deployment artifact.
    pub fn id(&self) -> u64 {
        let mut h = 0xcbf29ce484222325u64;
        let mut add = |bytes: &[u8]| {
            for &b in bytes {
                h ^= u64::from(b);
                h = h.wrapping_mul(0x100000001b3);
            }
        };
        add(&self.version.to_le_bytes());
        for name in &self.names {
            add(name.as_bytes());
            add(&[0]);
        }
        let c = &self.config;
        add(&(c.lookback as u64).to_le_bytes());
        add(&c.max_quote_age_ns.to_le_bytes());
        add(&c.max_reference_age_ns.to_le_bytes());
        for v in [
            c.ewma_half_life_days,
            c.initial_annual_variance,
            c.near_days,
            c.far_days,
            c.maturity_tolerance_days,
            c.atm_tolerance,
            c.wing_moneyness,
            c.wing_tolerance,
        ] {
            add(&v.to_bits().to_le_bytes());
        }
        h
    }
    pub fn validate_values(&self, values: &[f64]) -> Result<(), TauError> {
        self.validate()?;
        if values.len() != NAMES.len()
            || values.iter().any(|v| !v.is_finite())
            || MASK_COLUMNS
                .iter()
                .any(|&i| values[i] != 0.0 && values[i] != 1.0)
            || MASKS
                .iter()
                .any(|&(i, m)| values[m] == 0.0 && values[i] != 0.0)
        {
            return Err(invalid("invalid feature vector"));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FeatureRow {
    pub schema_id: u64,
    pub sequence: u64,
    pub exchange_ns: i64,
    pub decision_ns: i64,
    pub values: Vec<f64>,
}

/// Accepts atomic or reconstructed snapshots only; never reads latent simulator state.
/// Skips repeated/older spot observations instead of inventing zero returns.
/// One pipeline per underlying and path. Errors poison state until reset.
pub struct FeaturePipeline {
    schema: FeatureSchema,
    last_event: Option<(u64, i64)>,
    last_frame: Option<i64>,
    previous: Option<(i64, f64)>,
    returns: VecDeque<(f64, f64)>,
    ewma: EwmaVariance,
    failed: bool,
}
impl FeaturePipeline {
    pub fn new(config: FeatureConfig) -> Result<Self, TauError> {
        let schema = FeatureSchema::new(config)?;
        let ewma = EwmaVariance::new(
            schema.config.ewma_half_life_days,
            schema.config.initial_annual_variance,
        )?;
        Ok(Self {
            schema,
            last_event: None,
            last_frame: None,
            previous: None,
            returns: VecDeque::new(),
            ewma,
            failed: false,
        })
    }
    pub fn schema(&self) -> &FeatureSchema {
        &self.schema
    }
    pub(crate) fn last_spot(&self) -> Option<(i64, f64)> {
        self.previous
    }
    fn inner(&mut self, input: &MarketEnvelope) -> Result<Option<FeatureRow>, TauError> {
        tau::data::validate_event(input)?;
        if self
            .last_event
            .is_some_and(|(s, t)| input.sequence <= s || input.time.received_ns < t)
        {
            return Err(invalid("unordered feature input"));
        }
        self.last_event = Some((input.sequence, input.time.received_ns));
        let Some(frame) = input.event.frame() else {
            return Ok(None);
        };
        if self.last_frame.is_some_and(|t| frame.ts_ns <= t) {
            return Err(invalid("non-increasing feature frame"));
        }
        self.last_frame = Some(frame.ts_ns);
        if !frame.spot.is_finite()
            || frame.spot <= 0.0
            || !frame.rate.is_finite()
            || !frame.dividend_yield.is_finite()
        {
            return Err(invalid("invalid reference for features"));
        }
        let spot_time = spot_time(input).expect("frame exists");
        let cfg = &self.schema.config;
        if input.time.received_ns.saturating_sub(spot_time) > cfg.max_reference_age_ns
            || self.previous.is_some_and(|(t, _)| spot_time <= t)
        {
            return Ok(None);
        }
        let ewma = self.ewma.observe(spot_time, frame.spot)?;
        let previous = self.previous.replace((spot_time, frame.spot));
        let Some((ts, spot)) = previous else {
            return Ok(None);
        };
        let r = frame.spot.ln() - spot.ln();
        self.returns.push_back((r, elapsed(ts, spot_time)));
        if self.returns.len() > cfg.lookback {
            self.returns.pop_front();
        }
        if self.returns.len() < cfg.lookback {
            return Ok(None);
        }
        let sum = self.returns.iter().map(|(r, _)| r).sum::<f64>();
        let sq = self.returns.iter().map(|(r, _)| r * r).sum::<f64>();
        let dt = self.returns.iter().map(|(_, dt)| dt).sum::<f64>();
        let mut values = vec![r, sum, sq / dt, ewma];
        values.extend(surface(input, frame, cfg, ewma));
        self.schema.validate_values(&values)?;
        Ok(Some(FeatureRow {
            schema_id: self.schema.id(),
            sequence: input.sequence,
            exchange_ns: spot_time,
            decision_ns: input.time.received_ns,
            values,
        }))
    }
}
impl Feature for FeaturePipeline {
    type Input = MarketEnvelope;
    type Output = FeatureRow;
    fn update(&mut self, input: &MarketEnvelope) -> Result<Option<FeatureRow>, TauError> {
        if self.failed {
            return Err(invalid("feature pipeline failed; reset required"));
        }
        let result = self.inner(input);
        if result.is_err() {
            self.failed = true;
        }
        result
    }
    fn reset(&mut self) {
        *self = Self::new(self.schema.config.clone()).expect("validated config");
    }
}

pub(crate) fn spot_time(input: &MarketEnvelope) -> Option<i64> {
    match &input.event {
        MarketEvent::MarketSnapshot(f) => Some(f.ts_ns),
        MarketEvent::ChainSnapshot { provenance, .. } => Some(provenance.spot_exchange_ns),
        _ => None,
    }
}
#[derive(Clone, Copy)]
struct Point {
    k: f64,
    iv: f64,
    spread: f64,
    size: f64,
    age: f64,
    days: f64,
    id: u64,
    kind: OptionKind,
}
fn nearest(
    points: &[Point],
    target: f64,
    tolerance: f64,
    kind: Option<OptionKind>,
) -> Option<Point> {
    points
        .iter()
        .copied()
        .filter(|p| (p.k - target).abs() <= tolerance && kind.is_none_or(|k| p.kind == k))
        .min_by(|a, b| {
            (a.k - target)
                .abs()
                .total_cmp(&(b.k - target).abs())
                .then(a.spread.total_cmp(&b.spread))
                .then(a.id.cmp(&b.id))
        })
}
fn expiry<'a>(
    groups: &'a BTreeMap<i64, Vec<Point>>,
    target: f64,
    tolerance: f64,
) -> Option<&'a [Point]> {
    groups
        .values()
        .filter(|p| (p[0].days - target).abs() <= tolerance)
        .min_by(|a, b| {
            (a[0].days - target)
                .abs()
                .total_cmp(&(b[0].days - target).abs())
        })
        .map(Vec::as_slice)
}
fn surface(input: &MarketEnvelope, frame: &Frame, cfg: &FeatureConfig, ewma: f64) -> Vec<f64> {
    let mut groups: BTreeMap<i64, Vec<Point>> = BTreeMap::new();
    for q in &frame.quotes {
        let ts = match &input.event {
            MarketEvent::ChainSnapshot { provenance, .. } => {
                provenance.quote_exchange_ns[&q.contract.id]
            }
            _ => frame.ts_ns,
        };
        let age = input.time.received_ns.saturating_sub(ts);
        if age > cfg.max_quote_age_ns
            || q.bid <= 0.0
            || q.ask < q.bid
            || !q.bid.is_finite()
            || !q.ask.is_finite()
            || q.bid_size == 0
            || q.ask_size == 0
            || q.contract.expiry_ns <= frame.ts_ns
        {
            continue;
        }
        let t = elapsed(frame.ts_ns, q.contract.expiry_ns);
        let k = q.contract.strike.ln() - frame.spot.ln() - (frame.rate - frame.dividend_yield) * t;
        if !k.is_finite() {
            continue;
        }
        let Ok((iv, _)) = quote_greeks(frame, q) else {
            continue;
        };
        if !iv.is_finite() || iv <= 0.0 {
            continue;
        }
        groups.entry(q.contract.expiry_ns).or_default().push(Point {
            k,
            iv,
            spread: (q.ask - q.bid) / q.mid(),
            size: f64::from(q.bid_size.min(q.ask_size)).ln_1p(),
            age: age as f64 / 1e9,
            days: t * 365.0,
            id: q.contract.id,
            kind: q.contract.kind,
        });
    }
    let near = expiry(&groups, cfg.near_days, cfg.maturity_tolerance_days);
    let far = expiry(&groups, cfg.far_days, cfg.maturity_tolerance_days);
    let atm = near.and_then(|p| nearest(p, 0.0, cfg.atm_tolerance, None));
    let far_atm = far.and_then(|p| nearest(p, 0.0, cfg.atm_tolerance, None));
    let wings = near.and_then(|p| {
        Some((
            nearest(
                p,
                -cfg.wing_moneyness,
                cfg.wing_tolerance,
                Some(OptionKind::Put),
            )?,
            nearest(
                p,
                cfg.wing_moneyness,
                cfg.wing_tolerance,
                Some(OptionKind::Call),
            )?,
        ))
    });
    let mut out = Vec::with_capacity(16);
    let mut pair = |x: Option<f64>| {
        out.push(x.unwrap_or(0.0));
        out.push(if x.is_some() { 1.0 } else { 0.0 });
    };
    pair(atm.map(|p| p.iv));
    pair(wings.map(|(p, c)| p.iv - c.iv));
    pair(wings.zip(atm).map(|((p, c), a)| (p.iv + c.iv) * 0.5 - a.iv));
    pair(far_atm.map(|p| p.iv));
    pair(
        atm.zip(far_atm)
            .filter(|(a, b)| b.days > a.days)
            .map(|(a, b)| b.iv - a.iv),
    );
    pair(atm.map(|p| p.iv * p.iv - ewma));
    out.extend(atm.map_or([0.0; 4], |p| [p.spread, p.size, p.age, p.days]));
    out
}
