//! Offline-only labels and leakage-aware splits. Never use this in live inference.
use super::{
    Feature, FeatureConfig, FeaturePipeline, FeatureRow, FeatureSchema, config_error, elapsed,
    invalid,
};
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;
use tau::{
    error::TauError,
    runtime::{DataBackend, DataPoll, MarketEnvelope},
};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Split {
    Train,
    Validation,
    Test,
}

/// Stable seeded assignment of whole independent paths (approximate proportions).
/// Path IDs must identify distinct underlying simulations, not windows of one path.
#[derive(Debug, Clone, Copy)]
pub struct PathSplit {
    train: f64,
    validation: f64,
    seed: u64,
}
impl PathSplit {
    pub fn new(train: f64, validation: f64, seed: u64) -> Result<Self, TauError> {
        if !train.is_finite()
            || !validation.is_finite()
            || train <= 0.0
            || validation <= 0.0
            || train + validation >= 1.0
        {
            return Err(config_error("invalid path split fractions"));
        }
        Ok(Self {
            train,
            validation,
            seed,
        })
    }
    pub fn assign(&self, path_id: u64) -> Split {
        // SplitMix64 finaliser: independent of traversal order and platform RNG.
        let mut z = (path_id ^ self.seed).wrapping_add(0x9e3779b97f4a7c15);
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        z ^= z >> 31;
        let u = (z >> 11) as f64 / ((1u64 << 53) as f64);
        if u < self.train {
            Split::Train
        } else if u < self.train + self.validation {
            Split::Validation
        } else {
            Split::Test
        }
    }
}

/// Half-open chronological periods in receipt/decision time. Purges labels
/// that are not fully observable before the next partition; optional embargo
/// excludes decisions immediately after each partition boundary.
#[derive(Debug, Clone, Copy)]
pub struct ChronologicalSplit {
    train_end: i64,
    validation_end: i64,
    embargo_ns: i64,
}
impl ChronologicalSplit {
    pub fn new(train_end: i64, validation_end: i64, embargo_ns: i64) -> Result<Self, TauError> {
        if train_end >= validation_end
            || embargo_ns < 0
            || train_end
                .checked_add(embargo_ns)
                .is_none_or(|t| t >= validation_end)
            || validation_end.checked_add(embargo_ns).is_none()
        {
            return Err(config_error("invalid chronological split"));
        }
        Ok(Self {
            train_end,
            validation_end,
            embargo_ns,
        })
    }
    pub fn assign(&self, row: &LabelledRow) -> Option<Split> {
        let t = row.features.decision_ns;
        let end = row.target_available_ns;
        if row.validate().is_err() {
            return None;
        }
        if t < self.train_end {
            (end < self.train_end).then_some(Split::Train)
        } else if t < self.validation_end {
            (t >= self.train_end + self.embargo_ns && end < self.validation_end)
                .then_some(Split::Validation)
        } else {
            (t >= self.validation_end + self.embargo_ns).then_some(Split::Test)
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ForwardVariance {
    observations: usize,
}
impl ForwardVariance {
    /// Horizon in subsequent accepted spot returns, not necessarily calendar days.
    pub fn new(observations: usize) -> Result<Self, TauError> {
        if !(1..=100_000).contains(&observations) {
            return Err(config_error("invalid forward horizon"));
        }
        Ok(Self { observations })
    }
    pub fn observations(&self) -> usize {
        self.observations
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LabelledRow {
    pub path_id: u64,
    pub features: FeatureRow,
    pub target_annual_variance: f64,
    pub target_start_ns: i64,
    pub target_end_ns: i64,
    pub target_available_ns: i64,
    pub target_observations: usize,
}
impl LabelledRow {
    pub fn validate(&self) -> Result<(), TauError> {
        if self.features.exchange_ns > self.features.decision_ns
            || self.target_start_ns < self.features.decision_ns
            || self.target_end_ns <= self.target_start_ns
            || self.target_available_ns < self.target_end_ns
            || !self.target_annual_variance.is_finite()
            || self.target_annual_variance < 0.0
            || !(1..=100_000).contains(&self.target_observations)
        {
            return Err(invalid("invalid forward label"));
        }
        Ok(())
    }
}

struct Pending {
    row: FeatureRow,
    start: Option<i64>,
    previous: Option<f64>,
    count: usize,
    sum_sq: f64,
}

/// Bounded streaming feature/label join for one market path. Every target
/// starts at the first accepted spot observation whose exchange time is >=
/// the feature decision time. This avoids counting pre-decision returns when
/// the quote/reference arrived late. A simultaneous observation can anchor its
/// own label. Unfinished labels at EOF are discarded, never extrapolated.
pub struct DatasetBuilder {
    path_id: u64,
    pipeline: FeaturePipeline,
    horizon: ForwardVariance,
    pending: VecDeque<Pending>,
    last_spot: Option<i64>,
    failed: bool,
}
impl DatasetBuilder {
    pub fn new(
        path_id: u64,
        config: FeatureConfig,
        horizon: ForwardVariance,
    ) -> Result<Self, TauError> {
        ForwardVariance::new(horizon.observations)?;
        Ok(Self {
            path_id,
            pipeline: FeaturePipeline::new(config)?,
            horizon,
            pending: VecDeque::new(),
            last_spot: None,
            failed: false,
        })
    }
    pub fn schema(&self) -> &FeatureSchema {
        self.pipeline.schema()
    }
    pub fn pending_len(&self) -> usize {
        self.pending.len()
    }
    fn inner(&mut self, event: &MarketEnvelope) -> Result<Vec<LabelledRow>, TauError> {
        let row = self.pipeline.update(event)?;
        let Some((ts, spot)) = self.pipeline.last_spot() else {
            return Ok(vec![]);
        };
        if self.last_spot == Some(ts) {
            return Ok(vec![]);
        }
        self.last_spot = Some(ts);
        let mut done = Vec::new();
        let mut remaining = VecDeque::new();
        while let Some(mut p) = self.pending.pop_front() {
            if ts >= p.row.decision_ns {
                if let Some(prev) = p.previous {
                    let r = spot.ln() - prev.ln();
                    p.sum_sq += r * r;
                    p.count += 1;
                } else {
                    p.start = Some(ts);
                }
                p.previous = Some(spot);
            }
            if p.count == self.horizon.observations {
                let start = p.start.expect("anchored label");
                let result = LabelledRow {
                    path_id: self.path_id,
                    features: p.row,
                    target_annual_variance: p.sum_sq / elapsed(start, ts),
                    target_start_ns: start,
                    target_end_ns: ts,
                    target_available_ns: event.time.received_ns,
                    target_observations: p.count,
                };
                result.validate()?;
                done.push(result);
            } else {
                remaining.push_back(p);
            }
        }
        self.pending = remaining;
        if let Some(row) = row {
            if self.pending.len() >= 100_000 {
                return Err(invalid(
                    "too many outstanding labels; reduce horizon or feed latency",
                ));
            }
            let anchored = ts >= row.decision_ns;
            self.pending.push_back(Pending {
                row,
                start: anchored.then_some(ts),
                previous: anchored.then_some(spot),
                count: 0,
                sum_sq: 0.0,
            });
        }
        Ok(done)
    }
    pub fn push(&mut self, event: &MarketEnvelope) -> Result<Vec<LabelledRow>, TauError> {
        if self.failed {
            return Err(invalid("dataset builder failed"));
        }
        let result = self.inner(event);
        if result.is_err() {
            self.failed = true;
        }
        result
    }
    /// Consume a finite historical/synthetic feed. Idle is not EOF and is an
    /// error here; callers with live feeds must use push explicitly instead.
    /// A sink can write each completed row to disk, keeping memory bounded.
    pub fn stream<D: DataBackend, F: FnMut(LabelledRow) -> Result<(), TauError>>(
        &mut self,
        feed: &mut D,
        mut sink: F,
    ) -> Result<(), TauError> {
        let result = (|| {
            if self.failed {
                return Err(invalid("dataset builder failed"));
            }
            loop {
                match feed.poll()? {
                    DataPoll::Event(event) => {
                        for row in self.push(&event)? {
                            sink(row)?;
                        }
                    }
                    DataPoll::End => {
                        self.pending.clear();
                        return Ok(());
                    }
                    DataPoll::Idle => return Err(invalid("offline dataset feed returned Idle")),
                }
            }
        })();
        if result.is_err() {
            self.failed = true;
        }
        result
    }
}
