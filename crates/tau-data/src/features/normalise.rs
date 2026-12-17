//! Training-only Welford fitting, with exact schema and missingness validation.
use super::pipeline::{MASK_COLUMNS, MASKS};
use super::{FeatureRow, FeatureSchema, LabelledRow, Split, config_error, invalid};
use serde::{Deserialize, Serialize};
use tau::error::TauError;

#[derive(Debug, Clone, Copy, Default)]
struct Moments {
    n: u64,
    mean: f64,
    m2: f64,
}
impl Moments {
    fn observe(&mut self, x: f64) -> Result<(), TauError> {
        let n = self
            .n
            .checked_add(1)
            .ok_or_else(|| invalid("normalisation count overflow"))?;
        let delta = x - self.mean;
        let mean = self.mean + delta / n as f64;
        let m2 = self.m2 + delta * (x - mean);
        if !mean.is_finite() || !m2.is_finite() || m2 < 0.0 {
            return Err(invalid("invalid normalisation moments"));
        }
        *self = Self { n, mean, m2 };
        Ok(())
    }
}
fn present(values: &[f64], i: usize) -> bool {
    MASKS
        .iter()
        .find(|&&(v, _)| v == i)
        .is_none_or(|&(_, m)| values[m] == 1.0)
}

pub struct NormaliserFit {
    schema: FeatureSchema,
    moments: Vec<Moments>,
    rows: u64,
}
impl NormaliserFit {
    pub fn new(schema: FeatureSchema) -> Result<Self, TauError> {
        schema.validate()?;
        Ok(Self {
            moments: vec![Moments::default(); schema.names.len()],
            schema,
            rows: 0,
        })
    }
    /// Refuses validation/test rows. Split assignment is the caller's responsibility.
    /// Missing feature values never enter statistics; mask columns remain binary.
    pub fn observe(&mut self, row: &LabelledRow, split: Split) -> Result<(), TauError> {
        if split != Split::Train {
            return Err(config_error("normaliser may only fit training rows"));
        }
        row.validate()?;
        if row.features.schema_id != self.schema.id() {
            return Err(config_error("training row schema mismatch"));
        }
        let values = &row.features.values;
        self.schema.validate_values(values)?;
        let rows = self
            .rows
            .checked_add(1)
            .ok_or_else(|| invalid("normaliser row overflow"))?;
        let mut next = self.moments.clone();
        for (i, &v) in values.iter().enumerate() {
            if !MASK_COLUMNS.contains(&i) && present(values, i) {
                next[i].observe(v)?;
            }
        }
        self.moments = next;
        self.rows = rows;
        Ok(())
    }
    pub fn finish(self) -> Result<Normaliser, TauError> {
        if self.rows == 0 {
            return Err(config_error("no training rows for normalisation"));
        }
        let mean = self.moments.iter().map(|m| m.mean).collect();
        let scale = self
            .moments
            .iter()
            .map(|m| {
                let sd = if m.n > 0 {
                    (m.m2 / m.n as f64).sqrt()
                } else {
                    0.0
                };
                if sd > 1e-12 { sd } else { 1.0 }
            })
            .collect();
        let counts = self.moments.iter().map(|m| m.n).collect();
        let normaliser = Normaliser {
            version: 1,
            schema: self.schema,
            mean,
            scale,
            counts,
            training_rows: self.rows,
        };
        normaliser.validate()?;
        Ok(normaliser)
    }
}

/// Immutable deployment artifact. Includes feature names, order, semantics
/// version and all configuration parameters, not just a vector dimension.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Normaliser {
    version: u32,
    schema: FeatureSchema,
    mean: Vec<f64>,
    scale: Vec<f64>,
    counts: Vec<u64>,
    training_rows: u64,
}
impl Normaliser {
    pub fn schema(&self) -> &FeatureSchema {
        &self.schema
    }
    pub fn training_rows(&self) -> u64 {
        self.training_rows
    }
    pub fn validate(&self) -> Result<(), TauError> {
        self.schema.validate()?;
        let n = self.schema.names.len();
        if self.version != 1
            || self.training_rows == 0
            || self.mean.len() != n
            || self.scale.len() != n
            || self.counts.len() != n
        {
            return Err(config_error("invalid normaliser metadata"));
        }
        for i in 0..n {
            if !self.mean[i].is_finite()
                || !self.scale[i].is_finite()
                || self.scale[i] <= 0.0
                || self.counts[i] > self.training_rows
                || (self.counts[i] == 0 && (self.mean[i] != 0.0 || self.scale[i] != 1.0))
                || (MASK_COLUMNS.contains(&i) && self.counts[i] != 0)
                || (!MASK_COLUMNS.contains(&i)
                    && !MASKS.iter().any(|&(v, _)| v == i)
                    && self.counts[i] != self.training_rows)
            {
                return Err(config_error("invalid normaliser statistics"));
            }
        }
        Ok(())
    }
    /// Missing values are represented as zero *after* normalisation. An unseen
    /// present feature is rejected rather than silently normalised with guessed statistics.
    pub fn transform(
        &self,
        schema: &FeatureSchema,
        row: &FeatureRow,
    ) -> Result<Vec<f32>, TauError> {
        self.validate()?;
        if schema != &self.schema || row.schema_id != self.schema.id() {
            return Err(config_error("normaliser feature schema mismatch"));
        }
        self.schema.validate_values(&row.values)?;
        let mut out = Vec::with_capacity(row.values.len());
        for (i, &v) in row.values.iter().enumerate() {
            let z = if MASK_COLUMNS.contains(&i) {
                v
            } else if !present(&row.values, i) {
                0.0
            } else {
                if self.counts[i] == 0 {
                    return Err(invalid("present feature had no training observations"));
                }
                (v - self.mean[i]) / self.scale[i]
            };
            let z = z as f32;
            if !z.is_finite() {
                return Err(invalid("normalised feature exceeds f32 range"));
            }
            out.push(z);
        }
        Ok(out)
    }
    pub fn to_json(&self) -> Result<String, TauError> {
        self.validate()?;
        serde_json::to_string_pretty(self).map_err(|e| config_error(&e.to_string()))
    }
    pub fn from_json(json: &str, expected: &FeatureSchema) -> Result<Self, TauError> {
        let artifact: Self =
            serde_json::from_str(json).map_err(|e| config_error(&e.to_string()))?;
        artifact.validate()?;
        if &artifact.schema != expected {
            return Err(config_error("normaliser feature schema mismatch"));
        }
        Ok(artifact)
    }
}
