# Causal features and offline datasets

`tau-features` is a native Rust library depending on `tau` and the existing
Serde stack, not on Burn, Python or any particular market data vendor. It consumes
`MarketEnvelope` from the data-backends patch. Both atomic snapshots and
`ChainFeed` reconstructed snapshots use the same feature implementation.

## Run

```sh
cargo test --locked -p tau-features -p tau-synthetic
cargo run --release --locked -p tau-synthetic --example feature_dataset -- feature-run 100 42
```

The example creates a new directory (does not overwrite an existing run), writes
raw feature/label CSVs for three path-disjoint splits, and saves a normalisation
artifact fitted only on the training split. `manifest.txt` is written last; do
not consume incomplete runs. The example uses `MarketConfig::default()` for
all paths, not calibrated or domain-randomised market dynamics. The manifest is
an initial completion marker, not a cryptographic or fully portable experiment
manifest. Split ratios are approximate. Empty splits cause an error.

CSV columns include path ID, schema compatibility ID, feature sequence, spot
exchange time, decision time, target start/end/availability timestamps and
annualised variance. All columns before the feature names are metadata or labels,
not model inputs. In particular, never use path ID, schema ID, future timestamps
or targets as predictors. The CSV contains unnormalised features; apply the saved
normaliser before training and inference.

## Live/replay use

```rust,ignore
use tau_features::{Feature, FeatureConfig, FeaturePipeline, Normaliser};

let mut features = FeaturePipeline::new(FeatureConfig::default())?;
let normaliser = Normaliser::from_json(&artifact_json, features.schema())?;
// In a strategy callback: use ctx.market, not a future/preloaded frame.
if let Some(row) = features.update(ctx.market)? {
    let input: Vec<f32> = normaliser.transform(features.schema(), &row)?;
    // Pass input to a Burn model (not implemented in this patch).
}
```

Use one pipeline for each underlying and each independent path. Reset between
paths. The `Feature` trait supports independent incremental implementations;
the initial fixed schema pipeline is intentionally concrete, not a general
runtime graph builder. Invalid inputs fail closed. Only snapshot events produce
features. The first `lookback` accepted returns warm up the pipeline. Quote and
reference freshness are configurable relative to receipt time; defaults are zero
for simultaneous synthetic data. Set suitable explicit limits for real data.
Repeated/older spot observations are skipped, not counted as new zero returns.
`exchange_ns` on a feature row is the underlying observation's exchange time;
`decision_ns` is receipt of the enclosing snapshot.

## Feature semantics (schema version 1)

* Log return, sum of recent log returns, annualised realised variance, EWMA
  variance. ACT/365 elapsed time (not 252 sessions); variance is decimal squared,
  not percent squared. Rolling variance is sum of squared returns divided by
  elapsed years; no drift correction. Reuse Tau's calendar-time EWMA.
* Near and far ATM implied-volatility proxies (decimal volatility), using
  closest eligible expiry and forward log moneyness within configured tolerances.
* Near OTM put IV minus OTM call IV, average wing IV minus near ATM IV, far minus
  near ATM IV (only if far expiry is strictly later), near IV squared minus EWMA
  variance. These are coarse proxies, not constant-maturity or constant-delta
  interpolated arbitrage-free surfaces, nor proven alpha.
* Relative bid/ask spread, log(1 + minimum displayed side size), quote age in
  seconds and days to expiry for the near ATM quote.
* Six binary missingness flags. Values with a zero flag are encoded as zero.
  IV inversion errors and unusable quotes are excluded; this is not a full
  exchange quote-quality or surface-arbitrage filter. The pipeline uses Tau's
  existing BSM IV inversion. It does not read latent synthetic variance.

## Offline labels

`DatasetBuilder` is separate from `FeaturePipeline`. It holds a bounded queue of
unfinished labels (maximum 100,000) and emits a row once the requested number of
future accepted spot returns is observed. Each label is sum of squared log
returns divided by elapsed ACT/365 years. Horizon is an observation count, not a
fixed number of trading days. For delayed feeds, the anchor is the first
accepted spot observation with exchange time at or after the decision time;
returns before the decision are excluded. Thus delayed labels can have a gap
between decision and label start. Track these timestamps when interpreting
metrics. Unfinished labels at EOF are discarded. Never build labels in the live
strategy. `stream` expects finite feeds and rejects `Idle`; `push` allows explicit
incremental offline ingestion. Long horizons increase per-observation work.

Split synthetic data by independent path ID; `PathSplit` uses seeded stable hash
assignment. Do not reuse the same simulated path under different IDs. For
historical data `ChronologicalSplit` purges rows whose labels become available at
or after the next split boundary, and supports an embargo following boundaries.
Feature warm-up history can precede the split, as it can in live inference.
Splits do not make overlapping within-path labels statistically independent.

## Normalisation

`NormaliserFit::observe` takes an explicitly assigned split and rejects anything
other than training. Caller must assign splits correctly. Welford statistics use
observed values only. Mask columns are unscaled; missing values map to zero
*after* scaling. Constant features use scale 1; a value becoming present when
never observed in training is rejected. The saved artifact contains full schema
and configuration, counts, means and scales; load rejects incompatible schema
and invalid statistics. The row schema ID is a stable compatibility tag, not
cryptographic authentication. No clipping or adaptive live refitting occurs.

## Scope

The first implementation supplies the fixed 20-column market feature schema,
streamed single-horizon labels, split rules and a normalisation artifact. OHLC
estimators, portfolio exposures, multi-asset correlations, full surface fits,
multi-horizon batching, Parquet, Burn datasets/training and production artifact
signing remain follow-up work. Compilation and runtime regression tests must
pass before using this patch in research or deployment.
