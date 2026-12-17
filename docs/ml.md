# Native variance forecasting

`tau-ml` is a separate, CPU-first Burn crate. The core `tau` crate does not
know about ML. `tau_data::features` contains observable causal features,
forward variance labels, path splits and training-only normalisation.

## Build and train

This source update adds Burn 0.18.0 (declared Rust 1.85 MSRV) with the
NdArray and Autodiff backends. The original Cargo.lock is retained as a
resolution starting point; **refresh it before using --locked**. This patch
was prepared without a Rust toolchain or registry network access; compile,
format and run the tests before relying on it. The resolved dependency graph
may have additional toolchain requirements.

```sh
cargo check --workspace --all-targets
cargo fmt --all
cargo test --locked -p tau-data -p tau-ml
cargo clippy --locked --workspace --all-targets --all-features -- -D warnings
cargo run --locked -p tau-ml --release --example train_synthetic -- 128 variance.json
cargo run --locked -p tau-ml --release --example replay -- variance.json
```

Commit the refreshed root Cargo.lock. Training writes a JSON artifact and
`variance.json.metrics.json` with scenario and split seeds, settings, validation
history and the held-out test metrics. The example varies initial and long-run
variance, mean reversion, volatility of volatility, correlation, jump intensity,
pricing variance premium, liquidity and regime timing. It uses independent
90-step daily paths and the default option listing schedule. The example keeps
labelled rows in memory; use shards/streaming for large research datasets.

## Model

The 20 -> 32 -> 1 GELU network has 705 parameters. Its output is a bounded
log-variance correction: `max(EWMA, 1e-8) * exp(2 * tanh(residual))`. Zero final
weights and bias reproduce floored EWMA. The EWMA comes from the raw row, not
the normalised vector. The target is annualised ACT/365 forward realised
variance over the next 10 accepted spot returns in the example. Adam minimises
QLIKE (`ln(prediction) + target / prediction`); epoch zero is eligible for
selection. Evaluation reports mean QLIKE and variance RMSE against the same
floored EWMA baseline. Only validation chooses the epoch; held-out test data
is evaluated after selection. Data partitions are assigned by whole path.
The caller must ensure each path ID identifies a genuinely independent path.

## Inference

```rust,ignore
use tau_data::features::{Feature, FeatureConfig, FeaturePipeline, ForwardVariance};
use tau_ml::{NeuralForecaster, VarianceForecaster};

let mut features = FeaturePipeline::new(FeatureConfig::default())?;
let horizon = ForwardVariance::new(10)?;
let forecaster = NeuralForecaster::load("variance.json", features.schema(), horizon)?;
// In a strategy callback, use the current market envelope.
if let Some(row) = features.update(ctx.market)? {
    let forecast = forecaster.forecast(features.schema(), &row)?;
    let annual_volatility = forecast.volatility();
    // Feed the forecast into existing deterministic risk/strategy logic.
}
```

`EwmaForecaster` implements the same trait. The artifact includes all four
FP32 parameter arrays, complete normaliser/schema, model version, horizon,
annualisation and residual constraints. Loading checks shapes, finiteness,
schema and horizon. It is a portable inference artifact, not an optimizer
checkpoint or signed security artifact. Save writes a file directly; publish
artifacts via an atomic rename if serving concurrent readers. Inference errors
are explicit; the strategy may choose an EWMA fallback, never silently use an
incompatible neural model.

Training is CPU-only in this initial implementation. No trained model is
bundled. Synthetic results are not evidence of real-world forecast accuracy or
profitability. Reserve unseen scenario families, and validate on real historical
market data before deployment. No trading or execution logic is modified.
