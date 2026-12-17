# Synthetic markets (`tau_data::synthetic`)

A reproducible streaming synthetic European options market for Tau. It is a research simulator, not a market-data substitute or a demonstration of real-market profitability.

## Check the crate

From the repository root, with Rust 1.85 or newer (the workspace's dependency lockfile may require a newer stable toolchain):

```sh
cargo fmt --all
cargo test -p tau-data --locked
```

The library API below exposes deterministic paths and a streaming CSV exporter.
Market dynamics are illustrative and are not calibrated to SPX. No Databento
credentials are required.

## API

The Python binding exposes the same observable market generator for notebook
research. After building `tau-py` and installing its Pandas extra, call
`tau.generate_synthetic_data(paths=4, steps=90, seed=43)` to receive in-memory
`market`, `quotes`, and `settlements` DataFrames, or use `tau.SyntheticPath` to
consume frames one at a time.

```rust
use tau_data::synthetic::{MarketConfig, MarketPath};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut path = MarketPath::new(MarketConfig::default(), 42, 0)?;
    while let Some(frame) = path.next_frame()? {
        println!("{} {} {}", frame.step, frame.spot, frame.quotes.len());
    }
    Ok(())
}
```

- `MarketConfig`: time grid, physical and pricing models, liquidity, fixed strike grid, listing schedule, deterministic regime changes and shocks.
- `MarketPath`: emits `steps + 1` causal frames (initial state plus transitions); errors fuse the path.
- `MarketFrame`: observable spot, rates, dividend yield, option bid/ask and displayed sizes, and cash settlements. Contract IDs are stable within a path and must be joined using `(path_id, contract_id)`.
- `PricingSlice`: reusable risk-neutral pricing mixture for a single observation time and maturity; prices both European legs in index points.
- `last_truth()`: explicitly separate simulator-only variance, regime, jump counts and stress flags. Do not use these as ordinary policy features.
- `UnderlyingFeed`: implements `tau::engine::DataFeed` for the existing underlying-only engine, with the same spot path as the options generator. Tau's current fixed-size `MarketSnapshot` cannot represent a changing options universe; the richer `MarketFrame` is not an options execution engine.
- `CsvExporter`: accepts any three `std::io::Write` streams and never exports latent truth.

Seed and path ID select deterministic SplitMix64 streams (Box–Muller normals); identical settings on the same build/platform reproduce data. Floating-point math is not guaranteed bitwise identical across platforms. Path IDs must be unique within an experiment. Generate in parallel by assigning separate path IDs and independent output shards; no global RNG or scheduling dependence.

## Model assumptions and units

Physical spot evolution uses a log-Euler Heston-style diffusion with correlated full-truncation Euler variance, plus compensated fixed-log-size Poisson jumps. `drift` is the total expected spot return before externally imposed stress shocks. With zero variance drift and vol-of-vol, and no jumps, the model reduces to constant-volatility GBM. The positive part of raw variance enters the coefficients; the raw negative state is retained. Regime switches and shocks are deterministic, applied only to the transition arriving at the configured step.

Conditional risk-neutral pricing uses a separate Merton fixed-log-jump distribution and an effective diffusion variance `max(floor, variance_scale * current_variance + variance_shift)`. Each maturity uses a Poisson mixture of Tau's Black–Scholes prices with jump-compensated component spots. The mixture is truncated only after tiny probability and forward-weighted tails, then normalized to preserve the forward. The implementation checks omitted mass and first moment and uses put–call parity to recover the ITM leg. This gives a skew-capable model with theoretically convex strike slices (up to numerical approximation); it is not a globally calibrated or dynamically consistent stochastic-volatility surface. The numerical tests check representative finite grids, not a proof for all floating-point inputs. Conditional prices are generated using hidden variance but only quotes are exposed.

All rates and variances are annualized using ACT/365; `step_seconds` defines an equally spaced **calendar** grid, not an exchange session calendar. Default `start_ts_ns = 0` is an artificial epoch, not historical exchange time. Timestamp values are signed nanoseconds. Expiry times are explicit steps; listings create positive strikes on a fixed grid around then-current spot. No automatic strike additions within an existing expiry. All contracts are cash-settled European options. On expiry, quotes stop and payoff is emitted once. Contract multiplier converts points into currency. Quote widths widen with latent variance and log-moneyness and are rounded outward to a price tick. Displayed size is a stylized liquidity proxy, not a fill or order-book model.

## Research and machine learning

For feature work, derive causal spot-return features from observations available at each timestamp and label them with future realized variance. Keep path IDs, timestamps, and scenario assignments as metadata, not predictive features. Split entire paths, not overlapping windows; hold out entire model families and parameter regions in serious experiments. Never use terminal settlements or future quotes at earlier decision times. Avoid training and evaluating on the same generator assumptions. Synthetic pricing and hedge experiments can assess numerical and policy robustness; trading alpha must be independently evaluated on real, previously unseen quotes with execution costs and crisis stress tests.

The included tests cover seeded replay, the underlying adapter, contract identity, settlement, future shock perturbation, Black–Scholes agreement, representative pricing bounds/parity/convexity, deterministic drift, invalid configs, and CSV structure. More research work: independent pricing oracle, timestep convergence and distributional tests, calibration, stochastic regimes and jumps, multi-asset correlations/dispersion, exchange calendars, Parquet/DBN adapters, option portfolio accounting and execution, and real-market validation. No neural network training or live trading is performed by this crate.
