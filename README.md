<p align="center">
  <img src="assets/tau-banner.jpeg" alt="Tau logo with quantitative trading charts" width="100%" />
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Rust-2024%20%7C%201.85%2B-000000?logo=rust&logoColor=white" alt="Rust 2024 | 1.85+" />
  <img src="https://img.shields.io/badge/Python-%3E%3D3.9%20%7C%20abi3-3776AB?logo=python&logoColor=white" alt="Python >=3.9 | abi3" />
  <img src="https://img.shields.io/badge/Core-Zero%20Deps%20%7C%20Causal-16a34a" alt="Core: Zero Deps | Causal" />
  <a href="https://github.com/nlane112358/tau/actions/workflows/ci.yml"><img src="https://github.com/nlane112358/tau/actions/workflows/ci.yml/badge.svg" alt="CI" /></a>
</p>

**Deterministic, Strictly Causal Quantitative Trading Core, L1 Dollar-Neutral Optimiser, and Python / PyO3 Research & Live SDK — Zero Runtime Dependencies in Core.**

Tau is a Rust portfolio engine with a Python interface for causal multi-asset backtests and live strategy sessions. Configure a strategy once, run it on historical bars, and inspect the same signals, portfolio constraints, and risk controls one bar at a time.

## Portfolio objective

At each rebalance, tau chooses target weights by balancing forecast return against portfolio risk and the cost of changing the current positions:

```math
\mathbf{w}_t^* = \arg\min_{\mathbf{w}}\;\left[
\frac{\gamma}{2}\mathbf{w}^{\mathsf T}\Sigma_t\mathbf{w}
- \boldsymbol{\alpha}_t^{\mathsf T}\mathbf{w}
+ \sum_i c_{i,t}\left|w_i-w_{i,t-1}\right|
\right]
```

subject to dollar neutrality (`sum(w) = 0`), a gross leverage cap (`sum(abs(w)) <= max_gross_leverage`), and per-asset weight bounds. Optional group and factor exposure constraints can also be applied. Here `alpha[i] = expected_ic * volatility[i] * z_score[i]`, `Sigma` is the selected risk model's return covariance (diagonal, shrunk, or factor), `gamma` is risk aversion, and `c[i]` is the transaction cost in return units. The L1 turnover term preserves no-trade regions around the previous weights.

## Quick start

Build and install the local Python and Rust package:

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install 'maturin>=1.16,<2.0' numpy
maturin develop --manifest-path crates/tau-py/Cargo.toml --generate-stubs
```

Run a small backtest with the grouped Python API:

```python
import numpy as np
import tau

rng = np.random.default_rng(42)
symbols = [f"ASSET{i}" for i in range(8)]
timestamps = np.arange(252, dtype=np.int64) * 86_400_000_000_000
prices = 100.0 * np.exp(
    np.cumsum(0.01 * rng.standard_normal((len(timestamps), len(symbols))), axis=0)
)

signals = tau.SignalSet(z_clip=3.0)
signals.add_short_reversion(0.5, lookback=2)
signals.add_vol_zscore(0.35, window=15)
signals.add_medium_drift(0.15, lookback=30)
strategy = tau.StrategyConfig(
    signals,
    tau.OptimiserConfig(tc_bps=2.0, max_gross_leverage=1.0),
    tau.RiskConfig(max_drawdown=0.20),
)
data = tau.MarketData(symbols, timestamps, prices)
execution = tau.ExecutionConfig(slippage_bps=2.0, rebalance_every=5)
constraints = tau.PortfolioConstraints()

result = tau.run_backtest(data, strategy, execution, constraints)
stats = result.stats
print(f"Backtest report — {stats.bar_count} bars · {len(result.symbols)} assets")
print(f"Final NAV: ${stats.final_nav:,.2f} | Return: {stats.total_return:.1%}")
print(f"Sharpe: {stats.annualised_sharpe:.2f} | Max drawdown: {stats.max_drawdown:.1%}")
```

The report has this shape; values depend on the supplied price history:

```text
Backtest report — 252 bars · 8 assets
Final NAV: $… | Return: …%
Sharpe: … | Max drawdown: …%
```

The result includes timestamp and symbol metadata, portfolio curves, weights, and a snapshot of the configuration used. The earlier array-based call remains available as `tau.run_backtest_arrays(...)`.

For research data in Pandas, pass a price frame with a `DatetimeIndex` directly; tau handles the timestamp and array conversion. `MarketData.from_frame(...)` is also available when you want to attach external scores. `BacktestResult.to_pandas()` and `.to_polars()` return labelled curve views, and `.weights_frame()` returns symbol-labelled weights. The Rust extension is available as `tau._core`, while the top-level `tau` package wraps low-level inputs and outputs. After the initial `maturin develop`, edits to Python wrappers take effect without rebuilding Rust.

The Python options API includes scalar and chain Black–Scholes Greeks, chain implied volatility, typed SVI slices and fit reports, calendar-arbitrage checks, and delta-hedge simulation. Chain calculations release the GIL. SVI fitting returns a typed report:

```python
fit = tau.fit_svi(strikes, implied_vols, forward=forward, t_years=expiry_years)
print(fit.rho, fit.rmse_vol, fit.butterfly_arb_free)
```

## Research workflow

Start a new investigation from [`cookbook/template.ipynb`](cookbook/template.ipynb). It provides a reusable structure for loading timestamped prices, configuring a strategy, running a backtest, and recording evaluation notes. The template expects a local CSV price file, so you can use your own data source and universe.

Reusable data, factor, and reporting helpers live in [`cookbook/research`](cookbook/research/). The paper-trading adapter scaffold is in [`cookbook/paper_trade.py`](cookbook/paper_trade.py), and [`cookbook/market_data.py`](cookbook/market_data.py) contains an optional Yahoo Finance price loader. That loader requires internet access and the research extras: `python -m pip install './crates/tau-py[research]'`. Yahoo Finance data and a fixed list of surviving stocks are research inputs, not a point-in-time institutional dataset.

## Architecture

1. **Rust core (`crates/tau`)** contains market and portfolio accounting, alpha signals, volatility and covariance models, constrained optimisers, risk guards, option pricing and volatility-surface fitting, the shared `TradingSession`, and feed/broker interfaces. The core has no third-party runtime dependencies by default; its optional `serde` feature supports session snapshots.
2. **Python package (`crates/tau-py/python/tau`)** provides frame conversion, labelled result views, live-session snapshots, and typed SVI, Greek, and delta-hedge results over the native `tau._core` PyO3 extension. Bulk calculations release the GIL.
3. **Data ingestion (`crates/tau-data`, `crates/tau-databento`, `crates/tau-ingest`)** captures historical and live Databento DBN data, then publishes immutable archive partitions with manifests and checksums. Systemd units are in `deploy/systemd`.
4. **Shared session logic** handles market updates, signal blending, optimisation, drawdown checks, and order generation for both the Rust `TradingEngine` and Python `LiveSession`. Execution adapters provide fills separately.
5. **Native benchmarks (`crates/tau-bench`)** measure selected core workloads and can verify and decode a published historical DBN partition offline.

```mermaid
flowchart TD
    Caller["Python research code or live application"] --> SDK["Python tau package<br/>data conversion and result helpers"]
    SDK --> Native["PyO3 extension: tau._core<br/>validates inputs and builds core configuration"]

    Native -->|run_backtest| Historical["Historical bars and strategy config"]
    Historical --> Feed["VecFeed"]
    Native -->|backtest execution settings| SimBroker["SimBroker<br/>delay, slippage, commissions"]
    Feed --> Engine["TradingEngine"]
    SimBroker --> Engine

    Native -->|LiveSession| Live["LiveSession adapter"]

    subgraph Core["Rust core: shared TradingSession"]
        Session["TradingSession<br/>shared strategy and portfolio state"]
        History["Causal rolling price history"]
        Signals["Signal blend<br/>internal alpha + optional external scores"]
        Optimiser["Constrained optimiser<br/>covariance, costs, exposure limits"]
        Risk["Risk guard<br/>weight limits and drawdown kill switch"]
        Orders["Approved target weights<br/>converted to orders"]
        Portfolio["Portfolio accounting<br/>positions, cash, NAV, drawdown"]

        Session --> History
        History --> Signals --> Optimiser --> Risk --> Orders
        Portfolio -->|current weights| Optimiser
        Portfolio -->|drawdown| Risk
        Session -->|market and fill updates| Portfolio
    end

    Engine -->|market bars and context| Session
    Live -->|one bar and context| Session
    Orders -->|backtest orders| Engine
    Engine -->|submit orders| SimBroker
    SimBroker -->|fills| Engine
    Engine -->|apply fills| Session
    Orders -->|live orders| Live
    Live -->|orders returned| CallerBroker["Caller-provided broker"]
    CallerBroker -->|fill reports via on_fill| Live
    Live -->|reported fills| Session

    Engine -->|stats and portfolio state| Collector["Python backtest wrapper<br/>collects curves and weights"]
    Collector --> Result["BacktestResult"]
    Result --> SDK

    Native -->|feature and options calls| Analytics["Rust analytics<br/>price features, Black–Scholes, IV, SVI, hedging"]
    Analytics -->|typed outputs| SDK

    subgraph Ingestion["Databento ingestion and raw archive"]
        Provider["Databento APIs"]
        Transport["tau-databento<br/>historical and live DBN transport"]
        Ingest["tau-ingest<br/>backfill, ingest, verify"]
        Archive["tau-data<br/>immutable partitions, manifests, SHA-256"]
        Deploy["deploy/systemd<br/>live service and optional history sync"]

        Provider --> Transport
        Ingest -->|requests captures| Transport
        Transport -->|DBN records| Ingest
        Ingest -->|publish| Archive
        Deploy -->|supervise and schedule| Ingest
    end
    Archive -.->|raw DBN for downstream data loaders| Caller

    Bench["tau-bench<br/>offline core and archive workloads"]
    Bench -->|measure| Signals
    Bench -->|measure| Optimiser
    Bench -->|measure| Analytics
    Bench -->|verify and decode| Archive
```

The core Rust suite is run with `cargo test -p tau`. CI checks formatting, linting, workspace compilation, Rust integration coverage, wheel construction, and a Python smoke workflow.

## Databento ingestion (experimental)

Build the ingestion binaries with `cargo build --release -p tau-ingest --bins`. See the [Databento guide](docs/databento.md) for configuration, archive layout, backfill quoting, verification, and systemd deployment. The archive stores raw DBN partitions for downstream data loaders.

## Native performance benchmarks

Build and run the offline core suite with `cargo build --release -p tau-bench` and `target/release/tau-bench --suite core`. The optional archive suite verifies and decodes an existing historical partition. See the [benchmarking guide](docs/benchmarking.md) for workloads, reports, and regression comparisons.
