# Tau

<p align="center">
  <img src="https://img.shields.io/badge/Rust-2024%20%7C%201.85%2B-000000?logo=rust&logoColor=white" alt="Rust 2024 | 1.85+" />
  <img src="https://img.shields.io/badge/Python-%3E%3D3.9%20%7C%20abi3-3776AB?logo=python&logoColor=white" alt="Python >=3.9 | abi3" />
  <img src="https://img.shields.io/badge/Core-Rust%20%7C%20Causal-16a34a" alt="Core: Rust | Causal" />
  <a href="https://github.com/nlane112358/tau/actions/workflows/ci.yml"><img src="https://github.com/nlane112358/tau/actions/workflows/ci.yml/badge.svg" alt="CI" /></a>
</p>

**Deterministic quantitative options and volatility research, causal portfolio simulation, and a Python / PyO3 research SDK.**

Tau is a Rust portfolio engine with a Python interface for causal multi-asset backtests and live strategy sessions. Configure a strategy once, run it on historical bars, and inspect the same signals, portfolio constraints, and risk controls one bar at a time.

## Options and volatility research

Tau includes a contract-level European cash-settled options replay engine, with next-snapshot multi-leg execution, bid/ask and fee accounting, settlement, portfolio Greeks, spot/volatility stress scenarios, a causal EWMA variance baseline and quote-aware model-value comparisons. The synthetic market crate supplies reproducible option chains without a data subscription. The existing multi-asset portfolio engine remains available for general research. The options replay API is currently Rust-only and is not a live options broker or an exchange margin engine.

```sh
cargo run --release --locked -p tau-synthetic --example options_replay > options_nav.csv
```

See [options research and replay](docs/options-research.md) for execution semantics, mathematical units and limitations.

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

The synthetic options generator is also available in Python. Install the Pandas
extra, then use `tau.generate_synthetic_data(paths=4, steps=90, seed=43)` to
create in-memory market, quote, and settlement DataFrames for notebooks. See
[`synthetic_visualization.ipynb`](cookbook/research/synthetic_visualization.ipynb)
for a plotting example. For streaming, use `tau.SyntheticPath` to consume one
path's observable frames at a time.

## Research workflow

Start a new investigation from [`cookbook/template.ipynb`](cookbook/template.ipynb). It provides a reusable structure for loading timestamped prices, configuring a strategy, running a backtest, and recording evaluation notes. The template expects a local CSV price file, so you can use your own data source and universe.

Reusable data, factor, and reporting helpers live in [`cookbook/research`](cookbook/research/). The paper-trading adapter scaffold is in [`cookbook/paper_trade.py`](cookbook/paper_trade.py), and [`cookbook/market_data.py`](cookbook/market_data.py) contains an optional Yahoo Finance price loader. That loader requires internet access and the research extras: `python -m pip install './crates/tau-py[research]'`. Yahoo Finance data and a fixed list of surviving stocks are research inputs, not a point-in-time institutional dataset.

## Architecture

1. **Rust core (`crates/tau`)** contains market and portfolio accounting, alpha signals, volatility and covariance models, constrained optimisers, risk guards, option pricing and volatility-surface fitting, the shared `TradingSession`, and feed/broker interfaces. The core has no third-party runtime dependencies by default; its optional `serde` feature supports session snapshots.
2. **Python package (`crates/tau-py/python/tau`)** provides frame conversion, labelled result views, live-session snapshots, and typed SVI, Greek, and delta-hedge results over the native `tau._core` PyO3 extension. Bulk calculations release the GIL.
3. **Shared session logic** handles market updates, signal blending, optimisation, drawdown checks, and order generation for both the Rust `TradingEngine` and Python `LiveSession`. Execution adapters provide fills separately.
4. **Native benchmarks (`crates/tau-bench`)** measure selected core workloads offline.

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

    Bench["tau-bench<br/>offline core workloads"]
    Bench -->|measure| Signals
    Bench -->|measure| Optimiser
    Bench -->|measure| Analytics
```

The core Rust suite is run with `cargo test -p tau`. CI checks formatting, linting, workspace compilation, Rust integration coverage, wheel construction, and a Python smoke workflow.

## Native performance benchmarks

Build and run the offline core benchmarks with `cargo build --release -p tau-bench` and `target/release/tau-bench`. See the [benchmark results table](benchmarks/results/README.md) and [benchmarking guide](docs/benchmarking.md) for current results, workloads, and regression comparisons.

### Event-driven options runtime

See [Generic event-driven options runtime](docs/runtime.md) for compile-time backend composition, causal replay, risk checks and event journaling.

### Canonical market data backends

See [Market data backends](docs/data-backends.md) for streaming ingestion, receipt-time storage queries, incremental options-chain reconstruction and synthetic event replay.

### Native causal feature datasets

`tau-features` extracts the same observable features from synthetic and replayed
options markets. Offline forward-variance labels and training-only normalisation
are kept separate from live inference. See [features documentation](docs/features.md)
for semantics, split rules, example commands and deployment compatibility checks.

### IBKR paper VPS

See [IBKR VPS deployment](docs/ibkr-vps.md) for a loopback-only Gateway and
QuestDB stack, independent Rust quote collector and broker-state observer.
This is read-only paper infrastructure, not a live trading backend.
