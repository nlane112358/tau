# tau

Tau is a Rust portfolio engine with a Python interface for causal multi-asset backtests and live strategy sessions. Configure a strategy once, run it on historical bars, and inspect the same signals, portfolio constraints, and risk controls one bar at a time.

## Quick start

Build and install the local Python extension:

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

## Research workflow

The notebooks are organized around the task:

- [`examples/backtest.ipynb`](crates/tau-py/examples/backtest.ipynb) presents a concise strategy comparison, performance table, aligned portfolio and drawdown charts, exposure, and turnover.
- [`examples/survivorship_audit.ipynb`](crates/tau-py/examples/survivorship_audit.ipynb) examines historical S&P 500 membership and data coverage.
- [`examples/paper_trading.ipynb`](crates/tau-py/examples/paper_trading.ipynb) walks through a live session and a replaceable broker adapter.

The reusable data, factor, and reporting code for the research notebook lives in [`examples/research`](crates/tau-py/examples/research/).

## Architecture

1. **Rust core (`crates/tau`)** contains market and portfolio accounting, alpha signals, volatility and covariance models, constrained optimisers, risk guards, option pricing and volatility-surface fitting, the shared `TradingSession`, and feed/broker interfaces. The core has no third-party runtime dependencies.
2. **Python extension (`crates/tau-py`)** provides NumPy-backed data and results, grouped configuration objects, `run_backtest`, feature helpers, implied-volatility and SVI helpers, and `LiveSession` via PyO3. Bulk calculations release the GIL.
3. **Shared session logic** handles market updates, signal blending, optimisation, drawdown checks, and order generation for both the Rust `TradingEngine` and Python `LiveSession`. Execution adapters provide fills separately.

The core Rust suite is run with `cargo test -p tau`. CI checks formatting, linting, workspace compilation, Rust integration coverage, wheel construction, and a Python smoke workflow.
