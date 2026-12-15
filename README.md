# tau

<p align="center">
  <img src="https://img.shields.io/badge/Rust-2024%20%7C%201.85%2B-000000?logo=rust&logoColor=white" alt="Rust 2024 | 1.85+" />
  <img src="https://img.shields.io/badge/Python-%3E%3D3.9%20%7C%20abi3-3776AB?logo=python&logoColor=white" alt="Python >=3.9 | abi3" />
  <img src="https://img.shields.io/badge/Core-Zero%20Deps%20%7C%20Causal-16a34a" alt="Core: Zero Deps | Causal" />
  <a href="https://github.com/nlane112358/tau/actions/workflows/ci.yml"><img src="https://github.com/nlane112358/tau/actions/workflows/ci.yml/badge.svg" alt="CI" /></a>
</p>

**Deterministic, Strictly Causal Quantitative Trading Core, L1 Dollar-Neutral Optimiser, and Python / PyO3 Research & Live SDK — Zero Runtime Dependencies in Core.**

Tau runs multi-asset systematic strategies identically across historical backtests and bar-by-bar live sessions—combining winsorized cross-sectional alpha signals (`ShortTermReversion`, `VolAdjustedZScore`, `MediumTermDrift`), diagonal volatility scaling, L1 transaction-cost-penalised dollar-neutral optimisation, hard drawdown/exposure kill switches (`Flatten` / `Halt`), and GIL-releasing NumPy/PyO3 bindings (`import tau`) with zero external crates in the Rust core.

---

## Architecture

1. **Zero-Dependency Rust Core (`crates/tau`):**
   Provides strictly causal market state and accounting (`PriceHistory`, `PortfolioState`, `MarketSnapshot`, `Order`, `Fill`, `Side`, `PerformanceStats`), trait-based cross-sectional alpha blending (`AlphaSignal`, `SignalBlender`, `ShortTermReversion`, `VolAdjustedZScore`, `MediumTermDrift`), soft-thresholded L1 turnover-penalised optimisation (`RiskModel`, `DiagonalVolModel`, `Optimiser`, `L1NeutralOptimiser`, `L1NeutralConfig`), pre-trade exposure and drawdown guards (`RiskGuard`, `RiskLimits`, `RiskDecision`, `KillSwitchMode`), and decoupled execution traits (`DataFeed`, `Broker`, `TradingEngine`, `EngineConfig`).
2. **Python / PyO3 Extension Wheel (`crates/tau-py`):**
   Packages the core engine as an `abi3-py39` wheel via `maturin` and `pyo3`, exposing `SignalSet`, `OptimiserConfig`, `RiskConfig`, `KillSwitchMode`, `Side`, `Order`, `PerformanceStats`, `BacktestResult`, `run_backtest`, `price_features`, and `LiveSession`. Accepts `float64` NumPy arrays (`(bars, assets)` or 1D single-asset series, plus Polars/Pandas frames via `.to_numpy()`), validates inputs eagerly, and releases the GIL (`py.detach`) during bulk backtests and feature extraction.
3. **Shared Research-to-Live Loop (`TradingEngine` ↔ `LiveSession`):**
   Drives the exact same `SignalBlender`, `L1NeutralOptimiser<DiagonalVolModel>`, `RiskGuard`, and `PortfolioState` primitives in both `tau.run_backtest` (paired with an internal `SimBroker` supporting configurable slippage and commission bps) and `tau.LiveSession` (`on_bar` / `on_fill`), keeping research backtests and live execution aligned.

---

## Quickstart

### 1. Build Rust Core & Python Wheel

```bash
# Format-check, lint, type-check, and test the Rust workspace
make fmt-check clippy check test

# Create a virtualenv and install the Python wheel for development
python3 -m venv .venv
source .venv/bin/activate
python -m pip install 'maturin>=1.16,<2.0' numpy
make python-dev
```

Or build a release `abi3` wheel with generated type stubs:

```bash
make python-wheel
```

### 2. Python / PyO3 SDK (`import tau`)

```python
import numpy as np
import tau

rng = np.random.default_rng(42)
n_bars, n_assets = 252, 8
symbols = [f"ASSET{i}" for i in range(n_assets)]
timestamps = np.arange(n_bars, dtype=np.int64) * 86_400_000_000_000
prices = 100.0 * np.exp(
    np.cumsum(0.01 * rng.standard_normal((n_bars, n_assets)), axis=0)
)

# 1. Configure causal signals, optimiser, and risk limits
signals = tau.SignalSet(z_clip=3.0)
signals.add_short_reversion(0.50, lookback=2)
signals.add_vol_zscore(0.35, window=15)
signals.add_medium_drift(0.15, lookback=30)
optimiser = tau.OptimiserConfig(
    risk_aversion=4.0,
    expected_ic=0.05,
    tc_bps=2.0,
    max_single_weight=0.15,
    max_gross_leverage=2.0,
    vol_window=20,
)
risk = tau.RiskConfig(
    max_drawdown=0.10,
    max_single_weight=0.15,
    max_gross_leverage=2.0,
    max_net_exposure=0.02,
    mode=tau.KillSwitchMode.Flatten,
)

# 2. Run a GIL-releasing backtest and compute causal ML features
result = tau.run_backtest(
    symbols=symbols,
    timestamps=timestamps,
    prices=prices,
    signals=signals,
    optimiser=optimiser,
    risk=risk,
    slippage_bps=2.0,
)
features = tau.price_features(prices, window=20)
print(result.stats)

# 3. Drive the same configuration bar-by-bar in a LiveSession
session = tau.LiveSession(
    symbols=symbols,
    signals=signals,
    optimiser=optimiser,
    risk=risk,
)
for bar in range(50):
    orders = session.on_bar(int(timestamps[bar]), prices[bar])
    for order in orders:
        session.on_fill(
            order.asset_idx,
            order.side,
            order.qty,
            float(prices[bar, order.asset_idx]),
        )
print(f"Live NAV: {session.nav:.2f}, flattens: {session.flatten_events}")
```

See [`crates/tau-py/README.md`](crates/tau-py/README.md) and [`crates/tau-py/examples/backtest.ipynb`](crates/tau-py/examples/backtest.ipynb) for optional research extras (`polars`, `matplotlib`), transaction-cost sweeps, and plotting workflows.
