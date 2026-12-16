# tau

`tau` is a Python wheel backed by the tau Rust engine. `MarketData` groups symbols, int64 timestamps, float64 prices shaped `(bars, assets)`, and optional external scores. `StrategyConfig`, `ExecutionConfig`, and `PortfolioConstraints` keep strategy choices, simulation settings, and portfolio rules together. Pandas and Polars frames work after calling `.to_numpy()`. Bulk backtests release the GIL while the engine processes bars. `LiveSession` uses the same Rust `TradingSession` as the backtest engine.

## Install for development

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install 'maturin>=1.16,<2' numpy
maturin develop --manifest-path crates/tau-py/Cargo.toml --generate-stubs
```

The Rust core can be checked independently with `cargo test -p tau`.

Install the optional Polars and Matplotlib dependencies when needed:

```sh
python -m pip install './crates/tau-py[research]'
```

## Run a backtest

```python
import matplotlib.pyplot as plt
import numpy as np
import tau

prices = np.asarray(price_matrix, dtype=np.float64)  # bars x assets
timestamps = np.arange(len(prices), dtype=np.int64)
symbols = [f"ASSET{i}" for i in range(prices.shape[1])]

signals = tau.SignalSet(z_clip=3.0)
signals.add_short_reversion(0.50, lookback=2)
signals.add_vol_zscore(0.35, window=15)
signals.add_medium_drift(0.15, lookback=30)
strategy = tau.StrategyConfig(
    signals,
    tau.OptimiserConfig(tc_bps=2.0),
    tau.RiskConfig(mode=tau.KillSwitchMode.Flatten),
)
data = tau.MarketData(symbols, timestamps, prices)
execution = tau.ExecutionConfig(slippage_bps=2.0)
constraints = tau.PortfolioConstraints()

result = tau.run_backtest(data, strategy, execution, constraints)

print(result.stats.annualised_sharpe, result.stats.total_return)
plt.plot(result.nav_curve())
plt.xlabel("Bar")
plt.ylabel("Portfolio value")
plt.show()
```

`run_backtest` returns summary metrics plus NumPy arrays for `nav_curve()`, `drawdown_curve()`, `return_curve()`, and per-bar `weights()`. It also exposes `timestamps`, `symbols`, and `config_snapshot` so charts and reports can use the original bar labels and assumptions. The simulated broker applies configurable fixed slippage and commission. The previous array-based call signature remains available as `run_backtest_arrays`.

## Build features for ML

```python
features = tau.price_features(prices, window=20)
X = np.stack(
    [features["log_returns"], features["momentum"], features["realised_volatility"]],
    axis=-1,
)
```

Feature matrices are aligned to the input bars and assets. Momentum and realised volatility are zero during their `window`-bar warm-up. The Rust calculations release Python's GIL after converting the input to owned numeric data.

Polars input works directly:

```python
prices = frame.select("asset_a", "asset_b", "asset_c").to_numpy()
data = tau.MarketData(symbols, timestamps, prices)
strategy = tau.StrategyConfig(signals, optimiser, risk)
result = tau.run_backtest(data, strategy)
```

See [`examples/backtest.ipynb`](examples/backtest.ipynb) for bulk backtesting, a transaction-cost sweep, plotting, feature construction, and a step-by-step live session.
