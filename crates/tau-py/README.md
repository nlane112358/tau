# tau

`tau` is a mixed Python and Rust package: the fast extension lives at `tau._core`, while `tau` provides frame conversion, labelled results, and named SVI parameters. Pass a Pandas price frame with a datetime index directly to `run_backtest`; Polars frames can use a timestamp column. Python-only ideas can be edited and tried without rebuilding Rust after the development install. Backtest calculations still run in Rust and release the GIL while processing bars. `LiveSession` uses the same Rust `TradingSession` as the backtest engine.

## Install for development

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install 'maturin>=1.16,<2' numpy
maturin develop --manifest-path crates/tau-py/Cargo.toml --generate-stubs
```

The Rust core can be checked independently with `cargo test -p tau`.

Install the optional Pandas, Polars, and Matplotlib research dependencies when needed:

```sh
python -m pip install './crates/tau-py[research]'
```

For Pandas alone, use `python -m pip install './crates/tau-py[pandas]'`.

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
result = tau.run_backtest(
    frame,
    strategy,
    timestamp_column="timestamp",
)
```

For Pandas, pass a price `DataFrame` with a `DatetimeIndex` straight to `run_backtest`. The wrapper converts its index and values to the contiguous arrays expected by Rust. `tau.MarketData.from_frame(frame, external_scores=...)` is available when you want to keep the input data explicit. Result objects expose `.to_frame()` and `.weights_frame()` for timestamp and symbol labelled views.

SVI fitting returns named fields rather than a positional tuple:

```python
fit = tau.fit_svi(strikes, implied_vols, forward=forward, t_years=expiry_years)
print(fit.rho, fit.rmse_vol, fit.butterfly_arb_free)
```

See [`backtest.ipynb`](../../notebooks/backtest.ipynb) for bulk backtesting, a transaction-cost sweep, plotting, feature construction, and a step-by-step live session.
