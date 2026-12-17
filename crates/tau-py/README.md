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

Install the optional Pandas, Polars, Matplotlib, yfinance, lxml, and PyArrow research dependencies when needed. PyArrow adds Parquet support for research data:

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

## Live sessions

`LiveSession` accepts the same grouped `StrategyConfig` and `PortfolioConstraints` as a backtest. Pass `neutral_betas` as an `(factors, assets)` matrix on each bar for multi-factor neutrality; the older one-dimensional `neutral_beta` argument is still supported. Call `apply_carry` before `on_bar` when modeling cash interest and borrow costs, and use `shares` to reconcile the internal book with the broker.

```python
session = tau.LiveSession(symbols, strategy=strategy, constraints=constraints)
session.apply_carry(0.04, short_borrow_bps_annual=25.0, bars_per_year=252.0)
orders = session.on_bar(
    int(timestamps[-1]),
    prices[-1],
    neutral_betas=np.vstack([market_beta, sector_beta]),
)
for order in orders:
    session.on_fill(
        order.asset_idx,
        order.side,
        order.qty,
        float(prices[-1, order.asset_idx]),
        reference_price=float(prices[-1, order.asset_idx]),
    )

state = session.snapshot()  # JSON with warm-up history and cadence state
resumed = tau.LiveSession(symbols, strategy=strategy, constraints=constraints)
resumed.restore(state)
```

The snapshot restores portfolio accounting, peak NAV, rolling history, drawdown state, and the rebalance counter. Recreate the session with the same strategy configuration before restoring it.

## Build features for ML

```python
features = tau.price_features(prices, window=20)
X = np.stack(
    [features["log_returns"], features["momentum"], features["realised_volatility"]],
    axis=-1,
)
```

Feature matrices are aligned to the input bars and assets. Momentum and realised volatility are zero during their `window`-bar warm-up and are NaN while their rolling window contains missing returns. The Rust calculations release Python's GIL after converting the input to one flat row-major buffer.

Polars input works directly:

```python
result = tau.run_backtest(
    frame,
    strategy,
    timestamp_column="timestamp",
)
```

For Pandas, pass a price `DataFrame` with a `DatetimeIndex` straight to `run_backtest`. The wrapper converts its index and values to the contiguous arrays expected by Rust. `tau.MarketData.from_frame(frame, external_scores=...)` is available when you want to keep the input data explicit. Result objects expose `.to_pandas()` and `.to_polars()` for timestamp-labelled NAV, return, and drawdown curves, plus `.weights_frame()` for symbol-labelled weights. `.to_frame()` remains a Pandas alias.

SVI fitting returns a typed report with a reusable `SviSlice`. The options API also includes vectorized chain IV and Greeks, multi-expiry calendar checks, and discrete delta-hedge simulation; chain and path calculations release Python's GIL.

```python
fit = tau.fit_svi(strikes, implied_vols, forward=forward, t_years=expiry_years)
print(fit.rho, fit.rmse_vol, fit.butterfly_arb_free)
chain = tau.calc_greeks_chain(spots, strikes, vols, t_years=expiry_years, rate=rate, div_yield=div_yield)
iv = tau.calc_iv_chain(market_prices, spots, strikes, t_years=expiry_years, rate=rate, div_yield=div_yield)
short_fit = tau.fit_svi(short_strikes, short_ivs, forward=forward, t_years=short_expiry_years)
calendar = tau.check_calendar_arbitrage([short_fit.slice, fit.slice])
```

Start a research notebook from [`template.ipynb`](../../cookbook/template.ipynb), which includes timestamped price loading, strategy configuration, backtesting, and result inspection.

The Python test suite lives in `tests/` and runs with `python -m pytest crates/tau-py/tests` after installing the `test` and `research` extras.

## Generate synthetic options data

Install the Pandas extra, then generate a small in-memory experiment directly
from Python or a notebook:

```python
import tau

synthetic = tau.generate_synthetic_data(paths=4, steps=90, seed=43)
market = synthetic.market
quotes = synthetic.quotes
settlements = synthetic.settlements
```

The three attributes are Pandas DataFrames with the same observable columns as
the `tau-synthetic` CSV exporter. Path IDs cycle through the baseline,
no-Q-shift/no-Q-jump, high-variance, and scheduled-crash scenarios. For lower
memory use or a custom scenario, iterate one path at a time with
`tau.SyntheticPath(steps=90, seed=43, path_id=0, scenario="baseline")`; each
frame contains market fields and lists of quote and settlement rows. Pass a
scenario to `generate_synthetic_data` to repeat it for every path; valid names
are `baseline`, `no_q_shift_jumps`, `high_variance`, and `scheduled_crash`. The
generator does not export latent variance or other simulator-only state.
