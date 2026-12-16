from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import tau


EXAMPLES_PATH = Path(__file__).resolve().parents[3] / "notebooks"
sys.path.insert(0, str(EXAMPLES_PATH))


@pytest.fixture
def backtest_inputs():
    rng = np.random.default_rng(42)
    n_bars, n_assets = 96, 4
    symbols = [f"ASSET{i}" for i in range(n_assets)]
    timestamps = np.arange(n_bars, dtype=np.int64) * 86_400_000_000_000
    common = rng.standard_normal(n_bars)[:, None]
    idiosyncratic = rng.standard_normal((n_bars, n_assets))
    returns = 0.0004 + 0.006 * common + 0.004 * idiosyncratic
    prices = 100.0 * np.exp(np.cumsum(returns, axis=0))
    scores = np.ascontiguousarray(rng.standard_normal((n_bars, n_assets)))

    signals = tau.SignalSet(z_clip=3.0)
    signals.add_short_reversion(0.50, lookback=2)
    signals.add_vol_zscore(0.35, window=8)
    signals.add_medium_drift(0.15, lookback=20)
    optimiser = tau.OptimiserConfig(
        risk_aversion=4.0,
        expected_ic=0.10,
        tc_bps=2.0,
        max_single_weight=0.25,
        max_gross_leverage=1.0,
        vol_window=8,
        vol_model="ewma",
        ewma_decay=0.94,
        cov_shrinkage=0.35,
    )
    risk = tau.RiskConfig(
        max_drawdown=0.50,
        max_single_weight=0.25,
        max_gross_leverage=1.0,
        max_net_exposure=0.05,
        mode=tau.KillSwitchMode.Halt,
    )
    strategy = tau.StrategyConfig(signals, optimiser, risk)
    data = tau.MarketData(symbols, timestamps, prices, scores)
    execution = tau.ExecutionConfig(
        starting_cash=100_000.0,
        slippage_bps=2.0,
        commission_bps=0.5,
        min_trade_notional=1.0,
    )
    return {
        "symbols": symbols,
        "timestamps": timestamps,
        "prices": prices,
        "scores": scores,
        "signals": signals,
        "optimiser": optimiser,
        "risk": risk,
        "strategy": strategy,
        "data": data,
        "execution": execution,
    }


@pytest.fixture
def backtest_result(backtest_inputs):
    return tau.run_backtest(
        backtest_inputs["data"],
        backtest_inputs["strategy"],
        backtest_inputs["execution"],
    )
