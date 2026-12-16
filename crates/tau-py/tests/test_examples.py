from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pandas as pd
import pytest

from paper_trade import demo_dry_run
from research import data as research_data
from research.features import build_factors, sector_zscore
from research.report import comparison_table, plot_report


def test_load_universe_with_mocked_market_downloads(monkeypatch):
    dates = pd.date_range("2022-01-03", periods=6, freq="B")
    symbols = ["AAA", "BBB"]
    close = pd.DataFrame(
        {"AAA": [100, 101, 102, 101, 103, 104], "BBB": [80, 81, 82, 83, 82, 84]},
        index=dates,
    )
    open_prices = close * 0.999
    high = close * 1.01
    low = close * 0.99
    volume = pd.DataFrame(1_000_000.0, index=dates, columns=symbols)
    equity_download = pd.concat(
        {
            "Close": close,
            "Open": open_prices,
            "High": high,
            "Low": low,
            "Volume": volume,
        },
        axis=1,
    )
    macro_close = pd.DataFrame(
        {"SPY": np.linspace(400.0, 405.0, len(dates)), "^IRX": 2.0, "^VIX": 20.0},
        index=dates,
    )
    macro_download = pd.concat({"Close": macro_close}, axis=1)
    metadata = pd.DataFrame(
        {"GICS Sector": ["Technology", "Industrials"]}, index=symbols
    )
    calls = iter([equity_download, macro_download])

    monkeypatch.setattr(research_data, "fetch_sp500_metadata", lambda: metadata)
    monkeypatch.setattr(research_data.yf, "download", lambda *args, **kwargs: next(calls))

    universe = research_data.load_universe("2022-01-01", "2022-02-01")
    assert universe.symbols == symbols
    assert universe.prices.shape == (len(dates), len(symbols))
    assert universe.open_prices.shape == universe.prices.shape
    assert universe.cash_rates[0] == 0.0
    assert universe.cash_rates[1] == pytest.approx(0.02)


def test_research_factors_and_sector_zscores():
    rng = np.random.default_rng(19)
    dates = pd.date_range("2020-01-01", periods=320, freq="B", tz="UTC")
    symbols = ["A", "B", "C", "D"]
    returns = rng.normal(0.0003, 0.01, size=(len(dates), len(symbols)))
    close = pd.DataFrame(100.0 * np.exp(np.cumsum(returns, axis=0)), index=dates, columns=symbols)
    open_prices = close * (1.0 + rng.normal(0.0, 0.002, close.shape))
    high = np.maximum(close, open_prices) * 1.01
    low = np.minimum(close, open_prices) * 0.99
    volume = pd.DataFrame(1_000_000.0, index=dates, columns=symbols)
    spy = pd.Series(300.0 * np.exp(np.cumsum(rng.normal(0.0002, 0.008, len(dates)))), index=dates)
    macro = pd.DataFrame({"SPY": spy, "^IRX": 2.0, "^VIX": 18.0}, index=dates)
    sectors = pd.Series(["Technology", "Technology", "Health", "Health"], index=symbols)
    timestamps = dates.tz_localize(None).to_numpy(dtype="datetime64[ns]").astype(np.int64)
    universe = research_data.ResearchUniverse(
        ohlcv={
            "open": open_prices,
            "high": high,
            "low": low,
            "close": close,
            "volume": volume,
        },
        macro=macro,
        sectors=sectors,
        symbols=symbols,
        dates=dates,
        timestamps=timestamps,
        prices=np.ascontiguousarray(close.to_numpy()),
        open_prices=np.ascontiguousarray(open_prices.to_numpy()),
        cash_rates=np.zeros(len(dates)),
    )

    scores = sector_zscore(np.array([[1.0, 3.0, 2.0, 4.0]]), np.array([0, 0, 1, 1]))
    assert scores[0, 0] == pytest.approx(-scores[0, 1])
    assert scores[0, 2] == pytest.approx(-scores[0, 3])

    factors = build_factors(universe)
    assert factors.beta_matrix.shape == close.shape
    assert factors.raw_scores.shape == close.shape
    assert factors.residual_scores.shape == close.shape
    assert factors.transaction_cost_bps.shape == close.shape
    assert np.isfinite(factors.beta_matrix).all()
    assert np.isfinite(factors.raw_scores).all()
    assert np.isfinite(factors.slippage_bps).all()


def test_research_report_helpers(backtest_result):
    table = comparison_table({"synthetic": backtest_result})
    assert table.loc["synthetic", "Bars"] == backtest_result.stats.bar_count
    assert table.loc["synthetic", "Assets"] == len(backtest_result.symbols)

    benchmark = pd.Series(
        np.linspace(100_000.0, 101_000.0, backtest_result.stats.bar_count),
        index=pd.to_datetime(backtest_result.timestamps, unit="ns", utc=True).tz_localize(None),
    )
    figure, axes = plot_report({"synthetic": backtest_result}, benchmark)
    assert axes.shape == (2, 2)
    assert len(axes[0, 0].lines) == 2
    matplotlib.pyplot.close(figure)


def test_paper_trade_demo_runs(capsys):
    demo_dry_run()
    output = capsys.readouterr().out
    assert "Dry-run finished: 200 bars" in output
    assert "NAV=" in output
