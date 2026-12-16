from __future__ import annotations

import math

import numpy as np
import pandas as pd
import polars as pl
import pytest
import tau


def _black_scholes_call(spot: float, strike: float, years: float, rate: float, vol: float) -> float:
    d1 = (math.log(spot / strike) + (rate + 0.5 * vol * vol) * years) / (vol * math.sqrt(years))
    d2 = d1 - vol * math.sqrt(years)
    cdf = lambda value: 0.5 * (1.0 + math.erf(value / math.sqrt(2.0)))
    return spot * cdf(d1) - strike * math.exp(-rate * years) * cdf(d2)


def test_calc_iv_round_trip_and_rejects_arbitrage_price():
    spot, strike, years, rate, vol = 100.0, 105.0, 0.6, 0.03, 0.27
    call_price = _black_scholes_call(spot, strike, years, rate, vol)
    solved = tau.calc_iv(call_price, spot, strike, years, rate, 0.0)
    assert solved == pytest.approx(vol, abs=1e-5)

    with pytest.raises(ValueError, match="no-arbitrage bounds"):
        tau.calc_iv(100.0, spot, strike, years, rate, 0.0)


def test_fit_svi_returns_named_parameters_and_checks_input():
    forward, years = 500.0, 30.0 / 365.0
    strikes = np.array([420.0, 445.0, 465.0, 480.0, 495.0, 500.0, 510.0, 525.0, 545.0, 570.0])
    true = {"a": 0.002, "b": 0.085, "rho": -0.68, "m": 0.015, "sigma": 0.14}
    k = np.log(strikes / forward)
    variance = true["a"] + true["b"] * (
        true["rho"] * (k - true["m"])
        + np.sqrt((k - true["m"]) ** 2 + true["sigma"] ** 2)
    )
    ivs = np.sqrt(variance / years)

    fit = tau.fit_svi(strikes, ivs, forward=forward, t_years=years)
    assert fit.rho < 0.0
    assert fit.rmse_vol < 0.002
    assert fit.butterfly_arb_free
    assert set(fit.as_dict()) == {
        "a",
        "b",
        "rho",
        "m",
        "sigma",
        "t_years",
        "rmse_vol",
        "max_abs_vol_err",
        "butterfly_arb_free",
        "min_g_score",
    }

    with pytest.raises(ValueError, match="at least 5 strikes"):
        tau.fit_svi(strikes[:4], ivs[:4], forward=forward, t_years=years)


def test_covariance_shrinkage_configuration_is_validated(backtest_inputs):
    assert backtest_inputs["optimiser"].cov_shrinkage == pytest.approx(0.35)
    result = tau.run_backtest(
        backtest_inputs["data"],
        backtest_inputs["strategy"],
        backtest_inputs["execution"],
    )
    assert result.stats.bar_count == len(backtest_inputs["timestamps"])
    assert np.isfinite(result.weights()).all()

    with pytest.raises(ValueError):
        tau.OptimiserConfig(cov_shrinkage=1.1)


def test_portfolio_constraints_and_execution_matrix_overrides(backtest_inputs):
    case = backtest_inputs
    n_bars, n_assets = case["prices"].shape
    constrained_optimiser = tau.OptimiserConfig(
        risk_aversion=4.0,
        expected_ic=0.10,
        tc_bps=2.0,
        max_single_weight=0.25,
        max_gross_leverage=1.0,
        vol_window=8,
        vol_model="ewma",
        ewma_decay=0.94,
    )
    constrained_strategy = tau.StrategyConfig(
        case["signals"], constrained_optimiser, case["risk"]
    )
    betas = np.tile(np.array([0.8, 1.0, 1.2, 0.9]), (n_bars, 1))
    constraints = tau.PortfolioConstraints(
        neutral_groups=[0, 0, 1, 1],
        neutral_betas=betas,
        target_vol_annual=0.12,
    )

    constrained = tau.run_backtest(
        case["data"], constrained_strategy, case["execution"], constraints
    )
    assert constrained.weights().shape == (n_bars, n_assets)
    assert np.isfinite(constrained.weights()).all()

    overridden_execution = tau.ExecutionConfig(
        starting_cash=100_000.0,
        slippage_bps=2.0,
        commission_bps=0.5,
        min_trade_notional=1.0,
        execution_prices=case["prices"] * 1.01,
        cash_rates=np.zeros(n_bars),
        tc_bps_matrix=np.full((n_bars, n_assets), 25.0),
        slippage_bps_matrix=np.full((n_bars, n_assets), 10.0),
    )
    overridden = tau.run_backtest(
        case["data"], constrained_strategy, overridden_execution, constraints
    )
    assert overridden.stats.final_nav != pytest.approx(constrained.stats.final_nav)

    bad_shape = tau.ExecutionConfig(
        execution_prices=np.ones((n_bars - 1, n_assets))
    )
    with pytest.raises(ValueError, match="execution_prices shape"):
        tau.run_backtest(case["data"], case["strategy"], bad_shape)


def test_backtest_result_converts_to_pandas_and_polars(backtest_result):
    pandas_frame = backtest_result.to_pandas()
    assert list(pandas_frame.columns) == ["nav", "return", "drawdown"]
    assert pandas_frame.index.tz is not None
    pd.testing.assert_frame_equal(backtest_result.to_frame(), pandas_frame)

    polars_frame = backtest_result.to_polars()
    assert polars_frame.columns == ["timestamp", "nav", "return", "drawdown"]
    assert polars_frame.height == backtest_result.stats.bar_count
    assert polars_frame.get_column("timestamp").dtype.time_zone == "UTC"


def test_run_backtest_accepts_pandas_and_polars_frames(backtest_inputs):
    case = backtest_inputs
    dates = pd.to_datetime(case["timestamps"], unit="ns", utc=True)
    pandas_prices = pd.DataFrame(case["prices"], index=dates, columns=case["symbols"])
    pandas_result = tau.run_backtest(pandas_prices, case["strategy"], case["execution"])
    assert pandas_result.stats.bar_count == len(dates)

    polars_prices = pl.DataFrame(
        {
            "timestamp": pl.Series("timestamp", case["timestamps"]).cast(
                pl.Datetime("ns", "UTC")
            ),
            **{
                symbol: case["prices"][:, index]
                for index, symbol in enumerate(case["symbols"])
            },
        }
    )
    polars_result = tau.run_backtest(
        polars_prices,
        case["strategy"],
        case["execution"],
        timestamp_column="timestamp",
    )
    assert polars_result.stats.bar_count == len(dates)


def test_feature_helper_and_live_session(backtest_inputs):
    case = backtest_inputs
    features = tau.price_features(case["prices"], window=12)
    for key in ("log_returns", "momentum", "realised_volatility"):
        assert features[key].shape == case["prices"].shape

    session = tau.LiveSession(
        symbols=case["symbols"],
        signals=case["signals"],
        optimiser=case["optimiser"],
        risk=case["risk"],
    )
    for bar in range(48):
        orders = session.on_bar(
            int(case["timestamps"][bar]),
            case["prices"][bar],
            external_score=case["scores"][bar],
        )
        for order in orders:
            session.on_fill(
                order.asset_idx,
                order.side,
                order.qty,
                float(case["prices"][bar, order.asset_idx]),
            )
    assert session.nav > 0.0
    assert session.stats().bar_count == 48
