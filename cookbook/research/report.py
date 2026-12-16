"""Consistent comparison tables and charts for tau backtest results."""

from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


TAU_BLUE = "#2563eb"
BENCHMARK_GREY = "#6b7280"
DRAWDOWN_RED = "#dc2626"
PALETTE = [TAU_BLUE, "#0f766e", "#7c3aed", "#d97706", "#0891b2"]


def comparison_table(results: dict[str, object]) -> pd.DataFrame:
    rows = []
    for name, result in results.items():
        stats = result.stats
        rows.append(
            {
                "Strategy": name,
                "Bars": stats.bar_count,
                "Assets": len(result.symbols),
                "Return": stats.total_return,
                "CAGR": stats.cagr,
                "Sharpe": stats.annualised_sharpe,
                "Annualised vol": stats.annualised_volatility,
                "Sortino": stats.annualised_sortino,
                "Max drawdown": stats.max_drawdown,
                "Calmar": stats.calmar,
                "Turnover / bar": stats.avg_bar_turnover,
                "Gross market P&L": stats.gross_market_pnl,
                "Slippage": stats.total_slippage,
                "Commission": stats.total_commissions,
                "Short borrow": stats.total_short_borrow,
                "Cash carry": stats.total_cash_carry,
                "Fees": stats.total_fees,
            }
        )
    return pd.DataFrame(rows).set_index("Strategy")


def plot_report(
    results: dict[str, object],
    benchmark_nav: pd.Series | np.ndarray,
) -> tuple[plt.Figure, np.ndarray]:
    figure, axes = plt.subplots(2, 2, figsize=(13, 8), sharex="col")
    nav_ax, dd_ax, exposure_ax, turnover_ax = axes.ravel()
    first_result = next(iter(results.values()))
    result_dates = pd.to_datetime(first_result.timestamps, unit="ns", utc=True).tz_localize(None)
    for index, (name, result) in enumerate(results.items()):
        color = PALETTE[index % len(PALETTE)]
        dates = pd.to_datetime(result.timestamps, unit="ns", utc=True).tz_localize(None)
        nav_ax.plot(dates, result.nav_curve(), label=name, color=color, linewidth=2.2 if index == 0 else 1.5)
        if index == 0:
            dd_ax.plot(
                dates,
                result.drawdown_curve() * 100.0,
                color=DRAWDOWN_RED,
                linewidth=1.7,
                label=name,
            )
        weights = result.weights()
        gross = np.abs(weights).sum(axis=1)
        turnover = np.r_[gross[0] * 0.5, np.abs(np.diff(weights, axis=0)).sum(axis=1) * 0.5]
        exposure_ax.plot(dates, gross, color=color, linewidth=1.5, label=name)
        turnover_ax.plot(dates, turnover, color=color, linewidth=1.3, label=name)

    if isinstance(benchmark_nav, pd.Series):
        benchmark_dates = benchmark_nav.index
        benchmark_values = benchmark_nav.to_numpy()
    else:
        benchmark_dates = result_dates
        benchmark_values = benchmark_nav
    nav_ax.plot(benchmark_dates, benchmark_values, color=BENCHMARK_GREY, linestyle="--", linewidth=1.8, label="SPY")
    nav_ax.set_title("Portfolio value")
    nav_ax.set_ylabel("Portfolio value ($)")
    nav_ax.legend(frameon=False, fontsize=9)
    dd_ax.set_title("Drawdown · primary strategy")
    dd_ax.set_ylabel("Drawdown (%)")
    dd_ax.legend(frameon=False, fontsize=9)
    exposure_ax.set_title("Gross exposure")
    exposure_ax.set_ylabel("Gross weight")
    exposure_ax.set_xlabel("Date")
    exposure_ax.legend(frameon=False, fontsize=9)
    turnover_ax.set_title("One-way turnover")
    turnover_ax.set_ylabel("One-way turnover / bar")
    turnover_ax.set_xlabel("Date")
    turnover_ax.legend(frameon=False, fontsize=9)
    for ax in axes.ravel():
        ax.grid(axis="y", alpha=0.22)
        ax.tick_params(axis="both", labelsize=10)
        ax.margins(x=0.01)
    figure.tight_layout()
    return figure, axes
