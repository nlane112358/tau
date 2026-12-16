"""Causal factor construction for the multi-factor research example."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .data import ResearchUniverse


@dataclass(frozen=True)
class FactorSet:
    neutral_groups: list[int]
    beta_matrix: np.ndarray
    raw_scores: np.ndarray
    residual_scores: np.ndarray
    slippage_bps: np.ndarray
    transaction_cost_bps: np.ndarray
    diagnostics: dict[str, float]


def sector_zscore(frame: pd.DataFrame | np.ndarray, group_codes: np.ndarray, clip: float = 3.0) -> np.ndarray:
    values = frame.to_numpy(dtype=np.float64) if isinstance(frame, pd.DataFrame) else frame
    out = np.zeros_like(values)
    for code in range(int(group_codes.max()) + 1):
        mask = group_codes == code
        if mask.sum() < 2:
            continue
        sub = values[:, mask]
        valid = np.isfinite(sub)
        count = valid.sum(axis=1, keepdims=True)
        mean = np.divide(
            np.where(valid, sub, 0.0).sum(axis=1, keepdims=True),
            np.maximum(count, 1),
        )
        variance = np.divide(
            np.where(valid, (sub - mean) ** 2, 0.0).sum(axis=1, keepdims=True),
            np.maximum(count - 1, 1),
        )
        std = np.sqrt(variance)
        zscore = np.where(
            (count >= 2) & valid & (std > 1e-12),
            (sub - mean) / np.where(std > 1e-12, std, 1.0),
            0.0,
        )
        out[:, mask] = np.clip(zscore, -clip, clip)
    return out


def build_factors(universe: ResearchUniverse, target_notional: float = 1_000.0) -> FactorSet:
    close = universe.ohlcv["close"]
    sectors = universe.sectors
    dates = universe.dates
    symbols = universe.symbols
    group_codes = pd.Categorical(sectors).codes
    neutral_groups = group_codes.astype(int).tolist()
    log_returns = np.log(close / close.shift(1))
    spy_returns = np.log(universe.macro["SPY"] / universe.macro["SPY"].shift(1))
    spy_variance = spy_returns.rolling(126, min_periods=30).var().replace(0.0, np.nan)
    beta = log_returns.apply(
        lambda column: column.rolling(126, min_periods=30).cov(spy_returns)
    ).div(spy_variance, axis=0)
    beta_lag = beta.shift(1).fillna(1.0).clip(-1.0, 3.5)
    beta_matrix = np.ascontiguousarray(beta_lag.to_numpy(dtype=np.float64))

    residual_market = log_returns.sub(beta_lag.mul(spy_returns, axis=0)).to_numpy(dtype=np.float64)
    residual_sector = np.zeros_like(residual_market)
    for code in range(int(group_codes.max()) + 1):
        mask = group_codes == code
        count = int(mask.sum())
        if count < 2:
            residual_sector[:, mask] = residual_market[:, mask]
            continue
        sub = residual_market[:, mask]
        total = np.nansum(sub, axis=1, keepdims=True)
        leave_one_out = (total - np.nan_to_num(sub, nan=0.0)) / (count - 1)
        residual_sector[:, mask] = sub - leave_one_out
    residual_sector = pd.DataFrame(residual_sector, index=dates, columns=symbols)

    lagged_residual = residual_sector.shift(21)
    residual_momentum = sector_zscore(
        lagged_residual.rolling(231).sum() / lagged_residual.rolling(231).std().replace(0.0, np.nan),
        group_codes,
    )
    momentum = sector_zscore(np.log(close.shift(21) / close.shift(252)), group_codes)
    intraday_return = np.log(close / universe.ohlcv["open"].replace(0.0, np.nan))
    high_low_range = (
        universe.ohlcv["high"].rolling(20).max() - universe.ohlcv["low"].rolling(20).min()
    ).replace(0.0, np.nan)
    reversal = sector_zscore(-intraday_return.rolling(5).sum(), group_codes)
    close_position = sector_zscore(
        -((close - universe.ohlcv["low"].rolling(20).min()) / high_low_range),
        group_codes,
    )
    raw_scores = np.ascontiguousarray(sector_zscore(0.50 * momentum + 0.25 * reversal + 0.25 * close_position, group_codes))
    residual_scores = np.ascontiguousarray(
        sector_zscore(0.50 * residual_momentum + 0.25 * reversal + 0.25 * close_position, group_codes)
    )

    sigma_60 = log_returns.ewm(span=60, min_periods=20).std().shift(1).fillna(0.015)
    dollar_volume = (close * universe.ohlcv["volume"]).rolling(60, min_periods=20).median().shift(1)
    dollar_volume = dollar_volume.replace(0.0, np.nan)
    impact = (
        1.5 + 0.6 * (sigma_60 * 10_000.0) * np.sqrt(target_notional / dollar_volume)
    ).fillna(3.5).clip(1.0, 25.0)
    slippage_bps = np.ascontiguousarray(impact.to_numpy(dtype=np.float64))
    transaction_cost_bps = np.ascontiguousarray(slippage_bps * 1.5)
    diagnostics = {
        "median_slippage_bps": float(np.median(slippage_bps)),
        "p95_slippage_bps": float(np.percentile(slippage_bps, 95)),
        "max_slippage_bps": float(slippage_bps.max()),
        "median_cash_yield": float(universe.cash_rates.mean()),
    }
    return FactorSet(
        neutral_groups=neutral_groups,
        beta_matrix=beta_matrix,
        raw_scores=raw_scores,
        residual_scores=residual_scores,
        slippage_bps=slippage_bps,
        transaction_cost_bps=transaction_cost_bps,
        diagnostics=diagnostics,
    )
