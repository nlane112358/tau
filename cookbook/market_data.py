"""Historical adjusted-close price panel for focused research notebooks."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
import yfinance as yf


DEFAULT_SYMBOLS = (
    "AAPL", "MSFT", "AMZN", "GOOGL", "META", "NVDA",
    "JPM", "XOM", "JNJ", "PG", "WMT", "UNH",
)


def load_equity_prices(
    start: str = "2023-01-01",
    end: str = "2025-01-01",
    symbols: Sequence[str] = DEFAULT_SYMBOLS,
) -> pd.DataFrame:
    """Download aligned adjusted daily closes, rejecting missing assets and prices."""
    names = tuple(symbols)
    if not names or len(set(names)) != len(names):
        raise ValueError("symbols must be non-empty and unique")
    raw = yf.download(
        list(names),
        start=start,
        end=end,
        auto_adjust=True,
        progress=False,
        threads=False,
        group_by="column",
        timeout=20,
    )
    if raw.empty or "Close" not in raw:
        raise RuntimeError("Yahoo Finance returned no adjusted close prices; check the connection and date range")
    close = raw["Close"]
    if isinstance(close, pd.Series):
        close = close.to_frame(name=names[0])
    missing = [name for name in names if name not in close.columns or close[name].notna().sum() == 0]
    if missing:
        raise RuntimeError(f"Yahoo Finance returned no prices for: {', '.join(missing)}")
    close = close.loc[:, list(names)].sort_index()
    close = close.where(np.isfinite(close) & (close > 0.0))
    dropped = int(close.isna().any(axis=1).sum())
    close = close.dropna(how="any")
    if len(close) < 60:
        raise RuntimeError(f"Only {len(close)} complete daily bars remain; need at least 60")
    print(
        f"Yahoo Finance adjusted closes: {len(close)} bars, {len(names)} assets, "
        f"{close.index[0].date()} to {close.index[-1].date()} "
        f"({dropped} incomplete dates removed)"
    )
    return close
