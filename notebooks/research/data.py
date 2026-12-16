"""Point-in-time aligned market data helpers for the S&P 500 example."""

from __future__ import annotations

import io
import urllib.request
from dataclasses import dataclass

import numpy as np
import pandas as pd
import yfinance as yf


@dataclass(frozen=True)
class ResearchUniverse:
    ohlcv: dict[str, pd.DataFrame]
    macro: pd.DataFrame
    sectors: pd.Series
    symbols: list[str]
    dates: pd.DatetimeIndex
    timestamps: np.ndarray
    prices: np.ndarray
    open_prices: np.ndarray
    cash_rates: np.ndarray


def fetch_sp500_metadata() -> pd.DataFrame:
    request = urllib.request.Request(
        "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies",
        headers={"User-Agent": "Mozilla/5.0"},
    )
    html = urllib.request.urlopen(request, timeout=20).read().decode("utf-8")
    table = pd.read_html(io.StringIO(html))[0][["Symbol", "GICS Sector"]].copy()
    table["Symbol"] = table["Symbol"].str.replace(".", "-", regex=False)
    return table.set_index("Symbol")


def load_universe(start: str = "2018-01-01", end: str = "2025-01-01") -> ResearchUniverse:
    meta = fetch_sp500_metadata()
    raw = yf.download(
        list(meta.index),
        start=start,
        end=end,
        auto_adjust=True,
        progress=False,
        threads=True,
    )
    if raw.empty:
        raise RuntimeError("Yahoo Finance returned no equity data.")

    close = raw["Close"].dropna(axis=1, how="all").sort_index()
    opn = raw["Open"].reindex(index=close.index, columns=close.columns)
    high = raw["High"].reindex(index=close.index, columns=close.columns)
    low = raw["Low"].reindex(index=close.index, columns=close.columns)
    volume = raw["Volume"].reindex(index=close.index, columns=close.columns)
    keep = [
        symbol
        for symbol in close.columns
        if close[symbol].isna().sum() == 0
        and (close[symbol] > 0.0).all()
        and np.isfinite(close[symbol]).all()
        and volume[symbol].isna().sum() == 0
    ]
    ohlcv = {
        "open": opn[keep].bfill().ffill(),
        "high": high[keep],
        "low": low[keep],
        "close": close[keep],
        "volume": volume[keep],
    }
    close = ohlcv["close"]

    macro = yf.download(
        ["SPY", "^IRX", "^VIX"],
        start=start,
        end=end,
        auto_adjust=True,
        progress=False,
    )["Close"].reindex(close.index).ffill().bfill()
    sectors = meta["GICS Sector"].reindex(keep).fillna("Other")
    dates = close.index
    index_utc = dates.tz_convert("UTC").tz_localize(None) if dates.tz is not None else dates
    timestamps = index_utc.to_numpy(dtype="datetime64[ns]").astype(np.int64)
    prices = np.ascontiguousarray(close.to_numpy(dtype=np.float64))
    open_prices = np.ascontiguousarray(ohlcv["open"].to_numpy(dtype=np.float64))
    open_prices = np.where(np.isfinite(open_prices) & (open_prices > 0.0), open_prices, prices)
    cash_rates = np.ascontiguousarray(
        (macro["^IRX"].shift(1).fillna(0.0) / 100.0).clip(lower=0.0).to_numpy(dtype=np.float64)
    )
    return ResearchUniverse(
        ohlcv=ohlcv,
        macro=macro,
        sectors=sectors,
        symbols=list(close.columns),
        dates=dates,
        timestamps=timestamps,
        prices=prices,
        open_prices=np.ascontiguousarray(open_prices),
        cash_rates=cash_rates,
    )
