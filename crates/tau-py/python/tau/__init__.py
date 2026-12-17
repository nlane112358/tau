"""Python interface for the Rust-backed tau research and trading engine."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional, Sequence

import numpy as np

from . import _core
from .synthetic import SyntheticData, generate_synthetic_data

Side = _core.Side
KillSwitchMode = _core.KillSwitchMode
SignalSet = _core.SignalSet
OptimiserConfig = _core.OptimiserConfig
RiskConfig = _core.RiskConfig
StrategyConfig = _core.StrategyConfig
ExecutionConfig = _core.ExecutionConfig
PortfolioConstraints = _core.PortfolioConstraints
Order = _core.Order
PerformanceStats = _core.PerformanceStats
LiveSession = _core.LiveSession
price_features = _core.price_features
calc_iv = _core.calc_iv
calc_iv_chain = _core.calc_iv_chain
calc_greeks_chain = _core.calc_greeks_chain
bs_greeks = _core.bs_greeks
black_scholes = _core.bs_greeks
OptionKind = _core.OptionKind
Greeks = _core.Greeks
GreeksChain = _core.GreeksChain
SviSlice = _core.SviSlice
SviFitReport = _core.SviFitReport
SVIFitResult = _core.SviFitReport
CalendarArbitrageReport = _core.CalendarArbitrageReport
check_calendar_arbitrage = _core.check_calendar_arbitrage
DeltaHedgeResult = _core.DeltaHedgeResult
simulate_delta_hedge = _core.simulate_delta_hedge
GexProfile = _core.GexProfile
SyntheticPath = _core.SyntheticPath
__version__ = _core.__version__


def _as_timestamps(values: Any) -> np.ndarray:
    if hasattr(values, "asi8"):
        return np.ascontiguousarray(values.asi8, dtype=np.int64)
    if hasattr(values, "to_numpy"):
        values = values.to_numpy()
    array = np.asarray(values)
    if np.issubdtype(array.dtype, np.datetime64):
        array = array.astype("datetime64[ns]").astype(np.int64)
    return np.ascontiguousarray(array, dtype=np.int64).reshape(-1)


@dataclass(frozen=True)
class MarketData:
    """Aligned symbols, timestamps, prices, and optional external scores.

    Use ``MarketData.from_frame(frame)`` for a Pandas DataFrame with a datetime
    index. For Polars frames, pass the datetime column name explicitly.
    """

    symbols: Sequence[str]
    timestamps: Any
    prices: Any
    external_scores: Optional[Any] = None
    tradable_mask: Optional[Any] = None
    delisting_settlements: Optional[Any] = None

    def __post_init__(self) -> None:
        prices = np.asarray(self.prices, dtype=np.float64)
        if prices.ndim == 1:
            prices = prices.reshape(-1, 1)
        if prices.ndim != 2:
            raise ValueError("prices must be a one- or two-dimensional array")
        timestamps = _as_timestamps(self.timestamps)
        symbols = tuple(str(symbol) for symbol in self.symbols)
        if len(timestamps) != prices.shape[0]:
            raise ValueError(
                f"timestamps length ({len(timestamps)}) does not match price rows ({prices.shape[0]})"
            )
        if len(symbols) != prices.shape[1]:
            raise ValueError(
                f"symbols length ({len(symbols)}) does not match price columns ({prices.shape[1]})"
            )
        external_scores = self.external_scores
        if external_scores is not None:
            external_scores = np.asarray(external_scores, dtype=np.float64)
            if external_scores.shape != prices.shape:
                raise ValueError(
                    "external_scores shape must match prices shape "
                    f"({prices.shape}), got {external_scores.shape}"
                )
            external_scores = np.ascontiguousarray(external_scores)
        tradable_mask = self.tradable_mask
        if tradable_mask is not None:
            tradable_mask = np.asarray(tradable_mask)
            if tradable_mask.dtype != np.bool_:
                raise ValueError("tradable_mask must contain boolean values")
            if tradable_mask.shape != prices.shape:
                raise ValueError(
                    "tradable_mask shape must match prices shape "
                    f"({prices.shape}), got {tradable_mask.shape}"
                )
            tradable_mask = np.ascontiguousarray(tradable_mask)
        delisting_settlements = self.delisting_settlements
        if delisting_settlements is not None:
            delisting_settlements = np.asarray(delisting_settlements, dtype=np.float64)
            if delisting_settlements.shape != prices.shape:
                raise ValueError(
                    "delisting_settlements shape must match prices shape "
                    f"({prices.shape}), got {delisting_settlements.shape}"
                )
            if np.isinf(delisting_settlements).any() or (
                np.isfinite(delisting_settlements) & (delisting_settlements < 0.0)
            ).any():
                raise ValueError(
                    "delisting_settlements must contain non-negative values or NaN"
                )
            delisting_settlements = np.ascontiguousarray(delisting_settlements)
        object.__setattr__(self, "symbols", symbols)
        object.__setattr__(self, "timestamps", timestamps)
        object.__setattr__(self, "prices", np.ascontiguousarray(prices))
        object.__setattr__(self, "external_scores", external_scores)
        object.__setattr__(self, "tradable_mask", tradable_mask)
        object.__setattr__(self, "delisting_settlements", delisting_settlements)

    @classmethod
    def from_frame(
        cls,
        frame: Any,
        *,
        timestamp_column: Optional[str] = None,
        external_scores: Optional[Any] = None,
        tradable_mask: Optional[Any] = None,
        delisting_settlements: Optional[Any] = None,
    ) -> MarketData:
        """Build market data directly from Pandas or Polars price frames."""
        columns = list(frame.columns)
        index = getattr(frame, "index", None)

        if timestamp_column is not None:
            if timestamp_column not in columns:
                raise ValueError(f"timestamp column {timestamp_column!r} is missing")
            timestamps = _timestamps_from_column(frame, timestamp_column)
            symbols = [str(name) for name in columns if name != timestamp_column]
            if hasattr(frame, "drop") and hasattr(frame, "select"):
                price_frame = frame.drop(timestamp_column)
            else:
                price_frame = frame.drop(columns=[timestamp_column])
        elif index is not None:
            timestamps = _as_timestamps(index)
            symbols = [str(name) for name in columns]
            price_frame = frame
        else:
            raise ValueError(
                "frame needs a datetime index or a timestamp_column argument"
            )

        prices = price_frame.to_numpy()
        return cls(
            symbols,
            timestamps,
            prices,
            external_scores,
            tradable_mask,
            delisting_settlements,
        )

    def _to_core(self) -> _core.MarketData:
        return _core.MarketData(
            list(self.symbols),
            self.timestamps,
            self.prices,
            self.external_scores,
            self.tradable_mask,
            self.delisting_settlements,
        )


def _timestamps_from_column(frame: Any, name: str) -> np.ndarray:
    if hasattr(frame, "get_column"):
        column = frame.get_column(name)
        try:
            import polars as pl

            dtype_name = str(column.dtype)
            if dtype_name == "Date" or dtype_name.startswith("Datetime"):
                column = column.cast(pl.Datetime("ns"))
                values = column.cast(pl.Int64).to_numpy()
            else:
                values = column.to_numpy()
        except ImportError:
            values = column.to_numpy()
        return _as_timestamps(values)
    return _as_timestamps(frame[name])


@dataclass(frozen=True)
class BacktestResult:
    """Backtest output with convenient labelled Pandas views."""

    _native: Any

    def __getattr__(self, name: str) -> Any:
        return getattr(self._native, name)

    def to_pandas(self) -> Any:
        """Return NAV, return, and drawdown curves in a timestamp-indexed DataFrame."""
        try:
            import pandas as pd
        except ImportError as error:
            raise ImportError("BacktestResult.to_pandas() requires pandas") from error
        index = pd.to_datetime(self.timestamps, unit="ns", utc=True)
        return pd.DataFrame(
            {
                "nav": self.nav_curve(),
                "return": self.return_curve(),
                "drawdown": self.drawdown_curve(),
            },
            index=index,
        )

    def to_frame(self) -> Any:
        """Backward-compatible alias for :meth:`to_pandas`."""
        return self.to_pandas()

    def to_polars(self) -> Any:
        """Return NAV, return, and drawdown curves in a Polars DataFrame."""
        try:
            import polars as pl
        except ImportError as error:
            raise ImportError("BacktestResult.to_polars() requires polars") from error
        timestamps = pl.Series("timestamp", np.asarray(self.timestamps, dtype=np.int64))
        timestamps = timestamps.cast(pl.Datetime("ns", "UTC"))
        return pl.DataFrame(
            [
                timestamps,
                pl.Series("nav", self.nav_curve()),
                pl.Series("return", self.return_curve()),
                pl.Series("drawdown", self.drawdown_curve()),
            ]
        )

    def weights_frame(self) -> Any:
        """Return portfolio weights indexed by timestamps and labelled by symbol."""
        try:
            import pandas as pd
        except ImportError as error:
            raise ImportError("BacktestResult.weights_frame() requires pandas") from error
        index = pd.to_datetime(self.timestamps, unit="ns", utc=True)
        return pd.DataFrame(self.weights(), index=index, columns=self.symbols)


def run_backtest(
    data: Any,
    strategy: StrategyConfig,
    execution: Optional[ExecutionConfig] = None,
    constraints: Optional[PortfolioConstraints] = None,
    *,
    timestamp_column: Optional[str] = None,
) -> BacktestResult:
    """Run on a ``MarketData`` object or a Pandas/Polars price frame."""
    if not isinstance(data, MarketData) and not isinstance(data, _core.MarketData):
        data = MarketData.from_frame(data, timestamp_column=timestamp_column)
    core_data = data._to_core() if isinstance(data, MarketData) else data
    native = _core.run_backtest(core_data, strategy, execution, constraints)
    return BacktestResult(native)


def run_backtest_arrays(*args: Any, **kwargs: Any) -> BacktestResult:
    """Compatibility wrapper for the original array-based backtest call."""
    return BacktestResult(_core.run_backtest_arrays(*args, **kwargs))


def fit_svi(
    strikes: Any,
    ivs: Any,
    weights: Optional[Any] = None,
    forward: Optional[float] = None,
    t_years: Optional[float] = None,
) -> SviFitReport:
    """Fit an SVI smile and return its typed slice and fit diagnostics."""
    if forward is None or t_years is None:
        raise TypeError("forward and t_years are required")
    strike_array = np.ascontiguousarray(strikes, dtype=np.float64).reshape(-1)
    iv_array = np.ascontiguousarray(ivs, dtype=np.float64).reshape(-1)
    weight_array = (
        np.ones_like(strike_array)
        if weights is None
        else np.ascontiguousarray(weights, dtype=np.float64).reshape(-1)
    )
    return _core.fit_svi(strike_array, iv_array, weight_array, forward, t_years)


def implied_correlation(index_iv: float, weights: Any, constituent_ivs: Any) -> float:
    """Return the index basket's equicorrelation proxy for a matched expiry."""
    weights = np.ascontiguousarray(weights, dtype=np.float64).reshape(-1)
    ivs = np.ascontiguousarray(constituent_ivs, dtype=np.float64).reshape(-1)
    return _core.implied_correlation(index_iv, weights, ivs)


def analyze_gex_profile(
    spot: float,
    strikes: Any,
    t_years: Any,
    ivs: Any,
    dealer_contracts: Any,
    is_calls: Any,
    multipliers: Any = 100.0,
    rate: float = 0.0,
    div_yield: float = 0.0,
) -> GexProfile:
    """Estimate dealer GEX from signed dealer contracts and find nearby flips.

    Positive ``dealer_contracts`` means dealers are long that option. Open
    interest does not identify this sign; apply any sign convention explicitly.
    Scalar expiry, IV, option kind, and multiplier values broadcast over strikes.
    """
    arrays = _gex_chain_arrays(
        strikes, t_years, ivs, dealer_contracts, is_calls, multipliers
    )
    return _core.analyze_gex_profile(spot, *arrays, rate, div_yield)


def net_dealer_gex_at_spot(
    spot: float,
    strikes: Any,
    t_years: Any,
    ivs: Any,
    dealer_contracts: Any,
    is_calls: Any,
    multipliers: Any = 100.0,
    rate: float = 0.0,
    div_yield: float = 0.0,
) -> float:
    """Estimate signed dealer dollar gamma exposure per 1% spot move."""
    arrays = _gex_chain_arrays(
        strikes, t_years, ivs, dealer_contracts, is_calls, multipliers
    )
    return _core.net_dealer_gex_at_spot(spot, *arrays, rate, div_yield)


def _gex_chain_arrays(
    strikes: Any,
    t_years: Any,
    ivs: Any,
    dealer_contracts: Any,
    is_calls: Any,
    multipliers: Any,
) -> tuple[np.ndarray, ...]:
    strikes = np.ascontiguousarray(strikes, dtype=np.float64).reshape(-1)
    n = len(strikes)

    def chain_array(values: Any, dtype: Any) -> np.ndarray:
        array = np.asarray(values, dtype=dtype)
        if array.ndim == 0:
            array = np.full(n, array.item(), dtype=dtype)
        return np.ascontiguousarray(array, dtype=dtype).reshape(-1)

    return (
        strikes,
        chain_array(t_years, np.float64),
        chain_array(ivs, np.float64),
        chain_array(dealer_contracts, np.float64),
        chain_array(is_calls, np.bool_),
        chain_array(multipliers, np.float64),
    )


__all__ = [
    "BacktestResult",
    "CalendarArbitrageReport",
    "DeltaHedgeResult",
    "ExecutionConfig",
    "Greeks",
    "GreeksChain",
    "GexProfile",
    "KillSwitchMode",
    "LiveSession",
    "MarketData",
    "OptimiserConfig",
    "OptionKind",
    "Order",
    "PerformanceStats",
    "PortfolioConstraints",
    "RiskConfig",
    "SVIFitResult",
    "SviFitReport",
    "SviSlice",
    "Side",
    "SignalSet",
    "StrategyConfig",
    "calc_iv",
    "calc_iv_chain",
    "calc_greeks_chain",
    "bs_greeks",
    "black_scholes",
    "analyze_gex_profile",
    "check_calendar_arbitrage",
    "fit_svi",
    "implied_correlation",
    "net_dealer_gex_at_spot",
    "price_features",
    "run_backtest",
    "run_backtest_arrays",
    "simulate_delta_hedge",
]
