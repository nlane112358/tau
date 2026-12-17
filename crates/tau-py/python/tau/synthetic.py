"""Generate reproducible synthetic options markets for Python research."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

from . import _core

_SCENARIOS = (
    "baseline",
    "no_q_shift_jumps",
    "high_variance",
    "scheduled_crash",
)

_MARKET_COLUMNS = ["path_id", "step", "ts_ns", "spot", "rate", "dividend_yield"]
_QUOTE_COLUMNS = [
    "path_id",
    "step",
    "ts_ns",
    "contract_id",
    "listed_step",
    "expiry_step",
    "expiry_ts_ns",
    "strike",
    "kind",
    "multiplier",
    "bid",
    "ask",
    "bid_size",
    "ask_size",
]
_SETTLEMENT_COLUMNS = [
    "path_id",
    "step",
    "ts_ns",
    "contract_id",
    "listed_step",
    "expiry_step",
    "expiry_ts_ns",
    "strike",
    "kind",
    "multiplier",
    "payoff",
]


@dataclass(frozen=True)
class SyntheticData:
    """Generated market, quote, and settlement tables as Pandas DataFrames."""

    market: Any
    quotes: Any
    settlements: Any


def generate_synthetic_data(
    paths: int = 4,
    steps: int = 90,
    seed: int = 43,
    scenario: Optional[str] = None,
) -> SyntheticData:
    """Generate synthetic options data in memory.

    By default, path IDs cycle through four example scenarios. Set ``scenario``
    to repeat one scenario for every path. Seed and path ID together select
    each reproducible path. The returned tables contain observable market data
    only; simulator latent state is not exported.

    Requires the optional ``pandas`` dependency.
    """
    if paths < 1:
        raise ValueError("paths must be positive")
    if not 1 <= steps <= 3650:
        raise ValueError("steps must be between 1 and 3650")
    if scenario is not None and scenario not in _SCENARIOS:
        raise ValueError(f"scenario must be one of {', '.join(_SCENARIOS)}")
    try:
        import pandas as pd
    except ImportError as error:
        raise ImportError(
            "generate_synthetic_data() requires pandas; install tau[pandas]"
        ) from error

    market_rows = []
    quote_rows = []
    settlement_rows = []
    for path_id in range(paths):
        source = _core.SyntheticPath(
            steps=steps,
            seed=seed,
            path_id=path_id,
            scenario=scenario or _SCENARIOS[path_id % len(_SCENARIOS)],
        )
        for frame in source:
            market_rows.append(
                {key: frame[key] for key in _MARKET_COLUMNS}
            )
            quote_rows.extend(frame["quotes"])
            settlement_rows.extend(frame["settlements"])

    return SyntheticData(
        market=pd.DataFrame.from_records(market_rows, columns=_MARKET_COLUMNS),
        quotes=pd.DataFrame.from_records(quote_rows, columns=_QUOTE_COLUMNS),
        settlements=pd.DataFrame.from_records(
            settlement_rows, columns=_SETTLEMENT_COLUMNS
        ),
    )
