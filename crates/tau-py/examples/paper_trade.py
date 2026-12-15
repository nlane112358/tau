"""Paper-trading adapter scaffold for tau's LiveSession.

Wraps `tau.LiveSession.on_bar(..., external_score=...)` behind a minimal
`BrokerAdapter` protocol so you can dry-run locally and swap in a real paper
broker (e.g., Alpaca or Interactive Brokers) without changing strategy logic.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, Sequence

import numpy as np
import tau


@dataclass(frozen=True)
class FillReport:
    asset_idx: int
    side: tau.Side
    qty: float
    fill_price: float
    fee: float = 0.0


class BrokerAdapter(Protocol):
    """Implement these methods against your broker's paper-trading SDK."""

    def submit_orders(
        self,
        orders: Sequence[tau.Order],
        prices: np.ndarray,
    ) -> list[FillReport]:
        ...


class DryRunBroker:
    """Simulates paper fills locally with fixed slippage and commission bps."""

    def __init__(self, slippage_bps: float = 2.5, commission_bps: float = 0.0) -> None:
        self.slippage = slippage_bps * 1e-4
        self.commission = commission_bps * 1e-4

    def submit_orders(
        self,
        orders: Sequence[tau.Order],
        prices: np.ndarray,
    ) -> list[FillReport]:
        fills: list[FillReport] = []
        for order in orders:
            mid = float(prices[order.asset_idx])
            fill_price = (
                mid * (1.0 + self.slippage)
                if order.side == tau.Side.Buy
                else mid * (1.0 - self.slippage)
            )
            fee = order.qty * fill_price * self.commission
            fills.append(
                FillReport(
                    asset_idx=order.asset_idx,
                    side=order.side,
                    qty=order.qty,
                    fill_price=fill_price,
                    fee=fee,
                )
            )
        return fills


class PaperRunner:
    """Drives LiveSession bar-by-bar and reconciles fills with a BrokerAdapter."""

    def __init__(
        self,
        session: tau.LiveSession,
        broker: BrokerAdapter,
    ) -> None:
        self.session = session
        self.broker = broker
        self.total_fills = 0
        self.slippage_dollars = 0.0

    def process_bar(
        self,
        ts_ns: int,
        prices: np.ndarray,
        external_score: np.ndarray | None = None,
    ) -> list[FillReport]:
        orders = self.session.on_bar(ts_ns, prices, external_score=external_score)
        if not orders:
            return []

        fills = self.broker.submit_orders(orders, prices)
        for fill in fills:
            ref = float(prices[fill.asset_idx])
            sign = 1.0 if fill.side == tau.Side.Buy else -1.0
            self.slippage_dollars += sign * (fill.fill_price - ref) * fill.qty
            self.session.on_fill(
                fill.asset_idx,
                fill.side,
                fill.qty,
                fill.fill_price,
                fill.fee,
            )
            self.total_fills += 1
        return fills


def demo_dry_run() -> None:
    rng = np.random.default_rng(7)
    n_bars, n_assets = 200, 16
    symbols = [f"SYM{i:02d}" for i in range(n_assets)]
    timestamps = np.arange(n_bars, dtype=np.int64) * 86_400_000_000_000
    prices = 100.0 * np.exp(
        np.cumsum(0.012 * rng.standard_normal((n_bars, n_assets)), axis=0)
    )

    signals = tau.SignalSet(z_clip=3.0)
    optimiser = tau.OptimiserConfig(
        risk_aversion=4.0,
        expected_ic=0.05,
        tc_bps=5.0,
        max_single_weight=0.10,
        max_gross_leverage=1.0,
        vol_window=60,
        vol_model="ewma",
        ewma_decay=0.94,
    )
    risk = tau.RiskConfig(
        max_drawdown=0.20,
        max_single_weight=0.10,
        max_gross_leverage=1.0,
        max_net_exposure=0.02,
        mode=tau.KillSwitchMode.Flatten,
    )
    session = tau.LiveSession(
        symbols=symbols,
        signals=signals,
        optimiser=optimiser,
        risk=risk,
        rebalance_every=5,
    )
    runner = PaperRunner(session, DryRunBroker(slippage_bps=2.5))

    for bar in range(n_bars):
        # Strictly causal synthetic external score (replace with live OHLCV factor vector).
        if bar >= 5:
            raw = -(np.log(prices[bar] / prices[bar - 5]))
            std = float(raw.std())
            ext = np.clip((raw - raw.mean()) / std, -3.0, 3.0) if std > 1e-12 else np.zeros(n_assets)
        else:
            ext = np.zeros(n_assets)
        runner.process_bar(int(timestamps[bar]), prices[bar], external_score=ext)

    print(
        f"Dry-run finished: {n_bars} bars, {runner.total_fills} fills, "
        f"slippage=${runner.slippage_dollars:.2f}, "
        f"NAV={session.nav:.2f}, flattens={session.flatten_events}"
    )
    print(session.stats())


if __name__ == "__main__":
    demo_dry_run()
