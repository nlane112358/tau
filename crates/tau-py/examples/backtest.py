"""Research workflows for the tau Rust engine's Python wheel."""

import matplotlib.pyplot as plt
import numpy as np
import tau


def make_prices(n_bars: int = 1_000, n_assets: int = 12) -> np.ndarray:
    rng = np.random.default_rng(42)
    prices = np.full((n_bars, n_assets), 100.0, dtype=np.float64)
    spreads = np.zeros(n_assets)

    for bar in range(1, n_bars):
        market_shock = 0.008 * rng.standard_normal()
        previous_spreads = spreads.copy()
        spreads = 0.88 * previous_spreads + 0.006 * rng.standard_normal(n_assets)
        prices[bar] = prices[bar - 1] * np.exp(market_shock + spreads - previous_spreads)

    return prices


def make_signals() -> tau.SignalSet:
    signals = tau.SignalSet(z_clip=3.0)
    signals.add_short_reversion(0.50, lookback=2)
    signals.add_vol_zscore(0.35, window=15)
    signals.add_medium_drift(0.15, lookback=30)
    return signals


def main() -> None:
    n_bars, n_assets = 1_000, 12
    symbols = [f"SYM{index}" for index in range(n_assets)]
    timestamps = np.arange(n_bars, dtype=np.int64) * 86_400_000_000_000
    prices = make_prices(n_bars, n_assets)
    signals = make_signals()
    risk = tau.RiskConfig(
        max_drawdown=0.10,
        max_single_weight=0.15,
        max_gross_leverage=2.0,
        max_net_exposure=0.02,
        mode=tau.KillSwitchMode.Flatten,
    )

    features = tau.price_features(prices, window=20)
    ml_features = np.stack(
        [
            features["log_returns"],
            features["momentum"],
            features["realised_volatility"],
        ],
        axis=-1,
    )
    print(f"ML feature tensor shape: {ml_features.shape}")

    print("tc_bps | sharpe | return  | max_dd  | turnover")
    results = None
    for tc_bps in (0.0, 1.0, 2.5, 5.0, 10.0):
        optimiser = tau.OptimiserConfig(
            risk_aversion=4.0,
            expected_ic=0.05,
            tc_bps=tc_bps,
            max_single_weight=0.15,
            max_gross_leverage=2.0,
            vol_window=20,
        )
        results = tau.run_backtest(
            symbols=symbols,
            timestamps=timestamps,
            prices=prices,
            signals=signals,
            optimiser=optimiser,
            risk=risk,
            slippage_bps=tc_bps,
        )
        stats = results.stats
        print(
            f"{tc_bps:6.1f} | {stats.annualised_sharpe:6.2f} | "
            f"{stats.total_return * 100:6.2f}% | "
            f"{stats.max_drawdown * 100:6.2f}% | "
            f"{stats.avg_bar_turnover:6.2f}x"
        )

    assert results is not None
    nav = results.nav_curve()
    weights = results.weights()
    print(f"Final NAV: {nav[-1]:.2f}; net exposure: {weights[-1].sum():.5f}")
    plt.plot(nav)
    plt.xlabel("Bar")
    plt.ylabel("Portfolio value")
    plt.title("tau backtest")
    plt.show()

    live_optimiser = tau.OptimiserConfig(tc_bps=2.0)
    session = tau.LiveSession(
        symbols=symbols,
        signals=signals,
        optimiser=live_optimiser,
        risk=risk,
    )
    for bar in range(50):
        orders = session.on_bar(int(timestamps[bar]), prices[bar])
        for order in orders:
            # Replace this mid-price fill with the confirmed fill from your broker SDK.
            session.on_fill(
                order.asset_idx,
                order.side,
                order.qty,
                float(prices[bar, order.asset_idx]),
            )
    print(f"LiveSession after 50 bars: NAV {session.nav:.2f}, {session.stats()}")


if __name__ == "__main__":
    main()
