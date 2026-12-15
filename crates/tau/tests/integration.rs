use std::collections::VecDeque;
use std::f64::consts::PI;

use tau::prelude::*;

struct VecFeed {
    snapshots: VecDeque<MarketSnapshot>,
}

impl DataFeed for VecFeed {
    fn next_snapshot(&mut self) -> Result<Option<MarketSnapshot>, TauError> {
        Ok(self.snapshots.pop_front())
    }
}

struct SlippageBroker {
    slippage_bps: f64,
}

impl Broker for SlippageBroker {
    fn submit_orders(
        &mut self,
        orders: &[Order],
        snapshot: &MarketSnapshot,
    ) -> Result<Vec<Fill>, TauError> {
        let slip = self.slippage_bps * 1e-4;
        Ok(orders
            .iter()
            .map(|o| {
                let mid = snapshot.prices[o.asset_idx];
                let fill_price = match o.side {
                    Side::Buy => mid * (1.0 + slip),
                    Side::Sell => mid * (1.0 - slip),
                };
                Fill {
                    asset_idx: o.asset_idx,
                    side: o.side,
                    qty: o.qty,
                    fill_price,
                    fee: 0.0,
                }
            })
            .collect())
    }
}

struct Lcg(u64);
impl Lcg {
    fn next_normal(&mut self) -> f64 {
        let mut u = || {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (((self.0 >> 11) as f64) / ((1u64 << 53) as f64)).max(1e-12)
        };
        (-2.0 * u().ln()).sqrt() * (2.0 * PI * u()).cos()
    }
}

fn synthetic_snapshots(n_assets: usize, n_bars: usize, seed: u64) -> Vec<MarketSnapshot> {
    let mut rng = Lcg(seed);
    let mut prices = vec![100.0; n_assets];
    let mut spreads = vec![0.0; n_assets];
    let mut out = Vec::with_capacity(n_bars);

    for t in 0..n_bars {
        if t > 0 {
            let market_shock = 0.008 * rng.next_normal();
            for i in 0..n_assets {
                let prev = spreads[i];
                spreads[i] = 0.88 * prev + 0.006 * rng.next_normal();
                let idio_ret = spreads[i] - prev;
                prices[i] *= (market_shock + idio_ret).exp();
            }
        }
        out.push(MarketSnapshot {
            ts_ns: t as i64 * 86_400_000_000_000,
            prices: prices.clone(),
        });
    }
    out
}

fn build_engine(
    snapshots: Vec<MarketSnapshot>,
    n_assets: usize,
    max_drawdown: f64,
    mode: KillSwitchMode,
) -> TradingEngine<VecFeed, SlippageBroker, L1NeutralOptimiser<DiagonalVolModel>> {
    let symbols = (0..n_assets).map(|i| format!("SYM{i}")).collect();
    let blender = SignalBlender::new(3.0)
        .unwrap()
        .add_signal(0.50, ShortTermReversion::new(2).unwrap())
        .add_signal(0.35, VolAdjustedZScore::new(15).unwrap())
        .add_signal(0.15, MediumTermDrift::new(30).unwrap());

    let risk_model = DiagonalVolModel::new(20, 1e-4).unwrap();
    let optimiser = L1NeutralOptimiser::new(
        L1NeutralConfig {
            risk_aversion: 4.0,
            expected_ic: 0.05,
            tc_bps: 2.0,
            max_single_weight: 0.15,
            max_gross_leverage: 2.0,
        },
        risk_model,
    )
    .unwrap();

    let risk_guard = RiskGuard::new(
        RiskLimits {
            max_drawdown,
            max_single_weight: 0.15,
            max_gross_leverage: 2.0,
            max_net_exposure: 0.02,
        },
        mode,
    )
    .unwrap();

    let portfolio = PortfolioState::new(100_000.0, symbols).unwrap();
    let feed = VecFeed {
        snapshots: snapshots.into(),
    };
    let broker = SlippageBroker { slippage_bps: 2.0 };

    TradingEngine::new(
        feed,
        broker,
        blender,
        optimiser,
        risk_guard,
        portfolio,
        EngineConfig::default(),
    )
    .unwrap()
}

#[test]
fn replay_is_deterministic_and_stays_neutral() {
    let data = synthetic_snapshots(12, 400, 7);

    let mut run_a = build_engine(data.clone(), 12, 0.25, KillSwitchMode::Flatten);
    let mut run_b = build_engine(data, 12, 0.25, KillSwitchMode::Flatten);

    let stats_a = run_a.run().unwrap();
    let stats_b = run_b.run().unwrap();

    assert_eq!(stats_a.final_nav, stats_b.final_nav);
    assert_eq!(stats_a.annualised_sharpe, stats_b.annualised_sharpe);
    assert_eq!(stats_a.bar_count, 400);

    let net_weight: f64 = run_a.portfolio().current_weights().iter().sum();
    assert!(
        net_weight.abs() < 0.03,
        "expected near-neutral net weight, got {net_weight}"
    );
}

#[test]
fn kill_switch_flattens_positions_when_drawdown_breached() {
    let data = synthetic_snapshots(12, 200, 99);
    // Deliberately tight 0.1% drawdown limit to force kill-switch activation
    let mut engine = build_engine(data, 12, 0.001, KillSwitchMode::Flatten);

    let _stats = engine.run().unwrap();

    assert!(
        engine.flatten_events() > 0,
        "expected kill-switch to trigger at least once"
    );
    let gross_weight: f64 = engine
        .portfolio()
        .current_weights()
        .iter()
        .map(|w| w.abs())
        .sum();
    assert!(
        gross_weight < 0.01,
        "expected flat book after kill-switch, got gross {gross_weight}"
    );
}
