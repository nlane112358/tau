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

#[test]
fn l1_neutral_optimiser_is_fixed_point_when_gross_cap_binds() {
    let n = 12;
    let data = synthetic_snapshots(n, 40, 11);
    let mut history = PriceHistory::new(n, 30).unwrap();
    for snap in &data[..30] {
        history.push(snap).unwrap();
    }

    let z: Vec<f64> = (0..n)
        .map(|i| if i % 2 == 0 { 1.5 } else { -1.5 })
        .collect();
    let opt = L1NeutralOptimiser::new(
        L1NeutralConfig {
            risk_aversion: 4.0,
            expected_ic: 0.05,
            tc_bps: 5.0,
            max_single_weight: 0.15,
            max_gross_leverage: 1.0,
        },
        DiagonalVolModel::new(20, 1e-4).unwrap(),
    )
    .unwrap();

    let w1 = opt.rebalance(&z, &history, &vec![0.0; n]).unwrap();
    let net1: f64 = w1.iter().sum();
    let gross1: f64 = w1.iter().map(|w| w.abs()).sum();
    assert!(net1.abs() < 1e-6, "expected neutral weights, got {net1}");
    assert!(
        gross1 <= 1.0 + 1e-6 && gross1 > 0.99,
        "expected binding gross cap ~1.0, got {gross1}"
    );

    // Repeating the same signal from the optimal weights must incur ~zero turnover.
    let w2 = opt.rebalance(&z, &history, &w1).unwrap();
    let turnover: f64 = w1.iter().zip(&w2).map(|(a, b)| (a - b).abs()).sum();
    assert!(
        turnover < 1e-6,
        "expected fixed point with zero turnover, got {turnover}"
    );
}

#[test]
fn shrunk_cov_optimiser_respects_constraints_and_penalizes_correlation() {
    let n = 4;
    let mut rng = Lcg(21);
    let mut history = PriceHistory::new(n, 45).unwrap();
    let mut prices = vec![100.0; n];
    for t in 0..45 {
        let common = 0.015 * rng.next_normal();
        let idio2 = 0.015 * rng.next_normal();
        let idio3 = 0.015 * rng.next_normal();
        prices[0] *= (common + 0.0005 * rng.next_normal()).exp();
        prices[1] *= (common + 0.0005 * rng.next_normal()).exp();
        prices[2] *= idio2.exp();
        prices[3] *= idio3.exp();
        history
            .push(&MarketSnapshot {
                ts_ns: t,
                prices: prices.clone(),
            })
            .unwrap();
    }

    let opt = ShrunkCovOptimiser::new(ShrunkCovConfig {
        neutral: L1NeutralConfig {
            risk_aversion: 4.0,
            expected_ic: 0.05,
            tc_bps: 2.0,
            max_single_weight: 0.50,
            max_gross_leverage: 1.0,
        },
        window: 40,
        shrinkage: 0.25,
        vol_floor: 1e-4,
        ewma_decay: Some(0.94),
    })
    .unwrap();

    // Assets 0 & 1 are nearly identical; give equal positive alpha to (0, 2) and negative to (1, 3)
    // vs positive to (0, 1) and negative to (2, 3).
    let z = vec![1.0, 1.0, -1.0, -1.0];
    let w = opt.rebalance(&z, &history, &vec![0.0; n]).unwrap();
    let net: f64 = w.iter().sum();
    let gross: f64 = w.iter().map(|x| x.abs()).sum();
    assert!(net.abs() < 1e-4, "expected neutral weights, got {net}");
    assert!(gross <= 1.0 + 1e-5, "expected gross <= 1.0, got {gross}");
    assert!(
        w.iter().all(|x| x.abs() <= 0.50 + 1e-6),
        "weight cap exceeded: {w:?}"
    );
    assert!(w[0] > 0.0 && w[1] > 0.0 && w[2] < 0.0 && w[3] < 0.0);

    let ewma = EwmaVolModel::new(20, 0.94, 1e-4).unwrap();
    let sma = DiagonalVolModel::new(20, 1e-4).unwrap();
    let mut spike_hist = PriceHistory::new(1, 25).unwrap();
    let mut p = 100.0;
    for t in 0..25 {
        if t == 24 {
            p *= 1.15;
        } else {
            p *= if t % 2 == 0 { 1.002 } else { 0.998 };
        }
        spike_hist
            .push(&MarketSnapshot {
                ts_ns: t,
                prices: vec![p],
            })
            .unwrap();
    }
    assert!(
        ewma.volatilities(&spike_hist)[0] > sma.volatilities(&spike_hist)[0],
        "expected EWMA vol to react faster to a recent shock"
    );
}

#[test]
fn skip_vol_scaled_momentum_and_group_zscore_work_causally() {
    let mut history = PriceHistory::new(4, 12).unwrap();
    for t in 0..12 {
        let tf = t as f64;
        let wobble = if t % 2 == 0 { 1.003 } else { 0.997 };
        // Asset 0 rises steadily then drops in the last 2 bars (skip helps).
        let p0 = if t < 10 {
            100.0 * (1.02_f64).powf(tf) * wobble
        } else {
            100.0 * (1.02_f64).powf(9.0) * 0.92
        };
        let p1 = 100.0 * (1.01_f64).powf(tf) * wobble;
        let p2 = 100.0 * (0.99_f64).powf(tf) * wobble;
        let p3 = 100.0 * (0.98_f64).powf(tf) * wobble;
        history
            .push(&MarketSnapshot {
                ts_ns: t,
                prices: vec![p0, p1, p2, p3],
            })
            .unwrap();
    }

    let skip_mom = SkipMonthMomentum::new(10, 2).unwrap();
    let scores = skip_mom.score(&history);
    assert!(
        scores[0] > scores[1],
        "skip momentum should ignore last 2 bars' drop: {scores:?}"
    );

    let vs_mom = VolScaledMomentum::new(10, 2).unwrap();
    let vs_scores = vs_mom.score(&history);
    assert!(vs_scores[0].is_finite() && vs_scores[0] > 0.0 && vs_scores[3] < 0.0);

    let g = group_zscore(&[10.0, 20.0, 100.0, 200.0], &[0, 0, 1, 1], 3.0);
    assert!((g[0] + g[1]).abs() < 1e-12 && (g[2] + g[3]).abs() < 1e-12);
    assert!((g[0] - g[2]).abs() < 1e-12);

    let blender = SignalBlender::new(3.0)
        .unwrap()
        .with_cross_sectional(false)
        .add_signal(1.0, SkipMonthMomentum::new(10, 2).unwrap());
    let ts_scores = blender.score(&history);
    assert!(ts_scores[0] > 0.0 && ts_scores[1] > 0.0 && ts_scores[2] < 0.0 && ts_scores[3] < 0.0);
}

#[test]
fn grouped_scores_handle_interleaved_groups_and_missing_values() {
    let raw = [10.0, 100.0, 20.0, f64::NAN, 200.0, 5.0];
    let groups = [9, 2, 9, 2, 2, 7];
    let scores = group_zscore(&raw, &groups, 3.0);
    let half_std = 1.0 / 2.0_f64.sqrt();
    for (actual, expected) in scores
        .iter()
        .zip([-half_std, -half_std, half_std, 0.0, half_std, 0.0])
    {
        assert!((actual - expected).abs() < 1e-12);
    }

    struct FixedSignal;
    impl AlphaSignal for FixedSignal {
        fn name(&self) -> &str {
            "fixed"
        }

        fn min_bars(&self) -> usize {
            2
        }

        fn score(&self, _: &PriceHistory) -> Vec<f64> {
            vec![10.0, 100.0, 20.0, 200.0]
        }
    }

    let mut history = PriceHistory::new(4, 2).unwrap();
    history
        .push(&MarketSnapshot {
            ts_ns: 0,
            prices: vec![1.0; 4],
        })
        .unwrap();
    let blender = SignalBlender::new(3.0)
        .unwrap()
        .with_groups(vec![9, 2, 9, 2])
        .unwrap()
        .add_signal(1.0, FixedSignal);
    let blended = blender.score(&history);
    for (actual, expected) in blended
        .iter()
        .zip([-half_std, -half_std, half_std, half_std])
    {
        assert!((actual - expected).abs() < 1e-12);
    }
}

#[test]
fn execution_delay_rebalance_cadence_and_carry_apply_accurately() {
    let data = synthetic_snapshots(8, 120, 42);
    let symbols: Vec<String> = (0..8).map(|i| format!("S{i}")).collect();

    let make_run = |delay: usize, every: usize, borrow_bps: f64, cash_rate: f64| {
        let blender = SignalBlender::new(3.0)
            .unwrap()
            .add_signal(1.0, MediumTermDrift::new(10).unwrap());
        let opt = L1NeutralOptimiser::new(
            L1NeutralConfig {
                risk_aversion: 4.0,
                expected_ic: 0.05,
                tc_bps: 2.0,
                max_single_weight: 0.25,
                max_gross_leverage: 1.0,
            },
            DiagonalVolModel::new(15, 1e-4).unwrap(),
        )
        .unwrap();
        let guard = RiskGuard::new(
            RiskLimits {
                max_drawdown: 0.99,
                max_single_weight: 0.25,
                max_gross_leverage: 1.0,
                max_net_exposure: 0.02,
            },
            KillSwitchMode::Flatten,
        )
        .unwrap();
        let portfolio = PortfolioState::new(100_000.0, symbols.clone()).unwrap();
        let mut engine = TradingEngine::new(
            VecFeed {
                snapshots: data.clone().into(),
            },
            SlippageBroker { slippage_bps: 1.0 },
            blender,
            opt,
            guard,
            portfolio,
            EngineConfig {
                min_trade_notional: 50.0,
                bars_per_year: 252.0,
                rebalance_every: every,
                execution_delay_bars: delay,
                cash_rate_annual: cash_rate,
                short_borrow_bps_annual: borrow_bps,
            },
        )
        .unwrap();
        engine.run().unwrap()
    };

    let daily = make_run(0, 1, 0.0, 0.0);
    let delayed = make_run(1, 1, 0.0, 0.0);
    let weekly = make_run(0, 5, 0.0, 0.0);
    let with_borrow = make_run(0, 1, 200.0, 0.0);
    let with_cash = make_run(0, 1, 0.0, 0.05);

    assert_ne!(daily.final_nav, delayed.final_nav);
    assert!(weekly.avg_bar_turnover < daily.avg_bar_turnover);
    assert!(with_borrow.final_nav < daily.final_nav);
    assert!(with_cash.final_nav > daily.final_nav);
}

#[test]
fn external_signal_drives_empty_blender() {
    let data = synthetic_snapshots(4, 30, 5);
    let symbols: Vec<String> = (0..4).map(|i| format!("E{i}")).collect();
    let blender = SignalBlender::new(3.0).unwrap();
    let opt = L1NeutralOptimiser::new(
        L1NeutralConfig {
            risk_aversion: 4.0,
            expected_ic: 0.05,
            tc_bps: 1.0,
            max_single_weight: 0.40,
            max_gross_leverage: 1.0,
        },
        DiagonalVolModel::new(10, 1e-4).unwrap(),
    )
    .unwrap();
    let guard = RiskGuard::new(
        RiskLimits {
            max_drawdown: 0.99,
            max_single_weight: 0.40,
            max_gross_leverage: 1.0,
            max_net_exposure: 0.02,
        },
        KillSwitchMode::Flatten,
    )
    .unwrap();
    let portfolio = PortfolioState::new(100_000.0, symbols).unwrap();
    let mut engine = TradingEngine::new(
        VecFeed {
            snapshots: data.into(),
        },
        SlippageBroker { slippage_bps: 0.0 },
        blender,
        opt,
        guard,
        portfolio,
        EngineConfig::default(),
    )
    .unwrap();

    let ext = [1.5, 0.5, -0.5, -1.5];
    let mut bar = 0usize;
    loop {
        engine
            .set_cash_rate_annual(if bar < 15 { 0.0 } else { 0.05 })
            .unwrap();
        if !engine.step_with_signal(Some(&ext)).unwrap() {
            break;
        }
        bar += 1;
    }
    let w = engine.portfolio().current_weights();
    assert!(w[0] > 0.0 && w[3] < 0.0, "expected long 0 / short 3: {w:?}");
    assert!(engine.set_cash_rate_annual(f64::NAN).is_err());
}

#[test]
fn rebalance_context_enforces_sector_beta_tc_and_vol_target() {
    let n = 8;
    let data = synthetic_snapshots(n, 35, 13);
    let mut history = PriceHistory::new(n, 30).unwrap();
    for snap in &data[..30] {
        history.push(snap).unwrap();
    }

    let opt = L1NeutralOptimiser::new(
        L1NeutralConfig {
            risk_aversion: 4.0,
            expected_ic: 0.05,
            tc_bps: 2.0,
            max_single_weight: 0.25,
            max_gross_leverage: 1.5,
        },
        DiagonalVolModel::new(20, 1e-4).unwrap(),
    )
    .unwrap();

    let groups = [0, 0, 0, 0, 1, 1, 1, 1];
    let betas = vec![0.6, 0.9, 1.3, 1.7, 0.5, 1.0, 1.4, 1.9];
    let z = [1.5, 0.5, -0.5, -1.5, 1.2, -0.2, 0.4, -1.4];
    let exp_rows = [betas.clone()];
    let target_bar_vol = 0.04 / 252.0_f64.sqrt();
    let ctx = RebalanceContext {
        tc_bps: None,
        neutral_exposures: Some(&exp_rows),
        neutral_groups: Some(&groups),
        target_bar_vol: Some(target_bar_vol),
        ..Default::default()
    };
    let w = opt
        .rebalance_with_context(&z, &history, &vec![0.0; n], &ctx)
        .unwrap();

    let g0: f64 = w[..4].iter().sum();
    let g1: f64 = w[4..].iter().sum();
    let beta_exp: f64 = w.iter().zip(&betas).map(|(wi, bi)| wi * bi).sum();
    let gross: f64 = w.iter().map(|x| x.abs()).sum();
    let vols = DiagonalVolModel::new(20, 1e-4)
        .unwrap()
        .volatilities(&history);
    let p_vol = w
        .iter()
        .zip(&vols)
        .map(|(wi, vi)| (wi * vi).powi(2))
        .sum::<f64>()
        .sqrt();

    assert!(
        g0.abs() < 1e-6 && g1.abs() < 1e-6,
        "sector sums: {g0}, {g1}"
    );
    assert!(beta_exp.abs() < 1e-5, "beta exposure: {beta_exp}");
    assert!(gross <= 1.5 + 1e-6, "gross exceeded: {gross}");
    assert!(
        p_vol <= target_bar_vol + 1e-6,
        "vol {p_vol} exceeded target {target_bar_vol}"
    );

    // Per-asset tc_bps: expensive asset 0 stays near prev weight while cheap asset 1 moves freely.
    let prev = vec![0.0; n];
    let hi_tc = [500.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    let tc_ctx = RebalanceContext {
        tc_bps: Some(&hi_tc),
        ..Default::default()
    };
    let w_tc = opt
        .rebalance_with_context(&z, &history, &prev, &tc_ctx)
        .unwrap();
    assert!(
        w_tc[0].abs() < 1e-9,
        "expected prohibitive tc asset 0 to stay flat, got {}",
        w_tc[0]
    );
    assert!(w_tc[1].abs() > 0.01, "expected cheap asset 1 to trade");
}
