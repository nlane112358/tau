use std::f64::consts::PI;

use proptest::prelude::*;
use tau::vol::*;

#[test]
fn iv_solver_recovers_vol_including_deep_wings_and_short_expiry() {
    let cases = [
        (100.0, 100.0, 30.0 / 365.0, 0.22, OptionKind::Call), // ATM 30-day
        (100.0, 82.0, 14.0 / 365.0, 0.38, OptionKind::Put),   // Deep OTM put wing
        (600.0, 608.0, 0.25 / 365.0, 0.19, OptionKind::Call), // 6-hour 0DTE wing
    ];

    for (spot, strike, t, true_vol, kind) in cases {
        let greeks = black_scholes(spot, strike, t, 0.04, 0.013, true_vol, kind).unwrap();
        let solved = implied_vol(greeks.price, spot, strike, t, 0.04, 0.013, kind).unwrap();
        assert!(
            (solved - true_vol).abs() < 1e-6,
            "IV mismatch: solved={solved}, true={true_vol}"
        );
    }
}

#[test]
fn analytical_greeks_match_central_finite_differences() {
    let (s, k, t, r, q, v) = (100.0, 95.0, 0.25, 0.045, 0.012, 0.28);
    let g = black_scholes(s, k, t, r, q, v, OptionKind::Call).unwrap();

    let ds = 1e-4;
    let dv = 1e-4;
    let dt = 1e-5;

    let up_s = black_scholes(s + ds, k, t, r, q, v, OptionKind::Call).unwrap();
    let dn_s = black_scholes(s - ds, k, t, r, q, v, OptionKind::Call).unwrap();
    let up_v = black_scholes(s, k, t, r, q, v + dv, OptionKind::Call).unwrap();
    let dn_v = black_scholes(s, k, t, r, q, v - dv, OptionKind::Call).unwrap();
    let dn_t = black_scholes(s, k, t - dt, r, q, v, OptionKind::Call).unwrap();

    let fd_delta = (up_s.price - dn_s.price) / (2.0 * ds);
    let fd_gamma = (up_s.delta - dn_s.delta) / (2.0 * ds);
    let fd_vega = (up_v.price - dn_v.price) / (2.0 * dv);
    let fd_vanna = (up_v.delta - dn_v.delta) / (2.0 * dv);
    let fd_charm_day = ((dn_t.delta - g.delta) / dt) / 365.0;

    assert!((g.delta - fd_delta).abs() < 1e-5);
    assert!((g.gamma - fd_gamma).abs() < 1e-5);
    assert!((g.vega - fd_vega).abs() < 1e-4);
    assert!((g.vanna - fd_vanna).abs() < 1e-4);
    assert!((g.charm_per_day - fd_charm_day).abs() < 1e-4);
}

#[test]
fn svi_fitter_recovers_arbitrage_free_equity_skew() {
    let true_slice = SviSlice {
        a: 0.0020,
        b: 0.085,
        rho: -0.68,
        m: 0.015,
        sigma: 0.14,
        t_years: 30.0 / 365.0,
    };
    let forward = 500.0;
    let strikes = [
        420.0, 445.0, 465.0, 480.0, 495.0, 500.0, 510.0, 525.0, 545.0, 570.0,
    ];

    let quotes: Vec<SmileQuote> = strikes
        .iter()
        .enumerate()
        .map(|(i, &strike)| {
            // Add tiny realistic bid/ask observation jitter (+/- 0.05 vol pts).
            let jitter = if i % 2 == 0 { 0.0005 } else { -0.0005 };
            SmileQuote {
                strike,
                iv: true_slice.implied_vol_for_strike(strike, forward) + jitter,
                weight: 1.0,
            }
        })
        .collect();

    let report = fit_svi_slice(&quotes, forward, true_slice.t_years).unwrap();
    assert!(
        report.butterfly_arb_free,
        "min g(k) = {}",
        report.min_g_score
    );
    assert!(report.rmse_vol < 0.001, "rmse_vol = {}", report.rmse_vol);
}

proptest! {
    #![proptest_config(ProptestConfig {
        cases: 32,
        .. ProptestConfig::default()
    })]

    #[test]
    fn fitted_svi_slices_respect_static_no_arbitrage_bounds(
        a in 0.025f64..0.055,
        b in 0.003f64..0.035,
        rho in -0.7f64..0.7,
        m in -0.04f64..0.04,
        sigma in 0.1f64..0.25,
        t_years in 0.5f64..1.0,
    ) {
        let forward = 100.0;
        let source = SviSlice { a, b, rho, m, sigma, t_years };
        let log_moneyness: [f64; 7] = [-0.8, -0.5, -0.25, 0.0, 0.25, 0.5, 0.8];
        let quotes: Vec<SmileQuote> = log_moneyness
            .iter()
            .map(|&k| SmileQuote {
                strike: forward * k.exp(),
                iv: source.implied_vol(k),
                weight: 1.0,
            })
            .collect();

        let report = fit_svi_slice(&quotes, forward, t_years).unwrap();
        let fitted = report.slice;
        prop_assert!(fitted.a.is_finite() && fitted.b.is_finite());
        prop_assert!(fitted.rho.is_finite() && fitted.m.is_finite());
        prop_assert!(fitted.sigma.is_finite() && fitted.sigma > 0.0);
        prop_assert!(fitted.b >= 0.0);
        prop_assert!(fitted.rho > -1.0 && fitted.rho < 1.0);
        prop_assert!(fitted.b * (1.0 + fitted.rho.abs()) <= 2.0 + 1e-12);

        let minimum_variance = fitted.a
            + fitted.b * fitted.sigma * (1.0 - fitted.rho * fitted.rho).sqrt();
        prop_assert!(minimum_variance > 0.0);
        prop_assert!(report.min_g_score >= -1e-10);
        prop_assert!(report.butterfly_arb_free);
    }
}

#[test]
fn delta_hedge_captures_realized_vs_implied_vol_spread() {
    // Deterministic GBM path with 30% realized vol vs 20% implied vol.
    let mut seed: u64 = 1337;
    let mut next_normal = || {
        let mut uniform = || {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (((seed >> 11) as f64) / ((1u64 << 53) as f64)).max(1e-12)
        };
        (-2.0 * uniform().ln()).sqrt() * (2.0 * PI * uniform()).cos()
    };

    let steps = 240;
    let t0 = 30.0 / 365.0;
    let dt = t0 / steps as f64;
    let real_vol = 0.30;
    let imp_vol = 0.20;

    let mut spot = 100.0;
    let mut path = Vec::with_capacity(steps + 1);
    for i in 0..=steps {
        let t_rem = (t0 - i as f64 * dt).max(0.0);
        path.push(OptionPathStep {
            t_years_remaining: t_rem,
            spot,
            implied_vol: imp_vol,
        });
        spot *= ((-0.5 * real_vol * real_vol) * dt + real_vol * dt.sqrt() * next_normal()).exp();
    }

    let base_cfg = DeltaHedgeConfig {
        kind: OptionKind::Call,
        strike: 100.0,
        rate: 0.0,
        div_yield: 0.0,
        option_qty: 1.0,
        multiplier: 100.0,
        hedge_half_spread_bps: 0.0,
        hedge_commission_per_unit: 0.0,
        policy: HedgePolicy::EveryStep,
    };

    let result = simulate_delta_hedge(&base_cfg, &path).unwrap();
    assert!(
        result.total_pnl > 0.0,
        "long gamma with realized > implied should profit"
    );
    assert!(
        (result.total_pnl - result.theoretical_gamma_theta_pnl).abs() < 40.0,
        "total={} vs theoretical={}",
        result.total_pnl,
        result.theoretical_gamma_theta_pnl
    );

    // Verify band hedging dramatically cuts rehedges and spread cost.
    let mut tight_cfg = base_cfg;
    tight_cfg.hedge_half_spread_bps = 2.0;
    let every_step_cost = simulate_delta_hedge(&tight_cfg, &path).unwrap();

    tight_cfg.policy = HedgePolicy::DeltaBand {
        max_delta_drift: 0.05,
    };
    let band_cost = simulate_delta_hedge(&tight_cfg, &path).unwrap();
    assert!(band_cost.rehedge_count < every_step_cost.rehedge_count);
    assert!(band_cost.total_hedge_costs < every_step_cost.total_hedge_costs);
}

#[test]
fn implied_correlation_recovers_equicorrelation_and_checks_basket() {
    let weights = [0.4, 0.35, 0.25];
    let ivs = [0.2, 0.3, 0.4];
    let diag: f64 = weights
        .iter()
        .zip(ivs)
        .map(|(w, iv)| (w * iv) * (w * iv))
        .sum();
    let sum: f64 = weights.iter().zip(ivs).map(|(w, iv)| w * iv).sum();
    let expected = 0.37;
    let index_iv = (diag + expected * (sum * sum - diag)).sqrt();
    let rho = implied_correlation(index_iv, &weights, &ivs).unwrap();
    assert!((rho - expected).abs() < 1e-12);

    assert!(implied_correlation(index_iv, &[0.4, 0.35], &ivs).is_err());
    assert!(implied_correlation(index_iv, &[0.4, 0.3, 0.2], &ivs).is_err());
    assert!(implied_correlation(f64::NAN, &weights, &ivs).is_err());
    assert!(implied_correlation(index_iv, &[1.0, 0.0, 0.0], &ivs).is_err());
}

#[test]
fn gex_uses_signed_dealer_positions_and_aggregates_walls_by_strike() {
    let make = |kind, strike, dealer_contracts| ChainContract {
        kind,
        strike,
        t_years: 30.0 / 365.0,
        iv: 0.2,
        dealer_contracts,
        multiplier: 100.0,
    };
    let chain = [
        make(OptionKind::Call, 100.0, 100.0),
        make(OptionKind::Call, 100.0, 100.0),
        make(OptionKind::Call, 110.0, 150.0),
        make(OptionKind::Put, 95.0, -80.0),
    ];
    let spot = 100.0;
    let profile = analyze_gex_profile(&chain, spot, 0.0, 0.0).unwrap();
    assert_eq!(profile.call_wall, Some(100.0));
    assert_eq!(profile.put_wall, Some(95.0));
    let expected: f64 = chain
        .iter()
        .map(|c| {
            black_scholes(spot, c.strike, c.t_years, 0.0, 0.0, c.iv, c.kind)
                .unwrap()
                .gamma
                * spot
                * spot
                * 0.01
                * c.dealer_contracts
                * c.multiplier
        })
        .sum();
    assert!((profile.net_gex_per_1pct - expected).abs() < 1e-7);
    assert!(net_dealer_gex_at_spot(&chain, spot, 0.0, 0.0).unwrap() > 0.0);

    let short_chain = [make(OptionKind::Call, 100.0, -1.0)];
    assert!(net_dealer_gex_at_spot(&short_chain, spot, 0.0, 0.0).unwrap() < 0.0);
    assert_eq!(
        analyze_gex_profile(&short_chain, spot, 0.0, 0.0)
            .unwrap()
            .put_wall,
        None
    );
    assert!(
        analyze_gex_profile(&[], spot, 0.0, 0.0)
            .unwrap()
            .zero_gamma_flip
            .is_none()
    );
    assert!(
        analyze_gex_profile(&[make(OptionKind::Put, 100.0, f64::NAN)], spot, 0.0, 0.0).is_err()
    );
}

#[test]
fn gex_flip_is_an_actual_crossing() {
    let chain = [
        ChainContract {
            kind: OptionKind::Call,
            strike: 94.0,
            t_years: 30.0 / 365.0,
            iv: 0.2,
            dealer_contracts: 100.0,
            multiplier: 100.0,
        },
        ChainContract {
            kind: OptionKind::Put,
            strike: 106.0,
            t_years: 30.0 / 365.0,
            iv: 0.2,
            dealer_contracts: -100.0,
            multiplier: 100.0,
        },
    ];
    let root = analyze_gex_profile(&chain, 100.0, 0.0, 0.0)
        .unwrap()
        .zero_gamma_flip
        .expect("expected a gamma crossing near spot");
    assert!((90.0..110.0).contains(&root));
    let below = net_dealer_gex_at_spot(&chain, root - 0.01, 0.0, 0.0).unwrap();
    let above = net_dealer_gex_at_spot(&chain, root + 0.01, 0.0, 0.0).unwrap();
    assert!(below * above < 0.0);
}
