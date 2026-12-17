use tau::{engine::DataFeed, vol::black_scholes};
use tau_data::synthetic::{
    CsvExporter, Expiry, MarketConfig, MarketPath, OptionKind, PhysicalModel, PricingModel,
    PricingSlice, Regime, Shock, UnderlyingFeed,
};

fn small() -> MarketConfig {
    MarketConfig {
        steps: 8,
        strikes_each_side: 2,
        expiries: vec![
            Expiry {
                listed_step: 0,
                expiry_step: 4,
            },
            Expiry {
                listed_step: 4,
                expiry_step: 8,
            },
        ],
        ..MarketConfig::default()
    }
}

#[test]
fn seeded_replay_and_feed_agree() {
    let config = small();
    let mut a = MarketPath::new(config.clone(), 7, 0).unwrap();
    let mut b = MarketPath::new(config.clone(), 7, 0).unwrap();
    let mut c = MarketPath::new(config.clone(), 7, 1).unwrap();
    let mut feed = UnderlyingFeed::new(config, 7, 0).unwrap();
    let mut distinct = false;
    for step in 0..=8 {
        let frame = a.next_frame().unwrap().unwrap();
        assert_eq!(frame, b.next_frame().unwrap().unwrap());
        assert_eq!(a.last_truth(), b.last_truth());
        distinct |= frame.spot != c.next_frame().unwrap().unwrap().spot;
        let snapshot = feed.next_snapshot().unwrap().unwrap();
        assert_eq!(frame.step, step);
        assert_eq!(snapshot.ts_ns, frame.ts_ns);
        assert_eq!(snapshot.prices, vec![frame.spot]);
        assert!(frame.spot > 0.0);
        assert!(a.last_truth().unwrap().variance >= 0.0);
    }
    assert!(distinct);
    assert!(a.next_frame().unwrap().is_none());
    assert!(feed.next_snapshot().unwrap().is_none());
}

#[test]
fn contracts_have_fixed_identity_and_settle_once() {
    let mut path = MarketPath::new(small(), 42, 0).unwrap();
    let first = path.next_frame().unwrap().unwrap();
    assert_eq!(first.quotes.len(), 10);
    let contracts: Vec<_> = first.quotes.iter().map(|q| q.contract).collect();
    for step in 1..=8 {
        let f = path.next_frame().unwrap().unwrap();
        for q in &f.quotes {
            assert!(q.bid >= 0.0 && q.ask > q.bid && q.bid_size > 0 && q.ask_size > 0);
            assert!(q.contract.expiry_step > step);
        }
        if step < 4 {
            assert_eq!(
                f.quotes.iter().map(|q| q.contract).collect::<Vec<_>>(),
                contracts
            );
        }
        if step == 4 || step == 8 {
            assert_eq!(f.settlements.len(), 10);
            for settlement in &f.settlements {
                let c = settlement.contract;
                assert_eq!(c.expiry_step, step);
                let payoff = if c.kind == OptionKind::Call {
                    (f.spot - c.strike).max(0.0)
                } else {
                    (c.strike - f.spot).max(0.0)
                };
                assert_eq!(settlement.payoff, payoff);
            }
        } else {
            assert!(f.settlements.is_empty());
        }
        if step == 8 {
            assert!(f.quotes.is_empty());
        }
    }
}

#[test]
fn future_shock_cannot_change_past_quotes() {
    let config = small();
    let mut shocked = config.clone();
    shocked.shocks.push(Shock {
        step: 5,
        log_return: -0.2,
        variance_add: 0.1,
    });
    shocked.regimes.push(Regime {
        start_step: 6,
        model: PhysicalModel {
            long_run_variance: 0.16,
            ..config.physical
        },
    });
    let mut a = MarketPath::new(config, 19, 1).unwrap();
    let mut b = MarketPath::new(shocked, 19, 1).unwrap();
    for _ in 0..5 {
        assert_eq!(a.next_frame().unwrap(), b.next_frame().unwrap());
    }
    let fa = a.next_frame().unwrap().unwrap();
    let fb = b.next_frame().unwrap().unwrap();
    assert!((fb.spot / fa.spot - (-0.2_f64).exp()).abs() < 1e-12);
    assert!(b.last_truth().unwrap().stress_shock);
    b.next_frame().unwrap();
    assert_eq!(b.last_truth().unwrap().physical_regime, 1);
}

#[test]
fn flat_pricing_matches_black_scholes_and_merton_has_parity() {
    let m = PricingModel {
        jump_intensity: 0.0,
        variance_shift: 0.0,
        ..PricingModel::default()
    };
    let slice = PricingSlice::new(100.0, 0.04, 0.5, m).unwrap();
    for strike in [80.0, 100.0, 120.0] {
        let p = slice.prices(strike).unwrap();
        let bs = black_scholes(
            100.0,
            strike,
            0.5,
            m.rate,
            m.dividend_yield,
            0.2,
            OptionKind::Call,
        )
        .unwrap();
        assert!((p.call - bs.price).abs() < 1e-10);
    }
    for jump in [-0.3, 0.3] {
        let m = PricingModel {
            jump_log_size: jump,
            ..PricingModel::default()
        };
        let slice = PricingSlice::new(100.0, 0.04, 0.5, m).unwrap();
        let calls: Vec<_> = (60..=140)
            .step_by(5)
            .map(|k| {
                let strike = f64::from(k);
                let p = slice.prices(strike).unwrap();
                let s = 100.0 * (-m.dividend_yield * 0.5).exp();
                let kd = strike * (-m.rate * 0.5).exp();
                assert!((p.call - p.put - (s - kd)).abs() < 1e-10);
                assert!(p.call >= (s - kd).max(0.0) - 1e-10 && p.call <= s + 1e-10);
                assert!(p.put >= (kd - s).max(0.0) - 1e-10 && p.put <= kd + 1e-10);
                p.call
            })
            .collect();
        assert!(calls.windows(2).all(|w| w[1] <= w[0] + 1e-5));
        assert!(calls.windows(3).all(|w| w[0] - 2.0 * w[1] + w[2] >= -1e-5));
    }
}

#[test]
fn deterministic_path_and_config_validation() {
    let mut config = small();
    config.initial_variance = 0.0;
    config.physical = PhysicalModel {
        drift: 0.1,
        mean_reversion: 0.0,
        long_run_variance: 0.0,
        vol_of_vol: 0.0,
        jump_intensity: 0.0,
        ..config.physical
    };
    let expected = config.initial_spot * (config.physical.drift * config.dt_years() * 8.0).exp();
    let mut path = MarketPath::new(config.clone(), 0, 0).unwrap();
    let mut last = 0.0;
    while let Some(frame) = path.next_frame().unwrap() {
        last = frame.spot;
    }
    assert!((last - expected).abs() < 1e-8);
    config.step_seconds = 0;
    assert!(MarketPath::new(config, 0, 0).is_err());
    let mut config = small();
    config.expiries.push(config.expiries[1]);
    assert!(config.validate().is_err());
    let mut config = small();
    config.start_ts_ns = i64::MAX;
    assert!(config.validate().is_err());
}

#[test]
fn csv_exports_observations_not_latent_state() {
    let mut path = MarketPath::new(small(), 9, 4).unwrap();
    let (mut market, mut quotes, mut settlements) = (Vec::new(), Vec::new(), Vec::new());
    {
        let mut csv = CsvExporter::new(&mut market, &mut quotes, &mut settlements).unwrap();
        while let Some(frame) = path.next_frame().unwrap() {
            csv.write_frame(&frame).unwrap();
        }
        csv.flush().unwrap();
    }
    let market = String::from_utf8(market).unwrap();
    let quotes = String::from_utf8(quotes).unwrap();
    let settlements = String::from_utf8(settlements).unwrap();
    assert_eq!(market.lines().count(), 10);
    assert_eq!(quotes.lines().count(), 81);
    assert_eq!(settlements.lines().count(), 21);
    assert!(!market.contains("variance"));
    assert!(quotes.lines().all(|line| line.split(',').count() == 14));
    assert!(
        settlements
            .lines()
            .all(|line| line.split(',').count() == 11)
    );
}
