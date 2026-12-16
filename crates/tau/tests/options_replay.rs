use tau::{
    options::{
        Basket, Contract, Execution, Frame, Leg, Limits, OptionsSession, Outcome, Quote, Scenario,
        Settlement,
    },
    vol::OptionKind,
};

const DAY: i64 = 86_400_000_000_000;

fn contract(id: u64) -> Contract {
    Contract {
        id,
        strike: 100.0,
        expiry_ns: 3 * DAY,
        kind: OptionKind::Call,
        multiplier: 100,
    }
}

fn frame(day: i64, bid: f64, ask: f64) -> Frame {
    Frame {
        ts_ns: day * DAY,
        spot: 100.0,
        rate: 0.0,
        dividend_yield: 0.0,
        quotes: vec![Quote {
            contract: contract(1),
            bid,
            ask,
            bid_size: 10,
            ask_size: 10,
        }],
        settlements: vec![],
    }
}

fn session() -> OptionsSession {
    OptionsSession::new(10_000.0, Execution::default(), Limits::default()).unwrap()
}

fn buy(n: i32) -> Basket {
    Basket {
        legs: vec![Leg {
            contract_id: 1,
            quantity: n,
        }],
        hedge_units: 0.0,
    }
}

#[test]
fn fills_next_frame_at_ask_and_settles_with_multiplier() {
    let mut s = session();
    assert_eq!(s.advance(frame(0, 1.0, 2.0)).unwrap().nav, 10_000.0);
    s.submit(buy(2)).unwrap();
    assert!(s.portfolio().positions().is_empty());
    let report = s.advance(frame(1, 3.0, 4.0)).unwrap();
    assert_eq!(report.cash, 9198.0);
    assert_eq!(report.option_value, 700.0);
    assert_eq!(report.nav, 9898.0);
    assert!(matches!(report.outcome, Outcome::Filled { .. }));
    let report = s
        .advance(Frame {
            ts_ns: 3 * DAY,
            spot: 105.0,
            rate: 0.0,
            dividend_yield: 0.0,
            quotes: vec![],
            settlements: vec![Settlement {
                contract: contract(1),
                payoff: 5.0,
            }],
        })
        .unwrap();
    assert_eq!(report.settlement_cashflow, 1000.0);
    assert_eq!(report.nav, 10198.0);
    assert!(s.portfolio().positions().is_empty());
}

#[test]
fn atomic_rejection_when_second_leg_has_no_liquidity() {
    let mut s = session();
    let mut first = frame(0, 1.0, 2.0);
    first.quotes.push(Quote {
        contract: contract(2),
        ..first.quotes[0]
    });
    s.advance(first.clone()).unwrap();
    s.submit(Basket {
        legs: vec![
            Leg {
                contract_id: 1,
                quantity: 1,
            },
            Leg {
                contract_id: 2,
                quantity: 1,
            },
        ],
        hedge_units: 1.0,
    })
    .unwrap();
    first.ts_ns = DAY;
    first.quotes[1].ask_size = 0;
    let report = s.advance(first).unwrap();
    assert!(matches!(report.outcome, Outcome::Rejected(_)));
    assert_eq!(report.nav, 10_000.0);
    assert!(s.portfolio().positions().is_empty());
    assert_eq!(s.portfolio().hedge_units(), 0.0);
}

#[test]
fn invalid_frame_does_not_consume_pending_order() {
    let mut s = session();
    s.advance(frame(0, 1.0, 2.0)).unwrap();
    s.submit(buy(1)).unwrap();
    let mut bad = frame(1, 1.0, 2.0);
    bad.quotes[0].contract.strike = 101.0;
    assert!(s.advance(bad).is_err());
    assert_eq!(s.frame().unwrap().ts_ns, 0);
    assert!(matches!(
        s.advance(frame(1, 1.0, 2.0)).unwrap().outcome,
        Outcome::Filled { .. }
    ));
    let missing = Frame {
        quotes: vec![],
        ..frame(2, 1.0, 2.0)
    };
    assert!(s.advance(missing).is_err());
    assert_eq!(s.frame().unwrap().ts_ns, DAY);
}

#[test]
fn short_limit_and_expired_orders_are_rejected() {
    let mut s = session();
    s.advance(frame(0, 1.0, 2.0)).unwrap();
    s.submit(buy(-1)).unwrap();
    assert!(matches!(
        s.advance(frame(1, 1.0, 2.0)).unwrap().outcome,
        Outcome::Rejected(_)
    ));
    s.submit(buy(1)).unwrap();
    let expired = Frame {
        quotes: vec![],
        settlements: vec![Settlement {
            contract: contract(1),
            payoff: 0.0,
        }],
        ..frame(3, 1.0, 2.0)
    };
    assert!(matches!(
        s.advance(expired).unwrap().outcome,
        Outcome::Rejected(_)
    ));
}

#[test]
fn hedge_and_greeks_are_in_currency_units() {
    let mut s = session();
    s.advance(frame(0, 1.0, 2.0)).unwrap();
    s.submit(Basket {
        hedge_units: -10.0,
        ..buy(1)
    })
    .unwrap();
    let report = s.advance(frame(1, 1.0, 2.0)).unwrap();
    assert!((report.cash - 10798.9).abs() < 1e-8);
    assert_eq!(report.hedge_value, -1000.0);
    let exposure = s.portfolio().exposure(s.frame().unwrap()).unwrap();
    assert!(exposure.delta > 40.0 && exposure.delta < 45.0);
    assert!(exposure.gamma > 0.0 && exposure.vega > 0.0);
    let pnl = s
        .portfolio()
        .scenario_pnl(
            s.frame().unwrap(),
            Scenario {
                spot_return: 0.0,
                vol_shift: 0.0,
            },
        )
        .unwrap();
    assert!(pnl.abs() < 1e-4);
}

#[test]
fn closing_sale_receives_bid_less_fee() {
    let mut s = session();
    s.advance(frame(0, 1.0, 2.0)).unwrap();
    s.submit(buy(1)).unwrap();
    s.advance(frame(1, 1.0, 2.0)).unwrap();
    s.submit(buy(-1)).unwrap();
    let report = s.advance(frame(2, 3.0, 4.0)).unwrap();
    assert_eq!(report.nav, 10_098.0);
    assert!(s.portfolio().positions().is_empty());
}

#[test]
fn position_limits_reject_whole_basket() {
    let mut s = OptionsSession::new(
        10_000.0,
        Execution::default(),
        Limits {
            max_gross_contracts: 1,
            ..Limits::default()
        },
    )
    .unwrap();
    s.advance(frame(0, 1.0, 2.0)).unwrap();
    s.submit(buy(2)).unwrap();
    let report = s.advance(frame(1, 1.0, 2.0)).unwrap();
    assert!(matches!(report.outcome, Outcome::Rejected(_)));
    assert_eq!(report.cash, 10_000.0);
}

#[test]
fn ewma_updates_causally_and_rejects_repeated_timestamps() {
    use tau::options::EwmaVariance;
    let mut forecast = EwmaVariance::new(1.0, 0.04).unwrap();
    assert_eq!(forecast.observe(0, 100.0).unwrap(), 0.04);
    assert_eq!(forecast.observations(), 0);
    let variance = forecast.observe(DAY, 100.0 * 0.01_f64.exp()).unwrap();
    assert!((variance - (0.5 * 0.04 + 0.5 * 365.0 * 0.0001)).abs() < 1e-12);
    assert!(forecast.observe(DAY, 101.0).is_err());
    assert_eq!(forecast.annual_variance(), variance);
    assert_eq!(forecast.observations(), 1);
}

#[test]
fn model_edge_accounts_for_spread_multiplier_and_fee() {
    use tau::options::model_edge;
    let f = frame(0, 1.0, 2.0);
    let edge = model_edge(&f, &f.quotes[0], 0.04, 1.0).unwrap();
    assert!((edge.buy_edge + edge.sell_edge + 102.0).abs() < 1e-9);
    assert!((edge.buy_edge - (edge.model_value - 201.0)).abs() < 1e-9);
    assert!(model_edge(&f, &f.quotes[0], -0.04, 1.0).is_err());
}
