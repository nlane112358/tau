//! Demonstration, not an alpha strategy: buy one ATM straddle and hedge until expiry.
use tau::{
    options::{Basket, Execution, Frame, Leg, Limits, OptionsSession},
    vol::OptionKind,
};
use tau_synthetic::{Expiry, MarketConfig, MarketPath};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let config = MarketConfig {
        steps: 31,
        expiries: vec![Expiry {
            listed_step: 0,
            expiry_step: 30,
        }],
        ..MarketConfig::default()
    };
    let mut path = MarketPath::new(config, 42, 0)?;
    let mut session = OptionsSession::new(1_000_000.0, Execution::default(), Limits::default())?;
    println!("ts_ns,nav,cash,option_value,hedge_value,settlement,risk_breach");
    let mut first = true;
    while let Some(observation) = path.next_frame()? {
        let frame: Frame = observation.into();
        let report = session.advance(frame)?;
        println!(
            "{},{},{},{},{},{},{}",
            report.ts_ns,
            report.nav,
            report.cash,
            report.option_value,
            report.hedge_value,
            report.settlement_cashflow,
            report.risk_breach
        );
        if let tau::options::Outcome::Rejected(reason) = report.outcome {
            eprintln!("order rejected: {reason}");
        }
        let current = session.frame().expect("accepted frame");
        if first {
            let call = current
                .quotes
                .iter()
                .filter(|q| q.contract.kind == OptionKind::Call)
                .min_by(|a, b| {
                    (a.contract.strike - current.spot)
                        .abs()
                        .total_cmp(&(b.contract.strike - current.spot).abs())
                })
                .expect("ATM call");
            let put = current
                .quotes
                .iter()
                .find(|q| {
                    q.contract.kind == OptionKind::Put
                        && q.contract.strike == call.contract.strike
                        && q.contract.expiry_ns == call.contract.expiry_ns
                })
                .expect("matching put");
            session.submit(Basket {
                legs: vec![
                    Leg {
                        contract_id: call.contract.id,
                        quantity: 1,
                    },
                    Leg {
                        contract_id: put.contract.id,
                        quantity: 1,
                    },
                ],
                hedge_units: 0.0,
            })?;
            first = false;
        } else {
            // Skip invalid IVs explicitly; do not silently assume zero exposure.
            match session.portfolio().exposure(current) {
                Ok(g) if g.delta.abs() > 0.01 => {
                    session.submit(Basket {
                        legs: vec![],
                        hedge_units: -g.delta,
                    })?;
                }
                Ok(_) => {}
                Err(e) => eprintln!("no hedge decision: {e}"),
            }
        }
    }
    if session.cancel_pending().is_some() {
        eprintln!("unfilled final order cancelled");
    }
    Ok(())
}
