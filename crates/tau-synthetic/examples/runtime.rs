//! Same strategy type can run on Synthetic or Replay; this is not an alpha claim.
use tau::{
    error::TauError,
    options::{Basket, Execution, Leg, Limits},
    runtime::{
        Context, Event, ExecutionEvent, Intent, OptionsRisk, Progress, Replay, Runtime,
        SimulatedBroker, Strategy,
    },
    vol::OptionKind,
};
use tau_synthetic::{Expiry, MarketConfig, Synthetic};

#[derive(Default)]
struct AtmStraddle {
    entered: bool,
}

impl Strategy for AtmStraddle {
    fn on_event(&mut self, ctx: &Context<'_>) -> Result<Vec<Intent>, TauError> {
        let Some(frame) = ctx.market.event.frame() else {
            return Ok(vec![]);
        };
        if self.entered {
            return Ok(vec![]);
        }
        let Some(call) = frame
            .quotes
            .iter()
            .filter(|q| q.contract.kind == OptionKind::Call)
            .min_by(|a, b| {
                (a.contract.strike - frame.spot)
                    .abs()
                    .total_cmp(&(b.contract.strike - frame.spot).abs())
            })
        else {
            return Ok(vec![]);
        };
        let Some(put) = frame.quotes.iter().find(|q| {
            q.contract.kind == OptionKind::Put
                && q.contract.strike == call.contract.strike
                && q.contract.expiry_ns == call.contract.expiry_ns
        }) else {
            return Ok(vec![]);
        };
        self.entered = true;
        Ok(vec![Intent::Submit(Basket {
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
        })])
    }
}

fn main() -> Result<(), TauError> {
    let config = MarketConfig {
        steps: 31,
        expiries: vec![Expiry {
            listed_step: 0,
            expiry_step: 30,
        }],
        ..MarketConfig::default()
    };
    let limits = Limits::default();
    let execution = Execution::default();
    let mut runtime = Runtime::builder()
        .data(Synthetic::new(config, 42, 0)?)
        .execution(SimulatedBroker::new(1_000_000.0, execution, limits)?)
        .risk(OptionsRisk::new(limits, execution)?)
        .strategy(AtmStraddle::default())
        .identity("straddle", None)
        .build()?;
    assert_eq!(runtime.run()?, Progress::Finished);
    let mut replay = Runtime::builder()
        .data(Replay::from_records(runtime.journal().records()))
        .execution(SimulatedBroker::new(1_000_000.0, execution, limits)?)
        .risk(OptionsRisk::new(limits, execution)?)
        .strategy(AtmStraddle::default())
        .identity("straddle", None)
        .build()?;
    assert_eq!(replay.run()?, Progress::Finished);
    assert_eq!(runtime.journal().records(), replay.journal().records());
    println!("ts_ns,nav,cash");
    for r in runtime.journal().records() {
        if let Event::Execution(ExecutionEvent::AccountMarked(report)) = &r.event {
            println!("{},{},{}", report.ts_ns, report.nav, report.cash);
        }
    }
    Ok(())
}
