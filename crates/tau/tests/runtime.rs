use tau::{
    error::TauError,
    options::{Basket, Contract, Execution, Frame, Leg, Limits, Quote},
    runtime::*,
    vol::OptionKind,
};

fn frame(ts: i64, price: f64) -> Frame {
    Frame {
        ts_ns: ts,
        spot: 100.0,
        rate: 0.0,
        dividend_yield: 0.0,
        quotes: vec![Quote {
            contract: Contract {
                id: 1,
                strike: 100.0,
                expiry_ns: 100,
                kind: OptionKind::Call,
                multiplier: 100,
            },
            bid: price - 0.1,
            ask: price + 0.1,
            bid_size: 20,
            ask_size: 20,
        }],
        settlements: vec![],
    }
}
fn snapshot(sequence: u64, ts: i64, price: f64) -> MarketEnvelope {
    MarketEnvelope::snapshot(sequence, frame(ts, price))
}

struct BuyOnce {
    quantity: i32,
    done: bool,
    cancel: bool,
}
impl Strategy for BuyOnce {
    fn on_event(&mut self, ctx: &Context<'_>) -> Result<Vec<Intent>, TauError> {
        if !self.done && matches!(&ctx.market.event, MarketEvent::MarketSnapshot(_)) {
            self.done = true;
            return Ok(vec![Intent::Submit(Basket {
                legs: vec![Leg {
                    contract_id: 1,
                    quantity: self.quantity,
                }],
                hedge_units: 0.0,
            })]);
        }
        if self.cancel && !ctx.account.pending.is_empty() {
            return Ok(vec![Intent::Cancel(ctx.account.pending[0])]);
        }
        Ok(vec![])
    }
}

fn runtime<D: DataBackend>(
    data: D,
    quantity: i32,
    cancel: bool,
) -> Runtime<D, SimulatedBroker, OptionsRisk, BuyOnce> {
    let limits = Limits::default();
    let execution = Execution::default();
    Runtime::builder()
        .data(data)
        .execution(SimulatedBroker::new(10_000.0, execution, limits).unwrap())
        .risk(OptionsRisk::new(limits, execution).unwrap())
        .strategy(BuyOnce {
            quantity,
            done: false,
            cancel,
        })
        .build()
        .unwrap()
}

#[test]
fn no_same_frame_fill_and_deterministic_replay() {
    let mut r = runtime(
        Replay::new(vec![snapshot(1, 1, 2.0), snapshot(2, 2, 3.0)]),
        1,
        false,
    );
    assert_eq!(r.step().unwrap(), Progress::Advanced);
    assert!(r.account().positions.is_empty());
    assert_eq!(r.account().pending, vec![1]);
    assert_eq!(r.run().unwrap(), Progress::Finished);
    assert_eq!(r.account().positions[&1], 1);
    assert!((r.account().cash - 9689.0).abs() < 1e-8);
    let records = r.journal().records();
    let mut replay = runtime(Replay::from_records(records), 1, false);
    replay.run().unwrap();
    assert_eq!(records, replay.journal().records());
}

#[test]
fn delayed_quotes_cannot_fill_orders_from_the_future() {
    let mut first = snapshot(1, 1, 2.0);
    first.time.received_ns = 5;
    let mut delayed = snapshot(2, 4, 3.0);
    delayed.time.received_ns = 6;
    let mut r = runtime(
        Replay::new(vec![first, delayed, snapshot(3, 7, 4.0)]),
        1,
        false,
    );
    r.step().unwrap();
    r.step().unwrap();
    assert!(r.account().positions.is_empty());
    assert_eq!(r.account().pending, vec![1]);
    r.run().unwrap();
    assert!((r.account().cash - 9589.0).abs() < 1e-8);
}

#[test]
fn rejects_future_available_data_and_poisoned_runtime_stops() {
    let mut e = snapshot(1, 1, 2.0);
    e.time.available_ns = 2;
    let mut r = runtime(Replay::new(vec![e, snapshot(2, 3, 2.0)]), 1, false);
    assert!(r.step().is_err());
    assert!(r.step().is_err());
    assert!(r.account().pending.is_empty());
    assert!(
        r.journal()
            .records()
            .iter()
            .any(|r| matches!(&r.event, Event::Failed(_)))
    );
}

#[test]
fn out_of_order_sequence_is_rejected() {
    let mut r = runtime(
        Replay::new(vec![snapshot(2, 1, 2.0), snapshot(1, 2, 2.0)]),
        1,
        false,
    );
    assert!(r.step().is_ok());
    assert!(r.step().is_err());
    assert!(r.account().positions.is_empty());
}

#[test]
fn risk_denial_is_journaled_without_submitting() {
    let mut r = runtime(
        Replay::new(vec![snapshot(1, 1, 2.0), snapshot(2, 2, 2.0)]),
        -1,
        false,
    );
    r.run().unwrap();
    assert!(r.account().positions.is_empty());
    assert!(
        r.journal()
            .records()
            .iter()
            .any(|r| matches!(&r.event, Event::RiskRejected { .. }))
    );
    assert!(
        !r.journal()
            .records()
            .iter()
            .any(|r| matches!(&r.event, Event::OrderSubmitted(_)))
    );
}

#[test]
fn timer_can_cancel_before_next_quote() {
    let timer = MarketEnvelope {
        sequence: 2,
        time: EventTime::simultaneous(2),
        event: MarketEvent::Timer,
    };
    let mut r = runtime(
        Replay::new(vec![snapshot(1, 1, 2.0), timer, snapshot(3, 3, 2.0)]),
        1,
        true,
    );
    r.run().unwrap();
    assert!(r.account().positions.is_empty());
    assert!(r.journal().records().iter().any(|r| matches!(
        &r.event,
        Event::Execution(ExecutionEvent::OrderCancelled(1))
    )));
}

#[test]
fn end_cancels_pending_and_is_idempotent() {
    let mut r = runtime(Replay::new(vec![snapshot(1, 1, 2.0)]), 1, false);
    r.run().unwrap();
    let n = r.journal().records().len();
    assert!(r.account().pending.is_empty());
    assert!(r.account().positions.is_empty());
    assert_eq!(r.step().unwrap(), Progress::Finished);
    assert_eq!(n, r.journal().records().len());
}

struct IdleThenReplay {
    idle: bool,
    replay: Replay,
}
impl DataBackend for IdleThenReplay {
    fn poll(&mut self) -> Result<DataPoll, TauError> {
        if self.idle {
            self.idle = false;
            Ok(DataPoll::Idle)
        } else {
            self.replay.poll()
        }
    }
}
#[test]
fn idle_is_not_end_and_boxed_feed_works() {
    let feed: Box<dyn DataBackend> = Box::new(IdleThenReplay {
        idle: true,
        replay: Replay::new(vec![snapshot(1, 1, 2.0)]),
    });
    let mut r = runtime(feed, 1, false);
    assert_eq!(r.run().unwrap(), Progress::Idle);
    assert_eq!(r.run().unwrap(), Progress::Finished);
    assert!(
        r.journal()
            .records()
            .iter()
            .any(|r| matches!(&r.event, Event::MarketReceived(_)))
    );
}

#[test]
fn next_frame_risk_is_rechecked_at_fill_price() {
    let mut r = runtime(
        Replay::new(vec![snapshot(1, 1, 2.0), snapshot(2, 2, 200.0)]),
        1,
        false,
    );
    r.run().unwrap();
    assert!(r.account().positions.is_empty());
    assert!(r.journal().records().iter().any(|r| matches!(
        &r.event,
        Event::Execution(ExecutionEvent::OrderRejected { .. })
    )));
}

#[cfg(feature = "journal-json")]
#[test]
fn json_journal_roundtrip() {
    let path =
        std::env::temp_dir().join(format!("tau-runtime-{}-journal.jsonl", std::process::id()));
    let mut r = runtime(
        Replay::new(vec![snapshot(1, 1, 2.0), snapshot(2, 2, 3.0)]),
        1,
        false,
    );
    r.run().unwrap();
    let mut sink = FileJournal::create(&path).unwrap();
    for record in r.journal().records() {
        sink.append(record.clone()).unwrap();
    }
    sink.sync().unwrap();
    drop(sink);
    assert_eq!(read_records(&path).unwrap(), r.journal().records());
    std::fs::remove_file(path).unwrap();
}

struct FailBeforeSubmit;
impl Journal for FailBeforeSubmit {
    fn append(&mut self, record: Record) -> Result<(), TauError> {
        if matches!(record.event, Event::OrderSubmitted(_)) {
            return Err(TauError::FeedError("journal unavailable".into()));
        }
        Ok(())
    }
}
#[test]
fn journal_failure_before_submission_stops_order() {
    let limits = Limits::default();
    let execution = Execution::default();
    let mut r = Runtime::builder()
        .data(Replay::new(vec![snapshot(1, 1, 2.0), snapshot(2, 2, 3.0)]))
        .execution(SimulatedBroker::new(10_000.0, execution, limits).unwrap())
        .risk(OptionsRisk::new(limits, execution).unwrap())
        .strategy(BuyOnce {
            quantity: 1,
            done: false,
            cancel: false,
        })
        .journal(FailBeforeSubmit)
        .build()
        .unwrap();
    assert!(r.run().is_err());
    assert!(r.account().pending.is_empty());
    assert!(r.account().positions.is_empty());
}
