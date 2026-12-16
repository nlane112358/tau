use tau::{
    data::*,
    error::TauError,
    options::{Basket, Contract, Execution, Leg, Limits, Quote, Settlement},
    runtime::*,
    vol::OptionKind,
};

fn contract() -> Contract {
    Contract {
        id: 1,
        strike: 100.0,
        expiry_ns: 100,
        kind: OptionKind::Call,
        multiplier: 100,
    }
}
fn envelope(
    sequence: u64,
    exchange_ns: i64,
    received_ns: i64,
    event: MarketEvent,
) -> MarketEnvelope {
    MarketEnvelope {
        sequence,
        time: EventTime {
            exchange_ns,
            available_ns: exchange_ns,
            received_ns,
        },
        event,
    }
}
fn reference() -> MarketEvent {
    MarketEvent::Reference {
        spot: 100.0,
        rate: 0.0,
        dividend_yield: 0.0,
    }
}
fn quote(bid: f64) -> MarketEvent {
    MarketEvent::Quote(Quote {
        contract: contract(),
        bid,
        ask: bid + 0.1,
        bid_size: 10,
        ask_size: 10,
    })
}
fn policy(age: i64) -> ChainPolicy {
    ChainPolicy {
        max_quote_age_ns: age,
        max_reference_age_ns: 200,
    }
}
fn initial() -> Vec<MarketEnvelope> {
    vec![
        envelope(1, 0, 0, MarketEvent::InstrumentDefined(contract())),
        envelope(2, 1, 1, reference()),
        envelope(3, 1, 1, quote(2.0)),
        envelope(4, 1, 1, MarketEvent::ChainBoundary),
    ]
}
fn collect(mut feed: impl DataBackend) -> Vec<MarketEnvelope> {
    let mut result = vec![];
    loop {
        match feed.poll().unwrap() {
            DataPoll::Event(e) => result.push(e),
            DataPoll::End => return result,
            DataPoll::Idle => panic!("unexpected idle"),
        }
    }
}

#[test]
fn memory_batch_validation_is_atomic_and_query_is_half_open() {
    let mut store = MemoryStorage::new();
    let input = initial();
    store.append(&input[..2]).unwrap();
    assert!(store.append(&[input[2].clone(), input[1].clone()]).is_err());
    assert_eq!(store.len(), 2);
    store.append(&input[2..]).unwrap();
    assert_eq!(
        collect(
            store
                .scan(&DataQuery::received_between(1, 2).unwrap())
                .unwrap()
        ),
        input[1..]
    );
    assert!(
        collect(
            store
                .scan(&DataQuery::received_between(2, 3).unwrap())
                .unwrap()
        )
        .is_empty()
    );
}

#[test]
fn incremental_chain_orders_by_receipt_and_does_not_roll_back() {
    let mut input = initial();
    input.extend([
        envelope(5, 3, 3, quote(4.0)),
        envelope(6, 2, 4, quote(3.0)),
        envelope(7, 4, 4, MarketEvent::ChainBoundary),
    ]);
    let output = collect(ChainFeed::new(Replay::new(input), policy(10)).unwrap());
    let MarketEvent::ChainSnapshot { frame, provenance } = &output[6].event else {
        panic!()
    };
    assert_eq!(frame.quotes[0].bid, 4.0);
    assert_eq!(provenance.quote_exchange_ns[&1], 3);
    assert_eq!(output[6].sequence, 7);
    assert_eq!(output[3].event.frame().unwrap().quotes[0].bid, 2.0);
}

#[test]
fn stale_quotes_are_removed_and_expiry_settlement_is_one_shot() {
    let mut input = initial();
    input.extend([
        envelope(5, 10, 10, MarketEvent::ChainBoundary),
        envelope(
            6,
            100,
            100,
            MarketEvent::Settlement(Settlement {
                contract: contract(),
                payoff: 5.0,
            }),
        ),
        envelope(7, 100, 100, MarketEvent::ChainBoundary),
        envelope(8, 101, 101, MarketEvent::ChainBoundary),
    ]);
    let output = collect(ChainFeed::new(Replay::new(input), policy(5)).unwrap());
    assert!(output[4].event.frame().unwrap().quotes.is_empty());
    assert_eq!(output[6].event.frame().unwrap().settlements.len(), 1);
    assert!(output[7].event.frame().unwrap().settlements.is_empty());
}

#[test]
fn future_boundary_or_invalid_quote_poison_chain() {
    let mut state = OptionsMarketState::new(policy(10)).unwrap();
    for e in initial() {
        state.apply(&e).unwrap();
    }
    state.apply(&envelope(5, 5, 5, quote(3.0))).unwrap();
    assert!(
        state
            .apply(&envelope(6, 4, 6, MarketEvent::ChainBoundary))
            .is_err()
    );
    assert!(
        state
            .apply(&envelope(7, 7, 7, MarketEvent::ChainBoundary))
            .is_err()
    );
    let mut state = OptionsMarketState::new(policy(10)).unwrap();
    assert!(state.apply(&envelope(1, 1, 1, quote(2.0))).is_err());
    let mut store = MemoryStorage::new();
    assert!(store.append(&[envelope(1, 1, 1, quote(f64::NAN))]).is_err());
}

#[test]
fn stale_reference_and_unconsumed_settlement_fail_closed() {
    let mut state = OptionsMarketState::new(ChainPolicy {
        max_quote_age_ns: 10,
        max_reference_age_ns: 1,
    })
    .unwrap();
    for e in initial() {
        state.apply(&e).unwrap();
    }
    assert!(
        state
            .apply(&envelope(5, 4, 4, MarketEvent::ChainBoundary))
            .is_err()
    );
    let mut input = initial();
    input.push(envelope(
        5,
        100,
        100,
        MarketEvent::Settlement(Settlement {
            contract: contract(),
            payoff: 1.0,
        }),
    ));
    let mut feed = ChainFeed::new(Replay::new(input), policy(5)).unwrap();
    for _ in 0..5 {
        assert!(matches!(feed.poll().unwrap(), DataPoll::Event(_)));
    }
    assert!(feed.poll().is_err());
}

#[test]
fn csv_ingestion_and_bounded_transfer() {
    let lines = [
        "1,0,0,0,definition,1,100,100,C,100",
        "2,1,1,1,reference,100,0,0",
        "3,1,1,1,quote,1,100,100,C,100,2,2.1,10,10",
        "4,1,1,1,boundary",
    ];
    let mut source = DecodeFeed::new(
        lines.into_iter().map(|line| Ok(line.to_owned())),
        CsvIngestion,
    );
    let mut store = MemoryStorage::new();
    assert_eq!(
        ingest_batch(&mut source, &mut store, 3).unwrap(),
        IngestProgress::Batch(3)
    );
    assert_eq!(
        ingest_batch(&mut source, &mut store, 3).unwrap(),
        IngestProgress::End(1)
    );
    assert_eq!(collect(store.scan(&DataQuery::all()).unwrap()), initial());
    let mut source = DecodeFeed::new(
        [Ok("1,0,0,0,timer".into()), Ok("bad".into())].into_iter(),
        CsvIngestion,
    );
    assert!(matches!(source.poll().unwrap(), DataPoll::Event(_)));
    assert!(source.poll().is_err());
    assert!(source.poll().is_err());
}

struct BuyOnce(bool);
impl Strategy for BuyOnce {
    fn on_event(&mut self, ctx: &Context<'_>) -> Result<Vec<Intent>, TauError> {
        if self.0 || ctx.market.event.frame().is_none() {
            return Ok(vec![]);
        }
        self.0 = true;
        Ok(vec![Intent::Submit(Basket {
            legs: vec![Leg {
                contract_id: 1,
                quantity: 1,
            }],
            hedge_units: 0.0,
        })])
    }
}
fn runtime<D: DataBackend>(data: D) -> Runtime<D, SimulatedBroker, OptionsRisk, BuyOnce> {
    let execution = Execution::default();
    let limits = Limits::default();
    Runtime::builder()
        .data(data)
        .execution(SimulatedBroker::new(10_000.0, execution, limits).unwrap())
        .risk(OptionsRisk::new(limits, execution).unwrap())
        .strategy(BuyOnce(false))
        .build()
        .unwrap()
}

#[test]
fn later_boundary_does_not_make_old_quote_executable() {
    let mut input = initial();
    input.push(envelope(5, 2, 2, MarketEvent::ChainBoundary));
    let mut r = runtime(ChainFeed::new(Replay::new(input), policy(10)).unwrap());
    assert_eq!(r.run().unwrap(), Progress::Finished);
    assert!(r.account().positions.is_empty());
    assert!(r.journal().records().iter().any(|r| matches!(
        &r.event,
        Event::Execution(ExecutionEvent::OrderRejected { .. })
    )));
}

#[test]
fn refreshed_quote_fills_and_storage_replay_reproduces_journal() {
    let mut input = initial();
    input.extend([
        envelope(5, 2, 2, quote(3.0)),
        envelope(6, 2, 2, MarketEvent::ChainBoundary),
    ]);
    let mut r = runtime(ChainFeed::new(Replay::new(input.clone()), policy(10)).unwrap());
    r.run().unwrap();
    assert_eq!(r.account().positions[&1], 1);
    let mut store = MemoryStorage::new();
    store.append(&input).unwrap();
    let mut replay =
        runtime(ChainFeed::new(store.scan(&DataQuery::all()).unwrap(), policy(10)).unwrap());
    replay.run().unwrap();
    assert_eq!(r.journal().records(), replay.journal().records());
    let mut replay = runtime(Replay::from_records(r.journal().records()));
    replay.run().unwrap();
    assert_eq!(r.journal().records(), replay.journal().records());
}

#[cfg(feature = "data-json")]
#[test]
fn jsonl_streaming_roundtrip_and_truncated_tail() {
    use std::io::Write;
    let path = std::env::temp_dir().join(format!("tau-data-{}.jsonl", std::process::id()));
    let mut store = JsonlStorage::create(&path).unwrap();
    let input = initial();
    store.append(&input[..2]).unwrap();
    let reader = store.scan(&DataQuery::all()).unwrap();
    store.append(&input[2..]).unwrap();
    store.flush().unwrap();
    assert_eq!(collect(reader), input[..2]);
    assert_eq!(collect(store.scan(&DataQuery::all()).unwrap()), input);
    assert!(JsonlStorage::create(&path).is_err());
    drop(store);
    let mut store = JsonlStorage::open(&path).unwrap();
    assert!(store.append(&input).is_err());
    assert_eq!(
        collect(
            store
                .scan(&DataQuery::received_between(1, 2).unwrap())
                .unwrap()
        ),
        input[1..]
    );
    std::fs::OpenOptions::new()
        .append(true)
        .open(&path)
        .unwrap()
        .write_all(b"{broken")
        .unwrap();
    let mut reader = store.scan(&DataQuery::all()).unwrap();
    for _ in 0..input.len() {
        assert!(matches!(reader.poll().unwrap(), DataPoll::Event(_)));
    }
    assert!(reader.poll().is_err());
    assert!(reader.poll().is_err());
    std::fs::remove_file(path).unwrap();
}
