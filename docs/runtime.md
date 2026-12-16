# Generic event-driven options runtime

`tau::runtime` composes a data source, execution backend, risk backend, strategy
and optional journal. Existing `tau::engine` and `tau::options::OptionsSession`
remain usable. This is an incremental options-first runtime, not a replacement
of the entire workspace or a live brokerage implementation.

## Run the example

```sh
cargo test --locked -p tau -p tau-synthetic
cargo test --locked -p tau --features journal-json --test runtime
cargo run --release --locked -p tau-synthetic --example runtime > runtime_nav.csv
```

The example buys an ATM straddle in a synthetic market, then reconstructs the
same run from recorded market inputs using a fresh strategy, risk gate and
simulated broker. It asserts that the event journals match exactly. It is a
simulation demonstration, not a profitable strategy claim.

```rust,ignore
let mut runtime = Runtime::builder()
    .data(Synthetic::new(config, 42, 0)?)
    .execution(SimulatedBroker::new(cash, fees, limits)?)
    .risk(OptionsRisk::new(limits, fees)?)
    .strategy(MyStrategy::new())
    .identity("experiment-001", Some("model-artifact-sha256".into()))
    .build()?;
let progress = runtime.run()?;
```

`run` returns `Finished` at EOF or `Idle` if a nonblocking source has no event.
A host can call `step` after readiness or schedule a timer. There is no hidden
thread, wall-clock access or busy loop. Use a fresh runtime per research path.

## Interfaces and dependencies

- `DataBackend::poll` emits `MarketEnvelope` values, `Idle`, or `End`.
- `ExecutionBackend` owns authoritative account state and returns typed updates.
- `RiskBackend::check` independently approves or rejects each submitted basket.
- `Strategy::on_event` receives an immutable context and returns order/cancel intents.
- `Journal::append` receives every accepted input, decision and reported outcome.

All are small object-safe traits. Concrete types are statically dispatched;
`Box<dyn DataBackend>` (and corresponding boxed execution, risk, strategy and
journal traits) allows configuration-time selection. No Python or ML dependency
is introduced in the runtime. The optional `journal-json` Cargo feature uses
serde/serde_json for persistence. A trained model can be held by a strategy,
with no dependency from the runtime to the eventual Burn crate.

## Clock and execution semantics

All timestamps are UTC nanoseconds; `exchange_ns <= available_ns <= received_ns`.
The feed must supply honest availability and receipt timestamps and a strictly
increasing merged sequence. Receipt time is nondecreasing. Exchange time may be
out of order for informational events, but executable snapshots have strictly
increasing exchange timestamps. Snapshot `Frame.ts_ns` equals exchange time.
The decision clock is receipt time, not exchange time. The simulator does not
use a later-arriving stale quote as a fill: an eligible snapshot must have
exchange time strictly greater than the order's decision time.

For each accepted input:

1. Append the input to the journal.
2. Update execution/account state, including earlier orders and settlement.
3. Append resulting execution reports, then invoke the strategy.
4. Risk-check each intent against current state; append the approved request
   before handing it to the execution backend.
5. Append the backend's acceptance/rejection. A subsequent snapshot may fill it.

The initial options adapter only executes against full snapshots. Standalone
instrument definitions, quotes, trades, model predictions, settlements and
clock events are delivered to the strategy and journal as observations; they do
not independently change its executable book. The data adapter must construct
complete frames from point-in-time data. Settlement occurs through the existing
frame lifecycle (including its requirement for exact expiry timestamps).
Orders can only be submitted on snapshots. Cancellation is permitted on any
accepted event. The strategy sees execution updates produced before its current
callback; immediate command responses are journaled and reflected in the
account, but do not trigger a recursive strategy callback.

The simulated broker permits one pending atomic basket. It reuses existing
`OptionsSession` accounting, checks actual quote liquidity and limits on fill,
and cancels outstanding requests at end-of-feed. `OptionsRisk` estimates cash,
short/gross contracts and hedge notional using current quotes. These are
research limits, not exchange margin, and no liquidation or live routing is
implemented. Delayed snapshot marks and expiry values still require a correctly
constructed feed; the adapter cannot discover inaccurate source timestamps.

## Persistent journals and replay

With `tau/journal-json` enabled, add `.journal(FileJournal::create(path)?)` to the
builder. The file is opened with create-new semantics and flushed after each
JSON Lines record. `FileJournal::sync` additionally requests filesystem sync.
Use `runtime.into_journal()` to retrieve the writer after completion.

```rust,ignore
let records = tau::runtime::read_records("session.jsonl")?;
// Check that the journal has a final Event::Ended and that the saved
// strategy/model, initial state, versions and configuration match.
let replay = tau::runtime::Replay::from_records(&records);
```

`Replay` consumes only market inputs, never previously generated fills/orders.
Deterministic simulation with identical fresh state/configuration can be
compared record-for-record. The run identity and initial account are recorded;
store strategy configuration, actual model artifacts/hashes and software version
alongside the journal. No automatic restore of arbitrary live account state or
strategy checkpoints is provided. `MemoryJournal` and `Replay` hold data in RAM;
implement a streaming feed for large histories.

Errors poison the runtime to avoid retrying uncertain side effects. Journal
writes and broker side effects are not crash-atomic; a production broker adapter
needs durable IDs, reconciliation, asynchronous report delivery, recovery and
independent market/broker freshness checks. Live execution is not supplied by
this patch. A live host can merge timer/market events and poll its adapter inside
`on_market`, but broker callbacks and partial-fill accounting need a dedicated
implementation before real orders are enabled. Neither data validation nor this
journal alone guarantees that a user-supplied strategy is causal or deterministic.

## Validation

Tests cover deterministic replay, no same-frame fill, delayed snapshots, invalid
causal timestamps and feed sequence, risk rejection, execution-time repricing,
cancellation, idle vs EOF, journal failure and optional JSON roundtrip. The patch
was checked against the archive baseline with Git. Rust compilation, rustfmt,
Clippy and tests must be run on a machine with the Rust toolchain.
