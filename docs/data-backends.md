# Canonical market data backends

Tau's runtime consumes `MarketEnvelope` from any `DataBackend`. The `tau::data`
module supplies separate `IngestionBackend`, `StorageBackend` and `ChainFeed`
interfaces rather than coupling vendor decoding, persistence and strategy state.
Existing atomic `MarketSnapshot` feeds remain supported. Canonical research needs no new external
crates; `data-json` enables the existing serde/serde_json dependencies.

## Provider acquisition (`tau-data`)

`tau-data` contains the synthetic generator and optional read-only IBKR adapter.
Both implement `DataSource::poll_record`, returning `SourcePoll::Record`,
`Idle` or `End`. A record is either `SourceRecord::Canonical(MarketEnvelope)`
or `SourceRecord::IbkrTick(IbkrTick)`. The latter has receipt time only and
must not be passed directly to a strategy or simulated broker.

Synthetic sources also implement the original `DataBackend` directly; no
runtime changes or additional allocation are required. IBKR subscriptions are
supervised by `IbkrSource`; `recv_record().await` provides the same vocabulary
for an async collector. Its `shutdown` drains buffered raw ticks for Bronze.
The `ibkr` feature enables broker, Tokio and Arrow/Parquet dependencies; default
research builds do not compile these dependencies. Cargo still resolves them in
the workspace lockfile. See [the crate README](../crates/tau-data/README.md)
and [IBKR deployment](ibkr-vps.md).

## Synthetic event streams

`SyntheticEvents` emits definitions, reference observations, quotes, settlements
and explicit frame boundaries. Applications can pass it to `ingest_batch` and
reconstruct chains from stored records in receipt order. No paid data or Python
dependency is required.

## Ingestion and replay

```rust,ignore
use tau::data::{ChainFeed, ChainPolicy, DataQuery, JsonlStorage, StorageBackend};
let store = JsonlStorage::open("market.jsonl")?;
let feed = ChainFeed::new(store.scan(&DataQuery::all())?, ChainPolicy {
    max_quote_age_ns: 60_000_000_000,
    max_reference_age_ns: 60_000_000_000,
})?;
// Pass feed to Runtime::builder().data(feed).
```

An already assembled snapshot archive should be scanned directly, without
`ChainFeed`. A `ChainFeed` consumes raw incremental records, passes them through
and replaces each `ChainBoundary` with a `ChainSnapshot`. Strategies should use
`ctx.market.event.frame()` to accept either snapshot form. `ctx.frame` is the
last frame, not necessarily the current event. The runtime permits new orders
only on a current executable frame.

### Normalised CSV

The `CsvIngestion` adapter accepts a strict headerless, unquoted numeric format.
All records begin `sequence,exchange_ns,available_ns,received_ns,kind`. Suffixes:

| kind | remaining columns |
|---|---|
| definition | id,strike,expiry_ns,C-or-P,multiplier |
| quote | id,strike,expiry_ns,C-or-P,multiplier,bid,ask,bid_size,ask_size |
| settlement | id,strike,expiry_ns,C-or-P,multiplier,payoff |
| reference | spot,rate,dividend_yield |
| trade | id,price,quantity |
| boundary | none |
| timer | none |

All times are signed UTC nanoseconds. Prices are in index points, rates and
volatilities are decimals, sizes are integer contracts. Example toy timestamps:

```csv
1,0,0,0,definition,1,100,100,C,100
2,1,1,1,reference,100,0,0
3,1,1,1,quote,1,100,100,C,100,2,2.1,10,10
4,1,1,1,boundary
5,2,2,2,quote,1,100,100,C,100,3,3.1,10,10
6,2,2,2,boundary
```

```sh
cargo run --release --locked -p tau --features data-json \
    --example ingest_options -- input.csv market.jsonl
```

This is a canonical *interchange* format, not Databento's native CSV or DBN.
A vendor-specific normaliser must supply stable instrument IDs, contract
multipliers, exact expiry times, quote sizes, reference prices and timestamp
semantics. Never equate bar start time with availability of a completed bar.

## Storage semantics

- `MemoryStorage`: useful for tests and small experiments, batch validation
  before append, independent readers (copies matching records).
- `JsonlStorage`: versioned JSON Lines file, append-only writer, create-new or
  read-only open. Scan streams one record at a time over the byte prefix captured
  when it opens. Float roundtrip uses the existing serde_json setting. Query
  bounds are half-open **receipt time**, not exchange time. The reader validates
  even skipped records. There is no index; scanning is linear.
- `ingest_batch` bounds the number of events per batch and preserves Idle vs End.
  Flush syncs disk storage. Batch validation/encoding happens before writing;
  I/O failures can still leave a partial tail. Abort and restart into a fresh
  archive if ingestion fails. No implicit resume, concurrent writers or crash
  atomicity. Readers reject malformed or unterminated records; they cannot detect
  loss of a complete suffix without an external manifest/checksum.
- Time-window scans do not inject definitions, quotes or prior state. Scan from
  the beginning when building incremental state; a later research window needs
  an explicit warm-up phase. One underlying per store/session.

## Causality and execution

Sequence must strictly increase and receipt time never decrease. Each event has
exchange <= available <= received time. No sorting by exchange time. Older
quotes/reference observations never replace newer ones; equal exchange times use
receipt order. A boundary cannot precede any reference/quote/definition already
observed. Chain output is ordered by contract ID; stale quotes and expired
contracts are excluded. Age is measured against boundary receipt time. A stale
reference or unknown/changed contract fails closed. A held option with no current
mark or settlement also fails closed in the existing `OptionsSession`.

A reconstructed frame carries the original quote and spot exchange timestamps.
The simulated broker rejects a basket at its first eligible boundary if any
requested option quote (or a requested spot hedge) was observed on exchange at
or before the order decision time. This conservative rule prevents old quotes
from becoming fills merely because a new snapshot was emitted. Atomic snapshot
feeds are responsible for guaranteeing their observations are truly simultaneous.
Both kinds of frames preserve the existing all-or-none basket execution policy.

Settlement is currently restricted to the contract's exact expiry boundary:
normalisers must deliver the official payoff before emitting that boundary,
using real availability/receipt times. Late standalone settlement after that
boundary, or a payoff carried past expiry, fails closed. No fabricated payoff.
The existing options session is not a general exchange calendar or futures
margin model. Delayed official settlement with intervening marks, corporate
actions, quote deletion events, multi-underlying sessions, exchange order-book
reconstruction and quote-size depletion across different baskets are future work.

## Extension points

Raw DBN, Parquet/Arrow and Databento OPRA adapters remain separate follow-up
implementations. This patch establishes the contract and a working design for
local canonical storage, not a canonical vendor normaliser. Raw IBKR connectivity is available separately via the `ibkr` feature. JSONL is deliberately simple
for debugging and limited experiments; benchmark Parquet before large-scale data
collection. The shared data interface does not depend on Burn or Python.

## Verification

```sh
cargo fmt --all
cargo test --locked -p tau -p tau-data --all-features
cargo clippy --workspace --all-targets --all-features -- -D warnings
```

Tests cover atomic batch validation, receipt-time filtering, older quote updates,
future boundaries, stale references/quotes, settlement handling, malformed CSV,
stale-fill rejection, deterministic runtime replay, JSONL roundtrip/truncated
tail and synthetic atomic/incremental equivalence. Rust compilation and tests
must be run in a Rust-enabled environment; patch-generation checks are not a
substitute for them.
