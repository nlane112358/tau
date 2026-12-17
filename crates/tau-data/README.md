# tau-data

Provider implementations for Tau. The default build contains deterministic
synthetic markets; enable `ibkr` for supervised read-only paper-account market
subscriptions and the existing Bronze/QuestDB collector and broker observer.

```text
tau-data
  synthetic/    deterministic models, CSV export, canonical event sources
  ibkr/         optional live subscriptions, receipt-only tick capture
  source.rs     shared acquisition interface
  bin/          feature-gated IBKR host tools
```

## Shared acquisition

```rust
use tau_data::{
    DataSource, SourcePoll, SourceRecord,
    synthetic::{MarketConfig, Synthetic},
};

let mut source: Box<dyn DataSource> = Box::new(
    Synthetic::new(MarketConfig::default(), 42, 0)?
);
match source.poll_record()? {
    SourcePoll::Record(SourceRecord::Canonical(event)) => {
        println!("canonical receipt: {}", event.time.received_ns);
    }
    SourcePoll::Record(SourceRecord::IbkrTick(tick)) => {
        println!("raw IBKR receipt: {}", tick.received_ns);
    }
    SourcePoll::Idle => {} // not EOF
    SourcePoll::End => {}
}
# Ok::<(), tau::error::TauError>(())
```

For IBKR, construct `ibkr::IbkrSource::start(Arc::new(client), &watchlist,
budget).await?` with a verified paper client from `ibkr::connect`. It supports
both `poll_record` and async `recv_record`. Subscription failures fail-stop;
reconnect with a fresh source. `shutdown` returns buffered ticks for persistence.
`from_receiver` adapts an externally supervised tick channel for offline tests.

## Runtime boundary

`DataSource` is for acquisition, not execution. Synthetic, replay and other
canonical `tau::runtime::DataBackend` implementations automatically implement
`DataSource`. Pass synthetic feeds directly to the existing runtime as before.
IBKR raw observations cannot implement canonical `DataBackend` yet: they lack
verified exchange/availability timestamps, complete option metadata, coherent
quotes and reference inputs. A future normaliser must provide these before
emitting executable frames. Bronze storage and the paper-only broker observer
remain unchanged in purpose; no order routing is added.

## Build and migration

The old `tau-synthetic` and `tau-ibkr` packages are replaced by `tau-data`.
Rust imports are now `tau_data::synthetic` and `tau_data::ibkr`; Python API names
remain unchanged. `tau-data::data` re-exports canonical storage and ingestion
from `tau` (no cyclic dependency). See [synthetic markets](SYNTHETIC.md) and
[IBKR deployment](../../docs/ibkr-vps.md).

For this migration checkout, the root lockfile is a seed from the previous
workspace, not fully resolved for the new optional dependencies. Run Cargo
without `--locked` once and commit the resulting root Cargo.lock:

```sh
cargo check --workspace --all-targets --all-features
cargo fmt --all
cargo test --locked -p tau -p tau-data --features tau-data/data-json,tau/journal-json
cargo test --locked -p tau-data --all-features
cargo clippy --locked --workspace --all-targets --all-features -- -D warnings
cargo build --locked -p tau-data --release --features ibkr --bins
```

Default builds do not compile IBKR dependencies; the shared lockfile does
resolve them. The three host binaries keep their original names and are located
in the workspace `target/release` after the above build.

## Causal features

The former standalone feature crate is now `tau_data::features`. See
[feature semantics](../../docs/features.md) and [ML training](../../docs/ml.md).
