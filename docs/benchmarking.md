# Tau performance benchmarking

`tau-bench` is an offline native binary. It does not connect to Databento or
submit orders. It benchmarks existing Rust functions, not model profitability.
The numerical core and ingestion code are unchanged.

## Build and test

Use a current stable toolchain compatible with the pinned Databento SDK. Keep
the workspace lockfile committed with dependency changes, and run rustfmt before
CI.

```sh
cargo fmt --all
cargo check -p tau-bench --all-targets
cargo test -p tau-bench
cargo build --release -p tau-bench
```

## Baseline and regression

```sh
target/release/tau-bench --suite core --assets 64 --bars 128 \
  --threads 1 --samples 100 --warmup 5 \
  --revision "$(git rev-parse HEAD)" --output benchmarks/results/baseline.json

target/release/tau-bench --suite core --assets 64 --bars 128 \
  --threads 1 --samples 100 --warmup 5 \
  --baseline benchmarks/results/baseline.json --max-regression-pct 15 \
  --revision "$(git rev-parse HEAD)" --output benchmarks/results/current.json
```

Run the first command before a code change and the second after rebuilding. The
comparison exits nonzero if a workload's median sample duration is more than
15% slower (configurable), or if the workload/context differs. Reports include
raw samples, throughput, percentile timings, CPU model where available, logical
CPU count, OS, architecture, thread setting, fixture dimensions and archive hash.
The context check is a guard, not proof of identical hardware or build flags.
Record compiler version, flags, CPU frequency/power settings and machine identity
separately. Use the same machine, workload, profile and background load.

## Workloads

| Name | One timed sample | Throughput unit |
|---|---|---|
| black_scholes_1024 | 1,024 option price/Greek evaluations | contracts/s |
| ewma_volatility | all assets, full configured window | assets/s |
| signal_blender | two causal signals plus cross-sectional scoring | assets/s |
| diagonal_rebalance | full rebalance from flat weights | rebalances/s |
| shrunk_cov_rebalance | covariance estimation and optimisation | rebalances/s |
| factor_cov_rebalance | PCA factor estimation and optimisation, up to five factors | rebalances/s |
| archive_verify | manifest parsing and SHA-256 of one DBN file | compressed bytes/s |
| dbn_decode | open, decompress and decode one complete DBN file | records/s |

Fixture generation, configuration, initial archive verification, and warmups are
outside the timed samples. Allocations made by the operations themselves are
included. Core inputs are fixed synthetic data from a deterministic seed. The
archive suite uses a real immutable historical partition. The optimizer samples
include risk estimation, not isolated solver kernel time. Results are for the
specific fixture, not all possible market conditions. The DBN count includes
metadata/control records returned by the decoder, not only market ticks.

Latency is measured **per whole sample** (e.g. 1,024 contracts or a whole DBN
partition), not per tick or contract. Percentiles use nearest rank. Throughput
is total work divided by total measured time. A 100-sample p99 is only a rough
tail estimate. Use substantially more samples when investigating tails, where
feasible. Warm filesystem caches are likely; this is not a cold disk benchmark.
Never drop caches on a production ingestion server. No live-feed latency,
write durability, recovery, memory, profitability or ML performance is measured.

## Scaling and historical data

```sh
for n in 32 64 128 256; do
  for t in 1 2 4; do
    target/release/tau-bench --assets "$n" --threads "$t" --samples 20 \
      --output "benchmarks/results/core-${n}-${t}.json"
  done
done

target/release/tau-bench --suite archive \
  --partition /var/lib/tau/archive/historical/FEED_ID/2025-01-02 \
  --samples 10 --warmup 1 --threads 1 \
  --output benchmarks/results/archive.json
```

The archive directory must have a valid manifest, a matching SHA-256, completed
historical status and a nonzero DBN record count. Use an actual partition path.
`--suite all` runs both core and archive and requires `--partition`. Archive
measurements read data only, but can heavily load disk and CPU. Run on a copy,
not the production collector. Large asset counts or long windows can be costly.
Rayon's worker count is controlled by `--threads`, as is the Tokio worker count
for archive decoding; that does not guarantee that all workloads parallelise.

## Profile CPU and memory on Linux

```sh
cargo build --profile profiling -p tau-bench
/usr/bin/time -v target/profiling/tau-bench --suite core --samples 20
perf stat -d -- target/profiling/tau-bench --suite core --samples 20
perf record -g -- target/profiling/tau-bench --suite core --samples 20
perf report
```

`perf` and GNU time must be installed; some VPS providers restrict hardware
performance counters. These commands measure the entire process, including
setup and reporting. Use flamegraphs or a profiler for function-level diagnosis.

## Future workload additions

Add dedicated workloads for sustained ingestion and write/fsync throughput,
replay, streaming features, ML training and inference, full strategy simulation,
order management, risk checks, recovery and tick-to-trade latency as their
implementations become available. Measure realistic data rates and p99.9 latency
with enough independent events. Keep raw market event timing, decision timing
and broker acknowledgment timing separate. Benchmark offline first.

Hosted CI machines are noisy: do not use their results as strict timing gates.
Use a controlled runner for performance regressions.

## Validation status

`cargo check -p tau-bench --all-targets --offline` succeeds in this checkout.
Unit tests and performance measurements have not been run as part of adding the
crate; run the documented release workloads before interpreting results.
