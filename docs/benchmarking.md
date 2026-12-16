# Tau performance benchmarking

`tau-bench` is an offline native binary. It does not make network requests or
submit orders. It benchmarks existing Rust functions, not model profitability.

## Build and test

Use a current stable Rust toolchain. Keep the workspace lockfile committed with
dependency changes, and run rustfmt before CI.

```sh
cargo fmt --all
cargo check -p tau-bench --all-targets
cargo test -p tau-bench
cargo build --release -p tau-bench
```

## Results table

The Markdown tables in [`benchmarks/results/README.md`](../benchmarks/results/README.md)
are generated from the JSON reports in that directory. Regenerate them after
adding or updating a report:

```sh
python3 benchmarks/render_results.py
```

## Baseline and regression

```sh
target/release/tau-bench --assets 64 --bars 128 \
  --threads 1 --samples 100 --warmup 5 \
  --revision "$(git rev-parse HEAD)" --output benchmarks/results/baseline.json

target/release/tau-bench --assets 64 --bars 128 \
  --threads 1 --samples 100 --warmup 5 \
  --baseline benchmarks/results/baseline.json --max-regression-pct 15 \
  --revision "$(git rev-parse HEAD)" --output benchmarks/results/current.json
```

Run the first command before a code change and the second after rebuilding. The
comparison exits nonzero if a workload's median sample duration is more than
15% slower (configurable), or if the workload/context differs. Reports include
raw samples, throughput, percentile timings, CPU model where available, logical
CPU count, OS, architecture, thread setting and fixture dimensions.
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

Fixture generation, configuration, and warmups are outside the timed samples.
Allocations made by the operations themselves are included. Inputs are fixed
synthetic data from a deterministic seed. Optimizer samples include risk
estimation, not isolated solver kernel time. Results are for the specific
fixture, not all possible market conditions.

Latency is measured **per whole sample** (e.g. 1,024 contracts), not per
contract. Percentiles use nearest rank. Throughput is total work divided by total
measured time. A 100-sample p99 is only a rough tail estimate. Use substantially
more samples when investigating tails, where feasible. No full strategy
simulation, order execution, memory, profitability or ML performance is measured.

## Scaling core workloads

```sh
for n in 32 64 128 256; do
  for t in 1 2 4; do
    target/release/tau-bench --assets "$n" --threads "$t" --samples 20 \
      --output "benchmarks/results/core-${n}-${t}.json"
  done
done
```

Large asset counts or long windows can be costly. Rayon's worker count is
controlled by `--threads`; some workloads remain serial.

## Profile CPU and memory on Linux

```sh
cargo build --profile profiling -p tau-bench
/usr/bin/time -v target/profiling/tau-bench --samples 20
perf stat -d -- target/profiling/tau-bench --samples 20
perf record -g -- target/profiling/tau-bench --samples 20
perf report
```

`perf` and GNU time must be installed; some VPS providers restrict hardware
performance counters. These commands measure the entire process, including
setup and reporting. Use flamegraphs or a profiler for function-level diagnosis.

## Future workload additions

Add dedicated workloads for streaming features, ML training and inference, full
strategy simulation, order management, risk checks, and recovery as those
implementations become available.

Hosted CI machines are noisy: do not use their results as strict timing gates.
Use a controlled runner for performance regressions.
