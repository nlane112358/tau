use anyhow::{Context, Result, ensure};
use clap::{Parser, ValueEnum};
use dbn::decode::AsyncDbnDecoder;
use serde::{Deserialize, Serialize};
use std::{
    fs::{self, File},
    hint::black_box,
    path::{Path, PathBuf},
    time::{Instant, SystemTime, UNIX_EPOCH},
};
use tau::{
    prelude::*,
    vol::{OptionKind, black_scholes},
};

#[derive(Clone, Copy, Debug, ValueEnum)]
enum Suite {
    Core,
    Archive,
    All,
}

#[derive(Parser)]
#[command(about = "Offline Tau performance benchmarks (no API calls)")]
struct Args {
    #[arg(long, value_enum, default_value = "core")]
    suite: Suite,
    #[arg(long, default_value_t = 64)]
    assets: usize,
    #[arg(long, default_value_t = 128)]
    bars: usize,
    #[arg(long, default_value_t = 100)]
    samples: usize,
    #[arg(long, default_value_t = 5)]
    warmup: usize,
    #[arg(long, default_value_t = 1)]
    threads: usize,
    /// Published historical partition directory (contains manifest.json).
    #[arg(long)]
    partition: Option<PathBuf>,
    #[arg(long)]
    output: Option<PathBuf>,
    /// Previous JSON report from identical hardware and workload.
    #[arg(long)]
    baseline: Option<PathBuf>,
    #[arg(long, default_value_t = 15.0)]
    max_regression_pct: f64,
    /// Optional source revision label, e.g. a Git commit.
    #[arg(long)]
    revision: Option<String>,
}

#[derive(Debug, Serialize, Deserialize, PartialEq)]
struct ContextInfo {
    os: String,
    arch: String,
    logical_cpus: usize,
    cpu_model: Option<String>,
    threads: usize,
    debug_assertions: bool,
    samples: usize,
    warmup: usize,
    assets: usize,
    bars: usize,
    archive_sha256: Option<String>,
}

#[derive(Debug, Serialize, Deserialize)]
struct Measurement {
    name: String,
    unit: String,
    units_per_sample: u64,
    samples: usize,
    min_ms: f64,
    median_ms: f64,
    p95_ms: f64,
    p99_ms: f64,
    max_ms: f64,
    throughput_per_sec: f64,
    sample_ms: Vec<f64>,
}

#[derive(Debug, Serialize, Deserialize)]
struct Report {
    version: u32,
    unix_seconds: u64,
    revision: Option<String>,
    context: ContextInfo,
    measurements: Vec<Measurement>,
}

fn percentile(sorted: &[f64], p: f64) -> f64 {
    let rank = (p * sorted.len() as f64).ceil() as usize;
    sorted[rank.saturating_sub(1).min(sorted.len() - 1)]
}

fn measure(
    args: &Args,
    name: &str,
    unit: &str,
    mut operation: impl FnMut() -> Result<u64>,
) -> Result<Measurement> {
    for _ in 0..args.warmup {
        black_box(operation()?);
    }
    let mut timings = Vec::with_capacity(args.samples);
    let mut work = None;
    for _ in 0..args.samples {
        let start = Instant::now();
        let units = black_box(operation()?);
        let elapsed = start.elapsed().as_secs_f64() * 1000.0;
        ensure!(elapsed > 0.0, "timer resolution too low for {name}");
        ensure!(units > 0, "empty workload: {name}");
        ensure!(work.is_none_or(|n| n == units), "workload changed: {name}");
        work = Some(units);
        timings.push(elapsed);
    }
    let units = work.context("no samples")?;
    let total_ms: f64 = timings.iter().sum();
    let mut sorted = timings.clone();
    sorted.sort_by(f64::total_cmp);
    Ok(Measurement {
        name: name.into(),
        unit: unit.into(),
        units_per_sample: units,
        samples: sorted.len(),
        min_ms: sorted[0],
        median_ms: percentile(&sorted, 0.5),
        p95_ms: percentile(&sorted, 0.95),
        p99_ms: percentile(&sorted, 0.99),
        max_ms: sorted[sorted.len() - 1],
        throughput_per_sec: units as f64 * sorted.len() as f64 * 1000.0 / total_ms,
        sample_ms: timings,
    })
}

fn history(assets: usize, bars: usize) -> Result<PriceHistory> {
    let mut result = PriceHistory::new(assets, bars)?;
    let mut prices = vec![100.0; assets];
    // Fixed deterministic pseudo-random fixture; not real or predictive prices.
    let mut rng = 42_u64;
    for t in 0..bars {
        for price in &mut prices {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
            let u = (rng >> 32) as f64 / u32::MAX as f64;
            *price *= 1.0 + (u - 0.5) * 0.03;
        }
        result.push(&MarketSnapshot {
            ts_ns: t as i64 * 1_000_000_000,
            prices: prices.clone(),
        })?;
    }
    Ok(result)
}

fn core(args: &Args) -> Result<Vec<Measurement>> {
    let h = history(args.assets, args.bars)?;
    let window = args.bars - 1;
    let risk = EwmaVolModel::new(window, 0.94, 1e-5)?;
    let signal = SignalBlender::new(3.0)?
        .add_signal(1.0, MediumTermDrift::new(window)?)
        .add_signal(0.5, ShortTermReversion::new(5)?);
    let scores = signal.score(&h);
    let prev = vec![0.0; args.assets];
    let neutral = L1NeutralConfig {
        risk_aversion: 1.0,
        expected_ic: 0.05,
        tc_bps: 1.0,
        max_single_weight: 0.1,
        max_gross_leverage: 1.0,
    };
    let diagonal = L1NeutralOptimiser::new(neutral.clone(), risk.clone())?;
    let shrunk = ShrunkCovOptimiser::new(ShrunkCovConfig {
        neutral: neutral.clone(),
        window,
        shrinkage: 0.3,
        vol_floor: 1e-5,
        ewma_decay: None,
    })?;
    let factor = FactorCovOptimiser::new(FactorCovConfig {
        neutral,
        window,
        factor_count: 5.min(args.assets),
        vol_floor: 1e-5,
        ewma_decay: None,
    })?;
    let options = (0..1024)
        .map(|i| 80.0 + i as f64 * 0.04)
        .collect::<Vec<_>>();
    Ok(vec![
        measure(args, "black_scholes_1024", "contracts", || {
            for &strike in &options {
                black_box(black_scholes(
                    black_box(100.0),
                    strike,
                    0.5,
                    0.03,
                    0.01,
                    0.2,
                    OptionKind::Call,
                )?);
            }
            Ok(options.len() as u64)
        })?,
        measure(args, "ewma_volatility", "assets", || {
            black_box(risk.volatilities(black_box(&h)));
            Ok(args.assets as u64)
        })?,
        measure(args, "signal_blender", "assets", || {
            black_box(signal.score(black_box(&h)));
            Ok(args.assets as u64)
        })?,
        measure(args, "diagonal_rebalance", "rebalances", || {
            black_box(diagonal.rebalance(black_box(&scores), &h, &prev)?);
            Ok(1)
        })?,
        measure(args, "shrunk_cov_rebalance", "rebalances", || {
            black_box(shrunk.rebalance(black_box(&scores), &h, &prev)?);
            Ok(1)
        })?,
        measure(args, "factor_cov_rebalance", "rebalances", || {
            black_box(factor.rebalance(black_box(&scores), &h, &prev)?);
            Ok(1)
        })?,
    ])
}

fn archive(args: &Args, partition: &Path) -> Result<(String, Vec<Measurement>)> {
    let manifest = tau_data::verify(partition)?;
    ensure!(
        manifest.source == "historical" && manifest.termination == "download-complete",
        "only completed historical partitions accepted"
    );
    let path = partition.join("data.dbn.zst");
    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(args.threads)
        .enable_all()
        .build()?;
    let verification = measure(args, "archive_verify", "compressed_bytes", || {
        let checked = tau_data::verify(partition)?;
        ensure!(checked.sha256 == manifest.sha256, "partition changed");
        Ok(checked.bytes)
    })?;
    let decode = measure(args, "dbn_decode", "records", || {
        rt.block_on(async {
            let mut decoder = AsyncDbnDecoder::from_zstd_file(&path).await?;
            let mut records = 0_u64;
            while let Some(record) = decoder.decode_record_ref().await? {
                black_box(record);
                records += 1;
            }
            ensure!(records == manifest.records, "record count mismatch");
            Ok(records)
        })
    })?;
    Ok((manifest.sha256, vec![verification, decode]))
}

fn cpu_model() -> Option<String> {
    fs::read_to_string("/proc/cpuinfo")
        .ok()?
        .lines()
        .find_map(|line| {
            let (key, value) = line.split_once(':')?;
            (key.trim() == "model name").then(|| value.trim().to_string())
        })
}

fn compare(report: &Report, old: &Report, limit: f64) -> Result<()> {
    ensure!(old.version == report.version, "report version mismatch");
    ensure!(old.context == report.context, "baseline context differs");
    ensure!(
        old.measurements.len() == report.measurements.len(),
        "suite differs"
    );
    let mut regressions = 0;
    for new in &report.measurements {
        let prior = old
            .measurements
            .iter()
            .find(|m| m.name == new.name)
            .context("missing baseline workload")?;
        ensure!(
            prior.unit == new.unit && prior.units_per_sample == new.units_per_sample,
            "baseline work differs for {}",
            new.name
        );
        ensure!(
            prior.median_ms.is_finite() && prior.median_ms > 0.0,
            "invalid baseline median"
        );
        let change = (new.median_ms / prior.median_ms - 1.0) * 100.0;
        eprintln!("{} median change: {change:+.2}%", new.name);
        if change > limit {
            regressions += 1;
        }
    }
    ensure!(
        regressions == 0,
        "{regressions} workload(s) exceeded regression threshold"
    );
    Ok(())
}

fn main() -> Result<()> {
    let args = Args::parse();
    ensure!((2..=2048).contains(&args.assets), "assets must be 2..=2048");
    ensure!((16..=4096).contains(&args.bars), "bars must be 16..=4096");
    ensure!(
        (1..=100_000).contains(&args.samples),
        "samples must be 1..=100000"
    );
    ensure!(args.warmup <= 100_000, "warmup too large");
    ensure!((1..=256).contains(&args.threads), "threads must be 1..=256");
    ensure!(
        args.max_regression_pct.is_finite() && args.max_regression_pct >= 0.0,
        "invalid regression threshold"
    );
    ensure!(
        !matches!(args.suite, Suite::Archive | Suite::All) || args.partition.is_some(),
        "archive/all suite requires --partition"
    );
    if args.samples < 100 {
        eprintln!("Warning: p99 is poorly estimated with fewer than 100 samples");
    }
    if cfg!(debug_assertions) {
        eprintln!("Warning: debug build; use --release for performance results");
    }
    rayon::ThreadPoolBuilder::new()
        .num_threads(args.threads)
        .build_global()?;
    let mut measurements = Vec::new();
    let mut archive_sha256 = None;
    if matches!(args.suite, Suite::Core | Suite::All) {
        measurements.extend(core(&args)?);
    }
    if matches!(args.suite, Suite::Archive | Suite::All) {
        let (sha, results) = archive(
            &args,
            args.partition.as_deref().context("partition required")?,
        )?;
        archive_sha256 = Some(sha);
        measurements.extend(results);
    }
    let report = Report {
        version: 1,
        unix_seconds: SystemTime::now().duration_since(UNIX_EPOCH)?.as_secs(),
        revision: args.revision,
        context: ContextInfo {
            os: std::env::consts::OS.into(),
            arch: std::env::consts::ARCH.into(),
            logical_cpus: std::thread::available_parallelism().map_or(1, |n| n.get()),
            cpu_model: cpu_model(),
            threads: args.threads,
            debug_assertions: cfg!(debug_assertions),
            samples: args.samples,
            warmup: args.warmup,
            assets: args.assets,
            bars: args.bars,
            archive_sha256,
        },
        measurements,
    };
    println!(
        "{:<26} {:>12} {:>12} {:>12} {:>16}",
        "Workload", "p50 ms", "p95 ms", "p99 ms", "units/sec"
    );
    for m in &report.measurements {
        println!(
            "{:<26} {:>12.4} {:>12.4} {:>12.4} {:>16.2} {}",
            m.name, m.median_ms, m.p95_ms, m.p99_ms, m.throughput_per_sec, m.unit
        );
    }
    // Read baseline before writing the output, even if a path is reused.
    let baseline: Option<Report> = args
        .baseline
        .as_ref()
        .map(|p| -> Result<Report> { Ok(serde_json::from_reader(File::open(p)?)?) })
        .transpose()?;
    if let Some(path) = args.output {
        if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
            fs::create_dir_all(parent)?;
        }
        serde_json::to_writer_pretty(File::create(path)?, &report)?;
    }
    if let Some(old) = baseline {
        compare(&report, &old, args.max_regression_pct)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nearest_rank() {
        let data = (1..=100).map(f64::from).collect::<Vec<_>>();
        assert_eq!(percentile(&data, 0.5), 50.0);
        assert_eq!(percentile(&data, 0.95), 95.0);
        assert_eq!(percentile(&data, 0.99), 99.0);
    }

    #[test]
    fn fixture_is_deterministic() {
        let a = history(4, 32).unwrap();
        let b = history(4, 32).unwrap();
        for t in 0..32 {
            for i in 0..4 {
                assert_eq!(a.price(i, t), b.price(i, t));
            }
        }
    }
}
