use anyhow::{Result, ensure};
use clap::Parser;
use std::path::PathBuf;
use tau_ingest::{Config, date, logging, manifest};
use time::OffsetDateTime;
use tracing::info;

#[derive(Parser)]
#[command(about = "Quote or download immutable UTC-day historical DBN partitions")]
struct Args {
    #[arg(long)]
    config: PathBuf,
    /// Inclusive UTC date (YYYY-MM-DD).
    #[arg(long)]
    start: String,
    /// Exclusive UTC date (YYYY-MM-DD).
    #[arg(long)]
    end: String,
    /// Actually download. Without this flag only cost estimates are requested.
    #[arg(long)]
    download: bool,
    /// Maximum total quoted USD for this invocation; required with --download.
    #[arg(long, requires = "download")]
    max_cost_usd: Option<f64>,
}

#[tokio::main]
async fn main() -> Result<()> {
    logging();
    let args = Args::parse();
    let start = date(&args.start)?;
    let end = date(&args.end)?;
    ensure!(
        start < end && end <= OffsetDateTime::now_utc().date(),
        "require completed UTC dates, start < end <= today"
    );
    ensure!(
        (end - start).whole_days() <= 366,
        "maximum 366 days per invocation"
    );
    if args.download {
        ensure!(
            args.max_cost_usd.is_some_and(|x| x.is_finite() && x >= 0.0),
            "--download requires a finite nonnegative --max-cost-usd"
        );
    }
    let config = Config::load(&args.config)?;
    let root = config.root("historical")?;
    let _lock = tau_data::lock(&root)?;
    let mut client = tau_databento::historical_client()?;
    let mut plan = Vec::new();
    let mut day = start;
    let mut total = 0.0;
    while day < end {
        let next = day.next_day().expect("valid bounded date");
        let target = root.join(day.to_string());
        if target.exists() {
            let existing = tau_data::verify(&target)?;
            ensure!(
                existing.feed.id()? == config.feed.id()?
                    && existing.source == "historical"
                    && existing.termination == "download-complete"
                    && existing.requested_start == tau_ingest::stamp(day.midnight().assume_utc())?
                    && existing.requested_end == tau_ingest::stamp(next.midnight().assume_utc())?,
                "existing partition does not match request"
            );
            info!(%day, "verified existing partition; skipping");
        } else {
            let price = tau_databento::quote(
                &mut client,
                &config.feed,
                day.midnight().assume_utc(),
                next.midnight().assume_utc(),
            )
            .await?;
            total += price;
            info!(%day, usd = price, "quoted historical partition");
            plan.push((day, next, target));
        }
        day = next;
    }
    println!(
        "Estimated USD for {} missing partitions: {:.6}",
        plan.len(),
        total
    );
    if !args.download {
        return Ok(());
    }
    ensure!(
        total <= args.max_cost_usd.expect("validated budget"),
        "quoted total exceeds budget; no downloads performed"
    );
    for (day, next, target) in plan {
        let stage = tau_data::stage(&root)?;
        let begin = day.midnight().assume_utc();
        let finish = next.midnight().assume_utc();
        let records = tau_databento::download(
            &mut client,
            &config.feed,
            begin,
            finish,
            &stage.join("data.dbn.zst"),
        )
        .await?;
        tau_data::publish(
            &stage,
            &target,
            manifest(
                &config.feed,
                "historical",
                begin,
                finish,
                records,
                "download-complete",
            )?,
        )?;
        info!(%day, records, "published historical partition");
    }
    Ok(())
}
