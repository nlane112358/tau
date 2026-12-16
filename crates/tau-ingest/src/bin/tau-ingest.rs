use anyhow::{Result, ensure};
use clap::Parser;
use std::{path::PathBuf, time::Duration as StdDuration};
use tau_ingest::{Config, logging, manifest, read_checkpoint, shutdown_signal, stamp};
use time::{Duration, OffsetDateTime};
use tracing::{info, warn};

#[derive(Parser)]
#[command(about = "Persistent Databento DBN recorder (live partitions are provisional)")]
struct Args {
    #[arg(long)]
    config: PathBuf,
}

#[tokio::main]
async fn main() -> Result<()> {
    logging();
    let config = Config::load(&Args::parse().config)?;
    ensure!(
        matches!(config.feed.schema.as_str(), "mbp-1" | "trades"),
        "live v1 supports mbp-1 and trades only"
    );
    ensure!(
        std::env::var("DATABENTO_API_KEY")
            .is_ok_and(|key| !key.is_empty() && key != "REPLACE_WITH_REAL_KEY"),
        "set DATABENTO_API_KEY"
    );
    let root = config.root("live")?;
    let _lock = tau_data::lock(&root)?;
    let checkpoint = root.join("checkpoint.txt");
    let shutdown = shutdown_signal();
    tokio::pin!(shutdown);
    let mut delay = 2;
    loop {
        let now = OffsetDateTime::now_utc();
        let previous = read_checkpoint(&checkpoint)?;
        ensure!(
            previous.is_none_or(|ts| ts <= now),
            "checkpoint is in the future; check server clock"
        );
        let desired = previous.map_or(
            now - Duration::seconds(config.live.initial_replay_seconds),
            |ts| ts - Duration::seconds(config.live.overlap_seconds),
        );
        // Replay support is provider/schema-dependent. Do not claim older gaps are filled.
        let replay_start = desired.max(now - Duration::hours(23));
        if replay_start > desired {
            warn!(%desired, %replay_start, "replay window exceeded; historical backfill required");
        }
        if previous.is_none() {
            tau_data::atomic_text(&checkpoint, &stamp(replay_start)?)?;
        }
        let stage = tau_data::stage(&root)?;
        let name = format!("session-{}", now.unix_timestamp_nanos());
        info!(%replay_start, %name, "starting live session");
        let mut stopping = false;
        let result = tau_databento::capture(
            &config.feed,
            replay_start,
            StdDuration::from_secs(config.live.segment_seconds),
            &stage.join("data.dbn.zst"),
            async {
                shutdown.as_mut().await;
                stopping = true;
            },
        )
        .await;
        match result {
            Ok(result) => {
                let end = OffsetDateTime::now_utc();
                tau_data::publish(
                    &stage,
                    &root.join(&name),
                    manifest(
                        &config.feed,
                        "live",
                        replay_start,
                        end,
                        result.records,
                        result.termination,
                    )?,
                )?;
                info!(records = result.records, reason = result.termination, %name, "published provisional capture");
                if result.termination == "rotation" {
                    // Conservative wall-clock watermark: repeat the last session on reconnect.
                    // Never use control-event timestamps as a durable market cursor.
                    tau_data::atomic_text(&checkpoint, &stamp(now)?)?;
                    delay = 2;
                    continue;
                }
            }
            Err(err) => {
                warn!(error = %err, path = %stage.display(), "capture failed; partial directory retained")
            }
        }
        if stopping {
            return Ok(());
        }
        tokio::select! {
            _ = &mut shutdown => return Ok(()),
            _ = tokio::time::sleep(StdDuration::from_secs(delay)) => {},
        }
        delay = (delay * 2).min(60);
    }
}
