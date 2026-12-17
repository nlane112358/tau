use anyhow::{Context, Result};
use ibapi::Client;
use std::{
    path::{Path, PathBuf},
    sync::Arc,
    time::{Duration, Instant},
};
use tau_data::ibkr::{
    INGEST_ID, IbkrSource, Watch, alert, backoff, bronze, connect, deadline, http, watchlist,
};
use tau_data::{SourcePoll, SourceRecord};
use tokio::time;

async fn session(
    client: Arc<Client>,
    items: &[Watch],
    budget: usize,
    root: &Path,
    http: &reqwest::Client,
) -> Result<bool> {
    let mut source = IbkrSource::start(client.clone(), items, budget).await?;
    let mut rows = Vec::with_capacity(1024);
    let mut flush = time::interval(Duration::from_secs(2));
    let mut heartbeat = time::interval(Duration::from_secs(15));
    let result: Result<bool> = loop {
        tokio::select! {
            _ = tokio::signal::ctrl_c() => break Ok(true),
            row = source.recv_record() => {
                match row {
                    Ok(SourcePoll::Record(SourceRecord::IbkrTick(row))) => rows.push(row),
                    Err(error) => break Err(error.into()),
                    _ => break Err(anyhow::anyhow!("unexpected IBKR source record")),
                }
                if rows.len() >= 1024 { bronze::flush(root, http, &mut rows).await?; }
            }
            _ = flush.tick() => bronze::flush(root, http, &mut rows).await?,
            _ = heartbeat.tick() => {
                if !client.is_connected() { break Err(anyhow::anyhow!("gateway disconnected")); }
                if let Err(e) = deadline(client.server_time()).await { break Err(e); }
            }
        }
    };
    rows.extend(source.shutdown().await);
    bronze::flush(root, http, &mut rows).await?;
    result
}

#[tokio::main]
async fn main() -> Result<()> {
    let path = PathBuf::from(std::env::var("TAU_WATCHLIST").context("set TAU_WATCHLIST")?);
    let budget = std::env::var("TAU_LINE_BUDGET").unwrap_or_else(|_| "80".into()).parse()?;
    let items = watchlist(&path, budget)?;
    let root = PathBuf::from(std::env::var("TAU_BRONZE_DIR").context("set TAU_BRONZE_DIR")?);
    std::fs::create_dir_all(&root)?;
    let http = http()?;
    let mut attempt = 0;
    let mut last_alert = None::<Instant>;
    loop {
        let started = Instant::now();
        let result = match connect(INGEST_ID).await {
            Ok(client) => session(Arc::new(client), &items, budget, &root, &http).await,
            Err(e) => Err(e),
        };
        match result {
            Ok(true) => return Ok(()),
            Ok(false) => {},
            Err(e) => eprintln!("ingest session ended: {e:#}"),
        }
        if started.elapsed() >= Duration::from_secs(120) { attempt = 0; }
        if last_alert.is_none_or(|t| t.elapsed() >= Duration::from_secs(300)) {
            alert("tau-ingest: IBKR collection interrupted; inspect Gateway, 2FA, entitlements and disk").await;
            last_alert = Some(Instant::now());
        }
        tokio::select! {
            _ = time::sleep(backoff(attempt)) => {},
            _ = tokio::signal::ctrl_c() => return Ok(()),
        }
        attempt = attempt.saturating_add(1);
    }
}
