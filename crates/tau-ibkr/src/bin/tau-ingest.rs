use anyhow::{Context, Result, bail};
use ibapi::{Client, market_data::{MarketDataType, realtime::TickTypes}};
use std::{path::{Path, PathBuf}, sync::Arc, time::{Duration, Instant}};
use tau_ibkr::{INGEST_ID, Watch, alert, backoff, bronze::{self, Tick}, connect, contract, deadline, http, now_ns, watchlist};
use tokio::{sync::mpsc, task::JoinSet, time};

async fn subscribe(client: Arc<Client>, item: &Watch, tx: mpsc::Sender<Tick>) -> Result<()> {
    let contract = contract(item);
    let mut stream = deadline(client.market_data(&contract).subscribe()).await?;
    while let Some(tick) = stream.next().await {
        let tick = tick?;
        if let TickTypes::Notice(n) = &tick {
            // Only informational farm status notices are tolerated. Recreate
            // every subscription on disconnect, quota or entitlement errors.
            if !matches!(n.code, 2104 | 2106 | 2107 | 2108 | 2158) {
                bail!("conId {}: IBKR notice {}", item.conid, n.code);
            }
        }
        tx.send(Tick::decode(item.conid, now_ns()?, &tick)).await?;
    }
    bail!("subscription ended for conId {}", item.conid)
}

async fn session(client: Arc<Client>, items: &[Watch], root: &Path, http: &reqwest::Client) -> Result<bool> {
    deadline(client.switch_market_data_type(MarketDataType::Realtime)).await?;
    let (tx, mut rx) = mpsc::channel(4096);
    let mut tasks = JoinSet::new();
    for item in items {
        let item = Watch { conid: item.conid, exchange: item.exchange.clone(), option: item.option };
        let client = client.clone();
        let tx = tx.clone();
        tasks.spawn(async move { subscribe(client, &item, tx).await });
        time::sleep(Duration::from_millis(50)).await;
    }
    drop(tx);
    let mut rows = Vec::with_capacity(1024);
    let mut flush = time::interval(Duration::from_secs(2));
    let mut heartbeat = time::interval(Duration::from_secs(15));
    let result: Result<bool> = loop {
        tokio::select! {
            _ = tokio::signal::ctrl_c() => break Ok(true),
            r = tasks.join_next() => {
                break match r {
                    Some(Ok(Err(e))) => Err(e),
                    Some(Err(e)) => Err(e.into()),
                    _ => Err(anyhow::anyhow!("market data task stopped")),
                };
            }
            row = rx.recv() => {
                match row { Some(row) => rows.push(row), None => break Err(anyhow::anyhow!("all tick sources closed")) }
                if rows.len() >= 1024 { bronze::flush(root, http, &mut rows).await?; }
            }
            _ = flush.tick() => bronze::flush(root, http, &mut rows).await?,
            _ = heartbeat.tick() => {
                if !client.is_connected() { break Err(anyhow::anyhow!("gateway disconnected")); }
                if let Err(e) = deadline(client.server_time()).await { break Err(e); }
            }
        }
    };
    tasks.abort_all();
    while tasks.join_next().await.is_some() {}
    while let Ok(row) = rx.try_recv() { rows.push(row); }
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
            Ok(client) => session(Arc::new(client), &items, &root, &http).await,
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
