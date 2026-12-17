//! Broker reconciliation observer. Deliberately no order submission path.
use anyhow::{Result, bail};
use ibapi::{Client, accounts::{Position, PositionUpdate}, orders::{OrderData, OrderStatus, Orders}};
use std::{fs::{self, File, OpenOptions}, path::Path, time::{Duration, Instant}};
use serde::Serialize;
use tau_data::ibkr::{TRADER_ID, alert, backoff, connect, deadline, now_ns};
use tokio::time;

#[derive(Serialize)]
struct BrokerSnapshot {
    observed_start_ns: i64,
    observed_end_ns: i64,
    routing_enabled: bool,
    positions: Vec<Position>,
    orders: Vec<OrderData>,
    statuses: Vec<OrderStatus>,
}

fn publish(snapshot: &BrokerSnapshot) -> Result<()> {
    let dir = Path::new("/var/lib/tau");
    let tmp = dir.join(format!("broker-{}.partial", now_ns()?));
    let mut file = OpenOptions::new().write(true).create_new(true).open(&tmp)?;
    serde_json::to_writer(&mut file, snapshot)?;
    file.sync_all()?;
    fs::rename(tmp, dir.join("broker-snapshot.json"))?;
    File::open(dir)?.sync_all()?;
    Ok(())
}

async fn reconcile(client: &Client) -> Result<()> {
    let observed_start_ns = now_ns()?;
    let mut positions = client.positions().await?;
    let mut position_records = Vec::new();
    loop {
        match positions.next().await {
            Some(Ok(PositionUpdate::Position(p))) => position_records.push(p),
            Some(Ok(PositionUpdate::PositionEnd)) => break,
            Some(Err(e)) => return Err(e.into()),
            None => bail!("position stream ended before PositionEnd"),
        }
    }
    positions.cancel().await;
    drop(positions);
    let mut orders = client.all_open_orders().await?;
    let mut order_records = Vec::new();
    let mut statuses = Vec::new();
    while let Some(item) = orders.next().await {
        match item? {
            Orders::OrderData(o) => order_records.push(o),
            Orders::OrderStatus(s) => statuses.push(s),
            Orders::Notice(n) => bail!("open order query notice {}", n.code),
        }
    }
    // ibapi 2.0 abstracts OpenOrderEnd as EOF. This is not an atomic
    // reconciliation of executions, commissions, margin or positions.
    if !client.is_connected() { bail!("connection lost during snapshot"); }
    let snapshot = BrokerSnapshot {
        observed_start_ns,
        observed_end_ns: now_ns()?,
        routing_enabled: false,
        positions: position_records,
        orders: order_records,
        statuses,
    };
    publish(&snapshot)?;
    eprintln!("observed {} position records and {} open orders; routing remains disabled", snapshot.positions.len(), snapshot.orders.len());
    Ok(())
}

async fn session(client: Client) -> Result<()> {
    loop {
        deadline(client.server_time()).await?;
        time::timeout(Duration::from_secs(30), reconcile(&client)).await??;
        time::sleep(Duration::from_secs(30)).await;
    }
}

#[tokio::main]
async fn main() -> Result<()> {
    let mut attempt = 0;
    let mut last_alert = None::<Instant>;
    loop {
        let started = Instant::now();
        let result = tokio::select! {
            _ = tokio::signal::ctrl_c() => return Ok(()),
            result = async { session(connect(TRADER_ID).await?).await } => result,
        };
        if let Err(e) = result { eprintln!("broker observer disconnected: {e:#}"); }
        if started.elapsed() >= Duration::from_secs(120) { attempt = 0; }
        if last_alert.is_none_or(|t| t.elapsed() >= Duration::from_secs(300)) {
            alert("tau-trader: broker snapshot unavailable; routing disabled; inspect IBKR login/2FA").await;
            last_alert = Some(Instant::now());
        }
        tokio::select! {
            _ = time::sleep(backoff(attempt)) => {},
            _ = tokio::signal::ctrl_c() => return Ok(()),
        }
        attempt = attempt.saturating_add(1);
    }
}
