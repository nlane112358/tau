//! Read-only IBKR host integration. Raw receipt-time ticks are not executable
//! tau::runtime snapshots. Never manufacture exchange timestamps.
use anyhow::{Context, Result, bail, ensure};
use ibapi::{Client, contracts::Contract};
use serde::Deserialize;
use std::{
    collections::HashSet,
    future::Future,
    path::Path,
    time::{Duration, SystemTime, UNIX_EPOCH},
};

pub mod bronze;
mod source;
pub use source::IbkrSource;
pub const ADDRESS: &str = "127.0.0.1:4002";
pub const INGEST_ID: i32 = 10;
pub const TRADER_ID: i32 = 20;
pub const TIMEOUT: Duration = Duration::from_secs(15);

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Watch {
    pub conid: i32,
    pub exchange: String,
    // Reserve a second line for each option's underlying/Greeks.
    pub option: bool,
}

pub fn watchlist(path: &Path, budget: usize) -> Result<Vec<Watch>> {
    let items: Vec<Watch> = serde_json::from_reader(std::fs::File::open(path)?)?;
    validate_watchlist(&items, budget)?;
    Ok(items)
}

pub fn validate_watchlist(items: &[Watch], budget: usize) -> Result<()> {
    ensure!((1..=100).contains(&budget), "line budget must be 1..=100");
    ensure!(!items.is_empty(), "watchlist is empty");
    let mut ids = HashSet::new();
    let mut cost = 0;
    for item in items {
        ensure!(
            item.conid > 0 && ids.insert(item.conid),
            "invalid or duplicate conId"
        );
        ensure!(
            !item.exchange.is_empty()
                && item
                    .exchange
                    .bytes()
                    .all(|c| c.is_ascii_alphanumeric() || c == b'_'),
            "invalid exchange"
        );
        cost += if item.option { 2 } else { 1 };
        ensure!(cost <= budget, "watchlist exceeds reserved line budget");
    }
    Ok(())
}

pub fn contract(item: &Watch) -> Contract {
    Contract {
        contract_id: item.conid,
        exchange: item.exchange.as_str().into(),
        ..Default::default()
    }
}

pub fn now_ns() -> Result<i64> {
    Ok(SystemTime::now()
        .duration_since(UNIX_EPOCH)?
        .as_nanos()
        .try_into()?)
}

pub async fn deadline<T, E>(f: impl Future<Output = Result<T, E>>) -> Result<T>
where
    E: std::error::Error + Send + Sync + 'static,
{
    Ok(tokio::time::timeout(TIMEOUT, f)
        .await
        .context("IBKR request timeout")??)
}

pub async fn connect(id: i32) -> Result<Client> {
    let client = deadline(Client::connect(ADDRESS, id)).await?;
    let accounts = deadline(client.managed_accounts()).await?;
    let expected = std::env::var("TAU_IBKR_ACCOUNT").context("set TAU_IBKR_ACCOUNT")?;
    ensure!(
        expected.starts_with("DU") && accounts.len() == 1 && accounts[0] == expected,
        "expected a single explicitly configured DU paper account"
    );
    let time = deadline(client.server_time()).await?;
    eprintln!("client {id}: API handshake and account verified; server time {time}");
    Ok(client)
}

pub fn http() -> Result<reqwest::Client> {
    Ok(reqwest::Client::builder()
        .timeout(TIMEOUT)
        .redirect(reqwest::redirect::Policy::none())
        .no_proxy()
        .build()?)
}

// Optional Discord-compatible webhook. Never log the URL or response body.
pub async fn alert(message: &str) {
    eprintln!("{message}");
    let Ok(path) = std::env::var("TAU_ALERT_WEBHOOK_FILE") else {
        return;
    };
    let result = async {
        let url = std::fs::read_to_string(path)?;
        let url = reqwest::Url::parse(url.trim())?;
        if url.scheme() != "https" {
            bail!("webhook requires HTTPS");
        }
        http()?
            .post(url)
            .json(&serde_json::json!({"content": message}))
            .send()
            .await?
            .error_for_status()?;
        Ok::<_, anyhow::Error>(())
    }
    .await;
    if result.is_err() {
        eprintln!("webhook delivery failed");
    }
}

pub fn backoff(attempt: u32) -> Duration {
    Duration::from_secs((1_u64 << attempt.min(6)).min(60))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn reserves_option_lines_and_rejects_duplicates() {
        let a = Watch {
            conid: 1,
            exchange: "SMART".into(),
            option: false,
        };
        let b = Watch {
            conid: 2,
            exchange: "SMART".into(),
            option: true,
        };
        assert!(validate_watchlist(&[a, b], 2).is_err());
        let a = || Watch {
            conid: 1,
            exchange: "SMART".into(),
            option: false,
        };
        assert!(validate_watchlist(&[a(), a()], 80).is_err());
        assert!(validate_watchlist(&[a()], 80).is_ok());
        assert_eq!(backoff(100), Duration::from_secs(60));
    }
}
