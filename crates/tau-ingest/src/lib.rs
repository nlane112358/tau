use anyhow::{Context, Result, ensure};
use serde::Deserialize;
use std::{
    fs,
    path::{Path, PathBuf},
};
use tau_data::{Feed, Manifest};
use time::{
    Date, OffsetDateTime, format_description::well_known::Rfc3339, macros::format_description,
};

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Config {
    pub archive: PathBuf,
    pub feed: Feed,
    pub live: Live,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Live {
    pub segment_seconds: u64,
    pub overlap_seconds: i64,
    pub initial_replay_seconds: i64,
}

impl Config {
    pub fn load(path: &Path) -> Result<Self> {
        let config: Self = toml::from_str(&fs::read_to_string(path)?)?;
        tau_databento::types(&config.feed)?;
        ensure!(
            (60..=3600).contains(&config.live.segment_seconds),
            "segment_seconds must be 60..3600"
        );
        ensure!(
            (1..=3600).contains(&config.live.overlap_seconds),
            "overlap_seconds must be 1..3600"
        );
        ensure!(
            (1..=3600).contains(&config.live.initial_replay_seconds),
            "initial_replay_seconds must be 1..3600"
        );
        Ok(config)
    }

    pub fn root(&self, source: &str) -> Result<PathBuf> {
        Ok(self.archive.join(source).join(self.feed.id()?))
    }
}

pub fn stamp(value: OffsetDateTime) -> Result<String> {
    Ok(value.format(&Rfc3339)?)
}
pub fn parse_stamp(value: &str) -> Result<OffsetDateTime> {
    Ok(OffsetDateTime::parse(value.trim(), &Rfc3339)?)
}
pub fn date(value: &str) -> Result<Date> {
    Ok(Date::parse(
        value,
        format_description!("[year]-[month]-[day]"),
    )?)
}

pub fn manifest(
    feed: &Feed,
    source: &str,
    start: OffsetDateTime,
    end: OffsetDateTime,
    records: u64,
    termination: &str,
) -> Result<Manifest> {
    Ok(Manifest {
        version: 1,
        feed: feed.clone(),
        source: source.into(),
        requested_start: stamp(start)?,
        requested_end: stamp(end)?,
        records,
        termination: termination.into(),
        bytes: 0,
        sha256: String::new(),
    })
}

pub fn logging() {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env().unwrap_or_else(|_| "info".into()),
        )
        .init();
}

pub fn read_checkpoint(path: &Path) -> Result<Option<OffsetDateTime>> {
    match fs::read_to_string(path) {
        Ok(text) => Ok(Some(
            parse_stamp(&text).context("invalid replay checkpoint")?,
        )),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(e.into()),
    }
}

#[cfg(unix)]
pub async fn shutdown_signal() {
    use tokio::signal::unix::{SignalKind, signal};
    let mut term = signal(SignalKind::terminate()).expect("register SIGTERM");
    tokio::select! { _ = tokio::signal::ctrl_c() => {}, _ = term.recv() => {} }
}
#[cfg(not(unix))]
pub async fn shutdown_signal() {
    let _ = tokio::signal::ctrl_c().await;
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn dates_and_stamps() {
        assert!(date("2024-02-29").is_ok());
        assert!(date("2025-02-29").is_err());
        let now = OffsetDateTime::now_utc();
        assert_eq!(parse_stamp(&stamp(now).unwrap()).unwrap(), now);
    }
}
