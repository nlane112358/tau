//! Databento transport. DBN is preserved without projecting into floats or bars.
use anyhow::{Context, Result, bail, ensure};
use databento::{
    HistoricalClient, LiveClient,
    dbn::{
        ErrorMsg, SType, Schema, SystemCode, SystemMsg,
        encode::{AsyncDbnEncoder, AsyncEncodeRecordRef},
    },
    historical::{metadata::GetCostParams, timeseries::GetRangeParams},
    live::Subscription,
};
use std::{path::Path, time::Duration as StdDuration};
use tau_data::Feed;
use time::OffsetDateTime;
use tokio::{
    fs::File,
    io::{AsyncWriteExt, BufWriter},
    time::{Instant, timeout},
};

pub fn types(feed: &Feed) -> Result<(Schema, SType)> {
    feed.validate()?;
    let schema = feed.schema.parse::<Schema>()?;
    let stype = feed.stype.parse::<SType>()?;
    Ok((schema, stype))
}

pub fn historical_client() -> Result<HistoricalClient> {
    Ok(HistoricalClient::builder().key_from_env()?.build()?)
}

pub async fn quote(
    client: &mut HistoricalClient,
    feed: &Feed,
    start: OffsetDateTime,
    end: OffsetDateTime,
) -> Result<f64> {
    let (schema, stype) = types(feed)?;
    let params = GetCostParams::builder()
        .dataset(feed.dataset.clone())
        .symbols(feed.symbols.clone())
        .schema(schema)
        .stype_in(stype)
        .date_time_range(start..end)
        .build();
    let price = client.metadata().get_cost(&params).await?;
    ensure!(price.is_finite() && price >= 0.0, "invalid cost estimate");
    Ok(price)
}

pub async fn download(
    client: &mut HistoricalClient,
    feed: &Feed,
    start: OffsetDateTime,
    end: OffsetDateTime,
    path: &Path,
) -> Result<u64> {
    let (schema, stype) = types(feed)?;
    let params = GetRangeParams::builder()
        .dataset(feed.dataset.clone())
        .symbols(feed.symbols.clone())
        .schema(schema)
        .stype_in(stype)
        .date_time_range(start..end)
        .build()
        .with_path(path.to_path_buf());
    let mut decoder = client.timeseries().get_range_to_file(&params).await?;
    let mut records = 0;
    while let Some(record) = decoder.decode_record_ref().await? {
        ensure!(
            record.get::<ErrorMsg>().is_none(),
            "error record in historical response"
        );
        records += 1;
    }
    Ok(records)
}

#[derive(Debug)]
pub struct SessionResult {
    pub records: u64,
    pub termination: &'static str,
}

/// Each segment is a self-contained live session, including its symbol mappings.
/// Stopping/rotating drops the TCP session; the next session requests overlap.
/// Caller must never advance its replay watermark on an interrupted session.
pub async fn capture(
    feed: &Feed,
    replay_start: OffsetDateTime,
    segment: StdDuration,
    path: &Path,
    shutdown: impl std::future::Future<Output = ()>,
) -> Result<SessionResult> {
    let (schema, stype) = types(feed)?;
    ensure!(
        matches!(schema, Schema::Mbp1 | Schema::Trades),
        "live v1 supports mbp-1 and trades only"
    );
    tokio::pin!(shutdown);
    let connect = async {
        let mut client = LiveClient::builder()
            .key_from_env()?
            .dataset(feed.dataset.clone())
            .heartbeat_interval(time::Duration::seconds(30))
            .build()
            .await?;
        let mut subscription = Subscription::builder()
            .symbols(feed.symbols.clone())
            .schema(schema)
            .stype_in(stype)
            .build();
        subscription.start = Some(replay_start);
        client.subscribe(subscription).await?;
        let metadata = client.start().await?;
        Ok::<_, anyhow::Error>((client, metadata))
    };
    let (mut client, metadata) = tokio::select! {
        _ = &mut shutdown => bail!("shutdown before session started"),
        result = timeout(StdDuration::from_secs(60), connect) => result.context("connection deadline exceeded")??,
    };
    let file = BufWriter::new(File::create(path).await?);
    let mut encoder = AsyncDbnEncoder::with_zstd(file, &metadata).await?;
    let deadline = Instant::now() + segment;
    let mut records = 0;
    let mut replay_complete = false;
    let termination = loop {
        tokio::select! {
            biased;
            _ = &mut shutdown => break "shutdown",
            _ = tokio::time::sleep_until(deadline) => break if replay_complete { "rotation" } else { "replay-incomplete" },
            next = timeout(StdDuration::from_secs(90), client.next_record()) => {
                match next {
                    Ok(Ok(Some(record))) => {
                        let provider_error = record.get::<ErrorMsg>().is_some();
                        if let Some(system) = record.get::<SystemMsg>() {
                            if system.code == SystemCode::ReplayCompleted as u8 { replay_complete = true; }
                            if system.code == SystemCode::SlowReaderWarning as u8 { tracing::warn!("Databento slow reader warning"); }
                        }
                        encoder.encode_record_ref(record).await?;
                        records += 1;
                        if provider_error { break "provider-error"; }
                    }
                    Ok(Ok(None)) => break "eof",
                    Ok(Err(err)) => { tracing::warn!(error = %err, "live read failed"); break "read-error"; }
                    Err(_) => break "heartbeat-timeout",
                }
            }
        }
    };
    encoder.get_mut().shutdown().await?;
    drop(encoder);
    Ok(SessionResult {
        records,
        termination,
    })
}
