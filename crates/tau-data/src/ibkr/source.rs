use super::{Watch, contract, deadline, now_ns};
use crate::{DataSource, IbkrTick, SourcePoll, SourceRecord};
use anyhow::{Result, bail};
use ibapi::{
    Client,
    market_data::{MarketDataType, realtime::TickTypes},
};
use std::{sync::Arc, time::Duration};
use tau::error::TauError;
use tokio::{sync::mpsc, task::JoinSet, time};

/// Supervised live acquisition of raw IBKR observations. This is deliberately
/// not a canonical `DataBackend`: the subscribed ticks lack exchange timestamps.
pub struct IbkrSource {
    receiver: mpsc::Receiver<IbkrTick>,
    tasks: JoinSet<Result<()>>,
    managed: bool,
    failed: bool,
}

impl IbkrSource {
    /// Adapt an externally supervised channel (also useful for offline tests).
    /// Channel closure is clean EOF; the sender owner handles producer errors.
    pub fn from_receiver(receiver: mpsc::Receiver<IbkrTick>) -> Self {
        Self {
            receiver,
            tasks: JoinSet::new(),
            managed: false,
            failed: false,
        }
    }

    /// Start a bounded, supervised realtime subscription session. The caller
    /// supplies a verified paper client from `ibkr::connect` and a watchlist.
    pub async fn start(client: Arc<Client>, items: &[Watch], budget: usize) -> Result<Self> {
        super::validate_watchlist(items, budget)?;
        deadline(client.switch_market_data_type(MarketDataType::Realtime)).await?;
        let (tx, rx) = mpsc::channel(4096);
        let mut source = Self::from_receiver(rx);
        source.managed = true;
        for item in items {
            let item = Watch {
                conid: item.conid,
                exchange: item.exchange.clone(),
                option: item.option,
            };
            let client = client.clone();
            let tx = tx.clone();
            source
                .tasks
                .spawn(async move { subscribe(client, &item, tx).await });
            time::sleep(Duration::from_millis(50)).await;
        }
        drop(tx);
        Ok(source)
    }

    fn fail(&mut self, message: String) -> TauError {
        self.failed = true;
        TauError::FeedError(message)
    }

    fn task_failed(
        &mut self,
        result: Option<std::result::Result<Result<()>, tokio::task::JoinError>>,
    ) -> TauError {
        let message = match result {
            Some(Ok(Err(error))) => format!("IBKR subscription failed: {error:#}"),
            Some(Err(error)) => format!("IBKR subscription task failed: {error}"),
            _ => "IBKR subscription stopped unexpectedly".into(),
        };
        self.fail(message)
    }

    fn received(&mut self, tick: Option<IbkrTick>) -> std::result::Result<SourcePoll, TauError> {
        match tick {
            Some(tick) => Ok(SourcePoll::Record(SourceRecord::IbkrTick(tick))),
            None if self.managed => Err(self.fail("all IBKR tick sources closed".into())),
            None => Ok(SourcePoll::End),
        }
    }

    /// Async counterpart to `poll_record` for Tokio event loops. Both channel
    /// receive and task joining are cancellation-safe in `tokio::select!`.
    pub async fn recv_record(&mut self) -> std::result::Result<SourcePoll, TauError> {
        if self.failed {
            return Err(TauError::FeedError("IBKR source failed".into()));
        }
        let supervised = !self.tasks.is_empty();
        tokio::select! {
            biased;
            result = self.tasks.join_next(), if supervised => Err(self.task_failed(result)),
            tick = self.receiver.recv() => self.received(tick),
        }
    }

    /// Stop subscriptions and recover buffered observations for Bronze even
    /// after a producer failure. The closed source subsequently returns End.
    pub async fn shutdown(&mut self) -> Vec<IbkrTick> {
        self.tasks.abort_all();
        while self.tasks.join_next().await.is_some() {}
        self.receiver.close();
        let mut remaining = Vec::new();
        while let Some(tick) = self.receiver.recv().await {
            remaining.push(tick);
        }
        self.managed = false;
        self.failed = false;
        remaining
    }
}

impl DataSource for IbkrSource {
    fn poll_record(&mut self) -> std::result::Result<SourcePoll, TauError> {
        use mpsc::error::TryRecvError;
        if self.failed {
            return Err(TauError::FeedError("IBKR source failed".into()));
        }
        if let Some(result) = self.tasks.try_join_next() {
            return Err(self.task_failed(Some(result)));
        }
        match self.receiver.try_recv() {
            Ok(tick) => self.received(Some(tick)),
            Err(TryRecvError::Empty) => Ok(SourcePoll::Idle),
            Err(TryRecvError::Disconnected) => self.received(None),
        }
    }
}

async fn subscribe(client: Arc<Client>, item: &Watch, tx: mpsc::Sender<IbkrTick>) -> Result<()> {
    let contract = contract(item);
    let mut stream = deadline(client.market_data(&contract).subscribe()).await?;
    while let Some(tick) = stream.next().await {
        let tick = tick?;
        if let TickTypes::Notice(n) = &tick {
            // Only informational farm notices are tolerated. Reconnect after
            // disconnect, quota or entitlement errors.
            if !matches!(n.code, 2104 | 2106 | 2107 | 2108 | 2158) {
                bail!("conId {}: IBKR notice {}", item.conid, n.code);
            }
        }
        tx.send(IbkrTick::decode(item.conid, now_ns()?, &tick))
            .await?;
    }
    bail!("subscription ended for conId {}", item.conid)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn supervised_failure_is_not_eof() {
        let (_tx, rx) = mpsc::channel(1);
        let mut source = IbkrSource::from_receiver(rx);
        source.managed = true;
        source.tasks.spawn(async { bail!("test failure") });
        let error = source.recv_record().await.unwrap_err();
        assert!(error.to_string().contains("test failure"));
        assert!(source.poll_record().is_err());
        assert!(source.shutdown().await.is_empty());
        assert_eq!(source.poll_record().unwrap(), SourcePoll::End);
    }
}
