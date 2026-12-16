//! Composable options runtime: one causal event loop for interchangeable backends.
mod backends;
mod events;
#[cfg(feature = "journal-json")]
mod journal;
#[cfg(feature = "journal-json")]
pub use journal::{FileJournal, read_records};
mod options;

use crate::{error::TauError, options::Frame};
pub use backends::*;
pub use events::*;
pub use options::{OptionsRisk, SimulatedBroker};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Progress {
    Advanced,
    Idle,
    Finished,
}

/// No implicit wall clock: decisions use the receipt time of accepted inputs.
/// Errors poison the runtime; do not retry an operation with possible side effects.
pub struct Runtime<D, E, R, S, J = MemoryJournal> {
    data: D,
    execution: E,
    risk: R,
    strategy: S,
    journal: J,
    run_id: String,
    model_id: Option<String>,
    last: Option<(u64, i64)>,
    frame: Option<Frame>,
    sequence: u64,
    order_id: u64,
    started: bool,
    finished: bool,
    failed: bool,
}

impl Runtime<(), (), (), ()> {
    pub fn builder() -> Builder<(), (), (), (), MemoryJournal> {
        Builder {
            data: (),
            execution: (),
            risk: (),
            strategy: (),
            journal: MemoryJournal::default(),
            run_id: "local".into(),
            model_id: None,
        }
    }
}

/// Type-state builder: build is available only once the four required backends
/// implement their respective traits. No runtime downcasts or service locator.
pub struct Builder<D, E, R, S, J> {
    data: D,
    execution: E,
    risk: R,
    strategy: S,
    journal: J,
    run_id: String,
    model_id: Option<String>,
}

impl<D, E, R, S, J> Builder<D, E, R, S, J> {
    pub fn data<T>(self, data: T) -> Builder<T, E, R, S, J> {
        Builder {
            data,
            execution: self.execution,
            risk: self.risk,
            strategy: self.strategy,
            journal: self.journal,
            run_id: self.run_id,
            model_id: self.model_id,
        }
    }
    pub fn execution<T>(self, execution: T) -> Builder<D, T, R, S, J> {
        Builder {
            data: self.data,
            execution,
            risk: self.risk,
            strategy: self.strategy,
            journal: self.journal,
            run_id: self.run_id,
            model_id: self.model_id,
        }
    }
    pub fn risk<T>(self, risk: T) -> Builder<D, E, T, S, J> {
        Builder {
            data: self.data,
            execution: self.execution,
            risk,
            strategy: self.strategy,
            journal: self.journal,
            run_id: self.run_id,
            model_id: self.model_id,
        }
    }
    pub fn strategy<T>(self, strategy: T) -> Builder<D, E, R, T, J> {
        Builder {
            data: self.data,
            execution: self.execution,
            risk: self.risk,
            strategy,
            journal: self.journal,
            run_id: self.run_id,
            model_id: self.model_id,
        }
    }
    pub fn journal<T>(self, journal: T) -> Builder<D, E, R, S, T> {
        Builder {
            data: self.data,
            execution: self.execution,
            risk: self.risk,
            strategy: self.strategy,
            journal,
            run_id: self.run_id,
            model_id: self.model_id,
        }
    }
    pub fn identity(mut self, run_id: impl Into<String>, model_id: Option<String>) -> Self {
        self.run_id = run_id.into();
        self.model_id = model_id;
        self
    }
}

impl<D: DataBackend, E: ExecutionBackend, R: RiskBackend, S: Strategy, J: Journal>
    Builder<D, E, R, S, J>
{
    pub fn build(self) -> Result<Runtime<D, E, R, S, J>, TauError> {
        if self.run_id.trim().is_empty()
            || self.model_id.as_ref().is_some_and(|x| x.trim().is_empty())
        {
            return Err(TauError::InvalidConfig("empty runtime identity".into()));
        }
        Ok(Runtime {
            data: self.data,
            execution: self.execution,
            risk: self.risk,
            strategy: self.strategy,
            journal: self.journal,
            run_id: self.run_id,
            model_id: self.model_id,
            last: None,
            frame: None,
            sequence: 0,
            order_id: 0,
            started: false,
            finished: false,
            failed: false,
        })
    }
}

impl<D: DataBackend, E: ExecutionBackend, R: RiskBackend, S: Strategy, J: Journal>
    Runtime<D, E, R, S, J>
{
    pub fn journal(&self) -> &J {
        &self.journal
    }
    pub fn account(&self) -> Account {
        self.execution.account()
    }
    pub fn into_journal(self) -> J {
        self.journal
    }

    fn record(&mut self, event: Event) -> Result<(), TauError> {
        let sequence = self
            .sequence
            .checked_add(1)
            .ok_or_else(|| TauError::InvalidConfig("journal sequence overflow".into()))?;
        self.journal.append(Record {
            sequence,
            decision_ns: self.last.map(|(_, t)| t),
            event,
        })?;
        self.sequence = sequence;
        Ok(())
    }

    fn record_execution(&mut self, events: Vec<ExecutionEvent>) -> Result<(), TauError> {
        for event in events {
            self.record(Event::Execution(event))?;
        }
        Ok(())
    }

    /// Drive finite replay until EOF or until a nonblocking feed becomes idle.
    /// A live host calls step again on readiness; no busy loop is hidden here.
    pub fn run(&mut self) -> Result<Progress, TauError> {
        loop {
            match self.step()? {
                Progress::Advanced => {}
                state => return Ok(state),
            }
        }
    }

    pub fn step(&mut self) -> Result<Progress, TauError> {
        if self.failed {
            return Err(TauError::BrokerError(
                "runtime failed; reconcile before restart".into(),
            ));
        }
        if self.finished {
            return Ok(Progress::Finished);
        }
        let result = self.step_inner();
        if let Err(ref e) = result {
            self.failed = true;
            // Best-effort diagnostic; preserve the original error if journal failed.
            let _ = self.record(Event::Failed(e.to_string()));
        }
        result
    }

    fn step_inner(&mut self) -> Result<Progress, TauError> {
        if !self.started {
            self.record(Event::Started {
                run_id: self.run_id.clone(),
                model_id: self.model_id.clone(),
                account: self.execution.account(),
            })?;
            self.started = true;
        }
        let envelope = match self.data.poll()? {
            DataPoll::Idle => return Ok(Progress::Idle),
            DataPoll::End => {
                let events = self.execution.finish()?;
                self.record_execution(events)?;
                self.record(Event::Ended)?;
                self.finished = true;
                return Ok(Progress::Finished);
            }
            DataPoll::Event(e) => e,
        };
        crate::data::validate_event(&envelope)?;
        if self
            .last
            .is_some_and(|(s, t)| envelope.sequence <= s || envelope.time.received_ns < t)
        {
            return Err(TauError::InvalidMarketData(
                "invalid causal timestamp or feed sequence".into(),
            ));
        }
        if let Some(frame) = envelope.event.frame() {
            if self.frame.as_ref().is_some_and(|f| f.ts_ns >= frame.ts_ns) {
                return Err(TauError::InvalidMarketData(
                    "snapshot timestamp mismatch or non-increasing exchange time".into(),
                ));
            }
        }
        self.last = Some((envelope.sequence, envelope.time.received_ns));
        self.record(Event::MarketReceived(envelope.clone()))?;
        let events = self.execution.on_market(&envelope)?;
        self.record_execution(events.clone())?;
        if let Some(frame) = envelope.event.frame() {
            self.frame = Some(frame.clone());
        }
        let account = self.execution.account();
        let ctx = Context {
            market: &envelope,
            account: &account,
            frame: self.frame.as_ref(),
            execution_events: &events,
        };
        let intents = self.strategy.on_event(&ctx)?;
        for intent in intents {
            self.record(Event::Intent(intent.clone()))?;
            match intent {
                Intent::Cancel(id) => {
                    let events = self.execution.cancel(id)?;
                    self.record_execution(events)?;
                }
                Intent::Submit(basket) => {
                    self.order_id = self
                        .order_id
                        .checked_add(1)
                        .ok_or_else(|| TauError::InvalidConfig("order ID overflow".into()))?;
                    let request = OrderRequest {
                        id: self.order_id,
                        decision_ns: envelope.time.received_ns,
                        basket,
                    };
                    // Re-read the account after each intent, including pending orders.
                    let account = self.execution.account();
                    let ctx = Context {
                        market: &envelope,
                        account: &account,
                        frame: self.frame.as_ref(),
                        execution_events: &events,
                    };
                    let decision = if envelope.event.frame().is_some() {
                        self.risk.check(&ctx, &request)
                    } else {
                        Err(TauError::RiskBreach(
                            "orders require an executable snapshot".into(),
                        ))
                    };
                    match decision {
                        Ok(()) => {
                            self.record(Event::OrderSubmitted(request.clone()))?;
                            let events = self.execution.submit(request)?;
                            self.record_execution(events)?;
                        }
                        Err(TauError::RiskBreach(reason)) => self.record(Event::RiskRejected {
                            id: request.id,
                            reason,
                        })?,
                        Err(e) => return Err(e),
                    }
                }
            }
        }
        Ok(Progress::Advanced)
    }
}
