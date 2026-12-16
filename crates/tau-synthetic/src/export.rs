//! Streaming CSV interchange for Python research. No hidden state is exported.
use crate::{MarketFrame, OptionKind};
use std::io::{self, Write};

pub struct CsvExporter<M: Write, Q: Write, S: Write> {
    market: M,
    quotes: Q,
    settlements: S,
}

fn kind_name(kind: OptionKind) -> &'static str {
    match kind {
        OptionKind::Call => "call",
        OptionKind::Put => "put",
    }
}

impl<M: Write, Q: Write, S: Write> CsvExporter<M, Q, S> {
    pub fn new(mut market: M, mut quotes: Q, mut settlements: S) -> io::Result<Self> {
        writeln!(market, "path_id,step,ts_ns,spot,rate,dividend_yield")?;
        writeln!(
            quotes,
            "path_id,step,ts_ns,contract_id,listed_step,expiry_step,expiry_ts_ns,strike,kind,multiplier,bid,ask,bid_size,ask_size"
        )?;
        writeln!(
            settlements,
            "path_id,step,ts_ns,contract_id,listed_step,expiry_step,expiry_ts_ns,strike,kind,multiplier,payoff"
        )?;
        Ok(Self {
            market,
            quotes,
            settlements,
        })
    }

    pub fn write_frame(&mut self, frame: &MarketFrame) -> io::Result<()> {
        writeln!(
            self.market,
            "{},{},{},{},{},{}",
            frame.path_id, frame.step, frame.ts_ns, frame.spot, frame.rate, frame.dividend_yield
        )?;
        for q in &frame.quotes {
            let c = q.contract;
            writeln!(
                self.quotes,
                "{},{},{},{},{},{},{},{},{},{},{},{},{},{}",
                frame.path_id,
                frame.step,
                frame.ts_ns,
                c.id,
                c.listed_step,
                c.expiry_step,
                c.expiry_ts_ns,
                c.strike,
                kind_name(c.kind),
                c.multiplier,
                q.bid,
                q.ask,
                q.bid_size,
                q.ask_size
            )?;
        }
        for s in &frame.settlements {
            let c = s.contract;
            writeln!(
                self.settlements,
                "{},{},{},{},{},{},{},{},{},{},{}",
                frame.path_id,
                frame.step,
                frame.ts_ns,
                c.id,
                c.listed_step,
                c.expiry_step,
                c.expiry_ts_ns,
                c.strike,
                kind_name(c.kind),
                c.multiplier,
                s.payoff
            )?;
        }
        Ok(())
    }

    pub fn flush(&mut self) -> io::Result<()> {
        self.market.flush()?;
        self.quotes.flush()?;
        self.settlements.flush()
    }
}
