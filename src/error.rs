use std::error::Error;
use std::fmt;

#[derive(Debug, Clone, PartialEq)]
pub enum TauError {
    InvalidConfig(String),
    DimensionMismatch { expected: usize, actual: usize },
    InvalidMarketData(String), 
    RiskBreach(String), 
    FeedError(String), 
    BrokerError(String),
}

impl fmt::Display for TauError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidConfig(msg) => write!(f, "invalid configuration: {msg}"),
            Self::DimensionMismatch { expected, actual } => {
                write!(f, "dimension mismatch: expected {expected}, got {actual}")
            }
            Self::InvalidMarketData(msg) => write!(f, "invalid market data: {msg}"),
            Self::RiskBreach(msg) => write!(f, "risk limit breached: {msg}"),
            Self::FeedError(msg) => write!(f, "data feed error: {msg}"),
            Self::BrokerError(msg) => write!(f, "broker execution error: {msg}"),
        }
    }
}

impl Error for TauError {}
