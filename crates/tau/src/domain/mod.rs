use std::collections::VecDeque;

use crate::error::TauError;

#[derive(Debug, Clone, PartialEq)]
pub struct MarketSnapshot {
    pub ts_ns: i64,
    pub prices: Vec<f64>,
}

/// Strictly causal rolling window of prices per asset.
#[derive(Debug, Clone)]
pub struct PriceHistory {
    capacity: usize,
    series: Vec<VecDeque<f64>>,
}

impl PriceHistory {
    pub fn new(asset_count: usize, capacity: usize) -> Result<Self, TauError> {
        if asset_count == 0 {
            return Err(TauError::InvalidConfig(
                "asset_count must be greater than 0".into(),
            ));
        }
        if capacity < 2 {
            return Err(TauError::InvalidConfig(
                "history capacity must be at least 2".into(),
            ));
        }
        Ok(Self {
            capacity,
            series: vec![VecDeque::with_capacity(capacity); asset_count],
        })
    }

    pub fn push(&mut self, snapshot: &MarketSnapshot) -> Result<(), TauError> {
        if snapshot.prices.len() != self.series.len() {
            return Err(TauError::DimensionMismatch {
                expected: self.series.len(),
                actual: snapshot.prices.len(),
            });
        }
        for (idx, &price) in snapshot.prices.iter().enumerate() {
            if !price.is_finite() || price <= 0.0 {
                return Err(TauError::InvalidMarketData(format!(
                    "non-positive or non-finite price at asset index {idx}: {price}"
                )));
            }
        }
        for (dq, &price) in self.series.iter_mut().zip(&snapshot.prices) {
            if dq.len() == self.capacity {
                dq.pop_front();
            }
            dq.push_back(price);
        }
        Ok(())
    }

    pub fn asset_count(&self) -> usize {
        self.series.len()
    }

    pub fn len(&self) -> usize {
        self.series.first().map_or(0, VecDeque::len)
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn is_ready(&self) -> bool {
        self.len() >= self.capacity
    }

    pub fn series(&self) -> &[VecDeque<f64>] {
        &self.series
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Side {
    Buy,
    Sell,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Order {
    pub asset_idx: usize,
    pub side: Side,
    pub qty: f64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Fill {
    pub asset_idx: usize,
    pub side: Side,
    pub qty: f64,
    pub fill_price: f64,
    pub fee: f64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct PerformanceStats {
    pub final_nav: f64,
    pub total_return: f64,
    pub annualised_sharpe: f64,
    pub max_drawdown: f64,
    pub avg_bar_turnover: f64,
    pub total_fees: f64,
    pub bar_count: usize,
    pub positive_bar_rate: f64,
}

/// Encapsulated accounting and mark-to-market state.
#[derive(Debug, Clone)]
pub struct PortfolioState {
    symbols: Vec<String>,
    starting_cash: f64,
    cash: f64,
    shares: Vec<f64>,
    last_prices: Vec<f64>,
    peak_nav: f64,
    max_drawdown: f64,
    last_marked_nav: f64,
    has_marked: bool,
    bar_count: usize,
    bar_returns: Vec<f64>,
    total_turnover: f64,
    total_fees: f64,
}

impl PortfolioState {
    pub fn new(starting_cash: f64, symbols: Vec<String>) -> Result<Self, TauError> {
        if !starting_cash.is_finite() || starting_cash <= 0.0 {
            return Err(TauError::InvalidConfig(
                "starting_cash must be finite and positive".into(),
            ));
        }
        if symbols.is_empty() {
            return Err(TauError::InvalidConfig(
                "symbols universe cannot be empty".into(),
            ));
        }
        let n = symbols.len();
        Ok(Self {
            symbols,
            starting_cash,
            cash: starting_cash,
            shares: vec![0.0; n],
            last_prices: vec![0.0; n],
            peak_nav: starting_cash,
            max_drawdown: 0.0,
            last_marked_nav: starting_cash,
            has_marked: false,
            bar_count: 0,
            bar_returns: Vec::new(),
            total_turnover: 0.0,
            total_fees: 0.0,
        })
    }

    pub fn asset_count(&self) -> usize {
        self.symbols.len()
    }

    pub fn symbols(&self) -> &[String] {
        &self.symbols
    }

    pub fn cash(&self) -> f64 {
        self.cash
    }

    pub fn shares(&self) -> &[f64] {
        &self.shares
    }

    pub fn nav(&self) -> f64 {
        let positions_val: f64 = self
            .shares
            .iter()
            .zip(&self.last_prices)
            .map(|(q, p)| q * p)
            .sum();
        self.cash + positions_val
    }

    pub fn current_weights(&self) -> Vec<f64> {
        let nav = self.nav();
        if nav <= 0.0 {
            return vec![0.0; self.symbols.len()];
        }
        self.shares
            .iter()
            .zip(&self.last_prices)
            .map(|(q, p)| (q * p) / nav)
            .collect()
    }

    pub fn current_drawdown(&self) -> f64 {
        if self.peak_nav <= 0.0 {
            return 0.0;
        }
        ((self.peak_nav - self.nav()) / self.peak_nav).max(0.0)
    }

    pub fn mark_to_market(&mut self, snapshot: &MarketSnapshot) -> Result<(), TauError> {
        if snapshot.prices.len() != self.symbols.len() {
            return Err(TauError::DimensionMismatch {
                expected: self.symbols.len(),
                actual: snapshot.prices.len(),
            });
        }
        self.last_prices.copy_from_slice(&snapshot.prices);
        self.bar_count += 1;

        let new_nav = self.nav();
        if self.has_marked {
            if self.last_marked_nav > 0.0 {
                self.bar_returns.push(new_nav / self.last_marked_nav - 1.0);
            }
        } else {
            self.has_marked = true;
        }
        self.last_marked_nav = new_nav;
        self.update_drawdown();
        Ok(())
    }

    /// Converts target portfolio weights into concrete share orders, ignoring dust trades.
    pub fn diff_to_orders(
        &self,
        target_weights: &[f64],
        snapshot: &MarketSnapshot,
        min_trade_notional: f64,
    ) -> Result<Vec<Order>, TauError> {
        if target_weights.len() != self.symbols.len() {
            return Err(TauError::DimensionMismatch {
                expected: self.symbols.len(),
                actual: target_weights.len(),
            });
        }
        let nav = self.nav();
        if nav <= 0.0 {
            return Ok(Vec::new());
        }

        let mut orders = Vec::new();
        for i in 0..self.symbols.len() {
            let price = snapshot.prices[i];
            let target_notional = target_weights[i] * nav;
            let current_notional = self.shares[i] * price;
            let delta = target_notional - current_notional;

            if delta.abs() >= min_trade_notional {
                orders.push(Order {
                    asset_idx: i,
                    side: if delta > 0.0 { Side::Buy } else { Side::Sell },
                    qty: delta.abs() / price,
                });
            }
        }
        Ok(orders)
    }

    pub fn apply_fill(&mut self, fill: &Fill) -> Result<(), TauError> {
        if fill.asset_idx >= self.symbols.len() {
            return Err(TauError::DimensionMismatch {
                expected: self.symbols.len(),
                actual: fill.asset_idx + 1,
            });
        }
        if !fill.qty.is_finite() || fill.qty <= 0.0 {
            return Err(TauError::BrokerError(format!(
                "invalid fill quantity: {}",
                fill.qty
            )));
        }
        if !fill.fill_price.is_finite() || fill.fill_price <= 0.0 {
            return Err(TauError::BrokerError(format!(
                "invalid fill price: {}",
                fill.fill_price
            )));
        }
        if !fill.fee.is_finite() || fill.fee < 0.0 {
            return Err(TauError::BrokerError(format!(
                "invalid fill fee: {}",
                fill.fee
            )));
        }

        let pre_nav = self.nav().max(1e-9);
        let signed_qty = match fill.side {
            Side::Buy => fill.qty,
            Side::Sell => -fill.qty,
        };

        self.cash -= signed_qty * fill.fill_price + fill.fee;
        self.shares[fill.asset_idx] += signed_qty;
        self.total_fees += fill.fee;
        self.total_turnover += (fill.qty * fill.fill_price) / pre_nav;
        self.update_drawdown();
        Ok(())
    }

    /// Applies one bar of cash interest (on positive cash) and short-borrow fee
    /// (on the absolute market value of short positions).
    pub fn apply_carry(
        &mut self,
        cash_rate_annual: f64,
        short_borrow_bps_annual: f64,
        bars_per_year: f64,
    ) -> Result<(), TauError> {
        if !cash_rate_annual.is_finite()
            || !short_borrow_bps_annual.is_finite()
            || short_borrow_bps_annual < 0.0
            || !bars_per_year.is_finite()
            || bars_per_year <= 0.0
        {
            return Err(TauError::InvalidConfig(
                "carry parameters must be finite with short_borrow_bps_annual >= 0 and bars_per_year > 0"
                    .into(),
            ));
        }
        if cash_rate_annual == 0.0 && short_borrow_bps_annual == 0.0 {
            return Ok(());
        }

        let cash_interest = self.cash.max(0.0) * (cash_rate_annual / bars_per_year);
        let short_notional: f64 = self
            .shares
            .iter()
            .zip(&self.last_prices)
            .filter_map(|(&q, &p)| if q < 0.0 { Some((-q) * p) } else { None })
            .sum();
        let borrow_fee = short_notional * ((short_borrow_bps_annual * 1e-4) / bars_per_year);

        self.cash += cash_interest - borrow_fee;
        self.total_fees += borrow_fee;
        self.update_drawdown();
        Ok(())
    }

    pub fn stats(&self, bars_per_year: f64) -> PerformanceStats {
        let final_nav = self.nav();
        let total_return = final_nav / self.starting_cash - 1.0;

        let (annualised_sharpe, positive_bar_rate) = if self.bar_returns.len() >= 2 {
            let n = self.bar_returns.len() as f64;
            let mean = self.bar_returns.iter().sum::<f64>() / n;
            let var = self
                .bar_returns
                .iter()
                .map(|r| (r - mean).powi(2))
                .sum::<f64>()
                / (n - 1.0);
            let std = var.sqrt();
            let sharpe = if std > 1e-12 {
                (mean / std) * bars_per_year.sqrt()
            } else {
                0.0
            };
            let pos = self.bar_returns.iter().filter(|&&r| r > 0.0).count() as f64 / n;
            (sharpe, pos)
        } else {
            (0.0, 0.0)
        };

        let avg_bar_turnover = if self.bar_count > 0 {
            self.total_turnover / self.bar_count as f64
        } else {
            0.0
        };

        PerformanceStats {
            final_nav,
            total_return,
            annualised_sharpe,
            max_drawdown: self.max_drawdown,
            avg_bar_turnover,
            total_fees: self.total_fees,
            bar_count: self.bar_count,
            positive_bar_rate,
        }
    }

    fn update_drawdown(&mut self) {
        let nav = self.nav();
        if nav > self.peak_nav {
            self.peak_nav = nav;
        }
        if self.peak_nav > 0.0 {
            let dd = (self.peak_nav - nav) / self.peak_nav;
            if dd > self.max_drawdown {
                self.max_drawdown = dd;
            }
        }
    }
}
