use std::ops::Index;

use crate::error::TauError;

#[cfg(feature = "serde")]
mod nan_vec {
    use serde::{Deserialize, Deserializer, Serialize, Serializer};

    pub fn serialize<S>(values: &[f64], serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        values
            .iter()
            .map(|value| if value.is_nan() { None } else { Some(*value) })
            .collect::<Vec<_>>()
            .serialize(serializer)
    }

    pub fn deserialize<'de, D>(deserializer: D) -> Result<Vec<f64>, D::Error>
    where
        D: Deserializer<'de>,
    {
        Ok(Vec::<Option<f64>>::deserialize(deserializer)?
            .into_iter()
            .map(|value| value.unwrap_or(f64::NAN))
            .collect())
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct MarketSnapshot {
    pub ts_ns: i64,
    pub prices: Vec<f64>,
}

/// Strictly causal rolling window of prices per asset.
#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct PriceHistory {
    asset_count: usize,
    capacity: usize,
    len: usize,
    head: usize,
    #[cfg_attr(feature = "serde", serde(with = "nan_vec"))]
    data: Vec<f64>,
}

/// Zero-copy view of one asset's chronological prices in a [`PriceHistory`].
#[derive(Clone, Copy)]
pub struct PriceSeries<'a> {
    history: &'a PriceHistory,
    asset: usize,
}

impl PriceSeries<'_> {
    pub fn len(&self) -> usize {
        self.history.len
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn get(&self, index: usize) -> Option<&f64> {
        self.history
            .price_slot(self.asset, index)
            .map(|slot| &self.history.data[slot * self.history.asset_count + self.asset])
    }

    pub fn back(&self) -> Option<&f64> {
        self.len().checked_sub(1).and_then(|index| self.get(index))
    }
}

impl Index<usize> for PriceSeries<'_> {
    type Output = f64;

    fn index(&self, index: usize) -> &Self::Output {
        self.get(index)
            .unwrap_or_else(|| panic!("price history index {index} out of bounds"))
    }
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
            asset_count,
            capacity,
            len: 0,
            head: 0,
            data: vec![0.0; capacity * asset_count],
        })
    }

    pub fn push(&mut self, snapshot: &MarketSnapshot) -> Result<(), TauError> {
        if snapshot.prices.len() != self.asset_count {
            return Err(TauError::DimensionMismatch {
                expected: self.asset_count,
                actual: snapshot.prices.len(),
            });
        }
        for (idx, &price) in snapshot.prices.iter().enumerate() {
            if price.is_infinite() || (price.is_finite() && price <= 0.0) {
                return Err(TauError::InvalidMarketData(format!(
                    "non-positive or infinite price at asset index {idx}: {price}"
                )));
            }
        }
        let slot = if self.len < self.capacity {
            let slot = (self.head + self.len) % self.capacity;
            self.len += 1;
            slot
        } else {
            let slot = self.head;
            self.head = (self.head + 1) % self.capacity;
            slot
        };
        let start = slot * self.asset_count;
        for (asset, &price) in snapshot.prices.iter().enumerate() {
            self.data[start + asset] = price;
        }
        Ok(())
    }

    pub fn asset_count(&self) -> usize {
        self.asset_count
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn is_ready(&self) -> bool {
        self.len >= self.capacity
    }

    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// Returns the price at an asset and chronological window index.
    pub fn price(&self, asset: usize, index: usize) -> Option<f64> {
        let slot = self.price_slot(asset, index)?;
        Some(self.data[slot * self.asset_count + asset])
    }

    /// Returns a zero-copy view for each asset, oldest bar first.
    ///
    /// This compatibility accessor allocates only the small list of views; the
    /// price storage itself remains one contiguous ring buffer.
    pub fn series(&self) -> Vec<PriceSeries<'_>> {
        (0..self.asset_count)
            .map(|asset| PriceSeries {
                history: self,
                asset,
            })
            .collect()
    }

    fn price_slot(&self, asset: usize, index: usize) -> Option<usize> {
        if asset >= self.asset_count || index >= self.len {
            return None;
        }
        Some((self.head + index) % self.capacity)
    }

    #[cfg(feature = "serde")]
    pub(crate) fn snapshot_is_valid(&self) -> bool {
        self.asset_count > 0
            && self.capacity >= 2
            && self.len <= self.capacity
            && self.head < self.capacity
            && self.data.len() == self.capacity.saturating_mul(self.asset_count)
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
    pub annualised_volatility: f64,
    pub annualised_sortino: f64,
    pub cagr: f64,
    pub calmar: f64,
    pub max_drawdown: f64,
    pub avg_bar_turnover: f64,
    pub total_fees: f64,
    pub gross_market_pnl: f64,
    pub total_slippage: f64,
    pub total_commissions: f64,
    pub total_short_borrow: f64,
    pub total_cash_carry: f64,
    pub bar_count: usize,
    pub positive_bar_rate: f64,
}

/// Encapsulated accounting and mark-to-market state.
#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct PortfolioState {
    symbols: Vec<String>,
    starting_cash: f64,
    cash: f64,
    shares: Vec<f64>,
    #[cfg_attr(feature = "serde", serde(with = "nan_vec"))]
    last_prices: Vec<f64>,
    peak_nav: f64,
    max_drawdown: f64,
    last_marked_nav: f64,
    has_marked: bool,
    bar_count: usize,
    bar_returns: Vec<f64>,
    bar_excess_returns: Vec<f64>,
    active_returns: Vec<bool>,
    total_turnover: f64,
    active_turnover: f64,
    active_bar_count: usize,
    active_start_nav: Option<f64>,
    current_bar_active: bool,
    cash_rate_per_bar: f64,
    total_fees: f64,
    total_commissions: f64,
    total_slippage: f64,
    total_short_borrow: f64,
    total_cash_carry: f64,
    gross_market_pnl: f64,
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
            bar_excess_returns: Vec::new(),
            active_returns: Vec::new(),
            total_turnover: 0.0,
            active_turnover: 0.0,
            active_bar_count: 0,
            active_start_nav: None,
            current_bar_active: true,
            cash_rate_per_bar: 0.0,
            total_fees: 0.0,
            total_commissions: 0.0,
            total_slippage: 0.0,
            total_short_borrow: 0.0,
            total_cash_carry: 0.0,
            gross_market_pnl: 0.0,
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

    pub fn last_price(&self, asset_idx: usize) -> Option<f64> {
        self.last_prices
            .get(asset_idx)
            .copied()
            .filter(|price| price.is_finite() && *price > 0.0)
    }

    #[cfg(feature = "serde")]
    pub(crate) fn snapshot_is_valid(&self) -> bool {
        let n = self.symbols.len();
        n > 0
            && self.shares.len() == n
            && self.last_prices.len() == n
            && self.starting_cash.is_finite()
            && self.starting_cash > 0.0
            && self.cash.is_finite()
            && self.peak_nav.is_finite()
            && self.peak_nav > 0.0
            && self.max_drawdown.is_finite()
            && self.last_marked_nav.is_finite()
            && self.shares.iter().all(|value| value.is_finite())
            && self
                .last_prices
                .iter()
                .all(|price| price.is_finite() && (*price >= 0.0) || price.is_nan())
            && self.bar_returns.len() == self.bar_excess_returns.len()
            && self.bar_returns.len() == self.active_returns.len()
            && self.bar_returns.iter().all(|value| value.is_finite())
            && self
                .bar_excess_returns
                .iter()
                .all(|value| value.is_finite())
            && self.total_turnover.is_finite()
            && self.active_turnover.is_finite()
            && self.active_bar_count <= self.bar_count
            && self.total_commissions >= 0.0
            && self.total_short_borrow >= 0.0
            && self.cash_rate_per_bar.is_finite()
            && self.total_fees.is_finite()
            && self.total_commissions.is_finite()
            && self.total_slippage.is_finite()
            && self.total_short_borrow.is_finite()
            && self.total_cash_carry.is_finite()
            && self.gross_market_pnl.is_finite()
            && self
                .active_start_nav
                .is_none_or(|value| value.is_finite() && value > 0.0)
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
        self.set_market_prices_with_status(snapshot, true)?;
        self.finish_market_bar();
        Ok(())
    }

    pub(crate) fn set_market_prices_with_status(
        &mut self,
        snapshot: &MarketSnapshot,
        active: bool,
    ) -> Result<(), TauError> {
        if snapshot.prices.len() != self.symbols.len() {
            return Err(TauError::DimensionMismatch {
                expected: self.symbols.len(),
                actual: snapshot.prices.len(),
            });
        }
        for (idx, &price) in snapshot.prices.iter().enumerate() {
            if price.is_finite() {
                if price <= 0.0 {
                    return Err(TauError::InvalidMarketData(format!(
                        "non-positive price at asset index {idx}: {price}"
                    )));
                }
                if self.has_marked {
                    self.gross_market_pnl += self.shares[idx] * (price - self.last_prices[idx]);
                }
                self.last_prices[idx] = price;
            } else if !price.is_nan() {
                return Err(TauError::InvalidMarketData(format!(
                    "infinite price at asset index {idx}: {price}"
                )));
            } else if self.shares[idx].abs() > 1e-12 {
                return Err(TauError::InvalidMarketData(format!(
                    "asset index {idx} has a missing price while held; settle the delisting explicitly"
                )));
            }
        }
        self.current_bar_active = active;
        Ok(())
    }

    pub(crate) fn finish_market_bar(&mut self) {
        self.bar_count += 1;

        if self.current_bar_active {
            if self.active_start_nav.is_none() {
                self.active_start_nav = Some(if self.has_marked {
                    self.last_marked_nav
                } else {
                    self.starting_cash
                });
            }
            self.active_bar_count += 1;
        }

        let new_nav = self.nav();
        if self.has_marked && self.last_marked_nav > 0.0 {
            let bar_return = new_nav / self.last_marked_nav - 1.0;
            self.bar_returns.push(bar_return);
            self.bar_excess_returns
                .push(bar_return - self.cash_rate_per_bar);
            self.active_returns.push(self.current_bar_active);
        } else {
            self.has_marked = true;
        }
        self.last_marked_nav = new_nav;
        self.update_drawdown();
    }

    /// Converts target portfolio weights into concrete share orders, ignoring dust trades.
    pub fn diff_to_orders(
        &self,
        target_weights: &[f64],
        snapshot: &MarketSnapshot,
        min_trade_notional: f64,
    ) -> Result<Vec<Order>, TauError> {
        self.diff_to_orders_with_mask(target_weights, snapshot, min_trade_notional, None)
    }

    pub fn diff_to_orders_with_mask(
        &self,
        target_weights: &[f64],
        snapshot: &MarketSnapshot,
        min_trade_notional: f64,
        tradable_mask: Option<&[bool]>,
    ) -> Result<Vec<Order>, TauError> {
        if target_weights.len() != self.symbols.len() {
            return Err(TauError::DimensionMismatch {
                expected: self.symbols.len(),
                actual: target_weights.len(),
            });
        }
        if let Some(mask) = tradable_mask {
            if mask.len() != self.symbols.len() {
                return Err(TauError::DimensionMismatch {
                    expected: self.symbols.len(),
                    actual: mask.len(),
                });
            }
        }
        let nav = self.nav();
        if nav <= 0.0 {
            return Ok(Vec::new());
        }

        let mut orders = Vec::new();
        for i in 0..self.symbols.len() {
            let price = snapshot.prices[i];
            if !price.is_finite() || tradable_mask.is_some_and(|mask| !mask[i]) {
                continue;
            }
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
        self.apply_fill_inner(fill)?;
        self.update_drawdown();
        Ok(())
    }

    pub fn apply_fill_with_reference(
        &mut self,
        fill: &Fill,
        reference_price: f64,
    ) -> Result<(), TauError> {
        if !reference_price.is_finite() || reference_price <= 0.0 {
            return Err(TauError::InvalidMarketData(format!(
                "invalid reference price: {reference_price}"
            )));
        }
        self.apply_fill_inner(fill)?;
        self.total_slippage += match fill.side {
            Side::Buy => (fill.fill_price - reference_price) * fill.qty,
            Side::Sell => (reference_price - fill.fill_price) * fill.qty,
        };
        self.update_drawdown();
        Ok(())
    }

    pub(crate) fn apply_fill_deferred_with_reference(
        &mut self,
        fill: &Fill,
        reference_price: f64,
    ) -> Result<(), TauError> {
        if !reference_price.is_finite() || reference_price <= 0.0 {
            return Err(TauError::InvalidMarketData(format!(
                "invalid reference price: {reference_price}"
            )));
        }
        self.apply_fill_inner(fill)?;
        self.total_slippage += match fill.side {
            Side::Buy => (fill.fill_price - reference_price) * fill.qty,
            Side::Sell => (reference_price - fill.fill_price) * fill.qty,
        };
        Ok(())
    }

    fn apply_fill_inner(&mut self, fill: &Fill) -> Result<(), TauError> {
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
        self.total_commissions += fill.fee;
        let turnover = 0.5 * (fill.qty * fill.fill_price) / pre_nav;
        self.total_turnover += turnover;
        if self.current_bar_active {
            self.active_turnover += turnover;
        }
        Ok(())
    }

    /// Settles a held asset at an explicit delisting recovery price and removes it
    /// from the book. A zero price represents a total loss.
    pub fn settle_delisted(
        &mut self,
        asset_idx: usize,
        settlement_price: f64,
    ) -> Result<(), TauError> {
        if asset_idx >= self.symbols.len() {
            return Err(TauError::DimensionMismatch {
                expected: self.symbols.len(),
                actual: asset_idx + 1,
            });
        }
        if !settlement_price.is_finite() || settlement_price < 0.0 {
            return Err(TauError::InvalidMarketData(format!(
                "delisting settlement must be finite and non-negative, got {settlement_price}"
            )));
        }
        let shares = self.shares[asset_idx];
        if self.has_marked && self.last_prices[asset_idx] > 0.0 {
            self.gross_market_pnl += shares * (settlement_price - self.last_prices[asset_idx]);
        }
        self.cash += shares * settlement_price;
        self.shares[asset_idx] = 0.0;
        self.last_prices[asset_idx] = settlement_price;
        self.update_drawdown();
        Ok(())
    }

    /// Applies signed cash financing and short-borrow fee for one bar.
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
        self.cash_rate_per_bar = cash_rate_annual / bars_per_year;
        let cash_interest = self.cash * self.cash_rate_per_bar;
        let short_notional: f64 = self
            .shares
            .iter()
            .zip(&self.last_prices)
            .filter_map(|(&q, &p)| if q < 0.0 { Some((-q) * p) } else { None })
            .sum();
        let borrow_fee = short_notional * ((short_borrow_bps_annual * 1e-4) / bars_per_year);

        self.cash += cash_interest - borrow_fee;
        self.total_cash_carry += cash_interest;
        self.total_short_borrow += borrow_fee;
        self.total_fees += borrow_fee;
        self.update_drawdown();
        Ok(())
    }

    pub fn stats(&self, bars_per_year: f64) -> PerformanceStats {
        let final_nav = self.nav();
        let total_return = final_nav / self.starting_cash - 1.0;

        let active_raw: Vec<f64> = self
            .bar_returns
            .iter()
            .zip(&self.active_returns)
            .filter_map(|(&r, &active)| active.then_some(r))
            .collect();
        let active_excess: Vec<f64> = self
            .bar_excess_returns
            .iter()
            .zip(&self.active_returns)
            .filter_map(|(&r, &active)| active.then_some(r))
            .collect();
        let mean = |values: &[f64]| {
            if values.is_empty() {
                0.0
            } else {
                values.iter().sum::<f64>() / values.len() as f64
            }
        };
        let sample_std = |values: &[f64]| {
            if values.len() < 2 {
                return 0.0;
            }
            let avg = mean(values);
            (values.iter().map(|r| (r - avg).powi(2)).sum::<f64>() / (values.len() - 1) as f64)
                .sqrt()
        };
        let excess_mean = mean(&active_excess);
        let excess_std = sample_std(&active_excess);
        let annualised_sharpe = if excess_std > 1e-12 {
            excess_mean / excess_std * bars_per_year.sqrt()
        } else {
            0.0
        };
        let downside_rms = if active_excess.is_empty() {
            0.0
        } else {
            (active_excess
                .iter()
                .map(|r| r.min(0.0).powi(2))
                .sum::<f64>()
                / active_excess.len() as f64)
                .sqrt()
        };
        let annualised_sortino = if downside_rms > 1e-12 {
            excess_mean / downside_rms * bars_per_year.sqrt()
        } else {
            0.0
        };
        let annualised_volatility = sample_std(&active_raw) * bars_per_year.sqrt();
        let cagr = match (self.active_start_nav, self.active_bar_count) {
            (Some(start), count) if start > 0.0 && count > 0 && final_nav > 0.0 => {
                (final_nav / start).powf(bars_per_year / count as f64) - 1.0
            }
            _ => 0.0,
        };
        let calmar = if self.max_drawdown > 1e-12 {
            cagr / self.max_drawdown
        } else {
            0.0
        };
        let positive_bar_rate = if active_raw.is_empty() {
            0.0
        } else {
            active_raw.iter().filter(|&&r| r > 0.0).count() as f64 / active_raw.len() as f64
        };
        let avg_bar_turnover = if self.active_bar_count > 0 {
            self.active_turnover / self.active_bar_count as f64
        } else {
            0.0
        };

        PerformanceStats {
            final_nav,
            total_return,
            annualised_sharpe,
            annualised_volatility,
            annualised_sortino,
            cagr,
            calmar,
            max_drawdown: self.max_drawdown,
            avg_bar_turnover,
            total_fees: self.total_fees,
            gross_market_pnl: self.gross_market_pnl,
            total_slippage: self.total_slippage,
            total_commissions: self.total_commissions,
            total_short_borrow: self.total_short_borrow,
            total_cash_carry: self.total_cash_carry,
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
