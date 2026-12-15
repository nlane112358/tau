use std::collections::VecDeque;

use numpy::ndarray::Axis;
use numpy::{PyArray1, PyArray2, PyReadonlyArray1, PyReadonlyArrayDyn};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyModule};
use tau_core::prelude::*;

fn to_py_err(error: TauError) -> PyErr {
    let message = error.to_string();
    match error {
        TauError::InvalidConfig(_)
        | TauError::DimensionMismatch { .. }
        | TauError::InvalidMarketData(_) => PyValueError::new_err(message),
        TauError::RiskBreach(_) | TauError::FeedError(_) | TauError::BrokerError(_) => {
            PyRuntimeError::new_err(message)
        }
    }
}

struct VecFeed {
    snapshots: VecDeque<MarketSnapshot>,
}

impl DataFeed for VecFeed {
    fn next_snapshot(&mut self) -> Result<Option<MarketSnapshot>, TauError> {
        Ok(self.snapshots.pop_front())
    }
}

fn rows_from_numpy(prices: &PyReadonlyArrayDyn<'_, f64>) -> PyResult<Vec<Vec<f64>>> {
    let values = prices.as_array();
    let dimensions = values.ndim();
    if dimensions != 1 && dimensions != 2 {
        return Err(PyValueError::new_err(
            "prices must be a one-dimensional series or two-dimensional bar-by-asset matrix",
        ));
    }
    let shape = values.shape();
    let (bar_count, asset_count) = if dimensions == 1 {
        (shape[0], 1)
    } else {
        (shape[0], shape[1])
    };
    if bar_count == 0 || asset_count == 0 {
        return Err(PyValueError::new_err(
            "prices must contain at least one bar and one asset",
        ));
    }

    let mut rows = Vec::with_capacity(bar_count);
    if dimensions == 1 {
        for (bar, &price) in values.iter().enumerate() {
            if !price.is_finite() || price <= 0.0 {
                return Err(PyValueError::new_err(format!(
                    "price at bar {bar}, asset 0 must be finite and positive"
                )));
            }
            rows.push(vec![price]);
        }
    } else {
        for bar in 0..bar_count {
            let row = values.index_axis(Axis(0), bar);
            let mut row_prices = Vec::with_capacity(asset_count);
            for (asset, &price) in row.iter().enumerate() {
                if !price.is_finite() || price <= 0.0 {
                    return Err(PyValueError::new_err(format!(
                        "price at bar {bar}, asset {asset} must be finite and positive"
                    )));
                }
                row_prices.push(price);
            }
            rows.push(row_prices);
        }
    }
    Ok(rows)
}

#[pyclass(eq, eq_int, from_py_object, name = "Side")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PySide {
    Buy,
    Sell,
}

impl From<Side> for PySide {
    fn from(side: Side) -> Self {
        match side {
            Side::Buy => Self::Buy,
            Side::Sell => Self::Sell,
        }
    }
}

impl From<PySide> for Side {
    fn from(side: PySide) -> Self {
        match side {
            PySide::Buy => Self::Buy,
            PySide::Sell => Self::Sell,
        }
    }
}

#[pyclass(eq, eq_int, from_py_object, name = "KillSwitchMode")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PyKillSwitchMode {
    Flatten,
    Halt,
}

impl From<PyKillSwitchMode> for KillSwitchMode {
    fn from(mode: PyKillSwitchMode) -> Self {
        match mode {
            PyKillSwitchMode::Flatten => Self::Flatten,
            PyKillSwitchMode::Halt => Self::Halt,
        }
    }
}

#[derive(Clone, Copy)]
enum SignalSpec {
    ShortTermReversion { weight: f64, lookback: usize },
    VolAdjustedZScore { weight: f64, window: usize },
    MediumTermDrift { weight: f64, lookback: usize },
}

#[pyclass(name = "SignalSet")]
#[derive(Clone)]
struct PySignalSet {
    z_clip: f64,
    specs: Vec<SignalSpec>,
}

impl PySignalSet {
    fn build_blender(&self) -> Result<SignalBlender, TauError> {
        let mut blender = SignalBlender::new(self.z_clip)?;
        for &spec in &self.specs {
            blender = match spec {
                SignalSpec::ShortTermReversion { weight, lookback } => {
                    blender.add_signal(weight, ShortTermReversion::new(lookback)?)
                }
                SignalSpec::VolAdjustedZScore { weight, window } => {
                    blender.add_signal(weight, VolAdjustedZScore::new(window)?)
                }
                SignalSpec::MediumTermDrift { weight, lookback } => {
                    blender.add_signal(weight, MediumTermDrift::new(lookback)?)
                }
            };
        }
        Ok(blender)
    }
}

#[pymethods]
impl PySignalSet {
    #[new]
    #[pyo3(signature = (z_clip=3.0))]
    fn new(z_clip: f64) -> PyResult<Self> {
        let _ = SignalBlender::new(z_clip).map_err(to_py_err)?;
        Ok(Self {
            z_clip,
            specs: Vec::new(),
        })
    }

    #[pyo3(signature = (weight, lookback=2))]
    fn add_short_reversion(&mut self, weight: f64, lookback: usize) -> PyResult<()> {
        validate_signal_weight(weight)?;
        let _ = ShortTermReversion::new(lookback).map_err(to_py_err)?;
        self.specs
            .push(SignalSpec::ShortTermReversion { weight, lookback });
        Ok(())
    }

    #[pyo3(signature = (weight, window=15))]
    fn add_vol_zscore(&mut self, weight: f64, window: usize) -> PyResult<()> {
        validate_signal_weight(weight)?;
        let _ = VolAdjustedZScore::new(window).map_err(to_py_err)?;
        self.specs
            .push(SignalSpec::VolAdjustedZScore { weight, window });
        Ok(())
    }

    #[pyo3(signature = (weight, lookback=30))]
    fn add_medium_drift(&mut self, weight: f64, lookback: usize) -> PyResult<()> {
        validate_signal_weight(weight)?;
        let _ = MediumTermDrift::new(lookback).map_err(to_py_err)?;
        self.specs
            .push(SignalSpec::MediumTermDrift { weight, lookback });
        Ok(())
    }

    fn __len__(&self) -> usize {
        self.specs.len()
    }
}

fn validate_signal_weight(weight: f64) -> PyResult<()> {
    if !weight.is_finite() {
        return Err(PyValueError::new_err("signal weight must be finite"));
    }
    Ok(())
}

#[pyclass(get_all, set_all, name = "OptimiserConfig")]
#[derive(Clone, Debug)]
struct PyOptimiserConfig {
    risk_aversion: f64,
    expected_ic: f64,
    tc_bps: f64,
    max_single_weight: f64,
    max_gross_leverage: f64,
    vol_window: usize,
    vol_floor: f64,
}

impl PyOptimiserConfig {
    fn build_optimiser(&self) -> Result<L1NeutralOptimiser<DiagonalVolModel>, TauError> {
        if !self.risk_aversion.is_finite()
            || !self.expected_ic.is_finite()
            || !self.tc_bps.is_finite()
            || !self.max_single_weight.is_finite()
            || !self.max_gross_leverage.is_finite()
        {
            return Err(TauError::InvalidConfig(
                "optimiser settings must be finite".into(),
            ));
        }
        let risk_model = DiagonalVolModel::new(self.vol_window, self.vol_floor)?;
        L1NeutralOptimiser::new(
            L1NeutralConfig {
                risk_aversion: self.risk_aversion,
                expected_ic: self.expected_ic,
                tc_bps: self.tc_bps,
                max_single_weight: self.max_single_weight,
                max_gross_leverage: self.max_gross_leverage,
            },
            risk_model,
        )
    }
}

#[pymethods]
impl PyOptimiserConfig {
    #[new]
    #[pyo3(signature = (
        risk_aversion=4.0,
        expected_ic=0.05,
        tc_bps=2.0,
        max_single_weight=0.15,
        max_gross_leverage=2.0,
        vol_window=20,
        vol_floor=1e-4,
    ))]
    fn new(
        risk_aversion: f64,
        expected_ic: f64,
        tc_bps: f64,
        max_single_weight: f64,
        max_gross_leverage: f64,
        vol_window: usize,
        vol_floor: f64,
    ) -> PyResult<Self> {
        let config = Self {
            risk_aversion,
            expected_ic,
            tc_bps,
            max_single_weight,
            max_gross_leverage,
            vol_window,
            vol_floor,
        };
        let _ = config.build_optimiser().map_err(to_py_err)?;
        Ok(config)
    }
}

#[pyclass(get_all, set_all, name = "RiskConfig")]
#[derive(Clone, Debug)]
struct PyRiskConfig {
    max_drawdown: f64,
    max_single_weight: f64,
    max_gross_leverage: f64,
    max_net_exposure: f64,
    mode: PyKillSwitchMode,
}

impl PyRiskConfig {
    fn build_guard(&self) -> Result<RiskGuard, TauError> {
        if !self.max_drawdown.is_finite()
            || !self.max_single_weight.is_finite()
            || !self.max_gross_leverage.is_finite()
            || !self.max_net_exposure.is_finite()
        {
            return Err(TauError::InvalidConfig("risk limits must be finite".into()));
        }
        RiskGuard::new(
            RiskLimits {
                max_drawdown: self.max_drawdown,
                max_single_weight: self.max_single_weight,
                max_gross_leverage: self.max_gross_leverage,
                max_net_exposure: self.max_net_exposure,
            },
            self.mode.into(),
        )
    }
}

#[pymethods]
impl PyRiskConfig {
    #[new]
    #[pyo3(signature = (
        max_drawdown=0.05,
        max_single_weight=0.15,
        max_gross_leverage=2.0,
        max_net_exposure=0.02,
        mode=None,
    ))]
    fn new(
        max_drawdown: f64,
        max_single_weight: f64,
        max_gross_leverage: f64,
        max_net_exposure: f64,
        mode: Option<PyRef<'_, PyKillSwitchMode>>,
    ) -> PyResult<Self> {
        let config = Self {
            max_drawdown,
            max_single_weight,
            max_gross_leverage,
            max_net_exposure,
            mode: mode
                .map(|value| *value)
                .unwrap_or(PyKillSwitchMode::Flatten),
        };
        let _ = config.build_guard().map_err(to_py_err)?;
        Ok(config)
    }
}

#[pyclass(get_all, name = "Order")]
#[derive(Clone, Debug)]
struct PyOrder {
    asset_idx: usize,
    symbol: String,
    side: PySide,
    qty: f64,
}

#[pymethods]
impl PyOrder {
    fn __repr__(&self) -> String {
        format!(
            "Order(symbol='{}', side={:?}, qty={:.4})",
            self.symbol, self.side, self.qty
        )
    }
}

#[pyclass(get_all, name = "PerformanceStats")]
#[derive(Clone, Debug)]
struct PyPerformanceStats {
    final_nav: f64,
    total_return: f64,
    annualised_sharpe: f64,
    max_drawdown: f64,
    avg_bar_turnover: f64,
    total_fees: f64,
    bar_count: usize,
    positive_bar_rate: f64,
}

impl From<PerformanceStats> for PyPerformanceStats {
    fn from(stats: PerformanceStats) -> Self {
        Self {
            final_nav: stats.final_nav,
            total_return: stats.total_return,
            annualised_sharpe: stats.annualised_sharpe,
            max_drawdown: stats.max_drawdown,
            avg_bar_turnover: stats.avg_bar_turnover,
            total_fees: stats.total_fees,
            bar_count: stats.bar_count,
            positive_bar_rate: stats.positive_bar_rate,
        }
    }
}

#[pymethods]
impl PyPerformanceStats {
    fn __repr__(&self) -> String {
        format!(
            "PerformanceStats(nav={:.2}, return={:.2}%, sharpe={:.2}, max_dd={:.2}%, turnover={:.2}x)",
            self.final_nav,
            self.total_return * 100.0,
            self.annualised_sharpe,
            self.max_drawdown * 100.0,
            self.avg_bar_turnover,
        )
    }
}

#[pyclass(name = "BacktestResult")]
struct PyBacktestResult {
    stats: PyPerformanceStats,
    flatten_events: u64,
    nav_curve: Vec<f64>,
    drawdown_curve: Vec<f64>,
    returns: Vec<f64>,
    weights: Vec<Vec<f64>>,
}

#[pymethods]
impl PyBacktestResult {
    #[getter]
    fn stats(&self) -> PyPerformanceStats {
        self.stats.clone()
    }

    #[getter]
    fn flatten_events(&self) -> u64 {
        self.flatten_events
    }

    fn nav_curve<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_vec(py, self.nav_curve.clone())
    }

    fn drawdown_curve<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_vec(py, self.drawdown_curve.clone())
    }

    fn return_curve<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_vec(py, self.returns.clone())
    }

    fn weights<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        PyArray2::from_vec2(py, &self.weights)
            .map_err(|error| PyRuntimeError::new_err(error.to_string()))
    }

    fn __repr__(&self) -> String {
        format!(
            "BacktestResult({}, flattens={})",
            self.stats.__repr__(),
            self.flatten_events
        )
    }
}

struct SimBroker {
    slippage_bps: f64,
    commission_bps: f64,
}

impl Broker for SimBroker {
    fn submit_orders(
        &mut self,
        orders: &[Order],
        snapshot: &MarketSnapshot,
    ) -> Result<Vec<Fill>, TauError> {
        let slippage = self.slippage_bps * 1e-4;
        let commission = self.commission_bps * 1e-4;
        Ok(orders
            .iter()
            .map(|order| {
                let mid = snapshot.prices[order.asset_idx];
                let fill_price = match order.side {
                    Side::Buy => mid * (1.0 + slippage),
                    Side::Sell => mid * (1.0 - slippage),
                };
                Fill {
                    asset_idx: order.asset_idx,
                    side: order.side,
                    qty: order.qty,
                    fill_price,
                    fee: order.qty * fill_price * commission,
                }
            })
            .collect())
    }
}

#[pyfunction]
#[pyo3(signature = (
    symbols,
    timestamps,
    prices,
    signals,
    optimiser,
    risk,
    starting_cash=100_000.0,
    slippage_bps=2.0,
    commission_bps=0.0,
    min_trade_notional=50.0,
    bars_per_year=252.0,
))]
#[allow(clippy::too_many_arguments)]
fn run_backtest(
    py: Python<'_>,
    symbols: Vec<String>,
    timestamps: PyReadonlyArray1<'_, i64>,
    prices: PyReadonlyArrayDyn<'_, f64>,
    signals: PyRef<'_, PySignalSet>,
    optimiser: PyRef<'_, PyOptimiserConfig>,
    risk: PyRef<'_, PyRiskConfig>,
    starting_cash: f64,
    slippage_bps: f64,
    commission_bps: f64,
    min_trade_notional: f64,
    bars_per_year: f64,
) -> PyResult<PyBacktestResult> {
    let rows = rows_from_numpy(&prices)?;
    let bar_count = rows.len();
    let asset_count = rows[0].len();
    let snapshots = {
        let timestamp_values = timestamps.as_array();
        if timestamp_values.len() != bar_count {
            return Err(PyValueError::new_err(format!(
                "timestamps length ({}) does not match prices rows ({bar_count})",
                timestamp_values.len()
            )));
        }
        if symbols.len() != asset_count {
            return Err(PyValueError::new_err(format!(
                "symbols length ({}) does not match prices columns ({asset_count})",
                symbols.len()
            )));
        }

        timestamp_values
            .iter()
            .copied()
            .zip(rows)
            .map(|(ts_ns, prices)| MarketSnapshot { ts_ns, prices })
            .collect::<VecDeque<_>>()
    };
    drop(timestamps);
    drop(prices);

    if symbols.iter().any(|symbol| symbol.trim().is_empty()) {
        return Err(PyValueError::new_err("symbols must not be empty"));
    }
    if !starting_cash.is_finite() || starting_cash <= 0.0 {
        return Err(PyValueError::new_err(
            "starting_cash must be finite and positive",
        ));
    }
    if !slippage_bps.is_finite()
        || slippage_bps < 0.0
        || slippage_bps >= 10_000.0
        || !commission_bps.is_finite()
        || commission_bps < 0.0
    {
        return Err(PyValueError::new_err(
            "slippage and commission must be finite and non-negative, with slippage below 10,000 bps",
        ));
    }
    if !min_trade_notional.is_finite() || min_trade_notional <= 0.0 {
        return Err(PyValueError::new_err(
            "min_trade_notional must be finite and positive",
        ));
    }
    if !bars_per_year.is_finite() || bars_per_year <= 0.0 {
        return Err(PyValueError::new_err(
            "bars_per_year must be finite and positive",
        ));
    }

    let blender = signals.build_blender().map_err(to_py_err)?;
    let built_optimiser = optimiser.build_optimiser().map_err(to_py_err)?;
    let risk_guard = risk.build_guard().map_err(to_py_err)?;
    let portfolio = PortfolioState::new(starting_cash, symbols).map_err(to_py_err)?;
    let engine_config = EngineConfig {
        min_trade_notional,
        bars_per_year,
    };
    drop(signals);
    drop(optimiser);
    drop(risk);

    let (stats, nav_curve, drawdown_curve, returns, weights, flatten_events) = py
        .detach(move || -> Result<_, TauError> {
            let feed = VecFeed { snapshots };
            let broker = SimBroker {
                slippage_bps,
                commission_bps,
            };
            let mut engine = TradingEngine::new(
                feed,
                broker,
                blender,
                built_optimiser,
                risk_guard,
                portfolio,
                engine_config,
            )?;

            let mut nav_curve = Vec::with_capacity(bar_count);
            let mut drawdown_curve = Vec::with_capacity(bar_count);
            let mut returns = Vec::with_capacity(bar_count);
            let mut weights = Vec::with_capacity(bar_count);
            let mut previous_nav = starting_cash;
            while engine.step()? {
                let portfolio = engine.portfolio();
                let nav = portfolio.nav();
                nav_curve.push(nav);
                returns.push(nav / previous_nav - 1.0);
                drawdown_curve.push(portfolio.current_drawdown());
                weights.push(portfolio.current_weights());
                previous_nav = nav;
            }

            let stats = engine.portfolio().stats(bars_per_year);
            let flatten_events = engine.flatten_events();
            Ok((
                stats,
                nav_curve,
                drawdown_curve,
                returns,
                weights,
                flatten_events,
            ))
        })
        .map_err(to_py_err)?;

    Ok(PyBacktestResult {
        stats: stats.into(),
        flatten_events,
        nav_curve,
        drawdown_curve,
        returns,
        weights,
    })
}

struct PriceFeatures {
    log_returns: Vec<Vec<f64>>,
    momentum: Vec<Vec<f64>>,
    realised_volatility: Vec<Vec<f64>>,
}

fn calculate_price_features(rows: Vec<Vec<f64>>, window: usize) -> PriceFeatures {
    let bar_count = rows.len();
    let asset_count = rows[0].len();
    let mut log_returns = vec![vec![0.0; asset_count]; bar_count];
    for bar in 1..bar_count {
        for asset in 0..asset_count {
            log_returns[bar][asset] = (rows[bar][asset] / rows[bar - 1][asset]).ln();
        }
    }

    let mut momentum = vec![vec![0.0; asset_count]; bar_count];
    let mut realised_volatility = vec![vec![0.0; asset_count]; bar_count];
    for bar in window..bar_count {
        let first_return = bar + 1 - window;
        for asset in 0..asset_count {
            let sample = (first_return..=bar)
                .map(|index| log_returns[index][asset])
                .collect::<Vec<_>>();
            let mean = sample.iter().sum::<f64>() / window as f64;
            let variance = sample
                .iter()
                .map(|value| (value - mean).powi(2))
                .sum::<f64>()
                / (window as f64 - 1.0);
            momentum[bar][asset] = sample.iter().sum();
            realised_volatility[bar][asset] = variance.sqrt();
        }
    }

    PriceFeatures {
        log_returns,
        momentum,
        realised_volatility,
    }
}

#[pyfunction]
#[pyo3(signature = (prices, window=20))]
fn price_features<'py>(
    py: Python<'py>,
    prices: PyReadonlyArrayDyn<'py, f64>,
    window: usize,
) -> PyResult<Bound<'py, PyDict>> {
    if window < 2 {
        return Err(PyValueError::new_err("window must be at least 2"));
    }
    let rows = rows_from_numpy(&prices)?;
    drop(prices);

    let features = py.detach(move || calculate_price_features(rows, window));
    let result = PyDict::new(py);
    result.set_item(
        "log_returns",
        PyArray2::from_vec2(py, &features.log_returns)
            .map_err(|error| PyRuntimeError::new_err(error.to_string()))?,
    )?;
    result.set_item(
        "momentum",
        PyArray2::from_vec2(py, &features.momentum)
            .map_err(|error| PyRuntimeError::new_err(error.to_string()))?,
    )?;
    result.set_item(
        "realised_volatility",
        PyArray2::from_vec2(py, &features.realised_volatility)
            .map_err(|error| PyRuntimeError::new_err(error.to_string()))?,
    )?;
    Ok(result)
}

#[pyclass(name = "LiveSession")]
struct PyLiveSession {
    blender: SignalBlender,
    optimiser: L1NeutralOptimiser<DiagonalVolModel>,
    risk_guard: RiskGuard,
    history: PriceHistory,
    portfolio: PortfolioState,
    min_trade_notional: f64,
    flatten_events: u64,
}

#[pymethods]
impl PyLiveSession {
    #[new]
    #[pyo3(signature = (
        symbols,
        signals,
        optimiser,
        risk,
        starting_cash=100_000.0,
        min_trade_notional=50.0,
    ))]
    fn new(
        symbols: Vec<String>,
        signals: PyRef<'_, PySignalSet>,
        optimiser: PyRef<'_, PyOptimiserConfig>,
        risk: PyRef<'_, PyRiskConfig>,
        starting_cash: f64,
        min_trade_notional: f64,
    ) -> PyResult<Self> {
        if !min_trade_notional.is_finite() || min_trade_notional <= 0.0 {
            return Err(PyValueError::new_err(
                "min_trade_notional must be finite and positive",
            ));
        }
        let blender = signals.build_blender().map_err(to_py_err)?;
        let optimiser = optimiser.build_optimiser().map_err(to_py_err)?;
        let risk_guard = risk.build_guard().map_err(to_py_err)?;
        let portfolio = PortfolioState::new(starting_cash, symbols).map_err(to_py_err)?;
        let required_bars = blender.min_bars().max(optimiser.min_bars()).max(2);
        let history =
            PriceHistory::new(portfolio.asset_count(), required_bars).map_err(to_py_err)?;

        Ok(Self {
            blender,
            optimiser,
            risk_guard,
            history,
            portfolio,
            min_trade_notional,
            flatten_events: 0,
        })
    }

    /// Feed one live bar and return risk-approved orders for the caller's broker.
    fn on_bar<'py>(
        &mut self,
        ts_ns: i64,
        prices: PyReadonlyArray1<'py, f64>,
    ) -> PyResult<Vec<PyOrder>> {
        let snapshot = MarketSnapshot {
            ts_ns,
            prices: prices.as_array().iter().copied().collect(),
        };
        self.history.push(&snapshot).map_err(to_py_err)?;
        self.portfolio
            .mark_to_market(&snapshot)
            .map_err(to_py_err)?;

        if !self.history.is_ready() {
            return Ok(Vec::new());
        }

        let scores = self.blender.score(&self.history);
        let previous_weights = self.portfolio.current_weights();
        let proposed = self
            .optimiser
            .rebalance(&scores, &self.history, &previous_weights)
            .map_err(to_py_err)?;
        let target_weights = match self
            .risk_guard
            .evaluate(&proposed, &self.portfolio)
            .map_err(to_py_err)?
        {
            RiskDecision::Approved(weights) => weights,
            RiskDecision::Flatten { .. } => {
                self.flatten_events += 1;
                vec![0.0; self.portfolio.asset_count()]
            }
        };
        let orders = self
            .portfolio
            .diff_to_orders(&target_weights, &snapshot, self.min_trade_notional)
            .map_err(to_py_err)?;

        Ok(orders
            .into_iter()
            .map(|order| PyOrder {
                asset_idx: order.asset_idx,
                symbol: self.portfolio.symbols()[order.asset_idx].clone(),
                side: order.side.into(),
                qty: order.qty,
            })
            .collect())
    }

    /// Record a fill confirmed by the caller's broker.
    #[pyo3(signature = (asset_idx, side, qty, fill_price, fee=0.0))]
    fn on_fill(
        &mut self,
        asset_idx: usize,
        side: PySide,
        qty: f64,
        fill_price: f64,
        fee: f64,
    ) -> PyResult<()> {
        self.portfolio
            .apply_fill(&Fill {
                asset_idx,
                side: side.into(),
                qty,
                fill_price,
                fee,
            })
            .map_err(to_py_err)
    }

    #[getter]
    fn nav(&self) -> f64 {
        self.portfolio.nav()
    }

    #[getter]
    fn cash(&self) -> f64 {
        self.portfolio.cash()
    }

    #[getter]
    fn drawdown(&self) -> f64 {
        self.portfolio.current_drawdown()
    }

    #[getter]
    fn flatten_events(&self) -> u64 {
        self.flatten_events
    }

    fn current_weights<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_vec(py, self.portfolio.current_weights())
    }

    #[pyo3(signature = (bars_per_year=252.0))]
    fn stats(&self, bars_per_year: f64) -> PyResult<PyPerformanceStats> {
        if !bars_per_year.is_finite() || bars_per_year <= 0.0 {
            return Err(PyValueError::new_err(
                "bars_per_year must be finite and positive",
            ));
        }
        Ok(self.portfolio.stats(bars_per_year).into())
    }
}

#[pymodule]
fn tau(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PySide>()?;
    module.add_class::<PyKillSwitchMode>()?;
    module.add_class::<PySignalSet>()?;
    module.add_class::<PyOptimiserConfig>()?;
    module.add_class::<PyRiskConfig>()?;
    module.add_class::<PyOrder>()?;
    module.add_class::<PyPerformanceStats>()?;
    module.add_class::<PyBacktestResult>()?;
    module.add_class::<PyLiveSession>()?;
    module.add_function(wrap_pyfunction!(run_backtest, module)?)?;
    module.add_function(wrap_pyfunction!(price_features, module)?)?;
    module.add("__version__", "0.1.0")?;
    Ok(())
}
