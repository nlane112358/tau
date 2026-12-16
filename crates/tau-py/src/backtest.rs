use std::collections::HashMap;

use numpy::ndarray::Axis;
use numpy::{PyReadonlyArray1, PyReadonlyArray2, PyReadonlyArrayDyn};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use tau_core::prelude::*;

use crate::common::{
    FlatMaskMatrix, FlatMatrix, VecFeed, mask_matrix_from_numpy, rows_from_numpy, to_py_err,
};
use crate::config::{PyOptimiserConfig, PyRiskConfig, PySignalSet, PyStrategyConfig};
use crate::results::PyBacktestResult;

#[pyclass(get_all, name = "MarketData")]
pub(super) struct PyMarketData {
    symbols: Vec<String>,
    timestamps: Py<PyAny>,
    prices: Py<PyAny>,
    external_scores: Option<Py<PyAny>>,
    tradable_mask: Option<Py<PyAny>>,
    delisting_settlements: Option<Py<PyAny>>,
}

#[pymethods]
impl PyMarketData {
    #[new]
    #[pyo3(signature = (symbols, timestamps, prices, external_scores=None, tradable_mask=None, delisting_settlements=None))]
    fn new(
        symbols: Vec<String>,
        timestamps: Py<PyAny>,
        prices: Py<PyAny>,
        external_scores: Option<Py<PyAny>>,
        tradable_mask: Option<Py<PyAny>>,
        delisting_settlements: Option<Py<PyAny>>,
    ) -> Self {
        Self {
            symbols,
            timestamps,
            prices,
            external_scores,
            tradable_mask,
            delisting_settlements,
        }
    }
}

#[pyclass(get_all, set_all, name = "ExecutionConfig")]
pub(super) struct PyExecutionConfig {
    starting_cash: f64,
    slippage_bps: f64,
    commission_bps: f64,
    min_trade_notional: f64,
    bars_per_year: f64,
    rebalance_every: usize,
    execution_delay_bars: usize,
    cash_rate_annual: f64,
    short_borrow_bps_annual: f64,
    execution_prices: Option<Py<PyAny>>,
    cash_rates: Option<Py<PyAny>>,
    tc_bps_matrix: Option<Py<PyAny>>,
    slippage_bps_matrix: Option<Py<PyAny>>,
}

#[pymethods]
impl PyExecutionConfig {
    #[new]
    #[pyo3(signature = (
        starting_cash=100_000.0,
        slippage_bps=2.0,
        commission_bps=0.0,
        min_trade_notional=50.0,
        bars_per_year=252.0,
        rebalance_every=1,
        execution_delay_bars=0,
        cash_rate_annual=0.0,
        short_borrow_bps_annual=0.0,
        execution_prices=None,
        cash_rates=None,
        tc_bps_matrix=None,
        slippage_bps_matrix=None,
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        starting_cash: f64,
        slippage_bps: f64,
        commission_bps: f64,
        min_trade_notional: f64,
        bars_per_year: f64,
        rebalance_every: usize,
        execution_delay_bars: usize,
        cash_rate_annual: f64,
        short_borrow_bps_annual: f64,
        execution_prices: Option<Py<PyAny>>,
        cash_rates: Option<Py<PyAny>>,
        tc_bps_matrix: Option<Py<PyAny>>,
        slippage_bps_matrix: Option<Py<PyAny>>,
    ) -> Self {
        Self {
            starting_cash,
            slippage_bps,
            commission_bps,
            min_trade_notional,
            bars_per_year,
            rebalance_every,
            execution_delay_bars,
            cash_rate_annual,
            short_borrow_bps_annual,
            execution_prices,
            cash_rates,
            tc_bps_matrix,
            slippage_bps_matrix,
        }
    }
}

#[pyclass(get_all, set_all, name = "PortfolioConstraints")]
pub(super) struct PyPortfolioConstraints {
    pub(super) neutral_groups: Option<Vec<usize>>,
    pub(super) neutral_betas: Option<Py<PyAny>>,
    pub(super) target_vol_annual: Option<f64>,
}

#[pymethods]
impl PyPortfolioConstraints {
    #[new]
    #[pyo3(signature = (neutral_groups=None, neutral_betas=None, target_vol_annual=None))]
    fn new(
        neutral_groups: Option<Vec<usize>>,
        neutral_betas: Option<Py<PyAny>>,
        target_vol_annual: Option<f64>,
    ) -> Self {
        Self {
            neutral_groups,
            neutral_betas,
            target_vol_annual,
        }
    }
}

struct SimBroker {
    slippage_bps: f64,
    commission_bps: f64,
    timestamp_rows: Option<HashMap<i64, usize>>,
    exec_prices: Option<FlatMatrix>,
    exec_slippage: Option<FlatMatrix>,
}

impl Broker for SimBroker {
    fn submit_orders(
        &mut self,
        orders: &[Order],
        snapshot: &MarketSnapshot,
    ) -> Result<Vec<Fill>, TauError> {
        let default_slippage = self.slippage_bps * 1e-4;
        let commission = self.commission_bps * 1e-4;
        let row_idx = self
            .timestamp_rows
            .as_ref()
            .and_then(|rows| rows.get(&snapshot.ts_ns).copied());
        let ref_prices = self
            .exec_prices
            .as_ref()
            .map_or(snapshot.prices.as_slice(), |matrix| {
                matrix.row(row_idx.expect("execution price row index is present"))
            });
        let slip_row = self
            .exec_slippage
            .as_ref()
            .map(|matrix| matrix.row(row_idx.expect("slippage row index is present")));
        Ok(orders
            .iter()
            .map(|order| {
                let mid = ref_prices[order.asset_idx];
                let slippage = slip_row.map_or(default_slippage, |row| row[order.asset_idx] * 1e-4);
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

fn validate_matrix(
    name: &str,
    arr: PyReadonlyArray2<'_, f64>,
    bar_count: usize,
    asset_count: usize,
    min_val: Option<f64>,
    max_excl: Option<f64>,
) -> PyResult<FlatMatrix> {
    let view = arr.as_array();
    if view.shape() != [bar_count, asset_count] {
        return Err(PyValueError::new_err(format!(
            "{name} shape {:?} does not match ({bar_count}, {asset_count})",
            view.shape()
        )));
    }
    let mut data = Vec::with_capacity(bar_count * asset_count);
    for bar in 0..bar_count {
        let row = view.index_axis(Axis(0), bar);
        for (asset, &v) in row.iter().enumerate() {
            if !v.is_finite()
                || min_val.is_some_and(|lo| v < lo)
                || max_excl.is_some_and(|hi| v >= hi)
            {
                return Err(PyValueError::new_err(format!(
                    "{name}[{bar}, {asset}] is invalid: {v}"
                )));
            }
            data.push(v);
        }
    }
    Ok(FlatMatrix {
        rows: bar_count,
        cols: asset_count,
        data,
    })
}

fn validate_settlement_matrix(
    arr: PyReadonlyArray2<'_, f64>,
    bar_count: usize,
    asset_count: usize,
) -> PyResult<FlatMatrix> {
    let view = arr.as_array();
    if view.shape() != [bar_count, asset_count] {
        return Err(PyValueError::new_err(format!(
            "delisting_settlements shape {:?} does not match ({bar_count}, {asset_count})",
            view.shape()
        )));
    }
    let mut data = Vec::with_capacity(bar_count * asset_count);
    for (index, &price) in view.iter().enumerate() {
        if price.is_infinite() || (price.is_finite() && price < 0.0) {
            return Err(PyValueError::new_err(format!(
                "delisting_settlements[{index}] must be non-negative or NaN, got {price}"
            )));
        }
        data.push(price);
    }
    Ok(FlatMatrix {
        rows: bar_count,
        cols: asset_count,
        data,
    })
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
    rebalance_every=1,
    execution_delay_bars=0,
    cash_rate_annual=0.0,
    short_borrow_bps_annual=0.0,
    external_scores=None,
    execution_prices=None,
    cash_rates=None,
    tc_bps_matrix=None,
    slippage_bps_matrix=None,
    neutral_groups=None,
    neutral_betas=None,
    target_vol_annual=None,
    tradable_mask=None,
    delisting_settlements=None,
))]
#[allow(clippy::too_many_arguments)]
pub(super) fn run_backtest_arrays(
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
    rebalance_every: usize,
    execution_delay_bars: usize,
    cash_rate_annual: f64,
    short_borrow_bps_annual: f64,
    external_scores: Option<PyReadonlyArray2<'_, f64>>,
    execution_prices: Option<PyReadonlyArray2<'_, f64>>,
    cash_rates: Option<PyReadonlyArray1<'_, f64>>,
    tc_bps_matrix: Option<PyReadonlyArray2<'_, f64>>,
    slippage_bps_matrix: Option<PyReadonlyArray2<'_, f64>>,
    neutral_groups: Option<Vec<usize>>,
    neutral_betas: Option<PyReadonlyArray2<'_, f64>>,
    target_vol_annual: Option<f64>,
    tradable_mask: Option<PyReadonlyArray2<'_, bool>>,
    delisting_settlements: Option<PyReadonlyArray2<'_, f64>>,
) -> PyResult<PyBacktestResult> {
    let rows = rows_from_numpy(&prices)?;
    let bar_count = rows.rows;
    let asset_count = rows.cols;
    let ts_vec: Vec<i64> = timestamps.as_array().iter().copied().collect();
    let result_timestamps = ts_vec.clone();
    let result_symbols = symbols.clone();
    if ts_vec.len() != bar_count {
        return Err(PyValueError::new_err(format!(
            "timestamps length ({}) does not match prices rows ({bar_count})",
            ts_vec.len()
        )));
    }
    if symbols.len() != asset_count {
        return Err(PyValueError::new_err(format!(
            "symbols length ({}) does not match prices columns ({asset_count})",
            symbols.len()
        )));
    }

    let mask_rows: Option<FlatMaskMatrix> = tradable_mask
        .as_ref()
        .map(|mask| mask_matrix_from_numpy(mask, bar_count, asset_count, "tradable_mask"))
        .transpose()?;
    let settlement_rows = delisting_settlements
        .map(|arr| validate_settlement_matrix(arr, bar_count, asset_count))
        .transpose()?;

    let ext_rows = match external_scores {
        Some(arr) => Some(validate_matrix(
            "external_scores",
            arr,
            bar_count,
            asset_count,
            None,
            None,
        )?),
        None => None,
    };

    let tc_rows = match tc_bps_matrix {
        Some(arr) => Some(validate_matrix(
            "tc_bps_matrix",
            arr,
            bar_count,
            asset_count,
            Some(0.0),
            None,
        )?),
        None => None,
    };

    let beta_rows = match neutral_betas {
        Some(arr) => Some(validate_matrix(
            "neutral_betas",
            arr,
            bar_count,
            asset_count,
            None,
            None,
        )?),
        None => None,
    };

    let exec_prices = match execution_prices {
        Some(arr) => {
            let matrix = validate_matrix(
                "execution_prices",
                arr,
                bar_count,
                asset_count,
                Some(f64::MIN_POSITIVE),
                None,
            )?;
            Some(matrix)
        }
        None => None,
    };

    let exec_slippage = match slippage_bps_matrix {
        Some(arr) => {
            let matrix = validate_matrix(
                "slippage_bps_matrix",
                arr,
                bar_count,
                asset_count,
                Some(0.0),
                Some(10_000.0),
            )?;
            Some(matrix)
        }
        None => None,
    };

    let timestamp_rows = if exec_prices.is_some() || exec_slippage.is_some() {
        let mut rows = HashMap::with_capacity(bar_count);
        for (row, &ts_ns) in ts_vec.iter().enumerate() {
            if rows.insert(ts_ns, row).is_some() {
                return Err(PyValueError::new_err(
                    "timestamps must be unique when execution price matrices are provided",
                ));
            }
        }
        Some(rows)
    } else {
        None
    };

    if let Some(groups) = &neutral_groups {
        if groups.len() != asset_count {
            return Err(PyValueError::new_err(format!(
                "neutral_groups length ({}) does not match prices columns ({asset_count})",
                groups.len()
            )));
        }
    }

    if let Some(tv) = target_vol_annual {
        if !tv.is_finite() || tv <= 0.0 {
            return Err(PyValueError::new_err(
                "target_vol_annual must be finite and positive",
            ));
        }
    }

    let cash_rate_vec: Option<Vec<f64>> = match cash_rates {
        Some(arr) => {
            let vals: Vec<f64> = arr.as_array().iter().copied().collect();
            if vals.len() != bar_count {
                return Err(PyValueError::new_err(format!(
                    "cash_rates length ({}) does not match prices rows ({bar_count})",
                    vals.len()
                )));
            }
            if let Some((idx, _)) = vals.iter().enumerate().find(|(_, r)| !r.is_finite()) {
                return Err(PyValueError::new_err(format!(
                    "cash_rates[{idx}] must be finite"
                )));
            }
            Some(vals)
        }
        None => None,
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
        rebalance_every,
        execution_delay_bars,
        cash_rate_annual,
        short_borrow_bps_annual,
    };
    let target_bar_vol = target_vol_annual.map(|tv| tv / bars_per_year.sqrt());
    let config_snapshot = format!(
        "{}\n{}\n{}\nExecutionConfig(starting_cash={}, slippage_bps={}, commission_bps={}, min_trade_notional={}, bars_per_year={}, rebalance_every={}, execution_delay_bars={}, cash_rate_annual={}, short_borrow_bps_annual={}, execution_prices={}, cash_rates={}, tc_bps_matrix={}, slippage_bps_matrix={})\nPortfolioConstraints(neutral_groups={:?}, neutral_beta_bars={}, target_vol_annual={:?})\nMarketData(tradable_mask={}, delisting_settlements={})\nExternal scores provided={}",
        signals.summary(),
        optimiser.summary(),
        risk.summary(),
        starting_cash,
        slippage_bps,
        commission_bps,
        min_trade_notional,
        bars_per_year,
        rebalance_every,
        execution_delay_bars,
        cash_rate_annual,
        short_borrow_bps_annual,
        exec_prices.is_some(),
        cash_rate_vec.is_some(),
        tc_rows.is_some(),
        exec_slippage.is_some(),
        neutral_groups,
        beta_rows.as_ref().map_or(0, |matrix| matrix.rows),
        target_vol_annual,
        mask_rows.is_some(),
        settlement_rows.is_some(),
        ext_rows.is_some(),
    );
    drop(signals);
    drop(optimiser);
    drop(risk);

    let (stats, nav_curve, drawdown_curve, returns, weights, flatten_events) = py
        .detach(move || -> Result<_, TauError> {
            let feed = VecFeed::new(ts_vec, rows);
            let broker = SimBroker {
                slippage_bps,
                commission_bps,
                timestamp_rows,
                exec_prices,
                exec_slippage,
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
            let mut weights = Vec::with_capacity(bar_count * asset_count);
            let mut previous_nav = starting_cash;
            let mut bar = 0usize;
            while bar < bar_count {
                if let Some(rates) = &cash_rate_vec {
                    if let Some(&rate) = rates.get(bar) {
                        engine.set_cash_rate_annual(rate)?;
                    }
                }
                if let Some(settlements) = &settlement_rows {
                    for (asset, &price) in settlements.row(bar).iter().enumerate() {
                        if price.is_finite() {
                            engine.settle_delisted(asset, price)?;
                        }
                    }
                }
                let ctx = RebalanceContext {
                    tc_bps: tc_rows.as_ref().map(|rows| rows.row(bar)),
                    neutral_exposures: None,
                    flat_neutral_exposures: beta_rows.as_ref().map(|rows| FlatExposureMatrix {
                        data: rows.row(bar),
                        rows: 1,
                        cols: asset_count,
                    }),
                    neutral_groups: neutral_groups.as_deref(),
                    target_bar_vol,
                    tradable_mask: mask_rows.as_ref().map(|rows| rows.row(bar)),
                };
                if !engine.step_with_context(ext_rows.as_ref().map(|rows| rows.row(bar)), &ctx)? {
                    break;
                }
                bar += 1;
                let portfolio = engine.portfolio();
                let nav = portfolio.nav();
                nav_curve.push(nav);
                returns.push(nav / previous_nav - 1.0);
                drawdown_curve.push(portfolio.current_drawdown());
                weights.extend_from_slice(&portfolio.current_weights());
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
        weight_rows: bar_count,
        weight_cols: asset_count,
        timestamps: result_timestamps,
        symbols: result_symbols,
        config_snapshot,
    })
}

#[pyfunction]
#[pyo3(signature = (data, strategy, execution=None, constraints=None))]
pub(super) fn run_backtest(
    py: Python<'_>,
    data: PyRef<'_, PyMarketData>,
    strategy: PyRef<'_, PyStrategyConfig>,
    execution: Option<PyRef<'_, PyExecutionConfig>>,
    constraints: Option<PyRef<'_, PyPortfolioConstraints>>,
) -> PyResult<Py<PyBacktestResult>> {
    let timestamps = data
        .timestamps
        .bind(py)
        .extract::<PyReadonlyArray1<'_, i64>>()?;
    let prices = data
        .prices
        .bind(py)
        .extract::<PyReadonlyArrayDyn<'_, f64>>()?;
    let external_scores = extract_matrix(py, data.external_scores.as_ref(), "external_scores")?;
    let tradable_mask = extract_mask_matrix(py, data.tradable_mask.as_ref(), "tradable_mask")?;
    let delisting_settlements = extract_matrix(
        py,
        data.delisting_settlements.as_ref(),
        "delisting_settlements",
    )?;
    let execution = execution.as_deref();
    let constraints = constraints.as_deref();
    let execution_prices = extract_matrix(
        py,
        execution.and_then(|config| config.execution_prices.as_ref()),
        "execution_prices",
    )?;
    let cash_rates = extract_vector(
        py,
        execution.and_then(|config| config.cash_rates.as_ref()),
        "cash_rates",
    )?;
    let tc_bps_matrix = extract_matrix(
        py,
        execution.and_then(|config| config.tc_bps_matrix.as_ref()),
        "tc_bps_matrix",
    )?;
    let slippage_bps_matrix = extract_matrix(
        py,
        execution.and_then(|config| config.slippage_bps_matrix.as_ref()),
        "slippage_bps_matrix",
    )?;
    let neutral_betas = extract_matrix(
        py,
        constraints.and_then(|config| config.neutral_betas.as_ref()),
        "neutral_betas",
    )?;

    let result = run_backtest_arrays(
        py,
        data.symbols.clone(),
        timestamps,
        prices,
        strategy.signals.borrow(py),
        strategy.optimiser.borrow(py),
        strategy.risk.borrow(py),
        execution.map_or(100_000.0, |config| config.starting_cash),
        execution.map_or(2.0, |config| config.slippage_bps),
        execution.map_or(0.0, |config| config.commission_bps),
        execution.map_or(50.0, |config| config.min_trade_notional),
        execution.map_or(252.0, |config| config.bars_per_year),
        execution.map_or(1, |config| config.rebalance_every),
        execution.map_or(0, |config| config.execution_delay_bars),
        execution.map_or(0.0, |config| config.cash_rate_annual),
        execution.map_or(0.0, |config| config.short_borrow_bps_annual),
        external_scores,
        execution_prices,
        cash_rates,
        tc_bps_matrix,
        slippage_bps_matrix,
        constraints.and_then(|config| config.neutral_groups.clone()),
        neutral_betas,
        constraints.and_then(|config| config.target_vol_annual),
        tradable_mask,
        delisting_settlements,
    )?;
    Py::new(py, result)
}

fn extract_matrix<'py>(
    py: Python<'py>,
    value: Option<&Py<PyAny>>,
    name: &str,
) -> PyResult<Option<PyReadonlyArray2<'py, f64>>> {
    value
        .map(|value| {
            value
                .bind(py)
                .extract::<PyReadonlyArray2<'py, f64>>()
                .map_err(|error| {
                    PyValueError::new_err(format!(
                        "{name} must be a two-dimensional float64 array: {error}"
                    ))
                })
        })
        .transpose()
}

fn extract_mask_matrix<'py>(
    py: Python<'py>,
    value: Option<&Py<PyAny>>,
    name: &str,
) -> PyResult<Option<PyReadonlyArray2<'py, bool>>> {
    value
        .map(|value| {
            value
                .bind(py)
                .extract::<PyReadonlyArray2<'py, bool>>()
                .map_err(|error| {
                    PyValueError::new_err(format!(
                        "{name} must be a two-dimensional boolean array: {error}"
                    ))
                })
        })
        .transpose()
}

fn extract_vector<'py>(
    py: Python<'py>,
    value: Option<&Py<PyAny>>,
    name: &str,
) -> PyResult<Option<PyReadonlyArray1<'py, f64>>> {
    value
        .map(|value| {
            value
                .bind(py)
                .extract::<PyReadonlyArray1<'py, f64>>()
                .map_err(|error| {
                    PyValueError::new_err(format!(
                        "{name} must be a one-dimensional float64 array: {error}"
                    ))
                })
        })
        .transpose()
}
