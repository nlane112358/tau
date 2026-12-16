use std::collections::{HashMap, VecDeque};

use numpy::ndarray::Axis;
use numpy::{PyReadonlyArray1, PyReadonlyArray2, PyReadonlyArrayDyn};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use tau_core::prelude::*;

use crate::common::{rows_from_numpy, to_py_err, VecFeed};
use crate::config::{PyOptimiserConfig, PyRiskConfig, PySignalSet, PyStrategyConfig};
use crate::results::PyBacktestResult;

#[pyclass(get_all, name = "MarketData")]
pub(super) struct PyMarketData {
    symbols: Vec<String>,
    timestamps: Py<PyAny>,
    prices: Py<PyAny>,
    external_scores: Option<Py<PyAny>>,
}

#[pymethods]
impl PyMarketData {
    #[new]
    #[pyo3(signature = (symbols, timestamps, prices, external_scores=None))]
    fn new(
        symbols: Vec<String>,
        timestamps: Py<PyAny>,
        prices: Py<PyAny>,
        external_scores: Option<Py<PyAny>>,
    ) -> Self {
        Self {
            symbols,
            timestamps,
            prices,
            external_scores,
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
    neutral_groups: Option<Vec<usize>>,
    neutral_betas: Option<Py<PyAny>>,
    target_vol_annual: Option<f64>,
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
    exec_prices: Option<HashMap<i64, Vec<f64>>>,
    exec_slippage: Option<HashMap<i64, Vec<f64>>>,
}

impl Broker for SimBroker {
    fn submit_orders(
        &mut self,
        orders: &[Order],
        snapshot: &MarketSnapshot,
    ) -> Result<Vec<Fill>, TauError> {
        let default_slippage = self.slippage_bps * 1e-4;
        let commission = self.commission_bps * 1e-4;
        let ref_prices = self
            .exec_prices
            .as_ref()
            .and_then(|map| map.get(&snapshot.ts_ns))
            .map_or(snapshot.prices.as_slice(), Vec::as_slice);
        let slip_row = self
            .exec_slippage
            .as_ref()
            .and_then(|map| map.get(&snapshot.ts_ns))
            .map(Vec::as_slice);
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
) -> PyResult<Vec<Vec<f64>>> {
    let view = arr.as_array();
    if view.shape() != [bar_count, asset_count] {
        return Err(PyValueError::new_err(format!(
            "{name} shape {:?} does not match ({bar_count}, {asset_count})",
            view.shape()
        )));
    }
    let mut out = Vec::with_capacity(bar_count);
    for bar in 0..bar_count {
        let row = view.index_axis(Axis(0), bar);
        let mut vals = Vec::with_capacity(asset_count);
        for (asset, &v) in row.iter().enumerate() {
            if !v.is_finite()
                || min_val.is_some_and(|lo| v < lo)
                || max_excl.is_some_and(|hi| v >= hi)
            {
                return Err(PyValueError::new_err(format!(
                    "{name}[{bar}, {asset}] is invalid: {v}"
                )));
            }
            vals.push(v);
        }
        out.push(vals);
    }
    Ok(out)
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
) -> PyResult<PyBacktestResult> {
    let rows = rows_from_numpy(&prices)?;
    let bar_count = rows.len();
    let asset_count = rows[0].len();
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

    let exec_map: Option<HashMap<i64, Vec<f64>>> = match execution_prices {
        Some(arr) => {
            let mat = validate_matrix(
                "execution_prices",
                arr,
                bar_count,
                asset_count,
                Some(f64::MIN_POSITIVE),
                None,
            )?;
            let mut map = HashMap::with_capacity(bar_count);
            for (&ts_ns, vals) in ts_vec.iter().zip(mat) {
                if map.insert(ts_ns, vals).is_some() {
                    return Err(PyValueError::new_err(
                        "timestamps must be unique when execution_prices is provided",
                    ));
                }
            }
            Some(map)
        }
        None => None,
    };

    let slip_map: Option<HashMap<i64, Vec<f64>>> = match slippage_bps_matrix {
        Some(arr) => {
            let mat = validate_matrix(
                "slippage_bps_matrix",
                arr,
                bar_count,
                asset_count,
                Some(0.0),
                Some(10_000.0),
            )?;
            let mut map = HashMap::with_capacity(bar_count);
            for (&ts_ns, vals) in ts_vec.iter().zip(mat) {
                if map.insert(ts_ns, vals).is_some() {
                    return Err(PyValueError::new_err(
                        "timestamps must be unique when slippage_bps_matrix is provided",
                    ));
                }
            }
            Some(map)
        }
        None => None,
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

    let snapshots: VecDeque<MarketSnapshot> = ts_vec
        .into_iter()
        .zip(rows)
        .map(|(ts_ns, prices)| MarketSnapshot { ts_ns, prices })
        .collect();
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
        "{}\n{}\n{}\nExecutionConfig(starting_cash={}, slippage_bps={}, commission_bps={}, min_trade_notional={}, bars_per_year={}, rebalance_every={}, execution_delay_bars={}, cash_rate_annual={}, short_borrow_bps_annual={}, execution_prices={}, cash_rates={}, tc_bps_matrix={}, slippage_bps_matrix={})\nPortfolioConstraints(neutral_groups={:?}, neutral_beta_bars={}, target_vol_annual={:?})\nExternal scores provided={}",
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
        exec_map.is_some(),
        cash_rate_vec.is_some(),
        tc_rows.is_some(),
        slip_map.is_some(),
        neutral_groups,
        beta_rows.as_ref().map_or(0, Vec::len),
        target_vol_annual,
        ext_rows.is_some(),
    );
    drop(signals);
    drop(optimiser);
    drop(risk);

    let (stats, nav_curve, drawdown_curve, returns, weights, flatten_events) = py
        .detach(move || -> Result<_, TauError> {
            let feed = VecFeed { snapshots };
            let broker = SimBroker {
                slippage_bps,
                commission_bps,
                exec_prices: exec_map,
                exec_slippage: slip_map,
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
            let mut bar = 0usize;
            loop {
                if let Some(rates) = &cash_rate_vec {
                    if let Some(&rate) = rates.get(bar) {
                        engine.set_cash_rate_annual(rate)?;
                    }
                }
                let exp_storage: Option<[Vec<f64>; 1]> = beta_rows
                    .as_ref()
                    .and_then(|rows| rows.get(bar))
                    .cloned()
                    .map(|row| [row]);
                let ctx = RebalanceContext {
                    tc_bps: tc_rows
                        .as_ref()
                        .and_then(|rows| rows.get(bar))
                        .map(Vec::as_slice),
                    neutral_exposures: exp_storage.as_ref().map(|rows| rows.as_slice()),
                    neutral_groups: neutral_groups.as_deref(),
                    target_bar_vol,
                };
                if !engine.step_with_context(
                    ext_rows
                        .as_ref()
                        .and_then(|rows| rows.get(bar))
                        .map(Vec::as_slice),
                    &ctx,
                )? {
                    break;
                }
                bar += 1;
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
