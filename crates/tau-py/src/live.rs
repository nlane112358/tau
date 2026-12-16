use numpy::{PyArray1, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyType;
use tau_core::prelude::*;

use crate::backtest::PyPortfolioConstraints;
use crate::common::to_py_err;
use crate::config::{PyOptimiserConfig, PyRiskConfig, PySide, PySignalSet, PyStrategyConfig};
use crate::results::{PyOrder, PyPerformanceStats};

#[derive(serde::Serialize, serde::Deserialize)]
struct PyLiveSnapshot {
    version: u32,
    strategy_signature: String,
    session: TradingSessionSnapshot,
    neutral_groups: Option<Vec<usize>>,
    neutral_exposures: Option<OwnedExposureMatrix>,
    target_bar_vol: Option<f64>,
    bars_per_year: f64,
}

#[derive(Clone, serde::Serialize, serde::Deserialize)]
struct OwnedExposureMatrix {
    rows: usize,
    cols: usize,
    data: Vec<f64>,
}

#[pyclass(name = "LiveSession")]
pub(super) struct PyLiveSession {
    session: TradingSession<Box<dyn Optimiser>>,
    neutral_groups: Option<Vec<usize>>,
    neutral_exposures: Option<OwnedExposureMatrix>,
    target_bar_vol: Option<f64>,
    bars_per_year: f64,
    strategy_signature: String,
}

impl PyLiveSession {
    #[allow(clippy::too_many_arguments)]
    fn build(
        symbols: Vec<String>,
        signals: &PySignalSet,
        optimiser: &PyOptimiserConfig,
        risk: &PyRiskConfig,
        starting_cash: f64,
        min_trade_notional: f64,
        rebalance_every: usize,
        neutral_groups: Option<Vec<usize>>,
        neutral_exposures: Option<OwnedExposureMatrix>,
        target_vol_annual: Option<f64>,
        bars_per_year: f64,
    ) -> PyResult<Self> {
        if !min_trade_notional.is_finite() || min_trade_notional <= 0.0 {
            return Err(PyValueError::new_err(
                "min_trade_notional must be finite and positive",
            ));
        }
        if rebalance_every == 0 {
            return Err(PyValueError::new_err("rebalance_every must be at least 1"));
        }
        if !bars_per_year.is_finite() || bars_per_year <= 0.0 {
            return Err(PyValueError::new_err(
                "bars_per_year must be finite and positive",
            ));
        }
        let target_bar_vol = match target_vol_annual {
            Some(tv) if !tv.is_finite() || tv <= 0.0 => {
                return Err(PyValueError::new_err(
                    "target_vol_annual must be finite and positive",
                ));
            }
            Some(tv) => Some(tv / bars_per_year.sqrt()),
            None => None,
        };
        let blender = signals.build_blender().map_err(to_py_err)?;
        let built_optimiser = optimiser.build_optimiser().map_err(to_py_err)?;
        let risk_guard = risk.build_guard().map_err(to_py_err)?;
        let portfolio = PortfolioState::new(starting_cash, symbols).map_err(to_py_err)?;
        let asset_count = portfolio.asset_count();
        if let Some(groups) = blender.group_ids() {
            if groups.len() != asset_count {
                return Err(to_py_err(TauError::DimensionMismatch {
                    expected: asset_count,
                    actual: groups.len(),
                }));
            }
        }
        if let Some(groups) = &neutral_groups {
            if groups.len() != asset_count {
                return Err(to_py_err(TauError::DimensionMismatch {
                    expected: asset_count,
                    actual: groups.len(),
                }));
            }
        }
        validate_exposures(neutral_exposures.as_ref(), asset_count)?;

        let session = TradingSession::new(
            blender,
            built_optimiser,
            risk_guard,
            portfolio,
            min_trade_notional,
            rebalance_every,
        )
        .map_err(to_py_err)?;

        Ok(Self {
            session,
            neutral_groups,
            neutral_exposures,
            target_bar_vol,
            bars_per_year,
            strategy_signature: strategy_signature(signals, optimiser, risk),
        })
    }
}

#[pymethods]
impl PyLiveSession {
    #[new]
    #[pyo3(signature = (
        symbols,
        signals=None,
        optimiser=None,
        risk=None,
        starting_cash=100_000.0,
        min_trade_notional=50.0,
        rebalance_every=1,
        neutral_groups=None,
        target_vol_annual=None,
        bars_per_year=252.0,
        strategy=None,
        constraints=None,
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        symbols: Vec<String>,
        signals: Option<PyRef<'_, PySignalSet>>,
        optimiser: Option<PyRef<'_, PyOptimiserConfig>>,
        risk: Option<PyRef<'_, PyRiskConfig>>,
        starting_cash: f64,
        min_trade_notional: f64,
        rebalance_every: usize,
        neutral_groups: Option<Vec<usize>>,
        target_vol_annual: Option<f64>,
        bars_per_year: f64,
        strategy: Option<PyRef<'_, PyStrategyConfig>>,
        constraints: Option<PyRef<'_, PyPortfolioConstraints>>,
    ) -> PyResult<Self> {
        let (signals, optimiser, risk) = match strategy {
            Some(strategy) => {
                if signals.is_some() || optimiser.is_some() || risk.is_some() {
                    return Err(PyValueError::new_err(
                        "pass either strategy= or signals/optimiser/risk, not both",
                    ));
                }
                let signals = strategy.signals.bind(py).borrow();
                let optimiser = strategy.optimiser.bind(py).borrow();
                let risk = strategy.risk.bind(py).borrow();
                return Self::build_from_refs(
                    symbols,
                    &signals,
                    &optimiser,
                    &risk,
                    starting_cash,
                    min_trade_notional,
                    rebalance_every,
                    neutral_groups,
                    target_vol_annual,
                    bars_per_year,
                    constraints.as_deref(),
                    py,
                );
            }
            None => (
                signals.ok_or_else(|| {
                    PyValueError::new_err(
                        "provide strategy= or all of signals, optimiser, and risk",
                    )
                })?,
                optimiser.ok_or_else(|| {
                    PyValueError::new_err(
                        "provide strategy= or all of signals, optimiser, and risk",
                    )
                })?,
                risk.ok_or_else(|| {
                    PyValueError::new_err(
                        "provide strategy= or all of signals, optimiser, and risk",
                    )
                })?,
            ),
        };
        Self::build_from_refs(
            symbols,
            &signals,
            &optimiser,
            &risk,
            starting_cash,
            min_trade_notional,
            rebalance_every,
            neutral_groups,
            target_vol_annual,
            bars_per_year,
            constraints.as_deref(),
            py,
        )
    }

    #[classmethod]
    #[pyo3(signature = (
        symbols,
        strategy,
        constraints=None,
        starting_cash=100_000.0,
        min_trade_notional=50.0,
        rebalance_every=1,
        bars_per_year=252.0,
    ))]
    #[allow(clippy::too_many_arguments)]
    fn from_config(
        _class: &Bound<'_, PyType>,
        py: Python<'_>,
        symbols: Vec<String>,
        strategy: PyRef<'_, PyStrategyConfig>,
        constraints: Option<PyRef<'_, PyPortfolioConstraints>>,
        starting_cash: f64,
        min_trade_notional: f64,
        rebalance_every: usize,
        bars_per_year: f64,
    ) -> PyResult<Self> {
        let signals = strategy.signals.bind(py).borrow();
        let optimiser = strategy.optimiser.bind(py).borrow();
        let risk = strategy.risk.bind(py).borrow();
        Self::build_from_refs(
            symbols,
            &signals,
            &optimiser,
            &risk,
            starting_cash,
            min_trade_notional,
            rebalance_every,
            None,
            None,
            bars_per_year,
            constraints.as_deref(),
            py,
        )
    }

    /// Feed one live bar and return risk-approved orders for the caller's broker.
    #[pyo3(signature = (
        ts_ns,
        prices,
        external_score=None,
        tc_bps=None,
        neutral_beta=None,
        neutral_betas=None,
        tradable_mask=None,
        delisting_settlements=None,
    ))]
    #[allow(clippy::too_many_arguments)]
    fn on_bar<'py>(
        &mut self,
        ts_ns: i64,
        prices: PyReadonlyArray1<'py, f64>,
        external_score: Option<PyReadonlyArray1<'py, f64>>,
        tc_bps: Option<PyReadonlyArray1<'py, f64>>,
        neutral_beta: Option<PyReadonlyArray1<'py, f64>>,
        neutral_betas: Option<PyReadonlyArray2<'py, f64>>,
        tradable_mask: Option<PyReadonlyArray1<'py, bool>>,
        delisting_settlements: Option<PyReadonlyArray1<'py, f64>>,
    ) -> PyResult<Vec<PyOrder>> {
        if neutral_beta.is_some() && neutral_betas.is_some() {
            return Err(PyValueError::new_err(
                "pass neutral_beta or neutral_betas, not both",
            ));
        }
        let snapshot = MarketSnapshot {
            ts_ns,
            prices: prices.as_array().iter().copied().collect(),
        };
        let n = self.session.portfolio().asset_count();
        let ext_vec = copy_vector(external_score, n, "external_score", true)?;
        let tc_vec = copy_vector(tc_bps, n, "tc_bps", false)?;
        let legacy_beta = copy_vector(neutral_beta, n, "neutral_beta", true)?;
        let beta_rows = match neutral_betas {
            Some(arr) => Some(copy_exposures_view(arr, n)?),
            None => None,
        };
        let active_exposures = if legacy_beta.is_some() {
            legacy_beta.map(|data| OwnedExposureMatrix {
                rows: 1,
                cols: n,
                data,
            })
        } else {
            beta_rows.or_else(|| self.neutral_exposures.clone())
        };
        let tradable = match tradable_mask {
            Some(arr) => {
                let values: Vec<bool> = arr.as_array().iter().copied().collect();
                if values.len() != n {
                    return Err(to_py_err(TauError::DimensionMismatch {
                        expected: n,
                        actual: values.len(),
                    }));
                }
                Some(values)
            }
            None => None,
        };

        if let Some(arr) = delisting_settlements {
            let settlements: Vec<f64> = arr.as_array().iter().copied().collect();
            if settlements.len() != n {
                return Err(to_py_err(TauError::DimensionMismatch {
                    expected: n,
                    actual: settlements.len(),
                }));
            }
            for (asset, &price) in settlements.iter().enumerate() {
                if price.is_infinite() || (price.is_finite() && price < 0.0) {
                    return Err(PyValueError::new_err(format!(
                        "delisting_settlements[{asset}] must be non-negative or NaN"
                    )));
                }
                if price.is_finite() {
                    self.session
                        .settle_delisted(asset, price)
                        .map_err(to_py_err)?;
                }
            }
        }

        let ctx = RebalanceContext {
            tc_bps: tc_vec.as_deref(),
            neutral_exposures: None,
            flat_neutral_exposures: active_exposures.as_ref().map(|matrix| FlatExposureMatrix {
                data: &matrix.data,
                rows: matrix.rows,
                cols: matrix.cols,
            }),
            neutral_groups: self.neutral_groups.as_deref(),
            target_bar_vol: self.target_bar_vol,
            tradable_mask: tradable.as_deref(),
        };
        self.session
            .update_market_with_context(&snapshot, &ctx)
            .map_err(to_py_err)?;
        let orders = self
            .session
            .orders_for_current_bar(&snapshot, ext_vec.as_deref(), &ctx)
            .map_err(to_py_err)?;

        Ok(orders
            .into_iter()
            .map(|order| PyOrder {
                asset_idx: order.asset_idx,
                symbol: self.session.portfolio().symbols()[order.asset_idx].clone(),
                side: order.side.into(),
                qty: order.qty,
            })
            .collect())
    }

    /// Record a fill confirmed by the caller's broker.
    #[pyo3(signature = (asset_idx, side, qty, fill_price, fee=0.0, reference_price=None))]
    fn on_fill(
        &mut self,
        asset_idx: usize,
        side: PySide,
        qty: f64,
        fill_price: f64,
        fee: f64,
        reference_price: Option<f64>,
    ) -> PyResult<()> {
        let fill = Fill {
            asset_idx,
            side: side.into(),
            qty,
            fill_price,
            fee,
        };
        match reference_price {
            Some(reference_price) => self
                .session
                .apply_fill_with_reference(&fill, reference_price),
            None => self.session.apply_fill(&fill),
        }
        .map_err(to_py_err)
    }

    #[pyo3(signature = (cash_rate_annual, short_borrow_bps_annual=0.0, bars_per_year=None))]
    fn apply_carry(
        &mut self,
        cash_rate_annual: f64,
        short_borrow_bps_annual: f64,
        bars_per_year: Option<f64>,
    ) -> PyResult<()> {
        self.session
            .apply_carry(
                cash_rate_annual,
                short_borrow_bps_annual,
                bars_per_year.unwrap_or(self.bars_per_year),
            )
            .map_err(to_py_err)
    }

    #[getter]
    fn nav(&self) -> f64 {
        self.session.portfolio().nav()
    }

    #[getter]
    fn cash(&self) -> f64 {
        self.session.portfolio().cash()
    }

    #[getter]
    fn drawdown(&self) -> f64 {
        self.session.portfolio().current_drawdown()
    }

    #[getter]
    fn flatten_events(&self) -> u64 {
        self.session.flatten_events()
    }

    fn current_weights<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_vec(py, self.session.portfolio().current_weights())
    }

    #[getter]
    fn shares<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_vec(py, self.session.portfolio().shares().to_vec())
    }

    #[pyo3(signature = (bars_per_year=None))]
    fn stats(&self, bars_per_year: Option<f64>) -> PyResult<PyPerformanceStats> {
        let bars_per_year = bars_per_year.unwrap_or(self.bars_per_year);
        if !bars_per_year.is_finite() || bars_per_year <= 0.0 {
            return Err(PyValueError::new_err(
                "bars_per_year must be finite and positive",
            ));
        }
        Ok(self.session.portfolio().stats(bars_per_year).into())
    }

    /// Return a JSON snapshot suitable for storing between live process runs.
    fn snapshot(&self) -> PyResult<String> {
        let snapshot = PyLiveSnapshot {
            version: 1,
            strategy_signature: self.strategy_signature.clone(),
            session: self.session.snapshot_state(),
            neutral_groups: self.neutral_groups.clone(),
            neutral_exposures: self.neutral_exposures.clone(),
            target_bar_vol: self.target_bar_vol,
            bars_per_year: self.bars_per_year,
        };
        serde_json::to_string(&snapshot).map_err(|error| {
            PyValueError::new_err(format!("could not encode session snapshot: {error}"))
        })
    }

    /// Restore state from `snapshot()`. Recreate this session with the same strategy first.
    fn restore(&mut self, snapshot_json: &str) -> PyResult<()> {
        let snapshot: PyLiveSnapshot = serde_json::from_str(snapshot_json).map_err(|error| {
            PyValueError::new_err(format!("could not decode session snapshot: {error}"))
        })?;
        if snapshot.version != 1 {
            return Err(PyValueError::new_err(format!(
                "unsupported live session snapshot version {}",
                snapshot.version
            )));
        }
        if snapshot.strategy_signature != self.strategy_signature {
            return Err(PyValueError::new_err(
                "snapshot strategy configuration does not match this LiveSession",
            ));
        }
        let n = self.session.portfolio().asset_count();
        if snapshot
            .neutral_groups
            .as_ref()
            .is_some_and(|groups| groups.len() != n)
            || validate_exposures(snapshot.neutral_exposures.as_ref(), n).is_err()
            || snapshot
                .target_bar_vol
                .is_some_and(|value| !value.is_finite() || value <= 0.0)
            || !snapshot.bars_per_year.is_finite()
            || snapshot.bars_per_year <= 0.0
        {
            return Err(PyValueError::new_err(
                "snapshot contains invalid live constraints",
            ));
        }
        self.session
            .restore_state(snapshot.session)
            .map_err(to_py_err)?;
        self.neutral_groups = snapshot.neutral_groups;
        self.neutral_exposures = snapshot.neutral_exposures;
        self.target_bar_vol = snapshot.target_bar_vol;
        self.bars_per_year = snapshot.bars_per_year;
        Ok(())
    }
}

impl PyLiveSession {
    #[allow(clippy::too_many_arguments)]
    fn build_from_refs(
        symbols: Vec<String>,
        signals: &PySignalSet,
        optimiser: &PyOptimiserConfig,
        risk: &PyRiskConfig,
        starting_cash: f64,
        min_trade_notional: f64,
        rebalance_every: usize,
        neutral_groups: Option<Vec<usize>>,
        target_vol_annual: Option<f64>,
        bars_per_year: f64,
        constraints: Option<&PyPortfolioConstraints>,
        py: Python<'_>,
    ) -> PyResult<Self> {
        let neutral_groups =
            neutral_groups.or_else(|| constraints.and_then(|value| value.neutral_groups.clone()));
        let exposures = match constraints.and_then(|value| value.neutral_betas.as_ref()) {
            Some(values) => Some(copy_exposures(py, values, symbols.len())?),
            None => None,
        };
        Self::build(
            symbols,
            signals,
            optimiser,
            risk,
            starting_cash,
            min_trade_notional,
            rebalance_every,
            neutral_groups,
            exposures,
            target_vol_annual.or_else(|| constraints.and_then(|value| value.target_vol_annual)),
            bars_per_year,
        )
    }
}

fn strategy_signature(
    signals: &PySignalSet,
    optimiser: &PyOptimiserConfig,
    risk: &PyRiskConfig,
) -> String {
    format!(
        "{}\n{}\n{}",
        signals.summary(),
        optimiser.summary(),
        risk.summary()
    )
}

fn copy_vector(
    values: Option<PyReadonlyArray1<'_, f64>>,
    expected: usize,
    name: &str,
    finite_only: bool,
) -> PyResult<Option<Vec<f64>>> {
    let Some(values) = values else {
        return Ok(None);
    };
    let row: Vec<f64> = values.as_array().iter().copied().collect();
    if row.len() != expected {
        return Err(to_py_err(TauError::DimensionMismatch {
            expected,
            actual: row.len(),
        }));
    }
    if row
        .iter()
        .any(|value| !value.is_finite() || (!finite_only && *value < 0.0))
    {
        return Err(PyValueError::new_err(format!(
            "{name} values must be finite{}",
            if finite_only { "" } else { " and non-negative" }
        )));
    }
    Ok(Some(row))
}

fn copy_exposures(
    py: Python<'_>,
    value: &Py<PyAny>,
    asset_count: usize,
) -> PyResult<OwnedExposureMatrix> {
    let array = value
        .bind(py)
        .extract::<PyReadonlyArray2<'_, f64>>()
        .map_err(|error| {
            PyValueError::new_err(format!(
                "neutral_betas must be a two-dimensional float64 array: {error}"
            ))
        })?;
    copy_exposures_view(array, asset_count)
}

fn copy_exposures_view(
    array: PyReadonlyArray2<'_, f64>,
    asset_count: usize,
) -> PyResult<OwnedExposureMatrix> {
    let view = array.as_array();
    if view.shape()[1] != asset_count {
        return Err(to_py_err(TauError::DimensionMismatch {
            expected: asset_count,
            actual: view.shape()[1],
        }));
    }
    if view.shape()[0] == 0 {
        return Err(PyValueError::new_err(
            "neutral_betas must contain at least one exposure row",
        ));
    }
    let data = view.iter().copied().collect::<Vec<_>>();
    if data.iter().any(|value| !value.is_finite()) {
        return Err(PyValueError::new_err("neutral_betas values must be finite"));
    }
    Ok(OwnedExposureMatrix {
        rows: view.shape()[0],
        cols: view.shape()[1],
        data,
    })
}

fn validate_exposures(exposures: Option<&OwnedExposureMatrix>, asset_count: usize) -> PyResult<()> {
    if let Some(matrix) = exposures {
        if matrix.cols != asset_count {
            return Err(to_py_err(TauError::DimensionMismatch {
                expected: asset_count,
                actual: matrix.cols,
            }));
        }
        if matrix.rows == 0 || matrix.data.len() != matrix.rows.saturating_mul(matrix.cols) {
            return Err(PyValueError::new_err(
                "neutral_betas snapshot has an invalid shape",
            ));
        }
        if matrix.data.iter().any(|value| !value.is_finite()) {
            return Err(PyValueError::new_err("neutral_betas values must be finite"));
        }
    }
    Ok(())
}
