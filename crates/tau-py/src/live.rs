use numpy::{PyArray1, PyReadonlyArray1};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use tau_core::prelude::*;

use crate::common::to_py_err;
use crate::config::{PyOptimiserConfig, PyRiskConfig, PySide, PySignalSet};
use crate::results::{PyOrder, PyPerformanceStats};

#[pyclass(name = "LiveSession")]
pub(super) struct PyLiveSession {
    session: TradingSession<Box<dyn Optimiser>>,
    neutral_groups: Option<Vec<usize>>,
    target_bar_vol: Option<f64>,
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
        rebalance_every=1,
        neutral_groups=None,
        target_vol_annual=None,
        bars_per_year=252.0,
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        symbols: Vec<String>,
        signals: PyRef<'_, PySignalSet>,
        optimiser: PyRef<'_, PyOptimiserConfig>,
        risk: PyRef<'_, PyRiskConfig>,
        starting_cash: f64,
        min_trade_notional: f64,
        rebalance_every: usize,
        neutral_groups: Option<Vec<usize>>,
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
        let optimiser = optimiser.build_optimiser().map_err(to_py_err)?;
        let risk_guard = risk.build_guard().map_err(to_py_err)?;
        let portfolio = PortfolioState::new(starting_cash, symbols).map_err(to_py_err)?;
        if let Some(groups) = blender.group_ids() {
            if groups.len() != portfolio.asset_count() {
                return Err(to_py_err(TauError::DimensionMismatch {
                    expected: portfolio.asset_count(),
                    actual: groups.len(),
                }));
            }
        }
        if let Some(groups) = &neutral_groups {
            if groups.len() != portfolio.asset_count() {
                return Err(to_py_err(TauError::DimensionMismatch {
                    expected: portfolio.asset_count(),
                    actual: groups.len(),
                }));
            }
        }
        let session = TradingSession::new(
            blender,
            optimiser,
            risk_guard,
            portfolio,
            min_trade_notional,
            rebalance_every,
        )
        .map_err(to_py_err)?;

        Ok(Self {
            session,
            neutral_groups,
            target_bar_vol,
        })
    }

    /// Feed one live bar and return risk-approved orders for the caller's broker.
    #[pyo3(signature = (ts_ns, prices, external_score=None, tc_bps=None, neutral_beta=None))]
    fn on_bar<'py>(
        &mut self,
        ts_ns: i64,
        prices: PyReadonlyArray1<'py, f64>,
        external_score: Option<PyReadonlyArray1<'py, f64>>,
        tc_bps: Option<PyReadonlyArray1<'py, f64>>,
        neutral_beta: Option<PyReadonlyArray1<'py, f64>>,
    ) -> PyResult<Vec<PyOrder>> {
        let snapshot = MarketSnapshot {
            ts_ns,
            prices: prices.as_array().iter().copied().collect(),
        };
        let n = self.session.portfolio().asset_count();
        let ext_vec: Option<Vec<f64>> = match external_score {
            Some(arr) => {
                let vals: Vec<f64> = arr.as_array().iter().copied().collect();
                if vals.len() != n {
                    return Err(to_py_err(TauError::DimensionMismatch {
                        expected: n,
                        actual: vals.len(),
                    }));
                }
                if vals.iter().any(|x| !x.is_finite()) {
                    return Err(PyValueError::new_err(
                        "external_score values must be finite",
                    ));
                }
                Some(vals)
            }
            None => None,
        };
        let tc_vec: Option<Vec<f64>> = match tc_bps {
            Some(arr) => {
                let vals: Vec<f64> = arr.as_array().iter().copied().collect();
                if vals.len() != n {
                    return Err(to_py_err(TauError::DimensionMismatch {
                        expected: n,
                        actual: vals.len(),
                    }));
                }
                if vals.iter().any(|&x| !x.is_finite() || x < 0.0) {
                    return Err(PyValueError::new_err(
                        "tc_bps values must be finite and non-negative",
                    ));
                }
                Some(vals)
            }
            None => None,
        };
        let beta_storage: Option<[Vec<f64>; 1]> = match neutral_beta {
            Some(arr) => {
                let vals: Vec<f64> = arr.as_array().iter().copied().collect();
                if vals.len() != n {
                    return Err(to_py_err(TauError::DimensionMismatch {
                        expected: n,
                        actual: vals.len(),
                    }));
                }
                if vals.iter().any(|x| !x.is_finite()) {
                    return Err(PyValueError::new_err("neutral_beta values must be finite"));
                }
                Some([vals])
            }
            None => None,
        };
        self.session.update_market(&snapshot).map_err(to_py_err)?;
        let ctx = RebalanceContext {
            tc_bps: tc_vec.as_deref(),
            neutral_exposures: beta_storage.as_ref().map(|rows| rows.as_slice()),
            neutral_groups: self.neutral_groups.as_deref(),
            target_bar_vol: self.target_bar_vol,
            ..Default::default()
        };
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
    #[pyo3(signature = (asset_idx, side, qty, fill_price, fee=0.0))]
    fn on_fill(
        &mut self,
        asset_idx: usize,
        side: PySide,
        qty: f64,
        fill_price: f64,
        fee: f64,
    ) -> PyResult<()> {
        self.session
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

    #[pyo3(signature = (bars_per_year=252.0))]
    fn stats(&self, bars_per_year: f64) -> PyResult<PyPerformanceStats> {
        if !bars_per_year.is_finite() || bars_per_year <= 0.0 {
            return Err(PyValueError::new_err(
                "bars_per_year must be finite and positive",
            ));
        }
        Ok(self.session.portfolio().stats(bars_per_year).into())
    }
}
