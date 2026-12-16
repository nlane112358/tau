use numpy::ndarray::Array2;
use numpy::{PyArray1, PyArray2};
use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;
use tau_core::prelude::*;

use crate::config::PySide;

#[pyclass(get_all, name = "Order")]
#[derive(Clone, Debug)]
pub(super) struct PyOrder {
    pub(super) asset_idx: usize,
    pub(super) symbol: String,
    pub(super) side: PySide,
    pub(super) qty: f64,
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
pub(super) struct PyPerformanceStats {
    pub(super) final_nav: f64,
    pub(super) total_return: f64,
    pub(super) annualised_sharpe: f64,
    pub(super) max_drawdown: f64,
    pub(super) avg_bar_turnover: f64,
    pub(super) total_fees: f64,
    pub(super) bar_count: usize,
    pub(super) positive_bar_rate: f64,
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
pub(super) struct PyBacktestResult {
    pub(super) stats: PyPerformanceStats,
    pub(super) flatten_events: u64,
    pub(super) nav_curve: Vec<f64>,
    pub(super) drawdown_curve: Vec<f64>,
    pub(super) returns: Vec<f64>,
    pub(super) weights: Vec<f64>,
    pub(super) weight_rows: usize,
    pub(super) weight_cols: usize,
    pub(super) timestamps: Vec<i64>,
    pub(super) symbols: Vec<String>,
    pub(super) config_snapshot: String,
}

#[pymethods]
impl PyBacktestResult {
    #[getter]
    fn timestamps<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<i64>> {
        PyArray1::from_vec(py, self.timestamps.clone())
    }

    #[getter]
    fn symbols(&self) -> Vec<String> {
        self.symbols.clone()
    }

    #[getter]
    fn config_snapshot(&self) -> String {
        self.config_snapshot.clone()
    }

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
        let array =
            Array2::from_shape_vec((self.weight_rows, self.weight_cols), self.weights.clone())
                .map_err(|error| PyRuntimeError::new_err(error.to_string()))?;
        Ok(PyArray2::from_owned_array(py, array))
    }

    fn __repr__(&self) -> String {
        format!(
            "BacktestResult({}, flattens={})",
            self.stats.__repr__(),
            self.flatten_events
        )
    }
}
