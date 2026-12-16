mod backtest;
mod common;
mod config;
mod features;
mod live;
mod options;
mod results;

use pyo3::prelude::*;
use pyo3::types::PyModule;

use backtest::{
    run_backtest, run_backtest_arrays, PyExecutionConfig, PyMarketData, PyPortfolioConstraints,
};
use config::{
    PyKillSwitchMode, PyOptimiserConfig, PyRiskConfig, PySide, PySignalSet, PyStrategyConfig,
};
use features::price_features;
use live::PyLiveSession;
use options::{calc_iv, fit_svi};
use results::{PyBacktestResult, PyOrder, PyPerformanceStats};

#[pymodule]
fn _core(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PySide>()?;
    module.add_class::<PyKillSwitchMode>()?;
    module.add_class::<PySignalSet>()?;
    module.add_class::<PyOptimiserConfig>()?;
    module.add_class::<PyRiskConfig>()?;
    module.add_class::<PyStrategyConfig>()?;
    module.add_class::<PyMarketData>()?;
    module.add_class::<PyExecutionConfig>()?;
    module.add_class::<PyPortfolioConstraints>()?;
    module.add_class::<PyOrder>()?;
    module.add_class::<PyPerformanceStats>()?;
    module.add_class::<PyBacktestResult>()?;
    module.add_class::<PyLiveSession>()?;
    module.add_function(wrap_pyfunction!(run_backtest, module)?)?;
    module.add_function(wrap_pyfunction!(run_backtest_arrays, module)?)?;
    module.add_function(wrap_pyfunction!(price_features, module)?)?;
    module.add_function(wrap_pyfunction!(calc_iv, module)?)?;
    module.add_function(wrap_pyfunction!(fit_svi, module)?)?;
    module.add("__version__", "0.1.0")?;
    Ok(())
}
