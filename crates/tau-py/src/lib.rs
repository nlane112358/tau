mod backtest;
mod common;
mod config;
mod features;
mod live;
mod options;
mod results;
mod synthetic;

use pyo3::prelude::*;
use pyo3::types::PyModule;

use backtest::{
    PyExecutionConfig, PyMarketData, PyPortfolioConstraints, run_backtest, run_backtest_arrays,
};
use config::{
    PyKillSwitchMode, PyOptimiserConfig, PyRiskConfig, PySide, PySignalSet, PyStrategyConfig,
};
use features::price_features;
use live::PyLiveSession;
use options::{
    PyCalendarArbitrageReport, PyDeltaHedgeResult, PyGexProfile, PyGreeks, PyGreeksChain,
    PyOptionKind, PySviFitReport, PySviSlice, analyze_gex_profile_py, bs_greeks, calc_greeks_chain,
    calc_iv, calc_iv_chain, check_calendar_arbitrage, fit_svi, implied_correlation_py,
    net_dealer_gex_at_spot_py, simulate_delta_hedge_py,
};
use results::{PyBacktestResult, PyOrder, PyPerformanceStats};
use synthetic::PySyntheticPath;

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
    module.add_class::<PyOptionKind>()?;
    module.add_class::<PyGreeks>()?;
    module.add_class::<PyGreeksChain>()?;
    module.add_class::<PySviSlice>()?;
    module.add_class::<PySviFitReport>()?;
    module.add_class::<PyCalendarArbitrageReport>()?;
    module.add_class::<PyDeltaHedgeResult>()?;
    module.add_class::<PyGexProfile>()?;
    module.add_class::<PySyntheticPath>()?;
    module.add_function(wrap_pyfunction!(run_backtest, module)?)?;
    module.add_function(wrap_pyfunction!(run_backtest_arrays, module)?)?;
    module.add_function(wrap_pyfunction!(price_features, module)?)?;
    module.add_function(wrap_pyfunction!(calc_iv, module)?)?;
    module.add_function(wrap_pyfunction!(calc_iv_chain, module)?)?;
    module.add_function(wrap_pyfunction!(bs_greeks, module)?)?;
    module.add_function(wrap_pyfunction!(calc_greeks_chain, module)?)?;
    module.add_function(wrap_pyfunction!(fit_svi, module)?)?;
    module.add_function(wrap_pyfunction!(check_calendar_arbitrage, module)?)?;
    module.add_function(wrap_pyfunction!(simulate_delta_hedge_py, module)?)?;
    module.add_function(wrap_pyfunction!(implied_correlation_py, module)?)?;
    module.add_function(wrap_pyfunction!(analyze_gex_profile_py, module)?)?;
    module.add_function(wrap_pyfunction!(net_dealer_gex_at_spot_py, module)?)?;
    module.add("__version__", "0.1.0")?;
    Ok(())
}
