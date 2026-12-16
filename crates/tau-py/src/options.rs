use numpy::PyReadonlyArray1;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use tau_core::vol::{OptionKind, SmileQuote, fit_svi_slice, implied_vol as core_iv};

use crate::common::to_py_err;

#[pyfunction]
#[pyo3(signature = (market_price, spot, strike, t_years, rate, div_yield, is_call=true))]
pub(super) fn calc_iv(
    market_price: f64,
    spot: f64,
    strike: f64,
    t_years: f64,
    rate: f64,
    div_yield: f64,
    is_call: bool,
) -> PyResult<f64> {
    let kind = if is_call {
        OptionKind::Call
    } else {
        OptionKind::Put
    };
    core_iv(market_price, spot, strike, t_years, rate, div_yield, kind).map_err(to_py_err)
}

#[pyfunction]
#[pyo3(signature = (strikes, ivs, weights, forward, t_years))]
pub(super) fn fit_svi<'py>(
    py: Python<'py>,
    strikes: PyReadonlyArray1<'py, f64>,
    ivs: PyReadonlyArray1<'py, f64>,
    weights: PyReadonlyArray1<'py, f64>,
    forward: f64,
    t_years: f64,
) -> PyResult<(f64, f64, f64, f64, f64, f64, bool)> {
    let quotes = {
        let strikes_view = strikes.as_array();
        let ivs_view = ivs.as_array();
        let weights_view = weights.as_array();
        if strikes_view.len() != ivs_view.len() || strikes_view.len() != weights_view.len() {
            return Err(PyValueError::new_err(
                "strikes, ivs, and weights must have the same length",
            ));
        }
        strikes_view
            .iter()
            .zip(ivs_view.iter())
            .zip(weights_view.iter())
            .map(|((&strike, &iv), &weight)| SmileQuote { strike, iv, weight })
            .collect::<Vec<_>>()
    };

    drop(strikes);
    drop(ivs);
    drop(weights);

    let report = py
        .detach(move || fit_svi_slice(&quotes, forward, t_years))
        .map_err(to_py_err)?;

    Ok((
        report.slice.a,
        report.slice.b,
        report.slice.rho,
        report.slice.m,
        report.slice.sigma,
        report.rmse_vol,
        report.butterfly_arb_free,
    ))
}
