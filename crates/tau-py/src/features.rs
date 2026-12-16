use numpy::{PyArray2, PyReadonlyArrayDyn};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;

use crate::common::rows_from_numpy;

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
pub(super) fn price_features<'py>(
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
