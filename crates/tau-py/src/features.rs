use numpy::ndarray::Array2;
use numpy::{PyArray2, PyReadonlyArrayDyn};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;

use crate::common::{FlatMatrix, rows_from_numpy};

struct PriceFeatures {
    rows: usize,
    cols: usize,
    log_returns: Vec<f64>,
    momentum: Vec<f64>,
    realised_volatility: Vec<f64>,
}

fn calculate_price_features(prices: FlatMatrix, window: usize) -> PriceFeatures {
    let bar_count = prices.rows;
    let asset_count = prices.cols;
    let mut log_returns = vec![0.0; bar_count * asset_count];
    for bar in 1..bar_count {
        for asset in 0..asset_count {
            let idx = bar * asset_count + asset;
            let previous = (bar - 1) * asset_count + asset;
            log_returns[idx] = (prices.data[idx] / prices.data[previous]).ln();
        }
    }

    let mut momentum = vec![0.0; bar_count * asset_count];
    let mut realised_volatility = vec![0.0; bar_count * asset_count];
    let mut rolling_sum = vec![0.0; asset_count];
    let mut rolling_sum_sq = vec![0.0; asset_count];
    let mut invalid_returns = vec![0usize; asset_count];
    for bar in 1..bar_count {
        let row = bar * asset_count;
        let outgoing_row = bar.saturating_sub(window) * asset_count;
        for asset in 0..asset_count {
            let value = log_returns[row + asset];
            if value.is_finite() {
                rolling_sum[asset] += value;
                rolling_sum_sq[asset] += value * value;
            } else {
                invalid_returns[asset] += 1;
            }

            if bar >= window {
                let outgoing = log_returns[outgoing_row + asset];
                if outgoing.is_finite() {
                    rolling_sum[asset] -= outgoing;
                    rolling_sum_sq[asset] -= outgoing * outgoing;
                } else {
                    invalid_returns[asset] -= 1;
                }
            }

            if bar >= window {
                if invalid_returns[asset] > 0 {
                    momentum[row + asset] = f64::NAN;
                    realised_volatility[row + asset] = f64::NAN;
                    continue;
                }
                let count = window as f64;
                let variance = ((rolling_sum_sq[asset]
                    - rolling_sum[asset] * rolling_sum[asset] / count)
                    / (count - 1.0))
                    .max(0.0);
                momentum[row + asset] = rolling_sum[asset];
                realised_volatility[row + asset] = variance.sqrt();
            }
        }
    }

    PriceFeatures {
        rows: bar_count,
        cols: asset_count,
        log_returns,
        momentum,
        realised_volatility,
    }
}

fn numpy_matrix<'py>(
    py: Python<'py>,
    rows: usize,
    cols: usize,
    values: Vec<f64>,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let array = Array2::from_shape_vec((rows, cols), values)
        .map_err(|error| PyRuntimeError::new_err(error.to_string()))?;
    Ok(PyArray2::from_owned_array(py, array))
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
    let matrix = rows_from_numpy(&prices)?;
    drop(prices);

    let features = py.detach(move || calculate_price_features(matrix, window));
    let result = PyDict::new(py);
    result.set_item(
        "log_returns",
        numpy_matrix(py, features.rows, features.cols, features.log_returns)?,
    )?;
    result.set_item(
        "momentum",
        numpy_matrix(py, features.rows, features.cols, features.momentum)?,
    )?;
    result.set_item(
        "realised_volatility",
        numpy_matrix(
            py,
            features.rows,
            features.cols,
            features.realised_volatility,
        )?,
    )?;
    Ok(result)
}
