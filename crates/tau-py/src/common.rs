use std::collections::VecDeque;

use numpy::ndarray::Axis;
use numpy::PyReadonlyArrayDyn;
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use tau_core::prelude::*;

pub(super) fn to_py_err(error: TauError) -> PyErr {
    let message = error.to_string();
    match error {
        TauError::InvalidConfig(_)
        | TauError::DimensionMismatch { .. }
        | TauError::InvalidMarketData(_) => PyValueError::new_err(message),
        TauError::RiskBreach(_) | TauError::FeedError(_) | TauError::BrokerError(_) => {
            PyRuntimeError::new_err(message)
        }
    }
}

pub(super) struct VecFeed {
    pub(super) snapshots: VecDeque<MarketSnapshot>,
}

impl DataFeed for VecFeed {
    fn next_snapshot(&mut self) -> Result<Option<MarketSnapshot>, TauError> {
        Ok(self.snapshots.pop_front())
    }
}

pub(super) fn rows_from_numpy(prices: &PyReadonlyArrayDyn<'_, f64>) -> PyResult<Vec<Vec<f64>>> {
    let values = prices.as_array();
    let dimensions = values.ndim();
    if dimensions != 1 && dimensions != 2 {
        return Err(PyValueError::new_err(
            "prices must be a one-dimensional series or two-dimensional bar-by-asset matrix",
        ));
    }
    let shape = values.shape();
    let (bar_count, asset_count) = if dimensions == 1 {
        (shape[0], 1)
    } else {
        (shape[0], shape[1])
    };
    if bar_count == 0 || asset_count == 0 {
        return Err(PyValueError::new_err(
            "prices must contain at least one bar and one asset",
        ));
    }

    let mut rows = Vec::with_capacity(bar_count);
    if dimensions == 1 {
        for (bar, &price) in values.iter().enumerate() {
            if !price.is_finite() || price <= 0.0 {
                return Err(PyValueError::new_err(format!(
                    "price at bar {bar}, asset 0 must be finite and positive"
                )));
            }
            rows.push(vec![price]);
        }
    } else {
        for bar in 0..bar_count {
            let row = values.index_axis(Axis(0), bar);
            let mut row_prices = Vec::with_capacity(asset_count);
            for (asset, &price) in row.iter().enumerate() {
                if !price.is_finite() || price <= 0.0 {
                    return Err(PyValueError::new_err(format!(
                        "price at bar {bar}, asset {asset} must be finite and positive"
                    )));
                }
                row_prices.push(price);
            }
            rows.push(row_prices);
        }
    }
    Ok(rows)
}
