use numpy::PyReadonlyArrayDyn;
use numpy::ndarray::Axis;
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

pub(super) struct FlatMatrix {
    pub(super) rows: usize,
    pub(super) cols: usize,
    pub(super) data: Vec<f64>,
}

impl FlatMatrix {
    pub(super) fn row(&self, row: usize) -> &[f64] {
        let start = row * self.cols;
        &self.data[start..start + self.cols]
    }
}

pub(super) struct FlatMaskMatrix {
    pub(super) cols: usize,
    pub(super) data: Vec<bool>,
}

impl FlatMaskMatrix {
    pub(super) fn row(&self, row: usize) -> &[bool] {
        let start = row * self.cols;
        &self.data[start..start + self.cols]
    }
}

pub(super) struct VecFeed {
    pub(super) timestamps: Vec<i64>,
    pub(super) prices: FlatMatrix,
    next_row: usize,
}

impl VecFeed {
    pub(super) fn new(timestamps: Vec<i64>, prices: FlatMatrix) -> Self {
        Self {
            timestamps,
            prices,
            next_row: 0,
        }
    }
}

impl DataFeed for VecFeed {
    fn next_snapshot(&mut self) -> Result<Option<MarketSnapshot>, TauError> {
        if self.next_row >= self.timestamps.len() {
            return Ok(None);
        }
        let row = self.next_row;
        self.next_row += 1;
        Ok(Some(MarketSnapshot {
            ts_ns: self.timestamps[row],
            prices: self.prices.row(row).to_vec(),
        }))
    }
}

pub(super) fn rows_from_numpy(prices: &PyReadonlyArrayDyn<'_, f64>) -> PyResult<FlatMatrix> {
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

    let mut data = Vec::with_capacity(bar_count * asset_count);
    if dimensions == 1 {
        for (bar, &price) in values.iter().enumerate() {
            if price.is_infinite() || (price.is_finite() && price <= 0.0) {
                return Err(PyValueError::new_err(format!(
                    "price at bar {bar}, asset 0 must be positive or NaN"
                )));
            }
            data.push(price);
        }
    } else {
        for bar in 0..bar_count {
            let row = values.index_axis(Axis(0), bar);
            for (asset, &price) in row.iter().enumerate() {
                if price.is_infinite() || (price.is_finite() && price <= 0.0) {
                    return Err(PyValueError::new_err(format!(
                        "price at bar {bar}, asset {asset} must be positive or NaN"
                    )));
                }
                data.push(price);
            }
        }
    }

    Ok(FlatMatrix {
        rows: bar_count,
        cols: asset_count,
        data,
    })
}

pub(super) fn mask_matrix_from_numpy(
    mask: &numpy::PyReadonlyArray2<'_, bool>,
    rows: usize,
    cols: usize,
    name: &str,
) -> PyResult<FlatMaskMatrix> {
    let view = mask.as_array();
    if view.shape() != [rows, cols] {
        return Err(PyValueError::new_err(format!(
            "{name} shape {:?} does not match ({rows}, {cols})",
            view.shape()
        )));
    }
    Ok(FlatMaskMatrix {
        cols,
        data: view.iter().copied().collect(),
    })
}
