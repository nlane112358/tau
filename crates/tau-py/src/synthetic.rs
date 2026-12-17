use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use tau_data::synthetic::{
    Contract, Expiry, MarketConfig, MarketFrame, MarketPath, PhysicalModel, PricingModel, Regime,
    Settlement, Shock,
};

use crate::common::to_py_err;

fn scenario_config(steps: u32, scenario: &str) -> PyResult<MarketConfig> {
    let mut config = MarketConfig {
        steps,
        expiries: Vec::new(),
        ..MarketConfig::default()
    };
    config.expiries.extend([
        Expiry {
            listed_step: 0,
            expiry_step: 30,
        },
        Expiry {
            listed_step: 0,
            expiry_step: 60,
        },
    ]);
    for listed_step in (0..=steps).step_by(30) {
        config.expiries.push(Expiry {
            listed_step,
            expiry_step: listed_step + 90,
        });
    }

    match scenario {
        "baseline" => {}
        "no_q_shift_jumps" => {
            config.pricing = PricingModel {
                variance_shift: 0.0,
                jump_intensity: 0.0,
                ..config.pricing
            };
        }
        "high_variance" => config.regimes.push(Regime {
            start_step: (steps / 2).max(1),
            model: PhysicalModel {
                long_run_variance: 0.16,
                vol_of_vol: 0.6,
                ..config.physical
            },
        }),
        "scheduled_crash" => config.shocks.push(Shock {
            step: (steps / 2).max(1),
            log_return: -0.20,
            variance_add: 0.15,
        }),
        _ => {
            return Err(PyValueError::new_err(
                "scenario must be 'baseline', 'no_q_shift_jumps', 'high_variance', or 'scheduled_crash'",
            ));
        }
    }
    config.validate().map_err(to_py_err)?;
    Ok(config)
}

fn kind_name(contract: Contract) -> &'static str {
    match contract.kind {
        tau_data::synthetic::OptionKind::Call => "call",
        tau_data::synthetic::OptionKind::Put => "put",
    }
}

fn set_contract(dict: &Bound<'_, PyDict>, contract: Contract) -> PyResult<()> {
    dict.set_item("contract_id", contract.id)?;
    dict.set_item("listed_step", contract.listed_step)?;
    dict.set_item("expiry_step", contract.expiry_step)?;
    dict.set_item("expiry_ts_ns", contract.expiry_ts_ns)?;
    dict.set_item("strike", contract.strike)?;
    dict.set_item("kind", kind_name(contract))?;
    dict.set_item("multiplier", contract.multiplier)?;
    Ok(())
}

fn frame_to_python(py: Python<'_>, frame: MarketFrame) -> PyResult<Py<PyDict>> {
    let result = PyDict::new(py);
    result.set_item("path_id", frame.path_id)?;
    result.set_item("step", frame.step)?;
    result.set_item("ts_ns", frame.ts_ns)?;
    result.set_item("spot", frame.spot)?;
    result.set_item("rate", frame.rate)?;
    result.set_item("dividend_yield", frame.dividend_yield)?;

    let quotes = PyList::empty(py);
    for quote in frame.quotes {
        let row = PyDict::new(py);
        set_contract(&row, quote.contract)?;
        row.set_item("path_id", frame.path_id)?;
        row.set_item("step", frame.step)?;
        row.set_item("ts_ns", frame.ts_ns)?;
        row.set_item("bid", quote.bid)?;
        row.set_item("ask", quote.ask)?;
        row.set_item("bid_size", quote.bid_size)?;
        row.set_item("ask_size", quote.ask_size)?;
        quotes.append(row)?;
    }
    result.set_item("quotes", quotes)?;

    let settlements = PyList::empty(py);
    for settlement in frame.settlements {
        settlements.append(settlement_to_python(
            py,
            frame.path_id,
            frame.step,
            frame.ts_ns,
            settlement,
        )?)?;
    }
    result.set_item("settlements", settlements)?;
    Ok(result.unbind())
}

fn settlement_to_python<'py>(
    py: Python<'py>,
    path_id: u64,
    step: u32,
    ts_ns: i64,
    settlement: Settlement,
) -> PyResult<Bound<'py, PyDict>> {
    let row = PyDict::new(py);
    set_contract(&row, settlement.contract)?;
    row.set_item("path_id", path_id)?;
    row.set_item("step", step)?;
    row.set_item("ts_ns", ts_ns)?;
    row.set_item("payoff", settlement.payoff)?;
    Ok(row)
}

/// Stream one synthetic options path as dictionaries of observable market data.
#[pyclass(name = "SyntheticPath")]
pub(super) struct PySyntheticPath {
    path: MarketPath,
}

#[pymethods]
impl PySyntheticPath {
    #[new]
    #[pyo3(signature = (steps=90, seed=42, path_id=0, scenario="baseline"))]
    fn new(steps: u32, seed: u64, path_id: u64, scenario: &str) -> PyResult<Self> {
        if !(1..=3650).contains(&steps) {
            return Err(PyValueError::new_err("steps must be between 1 and 3650"));
        }
        let config = scenario_config(steps, scenario)?;
        let path = MarketPath::new(config, seed, path_id).map_err(to_py_err)?;
        Ok(Self { path })
    }

    fn __iter__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> {
        slf
    }

    fn __next__(&mut self, py: Python<'_>) -> PyResult<Option<Py<PyDict>>> {
        let Some(frame) = self.path.next_frame().map_err(to_py_err)? else {
            return Ok(None);
        };
        Ok(Some(frame_to_python(py, frame)?))
    }
}
