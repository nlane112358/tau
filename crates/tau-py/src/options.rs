use numpy::{PyArray1, PyReadonlyArray1};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use tau_core::vol::{
    ChainContract, DeltaHedgeConfig, DeltaHedgeResult, GexProfile, Greeks, HedgePolicy, OptionKind,
    OptionPathStep, SmileQuote, SviFitReport, SviSlice,
    analyze_gex_profile as core_analyze_gex_profile, black_scholes, fit_svi_slice,
    implied_correlation as core_implied_correlation, implied_vol as core_iv,
    net_dealer_gex_at_spot as core_net_dealer_gex_at_spot, simulate_delta_hedge,
};

use crate::common::to_py_err;

#[pyclass(eq, eq_int, from_py_object, name = "OptionKind")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum PyOptionKind {
    Call,
    Put,
}

impl From<PyOptionKind> for OptionKind {
    fn from(value: PyOptionKind) -> Self {
        match value {
            PyOptionKind::Call => Self::Call,
            PyOptionKind::Put => Self::Put,
        }
    }
}

#[pyclass(get_all, name = "Greeks")]
#[derive(Clone)]
pub(super) struct PyGreeks {
    price: f64,
    delta: f64,
    gamma: f64,
    vega: f64,
    theta_per_day: f64,
    vanna: f64,
    charm_per_day: f64,
}

impl From<Greeks> for PyGreeks {
    fn from(value: Greeks) -> Self {
        Self {
            price: value.price,
            delta: value.delta,
            gamma: value.gamma,
            vega: value.vega,
            theta_per_day: value.theta_per_day,
            vanna: value.vanna,
            charm_per_day: value.charm_per_day,
        }
    }
}

#[pyclass(name = "GreeksChain")]
pub(super) struct PyGreeksChain {
    price: Vec<f64>,
    delta: Vec<f64>,
    gamma: Vec<f64>,
    vega: Vec<f64>,
    theta_per_day: Vec<f64>,
    vanna: Vec<f64>,
    charm_per_day: Vec<f64>,
}

#[pymethods]
impl PyGreeksChain {
    #[getter]
    fn price<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_vec(py, self.price.clone())
    }

    #[getter]
    fn delta<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_vec(py, self.delta.clone())
    }

    #[getter]
    fn gamma<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_vec(py, self.gamma.clone())
    }

    #[getter]
    fn vega<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_vec(py, self.vega.clone())
    }

    #[getter]
    fn theta_per_day<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_vec(py, self.theta_per_day.clone())
    }

    #[getter]
    fn vanna<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_vec(py, self.vanna.clone())
    }

    #[getter]
    fn charm_per_day<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_vec(py, self.charm_per_day.clone())
    }
}

#[pyfunction]
#[pyo3(signature = (spot, strike, t_years, rate, div_yield, vol, kind=None))]
pub(super) fn bs_greeks(
    spot: f64,
    strike: f64,
    t_years: f64,
    rate: f64,
    div_yield: f64,
    vol: f64,
    kind: Option<PyOptionKind>,
) -> PyResult<PyGreeks> {
    black_scholes(
        spot,
        strike,
        t_years,
        rate,
        div_yield,
        vol,
        kind.unwrap_or(PyOptionKind::Call).into(),
    )
    .map(PyGreeks::from)
    .map_err(to_py_err)
}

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
    core_iv(
        market_price,
        spot,
        strike,
        t_years,
        rate,
        div_yield,
        if is_call {
            OptionKind::Call
        } else {
            OptionKind::Put
        },
    )
    .map_err(to_py_err)
}

#[pyfunction]
#[pyo3(signature = (market_prices, spots, strikes, t_years, rate, div_yield, is_call=true))]
#[allow(clippy::too_many_arguments)]
pub(super) fn calc_iv_chain<'py>(
    py: Python<'py>,
    market_prices: PyReadonlyArray1<'py, f64>,
    spots: PyReadonlyArray1<'py, f64>,
    strikes: PyReadonlyArray1<'py, f64>,
    t_years: f64,
    rate: f64,
    div_yield: f64,
    is_call: bool,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let market_prices = market_prices.as_array().iter().copied().collect::<Vec<_>>();
    let spots = spots.as_array().iter().copied().collect::<Vec<_>>();
    let strikes = strikes.as_array().iter().copied().collect::<Vec<_>>();
    validate_chain_lengths(&[market_prices.len(), spots.len(), strikes.len()])?;
    let kind = option_kind(is_call);
    let ivs = py
        .detach(move || {
            market_prices
                .iter()
                .zip(&spots)
                .zip(&strikes)
                .map(|((&market_price, &spot), &strike)| {
                    core_iv(market_price, spot, strike, t_years, rate, div_yield, kind)
                })
                .collect::<Result<Vec<_>, _>>()
        })
        .map_err(to_py_err)?;
    Ok(PyArray1::from_vec(py, ivs))
}

#[pyfunction]
#[pyo3(signature = (spots, strikes, vols, t_years, rate, div_yield, is_call=true))]
#[allow(clippy::too_many_arguments)]
pub(super) fn calc_greeks_chain<'py>(
    py: Python<'py>,
    spots: PyReadonlyArray1<'py, f64>,
    strikes: PyReadonlyArray1<'py, f64>,
    vols: PyReadonlyArray1<'py, f64>,
    t_years: f64,
    rate: f64,
    div_yield: f64,
    is_call: bool,
) -> PyResult<PyGreeksChain> {
    let spots = spots.as_array().iter().copied().collect::<Vec<_>>();
    let strikes = strikes.as_array().iter().copied().collect::<Vec<_>>();
    let vols = vols.as_array().iter().copied().collect::<Vec<_>>();
    validate_chain_lengths(&[spots.len(), strikes.len(), vols.len()])?;
    let kind = option_kind(is_call);
    let greeks = py
        .detach(move || {
            spots
                .iter()
                .zip(&strikes)
                .zip(&vols)
                .map(|((&spot, &strike), &vol)| {
                    black_scholes(spot, strike, t_years, rate, div_yield, vol, kind)
                })
                .collect::<Result<Vec<_>, _>>()
        })
        .map_err(to_py_err)?;
    Ok(PyGreeksChain {
        price: greeks.iter().map(|g| g.price).collect(),
        delta: greeks.iter().map(|g| g.delta).collect(),
        gamma: greeks.iter().map(|g| g.gamma).collect(),
        vega: greeks.iter().map(|g| g.vega).collect(),
        theta_per_day: greeks.iter().map(|g| g.theta_per_day).collect(),
        vanna: greeks.iter().map(|g| g.vanna).collect(),
        charm_per_day: greeks.iter().map(|g| g.charm_per_day).collect(),
    })
}

#[pyclass(name = "SviSlice")]
#[derive(Clone, Copy)]
pub(super) struct PySviSlice {
    inner: SviSlice,
}

#[pymethods]
impl PySviSlice {
    #[new]
    fn new(a: f64, b: f64, rho: f64, m: f64, sigma: f64, t_years: f64) -> PyResult<Self> {
        if [a, b, rho, m, sigma, t_years]
            .iter()
            .any(|value| !value.is_finite())
            || b < 0.0
            || rho.abs() >= 1.0
            || sigma <= 0.0
            || t_years <= 0.0
        {
            return Err(PyValueError::new_err(
                "SVI parameters must be finite with b >= 0, |rho| < 1, sigma > 0, and t_years > 0",
            ));
        }
        Ok(Self {
            inner: SviSlice {
                a,
                b,
                rho,
                m,
                sigma,
                t_years,
            },
        })
    }

    #[getter]
    fn a(&self) -> f64 {
        self.inner.a
    }

    #[getter]
    fn b(&self) -> f64 {
        self.inner.b
    }

    #[getter]
    fn rho(&self) -> f64 {
        self.inner.rho
    }

    #[getter]
    fn m(&self) -> f64 {
        self.inner.m
    }

    #[getter]
    fn sigma(&self) -> f64 {
        self.inner.sigma
    }

    #[getter]
    fn t_years(&self) -> f64 {
        self.inner.t_years
    }

    fn total_variance(&self, k: f64) -> f64 {
        self.inner.total_variance(k)
    }

    fn implied_vol(&self, k: f64) -> f64 {
        self.inner.implied_vol(k)
    }

    fn implied_vol_for_strike(&self, strike: f64, forward: f64) -> PyResult<f64> {
        if !strike.is_finite() || strike <= 0.0 || !forward.is_finite() || forward <= 0.0 {
            return Err(PyValueError::new_err(
                "strike and forward must be finite and positive",
            ));
        }
        Ok(self.inner.implied_vol_for_strike(strike, forward))
    }

    fn butterfly_arb_score(&self, k: f64) -> f64 {
        self.inner.butterfly_arb_score(k)
    }

    #[pyo3(signature = (k_min=-2.0, k_max=2.0, steps=101))]
    fn min_butterfly_score(&self, k_min: f64, k_max: f64, steps: usize) -> PyResult<f64> {
        if !k_min.is_finite() || !k_max.is_finite() || k_min >= k_max {
            return Err(PyValueError::new_err(
                "k_min and k_max must be finite with k_min < k_max",
            ));
        }
        Ok(self.inner.min_butterfly_score(k_min, k_max, steps))
    }
}

#[pyclass(name = "SviFitReport")]
pub(super) struct PySviFitReport {
    inner: SviFitReport,
}

#[pymethods]
impl PySviFitReport {
    #[getter]
    fn slice(&self, py: Python<'_>) -> PyResult<Py<PySviSlice>> {
        Py::new(
            py,
            PySviSlice {
                inner: self.inner.slice,
            },
        )
    }

    #[getter]
    fn a(&self) -> f64 {
        self.inner.slice.a
    }

    #[getter]
    fn b(&self) -> f64 {
        self.inner.slice.b
    }

    #[getter]
    fn rho(&self) -> f64 {
        self.inner.slice.rho
    }

    #[getter]
    fn m(&self) -> f64 {
        self.inner.slice.m
    }

    #[getter]
    fn sigma(&self) -> f64 {
        self.inner.slice.sigma
    }

    #[getter]
    fn t_years(&self) -> f64 {
        self.inner.slice.t_years
    }

    #[getter]
    fn rmse_vol(&self) -> f64 {
        self.inner.rmse_vol
    }

    #[getter]
    fn max_abs_vol_err(&self) -> f64 {
        self.inner.max_abs_vol_err
    }

    #[getter]
    fn butterfly_arb_free(&self) -> bool {
        self.inner.butterfly_arb_free
    }

    #[getter]
    fn min_g_score(&self) -> f64 {
        self.inner.min_g_score
    }

    fn as_dict(&self, py: Python<'_>) -> PyResult<Py<PyDict>> {
        let out = PyDict::new(py);
        out.set_item("a", self.inner.slice.a)?;
        out.set_item("b", self.inner.slice.b)?;
        out.set_item("rho", self.inner.slice.rho)?;
        out.set_item("m", self.inner.slice.m)?;
        out.set_item("sigma", self.inner.slice.sigma)?;
        out.set_item("t_years", self.inner.slice.t_years)?;
        out.set_item("rmse_vol", self.inner.rmse_vol)?;
        out.set_item("max_abs_vol_err", self.inner.max_abs_vol_err)?;
        out.set_item("butterfly_arb_free", self.inner.butterfly_arb_free)?;
        out.set_item("min_g_score", self.inner.min_g_score)?;
        Ok(out.unbind())
    }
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
) -> PyResult<PySviFitReport> {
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
    Ok(PySviFitReport { inner: report })
}

#[pyclass(get_all, name = "CalendarArbitrageReport")]
pub(super) struct PyCalendarArbitrageReport {
    calendar_arb_free: bool,
    min_total_variance_spread: f64,
    shorter_expiry_years: f64,
    longer_expiry_years: f64,
    log_moneyness_at_min: f64,
}

#[pyfunction]
#[pyo3(signature = (slices, k_min=-2.0, k_max=2.0, steps=201, tolerance=1e-10))]
pub(super) fn check_calendar_arbitrage(
    slices: Vec<PyRef<'_, PySviSlice>>,
    k_min: f64,
    k_max: f64,
    steps: usize,
    tolerance: f64,
) -> PyResult<PyCalendarArbitrageReport> {
    if slices.len() < 2 {
        return Err(PyValueError::new_err(
            "at least two SVI slices are required for a calendar check",
        ));
    }
    if !k_min.is_finite()
        || !k_max.is_finite()
        || k_min >= k_max
        || steps == 0
        || !tolerance.is_finite()
        || tolerance < 0.0
    {
        return Err(PyValueError::new_err(
            "k range, steps, and tolerance are invalid",
        ));
    }
    let mut slices = slices.iter().map(|slice| slice.inner).collect::<Vec<_>>();
    slices.sort_by(|a, b| a.t_years.total_cmp(&b.t_years));
    if slices
        .iter()
        .any(|slice| !slice.t_years.is_finite() || slice.t_years <= 0.0)
        || slices
            .windows(2)
            .any(|pair| pair[0].t_years >= pair[1].t_years)
    {
        return Err(PyValueError::new_err(
            "SVI slices must have distinct positive expiries",
        ));
    }

    let mut min_spread = f64::INFINITY;
    let mut shorter_expiry_years = 0.0;
    let mut longer_expiry_years = 0.0;
    let mut log_moneyness_at_min = k_min;
    for pair in slices.windows(2) {
        let shorter = pair[0];
        let longer = pair[1];
        for step in 0..=steps {
            let k = k_min + (k_max - k_min) * (step as f64 / steps as f64);
            let spread = longer.total_variance(k) - shorter.total_variance(k);
            if spread < min_spread {
                min_spread = spread;
                shorter_expiry_years = shorter.t_years;
                longer_expiry_years = longer.t_years;
                log_moneyness_at_min = k;
            }
        }
    }
    Ok(PyCalendarArbitrageReport {
        calendar_arb_free: min_spread >= -tolerance,
        min_total_variance_spread: min_spread,
        shorter_expiry_years,
        longer_expiry_years,
        log_moneyness_at_min,
    })
}

#[pyclass(name = "DeltaHedgeResult")]
pub(super) struct PyDeltaHedgeResult {
    inner: DeltaHedgeResult,
}

#[pymethods]
impl PyDeltaHedgeResult {
    #[getter]
    fn total_pnl(&self) -> f64 {
        self.inner.total_pnl
    }

    #[getter]
    fn option_pnl(&self) -> f64 {
        self.inner.option_pnl
    }

    #[getter]
    fn hedge_pnl(&self) -> f64 {
        self.inner.hedge_pnl
    }

    #[getter]
    fn total_hedge_costs(&self) -> f64 {
        self.inner.total_hedge_costs
    }

    #[getter]
    fn theoretical_gamma_theta_pnl(&self) -> f64 {
        self.inner.theoretical_gamma_theta_pnl
    }

    #[getter]
    fn realized_vol_annualized(&self) -> f64 {
        self.inner.realized_vol_annualized
    }

    #[getter]
    fn entry_implied_vol(&self) -> f64 {
        self.inner.entry_implied_vol
    }

    #[getter]
    fn rehedge_count(&self) -> usize {
        self.inner.rehedge_count
    }

    #[getter]
    fn equity_curve<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_vec(py, self.inner.equity_curve.clone())
    }
}

#[pyfunction(name = "simulate_delta_hedge")]
#[pyo3(signature = (
    t_years_remaining,
    spots,
    implied_vols,
    strike,
    rate,
    div_yield,
    is_call=true,
    option_qty=1.0,
    multiplier=100.0,
    hedge_half_spread_bps=0.0,
    hedge_commission_per_unit=0.0,
    policy="every_step",
    max_delta_drift=None,
))]
#[allow(clippy::too_many_arguments)]
pub(super) fn simulate_delta_hedge_py<'py>(
    py: Python<'py>,
    t_years_remaining: PyReadonlyArray1<'py, f64>,
    spots: PyReadonlyArray1<'py, f64>,
    implied_vols: PyReadonlyArray1<'py, f64>,
    strike: f64,
    rate: f64,
    div_yield: f64,
    is_call: bool,
    option_qty: f64,
    multiplier: f64,
    hedge_half_spread_bps: f64,
    hedge_commission_per_unit: f64,
    policy: &str,
    max_delta_drift: Option<f64>,
) -> PyResult<PyDeltaHedgeResult> {
    let times = t_years_remaining
        .as_array()
        .iter()
        .copied()
        .collect::<Vec<_>>();
    let spots = spots.as_array().iter().copied().collect::<Vec<_>>();
    let vols = implied_vols.as_array().iter().copied().collect::<Vec<_>>();
    validate_chain_lengths(&[times.len(), spots.len(), vols.len()])?;
    let path = times
        .into_iter()
        .zip(spots)
        .zip(vols)
        .map(|((t_years_remaining, spot), implied_vol)| OptionPathStep {
            t_years_remaining,
            spot,
            implied_vol,
        })
        .collect::<Vec<_>>();
    let policy = match (policy, max_delta_drift) {
        ("every_step", None) => HedgePolicy::EveryStep,
        ("delta_band", Some(max_delta_drift)) => HedgePolicy::DeltaBand { max_delta_drift },
        ("every_step", Some(_)) => {
            return Err(PyValueError::new_err(
                "max_delta_drift is only valid with policy='delta_band'",
            ));
        }
        ("delta_band", None) => {
            return Err(PyValueError::new_err(
                "policy='delta_band' requires max_delta_drift",
            ));
        }
        (other, _) => {
            return Err(PyValueError::new_err(format!(
                "policy must be 'every_step' or 'delta_band', got {other:?}"
            )));
        }
    };
    let cfg = DeltaHedgeConfig {
        kind: option_kind(is_call),
        strike,
        rate,
        div_yield,
        option_qty,
        multiplier,
        hedge_half_spread_bps,
        hedge_commission_per_unit,
        policy,
    };
    let result = py
        .detach(move || simulate_delta_hedge(&cfg, &path))
        .map_err(to_py_err)?;
    Ok(PyDeltaHedgeResult { inner: result })
}

fn option_kind(is_call: bool) -> OptionKind {
    if is_call {
        OptionKind::Call
    } else {
        OptionKind::Put
    }
}

#[pyclass(get_all, name = "GexProfile")]
pub(super) struct PyGexProfile {
    net_gex_per_1pct: f64,
    call_wall: Option<f64>,
    put_wall: Option<f64>,
    zero_gamma_flip: Option<f64>,
}

impl From<GexProfile> for PyGexProfile {
    fn from(value: GexProfile) -> Self {
        Self {
            net_gex_per_1pct: value.net_gex_per_1pct,
            call_wall: value.call_wall,
            put_wall: value.put_wall,
            zero_gamma_flip: value.zero_gamma_flip,
        }
    }
}

#[pyfunction(name = "implied_correlation")]
pub(super) fn implied_correlation_py<'py>(
    index_iv: f64,
    weights: PyReadonlyArray1<'py, f64>,
    constituent_ivs: PyReadonlyArray1<'py, f64>,
) -> PyResult<f64> {
    let weights = weights.as_array().iter().copied().collect::<Vec<_>>();
    let ivs = constituent_ivs
        .as_array()
        .iter()
        .copied()
        .collect::<Vec<_>>();
    core_implied_correlation(index_iv, &weights, &ivs).map_err(to_py_err)
}

#[pyfunction(name = "analyze_gex_profile")]
#[pyo3(signature = (spot, strikes, t_years, ivs, dealer_contracts, is_calls, multipliers, rate=0.0, div_yield=0.0))]
#[allow(clippy::too_many_arguments)]
pub(super) fn analyze_gex_profile_py<'py>(
    py: Python<'py>,
    spot: f64,
    strikes: PyReadonlyArray1<'py, f64>,
    t_years: PyReadonlyArray1<'py, f64>,
    ivs: PyReadonlyArray1<'py, f64>,
    dealer_contracts: PyReadonlyArray1<'py, f64>,
    is_calls: PyReadonlyArray1<'py, bool>,
    multipliers: PyReadonlyArray1<'py, f64>,
    rate: f64,
    div_yield: f64,
) -> PyResult<PyGexProfile> {
    let chain = chain_contracts(
        strikes,
        t_years,
        ivs,
        dealer_contracts,
        is_calls,
        multipliers,
    )?;
    py.detach(move || core_analyze_gex_profile(&chain, spot, rate, div_yield))
        .map(PyGexProfile::from)
        .map_err(to_py_err)
}

#[pyfunction(name = "net_dealer_gex_at_spot")]
#[pyo3(signature = (spot, strikes, t_years, ivs, dealer_contracts, is_calls, multipliers, rate=0.0, div_yield=0.0))]
#[allow(clippy::too_many_arguments)]
pub(super) fn net_dealer_gex_at_spot_py<'py>(
    py: Python<'py>,
    spot: f64,
    strikes: PyReadonlyArray1<'py, f64>,
    t_years: PyReadonlyArray1<'py, f64>,
    ivs: PyReadonlyArray1<'py, f64>,
    dealer_contracts: PyReadonlyArray1<'py, f64>,
    is_calls: PyReadonlyArray1<'py, bool>,
    multipliers: PyReadonlyArray1<'py, f64>,
    rate: f64,
    div_yield: f64,
) -> PyResult<f64> {
    let chain = chain_contracts(
        strikes,
        t_years,
        ivs,
        dealer_contracts,
        is_calls,
        multipliers,
    )?;
    py.detach(move || core_net_dealer_gex_at_spot(&chain, spot, rate, div_yield))
        .map_err(to_py_err)
}

#[allow(clippy::too_many_arguments)]
fn chain_contracts<'py>(
    strikes: PyReadonlyArray1<'py, f64>,
    t_years: PyReadonlyArray1<'py, f64>,
    ivs: PyReadonlyArray1<'py, f64>,
    dealer_contracts: PyReadonlyArray1<'py, f64>,
    is_calls: PyReadonlyArray1<'py, bool>,
    multipliers: PyReadonlyArray1<'py, f64>,
) -> PyResult<Vec<ChainContract>> {
    let strikes = strikes.as_array();
    let t_years = t_years.as_array();
    let ivs = ivs.as_array();
    let dealer_contracts = dealer_contracts.as_array();
    let is_calls = is_calls.as_array();
    let multipliers = multipliers.as_array();
    let n = strikes.len();
    if [
        t_years.len(),
        ivs.len(),
        dealer_contracts.len(),
        is_calls.len(),
        multipliers.len(),
    ]
    .iter()
    .any(|&len| len != n)
    {
        return Err(PyValueError::new_err(
            "GEX chain arrays must have the same length",
        ));
    }
    Ok((0..n)
        .map(|i| ChainContract {
            kind: option_kind(is_calls[i]),
            strike: strikes[i],
            t_years: t_years[i],
            iv: ivs[i],
            dealer_contracts: dealer_contracts[i],
            multiplier: multipliers[i],
        })
        .collect::<Vec<_>>())
}

fn validate_chain_lengths(lengths: &[usize]) -> PyResult<()> {
    if lengths.is_empty() || lengths[0] == 0 || lengths.iter().any(|length| *length != lengths[0]) {
        return Err(PyValueError::new_err(
            "chain arrays must have the same non-zero length",
        ));
    }
    Ok(())
}
