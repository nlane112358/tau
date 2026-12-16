use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use tau_core::prelude::*;

use crate::common::to_py_err;

#[pyclass(eq, eq_int, from_py_object, name = "Side")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum PySide {
    Buy,
    Sell,
}

impl From<Side> for PySide {
    fn from(side: Side) -> Self {
        match side {
            Side::Buy => Self::Buy,
            Side::Sell => Self::Sell,
        }
    }
}

impl From<PySide> for Side {
    fn from(side: PySide) -> Self {
        match side {
            PySide::Buy => Self::Buy,
            PySide::Sell => Self::Sell,
        }
    }
}

#[pyclass(eq, eq_int, from_py_object, name = "KillSwitchMode")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum PyKillSwitchMode {
    Flatten,
    Halt,
}

impl From<PyKillSwitchMode> for KillSwitchMode {
    fn from(mode: PyKillSwitchMode) -> Self {
        match mode {
            PyKillSwitchMode::Flatten => Self::Flatten,
            PyKillSwitchMode::Halt => Self::Halt,
        }
    }
}

#[derive(Clone, Copy, Debug)]
enum SignalSpec {
    ShortTermReversion {
        weight: f64,
        lookback: usize,
    },
    VolAdjustedZScore {
        weight: f64,
        window: usize,
    },
    MediumTermDrift {
        weight: f64,
        lookback: usize,
    },
    SkipMonthMomentum {
        weight: f64,
        lookback: usize,
        skip: usize,
    },
    VolScaledMomentum {
        weight: f64,
        lookback: usize,
        skip: usize,
    },
}

#[pyclass(name = "SignalSet")]
#[derive(Clone)]
pub(super) struct PySignalSet {
    z_clip: f64,
    cross_sectional: bool,
    group_ids: Option<Vec<usize>>,
    specs: Vec<SignalSpec>,
}

impl PySignalSet {
    pub(super) fn summary(&self) -> String {
        let signals = self
            .specs
            .iter()
            .map(|spec| format!("{spec:?}"))
            .collect::<Vec<_>>()
            .join(", ");
        format!(
            "SignalSet(z_clip={}, cross_sectional={}, group_ids={:?}, signals=[{}])",
            self.z_clip, self.cross_sectional, self.group_ids, signals
        )
    }

    pub(super) fn build_blender(&self) -> Result<SignalBlender, TauError> {
        let mut blender =
            SignalBlender::new(self.z_clip)?.with_cross_sectional(self.cross_sectional);
        if let Some(groups) = &self.group_ids {
            blender = blender.with_groups(groups.clone())?;
        }
        for &spec in &self.specs {
            blender = match spec {
                SignalSpec::ShortTermReversion { weight, lookback } => {
                    blender.add_signal(weight, ShortTermReversion::new(lookback)?)
                }
                SignalSpec::VolAdjustedZScore { weight, window } => {
                    blender.add_signal(weight, VolAdjustedZScore::new(window)?)
                }
                SignalSpec::MediumTermDrift { weight, lookback } => {
                    blender.add_signal(weight, MediumTermDrift::new(lookback)?)
                }
                SignalSpec::SkipMonthMomentum {
                    weight,
                    lookback,
                    skip,
                } => blender.add_signal(weight, SkipMonthMomentum::new(lookback, skip)?),
                SignalSpec::VolScaledMomentum {
                    weight,
                    lookback,
                    skip,
                } => blender.add_signal(weight, VolScaledMomentum::new(lookback, skip)?),
            };
        }
        Ok(blender)
    }
}

#[pymethods]
impl PySignalSet {
    #[new]
    #[pyo3(signature = (z_clip=3.0))]
    fn new(z_clip: f64) -> PyResult<Self> {
        let _ = SignalBlender::new(z_clip).map_err(to_py_err)?;
        Ok(Self {
            z_clip,
            cross_sectional: true,
            group_ids: None,
            specs: Vec::new(),
        })
    }

    #[pyo3(signature = (weight, lookback=2))]
    fn add_short_reversion(&mut self, weight: f64, lookback: usize) -> PyResult<()> {
        validate_signal_weight(weight)?;
        let _ = ShortTermReversion::new(lookback).map_err(to_py_err)?;
        self.specs
            .push(SignalSpec::ShortTermReversion { weight, lookback });
        Ok(())
    }

    #[pyo3(signature = (weight, window=15))]
    fn add_vol_zscore(&mut self, weight: f64, window: usize) -> PyResult<()> {
        validate_signal_weight(weight)?;
        let _ = VolAdjustedZScore::new(window).map_err(to_py_err)?;
        self.specs
            .push(SignalSpec::VolAdjustedZScore { weight, window });
        Ok(())
    }

    #[pyo3(signature = (weight, lookback=30))]
    fn add_medium_drift(&mut self, weight: f64, lookback: usize) -> PyResult<()> {
        validate_signal_weight(weight)?;
        let _ = MediumTermDrift::new(lookback).map_err(to_py_err)?;
        self.specs
            .push(SignalSpec::MediumTermDrift { weight, lookback });
        Ok(())
    }

    #[pyo3(signature = (weight, lookback=252, skip=21))]
    fn add_skip_momentum(&mut self, weight: f64, lookback: usize, skip: usize) -> PyResult<()> {
        validate_signal_weight(weight)?;
        let _ = SkipMonthMomentum::new(lookback, skip).map_err(to_py_err)?;
        self.specs.push(SignalSpec::SkipMonthMomentum {
            weight,
            lookback,
            skip,
        });
        Ok(())
    }

    #[pyo3(signature = (weight, lookback=126, skip=21))]
    fn add_vol_scaled_momentum(
        &mut self,
        weight: f64,
        lookback: usize,
        skip: usize,
    ) -> PyResult<()> {
        validate_signal_weight(weight)?;
        let _ = VolScaledMomentum::new(lookback, skip).map_err(to_py_err)?;
        self.specs.push(SignalSpec::VolScaledMomentum {
            weight,
            lookback,
            skip,
        });
        Ok(())
    }

    /// Assigns each asset to a group (e.g., sector or asset class) for within-group z-scoring.
    fn set_groups(&mut self, group_ids: Vec<usize>) -> PyResult<()> {
        if group_ids.is_empty() {
            return Err(PyValueError::new_err("group_ids cannot be empty"));
        }
        self.group_ids = Some(group_ids);
        Ok(())
    }

    /// Toggles cross-sectional z-scoring (`True`) vs raw winsorized time-series scores (`False`).
    fn set_cross_sectional(&mut self, enabled: bool) {
        self.cross_sectional = enabled;
    }

    fn __len__(&self) -> usize {
        self.specs.len()
    }
}

fn validate_signal_weight(weight: f64) -> PyResult<()> {
    if !weight.is_finite() {
        return Err(PyValueError::new_err("signal weight must be finite"));
    }
    Ok(())
}

#[pyclass(get_all, set_all, name = "OptimiserConfig")]
#[derive(Clone, Debug)]
pub(super) struct PyOptimiserConfig {
    risk_aversion: f64,
    expected_ic: f64,
    tc_bps: f64,
    max_single_weight: f64,
    max_gross_leverage: f64,
    vol_window: usize,
    vol_floor: f64,
    vol_model: String,
    ewma_decay: f64,
    cov_shrinkage: Option<f64>,
    factor_count: Option<usize>,
}

impl PyOptimiserConfig {
    pub(super) fn summary(&self) -> String {
        format!(
            "OptimiserConfig(risk_aversion={}, expected_ic={}, tc_bps={}, max_single_weight={}, max_gross_leverage={}, vol_window={}, vol_floor={}, vol_model='{}', ewma_decay={}, cov_shrinkage={:?}, factor_count={:?})",
            self.risk_aversion,
            self.expected_ic,
            self.tc_bps,
            self.max_single_weight,
            self.max_gross_leverage,
            self.vol_window,
            self.vol_floor,
            self.vol_model,
            self.ewma_decay,
            self.cov_shrinkage,
            self.factor_count
        )
    }

    pub(super) fn build_optimiser(&self) -> Result<Box<dyn Optimiser>, TauError> {
        let neutral = L1NeutralConfig {
            risk_aversion: self.risk_aversion,
            expected_ic: self.expected_ic,
            tc_bps: self.tc_bps,
            max_single_weight: self.max_single_weight,
            max_gross_leverage: self.max_gross_leverage,
        };
        let use_ewma = match self.vol_model.as_str() {
            "sma" => false,
            "ewma" => true,
            other => {
                return Err(TauError::InvalidConfig(format!(
                    "vol_model must be 'sma' or 'ewma', got '{other}'"
                )));
            }
        };

        if self.cov_shrinkage.is_some() && self.factor_count.is_some() {
            return Err(TauError::InvalidConfig(
                "choose either cov_shrinkage or factor_count, not both".into(),
            ));
        }

        if let Some(factor_count) = self.factor_count {
            let opt = FactorCovOptimiser::new(FactorCovConfig {
                neutral,
                window: self.vol_window,
                factor_count,
                vol_floor: self.vol_floor,
                ewma_decay: use_ewma.then_some(self.ewma_decay),
            })?;
            return Ok(Box::new(opt));
        }

        if let Some(shrinkage) = self.cov_shrinkage {
            let opt = ShrunkCovOptimiser::new(ShrunkCovConfig {
                neutral,
                window: self.vol_window,
                shrinkage,
                vol_floor: self.vol_floor,
                ewma_decay: use_ewma.then_some(self.ewma_decay),
            })?;
            return Ok(Box::new(opt));
        }

        if use_ewma {
            let risk_model = EwmaVolModel::new(self.vol_window, self.ewma_decay, self.vol_floor)?;
            Ok(Box::new(L1NeutralOptimiser::new(neutral, risk_model)?))
        } else {
            let risk_model = DiagonalVolModel::new(self.vol_window, self.vol_floor)?;
            Ok(Box::new(L1NeutralOptimiser::new(neutral, risk_model)?))
        }
    }
}

#[pymethods]
impl PyOptimiserConfig {
    #[new]
    #[pyo3(signature = (
        risk_aversion=4.0,
        expected_ic=0.05,
        tc_bps=2.0,
        max_single_weight=0.15,
        max_gross_leverage=2.0,
        vol_window=20,
        vol_floor=1e-4,
        vol_model="sma",
        ewma_decay=0.94,
        cov_shrinkage=None,
        factor_count=None,
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        risk_aversion: f64,
        expected_ic: f64,
        tc_bps: f64,
        max_single_weight: f64,
        max_gross_leverage: f64,
        vol_window: usize,
        vol_floor: f64,
        vol_model: &str,
        ewma_decay: f64,
        cov_shrinkage: Option<f64>,
        factor_count: Option<usize>,
    ) -> PyResult<Self> {
        let config = Self {
            risk_aversion,
            expected_ic,
            tc_bps,
            max_single_weight,
            max_gross_leverage,
            vol_window,
            vol_floor,
            vol_model: vol_model.to_owned(),
            ewma_decay,
            cov_shrinkage,
            factor_count,
        };
        let _ = config.build_optimiser().map_err(to_py_err)?;
        Ok(config)
    }
}

#[pyclass(get_all, set_all, name = "RiskConfig")]
#[derive(Clone, Debug)]
pub(super) struct PyRiskConfig {
    max_drawdown: f64,
    max_single_weight: f64,
    max_gross_leverage: f64,
    max_net_exposure: f64,
    mode: PyKillSwitchMode,
}

impl PyRiskConfig {
    pub(super) fn summary(&self) -> String {
        format!(
            "RiskConfig(max_drawdown={}, max_single_weight={}, max_gross_leverage={}, max_net_exposure={}, mode={:?})",
            self.max_drawdown,
            self.max_single_weight,
            self.max_gross_leverage,
            self.max_net_exposure,
            self.mode
        )
    }

    pub(super) fn build_guard(&self) -> Result<RiskGuard, TauError> {
        if !self.max_drawdown.is_finite()
            || !self.max_single_weight.is_finite()
            || !self.max_gross_leverage.is_finite()
            || !self.max_net_exposure.is_finite()
        {
            return Err(TauError::InvalidConfig("risk limits must be finite".into()));
        }
        RiskGuard::new(
            RiskLimits {
                max_drawdown: self.max_drawdown,
                max_single_weight: self.max_single_weight,
                max_gross_leverage: self.max_gross_leverage,
                max_net_exposure: self.max_net_exposure,
            },
            self.mode.into(),
        )
    }
}

#[pyclass(name = "StrategyConfig")]
pub(super) struct PyStrategyConfig {
    pub(super) signals: Py<PySignalSet>,
    pub(super) optimiser: Py<PyOptimiserConfig>,
    pub(super) risk: Py<PyRiskConfig>,
}

#[pymethods]
impl PyStrategyConfig {
    #[new]
    fn new(
        signals: Py<PySignalSet>,
        optimiser: Py<PyOptimiserConfig>,
        risk: Py<PyRiskConfig>,
    ) -> Self {
        Self {
            signals,
            optimiser,
            risk,
        }
    }
}

#[pymethods]
impl PyRiskConfig {
    #[new]
    #[pyo3(signature = (
        max_drawdown=0.05,
        max_single_weight=0.15,
        max_gross_leverage=2.0,
        max_net_exposure=0.02,
        mode=None,
    ))]
    fn new(
        max_drawdown: f64,
        max_single_weight: f64,
        max_gross_leverage: f64,
        max_net_exposure: f64,
        mode: Option<PyRef<'_, PyKillSwitchMode>>,
    ) -> PyResult<Self> {
        let config = Self {
            max_drawdown,
            max_single_weight,
            max_gross_leverage,
            max_net_exposure,
            mode: mode
                .map(|value| *value)
                .unwrap_or(PyKillSwitchMode::Flatten),
        };
        let _ = config.build_guard().map_err(to_py_err)?;
        Ok(config)
    }
}
