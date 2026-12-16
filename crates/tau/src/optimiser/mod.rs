mod constraints;
mod covariance;
mod diagonal;
mod models;
mod solver;

pub use constraints::{FlatExposureMatrix, Optimiser, RebalanceContext};
use constraints::{
    build_group_indices, normalize_exposures, resolve_market_tradability, resolve_tc_vec,
    target_vol_by_risk_aversion, validate_target_vol,
};
pub use covariance::{FactorCovConfig, FactorCovOptimiser, ShrunkCovConfig, ShrunkCovOptimiser};
pub use diagonal::{L1NeutralConfig, L1NeutralOptimiser};
pub use models::{DiagonalVolModel, EwmaVolModel, RiskModel};
use solver::solve_1d_l1;
