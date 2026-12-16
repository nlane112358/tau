use crate::error::TauError;
use crate::vol::bs::{OptionKind, black_scholes};

#[derive(Debug, Clone, Copy)]
pub enum HedgePolicy {
    /// Re-hedge at every observation step.
    EveryStep,
    /// Re-hedge only when net portfolio delta per option exceeds `max_delta_drift`.
    DeltaBand { max_delta_drift: f64 },
}

#[derive(Debug, Clone, Copy)]
pub struct OptionPathStep {
    pub t_years_remaining: f64,
    pub spot: f64,
    pub implied_vol: f64,
}

#[derive(Debug, Clone, Copy)]
pub struct DeltaHedgeConfig {
    pub kind: OptionKind,
    pub strike: f64,
    pub rate: f64,
    pub div_yield: f64,
    /// Positive = long options (+1.0), negative = short options (-1.0).
    pub option_qty: f64,
    /// Contract multiplier (e.g., 100.0 for US equity/XSP options).
    pub multiplier: f64,
    /// Underlying half bid-ask spread in basis points.
    pub hedge_half_spread_bps: f64,
    /// Commission per underlying share/unit traded.
    pub hedge_commission_per_unit: f64,
    pub policy: HedgePolicy,
}

#[derive(Debug, Clone)]
pub struct DeltaHedgeResult {
    pub total_pnl: f64,
    pub option_pnl: f64,
    pub hedge_pnl: f64,
    pub total_hedge_costs: f64,
    /// Sum of 0.5 * Gamma * S^2 * (realized_var - implied_var) across steps.
    pub theoretical_gamma_theta_pnl: f64,
    pub realized_vol_annualized: f64,
    pub entry_implied_vol: f64,
    pub rehedge_count: usize,
    pub equity_curve: Vec<f64>,
}

pub fn simulate_delta_hedge(
    cfg: &DeltaHedgeConfig,
    path: &[OptionPathStep],
) -> Result<DeltaHedgeResult, TauError> {
    if path.len() < 2 {
        return Err(TauError::InvalidMarketData(
            "delta hedge path requires at least 2 steps".into(),
        ));
    }
    if !cfg.option_qty.is_finite()
        || cfg.option_qty == 0.0
        || !cfg.multiplier.is_finite()
        || cfg.multiplier <= 0.0
    {
        return Err(TauError::InvalidConfig(
            "option_qty must be finite and non-zero and multiplier must be finite and positive"
                .into(),
        ));
    }
    if !cfg.strike.is_finite()
        || cfg.strike <= 0.0
        || !cfg.rate.is_finite()
        || !cfg.div_yield.is_finite()
        || !cfg.hedge_half_spread_bps.is_finite()
        || cfg.hedge_half_spread_bps < 0.0
        || !cfg.hedge_commission_per_unit.is_finite()
        || cfg.hedge_commission_per_unit < 0.0
    {
        return Err(TauError::InvalidConfig(
            "strike, rates, and hedge costs must be finite; strike must be positive and costs non-negative"
                .into(),
        ));
    }
    if let HedgePolicy::DeltaBand { max_delta_drift } = cfg.policy {
        if !max_delta_drift.is_finite() || max_delta_drift <= 0.0 {
            return Err(TauError::InvalidConfig(
                "max_delta_drift must be finite and positive".into(),
            ));
        }
    }

    for (idx, step) in path.iter().enumerate() {
        if !step.t_years_remaining.is_finite()
            || step.t_years_remaining < 0.0
            || !step.spot.is_finite()
            || step.spot <= 0.0
            || !step.implied_vol.is_finite()
            || step.implied_vol <= 0.0
        {
            return Err(TauError::InvalidMarketData(format!(
                "path step {idx} must have finite non-negative time and finite positive spot and implied volatility"
            )));
        }
        if idx > 0 && step.t_years_remaining > path[idx - 1].t_years_remaining {
            return Err(TauError::InvalidMarketData(format!(
                "time to expiry must be non-increasing (step {idx})"
            )));
        }
    }

    let units = cfg.option_qty * cfg.multiplier;
    let abs_units = units.abs();
    let half_spread = cfg.hedge_half_spread_bps * 1e-4;

    // Step 0: Enter option and establish initial delta hedge.
    let s0 = path[0];
    let g0 = black_scholes(
        s0.spot,
        cfg.strike,
        s0.t_years_remaining,
        cfg.rate,
        cfg.div_yield,
        s0.implied_vol,
        cfg.kind,
    )?;

    let entry_option_val = units * g0.price;
    let mut cash = -entry_option_val;
    let mut hedge_shares = -units * g0.delta;
    let init_spread_cost = hedge_shares.abs() * s0.spot * half_spread;
    let init_comm = hedge_shares.abs() * cfg.hedge_commission_per_unit;
    cash -= hedge_shares * s0.spot + init_spread_cost + init_comm;

    let mut total_hedge_costs = init_spread_cost + init_comm;
    let mut rehedge_count = 1usize;
    let mut theoretical_gt = 0.0;
    let mut sum_sq_log_ret = 0.0;
    let mut total_dt = 0.0;

    let mut prev_step = s0;
    let mut prev_greeks = g0;

    let mut equity_curve = Vec::with_capacity(path.len());
    equity_curve.push(cash + entry_option_val + hedge_shares * s0.spot);

    for (idx, &step) in path.iter().enumerate().skip(1) {
        let dt = prev_step.t_years_remaining - step.t_years_remaining;
        total_dt += dt;

        // Accrue cash funding and underlying dividend yield.
        cash *= (cfg.rate * dt).exp();
        cash += hedge_shares * prev_step.spot * cfg.div_yield * dt;

        // Track realized variance and continuous-limit Gamma/Theta P&L approximation.
        let log_ret = (step.spot / prev_step.spot).ln();
        sum_sq_log_ret += log_ret * log_ret;
        let step_real_var = ((step.spot - prev_step.spot) / prev_step.spot).powi(2);
        let step_imp_var = prev_step.implied_vol * prev_step.implied_vol * dt;
        theoretical_gt += units
            * 0.5
            * prev_greeks.gamma
            * prev_step.spot
            * prev_step.spot
            * (step_real_var - step_imp_var);

        let is_final = idx == path.len() - 1 || step.t_years_remaining <= 1e-10;
        let greeks = black_scholes(
            step.spot,
            cfg.strike,
            step.t_years_remaining,
            cfg.rate,
            cfg.div_yield,
            step.implied_vol,
            cfg.kind,
        )?;

        let desired_shares = if is_final { 0.0 } else { -units * greeks.delta };
        let net_delta_per_opt = (units * greeks.delta + hedge_shares) / abs_units;

        let should_rehedge = is_final
            || match cfg.policy {
                HedgePolicy::EveryStep => true,
                HedgePolicy::DeltaBand { max_delta_drift } => {
                    net_delta_per_opt.abs() >= max_delta_drift
                }
            };

        if should_rehedge {
            let trade_qty = desired_shares - hedge_shares;
            if trade_qty.abs() > 1e-12 {
                let spread_cost = trade_qty.abs() * step.spot * half_spread;
                let comm = trade_qty.abs() * cfg.hedge_commission_per_unit;
                cash -= trade_qty * step.spot + spread_cost + comm;
                hedge_shares = desired_shares;
                total_hedge_costs += spread_cost + comm;
                rehedge_count += 1;
            }
        }

        let current_opt_val = units * greeks.price;
        equity_curve.push(cash + current_opt_val + hedge_shares * step.spot);

        prev_step = step;
        prev_greeks = greeks;
    }

    let final_opt_val = units * prev_greeks.price;
    let total_pnl = *equity_curve.last().unwrap_or(&0.0);
    let option_pnl = final_opt_val - entry_option_val;
    let hedge_pnl = total_pnl - option_pnl;
    let realized_vol_annualized = if total_dt > 1e-9 {
        (sum_sq_log_ret / total_dt).sqrt()
    } else {
        0.0
    };

    Ok(DeltaHedgeResult {
        total_pnl,
        option_pnl,
        hedge_pnl,
        total_hedge_costs,
        theoretical_gamma_theta_pnl: theoretical_gt,
        realized_vol_annualized,
        entry_implied_vol: s0.implied_vol,
        rehedge_count,
        equity_curve,
    })
}
