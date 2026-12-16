use crate::error::TauError;

/// Equicorrelation that reconciles an index variance with constituent variances.
///
/// Inputs must describe the same basket, expiry, and volatility convention. Weights
/// must cover the whole index and sum to one. The result is an implied-correlation
/// proxy, not an observed pairwise correlation; inconsistent option quotes can
/// produce a value outside [-1, 1].
pub fn implied_correlation(
    index_iv: f64,
    weights: &[f64],
    constituent_ivs: &[f64],
) -> Result<f64, TauError> {
    if weights.len() != constituent_ivs.len() {
        return Err(TauError::DimensionMismatch {
            expected: weights.len(),
            actual: constituent_ivs.len(),
        });
    }
    if weights.len() < 2
        || !index_iv.is_finite()
        || index_iv <= 0.0
        || weights.iter().any(|&w| !w.is_finite() || w < 0.0)
        || constituent_ivs
            .iter()
            .any(|&iv| !iv.is_finite() || iv <= 0.0)
    {
        return Err(TauError::InvalidMarketData(
            "index IV and constituent IVs must be finite and positive; at least two finite non-negative weights are required".into(),
        ));
    }
    let weight_sum: f64 = weights.iter().sum();
    if (weight_sum - 1.0).abs() > 1e-6 {
        return Err(TauError::InvalidMarketData(
            "constituent weights must cover the index and sum to one".into(),
        ));
    }

    let mut diag_var = 0.0;
    let mut sum_w_iv = 0.0;
    for (&w, &iv) in weights.iter().zip(constituent_ivs) {
        let weighted_iv = w * iv;
        diag_var += weighted_iv * weighted_iv;
        sum_w_iv += weighted_iv;
    }
    let total = sum_w_iv * sum_w_iv;
    let cross = total - diag_var;
    if !total.is_finite() || !cross.is_finite() || cross <= 1e-12 * total {
        return Err(TauError::InvalidMarketData(
            "constituent covariance denominator is degenerate".into(),
        ));
    }
    let rho = (index_iv * index_iv - diag_var) / cross;
    if !rho.is_finite() {
        return Err(TauError::InvalidMarketData(
            "implied correlation is not finite".into(),
        ));
    }
    Ok(rho)
}
