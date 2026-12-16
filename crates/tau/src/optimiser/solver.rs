/// Exact minimizer of:
/// `0.5 * diag * w^2 - rhs * w + lambda * |w| + tc * |w - prev|`
/// subject to `|w| <= max_w`.
pub(super) fn solve_1d_l1(rhs: f64, diag: f64, prev: f64, lambda: f64, tc: f64, max_w: f64) -> f64 {
    let k1 = 0.0_f64.min(prev);
    let k2 = 0.0_f64.max(prev);

    let s_lo = (rhs + lambda + tc) / diag;
    let w = if s_lo < k1 {
        s_lo
    } else if k1 < k2 {
        let c_mid = if prev > 0.0 {
            lambda - tc
        } else {
            -lambda + tc
        };
        let s_mid = (rhs - c_mid) / diag;
        if s_mid <= k1 {
            k1
        } else if s_mid < k2 {
            s_mid
        } else {
            let s_hi = (rhs - lambda - tc) / diag;
            if s_hi > k2 { s_hi } else { k2 }
        }
    } else {
        let s_hi = (rhs - lambda - tc) / diag;
        if s_hi > k2 { s_hi } else { k2 }
    };

    w.clamp(-max_w, max_w)
}
