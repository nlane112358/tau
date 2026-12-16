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

#[cfg(test)]
mod tests {
    use proptest::prelude::*;

    use super::solve_1d_l1;

    fn abs_subgradient(value: f64, kink: f64) -> (f64, f64) {
        if (value - kink).abs() <= 1e-9 {
            (-1.0, 1.0)
        } else {
            let sign = (value - kink).signum();
            (sign, sign)
        }
    }

    proptest! {
        #![proptest_config(ProptestConfig {
            cases: 512,
            .. ProptestConfig::default()
        })]

        #[test]
        fn solution_satisfies_convex_kkt_conditions(
            rhs in -50.0f64..50.0,
            diag in 0.05f64..20.0,
            prev in -5.0f64..5.0,
            lambda in 0.0f64..5.0,
            tc in 0.0f64..5.0,
            max_w in 0.1f64..5.0,
        ) {
            let w = solve_1d_l1(rhs, diag, prev, lambda, tc, max_w);
            prop_assert!(w.is_finite());
            prop_assert!(w >= -max_w - 1e-12 && w <= max_w + 1e-12);

            let (l1_lo, l1_hi) = abs_subgradient(w, 0.0);
            let (tc_lo, tc_hi) = abs_subgradient(w, prev);
            let base_lo = diag * w - rhs + lambda * l1_lo + tc * tc_lo;
            let base_hi = diag * w - rhs + lambda * l1_hi + tc * tc_hi;
            let tolerance = 1e-8 * (1.0 + rhs.abs() + diag * max_w + lambda + tc);

            if w >= max_w - 1e-10 {
                // At the upper box boundary the normal cone can only add a non-negative value.
                prop_assert!(base_lo <= tolerance, "upper-bound KKT residual [{base_lo}, {base_hi}]");
            } else if w <= -max_w + 1e-10 {
                // At the lower box boundary the normal cone can only add a non-positive value.
                prop_assert!(base_hi >= -tolerance, "lower-bound KKT residual [{base_lo}, {base_hi}]");
            } else {
                prop_assert!(
                    base_lo <= tolerance && base_hi >= -tolerance,
                    "interior KKT residual [{base_lo}, {base_hi}]"
                );
            }
        }
    }
}
