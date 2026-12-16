use crate::error::TauError;
use rayon::prelude::*;

#[derive(Debug, Clone, Copy)]
pub struct SmileQuote {
    pub strike: f64,
    pub iv: f64,
    /// Relative fit weight (e.g., option vega or inverse bid-ask spread).
    pub weight: f64,
}

/// Raw SVI slice: w(k) = a + b * (rho * (k - m) + sqrt((k - m)^2 + sigma^2)).
#[derive(Debug, Clone, Copy)]
pub struct SviSlice {
    pub a: f64,
    pub b: f64,
    pub rho: f64,
    pub m: f64,
    pub sigma: f64,
    pub t_years: f64,
}

#[derive(Debug, Clone, Copy)]
pub struct SviFitReport {
    pub slice: SviSlice,
    pub rmse_vol: f64,
    pub max_abs_vol_err: f64,
    pub butterfly_arb_free: bool,
    pub min_g_score: f64,
}

impl SviSlice {
    #[inline]
    pub fn total_variance(&self, k: f64) -> f64 {
        let dk = k - self.m;
        self.a + self.b * (self.rho * dk + (dk * dk + self.sigma * self.sigma).sqrt())
    }

    #[inline]
    pub fn implied_vol(&self, k: f64) -> f64 {
        (self.total_variance(k).max(1e-12) / self.t_years.max(1e-8)).sqrt()
    }

    #[inline]
    pub fn implied_vol_for_strike(&self, strike: f64, forward: f64) -> f64 {
        self.implied_vol((strike / forward).ln())
    }

    /// Gatheral's static butterfly arbitrage density function g(k).
    /// Must remain >= 0 across strikes for a valid positive risk-neutral density.
    pub fn butterfly_arb_score(&self, k: f64) -> f64 {
        let dk = k - self.m;
        let rad = (dk * dk + self.sigma * self.sigma).sqrt();
        let w = self.total_variance(k).max(1e-12);

        let wp = self.b * (self.rho + dk / rad);
        let wpp = self.b * (self.sigma * self.sigma) / (rad * rad * rad);

        let term1 = (1.0 - (k * wp) / (2.0 * w)).powi(2);
        let term2 = 0.25 * wp * wp * (1.0 / w + 0.25);
        term1 - term2 + 0.5 * wpp
    }

    pub fn min_butterfly_score(&self, k_min: f64, k_max: f64, steps: usize) -> f64 {
        if steps == 0 {
            return self.butterfly_arb_score(k_min);
        }
        (0..=steps)
            .map(|i| {
                let k = k_min + (k_max - k_min) * (i as f64 / steps as f64);
                self.butterfly_arb_score(k)
            })
            .fold(f64::INFINITY, f64::min)
    }
}

/// Calibrates an arbitrage-checked SVI slice to market smile quotes.
pub fn fit_svi_slice(
    quotes: &[SmileQuote],
    forward: f64,
    t_years: f64,
) -> Result<SviFitReport, TauError> {
    if quotes.len() < 5 {
        return Err(TauError::InvalidMarketData(
            "at least 5 strikes are required to calibrate a 5-parameter SVI slice".into(),
        ));
    }
    if !forward.is_finite() || forward <= 0.0 || !t_years.is_finite() || t_years <= 0.0 {
        return Err(TauError::InvalidMarketData(
            "forward and t_years must be finite and positive".into(),
        ));
    }

    let mut ks = Vec::with_capacity(quotes.len());
    let mut ws = Vec::with_capacity(quotes.len());
    let mut wts = Vec::with_capacity(quotes.len());
    for q in quotes {
        if !q.strike.is_finite()
            || q.strike <= 0.0
            || !q.iv.is_finite()
            || q.iv <= 0.0
            || !q.weight.is_finite()
            || q.weight <= 0.0
        {
            return Err(TauError::InvalidMarketData(
                "quote strike, iv, and weight must be finite and positive".into(),
            ));
        }
        ks.push((q.strike / forward).ln());
        ws.push(q.iv * q.iv * t_years);
        wts.push(q.weight);
    }

    let k_min = ks.iter().copied().fold(f64::INFINITY, f64::min);
    let k_max = ks.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let check_lo = (k_min * 1.25).min(-0.5);
    let check_hi = (k_max * 1.25).max(0.5);

    let evaluate = |m: f64, log_sigma: f64| -> (f64, SviSlice) {
        let sigma = log_sigma.exp().clamp(0.01, 2.0);
        let slice = solve_inner_linear(&ks, &ws, &wts, m, sigma, t_years);

        let mut loss = 0.0;
        let mut wt_sum = 0.0;
        for i in 0..ks.len() {
            let err = slice.total_variance(ks[i]) - ws[i];
            loss += wts[i] * err * err;
            wt_sum += wts[i];
        }
        loss /= wt_sum.max(1e-12);

        // Soft penalty if any point violates butterfly arbitrage (g(k) < 0).
        let min_g = slice.min_butterfly_score(check_lo, check_hi, 40);
        if min_g < 0.0 {
            loss += 10.0 * min_g * min_g;
        }
        (loss, slice)
    };

    // 1. Coarse 2D grid search over (m, ln(sigma)) to avoid bad local minima.
    let mut best_m = 0.0;
    let mut best_ls = (0.15_f64).ln();
    let mut best_loss = f64::INFINITY;

    let m_steps = 17;
    let s_grid = [0.03_f64, 0.06, 0.10, 0.16, 0.25, 0.40, 0.65, 1.0];
    let mut grid = Vec::with_capacity(m_steps * s_grid.len());
    for mi in 0..m_steps {
        let m = k_min + (k_max - k_min) * (mi as f64 / (m_steps - 1) as f64);
        for &sigma in &s_grid {
            grid.push((m, sigma.ln()));
        }
    }
    let candidates: Vec<(f64, f64, f64)> = grid
        .into_par_iter()
        .map(|(m, log_sigma)| (evaluate(m, log_sigma).0, m, log_sigma))
        .collect();
    for (loss, m, log_sigma) in candidates {
        if loss < best_loss {
            best_loss = loss;
            best_m = m;
            best_ls = log_sigma;
        }
    }

    // 2. 2D Nelder-Mead simplex polish around the best grid seed.
    let mut simplex = [
        (best_m, best_ls, best_loss),
        (best_m + 0.03, best_ls, evaluate(best_m + 0.03, best_ls).0),
        (best_m, best_ls + 0.15, evaluate(best_m, best_ls + 0.15).0),
    ];

    for _ in 0..120 {
        simplex.sort_by(|a, b| a.2.total_cmp(&b.2));
        let (x0, y0, f0) = simplex[0];
        let (x1, y1, f1) = simplex[1];
        let (x2, y2, f2) = simplex[2];

        if (f2 - f0).abs() < 1e-15 {
            break;
        }

        let cx = 0.5 * (x0 + x1);
        let cy = 0.5 * (y0 + y1);

        // Reflection.
        let rx = cx + (cx - x2);
        let ry = cy + (cy - y2);
        let fr = evaluate(rx, ry).0;

        if fr < f0 {
            // Expansion.
            let ex = cx + 2.0 * (rx - cx);
            let ey = cy + 2.0 * (ry - cy);
            let fe = evaluate(ex, ey).0;
            simplex[2] = if fe < fr { (ex, ey, fe) } else { (rx, ry, fr) };
        } else if fr < f1 {
            simplex[2] = (rx, ry, fr);
        } else {
            // Contraction.
            let kx = cx + 0.5 * (x2 - cx);
            let ky = cy + 0.5 * (y2 - cy);
            let fk = evaluate(kx, ky).0;
            if fk < f2 {
                simplex[2] = (kx, ky, fk);
            } else {
                // Shrink toward best vertex.
                let nx1 = x0 + 0.5 * (x1 - x0);
                let ny1 = y0 + 0.5 * (y1 - y0);
                let nx2 = x0 + 0.5 * (x2 - x0);
                let ny2 = y0 + 0.5 * (y2 - y0);
                simplex[1] = (nx1, ny1, evaluate(nx1, ny1).0);
                simplex[2] = (nx2, ny2, evaluate(nx2, ny2).0);
            }
        }
    }

    simplex.sort_by(|a, b| a.2.total_cmp(&b.2));
    let (_, slice) = evaluate(simplex[0].0, simplex[0].1);

    // Compute vol-space fit diagnostics.
    let mut sq_err = 0.0;
    let mut max_err = 0.0_f64;
    for (i, q) in quotes.iter().enumerate() {
        let model_iv = slice.implied_vol(ks[i]);
        let err = (model_iv - q.iv).abs();
        sq_err += err * err;
        max_err = max_err.max(err);
    }
    let min_g = slice.min_butterfly_score(check_lo, check_hi, 80);

    Ok(SviFitReport {
        slice,
        rmse_vol: (sq_err / quotes.len() as f64).sqrt(),
        max_abs_vol_err: max_err,
        butterfly_arb_free: min_g >= 0.0,
        min_g_score: min_g,
    })
}

/// Exact 3x3 weighted least squares for (c0, c1, c2) = (a, b*sigma*rho, b*sigma),
/// projected onto valid SVI & Roger Lee wing-slope bounds.
fn solve_inner_linear(
    ks: &[f64],
    ws: &[f64],
    wts: &[f64],
    m: f64,
    sigma: f64,
    t_years: f64,
) -> SviSlice {
    let mut ata = [[0.0; 3]; 3];
    let mut atb = [0.0; 3];

    for i in 0..ks.len() {
        let y = (ks[i] - m) / sigma;
        let z = (y * y + 1.0).sqrt();
        let row = [1.0, y, z];
        let wt = wts[i];

        for r in 0..3 {
            atb[r] += wt * row[r] * ws[i];
            for c in 0..3 {
                ata[r][c] += wt * row[r] * row[c];
            }
        }
    }

    // Tiny ridge for numerical stability on sparse slices.
    for (i, row) in ata.iter_mut().enumerate() {
        row[i] += 1e-10;
    }

    let [c0, c1, c2] = solve_3x3(ata, atb);

    // Project onto feasible SVI domain: b >= 0, |rho| < 1, b*(1 + |rho|) <= 2, w_min > 0.
    let mut b = (c2 / sigma).max(1e-6);
    let rho = if c2.abs() > 1e-10 {
        (c1 / c2).clamp(-0.995, 0.995)
    } else {
        0.0
    };
    let lee_cap = 1.999 / (1.0 + rho.abs());
    if b > lee_cap {
        b = lee_cap;
    }

    let min_offset = b * sigma * (1.0 - rho * rho).sqrt();
    let a = c0.max(1e-8 - min_offset);

    SviSlice {
        a,
        b,
        rho,
        m,
        sigma,
        t_years,
    }
}

fn solve_3x3(mut a: [[f64; 3]; 3], mut b: [f64; 3]) -> [f64; 3] {
    for col in 0..3 {
        let mut pivot = col;
        for row in (col + 1)..3 {
            if a[row][col].abs() > a[pivot][col].abs() {
                pivot = row;
            }
        }
        a.swap(col, pivot);
        b.swap(col, pivot);

        let diag = a[col][col];
        if diag.abs() < 1e-15 {
            return [0.01, 0.0, 0.01];
        }
        for row in (col + 1)..3 {
            let factor = a[row][col] / diag;
            for k in col..3 {
                a[row][k] -= factor * a[col][k];
            }
            b[row] -= factor * b[col];
        }
    }

    let mut x = [0.0; 3];
    for i in (0..3).rev() {
        let mut sum = b[i];
        for j in (i + 1)..3 {
            sum -= a[i][j] * x[j];
        }
        x[i] = sum / a[i][i];
    }
    x
}
