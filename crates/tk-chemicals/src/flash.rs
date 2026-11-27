//! `chemicals.rachford_rice` and `chemicals.flash_basic`.
//!
//! The Rachford–Rice solver uses the Leibovici–Nichita (2008) logistic
//! transformation (`Rachford_Rice_solution_LN2`, the default in
//! `chemicals.flash_inner_loop` for 3–9 components) with a bisection-safeguarded
//! Halley iteration, so the vapour fraction is resolved even when it lies a few
//! ulps from the Whitson–Michelsen bounds.
#![allow(non_snake_case)]

use tk_core::roots::newton_bracketed;

#[derive(Debug, Clone, PartialEq)]
pub enum FlashError {
    /// All K on one side of 1: no positive-composition two-phase solution.
    PhaseCountReduced,
    NoConvergence,
    BadInput(&'static str),
}

impl std::fmt::Display for FlashError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            FlashError::PhaseCountReduced => write!(f, "For provided K values, there is no positive-composition solution"),
            FlashError::NoConvergence => write!(f, "Rachford-Rice solver did not converge"),
            FlashError::BadInput(s) => write!(f, "{s}"),
        }
    }
}
impl std::error::Error for FlashError {}

const ONE_10_EPS_SMALLER: f64 = 1.0 - 10.0 * f64::EPSILON;
const ONE_10_EPS_LARGER: f64 = 1.0 + 10.0 * f64::EPSILON;

fn ln2_err(y: f64, zs: &[f64], cis: &[f64], x0: f64, vmin: f64) -> (f64, f64, f64) {
    let x1 = (-y).exp();
    let x3 = 1.0 / (x1 + 1.0);
    let x0x3 = x0 * x3;
    let x6 = x0x3 * x3;
    let x1x6 = x1 * x6;
    let t50 = vmin + x0x3;
    let t51 = 1.0 - 2.0 * x1 * x3;
    let (mut f0, mut df0, mut ddf0) = (0.0, 0.0, 0.0);
    for i in 0..zs.len() {
        let x5 = 1.0 / (t50 - cis[i]);
        let zix5 = zs[i] * x5;
        f0 += zix5;
        let x5x1x6 = x5 * x1x6;
        let x7 = zix5 * x5x1x6;
        df0 += x7;
        ddf0 += x7 * (t51 + x5x1x6 + x5x1x6);
    }
    (f0, -df0, ddf0)
}

/// Bisection-safeguarded Halley iteration for a function known to be
/// monotonically *decreasing* on `[lo, hi]`.  The endpoints are not evaluated:
/// at the transformed Rachford–Rice bounds the function sits on a pole and its
/// sign there is rounding noise.
fn halley_decreasing<F: FnMut(f64) -> (f64, f64, f64)>(mut f: F, mut lo: f64, mut hi: f64, x0: f64, xtol: f64) -> Option<f64> {
    let mut x = if x0 > lo && x0 < hi { x0 } else { 0.5 * (lo + hi) };
    for _ in 0..300 {
        let (fx, d1, d2) = f(x);
        if fx == 0.0 { return Some(x); }
        if fx.is_nan() { return None; }
        if fx > 0.0 { lo = x } else { hi = x }
        let newton = fx / d1;
        let denom = 1.0 - 0.5 * newton * d2 / d1;
        let step = if denom.is_finite() && (0.5..2.0).contains(&denom.abs()) { newton / denom } else { newton };
        let mut xn = x - step;
        if !(xn > lo && xn < hi) || !xn.is_finite() { xn = 0.5 * (lo + hi); }
        if (xn - x).abs() <= xtol * (1.0 + xn.abs()) || (hi - lo) <= xtol * (1.0 + x.abs()) { return Some(xn); }
        x = xn;
    }
    None
}

/// Solve the two-phase Rachford–Rice equation. Returns `(V/F, xs, ys)`.
pub fn rachford_rice(zs: &[f64], ks: &[f64], guess: Option<f64>) -> Result<(f64, Vec<f64>, Vec<f64>), FlashError> {
    let n = ks.len();
    if zs.len() != n { return Err(FlashError::BadInput("zs and Ks must have the same length")); }
    let (mut kmin, mut kmax, mut z_kmax) = (1e300f64, -1e300f64, 1e300f64);
    for i in 0..n {
        if zs[i] > 0.0 {
            if ks[i] > kmax { z_kmax = zs[i]; kmax = ks[i]; }
            if ks[i] < kmin { kmin = ks[i]; }
        }
    }
    if kmin > 1.0 * (1.0 - 1e-15) || kmax < 1.0 * (1.0 + 1e-15) { return Err(FlashError::PhaseCountReduced); }
    let one_m_kmin = 1.0 - kmin;
    let kmax_m_one = kmax - 1.0;
    let vmin = ((kmax - kmin) * z_kmax - one_m_kmin) / (one_m_kmin * kmax_m_one);
    let vmax = 1.0 / one_m_kmin;
    let mut g = guess.unwrap_or(0.5 * (vmin + vmax));
    let cis: Vec<f64> = ks.iter().map(|k| 1.0 / (1.0 - k)).collect();
    let x0 = vmax - vmin;
    let mut lt = (vmax - g) / (g - vmin);
    if (lt - 1.0).abs() < 1e-10 { lt = 0.8; }
    if lt > 0.0 { g = -lt.ln(); } else { let m = 0.5 * (vmin + vmax); g = -((vmax - m) / (m - vmin)).ln(); }
    let near_high = if vmax > 0.0 { vmax * ONE_10_EPS_SMALLER } else { vmax * ONE_10_EPS_LARGER };
    if near_high - vmin == 0.0 { return Err(FlashError::PhaseCountReduced); }
    let solver_high = -((vmax - near_high) / (near_high - vmin)).ln();
    let near_low = if vmin < 0.0 { vmin * ONE_10_EPS_SMALLER } else if vmin > 0.0 { vmin * ONE_10_EPS_LARGER } else { 1e-20f64.min(vmax * 1e-15) };
    if near_low - vmin == 0.0 { return Err(FlashError::PhaseCountReduced); }
    let solver_low = -((vmax - near_low) / (near_low - vmin)).ln();
    let y = halley_decreasing(|y| ln2_err(y, zs, &cis, x0, vmin), solver_low, solver_high, g, 1.48e-14)
        .ok_or(FlashError::NoConvergence)?;
    let vf = vmin + (vmax - vmin) / (1.0 + (-y).exp());
    if vf > 1.0 - 1e-4 && vf < 1.0 + 1e-4 {
        // Re-solve in terms of the liquid fraction for precision near V/F = 1.
        let kinv: Vec<f64> = ks.iter().map(|k| 1.0 / k).collect();
        let (_lf, xs2, ys2) = rachford_rice(zs, &kinv, Some(1.0 - vf))?;
        return Ok((vf, ys2, xs2));
    }
    let mut xs = vec![0.0; n];
    let mut ys = vec![0.0; n];
    for i in 0..n {
        let xi = zs[i] / (1.0 + vf * (ks[i] - 1.0));
        xs[i] = xi;
        ys[i] = ks[i] * xi;
    }
    Ok((vf, xs, ys))
}

/// Analytical binary solution (as `flash_inner_loop` uses for two components).
pub fn rachford_rice_binary(zs: &[f64], ks: &[f64]) -> Result<(f64, Vec<f64>, Vec<f64>), FlashError> {
    let (z1, z2, k1, k2) = (zs[0], zs[1], ks[0], ks[1]);
    if (k1 < 1.0 && k2 < 1.0) || (k1 > 1.0 && k2 > 1.0) { return Err(FlashError::PhaseCountReduced); }
    let vf = (-k1 * z1 - k2 * z2 + z1 + z2) / (k1 * k2 * z1 + k1 * k2 * z2 - k1 * z1 - k1 * z2 - k2 * z1 - k2 * z2 + z1 + z2);
    let x1 = z1 / (1.0 + vf * (k1 - 1.0));
    let x2 = z2 / (1.0 + vf * (k2 - 1.0));
    Ok((vf, vec![x1, x2], vec![k1 * x1, k2 * x2]))
}

/// `chemicals.flash_inner_loop` default dispatch (analytical for N=2, LN2 otherwise).
pub fn flash_inner_loop(zs: &[f64], ks: &[f64]) -> Result<(f64, Vec<f64>, Vec<f64>), FlashError> {
    if zs.len() == 2 { rachford_rice_binary(zs, ks) } else { rachford_rice(zs, ks, None) }
}

pub fn wilson_k_value(T: f64, P: f64, Tc: f64, Pc: f64, omega: f64) -> f64 {
    Pc / P * (5.37 * (1.0 + omega) * (1.0 - Tc / T)).exp()
}

/// Result of a Wilson-K flash: `(T, P, VF, xs, ys)`.
pub type FlashResult = (f64, f64, f64, Vec<f64>, Vec<f64>);

/// `chemicals.flash_wilson` for the (T, P), (T, VF) and (P, VF) specifications.
pub fn flash_wilson(zs: &[f64], tcs: &[f64], pcs: &[f64], omegas: &[f64], T: Option<f64>, P: Option<f64>, VF: Option<f64>) -> Result<FlashResult, FlashError> {
    let n = zs.len();
    match (T, P, VF) {
        (Some(t), Some(p), _) => {
            let p_inv = 1.0 / p;
            let t_inv = 1.0 / t;
            let ks: Vec<f64> = (0..n).map(|i| p_inv * pcs[i] * (5.37 * (1.0 + omegas[i]) * (1.0 - tcs[i] * t_inv)).exp()).collect();
            let (vf, xs, ys) = flash_inner_loop(zs, &ks)?;
            Ok((t, p, vf, xs, ys))
        }
        (Some(t), None, Some(vf)) => {
            let t_inv = 1.0 / t;
            let kp: Vec<f64> = (0..n).map(|i| pcs[i] * (5.37 * (1.0 + omegas[i]) * (1.0 - tcs[i] * t_inv)).exp()).collect();
            if vf == 0.0 {
                let pb: f64 = (0..n).map(|i| zs[i] * kp[i]).sum();
                let ys = (0..n).map(|i| zs[i] * kp[i] / pb).collect();
                return Ok((t, pb, 0.0, zs.to_vec(), ys));
            }
            if vf == 1.0 {
                let inv: f64 = (0..n).map(|i| zs[i] / kp[i]).sum();
                let pd = 1.0 / inv;
                let xs = (0..n).map(|i| zs[i] / kp[i] * pd).collect();
                return Ok((t, pd, 1.0, xs, zs.to_vec()));
            }
            let pb: f64 = (0..n).map(|i| zs[i] * kp[i]).sum();
            let pd = 1.0 / (0..n).map(|i| zs[i] / kp[i]).sum::<f64>();
            let err = |p: f64| {
                let (mut f, mut df) = (0.0, 0.0);
                for i in 0..n {
                    let km1 = kp[i] / p - 1.0;
                    let den = 1.0 + vf * km1;
                    f += zs[i] * km1 / den;
                    let dk = -kp[i] / (p * p);
                    df += zs[i] * dk / (den * den);
                }
                (f, df)
            };
            let guess = pb + vf * (pd - pb);
            let p = newton_bracketed(err, pd, pb, guess, 1e-15, 200).map_err(|_| FlashError::NoConvergence)?;
            let mut xs = vec![0.0; n];
            let mut ys = vec![0.0; n];
            for i in 0..n { let ki = kp[i] / p; let xi = zs[i] / (1.0 + vf * (ki - 1.0)); xs[i] = xi; ys[i] = ki * xi; }
            Ok((t, p, vf, xs, ys))
        }
        (None, Some(p), Some(vf)) => {
            let x50: Vec<f64> = (0..n).map(|i| 5.37 * (omegas[i] + 1.0)).collect();
            let logp = p.ln();
            let (mut t_low, mut t_high) = (1e100f64, 0.0f64);
            for i in 0..n {
                let tk1 = tcs[i] * x50[i] / (x50[i] - logp + pcs[i].ln());
                t_low = t_low.min(tk1); t_high = t_high.max(tk1);
            }
            if t_low < 0.0 { t_low = 1e-12; }
            if t_high <= 0.0 { return Err(FlashError::BadInput("No temperature exists which makes Wilson K factor above 1 - decrease pressure")); }
            // Residual of the RR equation at fixed VF as a function of T; monotonic increasing.
            let resid = |t: f64| {
                let (mut f, mut df) = (0.0, 0.0);
                for i in 0..n {
                    let ki = pcs[i] / p * (x50[i] * (1.0 - tcs[i] / t)).exp();
                    let dki = ki * x50[i] * tcs[i] / (t * t);
                    let den = 1.0 + vf * (ki - 1.0);
                    f += zs[i] * (ki - 1.0) / den;
                    df += zs[i] * dki / (den * den);
                }
                (f, df)
            };
            // bracket: at t_low all K<=1 (f<=0), at t_high all K>=1 (f>=0)
            let lo = t_low * (1.0 - 1e-12);
            let hi = t_high * (1.0 + 1e-12);
            let t = newton_bracketed(resid, lo, hi, 0.5 * (lo + hi), 1e-15, 300).map_err(|_| FlashError::NoConvergence)?;
            let mut xs = vec![0.0; n];
            let mut ys = vec![0.0; n];
            for i in 0..n {
                let ki = pcs[i] / p * (x50[i] * (1.0 - tcs[i] / t)).exp();
                let xi = zs[i] / (1.0 + vf * (ki - 1.0));
                xs[i] = xi; ys[i] = ki * xi;
            }
            Ok((t, p, vf, xs, ys))
        }
        _ => Err(FlashError::BadInput("Provide two of P, T, and VF")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn rr_docstring_example() {
        // chemicals docstring: Rachford_Rice_solution_LN2([0.5, 0.3, 0.2], [1.685, 0.742, 0.532])
        let (vf, xs, ys) = rachford_rice(&[0.5, 0.3, 0.2], &[1.685, 0.742, 0.532], None).unwrap();
        assert!((vf - 0.690_730_262_773_8).abs() < 1e-12, "{vf}");
        assert!((xs[0] - 0.339_408_696_966_3).abs() < 1e-12);
        assert!((ys[2] - 0.157_224_749_806_1).abs() < 1e-12);
    }
}
#[cfg(test)]
mod regression_tests {
    use super::*;
    #[test]
    /// V/F a few hundredths above the Whitson–Michelsen lower bound, where the
    /// transformed function's value at the bracket ends is pole noise.
    fn rr_near_vmin() {
        let zs = [0.4708667255620635, 0.2569783267619253, 0.2721549476760111];
        let ks = [0.10333901524639794, 1.0072424550785266, 0.03844186130664865];
        let (vf, _, _) = rachford_rice(&zs, &ks, None).unwrap();
        let h: f64 = zs.iter().zip(ks.iter()).map(|(z, k)| z * (k - 1.0) / (1.0 + vf * (k - 1.0))).sum();
        assert!(h.abs() < 1e-14, "{h}");
        assert!((vf + 102.3130073024418).abs() < 1e-8, "{vf}");
    }
}
