//! Special functions.

/// `(W0(e^L), ln W0(e^L))` without forming `e^L`, so it works for any `L`
/// (no overflow for huge arguments). Solves `w + ln w = L` with the
/// Fritsch–Shafer–Crowley iteration (one `ln` per step, fourth order).
#[allow(non_snake_case)]
pub fn lambertw0_exp(L: f64) -> (f64, f64) {
    if !(L >= 1.1) {
        let w = lambertw0(L.exp());
        return (w, w.ln());
    }
    // Asymptotic start; its relative error is below 4% for L >= 1.1, so two
    // fourth-order steps reach ~(0.04)^16, far below double precision.
    let l2 = L.ln();
    let mut w = L - l2 + l2 / L;
    let mut lnw = w.ln();
    for step in 0..2 {
        let z = L - lnw - w;
        let w1 = 1.0 + w;
        let q = 2.0 * w1 * (w1 + 2.0 * z / 3.0);
        let eps = z / w1 * (q - z) / (q - 2.0 * z);
        w *= 1.0 + eps;
        // after the second step |eps| < 1e-5, so ln(1+eps) by series
        // (truncation error eps^4/4 < 3e-21) saves a logarithm
        lnw = if step == 0 { w.ln() } else { lnw + eps * (1.0 - eps * (0.5 - eps / 3.0)) };
    }
    (w, lnw)
}

/// Principal branch W0 of the Lambert W function for real `x >= -1/e`.
/// Halley iteration from a branch-point / asymptotic initial guess; converges
/// to machine precision (agrees with `scipy.special.lambertw(x).real`).
pub fn lambertw0(x: f64) -> f64 {
    const E_INV: f64 = 0.367_879_441_171_442_33;
    if x.is_nan() || x < -E_INV { return f64::NAN; }
    if x == 0.0 { return 0.0; }
    if x == f64::INFINITY { return f64::INFINITY; }
    if x >= 3.0 {
        // Fritsch–Shafer–Crowley: one ln per step, fourth-order convergence
        // (two steps from this start reach full double precision)
        let l1 = x.ln();
        let l2 = l1.ln();
        let mut w = l1 - l2 + l2 / l1;
        for _ in 0..3 {
            let z = (x / w).ln() - w;
            let w1 = 1.0 + w;
            let q = 2.0 * w1 * (w1 + 2.0 * z / 3.0);
            let eps = z / w1 * (q - z) / (q - 2.0 * z);
            w *= 1.0 + eps;
            if eps.abs() < 1e-16 { break; }
        }
        return w;
    }
    let mut w = if x < -0.32 {
        let p = (2.0 * (std::f64::consts::E * x + 1.0)).sqrt();
        -1.0 + p - p * p / 3.0 + 11.0 / 72.0 * p * p * p
    } else if x < 3.0 {
        let l = x.ln_1p(); l * (1.0 - l.ln_1p() / (2.0 + l))
    } else {
        let l1 = x.ln(); let l2 = l1.ln();
        l1 - l2 + l2 / l1
    };
    for _ in 0..30 {
        let ew = w.exp();
        let f = w * ew - x;
        let wp1 = w + 1.0;
        if wp1 == 0.0 { break; }
        let denom = ew * wp1 - (w + 2.0) * f / (2.0 * wp1);
        let dw = f / denom;
        w -= dw;
        if dw.abs() <= 1e-15 * (1.0 + w.abs()) { break; }
    }
    w
}

/// Lower branch W_{-1} of the Lambert W function for real `-1/e <= x < 0`
/// (agrees with `scipy.special.lambertw(x, k=-1).real`).
pub fn lambertw_m1(x: f64) -> f64 {
    const E_INV: f64 = 0.367_879_441_171_442_33;
    if x == 0.0 { return f64::NEG_INFINITY; } // limit as x -> 0-
    if x.is_nan() || x < -E_INV || x > 0.0 { return f64::NAN; }
    let mut w = if x < -0.25 {
        let p = -(2.0 * (std::f64::consts::E * x + 1.0)).max(0.0).sqrt();
        -1.0 + p - p * p / 3.0 + 11.0 / 72.0 * p * p * p
    } else {
        let l1 = (-x).ln(); let l2 = (-l1).ln();
        l1 - l2 + l2 / l1
    };
    for _ in 0..50 {
        let ew = w.exp();
        let f = w * ew - x;
        let wp1 = w + 1.0;
        if wp1 == 0.0 { break; }
        let dw = f / (ew * wp1 - (w + 2.0) * f / (2.0 * wp1));
        if !dw.is_finite() { break; }
        w -= dw;
        if dw.abs() <= 1e-15 * (1.0 + w.abs()) { break; }
    }
    w
}

#[cfg(test)]
mod tests {
    #[test]
    fn lambertw0_exp_solves_w_plus_ln_w() {
        let mut L = 1.1;
        while L < 1e12 {
            let (w, lnw) = lambertw0_exp(L);
            let r = (w + lnw - L).abs();
            assert!(r <= 4.0 * f64::EPSILON * L, "L={L} resid={r}");
            assert!((lnw - w.ln()).abs() <= 2.0 * f64::EPSILON * lnw.abs().max(1.0), "L={L}");
            if L < 700.0 {
                let w0 = lambertw0(L.exp());
                assert!((w / w0 - 1.0).abs() < 4e-16, "L={L} {w} {w0}");
            }
            L *= 1.07;
        }
        for L in [-5.0, 0.0, 0.5, 1.0] {
            let (w, lnw) = lambertw0_exp(L);
            assert!((w - lambertw0(f64::exp(L))).abs() < 1e-16 && (lnw - w.ln()).abs() < 1e-15);
        }
    }

    use super::*;
    #[test]
    fn known_values() {
        assert!((lambertw0(1.0) - 0.567_143_290_409_783_8).abs() < 1e-15);
        assert!((lambertw0(10.0) - 1.745_528_002_740_699_4).abs() < 1e-14);
        assert!((lambertw0(1e10) - 20.028_685_413_304_86).abs() < 1e-12);
        assert!((lambertw0(-0.3) + 0.489_402_227_180_214_2).abs() < 1e-13);
        assert!((lambertw_m1(-0.3) + 1.781_337_023_421_627_9).abs() < 1e-12);
        assert!((lambertw_m1(-1e-10) + 26.295_238_819_246_926).abs() < 1e-11);
    }
}

/// `W_{-1}(-e^y)` for `y <= -1`, computed without forming `e^y`, so it stays
/// accurate when `e^y` would underflow (solves `w + ln(-w) = y`).
pub fn lambertw_m1_neg_exp(y: f64) -> f64 {
    if y.is_nan() || y > -1.0 { return f64::NAN; }
    if y > -30.0 { return lambertw_m1(-y.exp()); }
    if y == f64::NEG_INFINITY { return f64::NEG_INFINITY; }
    let mut w = y - (-y).ln();
    for _ in 0..20 {
        let f = w + (-w).ln() - y;
        let dw = f / (1.0 + 1.0 / w);
        w -= dw;
        if dw.abs() <= 1e-16 * w.abs() { break; }
    }
    w
}

/// Modified Bessel function of the first kind, order 0, for real `x`.
/// Power series for |x| <= 30 (all terms positive, no cancellation) and the
/// Hankel asymptotic expansion beyond; relative accuracy ~1e-15.
pub fn bessel_i0(x: f64) -> f64 {
    let ax = x.abs();
    if ax <= 30.0 {
        let q = 0.25 * ax * ax;
        let mut term = 1.0;
        let mut sum = 1.0;
        let mut k = 1.0;
        loop {
            term *= q / (k * k);
            sum += term;
            if term < 1e-17 * sum { break; }
            k += 1.0;
        }
        sum
    } else {
        // I0(x) ~ e^x / sqrt(2 pi x) * sum_k ((2k-1)!!)^2 / (k! (8x)^k)
        let mut term = 1.0;
        let mut sum = 1.0;
        for k in 1..30 {
            let kk = k as f64;
            term *= (2.0 * kk - 1.0) * (2.0 * kk - 1.0) / (kk * 8.0 * ax);
            sum += term;
            if term.abs() < 1e-17 * sum { break; }
        }
        ax.exp() / (2.0 * std::f64::consts::PI * ax).sqrt() * sum
    }
}

#[cfg(test)]
mod bessel_tests {
    #[test]
    fn i0_values() {
        // scipy.special.i0 reference values
        for (x, r) in [(0.0, 1.0), (1.0, 1.266_065_877_752_008_4), (10.0, 2815.716_628_466_254), (35.0, 107_338_818_494_514.08), (30.5, 1_278_062_138_712.566_4)] {
            let v = super::bessel_i0(x);
            assert!(((v - r) / r).abs() < 2e-15, "{x} {v} {r}");
        }
    }
}
