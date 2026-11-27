//! Real roots of the monic cubic `x^3 + b x^2 + c x + d = 0`.
//!
//! Roots are obtained analytically (trigonometric / Cardano form) and then
//! polished with two Newton steps so they are accurate to ~1 ulp, which is
//! what the iterative volume solvers in `thermo` also converge to.

/// Returns the real roots in ascending order (1 or 3 values; a double root
/// is reported twice).
pub fn real_roots(b: f64, c: f64, d: f64) -> ([f64; 3], usize) {
    let mut roots = [f64::NAN; 3];
    let b3 = b / 3.0;
    let p = c - b * b3;                     // depressed cubic t^3 + p t + q
    let q = 2.0 * b3 * b3 * b3 - b3 * c + d;
    let disc = (q * 0.5) * (q * 0.5) + (p / 3.0) * (p / 3.0) * (p / 3.0);
    let n;
    if disc > 0.0 {
        let s = disc.sqrt();
        let u = (-q * 0.5 + s).cbrt();
        let v = (-q * 0.5 - s).cbrt();
        roots[0] = u + v - b3;
        n = 1;
    } else {
        let r = (-p / 3.0).max(0.0).sqrt();
        if r == 0.0 {
            roots = [-b3; 3];
            n = 3;
        } else {
            let arg = (-q / (2.0 * r * r * r)).clamp(-1.0, 1.0);
            let phi = arg.acos();
            for k in 0..3 {
                roots[k] = 2.0 * r * ((phi + 2.0 * std::f64::consts::PI * k as f64) / 3.0).cos() - b3;
            }
            n = 3;
        }
    }
    for x in roots.iter_mut().take(n) {
        for _ in 0..3 {
            let f = ((*x + b) * *x + c) * *x + d;
            let df = (3.0 * *x + 2.0 * b) * *x + c;
            if df != 0.0 {
                let xn = *x - f / df;
                if xn.is_finite() { *x = xn; }
            }
        }
    }
    roots[..n].sort_by(|a, b| a.partial_cmp(b).unwrap());
    (roots, n)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn three_roots() {
        // (x-1)(x-2)(x-3) = x^3 - 6x^2 + 11x - 6
        let (r, n) = real_roots(-6.0, 11.0, -6.0);
        assert_eq!(n, 3);
        for (a, b) in r.iter().zip([1.0, 2.0, 3.0]) { assert!((a - b).abs() < 1e-12); }
    }
    #[test]
    fn one_root() {
        let (r, n) = real_roots(0.0, 1.0, -2.0); // x^3 + x - 2 -> x=1
        assert_eq!(n, 1);
        assert!((r[0] - 1.0).abs() < 1e-14);
    }
}
