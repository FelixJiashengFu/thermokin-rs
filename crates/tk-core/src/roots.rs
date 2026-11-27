//! Scalar root finding.

/// Error type for root finders.
#[derive(Debug, Clone, PartialEq)]
pub enum RootError {
    NotBracketed { fa: f64, fb: f64 },
    MaxIter { x: f64, f: f64 },
    NonFinite,
}

impl std::fmt::Display for RootError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            RootError::NotBracketed { fa, fb } => write!(f, "root not bracketed: f(a)={fa}, f(b)={fb}"),
            RootError::MaxIter { x, f: fx } => write!(f, "maximum iterations reached at x={x} (f={fx})"),
            RootError::NonFinite => write!(f, "non-finite function value"),
        }
    }
}
impl std::error::Error for RootError {}

/// Brent's method (same algorithm as `scipy.optimize.brentq`).
pub fn brent<F: FnMut(f64) -> f64>(mut f: F, a: f64, b: f64, xtol: f64, rtol: f64, maxiter: usize) -> Result<f64, RootError> {
    let (mut xpre, mut xcur) = (a, b);
    let (mut fpre, mut fcur) = (f(xpre), f(xcur));
    let (mut xblk, mut fblk, mut spre, mut scur) = (0.0, 0.0, 0.0, 0.0);
    if fpre == 0.0 { return Ok(xpre); }
    if fcur == 0.0 { return Ok(xcur); }
    if fpre.signum() == fcur.signum() { return Err(RootError::NotBracketed { fa: fpre, fb: fcur }); }
    for _ in 0..maxiter {
        if fpre != 0.0 && fcur != 0.0 && fpre.signum() != fcur.signum() {
            xblk = xpre; fblk = fpre; spre = xcur - xpre; scur = spre;
        }
        if fblk.abs() < fcur.abs() {
            xpre = xcur; xcur = xblk; xblk = xpre;
            fpre = fcur; fcur = fblk; fblk = fpre;
        }
        let delta = (xtol + rtol * xcur.abs()) / 2.0;
        let sbis = (xblk - xcur) / 2.0;
        if fcur == 0.0 || sbis.abs() < delta { return Ok(xcur); }
        if spre.abs() > delta && fcur.abs() < fpre.abs() {
            let stry = if xpre == xblk {
                -fcur * (xcur - xpre) / (fcur - fpre)
            } else {
                let dpre = (fpre - fcur) / (xpre - xcur);
                let dblk = (fblk - fcur) / (xblk - xcur);
                -fcur * (fblk * dblk - fpre * dpre) / (dblk * dpre * (fblk - fpre))
            };
            if 2.0 * stry.abs() < spre.abs().min(3.0 * sbis.abs() - delta) {
                spre = scur; scur = stry;
            } else { spre = sbis; scur = sbis; }
        } else { spre = sbis; scur = sbis; }
        xpre = xcur; fpre = fcur;
        if scur.abs() > delta { xcur += scur } else { xcur += if sbis > 0.0 { delta } else { -delta } }
        fcur = f(xcur);
        if !fcur.is_finite() { return Err(RootError::NonFinite); }
    }
    Err(RootError::MaxIter { x: xcur, f: fcur })
}

/// Newton's method safeguarded by a bracket `[lo, hi]` (falls back to bisection
/// whenever the Newton step leaves the bracket). `fdf` returns `(f, f')`.
pub fn newton_bracketed<F: FnMut(f64) -> (f64, f64)>(mut fdf: F, mut lo: f64, mut hi: f64, x0: f64, xtol: f64, maxiter: usize) -> Result<f64, RootError> {
    let (flo, _) = fdf(lo);
    let (fhi, _) = fdf(hi);
    if !(flo.is_finite() && fhi.is_finite()) { return Err(RootError::NonFinite); }
    if flo == 0.0 { return Ok(lo); }
    if fhi == 0.0 { return Ok(hi); }
    if flo.signum() == fhi.signum() { return Err(RootError::NotBracketed { fa: flo, fb: fhi }); }
    let increasing = fhi > flo;
    let mut x = if x0 > lo && x0 < hi { x0 } else { 0.5 * (lo + hi) };
    for _ in 0..maxiter {
        let (f, df) = fdf(x);
        if f == 0.0 { return Ok(x); }
        if !f.is_finite() { return Err(RootError::NonFinite); }
        if (f > 0.0) == increasing { hi = x } else { lo = x }
        let mut xn = x - f / df;
        if !(xn > lo && xn < hi) || !xn.is_finite() { xn = 0.5 * (lo + hi); }
        if (xn - x).abs() <= xtol * (1.0 + xn.abs()) { return Ok(xn); }
        x = xn;
    }
    let (f, _) = fdf(x);
    Err(RootError::MaxIter { x, f })
}

/// Plain Newton iteration from `x0` with a derivative; used where the
/// original library uses `newton` without a bracket.
pub fn newton<F: FnMut(f64) -> (f64, f64)>(mut fdf: F, x0: f64, xtol: f64, maxiter: usize) -> Result<f64, RootError> {
    let mut x = x0;
    for _ in 0..maxiter {
        let (f, df) = fdf(x);
        if f == 0.0 { return Ok(x); }
        let step = f / df;
        if !step.is_finite() { return Err(RootError::NonFinite); }
        x -= step;
        if step.abs() <= xtol * (1.0 + x.abs()) { return Ok(x); }
    }
    let (f, _) = fdf(x);
    Err(RootError::MaxIter { x, f })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn brent_cos() {
        let r = brent(|x| x.cos() - x, 0.0, 1.0, 1e-14, 4.0 * f64::EPSILON, 100).unwrap();
        assert!((r - 0.739_085_133_215_160_6).abs() < 1e-12);
    }
    #[test]
    fn newton_bracket_cubic() {
        let r = newton_bracketed(|x| (x * x * x - 2.0, 3.0 * x * x), 0.0, 2.0, 1.0, 1e-15, 100).unwrap();
        assert!((r - 2f64.cbrt()).abs() < 1e-13);
    }
}
