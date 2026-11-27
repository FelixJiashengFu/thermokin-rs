//! Speciation of simultaneous equilibria `Πᵢ cᵢ^νⱼᵢ = Kⱼ` in a closed system
//! (ChemPy's `EqSystem.root`).
//!
//! Method. Pick any μ⁰ with ν μ⁰ = −ln K (least-norm) and a basis `A` of the
//! reaction invariants (rows spanning null(ν)). Every positive solution has
//! the form ln c = −μ⁰ + Aᵀλ, which satisfies all equilibria identically; the
//! conservation laws A c = A c₀ are then the stationarity conditions of the
//! strictly convex function φ(λ) = Σᵢ exp(−μ⁰ᵢ + (Aᵀλ)ᵢ) − λ·A c₀.
//! Newton's method with an Armijo line search on φ therefore converges
//! globally. Species that cannot form from the initial composition
//! (a reaction can only run if every species on one side is present) are
//! exactly zero and are removed first, which keeps φ bounded below.
#![allow(non_snake_case)]

use tk_core::linalg::Lu;

#[derive(Clone, Debug)]
pub struct EqSystem {
    pub n: usize,
    pub m: usize,
    /// net stoichiometry, row-major (m × n), products positive
    pub nu: Vec<f64>,
    pub lnK: Vec<f64>,
    /// optional user conservation vectors (rows × n), e.g. charge and elements
    pub invariants: Option<(usize, Vec<f64>)>,
}

#[derive(Clone, Debug)]
pub struct EqResult {
    pub c: Vec<f64>,
    pub iterations: usize,
    pub success: bool,
    /// max relative conservation residual
    pub residual: f64,
}

fn dot(a: &[f64], b: &[f64]) -> f64 { a.iter().zip(b).map(|(x, y)| x * y).sum() }

/// Orthonormal basis of the row space of `rows` (each of length n), by
/// modified Gram–Schmidt with re-orthogonalisation.
fn orthonormalize(rows: &[Vec<f64>], tol: f64) -> Vec<Vec<f64>> {
    let mut q: Vec<Vec<f64>> = Vec::new();
    for r in rows {
        let norm0 = dot(r, r).sqrt();
        if norm0 == 0.0 { continue; }
        let mut v = r.clone();
        for _ in 0..2 {
            for qi in &q { let p = dot(&v, qi); for (a, b) in v.iter_mut().zip(qi) { *a -= p * b; } }
        }
        let nv = dot(&v, &v).sqrt();
        if nv > tol * norm0 { v.iter_mut().for_each(|a| *a /= nv); q.push(v); }
    }
    q
}

/// Basis of null(ν) from Gauss–Jordan elimination. Pivot columns are chosen
/// among the species with the smallest initial amount, so the abundant
/// species (e.g. the solvent) end up as free variables that each appear in a
/// single invariant; this keeps charge-like invariants free of the solvent and
/// avoids cancellation when trace species are recovered from A c = A c₀.
fn nullspace_rref(nu: &[Vec<f64>], ns: usize, c0: &[f64]) -> Vec<Vec<f64>> {
    let mut a: Vec<Vec<f64>> = nu.to_vec();
    let nr = a.len();
    let mut pivots: Vec<usize> = Vec::new();
    let mut is_pivot = vec![false; ns];
    let mut order: Vec<usize> = (0..ns).collect();
    order.sort_by(|&i, &j| c0[i].partial_cmp(&c0[j]).unwrap());
    let mut row = 0;
    while row < nr {
        // first column (in order of increasing c0) usable as a pivot
        let mut found = None;
        for &col in &order {
            if is_pivot[col] { continue; }
            let mut best = (0.0, usize::MAX);
            for r in row..nr {
                let rmax = a[r].iter().fold(0.0f64, |m, v| m.max(v.abs()));
                let v = a[r][col].abs();
                if rmax > 0.0 && v > 1e-10 * rmax && v > best.0 { best = (v, r); }
            }
            if best.1 != usize::MAX { found = Some((col, best.1)); break; }
        }
        let Some((col, r)) = found else { break };
        a.swap(row, r);
        let p = a[row][col];
        for v in a[row].iter_mut() { *v /= p; }
        for r2 in 0..nr {
            if r2 != row {
                let f = a[r2][col];
                if f != 0.0 { for k in 0..ns { let t = a[row][k]; a[r2][k] -= f * t; } a[r2][col] = 0.0; }
            }
        }
        pivots.push(col);
        is_pivot[col] = true;
        row += 1;
    }
    let mut out = Vec::new();
    for f in 0..ns {
        if is_pivot[f] { continue; }
        let mut v = vec![0.0; ns];
        v[f] = 1.0;
        for (r, &pc) in pivots.iter().enumerate() { v[pc] = -a[r][f]; }
        out.push(v);
    }
    out
}

/// max over invariants of |A c − b| / Σ|A|(c + c₀)
fn rel_resid(A: &[Vec<f64>], c: &[f64], c0: &[f64], b: &[f64]) -> f64 {
    A.iter().zip(b).map(|(a, &bk)| {
        let s: f64 = a.iter().zip(c.iter().zip(c0)).map(|(x, (ci, c0i))| x.abs() * (ci + c0i)).sum();
        (dot(a, c) - bk).abs() / s.max(1e-300)
    }).fold(0.0, f64::max)
}

impl EqSystem {
    pub fn new(n: usize, nu: Vec<f64>, K: &[f64], invariants: Option<(usize, Vec<f64>)>) -> Result<Self, String> {
        let m = K.len();
        if nu.len() != m * n { return Err(format!("stoichiometry must be ({m}, {n})")); }
        if K.iter().any(|&k| !(k > 0.0)) { return Err("equilibrium constants must be positive".into()); }
        if let Some((r, a)) = &invariants { if a.len() != r * n { return Err("invariant matrix has the wrong shape".into()); } }
        Ok(EqSystem { n, m, nu, lnK: K.iter().map(|k| k.ln()).collect(), invariants })
    }

    /// Species that can be non-zero, and reactions among them.
    fn support(&self, c0: &[f64]) -> (Vec<bool>, Vec<bool>) {
        let (n, m) = (self.n, self.m);
        let mut present: Vec<bool> = c0.iter().map(|&c| c > 0.0).collect();
        let mut changed = true;
        while changed {
            changed = false;
            for j in 0..m {
                let row = &self.nu[j * n..(j + 1) * n];
                let lhs_ok = (0..n).all(|i| row[i] >= 0.0 || present[i]);
                let rhs_ok = (0..n).all(|i| row[i] <= 0.0 || present[i]);
                if lhs_ok || rhs_ok {
                    for i in 0..n { if row[i] != 0.0 && !present[i] { present[i] = true; changed = true; } }
                }
            }
        }
        let active = (0..m).map(|j| (0..n).all(|i| self.nu[j * n + i] == 0.0 || present[i])).collect();
        (present, active)
    }

    pub fn solve(&self, c0: &[f64]) -> Result<EqResult, String> {
        let n = self.n;
        if c0.len() != n { return Err("c0 has the wrong length".into()); }
        if c0.iter().any(|&c| c < 0.0 || !c.is_finite()) { return Err("initial concentrations must be finite and >= 0".into()); }
        let (present, active) = self.support(c0);
        let sp: Vec<usize> = (0..n).filter(|&i| present[i]).collect();
        let rx: Vec<usize> = (0..self.m).filter(|&j| active[j]).collect();
        let ns = sp.len();
        let nr = rx.len();
        let mut c = vec![0.0; n];
        if ns == 0 { return Ok(EqResult { c, iterations: 0, success: true, residual: 0.0 }); }
        let nu: Vec<Vec<f64>> = rx.iter().map(|&j| sp.iter().map(|&i| self.nu[j * n + i]).collect()).collect();
        let lnK: Vec<f64> = rx.iter().map(|&j| self.lnK[j]).collect();
        // μ0 = −νᵀ (ν νᵀ)⁻¹ ln K
        let mut mu0 = vec![0.0; ns];
        if nr > 0 {
            let mut g = vec![0.0; nr * nr];
            for a in 0..nr { for b in 0..nr { g[a * nr + b] = dot(&nu[a], &nu[b]); } }
            let lu = Lu::factor(g, nr).ok_or("equilibria are linearly dependent")?;
            let mut y = lnK.clone();
            lu.solve(&mut y);
            for a in 0..nr { for i in 0..ns { mu0[i] -= nu[a][i] * y[a]; } }
            // reject dependent equilibria that the Gram matrix let through numerically
            if orthonormalize(&nu, 1e-10).len() < nr { return Err("equilibria are linearly dependent".into()); }
        }
        // Invariant basis: user rows first (kept unscaled for conditioning),
        // completed by an orthonormal complement of row(ν).
        let q_nu = orthonormalize(&nu, 1e-10);
        let mut basis_test = q_nu.clone();
        let mut A: Vec<Vec<f64>> = Vec::new();
        if let Some((r, a)) = &self.invariants {
            for k in 0..*r {
                let row: Vec<f64> = sp.iter().map(|&i| a[k * n + i]).collect();
                // must be orthogonal to every reaction (a true invariant)
                let nr2 = dot(&row, &row).sqrt();
                if nr2 == 0.0 { continue; }
                if nu.iter().any(|v| dot(v, &row).abs() > 1e-9 * nr2 * dot(v, v).sqrt()) { continue; }
                let before = basis_test.len();
                let mut trial = basis_test.clone();
                trial.push(row.clone());
                let ortho = orthonormalize(&trial, 1e-9);
                if ortho.len() > before { basis_test = ortho; A.push(row); }
            }
        }
        let c0r: Vec<f64> = sp.iter().map(|&i| c0[i]).collect();
        for v in nullspace_rref(&nu, ns, &c0r) {
            if basis_test.len() >= ns { break; }
            let before = basis_test.len();
            let mut trial = basis_test.clone();
            trial.push(v.clone());
            let ortho = orthonormalize(&trial, 1e-9);
            if ortho.len() > before { A.push(v); basis_test = ortho; }
        }
        if basis_test.len() != ns { return Err("could not build a complete set of reaction invariants".into()); }
        let na = A.len();
        let b: Vec<f64> = A.iter().map(|a| dot(a, &c0r)).collect();
        let cmax = c0r.iter().cloned().fold(0.0, f64::max);

        let conc = |lam: &[f64], out: &mut [f64]| {
            for i in 0..ns {
                let mut e = -mu0[i];
                for k in 0..na { e += A[k][i] * lam[k]; }
                out[i] = e.min(700.0).exp();
            }
        };

        // initial λ: least squares fit of Aᵀλ to ln(c_guess) + μ0
        let mut lam = vec![0.0; na];
        if na > 0 {
            let target: Vec<f64> = (0..ns).map(|i| (c0r[i].max(1e-10 * cmax)).ln() + mu0[i]).collect();
            let mut g = vec![0.0; na * na];
            for a in 0..na { for bb in 0..na { g[a * na + bb] = dot(&A[a], &A[bb]); } }
            let mut rhs: Vec<f64> = A.iter().map(|a| dot(a, &target)).collect();
            Lu::factor(g, na).ok_or("singular invariant basis")?.solve(&mut rhs);
            lam = rhs;
        }
        let mut cc = vec![0.0; ns];
        conc(&lam, &mut cc);
        let mut it = 0;
        let mut success = na == 0;
        let mut resid = 0.0;
        let mut best = (f64::INFINITY, cc.clone());
        while na > 0 && it < 500 {
            it += 1;
            let grad: Vec<f64> = (0..na).map(|k| dot(&A[k], &cc) - b[k]).collect();
            resid = rel_resid(&A, &cc, &c0r, &b);
            if resid < best.0 { best = (resid, cc.clone()); }
            if resid < 1e-15 { success = true; break; }
            let mut h = vec![0.0; na * na];
            for a in 0..na {
                for bb in a..na {
                    let mut s = 0.0;
                    for i in 0..ns { s += A[a][i] * A[bb][i] * cc[i]; }
                    h[a * na + bb] = s;
                    h[bb * na + a] = s;
                }
            }
            // symmetric diagonal scaling before LU
            let d: Vec<f64> = (0..na).map(|a| 1.0 / h[a * na + a].sqrt().max(1e-300)).collect();
            for a in 0..na { for bb in 0..na { h[a * na + bb] *= d[a] * d[bb]; } }
            let Some(lu) = Lu::factor(h, na) else { break };
            let mut step: Vec<f64> = (0..na).map(|k| -grad[k] * d[k]).collect();
            lu.solve(&mut step);
            for k in 0..na { step[k] *= d[k]; }
            let smax = step.iter().fold(0.0f64, |m, v| m.max(v.abs()));
            if smax < 1e-14 { success = resid < 1e-10; break; }
            // Armijo backtracking on φ. The decrease Δφ(t) = Σ cᵢ expm1(t (Aᵀs)ᵢ) − t s·b
            // is evaluated directly (not as a difference of two large φ values),
            // so the test stays meaningful when trace species are being resolved
            // next to a 55 mol/L solvent.
            let ats: Vec<f64> = (0..ns).map(|i| (0..na).map(|k| A[k][i] * step[k]).sum()).collect();
            let sb = dot(&step, &b);
            let slope = dot(&grad, &step);
            let dphi = |t: f64| -> f64 { (0..ns).map(|i| cc[i] * (t * ats[i]).min(700.0).exp_m1()).sum::<f64>() - t * sb };
            let mut t = (30.0 / smax).min(1.0);
            let mut accepted = false;
            while t >= 1e-10 {
                if dphi(t) <= 1e-4 * t * slope { accepted = true; break; }
                t *= 0.5;
            }
            if !accepted { t = (30.0 / smax).min(1.0); }
            let mut lam_new = lam.clone();
            let mut c_new = vec![0.0; ns];
            for k in 0..na { lam_new[k] = lam[k] + t * step[k]; }
            conc(&lam_new, &mut c_new);
            if !accepted {
                // rounding-level stall: keep the Newton step only if it reduces the residual
                let r_new = rel_resid(&A, &c_new, &c0r, &b);
                if !(r_new < resid) { success = resid < 1e-10; break; }
            }
            lam = lam_new;
            cc = c_new;
            if t == 1.0 && smax < 1e-12 {
                // quadratic phase: the step just taken has converged λ
                resid = rel_resid(&A, &cc, &c0r, &b);
                if resid < best.0 { best = (resid, cc.clone()); }
                success = resid < 1e-10;
                break;
            }
        }
        if na > 0 && best.0 < resid { resid = best.0; cc = best.1; }
        for (k, &i) in sp.iter().enumerate() { c[i] = cc[k]; }
        Ok(EqResult { c, iterations: it, success, residual: resid })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn water_autoprotolysis() {
        // H2O = H+ + OH-, K = 1e-14/55.4; species [H+, OH-, H2O]
        let eq = EqSystem::new(3, vec![1.0, 1.0, -1.0], &[1e-14 / 55.4], None).unwrap();
        let r = eq.solve(&[0.0, 0.0, 55.4]).unwrap();
        assert!(r.success);
        assert!((r.c[0] / 1e-7 - 1.0).abs() < 1e-6, "{:?}", r.c);
        assert!((r.c[0] / r.c[1] - 1.0).abs() < 1e-14, "{:?}", r.c);
    }
    #[test]
    fn absent_species_stay_zero() {
        // A = B (K=2), C = D (K=3); only A present -> C, D zero
        let eq = EqSystem::new(4, vec![-1., 1., 0., 0., 0., 0., -1., 1.], &[2.0, 3.0], None).unwrap();
        let r = eq.solve(&[1.0, 0.0, 0.0, 0.0]).unwrap();
        assert!((r.c[0] - 1.0 / 3.0).abs() < 1e-14 && (r.c[1] - 2.0 / 3.0).abs() < 1e-14);
        assert_eq!(r.c[2], 0.0);
        assert_eq!(r.c[3], 0.0);
    }
}
