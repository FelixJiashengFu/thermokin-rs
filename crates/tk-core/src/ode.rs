//! Variable-order (1–5), quasi-constant step BDF/NDF integrator for stiff ODEs.
//!
//! This is a faithful port of SciPy's `scipy.integrate.BDF` (itself following
//! Shampine & Reichelt, "The MATLAB ODE Suite", 1997) — same predictor,
//! simplified Newton corrector, NDF `kappa` coefficients, error estimate,
//! step/order selection and dense output.  SciPy is BSD-3-Clause licensed;
//! see `THIRD_PARTY_NOTICES.md`.  Because the algorithm is identical, results
//! agree with `solve_ivp(..., method="BDF")` to within the requested tolerance.

use crate::linalg::Lu;

const MAX_ORDER: usize = 5;
const NEWTON_MAXITER: usize = 4;
const MIN_FACTOR: f64 = 0.2;
const MAX_FACTOR: f64 = 10.0;

/// A system `dy/dt = f(t, y)`.
pub trait OdeSystem {
    fn dim(&self) -> usize;
    fn rhs(&mut self, t: f64, y: &[f64], dydt: &mut [f64]);
    /// Fill the dense row-major Jacobian `jac[i*n + j] = ∂f_i/∂y_j`.
    /// Return `false` (the default) to let the solver use finite differences.
    fn jac(&mut self, _t: f64, _y: &[f64], _jac: &mut [f64]) -> bool { false }
}

#[derive(Clone, Debug)]
pub struct BdfOptions {
    pub rtol: f64,
    pub atol: Vec<f64>,
    pub max_step: f64,
    pub first_step: Option<f64>,
    pub max_steps: usize,
}

impl Default for BdfOptions {
    fn default() -> Self {
        BdfOptions { rtol: 1e-3, atol: vec![1e-6], max_step: f64::INFINITY, first_step: None, max_steps: 1_000_000 }
    }
}

#[derive(Clone, Debug, Default)]
pub struct OdeStats { pub nfev: usize, pub njev: usize, pub nlu: usize, pub nsteps: usize }

#[derive(Clone, Debug)]
pub struct OdeSolution {
    pub t: Vec<f64>,
    /// `y[k]` is the state at `t[k]`.
    pub y: Vec<Vec<f64>>,
    pub stats: OdeStats,
    pub success: bool,
    pub message: String,
}

fn rms_norm(x: impl Iterator<Item = f64>, n: usize) -> f64 {
    let s: f64 = x.map(|v| v * v).sum();
    (s / n as f64).sqrt()
}

fn next_toward(t: f64, dir: f64) -> f64 {
    if !t.is_finite() { return t; }
    if dir > 0.0 {
        if t == 0.0 { f64::from_bits(1) } else if t > 0.0 { f64::from_bits(t.to_bits() + 1) } else { f64::from_bits(t.to_bits() - 1) }
    } else {
        -next_toward(-t, 1.0)
    }
}

fn compute_r(order: usize, factor: f64) -> Vec<Vec<f64>> {
    let m = order + 1;
    let mut mm = vec![vec![0.0; m]; m];
    for j in 0..m { mm[0][j] = 1.0; }
    for i in 1..m { for j in 1..m { mm[i][j] = (i as f64 - 1.0 - factor * j as f64) / i as f64; } }
    for i in 1..m { for j in 0..m { mm[i][j] *= mm[i - 1][j]; } }
    mm
}

fn change_d(d: &mut [Vec<f64>], order: usize, factor: f64) {
    let r = compute_r(order, factor);
    let u = compute_r(order, 1.0);
    let m = order + 1;
    // RU = R . U ; D[:m] = RU^T . D[:m]
    let mut ru = vec![vec![0.0; m]; m];
    for i in 0..m { for j in 0..m { let mut s = 0.0; for k in 0..m { s += r[i][k] * u[k][j]; } ru[i][j] = s; } }
    let n = d[0].len();
    let mut newd = vec![vec![0.0; n]; m];
    for i in 0..m { for k in 0..m { let c = ru[k][i]; if c != 0.0 { for (a, b) in newd[i].iter_mut().zip(&d[k]) { *a += c * b; } } } }
    for i in 0..m { d[i].copy_from_slice(&newd[i]); }
}

struct Bdf<'a, S: OdeSystem> {
    sys: &'a mut S,
    n: usize,
    t: f64,
    t_old: f64,
    y: Vec<f64>,
    t_bound: f64,
    direction: f64,
    h_abs: f64,
    d: Vec<Vec<f64>>,
    order: usize,
    n_equal_steps: usize,
    jmat: Vec<f64>,
    lu: Option<Lu>,
    newton_tol: f64,
    rtol: f64,
    atol: Vec<f64>,
    max_step: f64,
    gamma: [f64; MAX_ORDER + 1],
    alpha: [f64; MAX_ORDER + 1],
    error_const: [f64; MAX_ORDER + 2],
    stats: OdeStats,
    fbuf: Vec<f64>,
}

impl<'a, S: OdeSystem> Bdf<'a, S> {
    fn fun(&mut self, t: f64, y: &[f64]) -> Vec<f64> {
        self.stats.nfev += 1;
        let mut f = vec![0.0; self.n];
        self.sys.rhs(t, y, &mut f);
        f
    }

    fn jacobian(&mut self, t: f64, y: &[f64]) -> Vec<f64> {
        self.stats.njev += 1;
        let n = self.n;
        let mut j = vec![0.0; n * n];
        if self.sys.jac(t, y, &mut j) { return j; }
        // forward finite differences
        let f0 = self.fun(t, y);
        let mut yp = y.to_vec();
        let eps = f64::EPSILON.sqrt();
        for c in 0..n {
            let h = eps * y[c].abs().max(self.atol[c.min(self.atol.len() - 1)].max(1e-8));
            let old = yp[c];
            yp[c] = old + h;
            let h = yp[c] - old;
            let f1 = self.fun(t, &yp);
            for r in 0..n { j[r * n + c] = (f1[r] - f0[r]) / h; }
            yp[c] = old;
        }
        j
    }

    fn atol_at(&self, i: usize) -> f64 { if self.atol.len() == 1 { self.atol[0] } else { self.atol[i] } }

    fn new(sys: &'a mut S, t0: f64, y0: &[f64], t_bound: f64, opts: &BdfOptions) -> Self {
        let n = sys.dim();
        let direction = if t_bound != t0 { (t_bound - t0).signum() } else { 1.0 };
        let rtol = if opts.rtol < 100.0 * f64::EPSILON { 100.0 * f64::EPSILON } else { opts.rtol };
        let kappa = [0.0, -0.1850, -1.0 / 9.0, -0.0823, -0.0415, 0.0];
        let mut gamma = [0.0; MAX_ORDER + 1];
        for k in 1..=MAX_ORDER { gamma[k] = gamma[k - 1] + 1.0 / k as f64; }
        let mut alpha = [0.0; MAX_ORDER + 1];
        for k in 0..=MAX_ORDER { alpha[k] = (1.0 - kappa[k]) * gamma[k]; }
        let mut error_const = [0.0; MAX_ORDER + 2];
        for k in 0..=MAX_ORDER { error_const[k] = kappa[k] * gamma[k] + 1.0 / (k as f64 + 1.0); }
        error_const[MAX_ORDER + 1] = 1.0 / (MAX_ORDER as f64 + 2.0);
        let mut s = Bdf {
            sys, n, t: t0, t_old: t0, y: y0.to_vec(), t_bound, direction, h_abs: 0.0,
            d: vec![vec![0.0; n]; MAX_ORDER + 3], order: 1, n_equal_steps: 0,
            jmat: Vec::new(), lu: None,
            newton_tol: (10.0 * f64::EPSILON / rtol).max(0.03f64.min(rtol.sqrt())),
            rtol, atol: opts.atol.clone(), max_step: opts.max_step,
            gamma, alpha, error_const, stats: OdeStats::default(), fbuf: vec![0.0; n],
        };
        let f = s.fun(t0, y0);
        s.h_abs = match opts.first_step { Some(h) => h, None => s.select_initial_step(&f) };
        s.jmat = s.jacobian(t0, y0);
        s.d[0].copy_from_slice(y0);
        for i in 0..n { s.d[1][i] = f[i] * s.h_abs * s.direction; }
        s
    }

    fn select_initial_step(&mut self, f0: &[f64]) -> f64 {
        let n = self.n;
        if n == 0 { return f64::INFINITY; }
        let interval = (self.t_bound - self.t).abs();
        if interval == 0.0 { return 0.0; }
        let scale: Vec<f64> = (0..n).map(|i| self.atol_at(i) + self.y[i].abs() * self.rtol).collect();
        let d0 = rms_norm((0..n).map(|i| self.y[i] / scale[i]), n);
        let d1 = rms_norm((0..n).map(|i| f0[i] / scale[i]), n);
        let mut h0 = if d0 < 1e-5 || d1 < 1e-5 { 1e-6 } else { 0.01 * d0 / d1 };
        h0 = h0.min(interval);
        let y1: Vec<f64> = (0..n).map(|i| self.y[i] + h0 * self.direction * f0[i]).collect();
        let f1 = self.fun(self.t + h0 * self.direction, &y1);
        let d2 = rms_norm((0..n).map(|i| (f1[i] - f0[i]) / scale[i]), n) / h0;
        let h1 = if d1 <= 1e-15 && d2 <= 1e-15 { (1e-6f64).max(h0 * 1e-3) } else { (0.01 / d1.max(d2)).powf(1.0 / 2.0) };
        (100.0 * h0).min(h1).min(interval).min(self.max_step)
    }

    fn factor_lu(&mut self, c: f64) -> Option<Lu> {
        self.stats.nlu += 1;
        let n = self.n;
        let mut a = vec![0.0; n * n];
        for i in 0..n { for j in 0..n { a[i * n + j] = -c * self.jmat[i * n + j]; } a[i * n + i] += 1.0; }
        Lu::factor(a, n)
    }

    /// Returns (converged, n_iter, y, d)
    fn solve_bdf_system(&mut self, t_new: f64, y_predict: &[f64], c: f64, psi: &[f64], scale: &[f64]) -> (bool, usize, Vec<f64>, Vec<f64>) {
        let n = self.n;
        let mut d = vec![0.0; n];
        let mut y = y_predict.to_vec();
        let mut dy_norm_old: Option<f64> = None;
        let mut converged = false;
        let mut k_used = 0;
        let tol = self.newton_tol;
        for k in 0..NEWTON_MAXITER {
            k_used = k;
            self.stats.nfev += 1;
            let mut f = std::mem::take(&mut self.fbuf);
            self.sys.rhs(t_new, &y, &mut f);
            if !f.iter().all(|v| v.is_finite()) { self.fbuf = f; break; }
            let mut dy: Vec<f64> = (0..n).map(|i| c * f[i] - psi[i] - d[i]).collect();
            self.fbuf = f;
            match &self.lu { Some(lu) => lu.solve(&mut dy), None => break }
            let dy_norm = rms_norm((0..n).map(|i| dy[i] / scale[i]), n);
            let rate = dy_norm_old.map(|o| dy_norm / o);
            if let Some(r) = rate {
                if r >= 1.0 || r.powi((NEWTON_MAXITER - k) as i32) / (1.0 - r) * dy_norm > tol { break; }
            }
            for i in 0..n { y[i] += dy[i]; d[i] += dy[i]; }
            if dy_norm == 0.0 || rate.map_or(false, |r| r / (1.0 - r) * dy_norm < tol) { converged = true; break; }
            dy_norm_old = Some(dy_norm);
        }
        (converged, k_used + 1, y, d)
    }

    /// One step; returns Err(message) on failure.
    #[allow(unused_assignments)]
    fn step_impl(&mut self) -> Result<(), String> {
        let n = self.n;
        let t = self.t;
        let min_step = 10.0 * (next_toward(t, self.direction) - t).abs();
        let mut h_abs;
        if self.h_abs > self.max_step {
            h_abs = self.max_step;
            let f = self.max_step / self.h_abs;
            change_d(&mut self.d, self.order, f);
            self.n_equal_steps = 0;
        } else if self.h_abs < min_step {
            h_abs = min_step;
            let f = min_step / self.h_abs;
            change_d(&mut self.d, self.order, f);
            self.n_equal_steps = 0;
        } else {
            h_abs = self.h_abs;
        }
        let order = self.order;
        let mut current_jac = false;
        let (mut y_new, mut d, mut n_iter, mut error_norm, mut t_new, mut scale);
        loop {
            if h_abs < min_step { return Err("Required step size is less than spacing between numbers.".into()); }
            let mut h = h_abs * self.direction;
            t_new = t + h;
            if self.direction * (t_new - self.t_bound) > 0.0 {
                t_new = self.t_bound;
                change_d(&mut self.d, order, (t_new - t).abs() / h_abs);
                self.n_equal_steps = 0;
                self.lu = None;
            }
            h = t_new - t;
            h_abs = h.abs();
            let y_predict: Vec<f64> = (0..n).map(|i| (0..=order).map(|k| self.d[k][i]).sum()).collect();
            scale = (0..n).map(|i| self.atol_at(i) + self.rtol * y_predict[i].abs()).collect::<Vec<f64>>();
            let psi: Vec<f64> = (0..n).map(|i| (1..=order).map(|k| self.d[k][i] * self.gamma[k]).sum::<f64>() / self.alpha[order]).collect();
            let c = h / self.alpha[order];
            let mut converged = false;
            y_new = Vec::new(); d = Vec::new(); n_iter = 0;
            loop {
                if self.lu.is_none() { self.lu = self.factor_lu(c); }
                let r = self.solve_bdf_system(t_new, &y_predict, c, &psi, &scale);
                converged = r.0; n_iter = r.1; y_new = r.2; d = r.3;
                if !converged {
                    if current_jac { break; }
                    self.jmat = self.jacobian(t_new, &y_predict);
                    self.lu = None;
                    current_jac = true;
                    continue;
                }
                break;
            }
            if !converged {
                let factor = 0.5;
                h_abs *= factor;
                change_d(&mut self.d, order, factor);
                self.n_equal_steps = 0;
                self.lu = None;
                continue;
            }
            let safety = 0.9 * (2.0 * NEWTON_MAXITER as f64 + 1.0) / (2.0 * NEWTON_MAXITER as f64 + n_iter as f64);
            scale = (0..n).map(|i| self.atol_at(i) + self.rtol * y_new[i].abs()).collect();
            error_norm = rms_norm((0..n).map(|i| self.error_const[order] * d[i] / scale[i]), n);
            if error_norm > 1.0 {
                let factor = MIN_FACTOR.max(safety * error_norm.powf(-1.0 / (order as f64 + 1.0)));
                h_abs *= factor;
                change_d(&mut self.d, order, factor);
                self.n_equal_steps = 0;
                // As in SciPy: Newton converged, so the (now slightly stale) LU is kept.
            } else {
                break;
            }
            let _ = safety;
        }
        let safety = 0.9 * (2.0 * NEWTON_MAXITER as f64 + 1.0) / (2.0 * NEWTON_MAXITER as f64 + n_iter as f64);
        self.n_equal_steps += 1;
        self.t = t_new;
        self.y = y_new;
        self.h_abs = h_abs;
        for i in 0..n {
            self.d[order + 2][i] = d[i] - self.d[order + 1][i];
            self.d[order + 1][i] = d[i];
        }
        for k in (0..=order).rev() {
            for i in 0..n { let v = self.d[k + 1][i]; self.d[k][i] += v; }
        }
        if self.n_equal_steps < order + 1 { return Ok(()); }
        let error_m_norm = if order > 1 {
            rms_norm((0..n).map(|i| self.error_const[order - 1] * self.d[order][i] / scale[i]), n)
        } else { f64::INFINITY };
        let error_p_norm = if order < MAX_ORDER {
            rms_norm((0..n).map(|i| self.error_const[order + 1] * self.d[order + 2][i] / scale[i]), n)
        } else { f64::INFINITY };
        let norms = [error_m_norm, error_norm, error_p_norm];
        let mut best = 0usize;
        let mut factors = [0.0; 3];
        for (k, en) in norms.iter().enumerate() {
            let expo = -1.0 / (order as f64 + k as f64);
            factors[k] = if *en == 0.0 { f64::INFINITY } else { en.powf(expo) };
        }
        for k in 1..3 { if factors[k] > factors[best] { best = k; } }
        let new_order = (order as isize + best as isize - 1) as usize;
        self.order = new_order;
        let factor = MAX_FACTOR.min(safety * factors[best]);
        self.h_abs *= factor;
        change_d(&mut self.d, new_order, factor);
        self.n_equal_steps = 0;
        self.lu = None;
        Ok(())
    }

    fn dense(&self, te: f64) -> Vec<f64> {
        let h = self.h_abs * self.direction;
        let order = self.order;
        let mut y = self.d[0].clone();
        let mut p = 1.0;
        for k in 0..order {
            let x = (te - (self.t - h * k as f64)) / (h * (1.0 + k as f64));
            p *= x;
            for i in 0..self.n { y[i] += self.d[k + 1][i] * p; }
        }
        y
    }
}

/// Integrate from `t0` to the last entry of `t_eval`, reporting the solution at
/// every `t_eval` point (which must be monotonic and start at/after `t0`).
pub fn solve_bdf<S: OdeSystem>(sys: &mut S, t0: f64, y0: &[f64], t_eval: &[f64], opts: &BdfOptions) -> OdeSolution {
    let t_bound = *t_eval.last().unwrap_or(&t0);
    let mut out_t = Vec::with_capacity(t_eval.len());
    let mut out_y = Vec::with_capacity(t_eval.len());
    let mut s = Bdf::new(sys, t0, y0, t_bound, opts);
    let mut idx = 0;
    // points equal to t0
    while idx < t_eval.len() && t_eval[idx] == t0 { out_t.push(t0); out_y.push(y0.to_vec()); idx += 1; }
    let mut success = true;
    let mut message = String::from("The solver successfully reached the end of the integration interval.");
    loop {
        if s.n == 0 || s.t == s.t_bound { break; }
        let t_prev = s.t;
        if let Err(m) = s.step_impl() { success = false; message = m; break; }
        s.stats.nsteps += 1;
        s.t_old = t_prev;
        while idx < t_eval.len() && s.direction * (t_eval[idx] - s.t) <= 0.0 {
            let te = t_eval[idx];
            out_t.push(te);
            out_y.push(if te == s.t { s.y.clone() } else { s.dense(te) });
            idx += 1;
        }
        if s.direction * (s.t - s.t_bound) >= 0.0 { break; }
        if s.stats.nsteps >= opts.max_steps { success = false; message = "maximum number of steps exceeded".into(); break; }
    }
    let _ = s.t_old;
    OdeSolution { t: out_t, y: out_y, stats: s.stats.clone(), success, message }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Robertson;
    impl OdeSystem for Robertson {
        fn dim(&self) -> usize { 3 }
        fn rhs(&mut self, _t: f64, y: &[f64], f: &mut [f64]) {
            f[0] = -0.04 * y[0] + 1e4 * y[1] * y[2];
            f[1] = 0.04 * y[0] - 1e4 * y[1] * y[2] - 3e7 * y[1] * y[1];
            f[2] = 3e7 * y[1] * y[1];
        }
        fn jac(&mut self, _t: f64, y: &[f64], j: &mut [f64]) -> bool {
            j.copy_from_slice(&[-0.04, 1e4 * y[2], 1e4 * y[1],
                                0.04, -1e4 * y[2] - 6e7 * y[1], -1e4 * y[1],
                                0.0, 6e7 * y[1], 0.0]);
            true
        }
    }

    struct Decay;
    impl OdeSystem for Decay {
        fn dim(&self) -> usize { 1 }
        fn rhs(&mut self, _t: f64, y: &[f64], f: &mut [f64]) { f[0] = -2.0 * y[0]; }
    }

    #[test]
    fn exponential_decay() {
        let opts = BdfOptions { rtol: 1e-10, atol: vec![1e-14], ..Default::default() };
        let sol = solve_bdf(&mut Decay, 0.0, &[1.0], &[0.5, 1.0, 2.0], &opts);
        assert!(sol.success);
        for (t, y) in sol.t.iter().zip(&sol.y) { assert!((y[0] - (-2.0 * t).exp()).abs() < 1e-8, "{t} {}", y[0]); }
    }

    #[test]
    fn robertson_reference() {
        // Reference values (Hairer & Wanner test set) at t = 40.
        let opts = BdfOptions { rtol: 1e-8, atol: vec![1e-12], ..Default::default() };
        let sol = solve_bdf(&mut Robertson, 0.0, &[1.0, 0.0, 0.0], &[40.0], &opts);
        assert!(sol.success, "{}", sol.message);
        let y = &sol.y[0];
        assert!((y[0] - 0.715_827_068_9).abs() < 1e-6, "{y:?}");
        assert!((y[1] - 9.185_534_765e-6).abs() < 1e-9, "{y:?}");
        assert!((y.iter().sum::<f64>() - 1.0).abs() < 1e-10);
    }
}
