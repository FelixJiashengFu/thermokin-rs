//! Mass-action kinetics: right-hand side, analytic Jacobian, integration.
#![allow(non_snake_case)]

use tk_core::ode::{solve_bdf, BdfOptions, OdeSolution, OdeSystem};

#[derive(Clone, Debug)]
pub struct MassAction {
    pub n: usize,
    pub m: usize,
    /// rate-law orders per reaction: (species, order)
    pub orders: Vec<Vec<(usize, f64)>>,
    /// net stoichiometry per reaction (products − reactants − inactive reactants)
    pub net: Vec<Vec<(usize, f64)>>,
    pub k: Vec<f64>,
}

#[inline(always)]
fn pow_(c: f64, nu: f64) -> f64 {
    if nu == 1.0 { c } else if nu == 2.0 { c * c } else if nu == nu.trunc() && nu.abs() < 32.0 { c.powi(nu as i32) } else { c.powf(nu) }
}

impl MassAction {
    /// `reac`, `inact`, `prod` are row-major (m reactions × n species).
    pub fn new(n: usize, reac: &[f64], inact: &[f64], prod: &[f64], k: Vec<f64>) -> Result<Self, String> {
        let m = k.len();
        for (name, a) in [("reac", reac), ("inact", inact), ("prod", prod)] {
            if a.len() != m * n { return Err(format!("{name} must be ({m}, {n})")); }
        }
        let mut orders = Vec::with_capacity(m);
        let mut net = Vec::with_capacity(m);
        for r in 0..m {
            let row = |a: &[f64], i: usize| a[r * n + i];
            orders.push((0..n).filter(|&i| row(reac, i) != 0.0).map(|i| (i, row(reac, i))).collect());
            net.push((0..n).map(|i| (i, row(prod, i) - row(reac, i) - row(inact, i))).filter(|&(_, v)| v != 0.0).collect());
        }
        Ok(MassAction { n, m, orders, net, k })
    }

    #[inline]
    pub fn rates(&self, k: &[f64], c: &[f64], out: &mut [f64]) {
        for r in 0..self.m {
            let mut v = k[r];
            for &(i, nu) in &self.orders[r] { v *= pow_(c[i], nu); }
            out[r] = v;
        }
    }

    #[inline]
    pub fn rhs(&self, k: &[f64], c: &[f64], out: &mut [f64]) {
        out.iter_mut().for_each(|v| *v = 0.0);
        for r in 0..self.m {
            let mut v = k[r];
            for &(i, nu) in &self.orders[r] { v *= pow_(c[i], nu); }
            for &(i, s) in &self.net[r] { out[i] += s * v; }
        }
    }

    /// Dense Jacobian ∂(dcᵢ/dt)/∂cⱼ, row-major.
    pub fn jac(&self, k: &[f64], c: &[f64], out: &mut [f64]) {
        let n = self.n;
        out.iter_mut().for_each(|v| *v = 0.0);
        for r in 0..self.m {
            let ord = &self.orders[r];
            for (a, &(j, nu_j)) in ord.iter().enumerate() {
                // ∂r/∂c_j = k ν_j c_j^(ν_j−1) Π_{i≠j} c_i^ν_i
                let mut d = k[r] * nu_j * if nu_j == 1.0 { 1.0 } else { pow_(c[j], nu_j - 1.0) };
                for (b, &(i, nu)) in ord.iter().enumerate() { if b != a { d *= pow_(c[i], nu); } }
                if d != 0.0 {
                    for &(i, s) in &self.net[r] { out[i * n + j] += s * d; }
                }
            }
        }
    }

    pub fn integrate(&self, k: Option<&[f64]>, t: &[f64], c0: &[f64], rtol: f64, atol: &[f64], first_step: Option<f64>) -> OdeSolution {
        let k = k.unwrap_or(&self.k);
        let mut sys = Sys { ma: self, k };
        let opts = BdfOptions { rtol, atol: atol.to_vec(), first_step, ..Default::default() };
        solve_bdf(&mut sys, t[0], c0, t, &opts)
    }
}

struct Sys<'a> { ma: &'a MassAction, k: &'a [f64] }
impl OdeSystem for Sys<'_> {
    fn dim(&self) -> usize { self.ma.n }
    fn rhs(&mut self, _t: f64, y: &[f64], f: &mut [f64]) { self.ma.rhs(self.k, y, f) }
    fn jac(&mut self, _t: f64, y: &[f64], j: &mut [f64]) -> bool { self.ma.jac(self.k, y, j); true }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn jacobian_matches_finite_differences() {
        // 2A -> B (k=3), A + B -> C (k=0.5), C -> A (k=0.1; inactive B consumed)
        let n = 3;
        let reac = [2., 0., 0., 1., 1., 0., 0., 0., 1.];
        let inact = [0., 0., 0., 0., 0., 0., 0., 1., 0.];
        let prod = [0., 1., 0., 0., 0., 1., 1., 0., 0.];
        let ma = MassAction::new(n, &reac, &inact, &prod, vec![3.0, 0.5, 0.1]).unwrap();
        let c = [0.7, 0.2, 0.05];
        let mut j = vec![0.0; 9];
        ma.jac(&ma.k, &c, &mut j);
        for col in 0..n {
            let h = 1e-6;
            let (mut cp, mut cm) = (c, c);
            cp[col] += h; cm[col] -= h;
            let (mut fp, mut fm) = ([0.0; 3], [0.0; 3]);
            ma.rhs(&ma.k, &cp, &mut fp); ma.rhs(&ma.k, &cm, &mut fm);
            for row in 0..n { assert!((j[row * n + col] - (fp[row] - fm[row]) / (2.0 * h)).abs() < 1e-7); }
        }
    }
}
