//! Adiabatic, constant-pressure, closed ideal-gas reactor (Cantera's
//! `IdealGasConstPressureReactor`): state (T, Y₁…Yₙ),
//! dYₖ/dt = ω̇ₖ Wₖ / ρ,  dT/dt = −Σ hₖ ω̇ₖ / (ρ c_p).
#![allow(non_snake_case)]

use crate::mech::Mechanism;
use crate::GAS_CONSTANT;
use tk_core::ode::{solve_bdf, BdfOptions, OdeSolution, OdeSystem};

pub struct ConstPReactor<'a> {
    pub mech: &'a Mechanism,
    pub P: f64,
}

impl ConstPReactor<'_> {
    pub fn derivatives(&self, y: &[f64], dy: &mut [f64]) {
        let m = self.mech;
        let T = y[0];
        let Y = &y[1..];
        let ts = m.t_state(T);
        let (rho, c) = m.concentrations(T, self.P, Y);
        let r = m.rates(&ts, &c);
        let mut cp_mass = 0.0;
        let mut hdot = 0.0;
        for k in 0..m.n {
            cp_mass += Y[k] * ts.cp_R[k] / m.mw[k];
            hdot += ts.h_RT[k] * r.wdot[k];
            dy[1 + k] = r.wdot[k] * m.mw[k] / rho;
        }
        cp_mass *= GAS_CONSTANT;
        hdot *= GAS_CONSTANT * T;
        dy[0] = -hdot / (rho * cp_mass);
    }
}

impl OdeSystem for ConstPReactor<'_> {
    fn dim(&self) -> usize { self.mech.n + 1 }
    fn rhs(&mut self, _t: f64, y: &[f64], f: &mut [f64]) { self.derivatives(y, f) }
    /// Jacobian: the composition block is analytic (mass-action terms, [M]
    /// and falloff dependence, density through the mean molar mass); the
    /// temperature row uses the dominant −Σhₖ∂ω̇ₖ/∂Yᵢ/(ρc_p) term and the
    /// temperature column is a one-sided finite difference. It only steers the
    /// Newton iterations; accuracy is set by the BDF error control.
    fn jac(&mut self, _t: f64, y: &[f64], jac: &mut [f64]) -> bool {
        let m = self.mech;
        let n = m.n;
        let nn = n + 1;
        let T = y[0];
        let Y = &y[1..];
        let ts = m.t_state(T);
        let (rho, c) = m.concentrations(T, self.P, Y);
        let (wdot, jc) = m.wdot_and_jac_conc(&ts, &c);
        let sum_y_w: f64 = Y.iter().zip(&m.mw).map(|(y, w)| y / w).sum();
        let wbar = 1.0 / sum_y_w;
        let mut cp_mass = 0.0;
        for k in 0..n { cp_mass += Y[k] * ts.cp_R[k] / m.mw[k]; }
        cp_mass *= GAS_CONSTANT;
        // s_k = Σ_j Jc[k][j] C_j − ω̇_k
        let s: Vec<f64> = (0..n).map(|k| (0..n).map(|j| jc[k * n + j] * c[j]).sum::<f64>() - wdot[k]).collect();
        let mut dwdy = vec![0.0; n * n]; // ∂ω̇_k/∂Y_i (concentration part)
        for k in 0..n {
            for i in 0..n {
                let d = jc[k * n + i] * rho / m.mw[i];
                dwdy[k * n + i] = d;
                jac[(1 + k) * nn + 1 + i] = m.mw[k] / rho * d - m.mw[k] * wbar / m.mw[i] * s[k] / rho;
            }
        }
        for i in 0..n {
            let mut t = 0.0;
            for k in 0..n { t += ts.h_RT[k] * dwdy[k * n + i]; }
            jac[1 + i] = -GAS_CONSTANT * T * t / (rho * cp_mass);
        }
        // temperature column by finite difference
        let mut f0 = vec![0.0; nn];
        let mut f1 = vec![0.0; nn];
        self.derivatives(y, &mut f0);
        let h = 1e-7 * T.abs().max(1.0);
        let mut yp = y.to_vec();
        yp[0] += h;
        self.derivatives(&yp, &mut f1);
        for r in 0..nn { jac[r * nn] = (f1[r] - f0[r]) / h; }
        true
    }
}

/// Integrate from t = t_eval[0] (initial state T0, Y0) through `t_eval`.
pub fn integrate_const_p(mech: &Mechanism, T0: f64, P: f64, Y0: &[f64], t_eval: &[f64], rtol: f64, atol: f64) -> OdeSolution {
    let mut y0 = Vec::with_capacity(mech.n + 1);
    y0.push(T0);
    y0.extend_from_slice(Y0);
    let mut sys = ConstPReactor { mech, P };
    let opts = BdfOptions { rtol, atol: vec![atol], ..Default::default() };
    solve_bdf(&mut sys, t_eval[0], &y0, t_eval, &opts)
}
