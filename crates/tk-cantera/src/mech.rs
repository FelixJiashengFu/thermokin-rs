//! Mechanism data structures, thermodynamics and rates of progress.
#![allow(non_snake_case)]

use crate::{GAS_CONSTANT, SMALL_NUMBER};

#[derive(Clone, Copy, Debug)]
pub struct Arrhenius { pub A: f64, pub b: f64, /// Ea / R, K
    pub Ea_R: f64 }

impl Arrhenius {
    #[inline(always)]
    pub fn eval(&self, logT: f64, recipT: f64) -> f64 { self.A * (self.b * logT - self.Ea_R * recipT).exp() }
}

#[derive(Clone, Debug)]
pub struct ThirdBody {
    pub default: f64,
    /// (species, efficiency − default)
    pub excess: Vec<(usize, f64)>,
    /// whether [M] multiplies the rate (true for three-body reactions)
    pub mass_action: bool,
}

impl ThirdBody {
    #[inline]
    pub fn conc(&self, ctot: f64, c: &[f64]) -> f64 {
        let mut m = self.default * ctot;
        for &(k, e) in &self.excess { m += e * c[k]; }
        m
    }
}

#[derive(Clone, Debug)]
pub enum Falloff {
    Lindemann,
    /// a, 1/T3, 1/T1, T2 (0 if absent)
    Troe { a: f64, rt3: f64, rt1: f64, t2: Option<f64> },
}

impl Falloff {
    pub fn troe(c: &[f64]) -> Falloff {
        let inv = |v: f64| if v.abs() < SMALL_NUMBER { f64::INFINITY } else { 1.0 / v };
        Falloff::Troe { a: c[0], rt3: inv(c[1]), rt1: inv(c[2]), t2: if c.len() > 3 && c[3].is_finite() { Some(c[3]) } else { None } }
    }
    /// log10(Fcent) for Troe; unused for Lindemann.
    #[inline]
    fn log_fcent(&self, T: f64, recipT: f64) -> f64 {
        match self {
            Falloff::Lindemann => 0.0,
            Falloff::Troe { a, rt3, rt1, t2 } => {
                let mut fc = (1.0 - a) * (-T * rt3).exp() + a * (-T * rt1).exp();
                if let Some(t2) = t2 { fc += (-t2 * recipT).exp(); }
                fc.max(SMALL_NUMBER).log10()
            }
        }
    }
    #[inline]
    fn f(&self, pr: f64, log_fcent: f64) -> f64 {
        match self {
            Falloff::Lindemann => 1.0,
            Falloff::Troe { .. } => {
                let lpr = pr.max(SMALL_NUMBER).log10();
                let cc = -0.4 - 0.67 * log_fcent;
                let nn = 0.75 - 1.27 * log_fcent;
                let f1 = (lpr + cc) / (nn - 0.14 * (lpr + cc));
                10f64.powf(log_fcent / (1.0 + f1 * f1))
            }
        }
    }
}

#[derive(Clone, Debug)]
pub enum RateType {
    Elementary(Arrhenius),
    ThreeBody(Arrhenius, ThirdBody),
    Falloff { high: Arrhenius, low: Arrhenius, tb: ThirdBody, kind: Falloff },
}

#[derive(Clone, Debug)]
pub struct Reaction {
    pub reac: Vec<(usize, f64)>,
    pub prod: Vec<(usize, f64)>,
    /// forward rate-law orders (defaults to the reactant stoichiometry)
    pub orders: Vec<(usize, f64)>,
    pub reversible: bool,
    pub rate: RateType,
}

#[derive(Clone, Debug)]
pub struct Mechanism {
    pub n: usize,
    pub mw: Vec<f64>,
    /// NASA7 per species: [Tmid, high a0..a6, low a0..a6] (Cantera NasaPoly2 order)
    pub nasa: Vec<[f64; 15]>,
    pub rxns: Vec<Reaction>,
    pub p_ref: f64,
    /// Δν (products − reactants) per reaction
    dn: Vec<f64>,
}

/// Per-temperature quantities.
pub struct TState {
    pub T: f64,
    pub cp_R: Vec<f64>,
    pub h_RT: Vec<f64>,
    pub s_R: Vec<f64>,
}

/// Everything Cantera reports about rates at one state.
pub struct Rates {
    pub kf: Vec<f64>,
    pub kr: Vec<f64>,
    pub ropf: Vec<f64>,
    pub ropr: Vec<f64>,
    pub wdot: Vec<f64>,
}

#[inline(always)]
fn pow_(c: f64, nu: f64) -> f64 {
    if nu == 1.0 { c } else if nu == 2.0 { c * c } else if nu == nu.trunc() && nu.abs() < 16.0 { c.powi(nu as i32) } else { c.powf(nu) }
}

impl Mechanism {
    pub fn new(mw: Vec<f64>, nasa: Vec<[f64; 15]>, rxns: Vec<Reaction>, p_ref: f64) -> Result<Self, String> {
        let n = mw.len();
        if nasa.len() != n { return Err("one NASA7 polynomial per species".into()); }
        for r in &rxns {
            for &(k, _) in r.reac.iter().chain(&r.prod).chain(&r.orders) { if k >= n { return Err("species index out of range".into()); } }
        }
        let dn = rxns.iter().map(|r| r.prod.iter().map(|p| p.1).sum::<f64>() - r.reac.iter().map(|p| p.1).sum::<f64>()).collect();
        Ok(Mechanism { n, mw, nasa, rxns, p_ref, dn })
    }

    pub fn t_state(&self, T: f64) -> TState {
        let n = self.n;
        let (mut cp, mut h, mut s) = (vec![0.0; n], vec![0.0; n], vec![0.0; n]);
        let (T2, T3, T4, lnT, rT) = (T * T, T * T * T, T * T * T * T, T.ln(), 1.0 / T);
        for k in 0..n {
            let c = &self.nasa[k];
            let a = if T <= c[0] { &c[8..15] } else { &c[1..8] };
            cp[k] = a[0] + a[1] * T + a[2] * T2 + a[3] * T3 + a[4] * T4;
            h[k] = a[0] + a[1] * T / 2.0 + a[2] * T2 / 3.0 + a[3] * T3 / 4.0 + a[4] * T4 / 5.0 + a[5] * rT;
            s[k] = a[0] * lnT + a[1] * T + a[2] * T2 / 2.0 + a[3] * T3 / 3.0 + a[4] * T4 / 4.0 + a[6];
        }
        TState { T, cp_R: cp, h_RT: h, s_R: s }
    }

    /// Equilibrium constants in concentration units (Cantera's `equilibrium_constants`).
    pub fn kc(&self, ts: &TState) -> Vec<f64> {
        let ln_pr = (self.p_ref / (GAS_CONSTANT * ts.T)).ln();
        self.rxns.iter().zip(&self.dn).map(|(r, dn)| {
            let mut dg = 0.0; // ΔG°/RT
            for &(k, v) in &r.prod { dg += v * (ts.h_RT[k] - ts.s_R[k]); }
            for &(k, v) in &r.reac { dg -= v * (ts.h_RT[k] - ts.s_R[k]); }
            (-dg + dn * ln_pr).exp()
        }).collect()
    }

    /// Rates at temperature `T` and molar concentrations `c` (kmol/m³).
    pub fn rates(&self, ts: &TState, c: &[f64]) -> Rates {
        let m = self.rxns.len();
        let T = ts.T;
        let (logT, recipT) = (T.ln(), 1.0 / T);
        let ctot: f64 = c.iter().sum();
        let ln_pr = (self.p_ref / (GAS_CONSTANT * T)).ln();
        let mut kf = vec![0.0; m];
        let mut kr = vec![0.0; m];
        let mut ropf = vec![0.0; m];
        let mut ropr = vec![0.0; m];
        let mut wdot = vec![0.0; self.n];
        for (i, r) in self.rxns.iter().enumerate() {
            // Like Cantera ≥ 3.0, reported rate constants of three-body reactions
            // exclude [M]; it multiplies the rates of progress instead.
            let mut m3 = 1.0;
            let k = match &r.rate {
                RateType::Elementary(a) => a.eval(logT, recipT),
                RateType::ThreeBody(a, tb) => {
                    if tb.mass_action { m3 = tb.conc(ctot, c); }
                    a.eval(logT, recipT)
                }
                RateType::Falloff { high, low, tb, kind } => {
                    let kinf = high.eval(logT, recipT);
                    let k0 = low.eval(logT, recipT);
                    let pr = tb.conc(ctot, c) * k0 / (kinf + SMALL_NUMBER);
                    let lfc = kind.log_fcent(T, recipT);
                    kinf * pr / (1.0 + pr) * kind.f(pr, lfc)
                }
            };
            kf[i] = k;
            let mut qf = k * m3;
            for &(s, o) in &r.orders { qf *= pow_(c[s], o); }
            let mut qr = 0.0;
            if r.reversible {
                let mut dg = 0.0;
                for &(s, v) in &r.prod { dg += v * (ts.h_RT[s] - ts.s_R[s]); }
                for &(s, v) in &r.reac { dg -= v * (ts.h_RT[s] - ts.s_R[s]); }
                let kc = (-dg + self.dn[i] * ln_pr).exp();
                kr[i] = k / kc;
                qr = kr[i] * m3;
                for &(s, v) in &r.prod { qr *= pow_(c[s], v); }
            }
            ropf[i] = qf;
            ropr[i] = qr;
            let q = qf - qr;
            for &(s, v) in &r.reac { wdot[s] -= v * q; }
            for &(s, v) in &r.prod { wdot[s] += v * q; }
        }
        Rates { kf, kr, ropf, ropr, wdot }
    }

    /// Net production rates and their Jacobian with respect to the molar
    /// concentrations at fixed T (row-major n×n, ∂ω̇ₖ/∂Cⱼ), including the
    /// dependence of three-body and falloff rates on [M].
    pub fn wdot_and_jac_conc(&self, ts: &TState, c: &[f64]) -> (Vec<f64>, Vec<f64>) {
        let n = self.n;
        let T = ts.T;
        let (logT, recipT) = (T.ln(), 1.0 / T);
        let ctot: f64 = c.iter().sum();
        let ln_pr = (self.p_ref / (GAS_CONSTANT * T)).ln();
        let mut wdot = vec![0.0; n];
        let mut jac = vec![0.0; n * n];
        let mut dq = vec![0.0; n];
        for (i, r) in self.rxns.iter().enumerate() {
            // k (without [M]), m3 multiplier, and d(k·m3)/d[M]
            let (k, m3, dk_dm, tb): (f64, f64, f64, Option<&ThirdBody>) = match &r.rate {
                RateType::Elementary(a) => (a.eval(logT, recipT), 1.0, 0.0, None),
                RateType::ThreeBody(a, tb) => {
                    let k = a.eval(logT, recipT);
                    if tb.mass_action { (k, tb.conc(ctot, c), k, Some(tb)) } else { (k, 1.0, 0.0, None) }
                }
                RateType::Falloff { high, low, tb, kind } => {
                    let kinf = high.eval(logT, recipT);
                    let k0 = low.eval(logT, recipT);
                    let cm = tb.conc(ctot, c);
                    let ratio = k0 / (kinf + SMALL_NUMBER);
                    let pr = cm * ratio;
                    let lfc = kind.log_fcent(T, recipT);
                    let g = |p: f64| p / (1.0 + p) * kind.f(p, lfc);
                    let k = kinf * g(pr);
                    let dg = match kind {
                        Falloff::Lindemann => 1.0 / ((1.0 + pr) * (1.0 + pr)),
                        _ => { let h = 1e-6 * pr.max(1e-12); (g(pr + h) - g((pr - h).max(0.0))) / (pr + h - (pr - h).max(0.0)) }
                    };
                    (k, 1.0, kinf * dg * ratio, Some(tb))
                }
            };
            let mut pf = 1.0;
            for &(s, o) in &r.orders { pf *= pow_(c[s], o); }
            let (mut inv_kc, mut pr_) = (0.0, 0.0);
            if r.reversible {
                let mut dg = 0.0;
                for &(s, v) in &r.prod { dg += v * (ts.h_RT[s] - ts.s_R[s]); }
                for &(s, v) in &r.reac { dg -= v * (ts.h_RT[s] - ts.s_R[s]); }
                inv_kc = 1.0 / (-dg + self.dn[i] * ln_pr).exp();
                pr_ = 1.0;
                for &(s, v) in &r.prod { pr_ *= pow_(c[s], v); }
            }
            let q = k * m3 * (pf - inv_kc * pr_);
            for &(s, v) in &r.reac { wdot[s] -= v * q; }
            for &(s, v) in &r.prod { wdot[s] += v * q; }
            // ∂q/∂C_j
            dq.iter_mut().for_each(|v| *v = 0.0);
            let km = k * m3;
            for (a, &(j, o)) in r.orders.iter().enumerate() {
                let mut d = km * o * if o == 1.0 { 1.0 } else { pow_(c[j], o - 1.0) };
                for (b, &(s, o2)) in r.orders.iter().enumerate() { if b != a { d *= pow_(c[s], o2); } }
                dq[j] += d;
            }
            if r.reversible {
                for (a, &(j, v)) in r.prod.iter().enumerate() {
                    let mut d = km * inv_kc * v * if v == 1.0 { 1.0 } else { pow_(c[j], v - 1.0) };
                    for (b, &(s, v2)) in r.prod.iter().enumerate() { if b != a { d *= pow_(c[s], v2); } }
                    dq[j] -= d;
                }
            }
            let dense_m = tb.map(|tb| (tb, dk_dm * (pf - inv_kc * pr_)));
            let net: Vec<(usize, f64)> = r.reac.iter().map(|&(s, v)| (s, -v)).chain(r.prod.iter().copied()).collect();
            for &(s, v) in &net {
                let row = &mut jac[s * n..(s + 1) * n];
                for j in 0..n { if dq[j] != 0.0 { row[j] += v * dq[j]; } }
                if let Some((tb, f)) = dense_m {
                    if f != 0.0 {
                        for j in 0..n { row[j] += v * f * tb.default; }
                        for &(j, e) in &tb.excess { row[j] += v * f * e; }
                    }
                }
            }
        }
        (wdot, jac)
    }

    /// Concentrations from (T, P, Y): Cₖ = ρ Yₖ / Wₖ with ρ = P W̄ / (R T).
    pub fn concentrations(&self, T: f64, P: f64, Y: &[f64]) -> (f64, Vec<f64>) {
        let sum_y_w: f64 = Y.iter().zip(&self.mw).map(|(y, w)| y / w).sum();
        let rho = P / (GAS_CONSTANT * T * sum_y_w);
        (rho, Y.iter().zip(&self.mw).map(|(y, w)| rho * y / w).collect())
    }

    /// Net production rates (kmol/m³/s) at (T, P, Y).
    pub fn net_production_rates(&self, T: f64, P: f64, Y: &[f64]) -> Vec<f64> {
        let ts = self.t_state(T);
        let (_, c) = self.concentrations(T, P, Y);
        self.rates(&ts, &c).wdot
    }
}
