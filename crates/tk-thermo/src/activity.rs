//! Activity-coefficient models ported from `thermo.nrtl`, `thermo.wilson`,
//! `thermo.uniquac` and `thermo.unifac`, with the same temperature
//! dependences of the interaction parameters:
//!
//! * NRTL: τᵢⱼ = A + B/T + E ln T + F T + G/T² + H T², αᵢⱼ = c + d T,
//!   Gᵢⱼ = exp(−αᵢⱼ τᵢⱼ)
//! * Wilson and UNIQUAC: Λᵢⱼ (τᵢⱼ) = exp(A + B/T + C ln T + D T + E/T² + F T²)
//! * UNIFAC: ψₘₙ = exp(−a/T − b − c T) for versions 0–3, and the Lyngby /
//!   NIST-KT form exp(−(a + b(T−T₀) + c(T ln(T₀/T) + T − T₀))/T) for 4–5.
//!
//! Every model implements [`GammaModel`]: the temperature-dependent part is
//! computed once into a `TDep` value that can be reused for many
//! compositions at the same temperature.
#![allow(non_snake_case)]

use tk_core::R;

pub trait GammaModel: Sync {
    type TDep: Send + Sync;
    fn n(&self) -> usize;
    fn t_dep(&self, T: f64) -> Self::TDep;
    /// ln γᵢ at composition `xs` (mole fractions summing to 1).
    fn lngammas(&self, td: &Self::TDep, xs: &[f64], out: &mut [f64]);
    /// Excess Gibbs energy, J/mol: Gᴱ = RT Σ xᵢ ln γᵢ.
    fn GE(&self, T: f64, td: &Self::TDep, xs: &[f64]) -> f64 {
        let mut lg = vec![0.0; self.n()];
        self.lngammas(td, xs, &mut lg);
        R * T * xs.iter().zip(&lg).map(|(x, l)| if *x > 0.0 { x * l } else { 0.0 }).sum::<f64>()
    }
}

#[inline]
fn interaction_exp(T: f64, n: usize, c: [&[f64]; 6]) -> Vec<f64> {
    let (Tinv, logT, T2) = (1.0 / T, T.ln(), T * T);
    let T2inv = Tinv * Tinv;
    (0..n * n).map(|k| (c[0][k] + c[1][k] * Tinv + c[2][k] * logT + c[3][k] * T + c[4][k] * T2inv + c[5][k] * T2).exp()).collect()
}

fn check(n: usize, mats: &[&[f64]]) -> Result<(), String> {
    for m in mats {
        if m.len() != n * n { return Err(format!("interaction matrices must be {n}x{n}")); }
    }
    Ok(())
}

// ------------------------------------------------------------------ NRTL
#[derive(Clone, Debug)]
pub struct Nrtl {
    pub n: usize,
    /// tau_as, tau_bs, tau_es, tau_fs, tau_gs, tau_hs (row-major N×N each)
    pub tau: [Vec<f64>; 6],
    /// alpha_cs, alpha_ds
    pub alpha: [Vec<f64>; 2],
}

pub struct NrtlT { taus: Vec<f64>, Gs: Vec<f64> }

impl Nrtl {
    pub fn new(n: usize, tau: [Vec<f64>; 6], alpha: [Vec<f64>; 2]) -> Result<Self, String> {
        check(n, &[&tau[0], &tau[1], &tau[2], &tau[3], &tau[4], &tau[5], &alpha[0], &alpha[1]])?;
        Ok(Nrtl { n, tau, alpha })
    }
}

impl GammaModel for Nrtl {
    type TDep = NrtlT;
    fn n(&self) -> usize { self.n }
    fn t_dep(&self, T: f64) -> NrtlT {
        let n = self.n;
        let (Tinv, logT, T2) = (1.0 / T, T.ln(), T * T);
        let T2inv = Tinv * Tinv;
        let t = &self.tau;
        let taus: Vec<f64> = (0..n * n).map(|k| t[0][k] + t[1][k] * Tinv + t[2][k] * logT + t[3][k] * T + t[4][k] * T2inv + t[5][k] * T2).collect();
        let Gs = (0..n * n).map(|k| (-(self.alpha[0][k] + self.alpha[1][k] * T) * taus[k]).exp()).collect();
        NrtlT { taus, Gs }
    }
    fn lngammas(&self, td: &NrtlT, xs: &[f64], out: &mut [f64]) {
        let n = self.n;
        let (G, tau) = (&td.Gs, &td.taus);
        // S_j = Σ_k x_k G_kj ; C_j = Σ_k x_k G_kj τ_kj
        let mut s_inv = vec![0.0; n];
        let mut c_s = vec![0.0; n];
        for j in 0..n {
            let (mut s, mut c) = (0.0, 0.0);
            for k in 0..n {
                let g = G[k * n + j];
                s += xs[k] * g;
                c += xs[k] * g * tau[k * n + j];
            }
            s_inv[j] = 1.0 / s;
            c_s[j] = c * s_inv[j];
        }
        for i in 0..n {
            let mut tot = c_s[i];
            for j in 0..n {
                tot += xs[j] * s_inv[j] * G[i * n + j] * (tau[i * n + j] - c_s[j]);
            }
            out[i] = tot;
        }
    }
    fn GE(&self, T: f64, td: &NrtlT, xs: &[f64]) -> f64 {
        let n = self.n;
        let mut tot = 0.0;
        for i in 0..n {
            let (mut s, mut c) = (0.0, 0.0);
            for j in 0..n {
                let g = td.Gs[j * n + i];
                s += xs[j] * g;
                c += xs[j] * g * td.taus[j * n + i];
            }
            tot += xs[i] * c / s;
        }
        R * T * tot
    }
}

// ---------------------------------------------------------------- Wilson
#[derive(Clone, Debug)]
pub struct Wilson {
    pub n: usize,
    /// lambda_as .. lambda_fs
    pub lam: [Vec<f64>; 6],
}

impl Wilson {
    pub fn new(n: usize, lam: [Vec<f64>; 6]) -> Result<Self, String> {
        check(n, &[&lam[0], &lam[1], &lam[2], &lam[3], &lam[4], &lam[5]])?;
        Ok(Wilson { n, lam })
    }
}

impl GammaModel for Wilson {
    type TDep = Vec<f64>;
    fn n(&self) -> usize { self.n }
    fn t_dep(&self, T: f64) -> Vec<f64> {
        let l = &self.lam;
        interaction_exp(T, self.n, [&l[0], &l[1], &l[2], &l[3], &l[4], &l[5]])
    }
    fn lngammas(&self, lam: &Vec<f64>, xs: &[f64], out: &mut [f64]) {
        let n = self.n;
        // S_i = Σ_j x_j Λ_ij
        let s: Vec<f64> = (0..n).map(|i| (0..n).map(|j| xs[j] * lam[i * n + j]).sum()).collect();
        for i in 0..n {
            let mut t = 0.0;
            for j in 0..n { t += xs[j] * lam[j * n + i] / s[j]; }
            out[i] = 1.0 - s[i].ln() - t;
        }
    }
    fn GE(&self, T: f64, lam: &Vec<f64>, xs: &[f64]) -> f64 {
        let n = self.n;
        let mut tot = 0.0;
        for i in 0..n {
            let s: f64 = (0..n).map(|j| xs[j] * lam[i * n + j]).sum();
            if xs[i] > 0.0 { tot += xs[i] * s.ln(); }
        }
        -R * T * tot
    }
}

// --------------------------------------------------------------- UNIQUAC
#[derive(Clone, Debug)]
pub struct Uniquac {
    pub n: usize,
    pub rs: Vec<f64>,
    pub qs: Vec<f64>,
    /// tau_as .. tau_fs
    pub tau: [Vec<f64>; 6],
}

impl Uniquac {
    pub fn new(rs: Vec<f64>, qs: Vec<f64>, tau: [Vec<f64>; 6]) -> Result<Self, String> {
        let n = rs.len();
        if qs.len() != n { return Err("rs and qs must have the same length".into()); }
        check(n, &[&tau[0], &tau[1], &tau[2], &tau[3], &tau[4], &tau[5]])?;
        Ok(Uniquac { n, rs, qs, tau })
    }
}

impl GammaModel for Uniquac {
    type TDep = Vec<f64>;
    fn n(&self) -> usize { self.n }
    fn t_dep(&self, T: f64) -> Vec<f64> {
        let t = &self.tau;
        interaction_exp(T, self.n, [&t[0], &t[1], &t[2], &t[3], &t[4], &t[5]])
    }
    fn lngammas(&self, tau: &Vec<f64>, xs: &[f64], out: &mut [f64]) {
        let n = self.n;
        let (rs, qs) = (&self.rs, &self.qs);
        let rx: f64 = (0..n).map(|i| rs[i] * xs[i]).sum();
        let qx: f64 = (0..n).map(|i| qs[i] * xs[i]).sum();
        let thetas: Vec<f64> = (0..n).map(|i| qs[i] * xs[i] / qx).collect();
        let ls: Vec<f64> = (0..n).map(|i| 5.0 * (rs[i] - qs[i]) - (rs[i] - 1.0)).collect();
        let xl: f64 = (0..n).map(|i| xs[i] * ls[i]).sum();
        // S_i = Σ_j θ_j τ_ji
        let s: Vec<f64> = (0..n).map(|i| (0..n).map(|j| thetas[j] * tau[j * n + i]).sum()).collect();
        for i in 0..n {
            let phi_x = rs[i] / rx; // φ_i / x_i
            let theta_phi = (qs[i] / qx) / phi_x; // θ_i / φ_i
            let mut t = 0.0;
            for j in 0..n { t += thetas[j] * tau[i * n + j] / s[j]; }
            out[i] = phi_x.ln() + 5.0 * qs[i] * theta_phi.ln() + ls[i] - phi_x * xl - qs[i] * s[i].ln() + qs[i] - qs[i] * t;
        }
    }
}

// ---------------------------------------------------------------- UNIFAC
#[derive(Clone, Debug)]
pub struct Unifac {
    pub n: usize,
    pub n_groups: usize,
    pub version: u8,
    pub rs: Vec<f64>,
    pub qs: Vec<f64>,
    pub Qs: Vec<f64>,
    /// vs[k*N + i]: count of subgroup k in component i
    pub vs: Vec<f64>,
    pub psi_a: Vec<f64>,
    pub psi_b: Vec<f64>,
    pub psi_c: Vec<f64>,
    rs_mod: Vec<f64>,
}

pub struct UnifacT {
    psis: Vec<f64>,
    /// lnΓₖ⁽ⁱ⁾ (pure component i), stored [i*G + k]
    ln_gamma_pure: Vec<f64>,
}

impl Unifac {
    #[allow(clippy::too_many_arguments)]
    pub fn new(rs: Vec<f64>, qs: Vec<f64>, Qs: Vec<f64>, vs: Vec<f64>, psi_a: Vec<f64>, psi_b: Vec<f64>, psi_c: Vec<f64>, version: u8) -> Result<Self, String> {
        let n = rs.len();
        let g = Qs.len();
        if qs.len() != n { return Err("rs and qs must have the same length".into()); }
        if vs.len() != g * n { return Err(format!("vs must be ({g} groups) x ({n} components)")); }
        for m in [&psi_a, &psi_b, &psi_c] {
            if m.len() != g * g { return Err(format!("psi_a/psi_b/psi_c must be {g}x{g}")); }
        }
        if version > 5 { return Err("version must be 0..=5".into()); }
        let power = match version { 1 => 0.75, 4 => 2.0 / 3.0, _ => 1.0 };
        let rs_mod = rs.iter().map(|r| if power == 1.0 { *r } else { r.powf(power) }).collect();
        Ok(Unifac { n, n_groups: g, version, rs, qs, Qs, vs, psi_a, psi_b, psi_c, rs_mod })
    }

    fn psis(&self, T: f64) -> Vec<f64> {
        let g2 = self.n_groups * self.n_groups;
        let mT_inv = -1.0 / T;
        if self.version == 4 || self.version == 5 {
            const T0: f64 = 298.15;
            let TmT0 = T - T0;
            let B = T * (T0 / T).ln() + T - T0;
            (0..g2).map(|k| (mT_inv * (self.psi_a[k] + self.psi_b[k] * TmT0 + self.psi_c[k] * B)).exp()).collect()
        } else {
            (0..g2).map(|k| (self.psi_a[k] * mT_inv - self.psi_b[k] - self.psi_c[k] * T).exp()).collect()
        }
    }

    /// lnΓₖ for group mole fractions `X` (normalised).
    fn ln_gamma_groups(&self, psis: &[f64], X: &[f64], out: &mut [f64], thetas: &mut [f64], s: &mut [f64]) {
        let g = self.n_groups;
        let qx: f64 = (0..g).map(|k| self.Qs[k] * X[k]).sum();
        for k in 0..g { thetas[k] = self.Qs[k] * X[k] / qx; }
        // S_k = Σ_m Θ_m ψ_mk
        for k in 0..g {
            let mut t = 0.0;
            for m in 0..g { t += thetas[m] * psis[m * g + k]; }
            s[k] = t;
        }
        for k in 0..g {
            let mut last = 1.0;
            for m in 0..g { last -= thetas[m] / s[m] * psis[k * g + m]; }
            out[k] = self.Qs[k] * (last - s[k].ln());
        }
    }
}

impl GammaModel for Unifac {
    type TDep = UnifacT;
    fn n(&self) -> usize { self.n }
    fn t_dep(&self, T: f64) -> UnifacT {
        let (n, g) = (self.n, self.n_groups);
        let psis = self.psis(T);
        let mut ln_gamma_pure = vec![0.0; n * g];
        let mut X = vec![0.0; g];
        let mut th = vec![0.0; g];
        let mut s = vec![0.0; g];
        let mut out = vec![0.0; g];
        for i in 0..n {
            let tot: f64 = (0..g).map(|k| self.vs[k * n + i]).sum();
            for k in 0..g { X[k] = self.vs[k * n + i] / tot; }
            self.ln_gamma_groups(&psis, &X, &mut out, &mut th, &mut s);
            ln_gamma_pure[i * g..(i + 1) * g].copy_from_slice(&out);
        }
        UnifacT { psis, ln_gamma_pure }
    }
    fn lngammas(&self, td: &UnifacT, xs: &[f64], out: &mut [f64]) {
        let (n, g) = (self.n, self.n_groups);
        // combinatorial part
        if self.version == 3 {
            out.iter_mut().for_each(|v| *v = 0.0);
        } else {
            let rx: f64 = (0..n).map(|i| self.rs[i] * xs[i]).sum();
            let qx: f64 = (0..n).map(|i| self.qs[i] * xs[i]).sum();
            let rmx: f64 = (0..n).map(|i| self.rs_mod[i] * xs[i]).sum();
            for i in 0..n {
                let Vi = self.rs[i] / rx;
                let Fi = self.qs[i] / qx;
                let Vm = self.rs_mod[i] / rmx;
                out[i] = if self.version == 4 {
                    Vm.ln() + 1.0 - Vm
                } else {
                    let vf = Vi / Fi;
                    1.0 - Vm + Vm.ln() - 5.0 * self.qs[i] * (1.0 - vf + vf.ln())
                };
            }
        }
        // residual part
        let mut X = vec![0.0; g];
        let mut tot = 0.0;
        for k in 0..g {
            let mut t = 0.0;
            for i in 0..n { t += self.vs[k * n + i] * xs[i]; }
            X[k] = t;
            tot += t;
        }
        for v in X.iter_mut() { *v /= tot; }
        let mut lnG = vec![0.0; g];
        let mut th = vec![0.0; g];
        let mut s = vec![0.0; g];
        self.ln_gamma_groups(&td.psis, &X, &mut lnG, &mut th, &mut s);
        for i in 0..n {
            let mut r = 0.0;
            for k in 0..g {
                let v = self.vs[k * n + i];
                if v != 0.0 { r += v * (lnG[k] - td.ln_gamma_pure[i * g + k]); }
            }
            out[i] += r;
        }
    }
}

/// Evaluate γ for many (T, x) rows. `Ts` has one entry per row (or one
/// entry for all rows); `xs` is row-major (rows × N). The temperature-
/// dependent state is reused while T stays the same between consecutive rows.
pub fn gammas_batch<M: GammaModel>(model: &M, Ts: &[f64], xs: &[f64], log: bool, parallel: bool) -> Vec<f64> {
    use rayon::prelude::*;
    let n = model.n();
    let rows = xs.len() / n;
    let mut out = vec![0.0; rows * n];
    let t_of = |r: usize| if Ts.len() == 1 { Ts[0] } else { Ts[r] };
    let work = |(chunk_idx, chunk): (usize, &mut [f64])| {
        const CH: usize = 64;
        let r0 = chunk_idx * CH;
        let mut cur_T = f64::NAN;
        let mut td: Option<M::TDep> = None;
        for (k, o) in chunk.chunks_mut(n).enumerate() {
            let r = r0 + k;
            let T = t_of(r);
            if td.is_none() || T != cur_T { td = Some(model.t_dep(T)); cur_T = T; }
            model.lngammas(td.as_ref().unwrap(), &xs[r * n..(r + 1) * n], o);
            if !log { o.iter_mut().for_each(|v| *v = v.exp()); }
        }
    };
    if parallel {
        out.par_chunks_mut(64 * n).enumerate().for_each(work);
    } else {
        out.chunks_mut(64 * n).enumerate().for_each(work);
    }
    out
}

/// Gᴱ for many rows (see [`gammas_batch`]).
pub fn ge_batch<M: GammaModel>(model: &M, Ts: &[f64], xs: &[f64], parallel: bool) -> Vec<f64> {
    use rayon::prelude::*;
    let n = model.n();
    let rows = xs.len() / n;
    let mut out = vec![0.0; rows];
    let t_of = |r: usize| if Ts.len() == 1 { Ts[0] } else { Ts[r] };
    let work = |(chunk_idx, chunk): (usize, &mut [f64])| {
        let r0 = chunk_idx * 64;
        let mut cur_T = f64::NAN;
        let mut td: Option<M::TDep> = None;
        for (k, o) in chunk.iter_mut().enumerate() {
            let r = r0 + k;
            let T = t_of(r);
            if td.is_none() || T != cur_T { td = Some(model.t_dep(T)); cur_T = T; }
            *o = model.GE(T, td.as_ref().unwrap(), &xs[r * n..(r + 1) * n]);
        }
    };
    if parallel { out.par_chunks_mut(64).enumerate().for_each(work); } else { out.chunks_mut(64).enumerate().for_each(work); }
    out
}
