//! Two-parameter cubic equations of state for mixtures, ported from
//! `thermo.eos_mix.PRMIX` (Peng–Robinson 1976) and `thermo.eos_mix.SRKMIX`
//! (Soave–Redlich–Kwong), with the van der Waals one-fluid mixing rules
//! `aα = ΣΣ zᵢzⱼ(1−kᵢⱼ)√(aαᵢ aαⱼ)`, `b = Σ zᵢbᵢ`.
//!
//! Both models are written in the generic form
//! `P = RT/(V−b) − aα/((V+σb)(V+εb))` with (σ, ε) = (1+√2, 1−√2) for PR
//! and (1, 0) for SRK; the constants (Ωa, Ωb and the Soave `m(ω)`
//! polynomials) are taken verbatim from `thermo` so results agree to
//! rounding.
#![allow(non_snake_case)]

use tk_core::R;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CubicKind {
    PR,
    SRK,
}

const SQRT2: f64 = std::f64::consts::SQRT_2;

impl CubicKind {
    pub fn parse(s: &str) -> Option<CubicKind> {
        match s.to_ascii_uppercase().as_str() {
            "PR" | "PRMIX" | "PENG-ROBINSON" => Some(CubicKind::PR),
            "SRK" | "SRKMIX" | "SOAVE-REDLICH-KWONG" => Some(CubicKind::SRK),
            _ => None,
        }
    }
    #[inline]
    fn sigma_eps(self) -> (f64, f64) {
        match self {
            CubicKind::PR => (1.0 + SQRT2, 1.0 - SQRT2),
            CubicKind::SRK => (1.0, 0.0),
        }
    }
}

/// Which volume root of the cubic to use.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Root {
    /// Smallest root with V > b (thermo's `V_l`; the only root if just one).
    Liquid,
    /// Largest root (thermo's `V_g`; the only root if just one).
    Gas,
    /// The root with the lower Gibbs energy (equal to `Liquid`/`Gas` when
    /// there is only one root).
    MinGibbs,
}

#[derive(Clone, Debug)]
pub struct CubicMix {
    pub kind: CubicKind,
    pub n: usize,
    pub tcs: Vec<f64>,
    pub pcs: Vec<f64>,
    pub omegas: Vec<f64>,
    /// Row-major N×N of (1 − kᵢⱼ).
    pub one_minus_kijs: Vec<f64>,
    pub ais: Vec<f64>,
    pub bs: Vec<f64>,
    /// Soave m (SRK) / κ (PR).
    pub ms: Vec<f64>,
    sigma: f64,
    eps: f64,
}

/// Temperature-dependent part of the mixture: aαᵢⱼ and d(aαᵢⱼ)/dT.
#[derive(Clone, Debug)]
pub struct TState {
    pub T: f64,
    pub a_alpha_ij: Vec<f64>,
    pub da_alpha_ij_dT: Vec<f64>,
}

/// One phase (one volume root) evaluated at (T, P, z).
#[derive(Clone, Debug)]
pub struct PhaseState {
    pub Z: f64,
    pub V: f64,
    pub lnphis: Vec<f64>,
    /// H − H_ig at (T, P), J/mol.
    pub H_dep: f64,
    /// S − S_ig at (T, P), J/mol/K.
    pub S_dep: f64,
    /// G − G_ig at (T, P), J/mol.
    pub G_dep: f64,
    /// Phase identification parameter (Venkatarathnam & Oellrich 2011).
    pub PIP: f64,
}

/// Mixture-level quantities at one composition.
#[derive(Clone, Debug)]
pub struct MixState {
    pub a_alpha: f64,
    pub da_alpha_dT: f64,
    pub b: f64,
    /// Σⱼ zⱼ aαᵢⱼ.
    pub sum_aij_zj: Vec<f64>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct EosError(pub String);
impl std::fmt::Display for EosError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result { f.write_str(&self.0) }
}
impl std::error::Error for EosError {}

impl CubicMix {
    pub fn new(kind: CubicKind, tcs: &[f64], pcs: &[f64], omegas: &[f64], kijs: Option<&[f64]>) -> Result<Self, EosError> {
        let n = tcs.len();
        if pcs.len() != n || omegas.len() != n {
            return Err(EosError("Tcs, Pcs and omegas must have the same length".into()));
        }
        let one_minus_kijs = match kijs {
            None => vec![1.0; n * n],
            Some(k) => {
                if k.len() != n * n { return Err(EosError(format!("kijs must be {n}x{n}"))); }
                k.iter().map(|v| 1.0 - v).collect()
            }
        };
        let (ais, bs, ms): (Vec<f64>, Vec<f64>, Vec<f64>) = match kind {
            CubicKind::PR => {
                // thermo.eos_mix.PRMIX constants (c1R2_c2R = c1 R / c2, c2R = c2 R)
                const C1R2_C2R: f64 = 48.86708958610236;
                const C2R: f64 = 0.6468325483129673;
                let bs: Vec<f64> = (0..n).map(|i| C2R * tcs[i] / pcs[i]).collect();
                let ais = (0..n).map(|i| C1R2_C2R * tcs[i] * bs[i]).collect();
                let ms = omegas.iter().map(|&w| w * (-0.26992 * w + 1.54226) + 0.37464).collect();
                (ais, bs, ms)
            }
            CubicKind::SRK => {
                const C1: f64 = 0.4274802335403414;
                const C2: f64 = 0.08664034996495772;
                const R2: f64 = 69.13028862866763;
                let ais = (0..n).map(|i| C1 * R2 * tcs[i] * tcs[i] / pcs[i]).collect();
                let bs = (0..n).map(|i| C2 * R * tcs[i] / pcs[i]).collect();
                let ms = omegas.iter().map(|&w| w * (1.574 - 0.176 * w) + 0.480).collect();
                (ais, bs, ms)
            }
        };
        let (sigma, eps) = kind.sigma_eps();
        Ok(CubicMix { kind, n, tcs: tcs.to_vec(), pcs: pcs.to_vec(), omegas: omegas.to_vec(), one_minus_kijs, ais, bs, ms, sigma, eps })
    }

    /// Restrict the model to a subset of components (used to drop zero
    /// mole fractions before a flash).
    pub fn subset(&self, idx: &[usize]) -> CubicMix {
        let n = idx.len();
        let pick = |v: &[f64]| idx.iter().map(|&i| v[i]).collect::<Vec<f64>>();
        let mut omk = vec![0.0; n * n];
        for (a, &i) in idx.iter().enumerate() {
            for (b, &j) in idx.iter().enumerate() {
                omk[a * n + b] = self.one_minus_kijs[i * self.n + j];
            }
        }
        CubicMix {
            kind: self.kind, n,
            tcs: pick(&self.tcs), pcs: pick(&self.pcs), omegas: pick(&self.omegas),
            one_minus_kijs: omk, ais: pick(&self.ais), bs: pick(&self.bs), ms: pick(&self.ms),
            sigma: self.sigma, eps: self.eps,
        }
    }

    /// Pure-component aα and d(aα)/dT (Soave α function, used by both PR76
    /// and SRK in `thermo`).
    #[inline]
    pub fn a_alpha_pure(&self, i: usize, T: f64) -> (f64, f64) {
        let tc = self.tcs[i];
        let m = self.ms[i];
        let x = 1.0 + m * (1.0 - (T / tc).sqrt());
        let a = self.ais[i];
        (a * x * x, -a * m * x / (T * tc).sqrt())
    }

    pub fn t_state(&self, T: f64) -> TState {
        let n = self.n;
        let mut s = vec![0.0; n];
        let mut ds = vec![0.0; n];
        for i in 0..n {
            let (aa, daa) = self.a_alpha_pure(i, T);
            s[i] = aa.sqrt();
            ds[i] = if s[i] > 0.0 { 0.5 * daa / s[i] } else { 0.0 };
        }
        let mut a_alpha_ij = vec![0.0; n * n];
        let mut da_alpha_ij_dT = vec![0.0; n * n];
        for i in 0..n {
            for j in 0..n {
                let k = self.one_minus_kijs[i * n + j];
                a_alpha_ij[i * n + j] = k * s[i] * s[j];
                da_alpha_ij_dT[i * n + j] = k * (ds[i] * s[j] + s[i] * ds[j]);
            }
        }
        TState { T, a_alpha_ij, da_alpha_ij_dT }
    }

    pub fn mix_state(&self, ts: &TState, zs: &[f64], derivatives: bool) -> MixState {
        let n = self.n;
        let mut sum_aij_zj = vec![0.0; n];
        let mut a_alpha = 0.0;
        let mut da = 0.0;
        let mut b = 0.0;
        for i in 0..n {
            let row = &ts.a_alpha_ij[i * n..(i + 1) * n];
            let mut t = 0.0;
            for j in 0..n { t += row[j] * zs[j]; }
            sum_aij_zj[i] = t;
            a_alpha += zs[i] * t;
            b += zs[i] * self.bs[i];
            if derivatives {
                let drow = &ts.da_alpha_ij_dT[i * n..(i + 1) * n];
                let mut dt = 0.0;
                for j in 0..n { dt += drow[j] * zs[j]; }
                da += zs[i] * dt;
            }
        }
        MixState { a_alpha, da_alpha_dT: da, b, sum_aij_zj }
    }

    /// Compressibility-factor roots with V > b, ascending (1 or 3 entries
    /// are meaningful; returns (roots, count)).
    pub fn z_roots(&self, T: f64, P: f64, ms: &MixState) -> ([f64; 3], usize) {
        let RT = R * T;
        let A = ms.a_alpha * P / (RT * RT);
        let B = ms.b * P / RT;
        let (s, p) = (self.sigma + self.eps, self.sigma * self.eps);
        // Z^3 + (sB − B − 1) Z^2 + (pB² − sB² − sB + A) Z − (pB³ + pB² + AB) = 0
        let c2 = s * B - B - 1.0;
        let c1 = p * B * B - s * B * B - s * B + A;
        let c0 = -(p * B * B * B + p * B * B + A * B);
        let (roots, n) = tk_core::cubic::real_roots(c2, c1, c0);
        let mut out = [f64::NAN; 3];
        let mut k = 0;
        for &z in roots.iter().take(n) {
            if z > B && z.is_finite() {
                // skip an exact duplicate (double root)
                if k > 0 && z == out[k - 1] { continue; }
                out[k] = z;
                k += 1;
            }
        }
        if k == 2 {
            // a pair of roots straddling the unphysical branch cannot occur for
            // a proper cubic with V > b; keep the extremes as liquid / gas.
        }
        (out, k)
    }

    /// ln φᵢ of every component at compressibility factor `Z`.
    #[inline]
    pub fn lnphis_at_Z(&self, T: f64, P: f64, ms: &MixState, Z: f64, out: &mut [f64]) {
        let RT = R * T;
        let A = ms.a_alpha * P / (RT * RT);
        let B = ms.b * P / RT;
        let L = ((Z + self.sigma * B) / (Z + self.eps * B)).ln();
        let t1 = A / (B * (self.sigma - self.eps)) * L;
        let lnZB = (Z - B).ln();
        let b_inv = 1.0 / ms.b;
        let two_inv_aa = 2.0 / ms.a_alpha;
        for i in 0..self.n {
            let bi_b = self.bs[i] * b_inv;
            out[i] = bi_b * (Z - 1.0) - lnZB - t1 * (two_inv_aa * ms.sum_aij_zj[i] - bi_b);
        }
    }

    /// G_dep/(RT) = Z − 1 − ln(Z−B) − A/(B(σ−ε)) ln((Z+σB)/(Z+εB)) (= Σ zᵢ ln φᵢ).
    #[inline]
    pub fn g_dep_RT(&self, T: f64, P: f64, ms: &MixState, Z: f64) -> f64 {
        let RT = R * T;
        let A = ms.a_alpha * P / (RT * RT);
        let B = ms.b * P / RT;
        let L = ((Z + self.sigma * B) / (Z + self.eps * B)).ln();
        Z - 1.0 - (Z - B).ln() - A / (B * (self.sigma - self.eps)) * L
    }

    /// Pick a root. Returns (Z, number of valid roots).
    pub fn choose_root(&self, T: f64, P: f64, ms: &MixState, root: Root) -> (f64, usize) {
        let (zs, n) = self.z_roots(T, P, ms);
        if n == 0 { return (f64::NAN, 0); }
        let (zl, zg) = (zs[0], zs[n - 1]);
        let z = match root {
            Root::Liquid => zl,
            Root::Gas => zg,
            Root::MinGibbs => {
                if n == 1 { zl } else if self.g_dep_RT(T, P, ms, zl) <= self.g_dep_RT(T, P, ms, zg) { zl } else { zg }
            }
        };
        (z, n)
    }

    /// ln φ of a phase with composition `zs` at (T, P) on the chosen root.
    pub fn lnphis(&self, ts: &TState, P: f64, zs: &[f64], root: Root, out: &mut [f64]) -> f64 {
        let ms = self.mix_state(ts, zs, false);
        let (z, _) = self.choose_root(ts.T, P, &ms, root);
        self.lnphis_at_Z(ts.T, P, &ms, z, out);
        z
    }

    /// Full single-phase evaluation (both roots).
    pub fn phases(&self, T: f64, P: f64, zs: &[f64]) -> (PhaseState, PhaseState, usize) {
        let ts = self.t_state(T);
        let ms = self.mix_state(&ts, zs, true);
        let (roots, n) = self.z_roots(T, P, &ms);
        let zl = roots[0];
        let zg = if n > 0 { roots[n - 1] } else { f64::NAN };
        (self.phase_props(T, P, &ms, zl), self.phase_props(T, P, &ms, zg), n)
    }

    pub fn phase_props(&self, T: f64, P: f64, ms: &MixState, Z: f64) -> PhaseState {
        let RT = R * T;
        let V = Z * RT / P;
        let mut lnphis = vec![0.0; self.n];
        self.lnphis_at_Z(T, P, ms, Z, &mut lnphis);
        let b = ms.b;
        let B = b * P / RT;
        let L = ((Z + self.sigma * B) / (Z + self.eps * B)).ln();
        let inv = 1.0 / (b * (self.sigma - self.eps));
        let H_dep = RT * (Z - 1.0) + (T * ms.da_alpha_dT - ms.a_alpha) * inv * L;
        let S_dep = R * (Z - B).ln() + ms.da_alpha_dT * inv * L;
        let G_dep = H_dep - T * S_dep;
        // PIP from analytic derivatives of P(T, V)
        let delta = (self.sigma + self.eps) * b;
        let epsilon = self.sigma * self.eps * b * b;
        let D = V * V + delta * V + epsilon;
        let Dp = 2.0 * V + delta;
        let vmb = V - b;
        let dP_dT = R / vmb - ms.da_alpha_dT / D;
        let dP_dV = -RT / (vmb * vmb) + ms.a_alpha * Dp / (D * D);
        let d2P_dV2 = 2.0 * RT / (vmb * vmb * vmb) + ms.a_alpha * (2.0 / (D * D) - 2.0 * Dp * Dp / (D * D * D));
        let d2P_dTdV = -R / (vmb * vmb) + ms.da_alpha_dT * Dp / (D * D);
        let PIP = V * (d2P_dTdV / dP_dT - d2P_dV2 / dP_dV);
        PhaseState { Z, V, lnphis, H_dep, S_dep, G_dep, PIP }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pure_methane_pr_departures_are_consistent() {
        // G_dep = RT Σ z lnφ must hold for a pure fluid
        let eos = CubicMix::new(CubicKind::PR, &[190.564], &[4599000.0], &[0.008], None).unwrap();
        let (l, g, _) = eos.phases(150.0, 2e6, &[1.0]);
        for ph in [l, g] {
            let lhs = ph.G_dep;
            let rhs = R * 150.0 * ph.lnphis[0];
            assert!((lhs - rhs).abs() < 1e-9 * rhs.abs().max(1.0), "{lhs} {rhs}");
        }
    }
}
