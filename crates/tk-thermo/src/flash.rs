//! Two-phase vapour–liquid PT flash with a cubic EOS, following the
//! structure of `thermo.flash.FlashVL.flash_TP_stability_test`:
//!
//! 1. evaluate the feed on its liquid-like and vapour-like roots and take the
//!    lower-Gibbs one (ties, i.e. a single root, are broken with the phase
//!    identification parameter, PIP > 1 → liquid);
//! 2. Michelsen (1982) tangent-plane stability test with Wilson-K trial
//!    phases on both sides (and their cube roots), using the minimum-Gibbs
//!    root for each trial composition;
//! 3. if unstable, successive substitution on ln K with Rachford–Rice inner
//!    loops (`tk_chemicals::flash::rachford_rice`, the LN2 method) and
//!    dominant-eigenvalue (Crowe–Nishio) acceleration every 5 steps, kept only
//!    when it lowers the fugacity residual.
//!
//! Convergence is declared on Σ(Kᵢ_new/Kᵢ − 1)² < 1e-26 (thermo uses 1e-13
//! for the same quantity), i.e. fugacities equal to ~1e-13 relative.
#![allow(non_snake_case)]

use crate::cubic::{CubicMix, Root, TState};
use tk_chemicals::flash::{rachford_rice, wilson_k_value, FlashError};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PhaseLabel {
    Liquid,
    Gas,
    TwoPhase,
}

impl PhaseLabel {
    pub fn as_str(self) -> &'static str {
        match self { PhaseLabel::Liquid => "L", PhaseLabel::Gas => "V", PhaseLabel::TwoPhase => "VL" }
    }
    pub fn code(self) -> i8 {
        match self { PhaseLabel::Liquid => 0, PhaseLabel::Gas => 1, PhaseLabel::TwoPhase => 2 }
    }
}

#[derive(Clone, Debug)]
pub struct FlashTP {
    pub phase: PhaseLabel,
    /// Vapour fraction (0 for a single liquid, 1 for a single gas).
    pub VF: f64,
    /// Liquid composition (equal to zs for a single phase).
    pub xs: Vec<f64>,
    /// Gas composition (equal to zs for a single phase).
    pub ys: Vec<f64>,
    /// Compressibility of the liquid phase (NaN if absent).
    pub Z_l: f64,
    /// Compressibility of the gas phase (NaN if absent).
    pub Z_g: f64,
    pub iterations: usize,
    /// Final Σ(K_new/K − 1)² (0 for single phase).
    pub err: f64,
    /// Number of stability trial iterations used.
    pub stab_iterations: usize,
}

#[derive(Clone, Debug)]
pub struct FlashSettings {
    pub ss_tol: f64,
    pub ss_maxiter: usize,
    pub stab_maxiter: usize,
    pub stab_xtol: f64,
    pub trivial_tol: f64,
}

impl Default for FlashSettings {
    fn default() -> Self {
        FlashSettings { ss_tol: 1e-26, ss_maxiter: 10_000, stab_maxiter: 2000, stab_xtol: 1e-12, trivial_tol: 1e-5 }
    }
}

fn single_phase(eos: &CubicMix, ts: &TState, P: f64, zs: &[f64]) -> (PhaseLabel, f64, Vec<f64>) {
    let T = ts.T;
    let ms = eos.mix_state(ts, zs, true);
    let (roots, n) = eos.z_roots(T, P, &ms);
    let (zl, zg) = (roots[0], roots[n.max(1) - 1]);
    let mut lnphis = vec![0.0; eos.n];
    if n >= 2 {
        let gl = eos.g_dep_RT(T, P, &ms, zl);
        let gg = eos.g_dep_RT(T, P, &ms, zg);
        if gl < gg {
            eos.lnphis_at_Z(T, P, &ms, zl, &mut lnphis);
            return (PhaseLabel::Liquid, zl, lnphis);
        } else if gg < gl {
            eos.lnphis_at_Z(T, P, &ms, zg, &mut lnphis);
            return (PhaseLabel::Gas, zg, lnphis);
        }
    }
    let ph = eos.phase_props(T, P, &ms, zl);
    let label = if ph.PIP <= 1.0 { PhaseLabel::Gas } else { PhaseLabel::Liquid };
    (label, zl, ph.lnphis)
}

/// Michelsen stationary-point search from an initial (unnormalised) trial
/// `ws`. Returns (converged ws, tm*, iterations, trivial?).
fn stationary_point(eos: &CubicMix, ts: &TState, P: f64, zs: &[f64], d: &[f64], mut ws: Vec<f64>, st: &FlashSettings) -> (Vec<f64>, f64, usize, bool) {
    let n = eos.n;
    let mut lnphis = vec![0.0; n];
    let mut w = vec![0.0; n];
    let mut lnw: Vec<f64> = ws.iter().map(|v| v.ln()).collect();
    let mut it = 0;
    let mut prev_step: Option<Vec<f64>> = None;
    while it < st.stab_maxiter {
        it += 1;
        let s: f64 = ws.iter().sum();
        for i in 0..n { w[i] = ws[i] / s; }
        eos.lnphis(ts, P, &w, Root::MinGibbs, &mut lnphis);
        let mut dmax = 0.0f64;
        let mut step = vec![0.0; n];
        for i in 0..n {
            let new = d[i] - lnphis[i];
            step[i] = new - lnw[i];
            dmax = dmax.max(step[i].abs());
            lnw[i] = new;
        }
        // Dominant eigenvalue extrapolation every 6th step
        if it % 6 == 0 {
            if let Some(ps) = &prev_step {
                let num: f64 = step.iter().zip(ps).map(|(a, b)| a * b).sum();
                let den: f64 = ps.iter().map(|b| b * b).sum();
                let lam = num / den;
                if lam > 0.0 && lam < 0.95 {
                    let f = lam / (1.0 - lam);
                    for i in 0..n { lnw[i] += f * step[i]; }
                }
            }
        }
        prev_step = Some(step);
        for i in 0..n { ws[i] = lnw[i].exp(); }
        // trivial-solution check: trial composition equals the feed
        let s: f64 = ws.iter().sum();
        let mut triv = 0.0;
        for i in 0..n { let r = ws[i] / s - zs[i]; triv += r.abs(); }
        if triv < 1e-7 { return (ws, 0.0, it, true); }
        if dmax < st.stab_xtol { break; }
    }
    let s: f64 = ws.iter().sum();
    (ws, 1.0 - s, it, false)
}

fn wilson_ks(eos: &CubicMix, T: f64, P: f64) -> Vec<f64> {
    (0..eos.n).map(|i| wilson_k_value(T, P, eos.tcs[i], eos.pcs[i], eos.omegas[i])).collect()
}

/// Gibbs energy (dimensionless, G/RT relative to pure ideal gases) of a phase.
fn g_phase(eos: &CubicMix, ts: &TState, P: f64, x: &[f64], root: Root, buf: &mut [f64]) -> f64 {
    eos.lnphis(ts, P, x, root, buf);
    x.iter().zip(buf.iter()).map(|(&xi, &lp)| if xi > 0.0 { xi * (xi.ln() + lp) } else { 0.0 }).sum()
}

pub fn flash_tp(eos: &CubicMix, T: f64, P: f64, zs: &[f64]) -> Result<FlashTP, FlashError> {
    flash_tp_with(eos, T, P, zs, &FlashSettings::default())
}

pub fn flash_tp_with(eos: &CubicMix, T: f64, P: f64, zs: &[f64], st: &FlashSettings) -> Result<FlashTP, FlashError> {
    if zs.len() != eos.n { return Err(FlashError::BadInput("zs has the wrong length")); }
    if !(T > 0.0 && P > 0.0) { return Err(FlashError::BadInput("T and P must be positive")); }
    // Drop absent components and flash the reduced system.
    if zs.iter().any(|&z| z <= 0.0) {
        let idx: Vec<usize> = (0..eos.n).filter(|&i| zs[i] > 0.0).collect();
        if idx.is_empty() { return Err(FlashError::BadInput("all mole fractions are zero")); }
        let sub = eos.subset(&idx);
        let zsub: Vec<f64> = idx.iter().map(|&i| zs[i]).collect();
        let r = flash_tp_with(&sub, T, P, &zsub, st)?;
        let expand = |v: &[f64]| { let mut o = vec![0.0; eos.n]; for (k, &i) in idx.iter().enumerate() { o[i] = v[k]; } o };
        return Ok(FlashTP { xs: expand(&r.xs), ys: expand(&r.ys), ..r });
    }
    let n = eos.n;
    let ts = eos.t_state(T);
    let (label, z_feed, lnphis_feed) = single_phase(eos, &ts, P, zs);
    let single = |label: PhaseLabel, stab_it: usize| {
        let (zl, zg, vf) = match label { PhaseLabel::Gas => (f64::NAN, z_feed, 1.0), _ => (z_feed, f64::NAN, 0.0) };
        FlashTP { phase: label, VF: vf, xs: zs.to_vec(), ys: zs.to_vec(), Z_l: zl, Z_g: zg, iterations: 0, err: 0.0, stab_iterations: stab_it }
    };
    if n == 1 {
        return Ok(single(label, 0));
    }
    let d: Vec<f64> = (0..n).map(|i| zs[i].ln() + lnphis_feed[i]).collect();
    let kw = wilson_ks(eos, T, P);
    let mut best: Option<(Vec<f64>, f64)> = None;
    let mut stab_it = 0;
    'trials: for (pow, vapor_like) in [(1.0, true), (1.0, false), (1.0 / 3.0, true), (1.0 / 3.0, false)] {
        let w0: Vec<f64> = (0..n).map(|i| if vapor_like { zs[i] * kw[i].powf(pow) } else { zs[i] / kw[i].powf(pow) }).collect();
        let (ws, tm, it, trivial) = stationary_point(eos, &ts, P, zs, &d, w0, st);
        stab_it += it;
        if !trivial && tm < -1e-10 && best.as_ref().map_or(true, |(_, t)| tm < *t) {
            best = Some((ws, tm));
            // Michelsen: a negative tm on the first pair of trials is decisive
            if pow == 1.0 && !vapor_like { break 'trials; }
        }
        if pow == 1.0 && !vapor_like && best.is_some() { break 'trials; }
    }
    let Some((ws, _tm)) = best else { return Ok(single(label, stab_it)) };

    // Initial K: the trial and the feed are the two "phases"; the lighter
    // (larger molar volume) is the vapour.
    let s: f64 = ws.iter().sum();
    let w: Vec<f64> = ws.iter().map(|v| v / s).collect();
    let mut buf = vec![0.0; n];
    let z_trial = eos.lnphis(&ts, P, &w, Root::MinGibbs, &mut buf);
    let b_w: f64 = (0..n).map(|i| w[i] * eos.bs[i]).sum();
    let b_z: f64 = (0..n).map(|i| zs[i] * eos.bs[i]).sum();
    // compare molar volumes Z RT/P ∝ Z; ties broken by covolume
    let trial_is_vapor = if (z_trial - z_feed).abs() > 1e-12 * z_feed { z_trial > z_feed } else { b_w < b_z };
    let mut lnK: Vec<f64> = (0..n).map(|i| if trial_is_vapor { (w[i] / zs[i]).ln() } else { (zs[i] / w[i]).ln() }).collect();

    let mut lnphi_l = vec![0.0; n];
    let mut lnphi_g = vec![0.0; n];
    let mut ks = vec![0.0; n];
    let mut vf_guess: Option<f64> = None;
    let mut prev_step: Option<Vec<f64>> = None;
    let mut err = f64::INFINITY;
    let mut zl = f64::NAN;
    let mut zg = f64::NAN;
    let mut iterations = 0;
    let mut result: Option<(f64, Vec<f64>, Vec<f64>)> = None;

    // One SS evaluation: given lnK, return (VF, xs, ys, lnK_new, err)
    let eval = |lnK: &[f64], vf_guess: Option<f64>, ks: &mut [f64], lnphi_l: &mut [f64], lnphi_g: &mut [f64]| -> Result<(f64, Vec<f64>, Vec<f64>, Vec<f64>, f64, f64, f64), FlashError> {
        for i in 0..n { ks[i] = lnK[i].exp(); }
        let (vf, xs, ys) = rachford_rice(zs, ks, vf_guess)?;
        let zl = eos.lnphis(&ts, P, &xs, Root::Liquid, lnphi_l);
        let zg = eos.lnphis(&ts, P, &ys, Root::Gas, lnphi_g);
        let mut e = 0.0;
        let mut new = vec![0.0; n];
        for i in 0..n {
            new[i] = lnphi_l[i] - lnphi_g[i];
            let r = (new[i] - lnK[i]).exp() - 1.0;
            e += r * r;
        }
        Ok((vf, xs, ys, new, e, zl, zg))
    };

    while iterations < st.ss_maxiter {
        iterations += 1;
        let (vf, xs, ys, new, e, zl_i, zg_i) = match eval(&lnK, vf_guess, &mut ks, &mut lnphi_l, &mut lnphi_g) {
            Ok(v) => v,
            Err(FlashError::PhaseCountReduced) => return Ok(single(label, stab_it)),
            Err(e) => return Err(e),
        };
        err = e;
        zl = zl_i;
        zg = zg_i;
        vf_guess = Some(vf);
        let comp_diff: f64 = xs.iter().zip(&ys).map(|(a, b)| (a - b).abs()).sum();
        if comp_diff < st.trivial_tol && iterations > 3 {
            return Ok(single(label, stab_it));
        }
        if err < st.ss_tol {
            result = Some((vf, xs, ys));
            break;
        }
        let step: Vec<f64> = (0..n).map(|i| new[i] - lnK[i]).collect();
        let mut accelerated = false;
        if iterations % 5 == 0 {
            if let Some(ps) = &prev_step {
                let num: f64 = step.iter().zip(ps).map(|(a, b)| a * b).sum();
                let den: f64 = ps.iter().map(|b| b * b).sum();
                let lam = num / den;
                if lam > 0.0 && lam < 0.99 {
                    let f = 1.0 / (1.0 - lam);
                    let trial: Vec<f64> = (0..n).map(|i| lnK[i] + f * step[i]).collect();
                    // accept only if the residual at the extrapolated point is smaller
                    let mut k2 = vec![0.0; n];
                    let mut l2 = vec![0.0; n];
                    let mut g2 = vec![0.0; n];
                    if let Ok((_, _, _, _, e2, _, _)) = eval(&trial, Some(vf), &mut k2, &mut l2, &mut g2) {
                        if e2 < err {
                            lnK = trial;
                            accelerated = true;
                        }
                    }
                }
            }
        }
        if !accelerated { lnK = new; }
        prev_step = Some(step);
    }
    let Some((vf, xs, ys)) = result else { return Err(FlashError::NoConvergence) };
    if !(vf > 0.0 && vf < 1.0) {
        return Ok(single(label, stab_it));
    }
    // Final sanity check: the split must lower the Gibbs energy.
    let g1 = g_phase(eos, &ts, P, zs, Root::MinGibbs, &mut buf);
    let g2 = vf * g_phase(eos, &ts, P, &ys, Root::Gas, &mut buf) + (1.0 - vf) * g_phase(eos, &ts, P, &xs, Root::Liquid, &mut buf);
    if g2 > g1 + 1e-12 * g1.abs().max(1.0) {
        return Ok(single(label, stab_it));
    }
    Ok(FlashTP { phase: PhaseLabel::TwoPhase, VF: vf, xs, ys, Z_l: zl, Z_g: zg, iterations, err, stab_iterations: stab_it })
}
