//! `chemicals.volume`
#![allow(non_snake_case, clippy::too_many_arguments)]
use tk_core::R;

pub fn yen_woods_saturation(T: f64, Tc: f64, Vc: f64, Zc: f64) -> f64 {
    let tr = T / Tc;
    let a = Zc * (Zc * (989.625 - 1522.06 * Zc) - 214.578) + 17.4425;
    let b = if Zc <= 0.26 { Zc * (Zc * (107.4844 - 384.211 * Zc) + 13.6377) - 3.28257 }
            else { Zc * (Zc * (641.0 * Zc + 501.0) - 402.063) + 60.2091 };
    let d = 0.93 - b;
    let tc = (1.0 - tr).powf(1.0 / 3.0);
    Vc / (tc * (a + tc * (b + d * tc * tc)) + 1.0)
}
pub fn rackett(T: f64, Tc: f64, Pc: f64, Zc: f64) -> f64 {
    R * Tc / Pc * Zc.powf(1.0 + (1.0 - T / Tc).powf(2.0 / 7.0))
}
pub fn yamada_gunn(T: f64, Tc: f64, Pc: f64, omega: f64) -> f64 {
    R * Tc / Pc * (0.29056 - 0.08775 * omega).powf(1.0 + (1.0 - T / Tc).powf(2.0 / 7.0))
}
pub fn townsend_hales(T: f64, Tc: f64, Vc: f64, omega: f64) -> f64 {
    let tr = T / Tc;
    Vc / (1.0 + 0.85 * (1.0 - tr) + (1.692 + 0.986 * omega) * (1.0 - tr).powf(1.0 / 3.0))
}
pub fn costald(T: f64, Tc: f64, Vc: f64, omega: f64) -> f64 {
    let mut tr = T / Tc;
    if tr > 1.0 { tr = 1.0; }
    let mut tau = 1.0 - tr;
    if tau < 0.0 { tau = 0.0; }
    let tc = tau.powf(1.0 / 3.0);
    let v_delta = (-0.296123 + tr * (0.386914 + tr * (-0.0427258 - 0.0480645 * tr))) / (tr - 1.00001);
    let v_0 = 1.0 + tc * (-1.52816 + tc * (1.43907 + tc * (-0.81446 + 0.190454 * tc)));
    Vc * v_0 * (1.0 - omega * v_delta)
}
pub fn costald_compressed(T: f64, P: f64, Psat: f64, Tc: f64, Pc: f64, omega: f64, Vs: f64) -> f64 {
    let (a, b, d, f, g, h, j, k) = (-9.070217, 62.45326, -135.1102, 4.79594, 0.250047, 1.14188, 0.0861488, 0.0344483);
    let e = (f + omega * (g + h * omega)).exp();
    let c = j + k * omega;
    let tr = T / Tc;
    let mut tau = 1.0 - tr;
    if tau < 0.0 { tau = 0.0; }
    let t13 = tau.powf(1.0 / 3.0);
    let bb = Pc * (-1.0 + t13 * (a + t13 * (b + t13 * (d + e * t13))));
    Vs * (1.0 - c * ((P - Psat) / (bb + Psat)).ln_1p())
}
pub fn rackett_mixture(T: f64, xs: &[f64], mws: &[f64], tcs: &[f64], pcs: &[f64], zrs: &[f64]) -> f64 {
    let (mut bigsum, mut tc, mut zr, mut mw) = (0.0, 0.0, 0.0, 0.0);
    for i in 0..xs.len() {
        let x0 = tcs[i] * xs[i];
        tc += x0; zr += zrs[i] * xs[i]; mw += mws[i] * xs[i];
        bigsum += x0 / (pcs[i] * mws[i]);
    }
    let tr = T / tc;
    (R * bigsum * zr.powf(1.0 + (1.0 - tr).powf(2.0 / 7.0))) * mw
}
pub fn costald_mixture_parameters(xs: &[f64], tcs: &[f64], vcs: &[f64], omegas: &[f64]) -> (f64, f64, f64) {
    let (mut s1, mut s13, mut s23, mut om, mut ttc) = (0.0, 0.0, 0.0, 0.0, 0.0);
    for i in 0..xs.len() {
        let v13 = vcs[i].cbrt();
        s1 += xs[i] * vcs[i]; s13 += xs[i] * v13; s23 += xs[i] * v13 * v13;
        om += xs[i] * omegas[i];
        ttc += xs[i] * (vcs[i] * tcs[i]).sqrt();
    }
    let vm = 0.25 * (s1 + 3.0 * s23 * s13);
    (ttc * ttc / vm, vm, om)
}
pub fn costald_mixture(xs: &[f64], T: f64, tcs: &[f64], vcs: &[f64], omegas: &[f64]) -> f64 {
    let (tcm, vm, om) = costald_mixture_parameters(xs, tcs, vcs, omegas);
    costald(T, tcm, vm, om)
}
