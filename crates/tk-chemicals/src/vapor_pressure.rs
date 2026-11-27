//! `chemicals.vapor_pressure`
#![allow(non_snake_case, clippy::too_many_arguments)]

pub fn antoine(T: f64, A: f64, B: f64, C: f64, base: f64) -> f64 {
    let t_c = T + C;
    if t_c <= 0.0 { return 0.0; }
    base.powf(A - B / t_c)
}

pub fn trc_antoine_extended(T: f64, Tc: f64, to: f64, A: f64, B: f64, C: f64, n: f64, E: f64, F: f64) -> f64 {
    let mut x = (T - to - 273.15) / Tc;
    if x < 0.0 { x = 0.0; }
    let x4 = x * x * x * x;
    let t_c = T + C;
    if t_c <= 0.0 { return 0.0; }
    10f64.powf(A - B / t_c + 0.43429 * x.powf(n) + x4 * x4 * (E + F * x4))
}

pub fn wagner_original(T: f64, Tc: f64, Pc: f64, a: f64, b: f64, c: f64, d: f64) -> f64 {
    let mut tr = T / Tc;
    if tr > 1.0 { tr = 1.0; }
    let tau = 1.0 - tr;
    let tau2 = tau * tau;
    if tr == 0.0 { return 0.0; }
    let tau_tr = tau / tr;
    Pc * (((d * tau2 * tau + c) * tau2 + a + b * tau.sqrt()) * tau_tr).exp()
}

pub fn wagner(T: f64, Tc: f64, Pc: f64, a: f64, b: f64, c: f64, d: f64) -> f64 {
    let mut tr = T / Tc;
    if tr > 1.0 { tr = 1.0; }
    let tau = 1.0 - tr;
    let tau_rt = tau.sqrt();
    let tau15 = tau * tau_rt;
    let tau25 = tau * tau15;
    Pc * ((a + b * tau_rt + tau15 * (c + d * tau25)) * tau / tr).exp()
}

pub fn yaws_psat(T: f64, A: f64, B: f64, C: f64, D: f64, E: f64) -> f64 {
    let e = A + B / T + C * T.log10() + T * (D + E * T);
    if e > 308.0 { return 1e308; }
    10f64.powf(e)
}

pub fn psat_iapws(T: f64) -> f64 {
    let v = T - 0.238_555_575_678_49 / (T - 0.650_175_348_447_98E3);
    let v2 = v * v;
    let a = v2 + 0.116_705_214_527_67E4 * v - 0.724_213_167_032_06E6;
    let b = -0.170_738_469_400_92E2 * v2 + 0.120_208_247_024_70E5 * v - 0.323_255_503_223_33E7;
    let c = 0.149_151_086_135_30E2 * v2 - 0.482_326_573_615_91E4 * v + 0.405_113_405_420_57E6;
    let x = (c + c) / ((b * b - 4.0 * a * c).sqrt() - b);
    let x2 = x * x;
    1e6 * x2 * x2
}

pub fn boiling_critical_relation(T: f64, Tb: f64, Tc: f64, Pc: f64) -> f64 {
    let tbr = Tb / Tc;
    let tr = T / Tc;
    let h = tbr * (Pc / 101325.0).ln() / (1.0 - tbr);
    (h * (1.0 - 1.0 / tr)).exp() * Pc
}

pub fn lee_kesler(T: f64, Tc: f64, Pc: f64, omega: f64) -> f64 {
    let tr = T / Tc;
    let log_tr = tr.ln();
    let mut tr6 = tr * tr;
    tr6 *= tr6 * tr6;
    let f0 = 5.92714 - 6.09648 / tr - 1.28862 * log_tr + 0.169347 * tr6;
    let f1 = 15.2518 - 15.6875 / tr - 13.4721 * log_tr + 0.43577 * tr6;
    (f0 + omega * f1).exp() * Pc
}

pub fn ambrose_walton(T: f64, Tc: f64, Pc: f64, omega: f64) -> f64 {
    let t = if T > Tc { Tc } else { T };
    let tr = t / Tc;
    let tau = 1.0 - tr;
    let tau15 = tau * tau.sqrt();
    let tau25 = tau * tau15;
    let tau5 = tau25 * tau25;
    let om = if omega < 0.0 { 0.0 } else { omega };
    let f0 = -5.97616 * tau + 1.29874 * tau15 - 0.60394 * tau25 - 1.06841 * tau5;
    let f1 = -5.03365 * tau + 1.11505 * tau15 - 5.41217 * tau25 - 7.46628 * tau5;
    let f2 = -0.64771 * tau + 2.41539 * tau15 - 4.26979 * tau25 + 3.25259 * tau5;
    let e = ((f0 + om * (f1 + f2 * om)) / tr).exp();
    Pc * if e.is_finite() { e } else { 1e308 }
}

pub fn sanjari(T: f64, Tc: f64, Pc: f64, omega: f64) -> f64 {
    let tr = T / Tc;
    let tr_inv = 1.0 / tr;
    let log_tr = tr.ln();
    let tr19 = tr.powf(1.9);
    let f0 = 6.83377 + -5.76051 * tr_inv + 0.90654 * log_tr + -1.16906 * tr19;
    let f1 = 5.32034 + -28.1460 * tr_inv + -58.0352 * log_tr + 23.57466 * tr19;
    let f2 = 18.19967 + 16.33839 * tr_inv + 65.6995 * log_tr + -35.9739 * tr19;
    Pc * (f0 + omega * f1 + omega * omega * f2).exp()
}

pub fn edalat(T: f64, Tc: f64, Pc: f64, omega: f64) -> f64 {
    let tau = 1.0 - T / Tc;
    let a = -6.1559 - 4.0855 * omega;
    let c = -0.8747 - 7.8874 * omega;
    let d = 1.0 / (-0.4893 - 0.9912 * omega + 3.1551 * omega * omega);
    let b = 1.5737 - 1.0540 * omega - 4.4365E-3 * d;
    let tau_15 = tau.sqrt() * tau;
    let tau3 = tau_15 * tau_15;
    let ln_pr = (a * tau + b * tau_15 + c * tau3 + d * tau3 * tau3) / (1.0 - tau);
    ln_pr.exp() * Pc
}
