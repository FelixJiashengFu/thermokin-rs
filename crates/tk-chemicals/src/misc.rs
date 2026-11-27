//! Second virial coefficients, enthalpy of vaporisation, surface tension and
//! liquid thermal conductivity correlations from `chemicals`.
#![allow(non_snake_case)]
use tk_core::R;

// ---- chemicals.virial (order = 0) ----
pub fn bvirial_pitzer_curl(T: f64, Tc: f64, Pc: f64, omega: f64) -> f64 {
    let tr = T / Tc;
    let b0 = 0.1445 - 0.33 / tr - 0.1385 / tr.powi(2) - 0.0121 / tr.powi(3);
    let b1 = 0.073 + 0.46 / tr - 0.5 / tr.powi(2) - 0.097 / tr.powi(3) - 0.0073 / tr.powi(8);
    (b0 + omega * b1) * R * Tc / Pc
}
pub fn bvirial_abbott(T: f64, Tc: f64, Pc: f64, omega: f64) -> f64 {
    let tr = T / Tc;
    let b0 = 0.083 - 0.422 / tr.powf(1.6);
    let b1 = 0.139 - 0.172 / tr.powf(4.2);
    (b0 + omega * b1) * R * Tc / Pc
}
pub fn bvirial_tsonopoulos(T: f64, Tc: f64, Pc: f64, omega: f64) -> f64 {
    let tr = T / Tc;
    let b0 = 0.1445 - 0.33 / tr - 0.1385 / tr.powi(2) - 0.0121 / tr.powi(3) - 0.000607 / tr.powi(8);
    let b1 = 0.0637 + 0.331 / tr.powi(2) - 0.423 / tr.powi(3) - 0.008 / tr.powi(8);
    (b0 + omega * b1) * R * Tc / Pc
}

// ---- chemicals.phase_change ----
pub fn clapeyron(T: f64, Tc: f64, Pc: f64, dZ: f64, Psat: f64) -> f64 {
    let tr = T / Tc;
    R * T * dZ * (Pc / Psat).ln() / (1.0 - tr)
}
pub fn pitzer(T: f64, Tc: f64, omega: f64) -> f64 {
    if T >= Tc { return 0.0; }
    let tr = T / Tc;
    R * Tc * (7.08 * (1.0 - tr).powf(0.354) + 10.95 * omega * (1.0 - tr).powf(0.456))
}
pub fn velasco(T: f64, Tc: f64, omega: f64) -> f64 {
    if T >= Tc { return 0.0; }
    (7.2729 + 10.4962 * omega + 0.6061 * omega.powi(2)) * (1.0 - T / Tc).powf(0.38) * R * Tc
}
pub fn riedel(Tb: f64, Tc: f64, Pc: f64) -> f64 {
    let pc = Pc / 1E5;
    1.093 * Tb * R * (pc.ln() - 1.013) / (0.93 - Tb / Tc)
}
pub fn chen(Tb: f64, Tc: f64, Pc: f64) -> f64 {
    let tbr = Tb / Tc;
    let pc = Pc / 1E5;
    R * Tb * (3.978 * tbr - 3.958 + 1.555 * pc.ln()) / (1.07 - tbr)
}
pub fn vetere(Tb: f64, Tc: f64, Pc: f64, F: f64) -> f64 {
    let tbr = Tb / Tc;
    let taub = 1.0 - Tb / Tc;
    let pc = Pc / 1E5;
    let term = taub.powf(0.38) * (pc.ln() - 0.513 + 0.5066 / pc / tbr.powi(2)) / (taub + F * (1.0 - taub.powf(0.38)) * tbr.ln());
    R * Tb * term
}
pub fn watson(T: f64, Hvap_ref: f64, T_ref: f64, Tc: f64, exponent: f64) -> f64 {
    let tr = T / Tc;
    if tr >= 1.0 { return 0.0; }
    Hvap_ref * ((1.0 - tr) / (1.0 - T_ref / Tc)).powf(exponent)
}

// ---- chemicals.interface ----
pub fn brock_bird(T: f64, Tb: f64, Tc: f64, Pc: f64) -> f64 {
    if T >= Tc { return 0.0; }
    let tc_inv = 1.0 / Tc;
    let tbr = Tb * tc_inv;
    let tr = T * tc_inv;
    let pc = Pc * 1e-5;
    let q = 0.1196 * (1.0 + tbr * (pc * (1.0 / 1.01325)).ln() / (1.0 - tbr)) - 0.279;
    pc.powf(2.0 / 3.0) * Tc.powf(1.0 / 3.0) * q * (1.0 - tr).powf(11.0 / 9.0) * 1e-3
}
pub fn pitzer_sigma(T: f64, Tc: f64, Pc: f64, omega: f64) -> f64 {
    if T >= Tc { return 0.0; }
    let tr = T / Tc;
    let pc = Pc * 1e-5;
    pc.powf(2.0 / 3.0) * Tc.powf(1.0 / 3.0) * (1.86 + 1.18 * omega) * (1.0 / 19.05)
        * ((3.75 + 0.91 * omega) / (0.291 - 0.08 * omega)).powf(2.0 / 3.0) * (1.0 - tr).powf(11.0 / 9.0) * 1e-3
}
pub fn sastri_rao(T: f64, Tb: f64, Tc: f64, Pc: f64, kind: u8) -> f64 {
    if T >= Tc { return 0.0; }
    let (k, x, y, z, m) = match kind {
        1 => (2.28, 0.25, 0.175, 0.0, 0.8),          // alcohol
        2 => (0.125, 0.50, -1.5, 1.85, 11.0 / 9.0),  // acid
        _ => (0.158, 0.50, -1.5, 1.85, 11.0 / 9.0),
    };
    let tr = T / Tc;
    let tbr = Tb / Tc;
    let pc = Pc * 1E-5;
    k * pc.powf(x) * Tb.powf(y) * Tc.powf(z) * ((1.0 - tr) / (1.0 - tbr)).powf(m) * 1e-3
}
pub fn zuo_stenby(T: f64, Tc: f64, Pc: f64, omega: f64) -> f64 {
    if T >= Tc { return 0.0; }
    let omega_1 = 0.012;
    let pc = Pc * 1e-5;
    let tr = T / Tc;
    let st1 = 40.520 * (1.0 - tr).powf(1.287);
    let st2 = 52.095 * (1.0 - tr).powf(1.21548);
    let r1 = (1.0 + 0.013_537_770_442_486_932 * st1).ln();
    let r2 = (1.0 + 0.014_154_874_587_259_097 * st2).ln();
    let sr = r1 + (omega - omega_1) * (r2 - r1) * 2.577_319_587_628_865_7;
    Tc.powf(1.0 / 3.0) * pc.powf(2.0 / 3.0) * (sr.exp() - 1.0) * 1e-3
}

// ---- chemicals.thermal_conductivity ----
pub fn sato_riedel(T: f64, MW: f64, Tb: f64, Tc: f64) -> f64 {
    let tr = T / Tc;
    let tbr = Tb / Tc;
    let mut trt = 1.0 - tr;
    if trt < 0.0 { trt = 0.0; }
    1.1053 * (3.0 + 20.0 * trt.powf(2.0 / 3.0)) * MW.powf(-0.5) / (3.0 + 20.0 * (1.0 - tbr).powf(2.0 / 3.0))
}
pub fn lakshmi_prasad(T: f64, MW: f64) -> f64 { 0.0655 - 0.0005 * T + (1.3855 - 0.00197 * T) / MW.sqrt() }
pub fn gharagheizi_liquid(T: f64, MW: f64, Tb: f64, Pc: f64, omega: f64) -> f64 {
    let m2 = MW * MW;
    let m4 = m2 * m2;
    let pc = Pc * 1E-5;
    let b = 16.0407 * MW + 2.0 * Tb - 27.9074;
    let a = 3.8588 * m4 * m4 * (1.0045 * b + 6.5152 * MW - 8.9756);
    let b_inv4 = 1.0 / (b * b * b * b);
    1E-4 * (10.0 * omega + 2.0 * (pc - T) + 4.0 + 1.908 * (Tb + 1.009 * b * b / m2) + 3.9287 * m4 * b_inv4 + a * b_inv4 * b_inv4)
}
pub fn dippr9h(ws: &[f64], ks: &[f64]) -> f64 {
    let mut kl = 0.0;
    for i in 0..ws.len() { kl += ws[i] / (ks[i] * ks[i]); }
    1.0 / kl.sqrt()
}
