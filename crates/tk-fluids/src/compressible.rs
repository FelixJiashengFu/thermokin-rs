//! `fluids.compressible` — isothermal gas pipelines and empirical gas-flow equations.
#![allow(non_snake_case)]
use std::f64::consts::PI;
use tk_core::special::lambertw_m1_neg_exp;

/// Critical (choked) downstream pressure of isothermal pipe flow.
///
/// `fluids` evaluates `P exp((D (W + 1) + L fd) / (2 D))` with
/// `W = W_{-1}(-e^y)`, `y = -(1 + L fd / D)`.  Since `W + ln(-W) = y`, the
/// exponent equals `-ln(-W)/2`, i.e. `Pcf = P / sqrt(-W)` exactly.  Using that
/// identity (and solving for `W` in log space when `e^y` would be subnormal)
/// avoids the cancellation and underflow that cost `fluids` up to ~6 digits
/// for very long pipes.
pub fn p_isothermal_critical_flow(P: f64, fd: f64, D: f64, L: f64) -> f64 {
    let w = lambertw_m1_neg_exp((-D - L * fd) / D);
    P / (-w).sqrt()
}

/// Mass flow `m` (kg/s) for given P1, P2, L, D (the mode used most often).
/// Returns NaN where fluids raises (P2 > P1 or choked flow, P2 < critical).
pub fn isothermal_gas_m(rho: f64, fd: f64, P1: f64, P2: f64, L: f64, D: f64) -> f64 {
    let pcf = p_isothermal_critical_flow(P1, fd, D, L);
    if P2 < pcf || P2 > P1 { return f64::NAN; }
    (0.0625 * PI * PI * D.powi(4) * rho / (P1 * (fd * L / D + 2.0 * (P1 / P2).ln())) * (P1 * P1 - P2 * P2)).sqrt()
}

/// Pipe length for a given mass flow.
pub fn isothermal_gas_L(rho: f64, fd: f64, P1: f64, P2: f64, D: f64, m: f64) -> f64 {
    D * (PI * PI * D.powi(4) * rho * (P1 * P1 - P2 * P2) - 32.0 * P1 * m * m * (P1 / P2).ln()) / (16.0 * P1 * fd * m * m)
}

/// Downstream pressure for a given mass flow (closed form via Lambert W_{-1},
/// evaluated in log space so long pipes do not underflow as they do in
/// `fluids`, which then falls back to a bracketed solve).
pub fn isothermal_gas_P2(rho: f64, fd: f64, P1: f64, L: f64, D: f64, m: f64) -> f64 {
    let c = fd * L / D;
    let b = (PI / 4.0 * D * D).powi(2) * rho;
    let m2 = m * m;
    // arg = -(B P1/m^2) exp(C - B P1/m^2)  =>  ln(-arg) = ln(B P1/m^2) + C - B P1/m^2
    let y = (b * P1 / m2).ln() + c - b * P1 / m2;
    let la = lambertw_m1_neg_exp(y);
    let p2 = P1 / ((-c * m2 + la * m2 + b * P1) / m2 / 2.0).exp();
    if p2.is_finite() && p2 < P1 { p2 } else { f64::NAN }
}

pub enum Unknown { Q, D, P1, P2, L }

#[allow(clippy::too_many_arguments)]
fn gas_eq(c1: f64, c2: f64, c3: f64, c4: f64, c5: f64, SG: f64, Tavg: f64, L: f64, D: f64, P1: f64, P2: f64, Q: f64, Ts: f64, Ps: f64, Zavg: f64, E: f64, unk: Unknown) -> f64 {
    match unk {
        Unknown::Q => c5 * E * (Ts / Ps).powf(c1) * ((P1.powi(2) - P2.powi(2)) / (L * SG.powf(c2) * Tavg * Zavg)).powf(c3) * D.powf(c4),
        Unknown::D => (Q * (Ts / Ps).powf(-c1) * (SG.powf(-c2) * (P1.powi(2) - P2.powi(2)) / (L * Tavg * Zavg)).powf(-c3) / (E * c5)).powf(1.0 / c4),
        Unknown::P1 => (L * SG.powf(c2) * Tavg * Zavg * (D.powf(-c4) * Q * (Ts / Ps).powf(-c1) / (E * c5)).powf(1.0 / c3) + P2.powi(2)).sqrt(),
        Unknown::P2 => (-L * SG.powf(c2) * Tavg * Zavg * (D.powf(-c4) * Q * (Ts / Ps).powf(-c1) / (E * c5)).powf(1.0 / c3) + P1.powi(2)).sqrt(),
        Unknown::L => SG.powf(-c2) * (D.powf(-c4) * Q * (Ts / Ps).powf(-c1) / (E * c5)).powf(-1.0 / c3) * (P1.powi(2) - P2.powi(2)) / (Tavg * Zavg),
    }
}

#[allow(clippy::too_many_arguments)]
pub fn panhandle_a(SG: f64, Tavg: f64, L: f64, D: f64, P1: f64, P2: f64, Q: f64, Ts: f64, Ps: f64, Zavg: f64, E: f64, unk: Unknown) -> f64 {
    gas_eq(1.0788, 0.8539, 0.5394, 2.6182, 158.020_532_870_695_722_033_283_168_050_843_386_278_7, SG, Tavg, L, D, P1, P2, Q, Ts, Ps, Zavg, E, unk)
}

#[allow(clippy::too_many_arguments)]
pub fn weymouth(SG: f64, Tavg: f64, L: f64, D: f64, P1: f64, P2: f64, Q: f64, Ts: f64, Ps: f64, Zavg: f64, E: f64, unk: Unknown) -> f64 {
    gas_eq(1.0, 1.0, 0.5, 2.667, 137.329_580_994_251_254_673_217_968_461_814_309_099_2, SG, Tavg, L, D, P1, P2, Q, Ts, Ps, Zavg, E, unk)
}
