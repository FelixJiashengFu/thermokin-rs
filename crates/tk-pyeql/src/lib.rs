//! Rust port of the numerical kernels of pyEQL (`pyEQL.activity_correction`
//! and `pyEQL.equilibrium`, Ryan Kingsbury and contributors).
//!
//! Licence: LGPL-3.0-or-later, like pyEQL. This crate is a separate library
//! inside the workspace so the rest of thermokin-rs keeps its MIT/Apache-2.0
//! terms; it can be relinked/replaced independently.
//!
//! Units are SI-like plain floats instead of `pint` quantities:
//! temperature in K, ionic strength and molality in mol/kg, Pitzer α and b
//! in kg^0.5 mol^-0.5, β in kg/mol, C^φ in kg²/mol².
//!
//! Water density and the static dielectric constant (needed for the
//! Debye–Hückel parameters) follow pyEQL, which takes them from IAPWS-IF97
//! region 1 at 1 atm and the IAPWS (1997) dielectric-constant release, as
//! implemented by the `iapws` package.
#![allow(non_snake_case)]

pub mod water;

// pint's CODATA 2018 values, as used by pyEQL's unit registry
pub const N_A: f64 = 6.02214076e23;
pub const E_CHARGE: f64 = 1.602176634e-19;
pub const EPSILON_0: f64 = 8.854187818792247e-12;
pub const K_B: f64 = 1.380649e-23;
pub const R: f64 = 8.31446261815324;
const PI: f64 = std::f64::consts::PI;
const P_ATM_MPA: f64 = 0.101325;

/// (ρ [kg/m³], ε) of water at T and 1 atm, as used by pyEQL.
pub fn water_at_1atm(T: f64) -> (f64, f64) {
    let rho = water::if97_region1_density(T, P_ATM_MPA);
    (rho, water::dielectric_constant(rho, T))
}

/// Debye "B" parameter, kg^0.5 mol^-0.5 m^-1.
pub fn debye_parameter_B(T: f64) -> f64 {
    let (rho, eps) = water_at_1atm(T);
    (2.0 * N_A * rho * E_CHARGE * E_CHARGE / (EPSILON_0 * eps * K_B * T)).sqrt()
}

/// Debye–Hückel limiting-law constant A^γ (natural log basis), kg^0.5 mol^-0.5.
pub fn debye_parameter_activity(T: f64) -> f64 {
    let (rho, eps) = water_at_1atm(T);
    E_CHARGE.powi(3) * (2.0 * PI * N_A * rho).sqrt() / (4.0 * PI * EPSILON_0 * eps * K_B * T).powf(1.5)
}

/// Osmotic-coefficient limiting slope A^φ = A^γ / 3.
pub fn debye_parameter_osmotic(T: f64) -> f64 { debye_parameter_activity(T) / 3.0 }

/// Limiting slope for volume A^V, cm³ kg^0.5 mol^-1.5 (pyEQL's approximate
/// pressure derivatives: dε/dP = −0.01275 MPa⁻¹, compressibility 1/2.2 GPa).
pub fn debye_parameter_volume(T: f64) -> f64 {
    let (_, eps) = water_at_1atm(T);
    let dedp = -0.01275e-6; // 1/Pa
    let result = -2.0 * debye_parameter_osmotic(T) * R * T * (3.0 / eps * dedp - 1.0 / 2.2e9);
    result * 1e6
}

pub fn activity_coefficient_debyehuckel(I: f64, z: f64, T: f64) -> f64 {
    (-debye_parameter_activity(T) * z * z * I.sqrt()).exp()
}
pub fn activity_coefficient_guntelberg(I: f64, z: f64, T: f64) -> f64 {
    let s = I.sqrt();
    (-debye_parameter_activity(T) * z * z * s / (1.0 + s)).exp()
}
pub fn activity_coefficient_davies(I: f64, z: f64, T: f64) -> f64 {
    let s = I.sqrt();
    (-debye_parameter_activity(T) * z * z * (s / (1.0 + s) - 0.2 * I)).exp()
}

/// f1(x) = 2[1 − (1+x)e^{−x}]/x². Like pyEQL, returns 0 at exactly x = 0;
/// for 0 < |x| < 1 a Taylor series replaces the cancellation-prone closed form.
pub fn pitzer_f1(x: f64) -> f64 {
    if x == 0.0 { return 0.0; }
    if x.abs() < 1.0 {
        // 2 Σ_{k≥2} (−1)^k (k−1)/k! x^{k−2}
        let (mut term, mut sum) = (1.0 / 2.0, 0.0); // 1/k! with k = 2
        let mut xp = 1.0;
        for k in 2..40 {
            let kf = k as f64;
            if k > 2 { term /= kf; xp *= -x; }
            sum += (kf - 1.0) * term * xp;
        }
        return 2.0 * sum;
    }
    2.0 * (1.0 - (1.0 + x) * (-x).exp()) / (x * x)
}

/// f2(x) = −2[1 − (1 + x + x²/2)e^{−x}]/x² (0 at x = 0, series for |x| < 1).
pub fn pitzer_f2(x: f64) -> f64 {
    if x == 0.0 { return 0.0; }
    if x.abs() < 1.0 {
        // 2 Σ_{k≥3} (−1)^k (1 − k + k(k−1)/2)/k! x^{k−2}
        let mut fact = 6.0; // 3!
        let mut xp = -x; // (−1)^3 x^{1}
        let mut sum = 0.0;
        for k in 3..42 {
            let kf = k as f64;
            if k > 3 { fact *= kf; xp *= -x; }
            sum += (1.0 - kf + kf * (kf - 1.0) / 2.0) / fact * xp;
        }
        return 2.0 * sum;
    }
    -2.0 * (1.0 - (1.0 + x + x * x / 2.0) * (-x).exp()) / (x * x)
}

pub fn pitzer_B_MX(I: f64, alpha1: f64, alpha2: f64, beta0: f64, beta1: f64, beta2: f64) -> f64 {
    let s = I.sqrt();
    beta0 + beta1 * pitzer_f1(alpha1 * s) + beta2 * pitzer_f1(alpha2 * s)
}

pub fn pitzer_B_phi(I: f64, alpha1: f64, alpha2: f64, beta0: f64, beta1: f64, beta2: f64) -> f64 {
    let s = I.sqrt();
    beta0 + beta1 * (-alpha1 * s).exp() + beta2 * (-alpha2 * s).exp()
}

#[allow(clippy::too_many_arguments)]
pub fn pitzer_log_gamma(I: f64, m: f64, B_MX: f64, B_phi: f64, C_phi: f64, z_c: f64, z_a: f64, nu_c: f64, nu_a: f64, T: f64, b: f64) -> f64 {
    let s = I.sqrt();
    let first = -(z_c * z_a).abs() * debye_parameter_osmotic(T) * (s / (1.0 + b * s) + 2.0 / b * (1.0 + b * s).ln());
    let second = 2.0 * m * nu_c * nu_a / (nu_c + nu_a) * (B_MX + B_phi);
    let third = 3.0 * m * m * (nu_c * nu_a).powf(1.5) / (nu_c + nu_a) * C_phi;
    first + second + third
}

#[allow(clippy::too_many_arguments)]
pub fn activity_coefficient_pitzer(I: f64, m: f64, alpha1: f64, alpha2: f64, beta0: f64, beta1: f64, beta2: f64, C_phi: f64,
                                   z_c: f64, z_a: f64, nu_c: f64, nu_a: f64, T: f64, b: f64) -> f64 {
    let bmx = pitzer_B_MX(I, alpha1, alpha2, beta0, beta1, beta2);
    let bphi = pitzer_B_phi(I, alpha1, alpha2, beta0, beta1, beta2);
    pitzer_log_gamma(I, m, bmx, bphi, C_phi, z_c, z_a, nu_c, nu_a, T, b).exp()
}

#[allow(clippy::too_many_arguments)]
pub fn osmotic_coefficient_pitzer(I: f64, m: f64, alpha1: f64, alpha2: f64, beta0: f64, beta1: f64, beta2: f64, C_phi: f64,
                                  z_c: f64, z_a: f64, nu_c: f64, nu_a: f64, T: f64, b: f64) -> f64 {
    let s = I.sqrt();
    let bphi = pitzer_B_phi(I, alpha1, alpha2, beta0, beta1, beta2);
    let first = 1.0 - debye_parameter_osmotic(T) * (z_c * z_a).abs() * s / (1.0 + b * s);
    let second = m * 2.0 * nu_c * nu_a / (nu_c + nu_a) * bphi;
    let third = m * m * (2.0 * (nu_c * nu_a).powf(1.5) / (nu_c + nu_a)) * C_phi;
    first + second + third
}

/// Apparent molar volume, cm³/mol. β in kg/mol/dabar, C^φ in kg²/mol²/dabar,
/// V_o in cm³/mol (pyEQL conventions).
#[allow(clippy::too_many_arguments)]
pub fn apparent_volume_pitzer(I: f64, m: f64, alpha1: f64, alpha2: f64, beta0: f64, beta1: f64, beta2: f64, C_phi: f64, V_o: f64,
                              z_c: f64, z_a: f64, nu_c: f64, nu_a: f64, T: f64, b: f64) -> f64 {
    let s = I.sqrt();
    let bmx = pitzer_B_MX(I, alpha1, alpha2, beta0, beta1, beta2); // kg/mol/dabar
    let second = (nu_c + nu_a) * (z_c * z_a).abs() * (debye_parameter_volume(T) / 2.0 / b) * (1.0 + b * s).ln();
    // R T [J/mol] × kg/mol/dabar × mol/kg = J/mol/dabar; 1 J/dabar = 1e-6 m³ = 1 cm³
    let third = nu_c * nu_a * R * T * (2.0 * m * bmx + m * m * C_phi * (nu_c * nu_a).sqrt());
    V_o + second + third
}

/// pyEQL `adjust_temp_pitzer`, reproduced as written upstream:
/// c1 + c2(1/T + 1/T_ref) + c2 ln(T/T_ref) + c3(T − T_ref) + c4(T² − T_ref²) + c5(T⁻² − T_ref⁻²).
pub fn adjust_temp_pitzer(c1: f64, c2: f64, c3: f64, c4: f64, c5: f64, T: f64, T_ref: f64) -> f64 {
    c1 + c2 * (1.0 / T + 1.0 / T_ref) + c2 * (T / T_ref).ln() + c3 * (T - T_ref) + c4 * (T * T - T_ref * T_ref) + c5 * (T.powi(-2) - T_ref.powi(-2))
}

/// The six-term PHREEQC form that pyEQL's docstring cites:
/// A0 + A1(1/T − 1/T_ref) + A2 ln(T/T_ref) + A3(T − T_ref) + A4(T² − T_ref²) + A5(T⁻² − T_ref⁻²).
#[allow(clippy::too_many_arguments)]
pub fn adjust_temp_pitzer_phreeqc(a0: f64, a1: f64, a2: f64, a3: f64, a4: f64, a5: f64, T: f64, T_ref: f64) -> f64 {
    a0 + a1 * (1.0 / T - 1.0 / T_ref) + a2 * (T / T_ref).ln() + a3 * (T - T_ref) + a4 * (T * T - T_ref * T_ref) + a5 * (T.powi(-2) - T_ref.powi(-2))
}

/// Van 't Hoff: K(T) = K_ref exp(ΔH/R (1/T_ref − 1/T)), ΔH in J/mol.
pub fn adjust_temp_vanthoff(K: f64, dH: f64, T: f64, T_ref: f64) -> f64 { K * (dH / R * (1.0 / T_ref - 1.0 / T)).exp() }

/// Arrhenius: k(T) = k_ref exp(Ea/R (1/T_ref − 1/T)), Ea in J/mol.
pub fn adjust_temp_arrhenius(k: f64, Ea: f64, T: f64, T_ref: f64) -> f64 { k * (Ea / R * (1.0 / T_ref - 1.0 / T)).exp() }

/// Fraction of a polyprotic acid that has lost `n` protons at a given pH
/// (pKa values in any order; evaluated in log space to avoid underflow).
pub fn alpha(n: usize, pH: f64, pKa: &[f64]) -> Result<f64, &'static str> {
    if pKa.is_empty() { return Err("No pKa values given. Cannot calculate distribution coefficient."); }
    if pKa.len() < n { return Err("Insufficient number of pKa values given. Cannot calculate distribution coefficient."); }
    let mut pk = pKa.to_vec();
    pk.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let np = pk.len();
    let ln10 = std::f64::consts::LN_10;
    // log10 of each term
    let mut logs = Vec::with_capacity(np + 1);
    logs.push(-pH * np as f64);
    let mut cum = 0.0;
    for i in 0..np {
        cum -= pk[i];
        logs.push(cum - pH * (np - (i + 1)) as f64);
    }
    let mx = logs.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let s: f64 = logs.iter().map(|l| ((l - mx) * ln10).exp()).sum();
    Ok(((logs[n] - mx) * ln10).exp() / s)
}

/// Ionic strength ½ Σ mᵢ zᵢ².
pub fn ionic_strength(m: &[f64], z: &[f64]) -> f64 { 0.5 * m.iter().zip(z).map(|(m, z)| m * z * z).sum::<f64>() }

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn f1_f2_series_continuity() {
        for &x in &[0.9999999, 1.0000001, 0.5, 0.05, 1e-3] {
            let closed1 = 2.0 * (1.0 - (1.0 + x) * (-x as f64).exp()) / (x * x);
            let closed2 = -2.0 * (1.0 - (1.0 + x + x * x / 2.0) * (-x as f64).exp()) / (x * x);
            // the closed form itself loses ~1e-16/x² to cancellation
            let tol = 1e-15 / (x * x);
            assert!((pitzer_f1(x) - closed1).abs() < tol, "{x}");
            assert!((pitzer_f2(x) - closed2).abs() < tol, "{x}");
        }
        assert!((pitzer_f1(1e-8) - 1.0).abs() < 1e-8);
        assert!((pitzer_f2(1e-8) + 1e-8 / 3.0).abs() < 1e-16);
    }
    #[test]
    fn debye_constant_at_25c() {
        // A^γ ≈ 1.1744 kg^0.5/mol^0.5 (natural log) at 25 °C
        let a = debye_parameter_activity(298.15);
        assert!((a - 1.1744).abs() < 2e-3, "{a}");
    }
}
