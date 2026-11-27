//! Water properties needed by pyEQL's Debye–Hückel parameters:
//! IAPWS-IF97 region 1 specific volume and the IAPWS R8-97 static dielectric
//! constant. Coefficients are those of the IAPWS releases.
#![allow(non_snake_case)]

const R_KJ: f64 = 0.461526; // kJ/(kg K), IF97
const TC: f64 = 647.096;
const RHOC: f64 = 322.0;
const M_W: f64 = 18.015268;

const N1: [f64; 34] = [
    0.14632971213167, -0.84548187169114, -3.756360367204, 3.3855169168385, -0.95791963387872,
    0.15772038513228, -0.016616417199501, 0.00081214629983568, 0.00028319080123804, -0.00060706301565874,
    -0.018990068218419, -0.032529748770505, -0.021841717175414, -5.283835796993e-05, -0.00047184321073267,
    -0.00030001780793026, 4.7661393906987e-05, -4.4141845330846e-06, -7.2694996297594e-16, -3.1679644845054e-05,
    -2.8270797985312e-06, -8.5205128120103e-10, -2.2425281908e-06, -6.5171222895601e-07, -1.4341729937924e-13,
    -4.0516996860117e-07, -1.2734301741641e-09, -1.7424871230634e-10, -6.8762131295531e-19, 1.4478307828521e-20,
    2.6335781662795e-23, -1.1947622640071e-23, 1.8228094581404e-24, -9.3537087292458e-26,
];
const I1: [i32; 34] = [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 3, 3, 3, 4, 4, 4, 5, 8, 8, 21, 23, 29, 30, 31, 32];
const J1: [i32; 34] = [-2, -1, 0, 1, 2, 3, 4, 5, -9, -7, -1, 0, 1, 3, -3, 0, 1, 3, 17, -4, 0, 6, -5, -2, 10, -8, -11, -6, -29, -31, -38, -39, -40, -41];

/// Density of liquid water (IF97 region 1), kg/m³; T in K, P in MPa.
pub fn if97_region1_density(T: f64, P: f64) -> f64 {
    let tr = 1386.0 / T;
    let pr = P / 16.53;
    let a = 7.1 - pr;
    let bb = tr - 1.222;
    let mut gp = 0.0;
    for k in 0..34 {
        if I1[k] == 0 { continue; }
        gp -= N1[k] * I1[k] as f64 * a.powi(I1[k] - 1) * bb.powi(J1[k]);
    }
    let v = pr * gp * R_KJ * T / P / 1000.0; // m³/kg
    1.0 / v
}

/// Static dielectric constant (IAPWS R8-97), ρ in kg/m³.
pub fn dielectric_constant(rho: f64, T: f64) -> f64 {
    const K: f64 = 1.380658e-23;
    const NA: f64 = 6.0221367e23;
    const ALFA: f64 = 1.636e-40;
    const EPS0: f64 = 8.854187817e-12;
    const MU: f64 = 6.138e-30;
    const LI: [i32; 11] = [1, 1, 1, 2, 3, 3, 4, 5, 6, 7, 10];
    const LJ: [f64; 11] = [0.25, 1.0, 2.5, 1.5, 1.5, 2.5, 2.0, 2.0, 5.0, 0.5, 10.0];
    const NI: [f64; 12] = [0.978224486826, -0.957771379375, 0.237511794148, 0.714692244396, -0.298217036956, -0.108863472196,
        0.949327488264e-1, -0.980469816509e-2, 0.165167634970e-4, 0.937359795772e-4, -0.12317921872e-9, 0.196096504426e-2];
    let d = rho / RHOC;
    let tr = TC / T;
    let mut g = 1.0 + NI[11] * d / (TC / 228.0 / tr - 1.0).powf(1.2);
    for k in 0..11 { g += NI[k] * d.powi(LI[k]) * tr.powf(LJ[k]); }
    let A = NA * MU * MU * rho * g / M_W * 1000.0 / EPS0 / K / T;
    let B = NA * ALFA * rho / 3.0 / M_W * 1000.0 / EPS0;
    (1.0 + A + 5.0 * B + (9.0 + 2.0 * A + 18.0 * B + A * A + 10.0 * A * B + 9.0 * B * B).sqrt()) / 4.0 / (1.0 - B)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn iapws_check_values() {
        // IF97 verification: T = 300 K, P = 3 MPa → v = 0.100215168e-2 m³/kg
        assert!((1.0 / if97_region1_density(300.0, 3.0) / 0.100215168e-2 - 1.0).abs() < 1e-8);
        // R8-97 table: T = 298.15 K, ρ = 997.047 kg/m³ → ε ≈ 78.408
        let e = dielectric_constant(997.047, 298.15);
        assert!((e - 78.408).abs() < 2e-3, "{e}");
    }
}
