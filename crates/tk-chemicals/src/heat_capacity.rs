//! `chemicals.heat_capacity`
#![allow(non_snake_case, clippy::too_many_arguments)]
use tk_core::R;

pub fn poling(T: f64, a: f64, b: f64, c: f64, d: f64, e: f64) -> f64 {
    R * (T * (T * (T * (T * e + d) + c) + b) + a)
}
pub fn poling_integral(T: f64, a: f64, b: f64, c: f64, d: f64, e: f64) -> f64 {
    R * (((((0.2 * e) * T + 0.25 * d) * T + c * (1.0 / 3.0)) * T + 0.5 * b) * T + a) * T
}
pub fn poling_integral_over_t(T: f64, a: f64, b: f64, c: f64, d: f64, e: f64) -> f64 {
    R * (((((0.25 * e) * T + d * (1.0 / 3.0)) * T + 0.5 * c) * T + b) * T + a * T.ln())
}

pub fn trccp(T: f64, a0: f64, a1: f64, a2: f64, a3: f64, a4: f64, a5: f64, a6: f64, a7: f64) -> f64 {
    let y = if T <= a7 { 0.0 } else { (T - a7) / (T + a6) };
    let t_inv = 1.0 / T;
    let y2 = y * y;
    let t_m_a7 = T - a7;
    if T == a7 {
        R * (a0 + (a1 * t_inv * t_inv) * (-a2 * t_inv).exp() + y2 * (a3 + a4 * y2 * y2 * y2))
    } else {
        R * (a0 + (a1 * t_inv * t_inv) * (-a2 * t_inv).exp() + y2 * (a3 + (a4 - a5 / (t_m_a7 * t_m_a7)) * y2 * y2 * y2))
    }
}

pub fn trccp_integral(T: f64, a0: f64, a1: f64, a2: f64, a3: f64, a4: f64, a5: f64, a6: f64, a7: f64, I: f64) -> f64 {
    let y = if T <= a7 { 0.0 } else { (T - a7) / (T + a6) };
    let y2 = y * y;
    let y4 = y2 * y2;
    let h = if T <= a7 { 0.0 } else {
        let first = a6 + a7;
        let one_m_y = 1.0 - y;
        let second = (2.0 * a3 + 8.0 * a4) * one_m_y.ln();
        let third = (a3 * (1.0 + 1.0 / one_m_y) + a4 * (7.0 + 1.0 / one_m_y)) * y;
        let fourth = a4 * (3.0 * y2 + 5.0 / 3.0 * y * y2 + y4 + 0.6 * y4 * y + 1.0 / 3.0 * y4 * y2);
        let fifth = 1.0 / 7.0 * (a4 - a5 / (first * first)) * y4 * y2 * y;
        first * (second + third + fourth + fifth)
    };
    (a0 + a1 * (-a2 / T).exp() / (a2 * T) + I / T + h / T) * R * T
}

pub fn trccp_integral_over_t(T: f64, a0: f64, a1: f64, a2: f64, a3: f64, a4: f64, a5: f64, a6: f64, a7: f64, J: f64) -> f64 {
    let y = if T <= a7 { 0.0 } else { (T - a7) / (T + a6) };
    let a6_inv = 1.0 / a6;
    let x3 = a7 + a6;
    let z = T * x3 / (a7 * (T + a6));
    let s = if T <= a7 { 0.0 } else {
        let a72 = a7 * a7;
        let a62_inv = a6_inv * a6_inv;
        let a7_a6 = a7 * a6_inv;
        let a7_a6_2 = a7_a6 * a7_a6;
        let a7_a6_4 = a7_a6_2 * a7_a6_2;
        let x1 = (a4 * a72 - a5) * a62_inv;
        let first = (a3 + ((a4 * a72 - a5) * a62_inv) * a7_a6_4) * a7_a6_2 * z.ln();
        let second = (a3 + a4) * ((T + a6) / x3).ln();
        let mut third = 0.0;
        let mut y_pow = 1.0;
        let mut a7_a6_pow = a7_a6_2 * a7_a6_4;
        let na7_a6_inv = -1.0 / a7_a6;
        for i in 1..8 {
            y_pow *= y;
            a7_a6_pow *= na7_a6_inv;
            third += (x1 * a7_a6_pow - a4) * y_pow / i as f64;
        }
        let fourth = -(a3 * a6_inv * x3 + a5 * y_pow / (7.0 * y * a7 * x3)) * y;
        first + second + third + fourth
    };
    let x2 = a2 / T;
    R * (J + a0 * T.ln() + a1 / (a2 * a2) * (1.0 + x2) * (-x2).exp() + s)
}

pub fn shomate(T: f64, A: f64, B: f64, C: f64, D: f64, E: f64) -> f64 {
    A + T * (B + T * (C + D * T)) + E / (T * T)
}

pub fn rowlinson_poling(T: f64, Tc: f64, omega: f64, Cpgm: f64) -> f64 {
    let tr = T / Tc;
    let om = 1.0 - tr;
    Cpgm + R * (1.586 + 0.49 / om + omega * (4.2775 + 6.3 * om.powf(1.0 / 3.0) / tr + 0.4355 / om))
}

pub fn rowlinson_bondi(T: f64, Tc: f64, omega: f64, Cpgm: f64) -> f64 {
    let tr = T / Tc;
    let om = 1.0 - tr;
    Cpgm + R * (1.45 + 0.45 / om + 0.25 * omega * (17.11 + 25.2 * om.powf(1.0 / 3.0) / tr + 1.742 / om))
}

pub fn lastovka_shaw_term_a(a: f64, cyclic_aliphatic: bool) -> f64 {
    if cyclic_aliphatic { -0.1793547 + 3.86944439 * a }
    else { 1.25 + -0.67 / (1.0 + ((a - 0.17338003) * 71.428_571_428_571_43).exp()) }
}

/// Returns J/kg/K when `mw` is NaN (matching `MW=None`), else J/mol/K.
pub fn lastovka_shaw(T: f64, a: f64, cyclic_aliphatic: bool, mw: f64) -> f64 {
    let term_a = lastovka_shaw_term_a(a, cyclic_aliphatic);
    let t_inv = 1.0 / T;
    let (b11, b12, c11, c12) = (0.73917383, 8.88308889, 1188.28051, 1813.04613);
    let (b21, b22, c21, c22) = (0.0483019, 4.35656721, 2897.01927, 5987.80407);
    let c1 = (c11 + c12 * a) * t_inv;
    let e1 = (-c1).exp();
    let x1 = 1.0 / (1.0 - e1);
    let c2 = (c21 + c22 * a) * t_inv;
    let e2 = (-c2).exp();
    let x2 = 1.0 / (1.0 - e2);
    let mut cp = term_a + (b11 + b12 * a) * (c1 * c1) * e1 * x1 * x1;
    cp += (b21 + b22 * a) * (c2 * c2) * e2 * x2 * x2;
    if mw.is_nan() { cp * 1000.0 } else { cp * mw }
}

pub fn dadgostar_shaw(T: f64, a: f64, mw: f64) -> f64 {
    let a2 = a * a;
    let first = 24.5 * (-0.3416 * a + 2.2671 * a2);
    let second = 0.1064 * a + -0.3874 * a2;
    let third = -9.8231E-05 * a + 4.182E-04 * a2;
    let cp = first + second * T + third * T * T;
    if mw.is_nan() { cp * 1000.0 } else { cp * mw }
}

pub fn zabransky_quasi_polynomial(T: f64, Tc: f64, a1: f64, a2: f64, a3: f64, a4: f64, a5: f64, a6: f64) -> f64 {
    let mut tr = T / Tc;
    if tr >= 1.0 { tr = 1.0 - 1e-15; }
    R * (a1 * (1.0 - tr).ln() + a2 / (1.0 - tr) + a3 + tr * (tr * (tr * a6 + a5) + a4))
}

pub fn zabransky_cubic(T: f64, a1: f64, a2: f64, a3: f64, a4: f64) -> f64 {
    let t = T * 1e-2;
    R * (((a4 * t + a3) * t + a2) * t + a1)
}
