//! `chemicals.viscosity`
#![allow(non_snake_case)]

pub fn viswanath_natarajan_3(T: f64, A: f64, B: f64, C: f64) -> f64 { 10f64.powf(A + B / (C - T)) }

pub fn mu_yaws(T: f64, A: f64, B: f64, C: f64, D: f64) -> f64 {
    let e = A + B / T + T * (C + D * T);
    if e > 308.0 { return 1e308; }
    10f64.powf(e)
}

pub fn ppds9(T: f64, A: f64, B: f64, C: f64, D: f64, E: f64) -> f64 {
    let term = (C - T) / (T - D);
    let term1 = if term < 0.0 { -((T - C) / (T - D)).powf(1.0 / 3.0) } else { term.powf(1.0 / 3.0) };
    let term2 = term * term1;
    let ex = (A * term1 + B * term2).exp();
    E * if ex.is_finite() { ex } else { 1e308 }
}

pub fn letsou_stiel(T: f64, MW: f64, Tc: f64, Pc: f64, omega: f64) -> f64 {
    let tr = T / Tc;
    let xi0 = (1.5174 - tr * (2.135 - 0.75 * tr)) * 1E-5;
    let xi1 = (4.2552 - tr * (7.674 - 3.4 * tr)) * 1E-5;
    let xi = 2173.424 * Tc.powf(1.0 / 6.0) / MW.sqrt() * Pc.powf(-2.0 / 3.0);
    (xi0 + omega * xi1) / xi
}

pub fn lucas(T: f64, P: f64, Tc: f64, Pc: f64, omega: f64, Psat: f64, mu_l: f64) -> f64 {
    let tr = (T / Tc).min(1.0);
    let c = tr * (tr * (tr * (tr * (tr * (tr * (15.6719 * tr - 59.8127) + 96.1209) - 84.8291) + 44.1706) - 13.404) + 2.1616) - 0.07921;
    let d = 0.3257 * (1.0039 - tr.powf(2.573)).powf(-0.2906) - 0.2086;
    let a = 0.9991 - 4.674E-4 / (1.0523 * tr.powf(-0.03877) - 1.0513);
    let mut dpr = (P - Psat) / Pc;
    if dpr < 0.0 { dpr = 0.0; }
    (1.0 + d * (dpr * (1.0 / 2.118)).powf(a)) / (1.0 + c * omega * dpr) * mu_l
}

pub fn yoon_thodos(T: f64, Tc: f64, Pc: f64, MW: f64) -> f64 {
    let tr = T / Tc;
    let xi = 2173.4241 * Tc.powf(1.0 / 6.0) / MW.sqrt() * Pc.powf(-2.0 / 3.0);
    (1.0 + 46.1 * tr.powf(0.618) - 20.4 * (-0.449 * tr).exp() + 19.4 * (-4.058 * tr).exp()) / (1E8 * xi)
}

pub fn stiel_thodos(T: f64, Tc: f64, Pc: f64, MW: f64) -> f64 {
    let pc = Pc * (1.0 / 101325.0);
    let tr = T / Tc;
    let xi = Tc.powf(1.0 / 6.0) / (MW.sqrt() * pc.powf(2.0 / 3.0));
    let mu = if tr > 1.5 { 17.78E-5 * (4.58 * tr - 1.67).powf(0.625) / xi } else { 34E-5 * tr.powf(0.94) / xi };
    mu * 1e-3
}

pub fn herning_zipperer(zs: &[f64], mus: &[f64], mws: &[f64]) -> f64 {
    let (mut k, mut den) = (0.0, 0.0);
    for i in 0..zs.len() { let v = zs[i] * mws[i].sqrt(); k += v * mus[i]; den += v; }
    k / den
}

pub fn wilke(ys: &[f64], mus: &[f64], mws: &[f64]) -> f64 {
    let n = ys.len();
    let mut tot = 0.0;
    for i in 0..n {
        let mut s = 0.0;
        for j in 0..n {
            let phi = (1.0 + (mus[i] / mus[j]).powf(0.5) * (mws[j] / mws[i]).powf(0.25)).powf(2.0)
                / (8.0 * (1.0 + mws[i] / mws[j])).powf(0.5);
            s += ys[j] * phi;
        }
        tot += ys[i] * mus[i] / s;
    }
    tot
}
