//! `ht.hx` — effectiveness-NTU relations and LMTD.
#![allow(non_snake_case)]
use tk_core::quad::integrate;
use tk_core::special::bessel_i0;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HxType { Counterflow, Parallel, ShellTube(u32), Crossflow, CrossflowApprox, CrossflowMixedCmin, CrossflowMixedCmax, Boiler }

impl HxType {
    pub fn parse(s: &str, n_shell_tube: Option<u32>) -> Option<Self> {
        Some(match s {
            "counterflow" => HxType::Counterflow,
            "parallel" => HxType::Parallel,
            "S&T" => HxType::ShellTube(n_shell_tube.unwrap_or(1)),
            "crossflow" => HxType::Crossflow,
            "crossflow approximate" => HxType::CrossflowApprox,
            "crossflow, mixed Cmin" => HxType::CrossflowMixedCmin,
            "crossflow, mixed Cmax" => HxType::CrossflowMixedCmax,
            "boiler" | "condenser" => HxType::Boiler,
            _ => return None,
        })
    }
}

/// Exact effectiveness of a crossflow exchanger with both streams unmixed
/// (Triboix 2009 integral form, as in `ht`), via composite Gauss–Legendre.
fn crossflow_unmixed(ntu: f64, cr: f64) -> f64 {
    let t0 = 1.0 / (4.0 * cr * ntu);
    let upper = 2.0 * ntu * cr.sqrt();
    let integrand = |v: f64| { let x0 = v * v * t0; (1.0 + ntu - x0) * (-x0).exp() * v * bessel_i0(v) };
    let panels = (upper / 2.0).ceil().max(1.0) as usize;
    let int_term = integrate(integrand, 0.0, upper, panels.min(400));
    let crntu = cr * ntu;
    1.0 / cr - (-crntu).exp() / (2.0 * crntu * crntu) * int_term
}

pub fn effectiveness_from_ntu(ntu: f64, cr: f64, t: HxType) -> f64 {
    if cr > 1.0 { return f64::NAN; }
    match t {
        HxType::Counterflow => if cr < 1.0 { (1.0 - (-ntu * (1.0 - cr)).exp()) / (1.0 - cr * (-ntu * (1.0 - cr)).exp()) } else { ntu / (1.0 + ntu) },
        HxType::Parallel => (1.0 - (-ntu * (1.0 + cr)).exp()) / (1.0 + cr),
        HxType::ShellTube(shells) => {
            let ntu = ntu / shells as f64;
            let x0 = (1.0 + cr * cr).sqrt();
            let x1 = (-ntu * x0).exp();
            let mut e = 2.0 / (1.0 + cr + x0 * (1.0 + x1) / (1.0 - x1));
            if shells > 1 {
                let term = ((1.0 - e * cr) / (1.0 - e)).powf(shells as f64);
                e = (term - 1.0) / (term - cr);
            }
            e
        }
        HxType::Crossflow => crossflow_unmixed(ntu, cr),
        HxType::CrossflowApprox => 1.0 - (1.0 / cr * ntu.powf(0.22) * ((-cr * ntu.powf(0.78)).exp() - 1.0)).exp(),
        HxType::CrossflowMixedCmin => 1.0 - (-1.0 / cr * (1.0 - (-cr * ntu).exp())).exp(),
        HxType::CrossflowMixedCmax => (1.0 / cr) * (1.0 - (-cr * (1.0 - (-ntu).exp())).exp()),
        HxType::Boiler => 1.0 - (-ntu).exp(),
    }
}

/// Inverse of [`effectiveness_from_ntu`]; NaN where `ht` raises (effectiveness not attainable).
pub fn ntu_from_effectiveness(eff: f64, cr: f64, t: HxType) -> f64 {
    if cr > 1.0 { return f64::NAN; }
    match t {
        HxType::Counterflow => if cr < 1.0 { 1.0 / (cr - 1.0) * ((eff - 1.0) / (eff * cr - 1.0)).ln() } else { eff / (1.0 - eff) },
        HxType::Parallel => if eff * (1.0 + cr) > 1.0 { f64::NAN } else { -(1.0 - eff * (1.0 + cr)).ln() / (1.0 + cr) },
        HxType::ShellTube(shells) => {
            let s = shells as f64;
            let f = ((eff * cr - 1.0) / (eff - 1.0)).powf(1.0 / s);
            let e1 = (f - 1.0) / (f - cr);
            let e = (2.0 / e1 - (1.0 + cr)) / (1.0 + cr * cr).sqrt();
            if (e - 1.0) / (e + 1.0) <= 0.0 { return f64::NAN; }
            s * (-(1.0 + cr * cr).powf(-0.5) * ((e - 1.0) / (e + 1.0)).ln())
        }
        HxType::CrossflowApprox | HxType::Crossflow => {
            let g = |n: f64| effectiveness_from_ntu(n, cr, HxType::CrossflowApprox) - eff;
            let approx = tk_core::roots::brent(g, 1e-7, 1e5, 1e-14, 4.0 * f64::EPSILON, 400).unwrap_or(f64::NAN);
            if t == HxType::CrossflowApprox { return approx; }
            let h = |n: f64| crossflow_unmixed(n, cr) - eff;
            let (mut lo, mut hi) = (approx * 0.5, approx * 2.0);
            let mut k = 0;
            while h(lo) > 0.0 && k < 60 { lo *= 0.5; k += 1; }
            k = 0;
            while h(hi) < 0.0 && k < 60 { hi *= 2.0; k += 1; }
            tk_core::roots::brent(h, lo, hi, 1e-14, 4.0 * f64::EPSILON, 400).unwrap_or(f64::NAN)
        }
        HxType::CrossflowMixedCmin => if cr * (1.0 - eff).ln() < -1.0 { f64::NAN } else { -1.0 / cr * (cr * (1.0 - eff).ln() + 1.0).ln() },
        HxType::CrossflowMixedCmax => if 1.0 / cr * (1.0 - eff * cr).ln() < -1.0 { f64::NAN } else { -(1.0 + 1.0 / cr * (1.0 - eff * cr).ln()).ln() },
        HxType::Boiler => -(1.0 - eff).ln(),
    }
}

pub fn lmtd(Thi: f64, Tho: f64, Tci: f64, Tco: f64, counterflow: bool) -> f64 {
    let (d1, d2) = if counterflow { (Thi - Tco, Tho - Tci) } else { (Thi - Tci, Tho - Tco) };
    let ratio = d2 / d1;
    if ratio <= 0.0 || ratio == 1.0 { return if counterflow { d1 } else { 0.0 }; }
    (d2 - d1) / (d2 / d1).ln()
}

pub fn f_lmtd_fakheri(Thi: f64, Tho: f64, Tci: f64, Tco: f64, shells: f64) -> f64 {
    let r = (Thi - Tho) / (Tco - Tci);
    let p = (Tco - Tci) / (Thi - Tci);
    if r == 1.0 {
        let w2 = (shells - shells * p) / (shells - shells * p + p);
        return (2f64.sqrt() * (1.0 - w2) / w2) / ((w2 / (1.0 - w2) + 2f64.powf(-0.5)) / (w2 / (1.0 - w2) - 2f64.powf(-0.5))).ln();
    }
    let w = ((1.0 - p * r) / (1.0 - p)).powf(1.0 / shells);
    let s = (r * r + 1.0).sqrt() / (r - 1.0);
    s * w.ln() / ((1.0 + w - s + s * w) / (1.0 + w + s - s * w)).ln()
}
