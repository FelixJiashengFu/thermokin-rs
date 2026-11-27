//! `fluids.friction` — Darcy friction factor correlations.
#![allow(non_snake_case)]
use std::f64::consts::PI;
use tk_core::special::lambertw0;

pub const LAMINAR_TRANSITION_PIPE: f64 = 2040.0;

pub fn friction_laminar(Re: f64) -> f64 { 64.0 / Re }
pub fn blasius(Re: f64) -> f64 { 0.3164 / Re.sqrt().sqrt() }

pub fn clamond(Re: f64, eD: f64, fast: bool) -> f64 {
    let x1 = eD * Re * 0.123_968_186_335_417_546_016_085_826_165_485_838_269_9;
    let x2 = Re.ln() - 0.779_397_488_455_681_940_644_113_970_165_377_673_170_5;
    let mut f = x2 - 0.2;
    let mut x1f = x1 + f;
    let mut x1f1 = 1.0 + x1f;
    let mut e = (x1f.ln() - 0.2) / x1f1;
    f = f - (x1f1 + 0.5 * e) * e * x1f / (x1f1 + e * (1.0 + (1.0 / 3.0) * e));
    if !fast {
        x1f = x1 + f;
        x1f1 = 1.0 + x1f;
        e = (x1f.ln() + f - x2) / x1f1;
        let b = x1f1 + e * (1.0 + 1.0 / 3.0 * e);
        f = b / (b * f - ((x1f1 + 0.5 * e) * e * x1f));
        return 1.325_474_527_619_599_502_640_416_597_148_504_422_899 * (f * f);
    }
    1.325_474_527_619_599_502_640_416_597_148_504_422_899 / (f * f)
}

/// Exact Colebrook solution via the Lambert W function (as `fluids.Colebrook`
/// with `tol=None`); falls back to a Newton solve of the implicit equation if
/// the closed form overflows.
pub fn colebrook(Re: f64, eD: f64) -> f64 {
    let ed_re = eD * Re;
    let sub = 0.158_727_639_243_821_55 * 10f64.powf(0.107_677_398_514_051_89 * ed_re) * Re * Re;
    if sub.is_finite() {
        let lt = lambertw0(1.151_292_546_497_022_950_546_806_896_454_654_633_998_870_849_609_375 * sub.sqrt());
        let den = 2.302_585_092_994_045_901_093_613_792_909_309_267_997_741_699_218_75 * ed_re - 18.574 * lt;
        return 457.280_064_632_943_719_971_081_009_134_650_230_407_714_843_75 / (den * den);
    }
    // Implicit form in x = 1/sqrt(fd): x + 2 log10(eD/3.7 + 2.51 x / Re) = 0
    let mut x = 1.0 / clamond(Re, eD, false).sqrt();
    for _ in 0..50 {
        let a = eD * 0.270_270_270_270_270_23 + 2.51 / Re * x;
        let g = x + 2.0 * a.log10();
        let dg = 1.0 + 2.0 / std::f64::consts::LN_10 * (2.51 / Re) / a;
        let dx = g / dg;
        x -= dx;
        if dx.abs() < 1e-15 * x.abs() { break; }
    }
    1.0 / (x * x)
}

pub fn swamee_jain_1976(Re: f64, eD: f64) -> f64 {
    let term = -4.0 * ((6.97 / Re).powf(0.9) + eD * (1.0 / 3.7)).log10();
    4.0 / (term * term)
}
pub fn churchill_1977(Re: f64, eD: f64) -> f64 {
    let a3 = (37530.0 / Re).powi(16);
    let a2 = (2.457 * ((7.0 / Re).powf(0.9) + 0.27 * eD).ln()).powi(16);
    let ff = 2.0 * ((8.0 / Re).powi(12) + 1.0 / (a2 + a3).powf(1.5)).powf(1.0 / 12.0);
    4.0 * ff
}
pub fn haaland(Re: f64, eD: f64) -> f64 {
    let term = -3.6 * (6.9 / Re + (eD * (1.0 / 3.7)).powf(1.11)).log10();
    4.0 / (term * term)
}
pub fn serghides_1(Re: f64, eD: f64) -> f64 {
    let a = -2.0 * (eD * (1.0 / 3.7) + 12.0 / Re).log10();
    let b = -2.0 * (eD * (1.0 / 3.7) + 2.51 * a / Re).log10();
    let c = -2.0 * (eD * (1.0 / 3.7) + 2.51 * b / Re).log10();
    let bma = b - a;
    let term = a - bma * bma / (c - 2.0 * b + a);
    1.0 / (term * term)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FrictionMethod { Clamond, Colebrook, SwameeJain1976, Churchill1977, Haaland, Serghides1, Blasius, Laminar }

impl FrictionMethod {
    pub fn parse(s: Option<&str>) -> Option<Self> {
        Some(match s {
            None | Some("Clamond") => FrictionMethod::Clamond,
            Some("Colebrook") => FrictionMethod::Colebrook,
            Some("Swamee_Jain_1976") => FrictionMethod::SwameeJain1976,
            Some("Churchill_1977") => FrictionMethod::Churchill1977,
            Some("Haaland") => FrictionMethod::Haaland,
            Some("Serghides_1") => FrictionMethod::Serghides1,
            Some("Blasius") => FrictionMethod::Blasius,
            Some("laminar") => FrictionMethod::Laminar,
            _ => return None,
        })
    }
}

/// `fluids.friction_factor` (Darcy), switching to laminar below Re = 2040.
pub fn friction_factor(Re: f64, eD: f64, method: FrictionMethod, darcy: bool) -> f64 {
    let f = if Re < LAMINAR_TRANSITION_PIPE || method == FrictionMethod::Laminar { friction_laminar(Re) } else {
        match method {
            FrictionMethod::Clamond => clamond(Re, eD, false),
            FrictionMethod::Colebrook => colebrook(Re, eD),
            FrictionMethod::SwameeJain1976 => swamee_jain_1976(Re, eD),
            FrictionMethod::Churchill1977 => churchill_1977(Re, eD),
            FrictionMethod::Haaland => haaland(Re, eD),
            FrictionMethod::Serghides1 => serghides_1(Re, eD),
            FrictionMethod::Blasius => blasius(Re),
            FrictionMethod::Laminar => unreachable!(),
        }
    };
    if darcy { f } else { f / 4.0 }
}

/// `fluids.one_phase_dP`: frictional pressure drop of single-phase pipe flow.
pub fn one_phase_dP(m: f64, rho: f64, mu: f64, D: f64, roughness: f64, L: f64, method: FrictionMethod) -> f64 {
    let v = m / (0.25 * PI * D * D * rho);
    let re = crate::reynolds(v, D, rho, mu);
    let fd = friction_factor(re, roughness / D, method, true);
    fd * L / D * (0.5 * rho * v * v)
}
