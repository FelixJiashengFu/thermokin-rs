//! `ht.conv_internal`, `ht.conv_external`, `ht.conv_free_immersed`.
#![allow(non_snake_case)]
use tk_fluids::friction::{clamond, LAMINAR_TRANSITION_PIPE};

pub fn turbulent_dittus_boelter(Re: f64, Pr: f64, heating: bool, revised: bool) -> f64 {
    let power = if heating { 0.4 } else { 0.3 };
    let m = if heating && !revised { 0.0243 } else if !heating && !revised { 0.0265 } else { 0.023 };
    m * Re.powf(0.8) * Pr.powf(power)
}
pub fn turbulent_gnielinski(Re: f64, Pr: f64, fd: f64) -> f64 {
    (fd / 8.0) * (Re - 1E3) * Pr / (1.0 + 12.7 * (fd / 8.0).powf(0.5) * (Pr.powf(2.0 / 3.0) - 1.0))
}
pub fn turbulent_churchill_zajic(Re: f64, Pr: f64, fd: f64) -> f64 {
    let pr_t = 0.85 + 0.015 / Pr;
    let nu_di = Re * (fd / 8.0) / (1.0 + 145.0 * (8.0 / fd).powf(-1.25));
    let nu_dinf = 0.07343 * Re * (Pr / pr_t).powf(1.0 / 3.0) * (fd / 8.0).powf(0.5);
    1.0 / (pr_t / Pr / nu_di + (1.0 - (pr_t / Pr).powf(2.0 / 3.0)) / nu_dinf)
}
pub fn turbulent_petukhov_kirillov_popov(Re: f64, Pr: f64, fd: f64) -> f64 {
    let c = 1.07 + 900.0 / Re - (0.63 / (1.0 + 10.0 * Pr));
    (fd / 8.0) * Re * Pr / (c + 12.7 * (fd / 8.0).powf(0.5) * (Pr.powf(2.0 / 3.0) - 1.0))
}
pub fn turbulent_martinelli(Re: f64, Pr: f64, fd: f64) -> f64 {
    Re * Pr * (fd / 8.0).powf(0.5) / 5.0 / (Pr + (1.0 + 5.0 * Pr).ln() + 0.5 * (Re * (fd / 8.0).powf(0.5) / 60.0).ln())
}
pub fn turbulent_sieder_tate(Re: f64, Pr: f64) -> f64 { 0.027 * Re.powf(0.8) * Pr.powf(1.0 / 3.0) }
pub fn turbulent_colburn(Re: f64, Pr: f64) -> f64 { 0.023 * Re.powf(0.8) * Pr.powf(1.0 / 3.0) }

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InternalMethod { Default, LaminarT, LaminarQ, ChurchillZajic, Gnielinski, PetukhovKirillovPopov, Martinelli, DittusBoelter, SiederTate, Colburn }

impl InternalMethod {
    pub fn parse(s: Option<&str>) -> Option<Self> {
        use InternalMethod::*;
        Some(match s {
            None => Default,
            Some("Laminar - constant T") => LaminarT, Some("Laminar - constant Q") => LaminarQ,
            Some("Churchill-Zajic") => ChurchillZajic, Some("Gnielinski") => Gnielinski,
            Some("Petukhov-Kirillov-Popov") => PetukhovKirillovPopov, Some("Martinelli") => Martinelli,
            Some("Dittus-Boelter") => DittusBoelter, Some("Sieder-Tate") => SiederTate, Some("Colburn") => Colburn,
            _ => return None,
        })
    }
}

/// `ht.Nu_conv_internal` (fully-developed flow; `fd` NaN means "compute from eD with Clamond").
pub fn nu_conv_internal(Re: f64, Pr: f64, eD: f64, fd: f64, m: InternalMethod) -> f64 {
    use InternalMethod::*;
    let method = if m == Default {
        if Re < LAMINAR_TRANSITION_PIPE { LaminarT } else if Pr < 0.03 { Martinelli } else { ChurchillZajic }
    } else { m };
    let fd = if fd.is_nan() { clamond(Re, eD, false) } else { fd };
    match method {
        LaminarT => 3.66,
        LaminarQ => 48.0 / 11.0,
        ChurchillZajic => turbulent_churchill_zajic(Re, Pr, fd),
        Gnielinski => turbulent_gnielinski(Re, Pr, fd),
        PetukhovKirillovPopov => turbulent_petukhov_kirillov_popov(Re, Pr, fd),
        Martinelli => turbulent_martinelli(Re, Pr, fd),
        DittusBoelter => turbulent_dittus_boelter(Re, Pr, true, true),
        SiederTate => turbulent_sieder_tate(Re, Pr),
        Colburn => turbulent_colburn(Re, Pr),
        Default => unreachable!(),
    }
}

pub fn nu_cylinder_churchill_bernstein(Re: f64, Pr: f64) -> f64 {
    0.3 + (0.62 * Re.powf(0.5) * Pr.powf(1.0 / 3.0)) / (1.0 + (0.4 / Pr).powf(2.0 / 3.0)).powf(0.25) * (1.0 + (Re / 282000.0).powf(0.625)).powf(0.8)
}
pub fn nu_cylinder_zukauskas(Re: f64, Pr: f64, Prw: f64) -> f64 {
    let (c, m) = if Re <= 40.0 { (0.75, 0.4) } else if Re < 1E3 { (0.51, 0.5) } else if Re < 2E5 { (0.26, 0.6) } else { (0.076, 0.7) };
    let n = if Pr <= 10.0 { 0.37 } else { 0.36 };
    let nu = c * Re.powf(m) * Pr.powf(n);
    if Prw.is_nan() { nu } else { nu * (Pr / Prw).powf(0.25) }
}
pub fn nu_vertical_plate_churchill(Pr: f64, Gr: f64) -> f64 {
    let ra = Pr * Gr;
    let term = 0.825 + 0.387 * ra.powf(1.0 / 6.0) * (1.0 + (Pr / 0.492).powf(-0.5625)).powf(-8.0 / 27.0);
    term * term
}
pub fn nu_sphere_churchill(Pr: f64, Gr: f64) -> f64 {
    let ra = Pr * Gr;
    2.0 + (0.589 * ra.powf(0.25) / (1.0 + (0.469 / Pr).powf(9.0 / 16.0)).powf(4.0 / 9.0)
        * (1.0 + 7.44E-8 * ra / (1.0 + (0.469 / Pr).powf(9.0 / 16.0)).powf(16.0 / 9.0)).powf(1.0 / 12.0))
}
pub fn nu_horizontal_cylinder_churchill_chu(Pr: f64, Gr: f64) -> f64 {
    let ra = Pr * Gr;
    (0.6 + 0.387 * ra.powf(1.0 / 6.0) / (1.0 + (0.559 / Pr).powf(9.0 / 16.0)).powf(8.0 / 27.0)).powi(2)
}
