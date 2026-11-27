//! `fluids.drag` — sphere drag coefficients and terminal velocity.
#![allow(non_snake_case)]

pub fn stokes(Re: f64) -> f64 { 24.0 / Re }
pub fn barati(Re: f64) -> f64 {
    let ri = 1.0 / Re;
    5.4856E9 * (4.3774E-9 * ri).tanh() + 0.0709 * (700.6574 * ri).tanh() + 0.3894 * (74.1539 * ri).tanh()
        - 0.1198 * (7429.0843 * ri).tanh() + 1.7174 * (9.9851 / (Re + 2.3384)).tanh() + 0.4744
}
pub fn barati_high(Re: f64) -> f64 {
    let re = if Re > 1e6 { 1e6 } else { Re };
    let re2 = re * re;
    let t0 = 1.0 / re;
    let t1 = re * (1.0 / 6530.0);
    let t2 = re * (1.0 / 1620.0);
    let t3 = (re2 + 10.7563).log10();
    let mut t4 = 1.0 / (re + re2);
    t4 *= t4; t4 *= t4;
    let th = re.tanh();
    8E-6 * (t1 * t1 + th - 8.0 * re.log10()) - 0.4119 * (-2.08E43 * t4).exp() - 2.1344 * (-t0 * (t3 * t3 + 9.9867)).exp()
        + 0.1357 * (-t0 * (t2 * t2 + 10370.0)).exp() - 8.5E-3 * t0 * (2.0 * th.tanh().log10() - 2825.7162) + 2.4795
}
pub fn rouse(Re: f64) -> f64 { 24.0 / Re + 3.0 / Re.sqrt() + 0.34 }
pub fn engelund_hansen(Re: f64) -> f64 { 24.0 / Re + 1.5 }
pub fn clift_gauvin(Re: f64) -> f64 { 24.0 / Re * (1.0 + 0.152 * Re.powf(0.677)) + 0.417 / (1.0 + 5070.0 * Re.powf(-0.94)) }
pub fn morsi_alexander(Re: f64) -> f64 {
    if Re < 0.1 { 24.0 / Re }
    else if Re < 1.0 { 22.73 / Re + 0.0903 / Re.powi(2) + 3.69 }
    else if Re < 10.0 { 29.1667 / Re - 3.8889 / Re.powi(2) + 1.2220 }
    else if Re < 100.0 { 46.5 / Re - 116.67 / Re.powi(2) + 0.6167 }
    else if Re < 1000.0 { 98.33 / Re - 2778.0 / Re.powi(2) + 0.3644 }
    else if Re < 5000.0 { 148.62 / Re - 4.75E4 / Re.powi(2) + 0.3570 }
    else if Re < 10000.0 { -490.546 / Re + 57.87E4 / Re.powi(2) + 0.46 }
    else { -1662.5 / Re + 5.4167E6 / Re.powi(2) + 0.5191 }
}
pub fn graf(Re: f64) -> f64 { 24.0 / Re + 7.3 / (1.0 + Re.sqrt()) + 0.25 }
pub fn flemmer_banks(Re: f64) -> f64 {
    let e = 0.383 * Re.powf(0.356) - 0.207 * Re.powf(0.396) - 0.143 / (1.0 + Re.log10().powi(2));
    24.0 / Re * 10f64.powf(e)
}
pub fn khan_richardson(Re: f64) -> f64 { (2.49 * Re.powf(-0.328) + 0.34 * Re.powf(0.067)).powf(3.18) }
pub fn swamee_ojha(Re: f64) -> f64 {
    0.5 * (16.0 * ((24.0 / Re).powf(1.6) + (130.0 / Re).powf(0.72)).powf(2.5) + 1.0 / ((40000.0 / Re).powi(2) + 1.0).sqrt().sqrt()).sqrt().sqrt()
}
pub fn yen(Re: f64) -> f64 { 24.0 / Re * (1.0 + 0.15 * Re.sqrt() + 0.017 * Re) - 0.208 / (1.0 + 1E4 * 1.0 / Re.sqrt()) }
pub fn haider_levenspiel(Re: f64) -> f64 { 24.0 / Re * (1.0 + 0.1806 * Re.powf(0.6459)) + 0.4251 / (1.0 + 6880.95 / Re) }
pub fn cheng(Re: f64) -> f64 { 24.0 / Re * (1.0 + 0.27 * Re).powf(0.43) + 0.47 * (1.0 - (-0.04 * Re.powf(0.38)).exp()) }
pub fn terfous(Re: f64) -> f64 { 2.689 + 21.683 / Re + 0.131 / Re.powi(2) - 10.616 / Re.powf(0.1) + 12.216 / Re.powf(0.2) }
pub fn mikhailov_freire(Re: f64) -> f64 {
    3808.0 * ((1617933.0 / 2030.0) + (178861.0 / 1063.0) * Re + (1219.0 / 1084.0) * Re.powi(2))
        / (681.0 * Re * ((77531.0 / 422.0) + (13529.0 / 976.0) * Re - (1.0 / 71154.0) * Re.powi(2)))
}
pub fn clift(Re: f64) -> f64 {
    let l = Re.log10();
    if Re < 0.01 { 24.0 / Re + 3.0 / 16.0 }
    else if Re < 20.0 { 24.0 / Re * (1.0 + 0.1315 * Re.powf(0.82 - 0.05 * l)) }
    else if Re < 260.0 { 24.0 / Re * (1.0 + 0.1935 * Re.powf(0.6305)) }
    else if Re < 1500.0 { 10f64.powf(1.6435 - 1.1242 * l + 0.1558 * l.powi(2)) }
    else if Re < 12000.0 { 10f64.powf(-2.4571 + 2.5558 * l - 0.9295 * l.powi(2) + 0.1049 * l.powi(3)) }
    else if Re < 44000.0 { 10f64.powf(-1.9181 + 0.6370 * l - 0.0636 * l.powi(2)) }
    else if Re < 338000.0 { 10f64.powf(-4.3390 + 1.5809 * l - 0.1546 * l.powi(2)) }
    else if Re < 400000.0 { 29.78 - 5.3 * l }
    else { 0.19 * l - 0.49 }
}
pub fn ceylan(Re: f64) -> f64 {
    1.0 - 0.5 * 0.182f64.exp() + 10.11 * Re.powf(-2.0 / 3.0) * (0.952 / Re.sqrt().sqrt()).exp()
        - 0.03859 * Re.powf(-4.0 / 3.0) * (1.30 / Re.sqrt()).exp() + 0.037E-4 * Re * (-0.125E-4 * Re).exp()
        - 0.116E-10 * Re.powi(2) * (-0.444E-5 * Re).exp()
}
pub fn almedeij(Re: f64) -> f64 {
    let phi4 = 1.0 / ((6E-17 * Re.powf(2.63)).powi(-10) + 0.2f64.powi(-10));
    let phi3 = (1.57E8 * Re.powf(-1.625)).powi(10);
    let phi2 = 1.0 / ((0.148 * Re.powf(0.11)).powi(-10) + 0.5f64.powi(-10));
    let phi1 = (24.0 * Re.powi(-1)).powi(10) + (21.0 * Re.powf(-0.67)).powi(10) + (4.0 * Re.powf(-0.33)).powi(10) + 0.4f64.powi(10);
    (1.0 / (1.0 / (phi1 + phi2) + 1.0 / phi3) + phi4).powf(0.1)
}
pub fn song_xu(Re: f64) -> f64 { 24.0 / Re * (1.0 + 0.35 * Re).powf(0.44) }

/// Identifier for a drag correlation; `Default` reproduces `drag_sphere(Method=None)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DragMethod {
    Default, Stokes, Barati, BaratiHigh, Rouse, EngelundHansen, CliftGauvin, MorsiAlexander, Graf, FlemmerBanks,
    KhanRichardson, SwameeOjha, Yen, HaiderLevenspiel, Cheng, Terfous, MikhailovFreire, Clift, Ceylan, Almedeij, SongXu,
}

impl DragMethod {
    pub fn parse(s: Option<&str>) -> Option<Self> {
        use DragMethod::*;
        Some(match s {
            None => Default, Some("Stokes") => Stokes, Some("Barati") => Barati, Some("Barati_high") => BaratiHigh,
            Some("Rouse") => Rouse, Some("Engelund_Hansen") => EngelundHansen, Some("Clift_Gauvin") => CliftGauvin,
            Some("Morsi_Alexander") => MorsiAlexander, Some("Graf") => Graf, Some("Flemmer_Banks") => FlemmerBanks,
            Some("Khan_Richardson") => KhanRichardson, Some("Swamee_Ojha") => SwameeOjha, Some("Yen") => Yen,
            Some("Haider_Levenspiel") => HaiderLevenspiel, Some("Cheng") => Cheng, Some("Terfous") => Terfous,
            Some("Mikhailov_Freire") => MikhailovFreire, Some("Clift") => Clift, Some("Ceylan") => Ceylan,
            Some("Almedeij") => Almedeij, Some("Song_Xu") => SongXu, _ => return None,
        })
    }
}

pub fn drag_sphere(Re: f64, m: DragMethod) -> f64 {
    use DragMethod::*;
    match m {
        Default => {
            if Re > 0.1 { if Re <= 212_963.268_478_127_87 { barati(Re) } else { barati_high(Re) } }
            else if Re >= 0.01 { let r = (Re - 0.01) / (0.1 - 0.01); r * barati(Re) + (1.0 - r) * stokes(Re) }
            else { stokes(Re) }
        }
        Stokes => stokes(Re), Barati => barati(Re), BaratiHigh => barati_high(Re), Rouse => rouse(Re),
        EngelundHansen => engelund_hansen(Re), CliftGauvin => clift_gauvin(Re), MorsiAlexander => morsi_alexander(Re),
        Graf => graf(Re), FlemmerBanks => flemmer_banks(Re), KhanRichardson => khan_richardson(Re), SwameeOjha => swamee_ojha(Re),
        Yen => yen(Re), HaiderLevenspiel => haider_levenspiel(Re), Cheng => cheng(Re), Terfous => terfous(Re),
        MikhailovFreire => mikhailov_freire(Re), Clift => clift(Re), Ceylan => ceylan(Re), Almedeij => almedeij(Re), SongXu => song_xu(Re),
    }
}

/// `fluids.v_terminal`: terminal settling velocity of a sphere.
/// Solves `V = sqrt(4 g D (rhop-rho) / (3 rho Cd(Re(V))))` (secant from the
/// same starting point as fluids, then a bracketed refinement).
pub fn v_terminal(D: f64, rhop: f64, rho: f64, mu: f64, m: DragMethod) -> f64 {
    let g = crate::G;
    let v_lam = g * D * D * (rhop - rho) / (18.0 * mu);
    let re_lam = crate::reynolds(v_lam, D, rho, mu);
    if re_lam < 0.01 || m == DragMethod::Stokes { return v_lam; }
    let re_almost = rho * D / mu;
    let main = 4.0 / 3.0 * g * D * (rhop - rho) / rho;
    let v_max = 1E6 / rho / D * mu;
    let err = |v: f64| v - (main / drag_sphere(re_almost * v, m)).sqrt();
    // secant (fluids.numerics.secant with default perturbation 1e-4 relative)
    let mut p0 = v_max * 1e-2;
    let mut p1 = p0 * (1.0 + 1e-4) + if p0 >= 0.0 { 1e-4 } else { -1e-4 };
    let mut q0 = err(p0);
    let mut q1 = err(p1);
    for _ in 0..100 {
        if q1 == q0 { break; }
        let p = p1 - q1 * (p1 - p0) / (q1 - q0);
        if (p - p1).abs() < 1e-12 * p.abs().max(1e-300) { return p; }
        p0 = p1; q0 = q1; p1 = p; q1 = err(p1);
        if !p1.is_finite() { break; }
    }
    // robust fallback: bracket between laminar velocity bounds
    tk_core::roots::brent(err, 1e-300, v_lam.max(v_max), 1e-15, 4.0 * f64::EPSILON, 300).unwrap_or(f64::NAN)
}
