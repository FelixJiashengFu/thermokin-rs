//! Phase equilibrium and state solvers: saturation at T (Akasaka 2008) and at
//! p, density at (T, p), and the (p, h) / (p, s) flashes.
#![allow(non_snake_case)]

use crate::eos::{Fluid, Props};
use tk_core::roots::newton_bracketed;

/// Saturated liquid / vapour pair at one temperature.
#[derive(Clone, Copy, Debug)]
pub struct Sat {
    pub T: f64,
    pub p: f64,
    pub rhoL: f64,
    pub rhoV: f64,
    pub iterations: usize,
    /// h_V − h_L, J/mol (residual parts only; from the last iterate)
    pub dh: f64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Phase {
    Liquid,
    Gas,
    /// let the solver decide (saturation pressure test below T_c)
    Auto,
}

impl Fluid {
    #[inline]
    fn jk(&self, delta: f64, tau: f64) -> (f64, f64, f64, f64, f64, f64) {
        let ar = self.alphar(delta, tau);
        let J = delta * (1.0 + delta * ar.a_d);
        let Jd = 1.0 + 2.0 * delta * ar.a_d + delta * delta * ar.a_dd;
        let K = delta * ar.a_d + ar.a + delta.ln();
        let Kd = 2.0 * ar.a_d + delta * ar.a_dd + 1.0 / delta;
        (J, Jd, K, Kd, ar.a_t, ar.a_d)
    }

    fn check_sat(&self) -> Result<(), String> {
        if self.pseudo_pure {
            return Err(format!("{} is a pseudo-pure mixture: it has bubble and dew lines, not a Maxwell saturation curve", self.name));
        }
        Ok(())
    }

    /// Saturation at temperature T: equal pressure and Gibbs energy in both
    /// phases, solved with Akasaka's Newton scheme on (δ_L, δ_V) starting from
    /// the fluid's ancillary curves (or from `guess`).
    pub fn saturation_T_from(&self, T: f64, guess: Option<(f64, f64)>) -> Result<Sat, String> {
        self.check_sat()?;
        if !(T >= self.T_min * 0.999 && T < self.T_sat_max) {
            return Err(format!("T = {T} K is outside the saturation range [{}, {}) K", self.T_min, self.T_sat_max));
        }
        if let Some(g) = guess {
            if let Ok(s) = self.akasaka(T, g) { return Ok(s); }
        }
        if let Some((_, l, v)) = &self.sa {
            if let (Some(l), Some(v)) = (l.eval(T), v.eval(T)) {
                if let Ok(s) = self.akasaka(T, (l, v)) { return Ok(s); }
            }
        }
        let anc = (self.anc_rhoL.eval(T), self.anc_rhoV.eval(T));
        if anc.0.is_finite() && anc.1.is_finite() && anc.0 > anc.1 && anc.1 > 0.0 {
            if let Ok(s) = self.akasaka(T, anc) { return Ok(s); }
        }
        // low-temperature fallback: liquid at p ≈ 0, vapour from the
        // ideal-gas fugacity balance ln δ_V = ln δ_L + αʳ_L + Z_L − 1
        let tau = self.T_r / T;
        let mut rl = if anc.0.is_finite() && anc.0 > 0.0 { anc.0 } else { 3.0 * self.rho_c };
        for _ in 0..100 {
            let (pp, dp) = self.p_and_dpdrho(T, rl);
            if !(dp > 0.0) { rl *= 1.02; continue; }
            let step = pp / dp;
            let next = (rl - step).max(0.8 * rl).min(1.2 * rl);
            if ((next - rl) / rl).abs() < 1e-12 { rl = next; break; }
            rl = next;
        }
        let ar = self.alphar(rl / self.rho_r, tau);
        let zl = 1.0 + rl / self.rho_r * ar.a_d;
        let rv = rl * (ar.a + zl - 1.0).exp();
        let res = self.akasaka(T, (rl, rv));
        if res.is_err() && T > 0.999 * self.T_sat_max {
            // within 0.1 % of T_c the Newton system is nearly singular; fall back
            // on the superancillary itself (CoolProp's default answer there)
            if let Some((ps, l, v)) = &self.sa {
                if let (Some(p), Some(l), Some(v)) = (ps.eval(T), l.eval(T), v.eval(T)) {
                    let tau = self.T_r / T;
                    let (aL, aV) = (self.alphar(l / self.rho_r, tau), self.alphar(v / self.rho_r, tau));
                    let dh = self.R * T * (tau * (aV.a_t - aL.a_t) + v / self.rho_r * aV.a_d - l / self.rho_r * aL.a_d);
                    return Ok(Sat { T, p, rhoL: l, rhoV: v, iterations: 0, dh });
                }
            }
        }
        res
    }

    fn akasaka(&self, T: f64, guess: (f64, f64)) -> Result<Sat, String> {
        let tau = self.T_r / T;
        let (mut dL, mut dV) = (guess.0 / self.rho_r, guess.1 / self.rho_r);
        if !(dL.is_finite() && dV.is_finite() && dL > dV && dV > 0.0) {
            return Err(format!("invalid saturation guess at T = {T} K"));
        }
        for it in 1..=100 {
            let (JL, JdL, KL, KdL, atL, adL) = self.jk(dL, tau);
            let (JV, JdV, KV, KdV, atV, adV) = self.jk(dV, tau);
            let det = JdV * KdL - JdL * KdV;
            // Newton steps, applied multiplicatively (ln δ updates) so the
            // vapour density can fall by many decades at low T without going negative
            let rL = ((KV - KL) * JdV - (JV - JL) * KdV) / det / dL;
            let rV = ((KV - KL) * JdL - (JV - JL) * KdL) / det / dV;
            if !(rL.is_finite() && rV.is_finite()) { break; }
            // converged: Newton steps at the 1e-12 level (low T, where J_L is
            // rounding-limited), or residuals at rounding level (near T_c,
            // where the Jacobian is nearly singular and steps are noisy)
            let steps_small = rL.abs() < 1e-12 && rV.abs() < 1e-12;
            let resid_small = (KV - KL).abs() < 1e-12 && (JV - JL).abs() < 1e-12 * JV.abs();
            if steps_small || resid_small {
                let (rhoL, rhoV) = if steps_small { (dL * (1.0 + rL) * self.rho_r, dV * (1.0 + rV) * self.rho_r) } else { (dL * self.rho_r, dV * self.rho_r) };
                if (rhoL - rhoV).abs() < 1e-6 * rhoL {
                    return Err(format!("saturation at T = {T} K collapsed to the trivial solution"));
                }
                // vapour-side pressure ρ_r R T J_V (from this iterate; the final
                // step is ≤ 1e-12): the liquid side cancels to Z_L ≪ 1 at low T
                let dh = self.R * T * (tau * (atV - atL) + dV * adV - dL * adL);
                return Ok(Sat { T, p: self.rho_r * self.R * T * JV, rhoL, rhoV, iterations: it, dh });
            }
            let (mut sL, mut sV) = (rL.clamp(-0.25, 0.25), rV.clamp(-30.0, 3.0));
            let lin = |r: f64| if r.abs() < 1e-3 { 1.0 + r } else { r.exp() };
            let mut k = 0;
            while dL * lin(sL) <= dV * lin(sV) && k < 40 { sL *= 0.5; sV *= 0.5; k += 1; }
            dL *= lin(sL);
            dV *= lin(sV);
        }
        Err(format!("saturation at T = {T} K did not converge"))
    }

    pub fn saturation_T(&self, T: f64) -> Result<Sat, String> {
        self.saturation_T_from(T, None)
    }

    /// Saturation at pressure p: Newton on ln p_sat(T) − ln p with the
    /// Clapeyron slope, bracketed between the triple point and T_c.
    pub fn saturation_P(&self, p: f64) -> Result<Sat, String> {
        self.check_sat()?;
        if !(p > 0.0 && p < self.p_sat_max) {
            return Err(format!("p = {p} Pa is outside the saturation range (0, {}) Pa", self.p_sat_max));
        }
        // ancillary inverse for the starting temperature
        let lnp = p.ln();
        let Tlo = self.T_min;
        let Thi = self.T_sat_max * (1.0 - 1e-9);
        let sa_T = self.sa.as_ref().and_then(|(ps, _, _)| {
            let (a, b) = ps.range()?;
            tk_core::roots::brent(|T| ps.eval(T).unwrap_or(f64::NAN).ln() - lnp, a, b, 1e-12, 1e-15, 200).ok()
        });
        let T0 = sa_T.unwrap_or_else(|| tk_core::roots::brent(|T| self.anc_p.eval(T).ln() - lnp, Tlo * 0.999, Thi, 1e-12, 1e-14, 200).unwrap_or(0.5 * (Tlo + Thi)));
        let mut last: Option<(f64, f64)> = None;
        let sat_at = |T: f64, last: &mut Option<(f64, f64)>| -> Result<(Sat, f64), String> {
            let s = self.saturation_T_from(T, *last).or_else(|_| self.saturation_T(T))?;
            *last = Some((s.rhoL, s.rhoV));
            // Clapeyron: dp/dT = Δh / (T Δv)
            let dv = 1.0 / s.rhoV - 1.0 / s.rhoL;
            Ok((s, s.dh / (T * dv)))
        };
        let mut T = T0.max(Tlo).min(Thi);
        let mut best: Option<Sat> = None;
        let (mut lo, mut hi) = (Tlo, Thi);
        for _ in 0..60 {
            let (s, dpdT) = sat_at(T, &mut last)?;
            let f = s.p.ln() - lnp;
            // |Δln p| < 1e-13 pins T to ~1e-14 relative
            if f.abs() < 1e-13 { return Ok(s); }
            if f > 0.0 { hi = T } else { lo = T }
            best = Some(s);
            let mut Tn = T - f * s.p / dpdT;
            if !(Tn > lo && Tn < hi) { Tn = 0.5 * (lo + hi); }
            if (Tn - T).abs() <= 1e-14 * T {
                let (s, _) = sat_at(Tn, &mut last)?;
                return Ok(s);
            }
            T = Tn;
        }
        best.ok_or_else(|| "saturation_P failed".into()).and_then(|s| if ((s.p / p) - 1.0).abs() < 1e-10 { Ok(s) } else { Err(format!("saturation at p = {p} Pa did not converge")) })
    }

    /// Safeguarded Newton on p(ρ) = p. Invariant: p(lo) < p < p(hi) (lo may
    /// be 0, hi may be ∞). Converges quadratically; stops once the step is
    /// below 1e-13 relative.
    fn newton_rho(&self, T: f64, p: f64, mut lo: f64, mut hi: f64, x0: f64) -> Result<f64, String> {
        let mut x = if x0 > lo && x0 < hi { x0 } else if hi.is_finite() { 0.5 * (lo + hi) } else { 2.0 * lo.max(p / (self.R * T)) };
        for _ in 0..100 {
            let (pp, dp) = self.p_and_dpdrho(T, x);
            let f = pp - p;
            if f == 0.0 { return Ok(x); }
            if !f.is_finite() { return Err(format!("non-finite pressure at T = {T} K, rho = {x}")); }
            if f > 0.0 { hi = x } else { lo = x }
            let mut xn = if dp > 0.0 { x - f / dp } else { f64::NAN };
            if !(xn > lo && xn < hi) {
                xn = if hi.is_finite() { 0.5 * (lo + hi) } else { 2.0 * x };
            }
            if (xn - x).abs() <= 1e-13 * x { return Ok(xn); }
            x = xn;
        }
        Err(format!("density solve at T = {T} K, p = {p} Pa did not converge"))
    }

    /// Density at (T, p). Below T_c the phase is decided by comparing p with
    /// the saturation pressure (the superancillary screens it; the exact
    /// Maxwell solve is only needed within 1e-6 of the saturation line),
    /// unless `phase` forces one.
    pub fn rho_TP(&self, T: f64, p: f64, phase: Phase) -> Result<f64, String> {
        if !(T > 0.0 && p > 0.0) { return Err(format!("invalid state T = {T}, p = {p}")); }
        let rho_ig = p / (self.R * T);
        let sub = T < self.T_sat_max && T >= self.T_min * 0.999;
        // (ρ_V, ρ_L, threshold pressures, exact?) from the cheapest reliable source
        let mut bounds: Option<(f64, f64, f64, f64)> = None;
        if sub && !self.pseudo_pure {
            if let Some((ps, l, v)) = &self.sa {
                if let (Some(psa), Some(l), Some(v)) = (ps.eval(T), l.eval(T), v.eval(T)) {
                    if (p / psa - 1.0).abs() > 1e-6 && l > v { bounds = Some((v, l, psa, psa)); }
                }
            }
            if bounds.is_none() {
                let s = self.saturation_T(T)?;
                bounds = Some((s.rhoV, s.rhoL, s.p, s.p));
            }
        } else if sub {
            let pdew = self.anc_p.eval(T);
            let pbub = self.anc_pL.as_ref().map(|a| a.eval(T)).unwrap_or(pdew);
            bounds = Some((self.anc_rhoV.eval(T), self.anc_rhoL.eval(T), pdew, pbub));
        }
        let phase = match (phase, bounds) {
            (Phase::Auto, Some((_, _, pdew, pbub))) => {
                if p < pdew { Phase::Gas } else if p >= pbub { Phase::Liquid } else {
                    return Err(format!("{}: (T = {T} K, p = {p} Pa) lies between the dew and bubble lines", self.name));
                }
            }
            (ph, _) => ph,
        };
        match (phase, bounds) {
            (Phase::Gas, Some((rv, ..))) => {
                let (pv, _) = self.p_and_dpdrho(T, rv);
                // allow a rounding-level overshoot of the saturation pressure
                if p > pv * (1.0 + 1e-9) { return Err(format!("p = {p} Pa is above the vapour limit {pv} Pa: no gas root at T = {T} K")); }
                let hi = if p >= pv { rv * (1.0 + 1e-6) } else { rv };
                self.newton_rho(T, p, 0.0, hi, rho_ig.min(0.5 * (rho_ig + hi)))
            }
            (Phase::Liquid, Some((_, rl, _, pbub))) => {
                if p < pbub * (1.0 - 1e-9) && !self.pseudo_pure {
                    return Err(format!("p = {p} Pa is below p_sat = {pbub} Pa: no liquid root at T = {T} K"));
                }
                // walk down from the saturated (or ancillary) liquid density until
                // p(lo) < p, staying on the mechanically stable branch
                let mut lo = rl;
                let mut step = if self.pseudo_pure { 2e-3 } else { 1e-9 };
                let (mut fl, mut dl) = (f64::NAN, f64::NAN);
                for _ in 0..80 {
                    let (pp, d) = self.p_and_dpdrho(T, lo);
                    fl = pp - p;
                    dl = d;
                    if !(dl > 0.0) { return Err(format!("no stable liquid root at T = {T} K, p = {p} Pa")); }
                    if fl < 0.0 { break; }
                    lo *= 1.0 - step;
                    step = (step * 4.0).min(2e-3);
                }
                if !(fl < 0.0) { return Err(format!("no stable liquid root at T = {T} K, p = {p} Pa")); }
                // near T_c the liquid is very compressible: keep the first guess modest
                let x0 = (lo - fl / dl).min(1.5 * lo);
                self.newton_rho(T, p, lo, f64::INFINITY, x0)
            }
            _ => {
                // supercritical: p(ρ) is monotone in ρ
                self.newton_rho(T, p, 0.0, f64::INFINITY, rho_ig).or_else(|_| {
                    let mut hi = rho_ig;
                    let mut k = 0;
                    while self.p(T, hi) < p { hi *= 1.5; k += 1; if k > 60 { return Err(format!("no density root at T = {T} K, p = {p} Pa")); } }
                    self.newton_rho(T, p, 0.0, hi, 0.5 * hi)
                })
            }
        }
    }

    /// State at (T, ρ): single phase, or a two-phase mixture when ρ lies
    /// between the saturated vapour and liquid densities (pure fluids, T < T_c).
    pub fn props_DT(&self, rho: f64, T: f64) -> Result<Props, String> {
        if !(T > 0.0 && rho > 0.0) { return Err(format!("invalid state T = {T}, rho = {rho}")); }
        if !self.pseudo_pure && T < self.T_sat_max && T >= self.T_min * 0.999 {
            // cheap screen with the ancillaries, exact saturation only near the dome
            let rl = self.anc_rhoL.eval(T);
            let rv = self.anc_rhoV.eval(T);
            if rho < rl * 1.02 && rho > rv * 0.98 {
                let s = self.saturation_T(T)?;
                if rho > s.rhoV && rho < s.rhoL {
                    let Q = (1.0 / rho - 1.0 / s.rhoL) / (1.0 / s.rhoV - 1.0 / s.rhoL);
                    let mut r = self.props_sat(&s, Q);
                    r.rhomolar = rho;
                    return Ok(r);
                }
            }
        }
        Ok(self.props_Trho(T, rho))
    }

    pub fn props_TP(&self, T: f64, p: f64, phase: Phase) -> Result<Props, String> {
        let rho = self.rho_TP(T, p, phase)?;
        Ok(self.props_Trho(T, rho))
    }

    /// Two-phase (or saturated) state from a saturation pair and quality.
    pub fn props_sat(&self, s: &Sat, Q: f64) -> Props {
        let L = self.props_Trho(s.T, s.rhoL);
        let V = self.props_Trho(s.T, s.rhoV);
        let mut r = if Q == 0.0 { L } else if Q == 1.0 { V } else {
            let mix = |a: f64, b: f64| (1.0 - Q) * a + Q * b;
            Props {
                T: s.T, p: s.p, rhomolar: 1.0 / mix(1.0 / s.rhoL, 1.0 / s.rhoV),
                hmolar: mix(L.hmolar, V.hmolar), smolar: mix(L.smolar, V.smolar), umolar: mix(L.umolar, V.umolar),
                cvmolar: f64::NAN, cpmolar: f64::NAN, w: f64::NAN, gmolar: mix(L.gmolar, V.gmolar), Q,
            }
        };
        r.p = s.p;
        r.Q = Q;
        r
    }

    pub fn props_TQ(&self, T: f64, Q: f64) -> Result<Props, String> {
        if !(0.0..=1.0).contains(&Q) { return Err(format!("Q = {Q} is outside [0, 1]")); }
        let s = self.saturation_T(T)?;
        Ok(self.props_sat(&s, Q))
    }

    pub fn props_PQ(&self, p: f64, Q: f64) -> Result<Props, String> {
        if !(0.0..=1.0).contains(&Q) { return Err(format!("Q = {Q} is outside [0, 1]")); }
        let s = self.saturation_P(p)?;
        Ok(self.props_sat(&s, Q))
    }

    /// 2-D Newton on (T, ρ) for p(T, ρ) = p and h (which = 0) or s (which = 1)
    /// = target, starting from (T0, ρ0) and kept inside [Tlo, Thi]. `branch`
    /// 0 requires a liquid-like root (ρ > ρ_c), 1 a vapour-like root (ρ < ρ_c),
    /// 2 accepts any mechanically stable root. None if it does not converge
    /// there (the caller falls back to the bracketed solver).
    fn newton_p_x(&self, p: f64, target: f64, which: u8, T0: f64, rho0: f64, Tlo: f64, Thi: f64, branch: u8) -> Option<Props> {
        let R = self.R;
        let (mut T, mut rho) = (T0.max(Tlo).min(Thi), rho0);
        for _ in 0..50 {
            let delta = rho / self.rho_r;
            let tau = self.T_r / T;
            let ar = self.alphar(delta, tau);
            let a0 = self.alpha0(delta, tau);
            let pp = rho * R * T * (1.0 + delta * ar.a_d);
            let tt = tau * tau * (a0.a_tt + ar.a_tt);
            let x1 = 1.0 + delta * ar.a_d - delta * tau * ar.a_dt;
            let dpdT = rho * R * x1;
            let dpdr = R * T * (1.0 + 2.0 * delta * ar.a_d + delta * delta * ar.a_dd);
            let (val, dvdT, dvdr) = if which == 0 {
                (R * T * (1.0 + tau * (a0.a_t + ar.a_t) + delta * ar.a_d), R * (x1 - tt), R * T / rho * (tau * delta * ar.a_dt + delta * ar.a_d + delta * delta * ar.a_dd))
            } else {
                (R * (tau * (a0.a_t + ar.a_t) - a0.a - ar.a), -R * tt / T, -R * x1 / rho)
            };
            let (f1, f2) = (pp - p, val - target);
            let det = dpdT * dvdr - dpdr * dvdT;
            if !(det.is_finite() && det != 0.0 && dpdr.is_finite()) { return None; }
            let dT = -(f1 * dvdr - f2 * dpdr) / det;
            let dr = -(dpdT * f2 - dvdT * f1) / det;
            if dT.abs() <= 1e-13 * T && dr.abs() <= 1e-13 * rho {
                // converged at this iterate (residual ~1e-13): validate the branch
                if !(dpdr > 0.0) { return None; }
                if branch == 0 && rho <= self.rho_c { return None; }
                if branch == 1 && rho >= self.rho_c { return None; }
                if T < Tlo * (1.0 - 1e-12) || T > Thi * (1.0 + 1e-12) { return None; }
                return Some(self.props_Trho(T, rho));
            }
            let dT = dT.max(-0.2 * T).min(0.2 * T);
            let dr = dr.max(-0.5 * rho).min(rho);
            T = (T + dT).max(Tlo).min(Thi);
            rho += dr;
        }
        None
    }

    /// (p, h) or (p, s) flash. `which` = 0 for molar enthalpy, 1 for molar entropy.
    fn flash_p_x(&self, p: f64, target: f64, which: u8) -> Result<Props, String> {
        let val = |pr: &Props| if which == 0 { pr.hmolar } else { pr.smolar };
        let slope = |pr: &Props| if which == 0 { pr.cpmolar } else { pr.cpmolar / pr.T };
        let solve_T = |lo: f64, hi: f64, phase: Phase| -> Result<Props, String> {
            for T in [lo, hi] {
                self.props_TP(T, p, phase).map_err(|e| format!("flash at p = {p} Pa: bracket end T = {T} K: {e}"))?;
            }
            let mut last: Option<Props> = None;
            let T = newton_bracketed(|T| {
                match self.props_TP(T, p, phase) {
                    Ok(pr) => { let r = (val(&pr) - target, slope(&pr)); last = Some(pr); r }
                    Err(_) => (f64::NAN, f64::NAN),
                }
            }, lo, hi, 0.5 * (lo + hi), 1e-15, 200).map_err(|e| format!("flash at p = {p} Pa: {e:?}"))?;
            match last { Some(pr) if pr.T == T => Ok(pr), _ => self.props_TP(T, p, phase) }
        };
        let grow_hi = |T0: f64, phase: Phase| -> f64 {
            let mut hi = T0;
            for _ in 0..20 {
                match self.props_TP(hi, p, phase) { Ok(pr) if val(&pr) < target => hi *= 1.5, _ => break }
            }
            hi
        };
        if p < self.p_sat_max && !self.pseudo_pure {
            // below the triple-point pressure the whole isobar (above T_min) is gas
            if p < self.p_sat_min {
                return solve_T(self.T_min, grow_hi(self.T_min * 1.5, Phase::Gas), Phase::Gas);
            }
            let s = self.saturation_P(p)?;
            let L = self.props_Trho(s.T, s.rhoL);
            let V = self.props_Trho(s.T, s.rhoV);
            let (xL, xV) = (val(&L), val(&V));
            if target >= xL && target <= xV {
                let Q = (target - xL) / (xV - xL);
                return Ok(self.props_sat(&s, Q));
            }
            if target < xL {
                let T0 = (s.T - (xL - target) / slope(&L)).max(self.T_min).min(s.T);
                // start from the saturated-liquid density at T0 (compression is a small correction)
                let rho0 = self.sa.as_ref().and_then(|(_, l, _)| l.eval(T0)).unwrap_or_else(|| self.anc_rhoL.eval(T0));
                let rho0 = if rho0.is_finite() && rho0 > s.rhoL { rho0 } else { s.rhoL };
                if let Some(pr) = self.newton_p_x(p, target, which, T0, rho0, self.T_min, s.T, 0) { return Ok(pr); }
                return solve_T(self.T_min, s.T, Phase::Liquid);
            }
            let T0 = s.T + (target - xV) / slope(&V);
            let Tcap = 10.0 * self.T_max.min(1e5);
            if let Some(pr) = self.newton_p_x(p, target, which, T0, s.rhoV * s.T / T0.max(s.T), s.T, Tcap, 1) { return Ok(pr); }
            return solve_T(s.T, grow_hi(s.T * 1.5, Phase::Gas), Phase::Gas);
        }
        if p < self.p_c && self.pseudo_pure {
            // dew / bubble temperatures from the ancillaries, nudged into the
            // single-phase regions until the density solve succeeds
            if p < self.anc_p.eval(self.T_min) {
                return solve_T(self.T_min, grow_hi(self.T_min * 1.5, Phase::Gas), Phase::Gas);
            }
            let inv = |a: &crate::eos::Ancillary| tk_core::roots::brent(|T| a.eval(T) / p - 1.0, self.T_min * 0.999, self.T_c * (1.0 - 1e-9), 1e-12, 1e-14, 200).ok();
            if let Some(mut Td) = inv(&self.anc_p) {
                let mut ok = None;
                for _ in 0..40 { if let Ok(pr) = self.props_TP(Td, p, Phase::Gas) { ok = Some(pr); break; } Td *= 1.0005; }
                if let Some(pr) = ok {
                    if target >= val(&pr) { return solve_T(Td, grow_hi(Td * 1.5, Phase::Gas), Phase::Gas); }
                }
            }
            if let Some(mut Tb) = self.anc_pL.as_ref().and_then(inv) {
                let mut ok = None;
                for _ in 0..40 { if let Ok(pr) = self.props_TP(Tb, p, Phase::Liquid) { ok = Some(pr); break; } Tb *= 0.9995; }
                if let Some(pr) = ok {
                    if target <= val(&pr) { return solve_T(self.T_min, Tb, Phase::Liquid); }
                }
            }
            return Err(format!("{}: two-phase states of pseudo-pure fluids are not supported (p = {p} Pa)", self.name));
        }
        solve_T(self.T_min, grow_hi(self.T_max.min(10.0 * self.T_c).max(2.0 * self.T_c), Phase::Auto), Phase::Auto)
    }

    pub fn props_PH(&self, p: f64, hmolar: f64) -> Result<Props, String> { self.flash_p_x(p, hmolar, 0) }
    pub fn props_PS(&self, p: f64, smolar: f64) -> Result<Props, String> { self.flash_p_x(p, smolar, 1) }
}
