//! Helmholtz-energy terms, fluid loading and properties at (T, ρ).
#![allow(non_snake_case)]

use serde_json::Value;

#[derive(Clone, Debug)]
enum Resid {
    /// n δ^d τ^t exp(−g δ^l)
    /// (`li` caches integer exponents l for a δ^k lookup table)
    Power { n: Vec<f64>, d: Vec<f64>, t: Vec<f64>, l: Vec<f64>, g: Vec<f64>, li: Vec<i32> },
    /// n δ^d τ^t exp(−η(δ−ε)² − β(τ−γ)²)
    Gaussian { n: Vec<f64>, d: Vec<f64>, t: Vec<f64>, eta: Vec<f64>, eps: Vec<f64>, beta: Vec<f64>, gamma: Vec<f64> },
    /// n δ^d τ^t exp(−gd δ^ld − gt τ^lt)  (DoubleExponential; Lemmon2005 maps here)
    DoubleExp { n: Vec<f64>, d: Vec<f64>, t: Vec<f64>, gd: Vec<f64>, ld: Vec<f64>, gt: Vec<f64>, lt: Vec<f64> },
    /// n δ^d τ^t exp(η(δ−ε)² + 1/(β(τ−γ)² + b))  (Gao et al. 2020, ammonia)
    GaoB { n: Vec<f64>, d: Vec<f64>, t: Vec<f64>, eta: Vec<f64>, eps: Vec<f64>, beta: Vec<f64>, gamma: Vec<f64>, b: Vec<f64> },
    /// IAPWS-95 non-analytic terms
    NonAnalytic { n: Vec<f64>, a: Vec<f64>, b: Vec<f64>, beta: Vec<f64>, A: Vec<f64>, B: Vec<f64>, C: Vec<f64>, D: Vec<f64> },
}

impl Resid {
    fn power(n: Vec<f64>, d: Vec<f64>, t: Vec<f64>, l: Vec<f64>, g: Vec<f64>) -> Resid {
        let li = l.iter().map(|&x| if x.fract() == 0.0 && (0.0..=8.0).contains(&x) { x as i32 } else { -1 }).collect();
        Resid::Power { n, d, t, l, g, li }
    }
}

#[derive(Clone, Debug)]
enum Ideal {
    Lead { a1: f64, a2: f64 },
    LogTau { a: f64 },
    PlanckEinstein { n: Vec<f64>, t: Vec<f64> },
    PlanckEinsteinGeneralized { n: Vec<f64>, t: Vec<f64>, c: Vec<f64>, d: Vec<f64> },
    Power { n: Vec<f64>, t: Vec<f64> },
    Offset { a1: f64, a2: f64 },
    Cp0Constant { c: f64, tc: f64, t0: f64 },
    Cp0PolyT { c: Vec<f64>, t: Vec<f64>, tc: f64, t0: f64 },
}

/// ln x, with ln 0 handled for terms whose exponent is zero (0·ln δ stays 0)
#[inline(always)]
fn ld0(x: f64) -> f64 { x.ln() }

/// Accumulate a term a = exp(L) given L's partials.
#[inline(always)]
fn acc(r: &mut Derivs, a: f64, Ld: f64, Ldd: f64, Lt: f64, Ltt: f64, Ldt: f64) {
    r.a += a;
    r.a_d += a * Ld;
    r.a_dd += a * (Ld * Ld + Ldd);
    r.a_t += a * Lt;
    r.a_tt += a * (Lt * Lt + Ltt);
    r.a_dt += a * (Ld * Lt + Ldt);
}

/// α and its derivatives (scaled forms are not used; these are plain partials).
#[derive(Clone, Copy, Debug, Default)]
pub struct Derivs {
    pub a: f64,
    pub a_d: f64,
    pub a_dd: f64,
    pub a_t: f64,
    pub a_tt: f64,
    pub a_dt: f64,
}

#[derive(Clone, Debug)]
pub struct Ancillary {
    pub T_min: f64,
    kind: u8, // 0: rho_r(1+Σnθ^t)  1: rho_r exp(Σnθ^t [·T_r/T])  2: p_r exp(...)
    n: Vec<f64>,
    t: Vec<f64>,
    T_r: f64,
    reducing: f64,
    using_tau_r: bool,
}

impl Ancillary {
    fn from(v: &Value) -> Result<Self, String> {
        let kind = match v["type"].as_str() { Some("rhoLnoexp") => 0, Some("rhoV") | Some("rhoL") => 1, Some("pV") | Some("pL") => 2, other => return Err(format!("unsupported ancillary {other:?}")) };
        Ok(Ancillary { T_min: v["Tmin"].as_f64().unwrap_or(f64::NAN), kind, n: arr(&v["n"])?, t: arr(&v["t"])?, T_r: num(&v["T_r"])?, reducing: num(&v["reducing_value"])?, using_tau_r: v["using_tau_r"].as_bool().unwrap_or(false) })
    }
    pub fn eval(&self, T: f64) -> f64 {
        let theta = 1.0 - T / self.T_r;
        let s: f64 = self.n.iter().zip(&self.t).map(|(n, t)| n * theta.powf(*t)).sum();
        match self.kind {
            0 => self.reducing * (1.0 + s),
            _ => self.reducing * (if self.using_tau_r { s * self.T_r / T } else { s }).exp(),
        }
    }
}

/// Piecewise Chebyshev expansion in T (CoolProp's superancillaries, Bell & Deiters).
#[derive(Clone, Debug, Default)]
pub struct Cheb {
    pieces: Vec<(f64, f64, Vec<f64>)>,
}

impl Cheb {
    fn from(v: &Value) -> Result<Self, String> {
        let mut pieces = Vec::new();
        for e in v.as_array().ok_or("superancillary expansion list missing")? {
            pieces.push((num(&e["xmin"])?, num(&e["xmax"])?, arr(&e["coef"])?));
        }
        pieces.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
        Ok(Cheb { pieces })
    }
    pub fn range(&self) -> Option<(f64, f64)> { Some((self.pieces.first()?.0, self.pieces.last()?.1)) }
    /// Clenshaw evaluation; None outside the fitted range.
    pub fn eval(&self, x: f64) -> Option<f64> {
        let i = self.pieces.partition_point(|p| p.1 < x);
        let (a, b, c) = self.pieces.get(i)?;
        if x < *a { return None; }
        let t = (2.0 * x - (a + b)) / (b - a);
        let (mut b1, mut b2) = (0.0, 0.0);
        for &ck in c.iter().skip(1).rev() {
            let b0 = 2.0 * t * b1 - b2 + ck;
            b2 = b1;
            b1 = b0;
        }
        Some(t * b1 - b2 + c[0])
    }
}

#[derive(Clone, Debug)]
pub struct Fluid {
    pub name: String,
    pub R: f64,
    pub M: f64,
    pub T_r: f64,
    pub rho_r: f64,
    pub T_c: f64,
    pub p_c: f64,
    pub rho_c: f64,
    pub T_triple: f64,
    /// top of the saturation curve: the EOS's own (numerical) critical point when
    /// CoolProp's superancillary records it, else the nominal critical point
    pub T_sat_max: f64,
    pub p_sat_max: f64,
    /// saturation pressure at T_min (NaN for pseudo-pure fluids)
    pub p_sat_min: f64,
    /// lower limit of the EOS / saturation curve as CoolProp reports it (`Tmin`):
    /// the superancillary's lower end, else max(T_triple, ancillary minimum)
    pub T_min: f64,
    pub T_max: f64,
    pub p_max: f64,
    /// mixtures modelled as pure fluids (Air, R410A, …): no Maxwell saturation
    pub pseudo_pure: bool,
    resid: Vec<Resid>,
    ideal: Vec<Ideal>,
    pub anc_rhoL: Ancillary,
    pub anc_rhoV: Ancillary,
    /// dew-line pressure for pseudo-pure fluids, saturation pressure otherwise
    pub anc_p: Ancillary,
    /// bubble-line pressure (pseudo-pure fluids only)
    pub anc_pL: Option<Ancillary>,
    /// superancillaries (p, ρ_L, ρ_V), when CoolProp ships them
    pub sa: Option<(Cheb, Cheb, Cheb)>,
}

fn num(v: &Value) -> Result<f64, String> { v.as_f64().ok_or_else(|| format!("expected a number, got {v}")) }
fn arr(v: &Value) -> Result<Vec<f64>, String> {
    v.as_array().ok_or_else(|| format!("expected an array, got {v}"))?.iter().map(num).collect()
}

impl Fluid {
    /// Load from the JSON string returned by CoolProp's
    /// `get_fluid_param_string(name, "JSON")` (a one-element list or the object).
    pub fn from_coolprop_json(s: &str) -> Result<Fluid, String> {
        let v: Value = serde_json::from_str(s).map_err(|e| e.to_string())?;
        let j = if v.is_array() { &v[0] } else { &v };
        let name = j["INFO"]["NAME"].as_str().unwrap_or("?").to_string();
        let e = &j["EOS"][0];
        let red = &e["STATES"]["reducing"];
        let crit = &j["STATES"]["critical"];
        let crit = if crit.is_null() { red } else { crit };
        let mut resid = Vec::new();
        for t in e["alphar"].as_array().ok_or("alphar missing")? {
            match t["type"].as_str() {
                Some("ResidualHelmholtzPower") => {
                    let l = arr(&t["l"])?;
                    let g = l.iter().map(|&l| if l > 0.0 { 1.0 } else { 0.0 }).collect();
                    resid.push(Resid::power(arr(&t["n"])?, arr(&t["d"])?, arr(&t["t"])?, l, g));
                }
                Some("ResidualHelmholtzExponential") => resid.push(Resid::power(arr(&t["n"])?, arr(&t["d"])?, arr(&t["t"])?, arr(&t["l"])?, arr(&t["g"])?)),
                Some("ResidualHelmholtzGaussian") => resid.push(Resid::Gaussian { n: arr(&t["n"])?, d: arr(&t["d"])?, t: arr(&t["t"])?, eta: arr(&t["eta"])?, eps: arr(&t["epsilon"])?, beta: arr(&t["beta"])?, gamma: arr(&t["gamma"])? }),
                Some("ResidualHelmholtzDoubleExponential") => resid.push(Resid::DoubleExp { n: arr(&t["n"])?, d: arr(&t["d"])?, t: arr(&t["t"])?, gd: arr(&t["gd"])?, ld: arr(&t["ld"])?, gt: arr(&t["gt"])?, lt: arr(&t["lt"])? }),
                Some("ResidualHelmholtzLemmon2005") => {
                    let (l, m) = (arr(&t["l"])?, arr(&t["m"])?);
                    let gd = l.iter().map(|&x| if x > 0.0 { 1.0 } else { 0.0 }).collect();
                    let gt = m.iter().map(|&x| if x > 0.0 { 1.0 } else { 0.0 }).collect();
                    resid.push(Resid::DoubleExp { n: arr(&t["n"])?, d: arr(&t["d"])?, t: arr(&t["t"])?, gd, ld: l, gt, lt: m });
                }
                Some("ResidualHelmholtzGaoB") => resid.push(Resid::GaoB { n: arr(&t["n"])?, d: arr(&t["d"])?, t: arr(&t["t"])?, eta: arr(&t["eta"])?, eps: arr(&t["epsilon"])?, beta: arr(&t["beta"])?, gamma: arr(&t["gamma"])?, b: arr(&t["b"])? }),
                Some("ResidualHelmholtzNonAnalytic") => resid.push(Resid::NonAnalytic { n: arr(&t["n"])?, a: arr(&t["a"])?, b: arr(&t["b"])?, beta: arr(&t["beta"])?, A: arr(&t["A"])?, B: arr(&t["B"])?, C: arr(&t["C"])?, D: arr(&t["D"])? }),
                other => return Err(format!("{name}: unsupported residual term {other:?}")),
            }
        }
        let mut ideal = Vec::new();
        for t in e["alpha0"].as_array().ok_or("alpha0 missing")? {
            match t["type"].as_str() {
                Some("IdealGasHelmholtzLead") => ideal.push(Ideal::Lead { a1: num(&t["a1"])?, a2: num(&t["a2"])? }),
                Some("IdealGasHelmholtzLogTau") => ideal.push(Ideal::LogTau { a: num(&t["a"])? }),
                Some("IdealGasHelmholtzPlanckEinstein") => ideal.push(Ideal::PlanckEinstein { n: arr(&t["n"])?, t: arr(&t["t"])? }),
                Some("IdealGasHelmholtzPlanckEinsteinGeneralized") => ideal.push(Ideal::PlanckEinsteinGeneralized { n: arr(&t["n"])?, t: arr(&t["t"])?, c: arr(&t["c"])?, d: arr(&t["d"])? }),
                Some("IdealGasHelmholtzPlanckEinsteinFunctionT") => {
                    // CoolProp: θ = −v/T_crit, c = 1, d = −1 in n ln(c + d exp(θτ))
                    let tc = num(&t["Tcrit"])?;
                    let n = arr(&t["n"])?;
                    let th = arr(&t["v"])?.iter().map(|v| -v / tc).collect();
                    ideal.push(Ideal::PlanckEinsteinGeneralized { c: vec![1.0; n.len()], d: vec![-1.0; n.len()], n, t: th });
                }
                Some("IdealGasHelmholtzCP0AlyLee") => {
                    // cp0/R = A + B[(C/T)/sinh(C/T)]² + D[(E/T)/cosh(E/T)]², converted
                    // as CoolProp does: A → CP0PolyT(t=0); sinh/cosh → generalised Planck–Einstein
                    let k = arr(&t["c"])?;
                    let (tc, t0) = (num(&t["Tc"])?, num(&t["T0"])?);
                    if k.len() != 5 { return Err(format!("{name}: CP0AlyLee expects 5 constants")); }
                    if k[0].abs() > 1e-14 { ideal.push(Ideal::Cp0PolyT { c: vec![k[0]], t: vec![0.0], tc, t0 }); }
                    let (mut n, mut th, mut c, mut d) = (vec![], vec![], vec![], vec![]);
                    if k[1].abs() > 1e-14 { n.push(k[1]); th.push(-2.0 * k[2] / tc); c.push(1.0); d.push(-1.0); }
                    if k[3].abs() > 1e-14 { n.push(-k[3]); th.push(-2.0 * k[4] / tc); c.push(1.0); d.push(1.0); }
                    if !n.is_empty() { ideal.push(Ideal::PlanckEinsteinGeneralized { n, t: th, c, d }); }
                }
                Some("IdealGasHelmholtzPower") => ideal.push(Ideal::Power { n: arr(&t["n"])?, t: arr(&t["t"])? }),
                Some("IdealGasHelmholtzEnthalpyEntropyOffset") => ideal.push(Ideal::Offset { a1: num(&t["a1"])?, a2: num(&t["a2"])? }),
                Some("IdealGasHelmholtzCP0Constant") => ideal.push(Ideal::Cp0Constant { c: num(&t["cp_over_R"])?, tc: num(&t["Tc"])?, t0: num(&t["T0"])? }),
                Some("IdealGasHelmholtzCP0PolyT") => ideal.push(Ideal::Cp0PolyT { c: arr(&t["c"])?, t: arr(&t["t"])?, tc: num(&t["Tc"])?, t0: num(&t["T0"])? }),
                other => return Err(format!("{name}: unsupported ideal-gas term {other:?}")),
            }
        }
        let anc = &j["ANCILLARIES"];
        let p_anc = if !anc["pS"].is_null() { &anc["pS"] } else { &anc["pV"] };
        let mut f = Fluid {
            name,
            T_min: f64::NAN,
            T_sat_max: f64::NAN,
            p_sat_max: f64::NAN,
            p_sat_min: f64::NAN,
            R: num(&e["gas_constant"])?,
            M: num(&e["molar_mass"])?,
            T_r: num(&red["T"])?,
            rho_r: num(&red["rhomolar"])?,
            T_c: num(&crit["T"])?,
            p_c: num(&crit["p"])?,
            rho_c: num(&crit["rhomolar"])?,
            T_triple: e["Ttriple"].as_f64().unwrap_or(f64::NAN),
            T_max: e["T_max"].as_f64().unwrap_or(f64::INFINITY),
            p_max: e["p_max"].as_f64().unwrap_or(f64::INFINITY),
            pseudo_pure: e["pseudo_pure"].as_bool().unwrap_or(false),
            resid, ideal,
            anc_rhoL: Ancillary::from(&anc["rhoL"])?,
            anc_rhoV: Ancillary::from(&anc["rhoV"])?,
            anc_p: Ancillary::from(p_anc)?,
            sa: {
                let sa = &e["SUPERANCILLARY"];
                if sa.is_object() { Some((Cheb::from(&sa["jexpansions_p"])?, Cheb::from(&sa["jexpansions_rhoL"])?, Cheb::from(&sa["jexpansions_rhoV"])?)) } else { None }
            },
            anc_pL: if anc["pL"].is_null() { None } else { Some(Ancillary::from(&anc["pL"])?) },
        };
        f.T_min = match f.sa.as_ref().and_then(|s| s.0.range()) {
            Some((a, _)) => a,
            None => if f.anc_p.T_min.is_finite() { f.T_triple.max(f.anc_p.T_min) } else { f.T_triple },
        };
        let meta = &e["SUPERANCILLARY"]["meta"];
        match (meta["Tcrittrue / K"].as_f64(), meta["rhocrittrue / mol/m^3"].as_f64()) {
            (Some(t), Some(r)) if f.sa.is_some() => { f.T_sat_max = t; f.p_sat_max = f.p(t, r); }
            _ => { f.T_sat_max = f.T_c; f.p_sat_max = f.p_c; }
        }
        if !f.pseudo_pure {
            f.p_sat_min = f.saturation_T(f.T_min).map(|s| s.p).unwrap_or(f64::NAN);
        }
        Ok(f)
    }

    /// Residual Helmholtz energy αʳ and its partial derivatives.
    pub fn alphar(&self, delta: f64, tau: f64) -> Derivs {
        let mut r = Derivs::default();
        let (ld, lt) = (delta.ln(), tau.ln());
        for term in &self.resid {
            match term {
                Resid::Power { n, d, t, l, g, li } => {
                    let mut dpow = [1.0f64; 9];
                    for k in 1..9 { dpow[k] = dpow[k - 1] * delta; }
                    let (mut s0, mut sd, mut sdd, mut st, mut stt, mut sdt) = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
                    for k in 0..n.len() {
                        // g δ^l, with integer l from the table
                        let dl = if g[k] == 0.0 { 0.0 } else if li[k] >= 0 { g[k] * dpow[li[k] as usize] } else { g[k] * delta.powf(l[k]) };
                        let a = n[k] * (d[k] * ld + t[k] * lt - dl).exp();
                        let u = d[k] - l[k] * dl; // δ ∂ln/∂δ
                        s0 += a;
                        sd += a * u;
                        sdd += a * (u * (u - 1.0) - l[k] * l[k] * dl);
                        st += a * t[k];
                        stt += a * t[k] * (t[k] - 1.0);
                        sdt += a * t[k] * u;
                    }
                    let (id, it) = (1.0 / delta, 1.0 / tau);
                    r.a += s0;
                    r.a_d += sd * id;
                    r.a_dd += sdd * id * id;
                    r.a_t += st * it;
                    r.a_tt += stt * it * it;
                    r.a_dt += sdt * id * it;
                }
                Resid::Gaussian { n, d, t, eta, eps, beta, gamma } => {
                    for k in 0..n.len() {
                        let dd = delta - eps[k];
                        let tt = tau - gamma[k];
                        let a = n[k] * (d[k] * ld + t[k] * lt - eta[k] * dd * dd - beta[k] * tt * tt).exp();
                        let u = d[k] - 2.0 * eta[k] * delta * dd;
                        let v = t[k] - 2.0 * beta[k] * tau * tt;
                        r.a += a;
                        r.a_d += a * u / delta;
                        r.a_dd += a * (u * u - d[k] - 2.0 * eta[k] * delta * delta) / (delta * delta);
                        r.a_t += a * v / tau;
                        r.a_tt += a * (v * v - t[k] - 2.0 * beta[k] * tau * tau) / (tau * tau);
                        r.a_dt += a * u * v / (delta * tau);
                    }
                }
                Resid::DoubleExp { n, d, t, gd, ld, gt, lt } => {
                    for k in 0..n.len() {
                        let dl = if gd[k] != 0.0 { gd[k] * delta.powf(ld[k]) } else { 0.0 };
                        let tl = if gt[k] != 0.0 { gt[k] * tau.powf(lt[k]) } else { 0.0 };
                        let a = n[k] * (d[k] * ld0(delta) + t[k] * ld0(tau) - dl - tl).exp();
                        let Ld = (d[k] - ld[k] * dl) / delta;
                        let Ldd = (-d[k] - ld[k] * (ld[k] - 1.0) * dl) / (delta * delta);
                        let Lt = (t[k] - lt[k] * tl) / tau;
                        let Ltt = (-t[k] - lt[k] * (lt[k] - 1.0) * tl) / (tau * tau);
                        acc(&mut r, a, Ld, Ldd, Lt, Ltt, 0.0);
                    }
                }
                Resid::GaoB { n, d, t, eta, eps, beta, gamma, b } => {
                    for k in 0..n.len() {
                        let dd = delta - eps[k];
                        let tg = tau - gamma[k];
                        let D = beta[k] * tg * tg + b[k];
                        let a = n[k] * (d[k] * ld0(delta) + t[k] * ld0(tau) + eta[k] * dd * dd + 1.0 / D).exp();
                        let Ld = d[k] / delta + 2.0 * eta[k] * dd;
                        let Ldd = -d[k] / (delta * delta) + 2.0 * eta[k];
                        let Lt = t[k] / tau - 2.0 * beta[k] * tg / (D * D);
                        let Ltt = -t[k] / (tau * tau) - 2.0 * beta[k] / (D * D) + 8.0 * beta[k] * beta[k] * tg * tg / (D * D * D);
                        acc(&mut r, a, Ld, Ldd, Lt, Ltt, 0.0);
                    }
                }
                Resid::NonAnalytic { n, a, b, beta, A, B, C, D } => {
                    // IAPWS-95 release, Table 5; δ = 1 exactly is nudged (as CoolProp does)
                    let delta = if (delta - 1.0).abs() < 1e-12 { 1.0 + 1e-12 } else { delta };
                    let dm1 = delta - 1.0;
                    let dm1s = dm1 * dm1;
                    for k in 0..n.len() {
                        let ib = 1.0 / (2.0 * beta[k]);
                        let xb = dm1s.powf(ib);
                        let (xb1, xb2) = (xb / dm1s, xb / (dm1s * dm1s));
                        let xa = dm1s.powf(a[k]);
                        let (xa1, xa2) = (xa / dm1s, xa / (dm1s * dm1s));
                        let theta = (1.0 - tau) + A[k] * xb;
                        let Delta = theta * theta + B[k] * xa;
                        let psi = (-C[k] * dm1s - D[k] * (tau - 1.0) * (tau - 1.0)).exp();
                        let dDelta_d = dm1 * (A[k] * theta * 2.0 / beta[k] * xb1 + 2.0 * B[k] * a[k] * xa1);
                        let d2Delta_d2 = dDelta_d / dm1 + dm1s * (4.0 * B[k] * a[k] * (a[k] - 1.0) * xa2
                            + 2.0 * A[k] * A[k] * (1.0 / beta[k]).powi(2) * xb1 * xb1
                            + A[k] * theta * 4.0 / beta[k] * (ib - 1.0) * xb2);
                        let bb = b[k];
                        let Db = Delta.powf(bb);
                        let Db1 = Db / Delta;
                        let Db2 = Db1 / Delta;
                        let dDb_d = bb * Db1 * dDelta_d;
                        let d2Db_d2 = bb * (Db1 * d2Delta_d2 + (bb - 1.0) * Db2 * dDelta_d * dDelta_d);
                        let dDb_t = -2.0 * theta * bb * Db1;
                        let d2Db_t2 = 2.0 * bb * Db1 + 4.0 * theta * theta * bb * (bb - 1.0) * Db2;
                        let d2Db_dt = -A[k] * bb * 2.0 / beta[k] * Db1 * dm1 * xb1 - 2.0 * theta * bb * (bb - 1.0) * Db2 * dDelta_d;
                        let psi_d = -2.0 * C[k] * dm1 * psi;
                        let psi_dd = (2.0 * C[k] * dm1s - 1.0) * 2.0 * C[k] * psi;
                        let psi_t = -2.0 * D[k] * (tau - 1.0) * psi;
                        let psi_tt = (2.0 * D[k] * (tau - 1.0) * (tau - 1.0) - 1.0) * 2.0 * D[k] * psi;
                        let psi_dt = 4.0 * C[k] * D[k] * dm1 * (tau - 1.0) * psi;
                        let nk = n[k];
                        r.a += nk * Db * delta * psi;
                        r.a_d += nk * (Db * (psi + delta * psi_d) + dDb_d * delta * psi);
                        r.a_dd += nk * (Db * (2.0 * psi_d + delta * psi_dd) + 2.0 * dDb_d * (psi + delta * psi_d) + d2Db_d2 * delta * psi);
                        r.a_t += nk * delta * (dDb_t * psi + Db * psi_t);
                        r.a_tt += nk * delta * (d2Db_t2 * psi + 2.0 * dDb_t * psi_t + Db * psi_tt);
                        r.a_dt += nk * (Db * (psi_t + delta * psi_dt) + delta * dDb_d * psi_t + dDb_t * (psi + delta * psi_d) + d2Db_dt * delta * psi);
                    }
                }
            }
        }
        r
    }

    /// Ideal-gas Helmholtz energy α⁰ and derivatives (δ-dependence is ln δ only).
    pub fn alpha0(&self, delta: f64, tau: f64) -> Derivs {
        let mut r = Derivs::default();
        for term in &self.ideal {
            match term {
                Ideal::Lead { a1, a2 } => { r.a += delta.ln() + a1 + a2 * tau; r.a_t += a2; r.a_d += 1.0 / delta; r.a_dd -= 1.0 / (delta * delta); }
                Ideal::LogTau { a } => { r.a += a * tau.ln(); r.a_t += a / tau; r.a_tt -= a / (tau * tau); }
                Ideal::PlanckEinstein { n, t } => {
                    for k in 0..n.len() {
                        let e = (-t[k] * tau).exp();
                        r.a += n[k] * (-e).ln_1p();
                        r.a_t += n[k] * t[k] * e / (1.0 - e);
                        r.a_tt -= n[k] * t[k] * t[k] * e / ((1.0 - e) * (1.0 - e));
                    }
                }
                Ideal::PlanckEinsteinGeneralized { n, t, c, d } => {
                    for k in 0..n.len() {
                        let e = (t[k] * tau).exp();
                        let den = c[k] + d[k] * e;
                        r.a += n[k] * den.ln();
                        r.a_t += n[k] * t[k] * d[k] * e / den;
                        r.a_tt += n[k] * t[k] * t[k] * c[k] * d[k] * e / (den * den);
                    }
                }
                Ideal::Power { n, t } => {
                    for k in 0..n.len() {
                        r.a += n[k] * tau.powf(t[k]);
                        r.a_t += n[k] * t[k] * tau.powf(t[k] - 1.0);
                        r.a_tt += n[k] * t[k] * (t[k] - 1.0) * tau.powf(t[k] - 2.0);
                    }
                }
                Ideal::Offset { a1, a2 } => { r.a += a1 + a2 * tau; r.a_t += a2; }
                Ideal::Cp0Constant { c, tc, t0 } => {
                    let tau0 = tc / t0;
                    r.a += c - c * tau / tau0 + c * (tau / tau0).ln();
                    r.a_t += c / tau - c / tau0;
                    r.a_tt -= c / (tau * tau);
                }
                Ideal::Cp0PolyT { c, t, tc, t0 } => {
                    let tau0 = tc / t0;
                    for k in 0..c.len() {
                        let (ck, tk) = (c[k], t[k]);
                        if tk == 0.0 {
                            r.a += ck - ck * tau / tau0 + ck * (tau / tau0).ln();
                            r.a_t += ck / tau - ck / tau0;
                            r.a_tt -= ck / (tau * tau);
                        } else if tk == -1.0 {
                            r.a += ck / tc * (tau * (tau0 / tau).ln() + tau - tau0);
                            r.a_t += ck / tc * (tau0 / tau).ln();
                            r.a_tt -= ck / tc / tau;
                        } else {
                            let A = -ck * tc.powf(tk) / (tk * (tk + 1.0));
                            let B = -ck * t0.powf(tk + 1.0) / ((tk + 1.0) * tc);
                            let C = ck * t0.powf(tk) / tk;
                            r.a += A * tau.powf(-tk) + B * tau + C;
                            r.a_t += -tk * A * tau.powf(-tk - 1.0) + B;
                            r.a_tt += tk * (tk + 1.0) * A * tau.powf(-tk - 2.0);
                        }
                    }
                }
            }
        }
        r
    }

    /// Pressure, Pa, at (T, ρ molar).
    #[inline]
    pub fn p(&self, T: f64, rho: f64) -> f64 {
        let ar = self.alphar(rho / self.rho_r, self.T_r / T);
        rho * self.R * T * (1.0 + rho / self.rho_r * ar.a_d)
    }

    /// (p, ∂p/∂ρ|_T)
    #[inline]
    pub fn p_and_dpdrho(&self, T: f64, rho: f64) -> (f64, f64) {
        let d = rho / self.rho_r;
        let ar = self.alphar(d, self.T_r / T);
        let rt = self.R * T;
        (rho * rt * (1.0 + d * ar.a_d), rt * (1.0 + 2.0 * d * ar.a_d + d * d * ar.a_dd))
    }

    /// All single-phase properties at (T, ρ molar).
    pub fn props_Trho(&self, T: f64, rho: f64) -> Props {
        let delta = rho / self.rho_r;
        let tau = self.T_r / T;
        let ar = self.alphar(delta, tau);
        let a0 = self.alpha0(delta, tau);
        let R = self.R;
        let p = rho * R * T * (1.0 + delta * ar.a_d);
        let h = R * T * (1.0 + tau * (a0.a_t + ar.a_t) + delta * ar.a_d);
        let s = R * (tau * (a0.a_t + ar.a_t) - a0.a - ar.a);
        let u = R * T * tau * (a0.a_t + ar.a_t);
        let cv = -R * tau * tau * (a0.a_tt + ar.a_tt);
        let num = 1.0 + delta * ar.a_d - delta * tau * ar.a_dt;
        let den = 1.0 + 2.0 * delta * ar.a_d + delta * delta * ar.a_dd;
        let cp = cv + R * num * num / den;
        let w2 = R * T / self.M * (den - num * num / (tau * tau * (a0.a_tt + ar.a_tt)));
        let g = R * T * (1.0 + a0.a + ar.a + delta * ar.a_d);
        Props { T, p, rhomolar: rho, hmolar: h, smolar: s, umolar: u, cvmolar: cv, cpmolar: cp, w: w2.sqrt(), gmolar: g, Q: -1.0 }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Props {
    pub T: f64,
    pub p: f64,
    pub rhomolar: f64,
    pub hmolar: f64,
    pub smolar: f64,
    pub umolar: f64,
    pub cvmolar: f64,
    pub cpmolar: f64,
    pub w: f64,
    pub gmolar: f64,
    /// vapour quality; −1 for a single phase (CoolProp's convention)
    pub Q: f64,
}
