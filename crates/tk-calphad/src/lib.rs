//! Binary isobaric phase equilibria in the CALPHAD framework.
//!
//! Supported phase models (what pycalphad builds from a TDB for these cases):
//! * one mixing sublattice (A, B) with Redlich–Kister excess terms, plus any
//!   number of sublattices each holding one species (an element or VA);
//! * stoichiometric compounds (every sublattice holds one species).
//!
//! Gibbs energies are per mole of atoms (vacancies excluded), as pycalphad's
//! `GM`. At a temperature the stable phases follow from the lower convex hull
//! of all phases' G(x) curves; every hull edge that is not inside one phase is
//! refined to an exact common tangent with Newton's method.
#![allow(non_snake_case)]

use rayon::prelude::*;

/// pycalphad's gas constant, J/(mol K)
pub const R: f64 = 8.3145;

/// A piecewise function of T: pieces [lo, hi) each Σ c·T^n·(ln T)^m. Zero
/// outside every piece (the TDB convention pycalphad follows).
#[derive(Clone, Debug, Default)]
pub struct TFunc {
    pub pieces: Vec<(f64, f64, Vec<(f64, f64, u8)>)>,
}

impl TFunc {
    pub fn constant(c: f64) -> Self { TFunc { pieces: vec![(f64::NEG_INFINITY, f64::INFINITY, vec![(c, 0.0, 0)])] } }
    pub fn eval(&self, T: f64) -> f64 {
        let lnT = T.ln();
        for (lo, hi, terms) in &self.pieces {
            if T >= *lo && T < *hi {
                return terms.iter().map(|&(c, n, m)| {
                    let p = if n.fract() == 0.0 && n.abs() < 32.0 { T.powi(n as i32) } else { T.powf(n) };
                    c * p * if m == 1 { lnT } else if m == 0 { 1.0 } else { lnT.powi(m as i32) }
                }).sum();
            }
        }
        0.0
    }
}

/// A phase in the binary A–B system (A, B in the order the caller fixed).
#[derive(Clone, Debug)]
pub struct Phase {
    pub name: String,
    /// site ratio of the mixing sublattice; 0 for a stoichiometric compound
    pub a: f64,
    /// atoms of A and B on the single-species sublattices
    pub nA_fixed: f64,
    pub nB_fixed: f64,
    /// endmember Gibbs energies per formula unit (mixing site all A / all B);
    /// for a compound only `gA` is used
    pub gA: TFunc,
    pub gB: TFunc,
    /// Redlich–Kister L_k for (y_A − y_B)^k
    pub L: Vec<TFunc>,
}

/// A phase's coefficients evaluated at one temperature.
#[derive(Clone, Debug)]
struct PhaseT {
    a: f64,
    n0: f64,
    nB: f64,
    gA: f64,
    gB: f64,
    L: Vec<f64>,
    RT: f64,
}

impl PhaseT {
    fn is_compound(&self) -> bool { self.a == 0.0 }
    fn x_of_y(&self, y: f64) -> f64 { (self.a * y + self.nB) / (self.a + self.n0) }
    fn y_of_x(&self, x: f64) -> f64 { (x * (self.a + self.n0) - self.nB) / self.a }

    /// G per formula unit and its first two y-derivatives
    fn gf(&self, y: f64) -> (f64, f64, f64) {
        if self.is_compound() { return (self.gA, 0.0, 0.0); }
        let u = 1.0 - 2.0 * y;
        // S(u) = Σ L_k u^k and its u-derivatives (Horner)
        let (mut S, mut S1, mut S2) = (0.0, 0.0, 0.0);
        for &l in self.L.iter().rev() {
            S2 = S2 * u + 2.0 * S1;
            S1 = S1 * u + S;
            S = S * u + l;
        }
        let yy = y * (1.0 - y);
        let E = yy * S;
        let E1 = u * S - 2.0 * yy * S1;
        let E2 = -2.0 * (S + 2.0 * u * S1 - 2.0 * yy * S2);
        let ra = self.RT * self.a;
        let lny = if y > 0.0 { y.ln() } else { f64::NEG_INFINITY };
        let ln1y = if y < 1.0 { (-y).ln_1p() } else { f64::NEG_INFINITY };
        let ideal = ra * (if y > 0.0 { y * lny } else { 0.0 } + if y < 1.0 { (1.0 - y) * ln1y } else { 0.0 });
        let g = (1.0 - y) * self.gA + y * self.gB + ideal + E;
        let g1 = self.gB - self.gA + ra * (lny - ln1y) + E1;
        let g2 = ra * (1.0 / y + 1.0 / (1.0 - y)) + E2;
        (g, g1, g2)
    }

    /// G per mole of atoms at y, with dG/dx and d²G/dx²
    fn gm(&self, y: f64) -> (f64, f64, f64) {
        let n = self.a + self.n0;
        let (g, g1, g2) = self.gf(y);
        if self.is_compound() { return (g / n, f64::NAN, f64::NAN); }
        (g / n, g1 / self.a, g2 * n / (self.a * self.a))
    }
}

/// One side of a two-phase equilibrium.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct End {
    pub phase: usize,
    pub x: f64,
    pub gm: f64,
}

/// The stable phase assemblage across composition at one temperature.
#[derive(Clone, Debug)]
pub struct Diagram {
    pub T: f64,
    /// two-phase tie-lines, sorted by composition
    pub tielines: Vec<(End, End)>,
    /// lower hull vertices (phase, x, G), for single-phase look-ups
    hull: Vec<(usize, f64, f64)>,
    phases_t: Vec<PhaseT>,
}

/// Equilibrium at (T, x): one or two phases.
#[derive(Clone, Debug)]
pub struct Eq {
    pub phases: Vec<usize>,
    /// x_B of each stable phase
    pub x: Vec<f64>,
    /// moles of atoms in each phase per mole of system
    pub np: Vec<f64>,
    /// chemical potentials (μ_A, μ_B), J/mol
    pub mu: (f64, f64),
    /// system Gibbs energy per mole of atoms
    pub gm: f64,
}

pub struct System {
    pub phases: Vec<Phase>,
    /// sampling points per solution phase for the hull
    pub n_samples: usize,
}

fn samples(n: usize) -> Vec<f64> {
    let mut y: Vec<f64> = (0..=n).map(|k| 0.5 * (1.0 - (std::f64::consts::PI * k as f64 / n as f64).cos())).collect();
    for e in 1..=12 {
        let t = 10f64.powi(-e);
        y.push(t);
        y.push(1.0 - t);
    }
    y.sort_by(|a, b| a.partial_cmp(b).unwrap());
    y.dedup();
    y
}

impl System {
    pub fn new(phases: Vec<Phase>) -> Self { System { phases, n_samples: 400 } }

    fn at(&self, T: f64) -> Vec<PhaseT> {
        self.phases.iter().map(|p| PhaseT {
            a: p.a, n0: p.nA_fixed + p.nB_fixed, nB: p.nB_fixed,
            gA: p.gA.eval(T), gB: if p.a > 0.0 { p.gB.eval(T) } else { 0.0 },
            L: p.L.iter().map(|l| l.eval(T)).collect(), RT: R * T,
        }).collect()
    }

    /// Gibbs energy per mole of atoms of phase `k` at mixing-site fraction y_B.
    pub fn gm(&self, k: usize, T: f64, y: f64) -> (f64, f64) {
        let pt = &self.at(T)[k];
        (pt.x_of_y(y), pt.gm(y).0)
    }

    /// Stable phases across 0 ≤ x ≤ 1 at temperature T.
    pub fn diagram(&self, T: f64) -> Diagram {
        let pts = self.at(T);
        let ys = samples(self.n_samples);
        // (x, G, phase, sample index, y)
        let mut cloud: Vec<(f64, f64, usize, usize, f64)> = Vec::new();
        for (k, p) in pts.iter().enumerate() {
            if p.is_compound() {
                cloud.push((p.x_of_y(0.0), p.gm(0.0).0, k, 0, 0.0));
            } else {
                for (i, &y) in ys.iter().enumerate() { cloud.push((p.x_of_y(y), p.gm(y).0, k, i, y)); }
            }
        }
        cloud.retain(|c| c.1.is_finite());
        cloud.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap().then(a.1.partial_cmp(&b.1).unwrap()));
        // lower convex hull (monotone chain)
        let mut hull: Vec<(f64, f64, usize, usize, f64)> = Vec::new();
        for c in cloud {
            if let Some(last) = hull.last() { if last.0 == c.0 { continue; } }
            while hull.len() >= 2 {
                let (o, a) = (hull[hull.len() - 2], hull[hull.len() - 1]);
                let cross = (a.0 - o.0) * (c.1 - o.1) - (a.1 - o.1) * (c.0 - o.0);
                if cross <= 0.0 { hull.pop(); } else { break; }
            }
            hull.push(c);
        }
        let mut tielines = Vec::new();
        for w in hull.windows(2) {
            let (a, b) = (w[0], w[1]);
            let same_phase_neighbours = a.2 == b.2 && !pts[a.2].is_compound() && b.3 == a.3 + 1;
            if same_phase_neighbours { continue; }
            if let Some(t) = refine(&pts, (a.2, a.4), (b.2, b.4)) { tielines.push(t); }
        }
        tielines.sort_by(|a, b| a.0.x.partial_cmp(&b.0.x).unwrap());
        Diagram { T, tielines, hull: hull.iter().map(|h| (h.2, h.0, h.1)).collect(), phases_t: pts }
    }

    pub fn equilibrium(&self, T: f64, x: f64) -> Eq { self.diagram(T).equilibrium(x) }

    /// Many (T, x) states: one hull per distinct temperature, in parallel.
    pub fn equilibrium_grid(&self, Ts: &[f64], xs: &[f64]) -> Vec<Vec<Eq>> {
        Ts.par_iter().map(|&T| { let d = self.diagram(T); xs.iter().map(|&x| d.equilibrium(x)).collect() }).collect()
    }

    pub fn diagrams(&self, Ts: &[f64]) -> Vec<Diagram> { Ts.par_iter().map(|&T| self.diagram(T)).collect() }
}

/// Common tangent between phase p (near y1) and phase q (near y2).
fn refine(pts: &[PhaseT], (p, y1): (usize, f64), (q, y2): (usize, f64)) -> Option<(End, End)> {
    let (P, Q) = (&pts[p], &pts[q]);
    let (mut y1, mut y2) = (y1, y2);
    let fix1 = P.is_compound();
    let fix2 = Q.is_compound();
    let end = |k: usize, pt: &PhaseT, y: f64| End { phase: k, x: pt.x_of_y(y), gm: pt.gm(y).0 };
    if fix1 && fix2 { return Some((end(p, P, 0.0), end(q, Q, 0.0))); }
    let keep = |y: f64, yn: f64| -> f64 {
        if yn <= 0.0 { y * 0.1 } else if yn >= 1.0 { 1.0 - (1.0 - y) * 0.1 } else { yn }
    };
    for _ in 0..100 {
        let (x1, x2) = (P.x_of_y(y1), Q.x_of_y(y2));
        let (G1, d1, s1) = P.gm(y1);
        let (G2, d2, s2) = Q.gm(y2);
        let (dx1dy, dx2dy) = (P.a / (P.a + P.n0), Q.a / (Q.a + Q.n0));
        let (dn1, dn2);
        if fix1 {
            // tangent of Q at x2 passes through the compound point (x1, G1)
            let F = G2 + d2 * (x1 - x2) - G1;
            let dF = s2 * (x1 - x2);
            dn1 = 0.0;
            dn2 = -F / dF;
        } else if fix2 {
            let F = G1 + d1 * (x2 - x1) - G2;
            let dF = s1 * (x2 - x1);
            dn1 = -F / dF;
            dn2 = 0.0;
        } else {
            let F1 = d1 - d2;
            let F2 = G1 + d1 * (x2 - x1) - G2;
            let (a11, a12, a21, a22) = (s1, -s2, s1 * (x2 - x1), d1 - d2);
            let det = a11 * a22 - a12 * a21;
            dn1 = -(F1 * a22 - a12 * F2) / det;
            dn2 = -(a11 * F2 - a21 * F1) / det;
        }
        if !(dn1.is_finite() && dn2.is_finite()) { return None; }
        let (ny1, ny2) = (if fix1 { y1 } else { keep(y1, y1 + dn1 / dx1dy) }, if fix2 { y2 } else { keep(y2, y2 + dn2 / dx2dy) });
        // relative to the distance from the nearer end of the site-fraction range
        // (G is ~1e4 J/mol, so slopes carry ~1e-12 rounding noise: stop at 1e-11 relative)
        let tol = |y: f64| 1e-11 * y.min(1.0 - y).max(1e-300);
        let done = (ny1 - y1).abs() <= tol(y1) && (ny2 - y2).abs() <= tol(y2);
        y1 = ny1;
        y2 = ny2;
        if done {
            let (a, b) = (end(p, P, y1), end(q, Q, y2));
            if (a.x - b.x).abs() < 1e-9 { return None; } // collapsed onto one phase
            return Some(if a.x < b.x { (a, b) } else { (b, a) });
        }
    }
    None
}

impl Diagram {
    pub fn equilibrium(&self, x: f64) -> Eq {
        for (a, b) in &self.tielines {
            if x >= a.x && x <= b.x {
                let f = (x - a.x) / (b.x - a.x);
                let slope = (b.gm - a.gm) / (b.x - a.x);
                let gm = a.gm + slope * (x - a.x);
                return Eq { phases: vec![a.phase, b.phase], x: vec![a.x, b.x], np: vec![1.0 - f, f], mu: (gm - x * slope, gm + (1.0 - x) * slope), gm };
            }
        }
        // single phase: the hull vertex phase nearest to x on the same side
        let i = self.hull.partition_point(|h| h.1 < x).min(self.hull.len() - 1);
        let mut k = self.hull[i].0;
        if i > 0 && (self.hull[i].1 - x).abs() > (x - self.hull[i - 1].1).abs() { k = self.hull[i - 1].0; }
        let pt = &self.phases_t[k];
        if pt.is_compound() {
            let (g, _, _) = pt.gm(0.0);
            return Eq { phases: vec![k], x: vec![pt.x_of_y(0.0)], np: vec![1.0], mu: (f64::NAN, f64::NAN), gm: g };
        }
        let y = pt.y_of_x(x);
        let (g, d, _) = pt.gm(y);
        Eq { phases: vec![k], x: vec![x], np: vec![1.0], mu: (g - x * d, g + (1.0 - x) * d), gm: g }
    }
}
