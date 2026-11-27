//! PropsSI-style string keys and input-pair dispatch.
#![allow(non_snake_case)]

use crate::eos::{Fluid, Props};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Key { T, P, Dmolar, Dmass, Hmolar, Hmass, Smolar, Smass, Umolar, Umass, Cpmolar, Cpmass, Cvmolar, Cvmass, W, Gmolar, Gmass, Q, Z }

impl Key {
    /// CoolProp's names and one-letter aliases (`D`, `H`, `S`, `U`, `C`, `O`,
    /// `A`, `G` are mass-based, as in PropsSI).
    pub fn parse(s: &str) -> Option<Key> {
        use Key::*;
        Some(match s {
            "T" => T,
            "P" => P,
            "Dmolar" => Dmolar,
            "D" | "Dmass" => Dmass,
            "Hmolar" => Hmolar,
            "H" | "Hmass" => Hmass,
            "Smolar" => Smolar,
            "S" | "Smass" => Smass,
            "Umolar" => Umolar,
            "U" | "Umass" => Umass,
            "Cpmolar" => Cpmolar,
            "C" | "Cpmass" => Cpmass,
            "Cvmolar" => Cvmolar,
            "O" | "Cvmass" => Cvmass,
            "A" | "speed_of_sound" => W,
            "Gmolar" => Gmolar,
            "G" | "Gmass" => Gmass,
            "Q" => Q,
            "Z" => Z,
            _ => return None,
        })
    }
}

impl Props {
    pub fn get(&self, k: Key, f: &Fluid) -> f64 {
        let M = f.M;
        match k {
            Key::T => self.T,
            Key::P => self.p,
            Key::Dmolar => self.rhomolar,
            Key::Dmass => self.rhomolar * M,
            Key::Hmolar => self.hmolar,
            Key::Hmass => self.hmolar / M,
            Key::Smolar => self.smolar,
            Key::Smass => self.smolar / M,
            Key::Umolar => self.umolar,
            Key::Umass => self.umolar / M,
            Key::Cpmolar => self.cpmolar,
            Key::Cpmass => self.cpmolar / M,
            Key::Cvmolar => self.cvmolar,
            Key::Cvmass => self.cvmolar / M,
            Key::W => self.w,
            Key::Gmolar => self.gmolar,
            Key::Gmass => self.gmolar / M,
            Key::Q => self.Q,
            Key::Z => self.p / (self.rhomolar * f.R * self.T),
        }
    }
}

/// A resolved input pair, molar basis.
#[derive(Clone, Copy, Debug)]
pub enum Pair { PT, DT, QT, PQ, HP, PS }

impl Fluid {
    /// Normalise two (key, value) inputs into a canonical pair with molar values.
    pub fn resolve(&self, k1: Key, v1: f64, k2: Key, v2: f64) -> Result<(Pair, f64, f64), String> {
        let M = self.M;
        let m = |k: Key, v: f64| match k {
            Key::Dmass => (Key::Dmolar, v / M),
            Key::Hmass => (Key::Hmolar, v * M),
            Key::Smass => (Key::Smolar, v * M),
            _ => (k, v),
        };
        let (a, b) = (m(k1, v1), m(k2, v2));
        use Key::*;
        let pick = |x: Key, y: Key| -> Option<(f64, f64)> {
            if a.0 == x && b.0 == y { Some((a.1, b.1)) } else if a.0 == y && b.0 == x { Some((b.1, a.1)) } else { None }
        };
        if let Some((p, t)) = pick(P, T) { return Ok((Pair::PT, p, t)); }
        if let Some((d, t)) = pick(Dmolar, T) { return Ok((Pair::DT, d, t)); }
        if let Some((q, t)) = pick(Q, T) { return Ok((Pair::QT, q, t)); }
        if let Some((p, q)) = pick(P, Q) { return Ok((Pair::PQ, p, q)); }
        if let Some((h, p)) = pick(Hmolar, P) { return Ok((Pair::HP, h, p)); }
        if let Some((p, s)) = pick(P, Smolar) { return Ok((Pair::PS, p, s)); }
        Err(format!("input pair ({k1:?}, {k2:?}) is not supported; use T-P, T-D, T-Q, P-Q, P-H or P-S"))
    }

    pub fn state(&self, pair: Pair, x: f64, y: f64) -> Result<Props, String> {
        match pair {
            Pair::PT => self.props_TP(y, x, crate::solve::Phase::Auto),
            Pair::DT => self.props_DT(x, y),
            Pair::QT => self.props_TQ(y, x),
            Pair::PQ => self.props_PQ(x, y),
            Pair::HP => self.props_PH(y, x),
            Pair::PS => self.props_PS(x, y),
        }
    }
}
