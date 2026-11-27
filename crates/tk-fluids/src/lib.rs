//! Rust ports of numerical hot paths from **fluids** (Caleb Bell et al., MIT).
//! <https://github.com/CalebBell/fluids>
#![allow(non_snake_case)]

pub mod atmosphere;
pub mod compressible;
pub mod drag;
pub mod friction;

/// Standard gravity, m/s^2 (`fluids.constants.g`).
pub const G: f64 = 9.80665;

pub fn reynolds(V: f64, D: f64, rho: f64, mu: f64) -> f64 { rho * V * D / mu }
