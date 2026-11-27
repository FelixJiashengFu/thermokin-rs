//! A re-implementation of the parts of Cantera used to evaluate gas-phase
//! chemistry: NASA 7-coefficient thermodynamics, mass-action kinetics with
//! Arrhenius, three-body and Lindemann / Troe falloff rates, reverse rates
//! from equilibrium constants, and an adiabatic constant-pressure ideal-gas
//! reactor integrated with the SciPy-BDF port in `tk-core`.
//!
//! Units follow Cantera: kmol, m³, J/kmol, Pa, K. Formulas and numerical
//! conventions (e.g. `SmallNumber` clipping in the Troe blending function,
//! third-body concentration as default·C_tot + Σ(εₖ − default)Cₖ) mirror
//! Cantera 3.x so results agree to rounding error.
#![allow(non_snake_case)]

pub mod mech;
pub mod reactor;

pub use mech::{Arrhenius, Falloff, Mechanism, RateType, Reaction, ThirdBody};

pub const GAS_CONSTANT: f64 = 8314.46261815324; // J/kmol/K
pub const ONE_ATM: f64 = 101325.0;
pub const SMALL_NUMBER: f64 = 1e-300;
