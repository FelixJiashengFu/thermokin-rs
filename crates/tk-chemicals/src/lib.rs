//! Rust ports of numerical hot paths from **chemicals** (Caleb Bell et al., MIT).
//! <https://github.com/CalebBell/chemicals>
//!
//! Every function keeps the formula, constants and edge-case handling of the
//! Python original so results agree to floating-point round-off; the test
//! suite in `tests/test_chemicals.py` checks that against the installed
//! `chemicals` package.  Units are SI throughout, exactly as in `chemicals`.

pub mod flash;
pub mod heat_capacity;
pub mod misc;
pub mod vapor_pressure;
pub mod viscosity;
pub mod volume;

pub use tk_core::R;
