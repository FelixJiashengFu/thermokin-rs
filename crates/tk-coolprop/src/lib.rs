//! Multiparameter Helmholtz-energy EOS for pure fluids, evaluated from the
//! fluid definitions that CoolProp ships (its `get_fluid_param_string(name,
//! "JSON")`).
//!
//! α(δ, τ) = α⁰ + αʳ with δ = ρ/ρ_r and τ = T_r/T. Supported term types cover
//! the large majority of CoolProp's fluids:
//! residual — Power, Exponential, Gaussian, NonAnalytic (IAPWS-95 / Span–Wagner
//! CO₂); ideal — Lead, LogTau, PlanckEinstein, PlanckEinsteinGeneralized,
//! Power, EnthalpyEntropyOffset, CP0Constant, CP0PolyT. Fluids using other
//! terms are rejected at load time.
#![allow(non_snake_case)]

pub mod eos;
pub mod solve;
pub mod api;

pub use eos::{Derivs, Fluid, Props};
pub use solve::{Phase, Sat};
pub use api::{Key, Pair};
