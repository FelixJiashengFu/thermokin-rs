//! Shared numerical building blocks used by every `tk-*` crate.
//!
//! * [`roots`]   – Brent's method and a bracketed (safeguarded) Newton solver
//! * [`cubic`]   – real roots of cubic polynomials (for cubic equations of state)
//! * [`linalg`]  – dense LU factorisation with partial pivoting
//! * [`special`] – Lambert W (principal branch)
//! * [`ode`]     – variable-order, variable-step BDF/NDF stiff integrator
//!   (a line-by-line port of SciPy's `solve_ivp(method="BDF")`, BSD-3-Clause)

pub mod cubic;
pub mod linalg;
pub mod ode;
pub mod roots;
pub mod quad;
pub mod special;

/// Ideal gas constant used by the *chemicals*/*thermo*/*fluids* family, J/(mol K).
/// (`scipy.constants.R` = 8.314462618, the 2018 CODATA exact value.)
pub const R: f64 = 8.314_462_618_153_24;
