//! Numerical kernels behind two ChemPy workflows:
//!
//! * [`kinetics`]: mass-action rate laws `rᵣ = kᵣ Πᵢ cᵢ^νᵢᵣ` and their analytic
//!   Jacobian, integrated with the SciPy-BDF port in `tk-core` (ChemPy builds
//!   the same right-hand side symbolically via SymPy and hands it to
//!   `pyodesys`/LSODA).
//! * [`equilibrium`]: speciation of a closed system of simultaneous
//!   equilibria (ChemPy's `EqSystem.root`), solved through the convex dual so
//!   Newton's method converges from any starting point.
pub mod equilibrium;
pub mod kinetics;
