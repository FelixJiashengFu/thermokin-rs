//! Rust ports of numerical hot paths from the `thermo` Python library
//! (Caleb Bell and contributors, MIT licence): mixture cubic equations of
//! state (PR, SRK), a stability-tested vapour–liquid PT flash, and the NRTL,
//! Wilson, UNIQUAC and UNIFAC activity-coefficient models.
#![allow(non_snake_case)]
pub mod activity;
pub mod cubic;
pub mod flash;

pub use cubic::{CubicKind, CubicMix, Root};
pub use flash::{flash_tp, flash_tp_with, FlashSettings, FlashTP, PhaseLabel};

/// Flash many (T, P, z) points; `zs` is row-major (rows × N), or a single row
/// shared by every point.
pub fn flash_tp_batch(eos: &CubicMix, Ts: &[f64], Ps: &[f64], zs: &[f64], parallel: bool) -> Vec<Result<FlashTP, tk_chemicals::flash::FlashError>> {
    use rayon::prelude::*;
    let n = eos.n;
    let rows = Ts.len().max(Ps.len()).max(zs.len() / n);
    let pick = |v: &[f64], r: usize| if v.len() == 1 { v[0] } else { v[r] };
    let row_z = |r: usize| if zs.len() == n { &zs[..] } else { &zs[r * n..(r + 1) * n] };
    let f = |r: usize| flash_tp(eos, pick(Ts, r), pick(Ps, r), row_z(r));
    if parallel { (0..rows).into_par_iter().map(f).collect() } else { (0..rows).map(f).collect() }
}
