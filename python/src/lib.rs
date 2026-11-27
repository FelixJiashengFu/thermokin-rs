#![allow(non_snake_case)]
//! `thermokin_rs._core` — PyO3 extension exposing every `tk-*` crate as a submodule.
use pyo3::prelude::*;

pub mod util;
pub use tk_pyutil::bfn;
mod chemicals;
mod fluids;
mod ht;
mod thermo;
mod chempy;
mod cantera;
mod coolprop;
mod calphad;

#[pymodule]
fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    chemicals::register(m)?;
    fluids::register(m)?;
    ht::register(m)?;
    thermo::register(m)?;
    chempy::register(m)?;
    cantera::register(m)?;
    coolprop::register(m)?;
    calphad::register(m)?;
    Ok(())
}
