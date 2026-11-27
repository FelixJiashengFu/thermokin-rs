#![allow(non_snake_case)]
//! `thermokin_rs._core` — PyO3 extension exposing every `tk-*` crate as a submodule.
use pyo3::prelude::*;

pub mod util;
mod chemicals;
mod fluids;
mod ht;

#[pymodule]
fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    chemicals::register(m)?;
    fluids::register(m)?;
    ht::register(m)?;
    Ok(())
}
