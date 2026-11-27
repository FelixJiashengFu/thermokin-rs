//! Python bindings for `tk-fluids` (module `thermokin_rs.fluids`).
use crate::bfn;
use crate::util::{broadcast, Arg};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use tk_fluids::{atmosphere, compressible as cm, drag, friction as fr};

fn a<'py>(o: &Bound<'py, PyAny>) -> PyResult<Arg<'py>> { Arg::from_py(o) }
fn opt<'py>(o: Option<&Bound<'py, PyAny>>, d: f64) -> PyResult<Arg<'py>> { match o { Some(x) => Arg::from_py(x), None => Ok(Arg::S(d)) } }

bfn!(friction_laminar, fr::friction_laminar, [Re], []);
bfn!(Blasius, fr::blasius, [Re], []);
bfn!(Colebrook, fr::colebrook, [Re, eD], []);
bfn!(Swamee_Jain_1976, fr::swamee_jain_1976, [Re, eD], []);
bfn!(Churchill_1977, fr::churchill_1977, [Re, eD], []);
bfn!(Haaland, fr::haaland, [Re, eD], []);
bfn!(Serghides_1, fr::serghides_1, [Re, eD], []);
bfn!(Reynolds, tk_fluids::reynolds, [V, D, rho, mu], []);
bfn!(P_isothermal_critical_flow, cm::p_isothermal_critical_flow, [P, fd, D, L], []);

#[pyfunction]
#[pyo3(signature = (Re, eD, fast=false))]
#[allow(non_snake_case)]
fn Clamond<'py>(py: Python<'py>, Re: &Bound<'py, PyAny>, eD: &Bound<'py, PyAny>, fast: bool) -> PyResult<Py<PyAny>> {
    broadcast(py, [a(Re)?, a(eD)?], |[re, ed]| fr::clamond(re, ed, fast))
}

fn fmethod(m: Option<&str>) -> PyResult<fr::FrictionMethod> {
    fr::FrictionMethod::parse(m).ok_or_else(|| PyValueError::new_err(format!("friction Method {m:?} is not implemented in thermokin_rs")))
}

#[pyfunction]
#[pyo3(signature = (Re, eD=None, Method=None, Darcy=true))]
#[allow(non_snake_case)]
fn friction_factor<'py>(py: Python<'py>, Re: &Bound<'py, PyAny>, eD: Option<&Bound<'py, PyAny>>, Method: Option<&str>, Darcy: bool) -> PyResult<Py<PyAny>> {
    let m = fmethod(Method)?;
    broadcast(py, [a(Re)?, opt(eD, 0.0)?], |[re, ed]| fr::friction_factor(re, ed, m, Darcy))
}

#[pyfunction]
#[pyo3(signature = (m, rho, mu, D, roughness=None, L=None, Method=None))]
#[allow(non_snake_case, clippy::too_many_arguments)]
fn one_phase_dP<'py>(py: Python<'py>, m: &Bound<'py, PyAny>, rho: &Bound<'py, PyAny>, mu: &Bound<'py, PyAny>, D: &Bound<'py, PyAny>, roughness: Option<&Bound<'py, PyAny>>, L: Option<&Bound<'py, PyAny>>, Method: Option<&str>) -> PyResult<Py<PyAny>> {
    let me = fmethod(Method)?;
    broadcast(py, [a(m)?, a(rho)?, a(mu)?, a(D)?, opt(roughness, 0.0)?, opt(L, 1.0)?], |[m, rho, mu, d, r, l]| fr::one_phase_dP(m, rho, mu, d, r, l, me))
}

fn dmethod(m: Option<&str>) -> PyResult<drag::DragMethod> {
    drag::DragMethod::parse(m).ok_or_else(|| PyValueError::new_err(format!("drag Method {m:?} is not implemented in thermokin_rs")))
}

#[pyfunction]
#[pyo3(signature = (Re, Method=None))]
#[allow(non_snake_case)]
fn drag_sphere<'py>(py: Python<'py>, Re: &Bound<'py, PyAny>, Method: Option<&str>) -> PyResult<Py<PyAny>> {
    let m = dmethod(Method)?;
    broadcast(py, [a(Re)?], |[re]| drag::drag_sphere(re, m))
}

#[pyfunction]
#[pyo3(signature = (D, rhop, rho, mu, Method=None))]
#[allow(non_snake_case)]
fn v_terminal<'py>(py: Python<'py>, D: &Bound<'py, PyAny>, rhop: &Bound<'py, PyAny>, rho: &Bound<'py, PyAny>, mu: &Bound<'py, PyAny>, Method: Option<&str>) -> PyResult<Py<PyAny>> {
    let m = dmethod(Method)?;
    broadcast(py, [a(D)?, a(rhop)?, a(rho)?, a(mu)?], |[d, rp, r, mu]| drag::v_terminal(d, rp, r, mu, m))
}

/// `fluids.isothermal_gas`; solves for whichever of m, L, P2 is None
/// (P1/D unknowns are not implemented).  Float arguments broadcast.
#[pyfunction]
#[pyo3(signature = (rho, fd, P1=None, P2=None, L=None, D=None, m=None))]
#[allow(non_snake_case, clippy::too_many_arguments)]
fn isothermal_gas<'py>(py: Python<'py>, rho: &Bound<'py, PyAny>, fd: &Bound<'py, PyAny>, P1: Option<&Bound<'py, PyAny>>, P2: Option<&Bound<'py, PyAny>>, L: Option<&Bound<'py, PyAny>>, D: Option<&Bound<'py, PyAny>>, m: Option<&Bound<'py, PyAny>>) -> PyResult<Py<PyAny>> {
    match (P1, P2, L, D, m) {
        (Some(p1), Some(p2), Some(l), Some(d), None) => broadcast(py, [a(rho)?, a(fd)?, a(p1)?, a(p2)?, a(l)?, a(d)?], |[r, f, p1, p2, l, d]| cm::isothermal_gas_m(r, f, p1, p2, l, d)),
        (Some(p1), Some(p2), None, Some(d), Some(m)) => broadcast(py, [a(rho)?, a(fd)?, a(p1)?, a(p2)?, a(d)?, a(m)?], |[r, f, p1, p2, d, m]| cm::isothermal_gas_L(r, f, p1, p2, d, m)),
        (Some(p1), None, Some(l), Some(d), Some(m)) => broadcast(py, [a(rho)?, a(fd)?, a(p1)?, a(l)?, a(d)?, a(m)?], |[r, f, p1, l, d, m]| cm::isothermal_gas_P2(r, f, p1, l, d, m)),
        _ => Err(PyValueError::new_err("thermokin_rs.fluids.isothermal_gas solves for m, L or P2 only")),
    }
}

macro_rules! gas_eq_fn {
    ($name:ident, $f:path) => {
        #[pyfunction]
        #[pyo3(signature = (SG, Tavg, L=None, D=None, P1=None, P2=None, Q=None, Ts=288.7, Ps=101325.0, Zavg=1.0, E=0.92))]
        #[allow(non_snake_case, clippy::too_many_arguments)]
        fn $name(SG: f64, Tavg: f64, L: Option<f64>, D: Option<f64>, P1: Option<f64>, P2: Option<f64>, Q: Option<f64>, Ts: f64, Ps: f64, Zavg: f64, E: f64) -> PyResult<f64> {
            let unk = match (Q, D, P1, P2, L) {
                (None, Some(_), Some(_), Some(_), Some(_)) => cm::Unknown::Q,
                (Some(_), None, Some(_), Some(_), Some(_)) => cm::Unknown::D,
                (Some(_), Some(_), None, Some(_), Some(_)) => cm::Unknown::P1,
                (Some(_), Some(_), Some(_), None, Some(_)) => cm::Unknown::P2,
                (Some(_), Some(_), Some(_), Some(_), None) => cm::Unknown::L,
                _ => return Err(PyValueError::new_err("solve for exactly one of Q, D, P1, P2, L")),
            };
            let n = f64::NAN;
            Ok($f(SG, Tavg, L.unwrap_or(n), D.unwrap_or(n), P1.unwrap_or(n), P2.unwrap_or(n), Q.unwrap_or(n), Ts, Ps, Zavg, E, unk))
        }
    };
}
gas_eq_fn!(Panhandle_A, cm::panhandle_a);
gas_eq_fn!(Weymouth, cm::weymouth);

/// U.S. Standard Atmosphere 1976 at altitude(s) `Z`; returns a dict of
/// floats/arrays with keys T, P, rho, v_sonic, mu, k, g, H.
#[pyfunction]
#[pyo3(signature = (Z, dT=None))]
#[allow(non_snake_case)]
fn ATMOSPHERE_1976<'py>(py: Python<'py>, Z: &Bound<'py, PyAny>, dT: Option<&Bound<'py, PyAny>>) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    macro_rules! field { ($k:literal, $f:ident) => {
        d.set_item($k, broadcast(py, [a(Z)?, opt(dT, 0.0)?], |[z, dt]| atmosphere::atmosphere_1976(z, dt).$f)?)?;
    }; }
    field!("T", T); field!("P", P); field!("rho", rho); field!("v_sonic", v_sonic);
    field!("mu", mu); field!("k", k); field!("g", g); field!("H", H);
    Ok(d)
}

pub fn register(parent: &Bound<'_, PyModule>) -> PyResult<()> {
    let m = PyModule::new(parent.py(), "fluids")?;
    macro_rules! add { ($($f:ident),* $(,)?) => { $( m.add_function(wrap_pyfunction!($f, &m)?)?; )* }; }
    add!(friction_laminar, Blasius, Colebrook, Clamond, Swamee_Jain_1976, Churchill_1977, Haaland, Serghides_1,
         friction_factor, one_phase_dP, Reynolds, drag_sphere, v_terminal, isothermal_gas, P_isothermal_critical_flow,
         Panhandle_A, Weymouth, ATMOSPHERE_1976);
    parent.add_submodule(&m)?;
    Ok(())
}
