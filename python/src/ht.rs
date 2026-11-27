//! Python bindings for `tk-ht` (module `thermokin_rs.ht`).
use crate::util::{broadcast, Arg};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use tk_ht::{conv, hx};

fn a<'py>(o: &Bound<'py, PyAny>) -> PyResult<Arg<'py>> { Arg::from_py(o) }

fn hxtype(s: &str, n: Option<u32>) -> PyResult<hx::HxType> {
    hx::HxType::parse(s, n).ok_or_else(|| PyValueError::new_err("Input heat exchanger type not recognized"))
}

#[pyfunction]
#[pyo3(signature = (NTU, Cr, subtype="counterflow", n_shell_tube=None))]
#[allow(non_snake_case)]
fn effectiveness_from_NTU<'py>(py: Python<'py>, NTU: &Bound<'py, PyAny>, Cr: &Bound<'py, PyAny>, subtype: &str, n_shell_tube: Option<u32>) -> PyResult<Py<PyAny>> {
    let t = hxtype(subtype, n_shell_tube)?;
    broadcast(py, [a(NTU)?, a(Cr)?], |[n, c]| hx::effectiveness_from_ntu(n, c, t))
}

#[pyfunction]
#[pyo3(signature = (effectiveness, Cr, subtype="counterflow", n_shell_tube=None))]
#[allow(non_snake_case)]
fn NTU_from_effectiveness<'py>(py: Python<'py>, effectiveness: &Bound<'py, PyAny>, Cr: &Bound<'py, PyAny>, subtype: &str, n_shell_tube: Option<u32>) -> PyResult<Py<PyAny>> {
    let t = hxtype(subtype, n_shell_tube)?;
    broadcast(py, [a(effectiveness)?, a(Cr)?], |[e, c]| hx::ntu_from_effectiveness(e, c, t))
}

#[pyfunction]
#[pyo3(signature = (Thi, Tho, Tci, Tco, counterflow=true))]
#[allow(non_snake_case)]
fn LMTD<'py>(py: Python<'py>, Thi: &Bound<'py, PyAny>, Tho: &Bound<'py, PyAny>, Tci: &Bound<'py, PyAny>, Tco: &Bound<'py, PyAny>, counterflow: bool) -> PyResult<Py<PyAny>> {
    broadcast(py, [a(Thi)?, a(Tho)?, a(Tci)?, a(Tco)?], |[h1, h2, c1, c2]| hx::lmtd(h1, h2, c1, c2, counterflow))
}

#[pyfunction]
#[pyo3(signature = (Thi, Tho, Tci, Tco, shells=1))]
#[allow(non_snake_case)]
fn F_LMTD_Fakheri<'py>(py: Python<'py>, Thi: &Bound<'py, PyAny>, Tho: &Bound<'py, PyAny>, Tci: &Bound<'py, PyAny>, Tco: &Bound<'py, PyAny>, shells: u32) -> PyResult<Py<PyAny>> {
    let s = shells as f64;
    broadcast(py, [a(Thi)?, a(Tho)?, a(Tci)?, a(Tco)?], |[h1, h2, c1, c2]| hx::f_lmtd_fakheri(h1, h2, c1, c2, s))
}

#[pyfunction]
#[pyo3(signature = (Re, Pr, eD=0.0, Di=None, x=None, fd=None, Method=None))]
#[allow(non_snake_case, clippy::too_many_arguments)]
fn Nu_conv_internal<'py>(py: Python<'py>, Re: &Bound<'py, PyAny>, Pr: &Bound<'py, PyAny>, eD: f64, Di: Option<f64>, x: Option<f64>, fd: Option<f64>, Method: Option<&str>) -> PyResult<Py<PyAny>> {
    if Di.is_some() || x.is_some() { return Err(PyValueError::new_err("entry-length (Di, x) methods are not implemented in thermokin_rs")); }
    let m = conv::InternalMethod::parse(Method).ok_or_else(|| PyValueError::new_err(format!("Method {Method:?} not implemented in thermokin_rs")))?;
    let fdv = fd.unwrap_or(f64::NAN);
    broadcast(py, [a(Re)?, a(Pr)?], |[re, pr]| conv::nu_conv_internal(re, pr, eD, fdv, m))
}

#[pyfunction]
#[pyo3(signature = (Re, Pr, heating=true, revised=true))]
#[allow(non_snake_case)]
fn turbulent_Dittus_Boelter<'py>(py: Python<'py>, Re: &Bound<'py, PyAny>, Pr: &Bound<'py, PyAny>, heating: bool, revised: bool) -> PyResult<Py<PyAny>> {
    broadcast(py, [a(Re)?, a(Pr)?], |[re, pr]| conv::turbulent_dittus_boelter(re, pr, heating, revised))
}

macro_rules! fd3 { ($name:ident, $f:path) => {
    #[pyfunction] #[allow(non_snake_case)]
    fn $name<'py>(py: Python<'py>, Re: &Bound<'py, PyAny>, Pr: &Bound<'py, PyAny>, fd: &Bound<'py, PyAny>) -> PyResult<Py<PyAny>> {
        broadcast(py, [a(Re)?, a(Pr)?, a(fd)?], |[re, pr, f]| $f(re, pr, f))
    }
}; }
fd3!(turbulent_Gnielinski, conv::turbulent_gnielinski);
fd3!(turbulent_Churchill_Zajic, conv::turbulent_churchill_zajic);
fd3!(turbulent_Petukhov_Kirillov_Popov, conv::turbulent_petukhov_kirillov_popov);
fd3!(turbulent_Martinelli, conv::turbulent_martinelli);

macro_rules! two { ($name:ident, $f:path, $x:ident, $y:ident) => {
    #[pyfunction] #[allow(non_snake_case)]
    fn $name<'py>(py: Python<'py>, $x: &Bound<'py, PyAny>, $y: &Bound<'py, PyAny>) -> PyResult<Py<PyAny>> {
        broadcast(py, [a($x)?, a($y)?], |[p, q]| $f(p, q))
    }
}; }
two!(turbulent_Sieder_Tate, conv::turbulent_sieder_tate, Re, Pr);
two!(turbulent_Colburn, conv::turbulent_colburn, Re, Pr);
two!(Nu_cylinder_Churchill_Bernstein, conv::nu_cylinder_churchill_bernstein, Re, Pr);
two!(Nu_vertical_plate_Churchill, conv::nu_vertical_plate_churchill, Pr, Gr);
two!(Nu_sphere_Churchill, conv::nu_sphere_churchill, Pr, Gr);
two!(Nu_horizontal_cylinder_Churchill_Chu, conv::nu_horizontal_cylinder_churchill_chu, Pr, Gr);

#[pyfunction]
#[pyo3(signature = (Re, Pr, Prw=None))]
#[allow(non_snake_case)]
fn Nu_cylinder_Zukauskas<'py>(py: Python<'py>, Re: &Bound<'py, PyAny>, Pr: &Bound<'py, PyAny>, Prw: Option<&Bound<'py, PyAny>>) -> PyResult<Py<PyAny>> {
    let w = match Prw { Some(p) => a(p)?, None => Arg::S(f64::NAN) };
    broadcast(py, [a(Re)?, a(Pr)?, w], |[re, pr, pw]| conv::nu_cylinder_zukauskas(re, pr, pw))
}

pub fn register(parent: &Bound<'_, PyModule>) -> PyResult<()> {
    let m = PyModule::new(parent.py(), "ht")?;
    macro_rules! add { ($($f:ident),* $(,)?) => { $( m.add_function(wrap_pyfunction!($f, &m)?)?; )* }; }
    add!(effectiveness_from_NTU, NTU_from_effectiveness, LMTD, F_LMTD_Fakheri, Nu_conv_internal, turbulent_Dittus_Boelter,
         turbulent_Gnielinski, turbulent_Churchill_Zajic, turbulent_Petukhov_Kirillov_Popov, turbulent_Martinelli,
         turbulent_Sieder_Tate, turbulent_Colburn, Nu_cylinder_Churchill_Bernstein, Nu_cylinder_Zukauskas,
         Nu_vertical_plate_Churchill, Nu_sphere_Churchill, Nu_horizontal_cylinder_Churchill_Chu);
    parent.add_submodule(&m)?;
    Ok(())
}
