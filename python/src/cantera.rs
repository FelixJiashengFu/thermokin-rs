//! `thermokin_rs.cantera`: gas-phase thermo, kinetics and a const-P reactor.
#![allow(non_snake_case)]

use crate::util::{mat2, to_py_mat, to_py_vec, vec1};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use rayon::prelude::*;
use tk_cantera::mech::{Arrhenius, Falloff, Mechanism, RateType, Reaction, ThirdBody};
use tk_cantera::reactor::integrate_const_p;

fn verr<E: std::fmt::Display>(e: E) -> PyErr { PyValueError::new_err(e.to_string()) }

fn get<'py, T: FromPyObjectOwned<'py>>(d: &Bound<'py, PyDict>, key: &str) -> PyResult<T> {
    d.get_item(key)?.ok_or_else(|| PyValueError::new_err(format!("reaction spec is missing '{key}'")))?.extract().map_err(Into::into)
}
use pyo3::conversion::FromPyObjectOwned;

fn arr(t: (f64, f64, f64)) -> Arrhenius { Arrhenius { A: t.0, b: t.1, Ea_R: t.2 } }

fn parse_reaction(d: &Bound<'_, PyDict>) -> PyResult<Reaction> {
    let reac: Vec<(usize, f64)> = get(d, "reac")?;
    let prod: Vec<(usize, f64)> = get(d, "prod")?;
    let orders: Vec<(usize, f64)> = get(d, "orders")?;
    let reversible: bool = get(d, "reversible")?;
    let kind: String = get(d, "type")?;
    let high = arr(get(d, "high")?);
    let tb = || -> PyResult<ThirdBody> {
        Ok(ThirdBody { default: get(d, "default_efficiency")?, excess: get(d, "efficiencies")?, mass_action: get(d, "mass_action")? })
    };
    let rate = match kind.as_str() {
        "elementary" => RateType::Elementary(high),
        "three-body" => RateType::ThreeBody(high, tb()?),
        "lindemann" => RateType::Falloff { high, low: arr(get(d, "low")?), tb: tb()?, kind: Falloff::Lindemann },
        "troe" => {
            let c: Vec<f64> = get(d, "troe")?;
            RateType::Falloff { high, low: arr(get(d, "low")?), tb: tb()?, kind: Falloff::troe(&c) }
        }
        other => return Err(PyValueError::new_err(format!("unsupported reaction type '{other}'"))),
    };
    let orders = if orders.is_empty() { reac.clone() } else { orders };
    Ok(Reaction { reac, prod, orders, reversible, rate })
}

#[pyclass(name = "Mechanism", module = "thermokin_rs.cantera", frozen)]
pub struct PyMechanism { inner: Mechanism }

fn state_rows(T: &Bound<'_, PyAny>, P: &Bound<'_, PyAny>, Y: &Bound<'_, PyAny>, n: usize) -> PyResult<(Vec<f64>, Vec<f64>, Vec<f64>, usize, usize)> {
    let ts = vec1(T)?;
    let ps = vec1(P)?;
    let (yr, yv) = match mat2(Y) {
        Ok((r, c, v)) => { if c != n { return Err(PyValueError::new_err("Y must have n_species columns")); } (r, v) }
        Err(_) => { let v = vec1(Y)?; if v.len() != n { return Err(PyValueError::new_err("Y must have n_species entries")); } (1, v) }
    };
    let rows = ts.len().max(ps.len()).max(yr);
    for (name, l) in [("T", ts.len()), ("P", ps.len()), ("Y", yr)] {
        if l != 1 && l != rows { return Err(PyValueError::new_err(format!("{name} has {l} rows; expected 1 or {rows}"))); }
    }
    Ok((ts, ps, yv, yr, rows))
}

#[pymethods]
impl PyMechanism {
    /// Mechanism(mw, nasa, reactions, p_ref=101325). Use
    /// `thermokin_rs.cantera.from_cantera(gas)` to build one from a Cantera Solution.
    #[new]
    #[pyo3(signature = (mw, nasa, reactions, p_ref=101325.0))]
    fn new(mw: Vec<f64>, nasa: &Bound<'_, PyAny>, reactions: &Bound<'_, PyList>, p_ref: f64) -> PyResult<Self> {
        let (r, c, v) = mat2(nasa)?;
        if c != 15 || r != mw.len() { return Err(PyValueError::new_err("nasa must be (n_species, 15): [Tmid, high a0..a6, low a0..a6]")); }
        let polys: Vec<[f64; 15]> = (0..r).map(|i| { let mut a = [0.0; 15]; a.copy_from_slice(&v[i * 15..(i + 1) * 15]); a }).collect();
        let mut rx = Vec::with_capacity(reactions.len());
        for item in reactions.iter() { rx.push(parse_reaction(item.cast::<PyDict>()?)?); }
        Ok(PyMechanism { inner: Mechanism::new(mw, polys, rx, p_ref).map_err(verr)? })
    }
    #[getter]
    fn n_species(&self) -> usize { self.inner.n }
    #[getter]
    fn n_reactions(&self) -> usize { self.inner.rxns.len() }

    /// (cp/R, h/RT, s/R) of every species at T.
    fn thermo<'py>(&self, py: Python<'py>, T: f64) -> PyResult<(Bound<'py, numpy::PyArray1<f64>>, Bound<'py, numpy::PyArray1<f64>>, Bound<'py, numpy::PyArray1<f64>>)> {
        let t = self.inner.t_state(T);
        Ok((to_py_vec(py, t.cp_R), to_py_vec(py, t.h_RT), to_py_vec(py, t.s_R)))
    }
    fn equilibrium_constants<'py>(&self, py: Python<'py>, T: f64) -> Bound<'py, numpy::PyArray1<f64>> {
        to_py_vec(py, self.inner.kc(&self.inner.t_state(T)))
    }
    /// dict with forward/reverse rate constants, rates of progress and net
    /// production rates at (T, P, Y) — Cantera's names and units.
    fn rates<'py>(&self, py: Python<'py>, T: f64, P: f64, Y: Vec<f64>) -> PyResult<Bound<'py, PyDict>> {
        if Y.len() != self.inner.n { return Err(PyValueError::new_err("Y has the wrong length")); }
        let ts = self.inner.t_state(T);
        let (_, c) = self.inner.concentrations(T, P, &Y);
        let r = self.inner.rates(&ts, &c);
        let d = PyDict::new(py);
        d.set_item("forward_rate_constants", to_py_vec(py, r.kf))?;
        d.set_item("reverse_rate_constants", to_py_vec(py, r.kr))?;
        d.set_item("forward_rates_of_progress", to_py_vec(py, r.ropf))?;
        d.set_item("reverse_rates_of_progress", to_py_vec(py, r.ropr))?;
        d.set_item("net_production_rates", to_py_vec(py, r.wdot))?;
        d.set_item("concentrations", to_py_vec(py, c))?;
        Ok(d)
    }
    /// Net production rates (kmol/m³/s) for one state or many: T, P scalars or
    /// 1-D; Y one row or (rows, n_species). Rows are evaluated in parallel.
    fn net_production_rates<'py>(&self, py: Python<'py>, T: &Bound<'py, PyAny>, P: &Bound<'py, PyAny>, Y: &Bound<'py, PyAny>) -> PyResult<Py<PyAny>> {
        let n = self.inner.n;
        let (ts, ps, yv, yr, rows) = state_rows(T, P, Y, n)?;
        let pick = |v: &[f64], i: usize| if v.len() == 1 { v[0] } else { v[i] };
        let f = |i: usize| { let y = if yr == 1 { &yv[..] } else { &yv[i * n..(i + 1) * n] }; self.inner.net_production_rates(pick(&ts, i), pick(&ps, i), y) };
        let out: Vec<f64> = py.detach(|| if rows >= 16 { (0..rows).into_par_iter().flat_map_iter(f).collect() } else { (0..rows).flat_map(f).collect() });
        if rows == 1 && ts.len() == 1 && ps.len() == 1 && yr == 1 && mat2(Y).is_err() { return Ok(to_py_vec(py, out).into_any().unbind()); }
        Ok(to_py_mat(py, rows, n, out)?.into_any().unbind())
    }
    /// Right-hand side d[T, Y]/dt of the adiabatic constant-pressure reactor.
    fn reactor_rhs<'py>(&self, py: Python<'py>, T: f64, P: f64, Y: Vec<f64>) -> Bound<'py, numpy::PyArray1<f64>> {
        let mut y = vec![T]; y.extend(Y);
        let mut f = vec![0.0; y.len()];
        tk_cantera::reactor::ConstPReactor { mech: &self.inner, P }.derivatives(&y, &mut f);
        to_py_vec(py, f)
    }
    /// The Jacobian the reactor integrator uses, ∂(d[T, Y]/dt)/∂[T, Y].
    fn reactor_jacobian<'py>(&self, py: Python<'py>, T: f64, P: f64, Y: Vec<f64>) -> PyResult<Bound<'py, numpy::PyArray2<f64>>> {
        use tk_core::ode::OdeSystem;
        let mut y = vec![T]; y.extend(Y);
        let nn = y.len();
        let mut j = vec![0.0; nn * nn];
        tk_cantera::reactor::ConstPReactor { mech: &self.inner, P }.jac(0.0, &y, &mut j);
        to_py_mat(py, nn, nn, j)
    }
    /// Adiabatic constant-pressure reactor from (T0, P, Y0) reported at every t
    /// (t[0] is the start). Returns (t, T, Y) with Y of shape (len(t), n_species).
    #[pyo3(signature = (T0, P, Y0, t, rtol=1e-9, atol=1e-15))]
    fn reactor_const_p<'py>(&self, py: Python<'py>, T0: f64, P: f64, Y0: Vec<f64>, t: Vec<f64>, rtol: f64, atol: f64) -> PyResult<(Bound<'py, numpy::PyArray1<f64>>, Bound<'py, numpy::PyArray1<f64>>, Bound<'py, numpy::PyArray2<f64>>)> {
        let n = self.inner.n;
        if Y0.len() != n { return Err(PyValueError::new_err("Y0 has the wrong length")); }
        let sol = py.detach(|| integrate_const_p(&self.inner, T0, P, &Y0, &t, rtol, atol));
        if !sol.success { return Err(PyValueError::new_err(format!("integration failed: {}", sol.message))); }
        let nt = sol.t.len();
        let Ts: Vec<f64> = sol.y.iter().map(|y| y[0]).collect();
        let Ys: Vec<f64> = sol.y.iter().flat_map(|y| y[1..].iter().copied()).collect();
        Ok((to_py_vec(py, sol.t), to_py_vec(py, Ts), to_py_mat(py, nt, n, Ys)?))
    }
    /// Many reactors in parallel. Returns (T of shape (rows, len(t)), Y of shape (rows, len(t), n)).
    #[pyo3(signature = (T0, P, Y0, t, rtol=1e-9, atol=1e-15))]
    #[allow(clippy::too_many_arguments)]
    fn reactor_const_p_batch<'py>(&self, py: Python<'py>, T0: &Bound<'py, PyAny>, P: &Bound<'py, PyAny>, Y0: &Bound<'py, PyAny>, t: Vec<f64>, rtol: f64, atol: f64) -> PyResult<(Bound<'py, numpy::PyArray2<f64>>, Bound<'py, numpy::PyArray3<f64>>)> {
        let n = self.inner.n;
        let (ts, ps, yv, yr, rows) = state_rows(T0, P, Y0, n)?;
        let nt = t.len();
        let pick = |v: &[f64], i: usize| if v.len() == 1 { v[0] } else { v[i] };
        let res: Vec<Vec<Vec<f64>>> = py.detach(|| (0..rows).into_par_iter().map(|i| {
            let y = if yr == 1 { &yv[..] } else { &yv[i * n..(i + 1) * n] };
            let sol = integrate_const_p(&self.inner, pick(&ts, i), pick(&ps, i), y, &t, rtol, atol);
            if sol.success && sol.y.len() == nt { sol.y } else { vec![vec![f64::NAN; n + 1]; nt] }
        }).collect());
        let Tm: Vec<f64> = res.iter().flat_map(|s| s.iter().map(|y| y[0])).collect();
        let Ym: Vec<f64> = res.iter().flat_map(|s| s.iter().flat_map(|y| y[1..].iter().copied())).collect();
        let y3 = numpy::ndarray::Array3::from_shape_vec((rows, nt, n), Ym).map_err(verr)?;
        Ok((to_py_mat(py, rows, nt, Tm)?, numpy::IntoPyArray::into_pyarray(y3, py)))
    }
}

pub fn register(parent: &Bound<'_, PyModule>) -> PyResult<()> {
    let m = PyModule::new(parent.py(), "cantera")?;
    m.add_class::<PyMechanism>()?;
    parent.add_submodule(&m)?;
    Ok(())
}
