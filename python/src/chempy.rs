//! `thermokin_rs.chempy`: mass-action kinetics and equilibrium speciation.
#![allow(non_snake_case)]

use crate::util::{mat2, to_py_mat, to_py_vec};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use rayon::prelude::*;
use tk_chempy::equilibrium::EqSystem;
use tk_chempy::kinetics::MassAction;

fn verr<E: std::fmt::Display>(e: E) -> PyErr { PyValueError::new_err(e.to_string()) }

fn atol_vec(atol: &Bound<'_, PyAny>, n: usize) -> PyResult<Vec<f64>> {
    if let Ok(v) = atol.extract::<f64>() { return Ok(vec![v]); }
    let v = crate::util::vec1(atol)?;
    if v.len() != n && v.len() != 1 { return Err(PyValueError::new_err("atol must be a scalar or one value per species")); }
    Ok(v)
}

#[pyclass(name = "MassAction", module = "thermokin_rs.chempy", frozen)]
pub struct PyMassAction { inner: MassAction }

#[pymethods]
impl PyMassAction {
    /// MassAction(reac, inact, prod, k): stoichiometry matrices (n_rxn, n_species)
    /// and one rate constant per reaction.
    #[new]
    fn new(reac: &Bound<'_, PyAny>, inact: &Bound<'_, PyAny>, prod: &Bound<'_, PyAny>, k: Vec<f64>) -> PyResult<Self> {
        let (m, n, r) = mat2(reac)?;
        let (m2, n2, i) = mat2(inact)?;
        let (m3, n3, p) = mat2(prod)?;
        if (m, n) != (m2, n2) || (m, n) != (m3, n3) || m != k.len() { return Err(PyValueError::new_err("inconsistent shapes")); }
        Ok(PyMassAction { inner: MassAction::new(n, &r, &i, &p, k).map_err(verr)? })
    }
    #[getter]
    fn n_species(&self) -> usize { self.inner.n }
    #[getter]
    fn n_reactions(&self) -> usize { self.inner.m }

    /// Reaction rates at concentrations c (optionally with other rate constants k).
    #[pyo3(signature = (c, k=None))]
    fn rates<'py>(&self, py: Python<'py>, c: Vec<f64>, k: Option<Vec<f64>>) -> PyResult<Bound<'py, numpy::PyArray1<f64>>> {
        let k = k.unwrap_or_else(|| self.inner.k.clone());
        let mut out = vec![0.0; self.inner.m];
        self.inner.rates(&k, &c, &mut out);
        Ok(to_py_vec(py, out))
    }
    /// dc/dt.
    #[pyo3(signature = (c, k=None))]
    fn rhs<'py>(&self, py: Python<'py>, c: Vec<f64>, k: Option<Vec<f64>>) -> PyResult<Bound<'py, numpy::PyArray1<f64>>> {
        let k = k.unwrap_or_else(|| self.inner.k.clone());
        let mut out = vec![0.0; self.inner.n];
        self.inner.rhs(&k, &c, &mut out);
        Ok(to_py_vec(py, out))
    }
    /// Analytic Jacobian ∂(dc/dt)/∂c.
    #[pyo3(signature = (c, k=None))]
    fn jac<'py>(&self, py: Python<'py>, c: Vec<f64>, k: Option<Vec<f64>>) -> PyResult<Bound<'py, numpy::PyArray2<f64>>> {
        let k = k.unwrap_or_else(|| self.inner.k.clone());
        let n = self.inner.n;
        let mut out = vec![0.0; n * n];
        self.inner.jac(&k, &c, &mut out);
        to_py_mat(py, n, n, out)
    }

    /// Integrate from t[0] through every t (stiff BDF, analytic Jacobian;
    /// atol defaults to 1e-12).
    /// Returns (t, c) with c of shape (len(t), n_species).
    #[pyo3(signature = (t, c0, k=None, rtol=1e-8, atol=None, first_step=None))]
    #[allow(clippy::too_many_arguments)]
    fn integrate<'py>(&self, py: Python<'py>, t: Vec<f64>, c0: Vec<f64>, k: Option<Vec<f64>>, rtol: f64, atol: Option<&Bound<'py, PyAny>>, first_step: Option<f64>) -> PyResult<(Bound<'py, numpy::PyArray1<f64>>, Bound<'py, numpy::PyArray2<f64>>)> {
        let n = self.inner.n;
        if c0.len() != n { return Err(PyValueError::new_err("c0 has the wrong length")); }
        if t.is_empty() { return Err(PyValueError::new_err("t is empty")); }
        let at = match atol { Some(a) => atol_vec(a, n)?, None => vec![1e-12] };
        let sol = py.detach(|| self.inner.integrate(k.as_deref(), &t, &c0, rtol, &at, first_step));
        if !sol.success { return Err(PyValueError::new_err(format!("integration failed: {}", sol.message))); }
        let rows = sol.t.len();
        let flat: Vec<f64> = sol.y.into_iter().flatten().collect();
        Ok((to_py_vec(py, sol.t), to_py_mat(py, rows, n, flat)?))
    }

    /// Integrate many initial conditions and/or rate-constant sets in parallel.
    /// c0s: (B, n) or (n,); ks: (B, m), (m,) or None. Returns c of shape (B, len(t), n)
    /// (NaN rows for failed integrations).
    #[pyo3(signature = (t, c0s, ks=None, rtol=1e-8, atol=None, first_step=None))]
    #[allow(clippy::too_many_arguments)]
    fn integrate_batch<'py>(&self, py: Python<'py>, t: Vec<f64>, c0s: &Bound<'py, PyAny>, ks: Option<&Bound<'py, PyAny>>, rtol: f64, atol: Option<&Bound<'py, PyAny>>, first_step: Option<f64>) -> PyResult<Bound<'py, numpy::PyArray3<f64>>> {
        let (n, m) = (self.inner.n, self.inner.m);
        let c = rows_of(c0s, n, "c0s")?;
        let kk = match ks { Some(k) => rows_of(k, m, "ks")?, None => vec![self.inner.k.clone()] };
        let b = c.len().max(kk.len());
        if (c.len() != 1 && c.len() != b) || (kk.len() != 1 && kk.len() != b) { return Err(PyValueError::new_err("c0s and ks must have the same number of rows (or one)")); }
        let at = match atol { Some(a) => atol_vec(a, n)?, None => vec![1e-12] };
        let nt = t.len();
        let out: Vec<f64> = py.detach(|| {
            (0..b).into_par_iter().flat_map_iter(|i| {
                let ci = &c[if c.len() == 1 { 0 } else { i }];
                let ki = &kk[if kk.len() == 1 { 0 } else { i }];
                let sol = self.inner.integrate(Some(ki), &t, ci, rtol, &at, first_step);
                if sol.success && sol.y.len() == nt { sol.y.into_iter().flatten().collect::<Vec<f64>>() } else { vec![f64::NAN; nt * n] }
            }).collect()
        });
        let arr = numpy::ndarray::Array3::from_shape_vec((b, nt, n), out).map_err(verr)?;
        Ok(numpy::IntoPyArray::into_pyarray(arr, py))
    }
}

fn rows_of(obj: &Bound<'_, PyAny>, width: usize, name: &str) -> PyResult<Vec<Vec<f64>>> {
    if let Ok((r, c, v)) = mat2(obj) {
        if c != width { return Err(PyValueError::new_err(format!("{name} must have {width} columns"))); }
        return Ok((0..r).map(|i| v[i * c..(i + 1) * c].to_vec()).collect());
    }
    let v = crate::util::vec1(obj)?;
    if v.len() != width { return Err(PyValueError::new_err(format!("{name} must have length {width}"))); }
    Ok(vec![v])
}

#[pyclass(name = "EqSystem", module = "thermokin_rs.chempy", frozen)]
pub struct PyEqSystem { inner: EqSystem }

#[pymethods]
impl PyEqSystem {
    /// EqSystem(stoichs, K, invariants=None): net stoichiometry (n_eq, n_species),
    /// products positive; equilibrium constants; optional conservation vectors.
    #[new]
    #[pyo3(signature = (stoichs, K, invariants=None))]
    fn new(stoichs: &Bound<'_, PyAny>, K: Vec<f64>, invariants: Option<&Bound<'_, PyAny>>) -> PyResult<Self> {
        let (m, n, nu) = mat2(stoichs)?;
        if m != K.len() { return Err(PyValueError::new_err("one K per equilibrium")); }
        let inv = match invariants { Some(o) => { let (r, c, v) = mat2(o)?; if c != n { return Err(PyValueError::new_err("invariants must have n_species columns")); } Some((r, v)) } None => None };
        Ok(PyEqSystem { inner: EqSystem::new(n, nu, &K, inv).map_err(verr)? })
    }
    /// Equilibrium concentrations from initial concentrations c0.
    /// Returns (c, info) where info has iterations, success, residual.
    fn root<'py>(&self, py: Python<'py>, c0: Vec<f64>) -> PyResult<(Bound<'py, numpy::PyArray1<f64>>, Bound<'py, PyDict>)> {
        let r = py.detach(|| self.inner.solve(&c0)).map_err(verr)?;
        let d = PyDict::new(py);
        d.set_item("iterations", r.iterations)?;
        d.set_item("success", r.success)?;
        d.set_item("residual", r.residual)?;
        Ok((to_py_vec(py, r.c), d))
    }
    /// Solve many initial compositions (rows of c0s) in parallel; NaN rows on failure.
    fn root_batch<'py>(&self, py: Python<'py>, c0s: &Bound<'py, PyAny>) -> PyResult<Bound<'py, numpy::PyArray2<f64>>> {
        let n = self.inner.n;
        let rows = rows_of(c0s, n, "c0s")?;
        let b = rows.len();
        let out: Vec<f64> = py.detach(|| rows.par_iter().flat_map_iter(|c0| match self.inner.solve(c0) {
            Ok(r) if r.success => r.c,
            _ => vec![f64::NAN; n],
        }).collect());
        to_py_mat(py, b, n, out)
    }
}

pub fn register(parent: &Bound<'_, PyModule>) -> PyResult<()> {
    let m = PyModule::new(parent.py(), "chempy")?;
    m.add_class::<PyMassAction>()?;
    m.add_class::<PyEqSystem>()?;
    parent.add_submodule(&m)?;
    Ok(())
}
