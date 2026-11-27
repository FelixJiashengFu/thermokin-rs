//! `thermokin_rs.calphad`: binary CALPHAD equilibria (hull + common tangent).
#![allow(non_snake_case)]

use crate::util::{to_py_vec, vec1};
use numpy::ndarray::{Array2, Array3};
use numpy::IntoPyArray;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use tk_calphad::{Phase, System, TFunc};

type Pieces = Vec<(f64, f64, Vec<(f64, f64, u8)>)>;

fn get<'py, T: pyo3::conversion::FromPyObjectOwned<'py>>(d: &Bound<'py, PyDict>, key: &str) -> PyResult<T> {
    d.get_item(key)?.ok_or_else(|| PyValueError::new_err(format!("phase spec is missing '{key}'")))?.extract().map_err(Into::into)
}

#[pyclass(name = "BinarySystem", module = "thermokin_rs.calphad", frozen)]
pub struct PyBinary { inner: System, components: (String, String) }

#[pymethods]
impl PyBinary {
    /// `phases`: list of dicts with keys name, a, nA_fixed, nB_fixed, gA, gB, L,
    /// where each function is a list of (T_lo, T_hi, [(c, n, m), ...]) pieces
    /// meaning Σ c·T^n·ln(T)^m. Built by :func:`from_pycalphad`.
    #[new]
    #[pyo3(signature = (components, phases, n_samples=400))]
    fn new(components: (String, String), phases: &Bound<'_, PyList>, n_samples: usize) -> PyResult<Self> {
        let mut ps = Vec::new();
        for d in phases.iter() {
            let d = d.cast::<PyDict>()?;
            let tf = |v: Pieces| TFunc { pieces: v };
            let L: Vec<Pieces> = get(d, "L")?;
            ps.push(Phase {
                name: get(d, "name")?, a: get(d, "a")?, nA_fixed: get(d, "nA_fixed")?, nB_fixed: get(d, "nB_fixed")?,
                gA: tf(get(d, "gA")?), gB: tf(get(d, "gB")?), L: L.into_iter().map(tf).collect(),
            });
        }
        if n_samples < 20 { return Err(PyValueError::new_err("n_samples must be at least 20")); }
        let mut sys = System::new(ps);
        sys.n_samples = n_samples;
        Ok(PyBinary { inner: sys, components })
    }

    #[getter] fn phase_names(&self) -> Vec<String> { self.inner.phases.iter().map(|p| p.name.clone()).collect() }
    #[getter] fn components(&self) -> (String, String) { self.components.clone() }

    /// Molar Gibbs energy (per mole of atoms) of one phase at mixing-site
    /// fractions `y` of the second component: returns (x, GM) arrays.
    fn gm<'py>(&self, py: Python<'py>, phase: &str, T: f64, y: &Bound<'py, PyAny>) -> PyResult<(Bound<'py, numpy::PyArray1<f64>>, Bound<'py, numpy::PyArray1<f64>>)> {
        let k = self.index(phase)?;
        let ys = vec1(y)?;
        let (xs, gs): (Vec<f64>, Vec<f64>) = ys.iter().map(|&y| self.inner.gm(k, T, y)).unzip();
        Ok((to_py_vec(py, xs), to_py_vec(py, gs)))
    }

    /// Equilibrium at (T, x_B): dict with Phase, X, NP, MU (μ_A, μ_B), GM.
    fn equilibrium<'py>(&self, py: Python<'py>, T: f64, x: f64) -> PyResult<Bound<'py, PyDict>> {
        if !(0.0..=1.0).contains(&x) { return Err(PyValueError::new_err("x must lie in [0, 1]")); }
        let e = py.detach(|| self.inner.equilibrium(T, x));
        let d = PyDict::new(py);
        d.set_item("Phase", e.phases.iter().map(|&k| self.inner.phases[k].name.clone()).collect::<Vec<_>>())?;
        d.set_item("X", e.x)?;
        d.set_item("NP", e.np)?;
        d.set_item("MU", (e.mu.0, e.mu.1))?;
        d.set_item("GM", e.gm)?;
        Ok(d)
    }

    /// Equilibria on a T × x grid (one hull per temperature, temperatures in
    /// parallel). Returns arrays: phase (nT, nx, 2) int, −1 for none; X, NP,
    /// MU (nT, nx, 2); GM (nT, nx).
    fn equilibrium_grid<'py>(&self, py: Python<'py>, T: &Bound<'py, PyAny>, x: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyDict>> {
        let (ts, xs) = (vec1(T)?, vec1(x)?);
        let res = py.detach(|| self.inner.equilibrium_grid(&ts, &xs));
        let (nt, nx) = (ts.len(), xs.len());
        let mut ph = Array3::<i64>::from_elem((nt, nx, 2), -1);
        let mut X = Array3::<f64>::from_elem((nt, nx, 2), f64::NAN);
        let mut NP = Array3::<f64>::from_elem((nt, nx, 2), f64::NAN);
        let mut MU = Array3::<f64>::from_elem((nt, nx, 2), f64::NAN);
        let mut GM = Array2::<f64>::from_elem((nt, nx), f64::NAN);
        for (i, row) in res.iter().enumerate() {
            for (j, e) in row.iter().enumerate() {
                for (k, &p) in e.phases.iter().enumerate() {
                    ph[[i, j, k]] = p as i64;
                    X[[i, j, k]] = e.x[k];
                    NP[[i, j, k]] = e.np[k];
                }
                MU[[i, j, 0]] = e.mu.0;
                MU[[i, j, 1]] = e.mu.1;
                GM[[i, j]] = e.gm;
            }
        }
        let d = PyDict::new(py);
        d.set_item("phase", ph.into_pyarray(py))?;
        d.set_item("X", X.into_pyarray(py))?;
        d.set_item("NP", NP.into_pyarray(py))?;
        d.set_item("MU", MU.into_pyarray(py))?;
        d.set_item("GM", GM.into_pyarray(py))?;
        Ok(d)
    }

    /// Two-phase tie-lines at each temperature: list (per T) of
    /// (phase_left, x_left, phase_right, x_right), sorted by composition.
    fn tielines(&self, py: Python<'_>, T: &Bound<'_, PyAny>) -> PyResult<Vec<Vec<(String, f64, String, f64)>>> {
        let ts = vec1(T)?;
        let ds = py.detach(|| self.inner.diagrams(&ts));
        let nm = |k: usize| self.inner.phases[k].name.clone();
        Ok(ds.iter().map(|d| d.tielines.iter().map(|(a, b)| (nm(a.phase), a.x, nm(b.phase), b.x)).collect()).collect())
    }
}

impl PyBinary {
    fn index(&self, phase: &str) -> PyResult<usize> {
        self.inner.phases.iter().position(|p| p.name == phase).ok_or_else(|| PyValueError::new_err(format!("unknown phase '{phase}'")))
    }
}

pub fn register(parent: &Bound<'_, PyModule>) -> PyResult<()> {
    let m = PyModule::new(parent.py(), "calphad")?;
    m.add_class::<PyBinary>()?;
    parent.add_submodule(&m)?;
    Ok(())
}
