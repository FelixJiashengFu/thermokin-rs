//! `thermokin_rs.coolprop`: CoolProp's Helmholtz-energy EOS evaluated in Rust.
#![allow(non_snake_case)]

use crate::util::Arg;
use numpy::ndarray::{ArrayD, IxDyn};
use numpy::{IntoPyArray, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use rayon::prelude::*;
use tk_coolprop::{Fluid, Key, Phase, Props};

fn verr<E: std::fmt::Display>(e: E) -> PyErr { PyValueError::new_err(e.to_string()) }

/// States per call above which the flashes run on all cores; each state
/// costs microseconds, so the break-even is far lower than for closed forms.
const PAR_MIN: usize = 64;

fn key(s: &str) -> PyResult<Key> { Key::parse(s).ok_or_else(|| PyValueError::new_err(format!("unknown property '{s}'"))) }

fn phase(s: Option<&str>) -> PyResult<Phase> {
    Ok(match s {
        None | Some("auto") => Phase::Auto,
        Some("liquid") | Some("l") => Phase::Liquid,
        Some("gas") | Some("g") | Some("vapor") | Some("vapour") => Phase::Gas,
        Some(o) => return Err(PyValueError::new_err(format!("phase must be 'liquid', 'gas' or None, got '{o}'"))),
    })
}

/// Broadcast two scalar-or-array arguments; returns (shape or None if both scalars, a, b).
fn two(a: &Bound<'_, PyAny>, b: &Bound<'_, PyAny>) -> PyResult<(Option<Vec<usize>>, Vec<f64>, Vec<f64>)> {
    let (aa, bb) = (Arg::from_py(a)?, Arg::from_py(b)?);
    let flat = |x: &Arg| -> (Option<Vec<usize>>, Vec<f64>) {
        match x { Arg::S(v) => (None, vec![*v]), Arg::A(arr) => (Some(arr.shape().to_vec()), arr.as_array().iter().copied().collect()) }
    };
    let (sa, va) = flat(&aa);
    let (sb, vb) = flat(&bb);
    let shape = match (&sa, &sb) {
        (None, None) => None,
        (Some(s), None) | (None, Some(s)) => Some(s.clone()),
        (Some(s1), Some(s2)) => {
            if s1 == s2 { Some(s1.clone()) }
            else if va.len() == 1 { Some(s2.clone()) }
            else if vb.len() == 1 { Some(s1.clone()) }
            else { return Err(PyValueError::new_err(format!("shape mismatch: {s1:?} vs {s2:?}"))); }
        }
    };
    let n = shape.as_ref().map(|s| s.iter().product()).unwrap_or(1);
    let ext = |v: Vec<f64>| if v.len() == n { v } else { vec![v[0]; n] };
    Ok((shape, ext(va), ext(vb)))
}

#[pyclass(name = "Fluid", module = "thermokin_rs.coolprop", frozen)]
pub struct PyFluid { inner: Fluid }

impl PyFluid {
    fn run(&self, py: Python<'_>, k1: Key, k2: Key, a: &[f64], b: &[f64]) -> Vec<Option<Props>> {
        let f = &self.inner;
        let one = |i: usize| f.resolve(k1, a[i], k2, b[i]).and_then(|(p, x, y)| f.state(p, x, y)).ok();
        if a.len() >= PAR_MIN { py.detach(|| (0..a.len()).into_par_iter().map(one).collect()) } else { (0..a.len()).map(one).collect() }
    }
}

#[pymethods]
impl PyFluid {
    /// Build from CoolProp's fluid JSON (``CoolProp.CoolProp.get_fluid_param_string(name, "JSON")``).
    #[new]
    fn new(json: &str) -> PyResult<Self> { Ok(PyFluid { inner: Fluid::from_coolprop_json(json).map_err(verr)? }) }

    #[getter] fn name(&self) -> String { self.inner.name.clone() }
    #[getter] fn gas_constant(&self) -> f64 { self.inner.R }
    #[getter] fn molar_mass(&self) -> f64 { self.inner.M }
    #[getter] fn T_critical(&self) -> f64 { self.inner.T_c }
    #[getter] fn p_critical(&self) -> f64 { self.inner.p_c }
    #[getter] fn rhomolar_critical(&self) -> f64 { self.inner.rho_c }
    #[getter] fn T_reducing(&self) -> f64 { self.inner.T_r }
    #[getter] fn rhomolar_reducing(&self) -> f64 { self.inner.rho_r }
    #[getter] fn T_triple(&self) -> f64 { self.inner.T_triple }
    #[getter] fn T_min(&self) -> f64 { self.inner.T_min }
    #[getter] fn T_max(&self) -> f64 { self.inner.T_max }
    #[getter] fn p_max(&self) -> f64 { self.inner.p_max }
    #[getter] fn pseudo_pure(&self) -> bool { self.inner.pseudo_pure }

    /// (αʳ, ∂αʳ/∂δ, ∂²αʳ/∂δ², ∂αʳ/∂τ, ∂²αʳ/∂τ², ∂²αʳ/∂δ∂τ)
    fn alphar(&self, delta: f64, tau: f64) -> (f64, f64, f64, f64, f64, f64) {
        let d = self.inner.alphar(delta, tau);
        (d.a, d.a_d, d.a_dd, d.a_t, d.a_tt, d.a_dt)
    }

    /// (α⁰, ∂α⁰/∂δ, ∂²α⁰/∂δ², ∂α⁰/∂τ, ∂²α⁰/∂τ², 0)
    fn alpha0(&self, delta: f64, tau: f64) -> (f64, f64, f64, f64, f64, f64) {
        let d = self.inner.alpha0(delta, tau);
        (d.a, d.a_d, d.a_dd, d.a_t, d.a_tt, d.a_dt)
    }

    /// Saturation at T: (p, ρ_L, ρ_V) in Pa and mol/m³.
    fn saturation_T(&self, py: Python<'_>, T: f64) -> PyResult<(f64, f64, f64)> {
        let s = py.detach(|| self.inner.saturation_T(T)).map_err(verr)?;
        Ok((s.p, s.rhoL, s.rhoV))
    }

    /// Saturation at p: (T, ρ_L, ρ_V).
    fn saturation_P(&self, py: Python<'_>, p: f64) -> PyResult<(f64, f64, f64)> {
        let s = py.detach(|| self.inner.saturation_P(p)).map_err(verr)?;
        Ok((s.T, s.rhoL, s.rhoV))
    }

    /// Molar density at (T, p); `phase` = None (decide), "liquid" or "gas".
    #[pyo3(signature = (T, p, phase=None))]
    fn rhomolar_TP(&self, T: f64, p: f64, phase: Option<&str>) -> PyResult<f64> {
        self.inner.rho_TP(T, p, self::phase(phase)?).map_err(verr)
    }

    /// PropsSI-style evaluation: ``props("H", "T", T, "P", p)``. `output` is
    /// one name or a list of names (one array per name, sharing each flash).
    /// Inputs broadcast; scalar inputs raise on failure, array inputs give NaN.
    fn props<'py>(&self, py: Python<'py>, output: &Bound<'py, PyAny>, name1: &str, value1: &Bound<'py, PyAny>, name2: &str, value2: &Bound<'py, PyAny>) -> PyResult<Py<PyAny>> {
        let (k1, k2) = (key(name1)?, key(name2)?);
        let (outs, single) = match output.extract::<String>() {
            Ok(s) => (vec![key(&s)?], true),
            Err(_) => (output.extract::<Vec<String>>()?.iter().map(|s| key(s)).collect::<PyResult<Vec<_>>>()?, false),
        };
        let (shape, a, b) = two(value1, value2)?;
        let f = &self.inner;
        if shape.is_none() {
            let (p, x, y) = f.resolve(k1, a[0], k2, b[0]).map_err(verr)?;
            let st = py.detach(|| f.state(p, x, y)).map_err(verr)?;
            let vals: Vec<f64> = outs.iter().map(|&k| st.get(k, f)).collect();
            return if single { Ok(vals[0].into_pyobject(py)?.into_any().unbind()) } else { Ok(PyList::new(py, vals)?.into_any().unbind()) };
        }
        f.resolve(k1, 1.0, k2, 1.0).map_err(verr)?; // reject unsupported pairs up front
        let shape = shape.unwrap();
        let states = self.run(py, k1, k2, &a, &b);
        let mk = |k: Key| -> PyResult<Py<PyAny>> {
            let v: Vec<f64> = states.iter().map(|s| s.map(|s| s.get(k, f)).unwrap_or(f64::NAN)).collect();
            Ok(ArrayD::from_shape_vec(IxDyn(&shape), v).map_err(verr)?.into_pyarray(py).into_any().unbind())
        };
        if single { mk(outs[0]) } else { Ok(PyList::new(py, outs.iter().map(|&k| mk(k)).collect::<PyResult<Vec<_>>>()?)?.into_any().unbind()) }
    }

    /// Every property at one state as a dict (molar and mass basis).
    fn state<'py>(&self, py: Python<'py>, name1: &str, value1: f64, name2: &str, value2: f64) -> PyResult<Bound<'py, PyDict>> {
        let f = &self.inner;
        let (p, x, y) = f.resolve(key(name1)?, value1, key(name2)?, value2).map_err(verr)?;
        let st = f.state(p, x, y).map_err(verr)?;
        let d = PyDict::new(py);
        for n in ["T", "P", "Dmolar", "Dmass", "Hmolar", "Hmass", "Smolar", "Smass", "Umolar", "Umass", "Cpmolar", "Cpmass", "Cvmolar", "Cvmass", "speed_of_sound", "Gmolar", "Gmass", "Q", "Z"] {
            d.set_item(n, st.get(Key::parse(n).unwrap(), f))?;
        }
        Ok(d)
    }
}

pub fn register(parent: &Bound<'_, PyModule>) -> PyResult<()> {
    let m = PyModule::new(parent.py(), "coolprop")?;
    m.add_class::<PyFluid>()?;
    parent.add_submodule(&m)?;
    Ok(())
}
