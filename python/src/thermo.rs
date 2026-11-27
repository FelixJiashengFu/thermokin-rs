//! `thermokin_rs.thermo`: cubic EOS, PT flash and activity models.
#![allow(non_snake_case)]

use crate::util::{mat2, to_py_mat, to_py_vec, vec1};
use numpy::{PyArrayLikeDyn, AllowTypeChange, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use tk_thermo::activity::{gammas_batch, ge_batch, GammaModel, Nrtl, Uniquac, Unifac, Wilson};
use tk_thermo::cubic::{CubicKind, CubicMix, Root};
use tk_thermo::flash::{flash_tp, FlashTP};

fn verr<E: std::fmt::Display>(e: E) -> PyErr { PyValueError::new_err(e.to_string()) }

fn square(obj: Option<&Bound<'_, PyAny>>, n: usize, name: &str) -> PyResult<Vec<f64>> {
    match obj {
        None => Ok(vec![0.0; n * n]),
        Some(o) if o.is_none() => Ok(vec![0.0; n * n]),
        Some(o) => {
            let (r, c, v) = mat2(o)?;
            if r != n || c != n { return Err(PyValueError::new_err(format!("{name} must be {n}x{n}, got {r}x{c}"))); }
            Ok(v)
        }
    }
}

// ------------------------------------------------------------- cubic EOS
#[pyclass(name = "CubicMix", module = "thermokin_rs.thermo", frozen)]
pub struct PyCubicMix { inner: CubicMix }

fn flash_dict<'py>(py: Python<'py>, r: &FlashTP) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("phase", r.phase.as_str())?;
    d.set_item("VF", r.VF)?;
    d.set_item("xs", to_py_vec(py, r.xs.clone()))?;
    d.set_item("ys", to_py_vec(py, r.ys.clone()))?;
    d.set_item("Z_l", r.Z_l)?;
    d.set_item("Z_g", r.Z_g)?;
    d.set_item("iterations", r.iterations)?;
    d.set_item("stab_iterations", r.stab_iterations)?;
    d.set_item("err", r.err)?;
    Ok(d)
}

#[pymethods]
impl PyCubicMix {
    /// CubicMix(kind, Tcs, Pcs, omegas, kijs=None); kind is "PR" or "SRK".
    #[new]
    #[pyo3(signature = (kind, Tcs, Pcs, omegas, kijs=None))]
    fn new(kind: &str, Tcs: Vec<f64>, Pcs: Vec<f64>, omegas: Vec<f64>, kijs: Option<&Bound<'_, PyAny>>) -> PyResult<Self> {
        let k = CubicKind::parse(kind).ok_or_else(|| PyValueError::new_err("kind must be 'PR' or 'SRK'"))?;
        let n = Tcs.len();
        let kij = square(kijs, n, "kijs")?;
        Ok(PyCubicMix { inner: CubicMix::new(k, &Tcs, &Pcs, &omegas, Some(&kij)).map_err(verr)? })
    }

    #[getter]
    fn N(&self) -> usize { self.inner.n }
    #[getter]
    fn kind(&self) -> &'static str { match self.inner.kind { CubicKind::PR => "PR", CubicKind::SRK => "SRK" } }

    /// ln φᵢ on the liquid ("l"), gas ("g") or minimum-Gibbs ("min") root.
    #[pyo3(signature = (T, P, zs, phase="g"))]
    fn lnphis<'py>(&self, py: Python<'py>, T: f64, P: f64, zs: Vec<f64>, phase: &str) -> PyResult<Bound<'py, numpy::PyArray1<f64>>> {
        if zs.len() != self.inner.n { return Err(PyValueError::new_err("zs has the wrong length")); }
        let root = match phase { "l" | "L" | "liquid" => Root::Liquid, "g" | "G" | "V" | "gas" => Root::Gas, "min" => Root::MinGibbs, _ => return Err(PyValueError::new_err("phase must be 'l', 'g' or 'min'")) };
        let ts = self.inner.t_state(T);
        let mut out = vec![0.0; self.inner.n];
        self.inner.lnphis(&ts, P, &zs, root, &mut out);
        Ok(to_py_vec(py, out))
    }

    /// Both volume roots at (T, P, zs): Z, V, lnphis, H_dep, S_dep, G_dep, PIP
    /// for the liquid-like ("_l") and gas-like ("_g") roots.
    fn state<'py>(&self, py: Python<'py>, T: f64, P: f64, zs: Vec<f64>) -> PyResult<Bound<'py, PyDict>> {
        if zs.len() != self.inner.n { return Err(PyValueError::new_err("zs has the wrong length")); }
        let (l, g, nroots) = self.inner.phases(T, P, &zs);
        let d = PyDict::new(py);
        d.set_item("n_roots", nroots)?;
        for (suf, ph) in [("l", l), ("g", g)] {
            d.set_item(format!("Z_{suf}"), ph.Z)?;
            d.set_item(format!("V_{suf}"), ph.V)?;
            d.set_item(format!("H_dep_{suf}"), ph.H_dep)?;
            d.set_item(format!("S_dep_{suf}"), ph.S_dep)?;
            d.set_item(format!("G_dep_{suf}"), ph.G_dep)?;
            d.set_item(format!("PIP_{suf}"), ph.PIP)?;
            d.set_item(format!("lnphis_{suf}"), to_py_vec(py, ph.lnphis))?;
        }
        Ok(d)
    }

    /// Stability-tested two-phase PT flash. Returns a dict with phase
    /// ("L", "V" or "VL"), VF, xs, ys, Z_l, Z_g, iterations, err.
    fn flash_TP<'py>(&self, py: Python<'py>, T: f64, P: f64, zs: Vec<f64>) -> PyResult<Bound<'py, PyDict>> {
        let r = py.detach(|| flash_tp(&self.inner, T, P, &zs)).map_err(verr)?;
        flash_dict(py, &r)
    }

    /// Flash many points in parallel. T and P are scalars or 1-D arrays;
    /// zs is one composition (1-D) or one per point (2-D). Returns arrays:
    /// phase (int8: 0=L, 1=V, 2=VL, -1=failed), VF, xs, ys, Z_l, Z_g, iterations.
    #[pyo3(signature = (T, P, zs, parallel=true))]
    fn flash_TP_batch<'py>(&self, py: Python<'py>, T: &Bound<'py, PyAny>, P: &Bound<'py, PyAny>, zs: &Bound<'py, PyAny>, parallel: bool) -> PyResult<Bound<'py, PyDict>> {
        let n = self.inner.n;
        let ts = vec1(T)?;
        let ps = vec1(P)?;
        let zarr: PyArrayLikeDyn<'_, f64, AllowTypeChange> = zs.extract()?;
        let zshape = zarr.shape().to_vec();
        let zv: Vec<f64> = zarr.as_array().iter().copied().collect();
        let zrows = match zshape.len() { 1 if zshape[0] == n => 1, 2 if zshape[1] == n => zshape[0], _ => return Err(PyValueError::new_err("zs must have shape (N,) or (rows, N)")) };
        let rows = ts.len().max(ps.len()).max(zrows);
        for (name, len) in [("T", ts.len()), ("P", ps.len()), ("zs", zrows)] {
            if len != 1 && len != rows { return Err(PyValueError::new_err(format!("{name} has {len} rows, expected 1 or {rows}"))); }
        }
        let res = py.detach(|| tk_thermo::flash_tp_batch(&self.inner, &ts, &ps, &zv, parallel && rows >= 8));
        let mut phase = Vec::with_capacity(rows);
        let (mut vf, mut zl, mut zg, mut its) = (Vec::with_capacity(rows), Vec::with_capacity(rows), Vec::with_capacity(rows), Vec::with_capacity(rows));
        let mut xs = Vec::with_capacity(rows * n);
        let mut ys = Vec::with_capacity(rows * n);
        for r in res {
            match r {
                Ok(f) => { phase.push(f.phase.code()); vf.push(f.VF); zl.push(f.Z_l); zg.push(f.Z_g); its.push(f.iterations as f64); xs.extend(f.xs); ys.extend(f.ys); }
                Err(_) => { phase.push(-1i8); vf.push(f64::NAN); zl.push(f64::NAN); zg.push(f64::NAN); its.push(f64::NAN); xs.extend(vec![f64::NAN; n]); ys.extend(vec![f64::NAN; n]); }
            }
        }
        let d = PyDict::new(py);
        d.set_item("phase", numpy::IntoPyArray::into_pyarray(phase, py))?;
        d.set_item("VF", to_py_vec(py, vf))?;
        d.set_item("xs", to_py_mat(py, rows, n, xs)?)?;
        d.set_item("ys", to_py_mat(py, rows, n, ys)?)?;
        d.set_item("Z_l", to_py_vec(py, zl))?;
        d.set_item("Z_g", to_py_vec(py, zg))?;
        d.set_item("iterations", to_py_vec(py, its))?;
        Ok(d)
    }
}

/// PRMIX(Tcs, Pcs, omegas, kijs=None) -> CubicMix
#[pyfunction]
#[pyo3(signature = (Tcs, Pcs, omegas, kijs=None))]
fn PRMIX(Tcs: Vec<f64>, Pcs: Vec<f64>, omegas: Vec<f64>, kijs: Option<&Bound<'_, PyAny>>) -> PyResult<PyCubicMix> { PyCubicMix::new("PR", Tcs, Pcs, omegas, kijs) }
/// SRKMIX(Tcs, Pcs, omegas, kijs=None) -> CubicMix
#[pyfunction]
#[pyo3(signature = (Tcs, Pcs, omegas, kijs=None))]
fn SRKMIX(Tcs: Vec<f64>, Pcs: Vec<f64>, omegas: Vec<f64>, kijs: Option<&Bound<'_, PyAny>>) -> PyResult<PyCubicMix> { PyCubicMix::new("SRK", Tcs, Pcs, omegas, kijs) }

// ------------------------------------------------------ activity models
/// Evaluate a gamma model for T (scalar or 1-D) and xs (1-D or 2-D).
fn eval_model<'py, M: GammaModel>(py: Python<'py>, m: &M, T: &Bound<'py, PyAny>, xs: &Bound<'py, PyAny>, what: u8) -> PyResult<Py<PyAny>> {
    let n = m.n();
    let ts = vec1(T)?;
    let xarr: PyArrayLikeDyn<'_, f64, AllowTypeChange> = xs.extract()?;
    let shape = xarr.shape().to_vec();
    let xv: Vec<f64> = xarr.as_array().iter().copied().collect();
    let (rows, one_d) = match shape.len() {
        1 if shape[0] == n => (1, true),
        2 if shape[1] == n => (shape[0], false),
        _ => return Err(PyValueError::new_err(format!("xs must have shape ({n},) or (rows, {n})"))),
    };
    let rows = rows.max(ts.len());
    if ts.len() != 1 && ts.len() != rows { return Err(PyValueError::new_err("T must be a scalar or have one entry per row of xs")); }
    let xfull: Vec<f64> = if xv.len() == n && rows > 1 { (0..rows).flat_map(|_| xv.iter().copied()).collect() } else { xv };
    let par = rows * n * n >= 4096;
    if what == 2 {
        let out = py.detach(|| ge_batch(m, &ts, &xfull, par));
        if one_d && ts.len() == 1 { return Ok(out[0].into_pyobject(py)?.into_any().unbind()); }
        return Ok(to_py_vec(py, out).into_any().unbind());
    }
    let out = py.detach(|| gammas_batch(m, &ts, &xfull, what == 1, par));
    if one_d && ts.len() == 1 { Ok(to_py_vec(py, out).into_any().unbind()) } else { Ok(to_py_mat(py, rows, n, out)?.into_any().unbind()) }
}

macro_rules! gamma_methods {
    ($ty:ident, { $($ctor:tt)* }) => {
        #[pymethods]
        impl $ty {
            $($ctor)*
            #[getter]
            fn N(&self) -> usize { self.inner.n() }
            /// Activity coefficients; T scalar or 1-D, xs 1-D or (rows, N).
            fn gammas<'py>(&self, py: Python<'py>, T: &Bound<'py, PyAny>, xs: &Bound<'py, PyAny>) -> PyResult<Py<PyAny>> { eval_model(py, &self.inner, T, xs, 0) }
            /// ln γ; same broadcasting as `gammas`.
            fn lngammas<'py>(&self, py: Python<'py>, T: &Bound<'py, PyAny>, xs: &Bound<'py, PyAny>) -> PyResult<Py<PyAny>> { eval_model(py, &self.inner, T, xs, 1) }
            /// Excess Gibbs energy, J/mol.
            fn GE<'py>(&self, py: Python<'py>, T: &Bound<'py, PyAny>, xs: &Bound<'py, PyAny>) -> PyResult<Py<PyAny>> { eval_model(py, &self.inner, T, xs, 2) }
        }
    };
}

#[pyclass(name = "NRTL", module = "thermokin_rs.thermo", frozen)]
pub struct PyNrtl { inner: Nrtl }
#[pyclass(name = "Wilson", module = "thermokin_rs.thermo", frozen)]
pub struct PyWilson { inner: Wilson }
#[pyclass(name = "UNIQUAC", module = "thermokin_rs.thermo", frozen)]
pub struct PyUniquac { inner: Uniquac }
#[pyclass(name = "UNIFAC", module = "thermokin_rs.thermo", frozen)]
pub struct PyUnifac { inner: Unifac }

gamma_methods!(PyNrtl, {
    /// NRTL(N, tau_as=None, tau_bs=None, tau_es=None, tau_fs=None, tau_gs=None, tau_hs=None, alpha_cs=None, alpha_ds=None)
    #[new]
    #[pyo3(signature = (N, tau_as=None, tau_bs=None, tau_es=None, tau_fs=None, tau_gs=None, tau_hs=None, alpha_cs=None, alpha_ds=None))]
    #[allow(clippy::too_many_arguments)]
    fn new(N: usize, tau_as: Option<&Bound<'_, PyAny>>, tau_bs: Option<&Bound<'_, PyAny>>, tau_es: Option<&Bound<'_, PyAny>>, tau_fs: Option<&Bound<'_, PyAny>>,
           tau_gs: Option<&Bound<'_, PyAny>>, tau_hs: Option<&Bound<'_, PyAny>>, alpha_cs: Option<&Bound<'_, PyAny>>, alpha_ds: Option<&Bound<'_, PyAny>>) -> PyResult<Self> {
        let tau = [square(tau_as, N, "tau_as")?, square(tau_bs, N, "tau_bs")?, square(tau_es, N, "tau_es")?, square(tau_fs, N, "tau_fs")?, square(tau_gs, N, "tau_gs")?, square(tau_hs, N, "tau_hs")?];
        let alpha = [square(alpha_cs, N, "alpha_cs")?, square(alpha_ds, N, "alpha_ds")?];
        Ok(PyNrtl { inner: Nrtl::new(N, tau, alpha).map_err(verr)? })
    }
});

gamma_methods!(PyWilson, {
    /// Wilson(N, lambda_as=None, ..., lambda_fs=None)
    #[new]
    #[pyo3(signature = (N, lambda_as=None, lambda_bs=None, lambda_cs=None, lambda_ds=None, lambda_es=None, lambda_fs=None))]
    fn new(N: usize, lambda_as: Option<&Bound<'_, PyAny>>, lambda_bs: Option<&Bound<'_, PyAny>>, lambda_cs: Option<&Bound<'_, PyAny>>,
           lambda_ds: Option<&Bound<'_, PyAny>>, lambda_es: Option<&Bound<'_, PyAny>>, lambda_fs: Option<&Bound<'_, PyAny>>) -> PyResult<Self> {
        let lam = [square(lambda_as, N, "lambda_as")?, square(lambda_bs, N, "lambda_bs")?, square(lambda_cs, N, "lambda_cs")?, square(lambda_ds, N, "lambda_ds")?, square(lambda_es, N, "lambda_es")?, square(lambda_fs, N, "lambda_fs")?];
        Ok(PyWilson { inner: Wilson::new(N, lam).map_err(verr)? })
    }
});

gamma_methods!(PyUniquac, {
    /// UNIQUAC(rs, qs, tau_as=None, ..., tau_fs=None)
    #[new]
    #[pyo3(signature = (rs, qs, tau_as=None, tau_bs=None, tau_cs=None, tau_ds=None, tau_es=None, tau_fs=None))]
    #[allow(clippy::too_many_arguments)]
    fn new(rs: Vec<f64>, qs: Vec<f64>, tau_as: Option<&Bound<'_, PyAny>>, tau_bs: Option<&Bound<'_, PyAny>>, tau_cs: Option<&Bound<'_, PyAny>>,
           tau_ds: Option<&Bound<'_, PyAny>>, tau_es: Option<&Bound<'_, PyAny>>, tau_fs: Option<&Bound<'_, PyAny>>) -> PyResult<Self> {
        let n = rs.len();
        let tau = [square(tau_as, n, "tau_as")?, square(tau_bs, n, "tau_bs")?, square(tau_cs, n, "tau_cs")?, square(tau_ds, n, "tau_ds")?, square(tau_es, n, "tau_es")?, square(tau_fs, n, "tau_fs")?];
        Ok(PyUniquac { inner: Uniquac::new(rs, qs, tau).map_err(verr)? })
    }
});

gamma_methods!(PyUnifac, {
    /// UNIFAC(rs, qs, Qs, vs, psi_a, psi_b, psi_c, version=0); vs is
    /// (N_groups, N); version as in thermo (0 original, 1 Dortmund, 2 PSRK,
    /// 3 VTPR, 4 Lyngby, 5 NIST-KT).
    #[new]
    #[pyo3(signature = (rs, qs, Qs, vs, psi_a, psi_b, psi_c, version=0))]
    #[allow(clippy::too_many_arguments)]
    fn new(rs: Vec<f64>, qs: Vec<f64>, Qs: Vec<f64>, vs: &Bound<'_, PyAny>, psi_a: &Bound<'_, PyAny>, psi_b: &Bound<'_, PyAny>, psi_c: &Bound<'_, PyAny>, version: u8) -> PyResult<Self> {
        let g = Qs.len();
        let (vr, vc, vsv) = mat2(vs)?;
        if vr != g || vc != rs.len() { return Err(PyValueError::new_err(format!("vs must be ({g}, {}), got ({vr}, {vc})", rs.len()))); }
        let a = square(Some(psi_a), g, "psi_a")?;
        let b = square(Some(psi_b), g, "psi_b")?;
        let c = square(Some(psi_c), g, "psi_c")?;
        Ok(PyUnifac { inner: Unifac::new(rs, qs, Qs, vsv, a, b, c, version).map_err(verr)? })
    }
});

pub fn register(parent: &Bound<'_, PyModule>) -> PyResult<()> {
    let m = PyModule::new(parent.py(), "thermo")?;
    m.add_class::<PyCubicMix>()?;
    m.add_class::<PyNrtl>()?;
    m.add_class::<PyWilson>()?;
    m.add_class::<PyUniquac>()?;
    m.add_class::<PyUnifac>()?;
    m.add_function(wrap_pyfunction!(PRMIX, &m)?)?;
    m.add_function(wrap_pyfunction!(SRKMIX, &m)?)?;
    parent.add_submodule(&m)?;
    Ok(())
}
