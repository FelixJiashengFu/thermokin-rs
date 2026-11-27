//! Shared helpers for the Python bindings: scalar-or-array broadcasting.

use numpy::ndarray::{ArrayD, IxDyn};
use numpy::{IntoPyArray, PyArrayLikeDyn, PyReadonlyArrayDyn, AllowTypeChange, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use rayon::prelude::*;

/// Arrays at least this long are evaluated in parallel with rayon
/// (set `RAYON_NUM_THREADS=1` to force single-threaded evaluation).
pub const PAR_THRESHOLD: usize = 16_384;

pub enum Arg<'py> {
    S(f64),
    A(PyReadonlyArrayDyn<'py, f64>),
}

impl<'py> Arg<'py> {
    pub fn from_py(obj: &Bound<'py, PyAny>) -> PyResult<Self> {
        if let Ok(v) = obj.extract::<f64>() {
            return Ok(Arg::S(v));
        }
        let arr: PyArrayLikeDyn<'py, f64, AllowTypeChange> = obj.extract()?;
        Ok(Arg::A((*arr).clone()))
    }
}

enum Src<'a> { S(f64), Slice(&'a [f64]), Owned(Vec<f64>) }
impl Src<'_> {
    #[inline(always)]
    fn get(&self, i: usize) -> f64 {
        match self { Src::S(v) => *v, Src::Slice(s) => s[i], Src::Owned(v) => v[i] }
    }
}

/// Evaluate `f` element-wise over arguments that are each either a scalar or
/// an array of one common shape. Returns a Python float if every argument is
/// scalar, otherwise a NumPy array of that shape.
pub fn broadcast<'py, const N: usize, F>(py: Python<'py>, args: [Arg<'py>; N], f: F) -> PyResult<Py<PyAny>>
where
    F: Fn([f64; N]) -> f64 + Sync,
{
    let mut shape: Option<Vec<usize>> = None;
    for a in args.iter() {
        if let Arg::A(arr) = a {
            let s = arr.shape().to_vec();
            match &shape {
                None => shape = Some(s),
                Some(s0) if *s0 == s => {}
                Some(s0) => {
                    // allow size-1 arrays to act as scalars
                    if arr.len() != 1 { return Err(PyValueError::new_err(format!("shape mismatch: {s0:?} vs {s:?}"))); }
                }
            }
        }
    }
    let Some(shape) = shape else {
        let vals: [f64; N] = std::array::from_fn(|i| match &args[i] { Arg::S(v) => *v, Arg::A(_) => unreachable!() });
        return Ok(f(vals).into_pyobject(py)?.into_any().unbind());
    };
    let len: usize = shape.iter().product();
    let srcs: Vec<Src> = args.iter().map(|a| match a {
        Arg::S(v) => Src::S(*v),
        Arg::A(arr) => {
            if arr.len() == 1 && len != 1 { Src::S(*arr.as_array().iter().next().unwrap()) }
            else if let Ok(s) = arr.as_slice() { Src::Slice(s) }
            else { Src::Owned(arr.as_array().iter().copied().collect()) }
        }
    }).collect();
    let eval = |i: usize| -> f64 { let v: [f64; N] = std::array::from_fn(|k| srcs[k].get(i)); f(v) };
    let out: Vec<f64> = if len >= PAR_THRESHOLD {
        py.detach(|| (0..len).into_par_iter().map(eval).collect())
    } else {
        (0..len).map(eval).collect()
    };
    let arr = ArrayD::from_shape_vec(IxDyn(&shape), out).map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(arr.into_pyarray(py).into_any().unbind())
}

/// Define a `#[pyfunction]` whose float arguments broadcast (scalar or array).
/// `bfn!(PyName, rust_fn, [req1, req2], [opt = default])`
#[macro_export]
macro_rules! bfn {
    ($name:ident, $f:expr, [$($req:ident),*], [$($opt:ident = $def:expr),*]) => {
        #[pyfunction]
        #[pyo3(signature = ($($req,)* $($opt = None),*))]
        #[allow(non_snake_case)]
        fn $name<'py>(py: Python<'py>, $($req: &Bound<'py, PyAny>,)* $($opt: Option<&Bound<'py, PyAny>>),*) -> PyResult<Py<PyAny>> {
            let args = [$($crate::util::Arg::from_py($req)?,)* $(match $opt { Some(o) => $crate::util::Arg::from_py(o)?, None => $crate::util::Arg::S($def) }),*];
            $crate::util::broadcast(py, args, |a| {
                #[allow(non_snake_case)]
                let [$($req,)* $($opt),*] = a;
                ($f)($($req,)* $($opt),*)
            })
        }
    };
}

/// Convert a Python sequence / array to an owned `Vec<f64>`.
pub fn vec1(obj: &Bound<'_, PyAny>) -> PyResult<Vec<f64>> {
    let arr: PyArrayLikeDyn<'_, f64, AllowTypeChange> = obj.extract()?;
    let ro = &*arr;
    Ok(ro.as_array().iter().copied().collect())
}

/// Convert a 2-D array-like to (rows, cols, row-major data).
pub fn mat2(obj: &Bound<'_, PyAny>) -> PyResult<(usize, usize, Vec<f64>)> {
    let arr: PyArrayLikeDyn<'_, f64, AllowTypeChange> = obj.extract()?;
    let ro = &*arr;
    let s = ro.shape().to_vec();
    if s.len() != 2 { return Err(PyValueError::new_err(format!("expected a 2-D array, got shape {s:?}"))); }
    Ok((s[0], s[1], ro.as_array().iter().copied().collect()))
}

pub fn to_py_vec<'py>(py: Python<'py>, v: Vec<f64>) -> Bound<'py, numpy::PyArray1<f64>> { v.into_pyarray(py) }

pub fn to_py_mat<'py>(py: Python<'py>, rows: usize, cols: usize, v: Vec<f64>) -> PyResult<Bound<'py, numpy::PyArray2<f64>>> {
    let a = numpy::ndarray::Array2::from_shape_vec((rows, cols), v).map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(a.into_pyarray(py))
}
