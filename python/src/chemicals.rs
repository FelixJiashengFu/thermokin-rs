//! Python bindings for `tk-chemicals` (module `thermokin_rs.chemicals`).
//! Function names and signatures mirror the `chemicals` package so they can be
//! used as drop-in replacements; every float argument also accepts a NumPy array.

use crate::bfn;
use crate::util::{mat2, to_py_mat, to_py_vec, vec1, Arg, broadcast};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use rayon::prelude::*;
use tk_chemicals::{flash as fl, heat_capacity as hc, misc, vapor_pressure as vp, viscosity as mu, volume as vol};

// --- vapor pressure
bfn!(Antoine, vp::antoine, [T, A, B, C], [base = 10.0]);
bfn!(TRC_Antoine_extended, vp::trc_antoine_extended, [T, Tc, to, A, B, C, n, E, F], []);
bfn!(Wagner, vp::wagner, [T, Tc, Pc, a, b, c, d], []);
bfn!(Wagner_original, vp::wagner_original, [T, Tc, Pc, a, b, c, d], []);
bfn!(Yaws_Psat, vp::yaws_psat, [T, A, B, C, D, E], []);
bfn!(Psat_IAPWS, vp::psat_iapws, [T], []);
bfn!(boiling_critical_relation, vp::boiling_critical_relation, [T, Tb, Tc, Pc], []);
bfn!(Lee_Kesler, vp::lee_kesler, [T, Tc, Pc, omega], []);
bfn!(Ambrose_Walton, vp::ambrose_walton, [T, Tc, Pc, omega], []);
bfn!(Sanjari, vp::sanjari, [T, Tc, Pc, omega], []);
bfn!(Edalat, vp::edalat, [T, Tc, Pc, omega], []);
// --- heat capacity
bfn!(Poling, hc::poling, [T, a, b, c, d, e], []);
bfn!(Poling_integral, hc::poling_integral, [T, a, b, c, d, e], []);
bfn!(Poling_integral_over_T, hc::poling_integral_over_t, [T, a, b, c, d, e], []);
bfn!(TRCCp, hc::trccp, [T, a0, a1, a2, a3, a4, a5, a6, a7], []);
bfn!(TRCCp_integral, hc::trccp_integral, [T, a0, a1, a2, a3, a4, a5, a6, a7], [I = 0.0]);
bfn!(TRCCp_integral_over_T, hc::trccp_integral_over_t, [T, a0, a1, a2, a3, a4, a5, a6, a7], [J = 0.0]);
bfn!(Shomate, hc::shomate, [T, A, B, C, D, E], []);
bfn!(Rowlinson_Poling, hc::rowlinson_poling, [T, Tc, omega, Cpgm], []);
bfn!(Rowlinson_Bondi, hc::rowlinson_bondi, [T, Tc, omega, Cpgm], []);
bfn!(Zabransky_quasi_polynomial, hc::zabransky_quasi_polynomial, [T, Tc, a1, a2, a3, a4, a5, a6], []);
bfn!(Zabransky_cubic, hc::zabransky_cubic, [T, a1, a2, a3, a4], []);

#[pyfunction]
#[pyo3(signature = (T, similarity_variable, cyclic_aliphatic=false, MW=None))]
#[allow(non_snake_case)]
fn Lastovka_Shaw<'py>(py: Python<'py>, T: &Bound<'py, PyAny>, similarity_variable: &Bound<'py, PyAny>, cyclic_aliphatic: bool, MW: Option<&Bound<'py, PyAny>>) -> PyResult<Py<PyAny>> {
    let mw = match MW { Some(m) => Arg::from_py(m)?, None => Arg::S(f64::NAN) };
    broadcast(py, [Arg::from_py(T)?, Arg::from_py(similarity_variable)?, mw], |[t, a, m]| hc::lastovka_shaw(t, a, cyclic_aliphatic, m))
}

#[pyfunction]
#[pyo3(signature = (T, similarity_variable, MW=None))]
#[allow(non_snake_case)]
fn Dadgostar_Shaw<'py>(py: Python<'py>, T: &Bound<'py, PyAny>, similarity_variable: &Bound<'py, PyAny>, MW: Option<&Bound<'py, PyAny>>) -> PyResult<Py<PyAny>> {
    let mw = match MW { Some(m) => Arg::from_py(m)?, None => Arg::S(f64::NAN) };
    broadcast(py, [Arg::from_py(T)?, Arg::from_py(similarity_variable)?, mw], |[t, a, m]| hc::dadgostar_shaw(t, a, m))
}

// --- liquid volume
bfn!(Yen_Woods_saturation, vol::yen_woods_saturation, [T, Tc, Vc, Zc], []);
bfn!(Rackett, vol::rackett, [T, Tc, Pc, Zc], []);
bfn!(Yamada_Gunn, vol::yamada_gunn, [T, Tc, Pc, omega], []);
bfn!(Townsend_Hales, vol::townsend_hales, [T, Tc, Vc, omega], []);
bfn!(COSTALD, vol::costald, [T, Tc, Vc, omega], []);
bfn!(COSTALD_compressed, vol::costald_compressed, [T, P, Psat, Tc, Pc, omega, Vs], []);

#[pyfunction]
#[allow(non_snake_case)]
fn Rackett_mixture(T: f64, xs: &Bound<'_, PyAny>, MWs: &Bound<'_, PyAny>, Tcs: &Bound<'_, PyAny>, Pcs: &Bound<'_, PyAny>, Zrs: &Bound<'_, PyAny>) -> PyResult<f64> {
    Ok(vol::rackett_mixture(T, &vec1(xs)?, &vec1(MWs)?, &vec1(Tcs)?, &vec1(Pcs)?, &vec1(Zrs)?))
}
#[pyfunction]
#[allow(non_snake_case)]
fn COSTALD_mixture(xs: &Bound<'_, PyAny>, T: f64, Tcs: &Bound<'_, PyAny>, Vcs: &Bound<'_, PyAny>, omegas: &Bound<'_, PyAny>) -> PyResult<f64> {
    Ok(vol::costald_mixture(&vec1(xs)?, T, &vec1(Tcs)?, &vec1(Vcs)?, &vec1(omegas)?))
}

// --- viscosity
bfn!(Viswanath_Natarajan_3, mu::viswanath_natarajan_3, [T, A, B, C], []);
bfn!(mu_Yaws, mu::mu_yaws, [T, A, B], [C = 0.0, D = 0.0]);
bfn!(PPDS9, mu::ppds9, [T, A, B, C, D, E], []);
bfn!(Letsou_Stiel, mu::letsou_stiel, [T, MW, Tc, Pc, omega], []);
bfn!(Lucas, mu::lucas, [T, P, Tc, Pc, omega, Psat, mu_l], []);
bfn!(Yoon_Thodos, mu::yoon_thodos, [T, Tc, Pc, MW], []);
bfn!(Stiel_Thodos, mu::stiel_thodos, [T, Tc, Pc, MW], []);

#[pyfunction]
#[pyo3(signature = (zs, mus, MWs, MW_roots=None))]
#[allow(non_snake_case)]
fn Herning_Zipperer(zs: &Bound<'_, PyAny>, mus: &Bound<'_, PyAny>, MWs: &Bound<'_, PyAny>, MW_roots: Option<&Bound<'_, PyAny>>) -> PyResult<f64> {
    let _ = MW_roots;
    Ok(mu::herning_zipperer(&vec1(zs)?, &vec1(mus)?, &vec1(MWs)?))
}
#[pyfunction]
#[allow(non_snake_case)]
fn Wilke(ys: &Bound<'_, PyAny>, mus: &Bound<'_, PyAny>, MWs: &Bound<'_, PyAny>) -> PyResult<f64> {
    Ok(mu::wilke(&vec1(ys)?, &vec1(mus)?, &vec1(MWs)?))
}

// --- virial, phase change, interface, thermal conductivity
bfn!(BVirial_Pitzer_Curl, misc::bvirial_pitzer_curl, [T, Tc, Pc, omega], []);
bfn!(BVirial_Abbott, misc::bvirial_abbott, [T, Tc, Pc, omega], []);
bfn!(BVirial_Tsonopoulos, misc::bvirial_tsonopoulos, [T, Tc, Pc, omega], []);
bfn!(Clapeyron, misc::clapeyron, [T, Tc, Pc], [dZ = 1.0, Psat = 101325.0]);
bfn!(Pitzer, misc::pitzer, [T, Tc, omega], []);
bfn!(Velasco, misc::velasco, [T, Tc, omega], []);
bfn!(Riedel, misc::riedel, [Tb, Tc, Pc], []);
bfn!(Chen, misc::chen, [Tb, Tc, Pc], []);
bfn!(Vetere, misc::vetere, [Tb, Tc, Pc], [F = 1.0]);
bfn!(Watson, misc::watson, [T, Hvap_ref, T_ref, Tc], [exponent = 0.38]);
bfn!(Brock_Bird, misc::brock_bird, [T, Tb, Tc, Pc], []);
bfn!(Pitzer_sigma, misc::pitzer_sigma, [T, Tc, Pc, omega], []);
bfn!(Zuo_Stenby, misc::zuo_stenby, [T, Tc, Pc, omega], []);
bfn!(Sato_Riedel, misc::sato_riedel, [T, MW, Tb, Tc], []);
bfn!(Lakshmi_Prasad, misc::lakshmi_prasad, [T, MW], []);
bfn!(Gharagheizi_liquid, misc::gharagheizi_liquid, [T, MW, Tb, Pc, omega], []);
bfn!(Wilson_K_value, fl::wilson_k_value, [T, P, Tc, Pc, omega], []);

#[pyfunction]
#[pyo3(signature = (T, Tb, Tc, Pc, chemicaltype=None))]
#[allow(non_snake_case)]
fn Sastri_Rao<'py>(py: Python<'py>, T: &Bound<'py, PyAny>, Tb: &Bound<'py, PyAny>, Tc: &Bound<'py, PyAny>, Pc: &Bound<'py, PyAny>, chemicaltype: Option<&str>) -> PyResult<Py<PyAny>> {
    let kind = match chemicaltype { Some("alcohol") => 1u8, Some("acid") => 2, _ => 0 };
    broadcast(py, [Arg::from_py(T)?, Arg::from_py(Tb)?, Arg::from_py(Tc)?, Arg::from_py(Pc)?], |[t, tb, tc, pc]| misc::sastri_rao(t, tb, tc, pc, kind))
}

#[pyfunction]
#[allow(non_snake_case)]
fn DIPPR9H(ws: &Bound<'_, PyAny>, ks: &Bound<'_, PyAny>) -> PyResult<f64> { Ok(misc::dippr9h(&vec1(ws)?, &vec1(ks)?)) }

// --- Rachford-Rice / flash
fn flash_err(e: fl::FlashError) -> PyErr {
    match e { fl::FlashError::PhaseCountReduced => PyValueError::new_err(e.to_string()), _ => PyRuntimeError::new_err(e.to_string()) }
}

#[pyfunction]
#[pyo3(signature = (zs, Ks, guess=None))]
#[allow(non_snake_case)]
fn Rachford_Rice_solution_LN2(zs: Vec<f64>, Ks: Vec<f64>, guess: Option<f64>) -> PyResult<(f64, Vec<f64>, Vec<f64>)> {
    fl::rachford_rice(&zs, &Ks, guess).map_err(flash_err)
}

#[pyfunction]
#[pyo3(signature = (zs, Ks, method=None, guess=None, check=false))]
#[allow(non_snake_case)]
fn flash_inner_loop(zs: Vec<f64>, Ks: Vec<f64>, method: Option<&str>, guess: Option<f64>, check: bool) -> PyResult<(f64, Vec<f64>, Vec<f64>)> {
    let _ = (method, check);
    if zs.len() == 2 && guess.is_none() { fl::rachford_rice_binary(&zs, &Ks) } else { fl::rachford_rice(&zs, &Ks, guess) }.map_err(flash_err)
}

/// Batch Rachford–Rice: `Z` and `K` are (n_cases, n_components) arrays.
/// Returns `(VF[n], X[n, N], Y[n, N])`; failed cases give NaN rows.
#[pyfunction]
#[allow(non_snake_case)]
fn flash_inner_loop_batch<'py>(py: Python<'py>, Z: &Bound<'py, PyAny>, K: &Bound<'py, PyAny>) -> PyResult<(Bound<'py, numpy::PyArray1<f64>>, Bound<'py, numpy::PyArray2<f64>>, Bound<'py, numpy::PyArray2<f64>>)> {
    let (n, m, z) = mat2(Z)?;
    let (n2, m2, k) = mat2(K)?;
    if n != n2 || m != m2 { return Err(PyValueError::new_err("Z and K must have the same shape")); }
    let res: Vec<(f64, Vec<f64>, Vec<f64>)> = py.detach(|| {
        let f = |i: usize| {
            let zs = &z[i * m..(i + 1) * m];
            let ks = &k[i * m..(i + 1) * m];
            fl::flash_inner_loop(zs, ks).unwrap_or((f64::NAN, vec![f64::NAN; m], vec![f64::NAN; m]))
        };
        if n >= 256 { (0..n).into_par_iter().map(f).collect() } else { (0..n).map(f).collect() }
    });
    let mut vf = Vec::with_capacity(n);
    let mut xs = Vec::with_capacity(n * m);
    let mut ys = Vec::with_capacity(n * m);
    for (v, x, y) in res { vf.push(v); xs.extend(x); ys.extend(y); }
    Ok((to_py_vec(py, vf), to_py_mat(py, n, m, xs)?, to_py_mat(py, n, m, ys)?))
}

#[pyfunction]
#[pyo3(signature = (zs, Tcs, Pcs, omegas, T=None, P=None, VF=None))]
#[allow(non_snake_case, clippy::type_complexity)]
fn flash_wilson(zs: Vec<f64>, Tcs: Vec<f64>, Pcs: Vec<f64>, omegas: Vec<f64>, T: Option<f64>, P: Option<f64>, VF: Option<f64>) -> PyResult<(f64, f64, f64, Vec<f64>, Vec<f64>)> {
    fl::flash_wilson(&zs, &Tcs, &Pcs, &omegas, T, P, VF).map_err(flash_err)
}

/// Batch Wilson TP flash of one mixture at many (T, P) points.
#[pyfunction]
#[allow(non_snake_case)]
fn flash_wilson_TP_batch<'py>(py: Python<'py>, zs: Vec<f64>, Tcs: Vec<f64>, Pcs: Vec<f64>, omegas: Vec<f64>, Ts: &Bound<'py, PyAny>, Ps: &Bound<'py, PyAny>) -> PyResult<(Bound<'py, numpy::PyArray1<f64>>, Bound<'py, numpy::PyArray2<f64>>, Bound<'py, numpy::PyArray2<f64>>)> {
    let ts = vec1(Ts)?;
    let ps = vec1(Ps)?;
    if ts.len() != ps.len() { return Err(PyValueError::new_err("Ts and Ps must have the same length")); }
    let n = ts.len();
    let m = zs.len();
    let res: Vec<(f64, Vec<f64>, Vec<f64>)> = py.detach(|| {
        let f = |i: usize| match fl::flash_wilson(&zs, &Tcs, &Pcs, &omegas, Some(ts[i]), Some(ps[i]), None) {
            Ok((_, _, vf, x, y)) => (vf, x, y),
            Err(_) => (f64::NAN, vec![f64::NAN; m], vec![f64::NAN; m]),
        };
        if n >= 256 { (0..n).into_par_iter().map(f).collect() } else { (0..n).map(f).collect() }
    });
    let mut vf = Vec::with_capacity(n);
    let mut xs = Vec::with_capacity(n * m);
    let mut ys = Vec::with_capacity(n * m);
    for (v, x, y) in res { vf.push(v); xs.extend(x); ys.extend(y); }
    Ok((to_py_vec(py, vf), to_py_mat(py, n, m, xs)?, to_py_mat(py, n, m, ys)?))
}

pub fn register(parent: &Bound<'_, PyModule>) -> PyResult<()> {
    let m = PyModule::new(parent.py(), "chemicals")?;
    macro_rules! add { ($($f:ident),* $(,)?) => { $( m.add_function(wrap_pyfunction!($f, &m)?)?; )* }; }
    add!(Antoine, TRC_Antoine_extended, Wagner, Wagner_original, Yaws_Psat, Psat_IAPWS, boiling_critical_relation,
         Lee_Kesler, Ambrose_Walton, Sanjari, Edalat,
         Poling, Poling_integral, Poling_integral_over_T, TRCCp, TRCCp_integral, TRCCp_integral_over_T, Shomate,
         Rowlinson_Poling, Rowlinson_Bondi, Zabransky_quasi_polynomial, Zabransky_cubic, Lastovka_Shaw, Dadgostar_Shaw,
         Yen_Woods_saturation, Rackett, Yamada_Gunn, Townsend_Hales, COSTALD, COSTALD_compressed, Rackett_mixture, COSTALD_mixture,
         Viswanath_Natarajan_3, mu_Yaws, PPDS9, Letsou_Stiel, Lucas, Yoon_Thodos, Stiel_Thodos, Herning_Zipperer, Wilke,
         BVirial_Pitzer_Curl, BVirial_Abbott, BVirial_Tsonopoulos, Clapeyron, Pitzer, Velasco, Riedel, Chen, Vetere, Watson,
         Brock_Bird, Pitzer_sigma, Zuo_Stenby, Sastri_Rao, Sato_Riedel, Lakshmi_Prasad, Gharagheizi_liquid, DIPPR9H,
         Wilson_K_value, Rachford_Rice_solution_LN2, flash_inner_loop, flash_inner_loop_batch, flash_wilson, flash_wilson_TP_batch);
    parent.add_submodule(&m)?;
    Ok(())
}
