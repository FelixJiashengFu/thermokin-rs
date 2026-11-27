//! `thermokin_rs_pyeql._pyeql`: bindings for tk-pyeql (LGPL-3.0-or-later).
#![allow(non_snake_case)]

use numpy::IntoPyArray;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use tk_pyeql as pe;
use tk_pyutil::bfn;

bfn!(water_density, |T: f64| pe::water_at_1atm(T).0, [T], []);
bfn!(water_dielectric_constant, |T: f64| pe::water_at_1atm(T).1, [T], []);
bfn!(_debye_parameter_B, pe::debye_parameter_B, [temperature], []);
bfn!(_debye_parameter_activity, pe::debye_parameter_activity, [temperature], []);
bfn!(_debye_parameter_osmotic, pe::debye_parameter_osmotic, [temperature], []);
bfn!(_debye_parameter_volume, pe::debye_parameter_volume, [temperature], []);
bfn!(get_activity_coefficient_debyehuckel, pe::activity_coefficient_debyehuckel, [ionic_strength], [z = 1.0, temperature = 298.15]);
bfn!(get_activity_coefficient_guntelberg, pe::activity_coefficient_guntelberg, [ionic_strength], [z = 1.0, temperature = 298.15]);
bfn!(get_activity_coefficient_davies, pe::activity_coefficient_davies, [ionic_strength], [z = 1.0, temperature = 298.15]);
bfn!(_pitzer_f1, pe::pitzer_f1, [x], []);
bfn!(_pitzer_f2, pe::pitzer_f2, [x], []);
bfn!(_pitzer_B_MX, pe::pitzer_B_MX, [ionic_strength, alpha1, alpha2, beta0, beta1, beta2], []);
bfn!(_pitzer_B_phi, pe::pitzer_B_phi, [ionic_strength, alpha1, alpha2, beta0, beta1, beta2], []);
bfn!(_pitzer_log_gamma, pe::pitzer_log_gamma, [ionic_strength, molality, B_MX, B_phi, C_phi, z_cation, z_anion, nu_cation, nu_anion], [temperature = 298.15, b = 1.2]);
bfn!(get_activity_coefficient_pitzer, pe::activity_coefficient_pitzer,
     [ionic_strength, molality, alpha1, alpha2, beta0, beta1, beta2, C_phi, z_cation, z_anion, nu_cation, nu_anion], [temperature = 298.15, b = 1.2]);
bfn!(get_osmotic_coefficient_pitzer, pe::osmotic_coefficient_pitzer,
     [ionic_strength, molality, alpha1, alpha2, beta0, beta1, beta2, C_phi, z_cation, z_anion, nu_cation, nu_anion], [temperature = 298.15, b = 1.2]);
bfn!(get_apparent_volume_pitzer, pe::apparent_volume_pitzer,
     [ionic_strength, molality, alpha1, alpha2, beta0, beta1, beta2, C_phi, V_o, z_cation, z_anion, nu_cation, nu_anion], [temperature = 298.15, b = 1.2]);
bfn!(adjust_temp_pitzer, pe::adjust_temp_pitzer, [c1, c2, c3, c4, c5, temp], [temp_ref = 298.15]);
bfn!(adjust_temp_pitzer_phreeqc, pe::adjust_temp_pitzer_phreeqc, [a0, a1, a2, a3, a4, a5, temp], [temp_ref = 298.15]);
bfn!(adjust_temp_vanthoff, pe::adjust_temp_vanthoff, [equilibrium_constant, enthalpy, temperature], [reference_temperature = 298.15]);
bfn!(adjust_temp_arrhenius, pe::adjust_temp_arrhenius, [rate_constant, activation_energy, temperature], [reference_temperature = 298.15]);

/// Fraction of a polyprotic acid that has lost n protons, for one pH or an array of pH.
#[pyfunction]
fn alpha<'py>(py: Python<'py>, n: usize, pH: &Bound<'py, PyAny>, pKa_list: Vec<f64>) -> PyResult<Py<PyAny>> {
    if let Ok(v) = pH.extract::<f64>() {
        let a = pe::alpha(n, v, &pKa_list).map_err(PyValueError::new_err)?;
        return Ok(a.into_pyobject(py)?.into_any().unbind());
    }
    let xs = tk_pyutil::vec1(pH)?;
    let out: Result<Vec<f64>, _> = xs.iter().map(|&p| pe::alpha(n, p, &pKa_list)).collect();
    Ok(out.map_err(PyValueError::new_err)?.into_pyarray(py).into_any().unbind())
}

/// Ionic strength ½ Σ m z² for one solution (1-D) or many (rows of a 2-D array).
#[pyfunction]
fn ionic_strength<'py>(py: Python<'py>, molalities: &Bound<'py, PyAny>, charges: Vec<f64>) -> PyResult<Py<PyAny>> {
    let n = charges.len();
    if let Ok((r, c, v)) = tk_pyutil::mat2(molalities) {
        if c != n { return Err(PyValueError::new_err("one charge per column")); }
        let out: Vec<f64> = (0..r).map(|i| pe::ionic_strength(&v[i * c..(i + 1) * c], &charges)).collect();
        return Ok(out.into_pyarray(py).into_any().unbind());
    }
    let m = tk_pyutil::vec1(molalities)?;
    if m.len() != n { return Err(PyValueError::new_err("one charge per species")); }
    Ok(pe::ionic_strength(&m, &charges).into_pyobject(py)?.into_any().unbind())
}

#[pymodule]
fn _pyeql(m: &Bound<'_, PyModule>) -> PyResult<()> {
    macro_rules! add { ($($f:ident),* $(,)?) => {
        let names: Vec<&str> = vec![$(stringify!($f)),*];
        $( m.add_function(wrap_pyfunction!($f, m)?)?; )*
        m.add("__all__", names)?;
    }; }
    add!(water_density, water_dielectric_constant, _debye_parameter_B, _debye_parameter_activity, _debye_parameter_osmotic,
         _debye_parameter_volume, get_activity_coefficient_debyehuckel, get_activity_coefficient_guntelberg,
         get_activity_coefficient_davies, _pitzer_f1, _pitzer_f2, _pitzer_B_MX, _pitzer_B_phi, _pitzer_log_gamma,
         get_activity_coefficient_pitzer, get_osmotic_coefficient_pitzer, get_apparent_volume_pitzer, adjust_temp_pitzer,
         adjust_temp_pitzer_phreeqc, adjust_temp_vanthoff, adjust_temp_arrhenius, alpha, ionic_strength);
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    Ok(())
}
