//! `fluids.atmosphere.ATMOSPHERE_1976` — U.S. Standard Atmosphere 1976.

const H_STD: [f64; 8] = [0.0, 11E3, 20E3, 32E3, 47E3, 51E3, 71E3, 84852.0];
const T_GRAD: [f64; 8] = [-6.5E-3, 0.0, 1E-3, 2.8E-3, 0.0, -2.8E-3, -2E-3, 0.0];
const T_STD: [f64; 8] = [288.15, 216.65, 216.65, 228.65, 270.65, 270.65, 214.65, 186.946];
const P_STD: [f64; 8] = [101325.0, 22632.06397346291, 5474.8886696777745, 868.0186847552279,
    110.90630555496608, 66.93887311868738, 3.956420428040732, 0.3733835899762159];
const R0: f64 = 6356766.0;
const M0: f64 = 28.9644;
const G0: f64 = 9.80665;

#[derive(Clone, Copy, Debug)]
pub struct Atmosphere { pub T: f64, pub P: f64, pub rho: f64, pub v_sonic: f64, pub mu: f64, pub k: f64, pub g: f64, pub H: f64 }

fn ind_from_h(h: f64) -> usize {
    if h <= 0.0 { return 0; }
    for (i, hi) in H_STD.iter().enumerate() { if *hi >= h { return i - 1; } }
    7
}

#[allow(non_snake_case)]
pub fn atmosphere_1976(Z: f64, dT: f64) -> Atmosphere {
    let h = R0 * Z / (R0 + Z);
    let i = ind_from_h(h);
    let h_above = h - H_STD[i];
    let mut t = T_STD[i] + T_GRAD[i] * h_above;
    let r = 8314.32;
    let p = if T_GRAD[i] == 0.0 { P_STD[i] * (-G0 * M0 * h_above / (r * T_STD[i])).exp() }
            else { P_STD[i] * (T_STD[i] / t).powf(G0 * M0 / (r * T_GRAD[i])) };
    t += dT;
    let x0 = R0 / (R0 + Z);
    Atmosphere {
        T: t, P: p,
        rho: p * 0.003_483_676_355_973_79 / t,
        v_sonic: (401.874_300_865_890_46 * t).sqrt(),
        mu: 1.458E-6 * t * t.sqrt() / (t + 110.4),
        k: 2.64638E-3 * t * t.sqrt() / (t + 245.4 * (-27.631_021_115_928_55 / t).exp()),
        g: G0 * x0 * x0,
        H: h,
    }
}
