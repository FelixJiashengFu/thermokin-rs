use std::time::Instant;
fn main() {
    let path = std::env::args().nth(1).expect("json path");
    let s = std::fs::read_to_string(path).unwrap();
    let f = tk_coolprop::Fluid::from_coolprop_json(&s).unwrap();
    let n = 200_000;
    let t0 = Instant::now();
    let mut acc = 0.0f64;
    for i in 0..n {
        let d = 0.5 + (i % 1000) as f64 * 1e-3;
        let a = f.alphar(d, 1.2);
        acc += a.a + a.a_dd;
    }
    let dt = t0.elapsed().as_secs_f64() / n as f64;
    println!("{}: alphar {:.3} us ({} )", f.name, dt * 1e6, acc);
    let t0 = Instant::now();
    for i in 0..n {
        let d = 0.5 + (i % 1000) as f64 * 1e-3;
        let a = f.alpha0(d, 1.2);
        acc += a.a + a.a_tt;
    }
    println!("alpha0 {:.3} us", t0.elapsed().as_secs_f64() / n as f64 * 1e6);
    let t0 = Instant::now();
    for i in 0..20000 { let _ = f.saturation_T(300.0 + (i % 100) as f64); }
    println!("sat {:.3} us", t0.elapsed().as_secs_f64() / 20000.0 * 1e6);
    let t0 = Instant::now();
    for i in 0..20000 { let _ = f.rho_TP(300.0 + (i % 500) as f64, 5e6, tk_coolprop::Phase::Auto); }
    println!("rhoTP {:.3} us", t0.elapsed().as_secs_f64() / 20000.0 * 1e6);
    let hs: Vec<f64> = (0..500).map(|i| f.props_TP(300.0 + i as f64, 5e6, tk_coolprop::Phase::Auto).unwrap().hmolar).collect();
    let t0 = Instant::now();
    for i in 0..20000 { let _ = f.props_PH(5e6, hs[i % 500]); }
    println!("PH {:.3} us", t0.elapsed().as_secs_f64() / 20000.0 * 1e6);
    let t0 = Instant::now();
    for i in 0..20000 { let _ = f.saturation_P(1e5 + (i % 100) as f64 * 1e4); }
    println!("satP {:.3} us", t0.elapsed().as_secs_f64() / 20000.0 * 1e6);
}
