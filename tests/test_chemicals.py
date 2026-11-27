"""Validate thermokin_rs.chemicals against the installed `chemicals` package.

Every function is evaluated on hundreds of inputs drawn from chemicals' own
coefficient databases (or realistic random ranges) and compared element-wise.
"""
import numpy as np
import pytest
import chemicals
import chemicals.vapor_pressure as cvp
import chemicals.heat_capacity as chc
import chemicals.critical as ccr
from conftest import assert_close
from thermokin_rs import chemicals as rc

N = 400


def ref_loop(fn, *cols, **kw):
    """Scalar loop over the original function; inputs it rejects (raises) become NaN."""
    out = np.empty(len(cols[0]))
    for i in range(len(cols[0])):
        try:
            out[i] = fn(*[c[i] for c in cols], **kw)
        except (ValueError, ZeroDivisionError, OverflowError):
            out[i] = np.nan
    return out


@pytest.fixture(scope="module")
def csp(rng):
    df = ccr.critical_data_IUPAC.dropna(subset=["Tc", "Pc", "Vc", "Zc", "MW"])
    df = df.sample(n=N, replace=True, random_state=1)
    Tc = df.Tc.values; Pc = df.Pc.values; Vc = df.Vc.values; Zc = df.Zc.values; MW = df.MW.values
    omega = rng.uniform(0.0, 0.6, N)
    Tr = rng.uniform(0.35, 0.98, N)
    T = Tr * Tc
    Tb = rng.uniform(0.55, 0.75, N) * Tc
    return dict(T=T, Tc=Tc, Pc=Pc, Vc=Vc, Zc=Zc, MW=MW, omega=omega, Tb=Tb)


CSP4 = ["Lee_Kesler", "Ambrose_Walton", "Sanjari", "Edalat", "Yamada_Gunn", "BVirial_Pitzer_Curl",
        "BVirial_Abbott", "BVirial_Tsonopoulos", "Pitzer_sigma", "Zuo_Stenby"]


@pytest.mark.parametrize("name", CSP4)
def test_T_Tc_Pc_omega(name, csp):
    d = csp
    ref = ref_loop(getattr(chemicals, name), d["T"], d["Tc"], d["Pc"], d["omega"])
    assert_close(getattr(rc, name)(d["T"], d["Tc"], d["Pc"], d["omega"]), ref, rtol=1e-12, label=name)


def test_misc_csp(csp):
    d = csp
    cases = {
        "Rackett": (d["T"], d["Tc"], d["Pc"], d["Zc"]),
        "Townsend_Hales": (d["T"], d["Tc"], d["Vc"], d["omega"]),
        "COSTALD": (d["T"], d["Tc"], d["Vc"], d["omega"]),
        "Yen_Woods_saturation": (d["T"], d["Tc"], d["Vc"], d["Zc"]),
        "boiling_critical_relation": (d["T"], d["Tb"], d["Tc"], d["Pc"]),
        "Pitzer": (d["T"], d["Tc"], d["omega"]),
        "Velasco": (d["T"], d["Tc"], d["omega"]),
        "Riedel": (d["Tb"], d["Tc"], d["Pc"]),
        "Chen": (d["Tb"], d["Tc"], d["Pc"]),
        "Vetere": (d["Tb"], d["Tc"], d["Pc"]),
        "Brock_Bird": (d["T"], d["Tb"], d["Tc"], d["Pc"]),
        "Sastri_Rao": (d["T"], d["Tb"], d["Tc"], d["Pc"]),
        "Letsou_Stiel": (d["T"], d["MW"], d["Tc"], d["Pc"], d["omega"]),
        "Yoon_Thodos": (d["T"] * 1.5, d["Tc"], d["Pc"], d["MW"]),
        "Stiel_Thodos": (d["T"] * 2.0, d["Tc"], d["Pc"], d["MW"]),
        "Sato_Riedel": (d["T"], d["MW"], d["Tb"], d["Tc"]),
        "Lakshmi_Prasad": (d["T"], d["MW"]),
        "Gharagheizi_liquid": (d["T"], d["MW"], d["Tb"], d["Pc"], d["omega"]),
        "Wilson_K_value": (d["T"], d["Pc"] * 0.05, d["Tc"], d["Pc"], d["omega"]),
        "Clapeyron": (d["T"], d["Tc"], d["Pc"]),
        "Watson": (d["T"], d["MW"] * 300, d["Tb"], d["Tc"]),
    }
    for name, args in cases.items():
        ref = ref_loop(getattr(chemicals, name), *args)
        assert_close(getattr(rc, name)(*args), ref, rtol=1e-12, label=name)
    for kind in ("alcohol", "acid"):
        args = cases["Sastri_Rao"]
        ref = ref_loop(chemicals.Sastri_Rao, *args, chemicaltype=kind)
        assert_close(rc.Sastri_Rao(*args, chemicaltype=kind), ref, rtol=1e-12, label="Sastri_Rao " + kind)


def test_compressed_and_lucas(csp, rng):
    d = csp
    Psat = chemicals.Lee_Kesler(d["T"], d["Tc"], d["Pc"], d["omega"]) if False else np.array([chemicals.Lee_Kesler(*a) for a in zip(d["T"], d["Tc"], d["Pc"], d["omega"])])
    P = Psat + rng.uniform(1e5, 5e7, N)
    Vs = np.array([chemicals.COSTALD(*a) for a in zip(d["T"], d["Tc"], d["Vc"], d["omega"])])
    args = (d["T"], P, Psat, d["Tc"], d["Pc"], d["omega"], Vs)
    assert_close(rc.COSTALD_compressed(*args), ref_loop(chemicals.COSTALD_compressed, *args), rtol=1e-12, label="COSTALD_compressed")
    mu_l = rng.uniform(1e-4, 1e-2, N)
    args = (d["T"], P, d["Tc"], d["Pc"], d["omega"], Psat, mu_l)
    assert_close(rc.Lucas(*args), ref_loop(chemicals.Lucas, *args), rtol=1e-12, label="Lucas")


def test_antoine_poling():
    df = cvp.Psat_data_AntoinePoling
    T = np.concatenate([np.linspace(r.Tmin, r.Tmax, 7) for r in df.itertuples()])
    rep = lambda c: np.repeat(df[c].values, 7)
    A, B, C = rep("A"), rep("B"), rep("C")
    ref = ref_loop(chemicals.Antoine, T, A, B, C)
    assert_close(rc.Antoine(T, A, B, C), ref, label="Antoine")
    assert_close(rc.Antoine(T, A, B, C, base=np.e), ref_loop(lambda *a: chemicals.Antoine(*a, base=np.e), T, A, B, C), label="Antoine base e")


def test_antoine_extended():
    df = cvp.Psat_data_AntoineExtended
    k = 7
    T = np.concatenate([np.linspace(r.Tmin, r.Tmax, k) for r in df.itertuples()])
    rep = lambda c: np.repeat(df[c].values, k)
    args = (T, rep("Tc"), rep("to"), rep("A"), rep("B"), rep("C"), rep("n"), rep("E"), rep("F"))
    assert_close(rc.TRC_Antoine_extended(*args), ref_loop(chemicals.TRC_Antoine_extended, *args), label="TRC_Antoine_extended")


@pytest.mark.parametrize("table,fn", [("Psat_data_WagnerMcGarry", "Wagner_original"), ("Psat_data_WagnerPoling", "Wagner")])
def test_wagner(table, fn):
    df = getattr(cvp, table)
    k = 7
    T = np.concatenate([np.linspace(r.Tmin, r.Tc, k) for r in df.itertuples()])
    rep = lambda c: np.repeat(df[c].values, k)
    args = (T, rep("Tc"), rep("Pc"), rep("A"), rep("B"), rep("C"), rep("D"))
    assert_close(getattr(rc, fn)(*args), ref_loop(getattr(chemicals, fn), *args), rtol=1e-12, label=fn)


def test_psat_iapws():
    T = np.linspace(273.16, 647.096, 500)
    assert_close(rc.Psat_IAPWS(T), ref_loop(chemicals.Psat_IAPWS, T), label="Psat_IAPWS")


def test_poling_cp():
    df = chc.Cp_data_Poling.dropna(subset=["a0"])
    k = 5
    T = np.concatenate([np.linspace(r.Tmin, r.Tmax, k) for r in df.itertuples()])
    rep = lambda c: np.repeat(df[c].values, k)
    args = (T, rep("a0"), rep("a1"), rep("a2"), rep("a3"), rep("a4"))
    for fn in ("Poling", "Poling_integral", "Poling_integral_over_T"):
        assert_close(getattr(rc, fn)(*args), ref_loop(getattr(chemicals.heat_capacity, fn), *args), rtol=1e-12, label=fn)


def test_trc_cp():
    df = chc.TRC_gas_data
    k = 5
    T = np.concatenate([np.linspace(r.Tmin, r.Tmax, k) for r in df.itertuples()])
    rep = lambda c: np.repeat(df[c].values, k)
    co = tuple(rep(c) for c in ("a0", "a1", "a2", "a3", "a4", "a5", "a6", "a7"))
    assert_close(rc.TRCCp(T, *co), ref_loop(chemicals.TRCCp, T, *co), rtol=1e-12, label="TRCCp")
    I, J = rep("I"), rep("J")
    ref = ref_loop(lambda t, *a: chemicals.TRCCp_integral(t, *a[:-1], I=a[-1]), T, *co, I)
    assert_close(rc.TRCCp_integral(T, *co, I=I), ref, rtol=1e-11, label="TRCCp_integral")
    ref = ref_loop(lambda t, *a: chemicals.TRCCp_integral_over_T(t, *a[:-1], J=a[-1]), T, *co, J)
    assert_close(rc.TRCCp_integral_over_T(T, *co, J=J), ref, rtol=1e-10, atol=1e-9, label="TRCCp_integral_over_T")


def test_other_cp(rng):
    T = rng.uniform(200, 1000, N)
    a = rng.uniform(0.1, 0.3, N)
    MW = rng.uniform(16, 300, N)
    assert_close(rc.Lastovka_Shaw(T, a), ref_loop(chemicals.Lastovka_Shaw, T, a), label="Lastovka_Shaw")
    assert_close(rc.Lastovka_Shaw(T, a, True, MW), ref_loop(lambda t, s, m: chemicals.Lastovka_Shaw(t, s, True, m), T, a, MW), label="Lastovka_Shaw cyclic")
    assert_close(rc.Dadgostar_Shaw(T, a, MW=MW), ref_loop(lambda t, s, m: chemicals.Dadgostar_Shaw(t, s, MW=m), T, a, MW), label="Dadgostar_Shaw")
    co = [rng.uniform(-50, 50, N) for _ in range(5)]
    assert_close(rc.Shomate(T, *co), ref_loop(chemicals.Shomate, T, *co), label="Shomate")
    Tc = T / rng.uniform(0.4, 0.95, N); om = rng.uniform(0, 0.6, N); Cpg = rng.uniform(20, 200, N)
    for fn in ("Rowlinson_Poling", "Rowlinson_Bondi"):
        assert_close(getattr(rc, fn)(T, Tc, om, Cpg), ref_loop(getattr(chemicals, fn), T, Tc, om, Cpg), label=fn)
    co6 = [rng.uniform(-10, 10, N) for _ in range(6)]
    assert_close(rc.Zabransky_quasi_polynomial(T, Tc, *co6), ref_loop(chemicals.Zabransky_quasi_polynomial, T, Tc, *co6), label="Zabransky_quasi_polynomial")
    assert_close(rc.Zabransky_cubic(T, *co6[:4]), ref_loop(chemicals.Zabransky_cubic, T, *co6[:4]), label="Zabransky_cubic")


def test_viscosity_fits(rng):
    T = rng.uniform(250, 500, N)
    A = rng.uniform(-5, -2, N); B = rng.uniform(200, 800, N); C = rng.uniform(-1e-3, 1e-3, N); D = rng.uniform(-1e-6, 1e-6, N)
    assert_close(rc.mu_Yaws(T, A, B, C, D), ref_loop(chemicals.mu_Yaws, T, A, B, C, D), label="mu_Yaws")
    assert_close(rc.Viswanath_Natarajan_3(T, A, B, -C * 1e5), ref_loop(chemicals.Viswanath_Natarajan_3, T, A, B, -C * 1e5), label="VN3")
    E = rng.uniform(1e-5, 1e-3, N)
    args = (T, rng.uniform(0.5, 2, N), rng.uniform(0.5, 2, N), T + rng.uniform(50, 300, N), rng.uniform(30, 100, N), E)
    assert_close(rc.PPDS9(*args), ref_loop(chemicals.PPDS9, *args), label="PPDS9")
    Y = [rng.uniform(1, 5, N) for _ in range(5)]
    args = (T, Y[0], -Y[1] * 1e3, Y[2], -Y[3] * 1e-3, Y[4] * 1e-7)
    assert_close(rc.Yaws_Psat(*args), ref_loop(chemicals.Yaws_Psat, *args), label="Yaws_Psat")


def test_mixing_rules(rng):
    for n in (2, 3, 5, 10):
        for _ in range(30):
            xs = rng.dirichlet(np.ones(n)); mus = rng.uniform(1e-5, 3e-5, n); MWs = rng.uniform(2, 200, n)
            assert_close(rc.Wilke(xs, mus, MWs), chemicals.Wilke(list(xs), list(mus), list(MWs)), label="Wilke")
            assert_close(rc.Herning_Zipperer(xs, mus, MWs), chemicals.Herning_Zipperer(list(xs), list(mus), list(MWs)), label="HZ")
            Tcs = rng.uniform(300, 600, n); Pcs = rng.uniform(2e6, 6e6, n); Zrs = rng.uniform(0.23, 0.29, n)
            Vcs = rng.uniform(1e-4, 5e-4, n); oms = rng.uniform(0, 0.5, n); T = 0.6 * Tcs.min()
            assert_close(rc.Rackett_mixture(T, xs, MWs, Tcs, Pcs, Zrs), chemicals.Rackett_mixture(T, list(xs), list(MWs), list(Tcs), list(Pcs), list(Zrs)), label="Rackett_mixture")
            assert_close(rc.COSTALD_mixture(xs, T, Tcs, Vcs, oms), chemicals.COSTALD_mixture(list(xs), T, list(Tcs), list(Vcs), list(oms)), label="COSTALD_mixture")
            ks = rng.uniform(0.08, 0.2, n)
            assert_close(rc.DIPPR9H(xs, ks), chemicals.DIPPR9H(list(xs), list(ks)), label="DIPPR9H")


def test_rachford_rice(rng):
    from chemicals.rachford_rice import flash_inner_loop, Rachford_Rice_solution_LN2
    n_ok = 0
    for n in (2, 3, 4, 6, 10, 20):
        for _ in range(200):
            zs = rng.dirichlet(np.ones(n)); Ks = np.exp(rng.normal(0, 1.5, n))
            if Ks.max() < 1 or Ks.min() > 1:
                with pytest.raises(ValueError):
                    rc.flash_inner_loop(list(zs), list(Ks))
                continue
            VF, xs, ys = flash_inner_loop(list(zs), list(Ks))
            VF2, xs2, ys2 = rc.flash_inner_loop(list(zs), list(Ks))
            if n > 2:  # Rachford-Rice residual of our root
                assert abs(sum(z * (k - 1) / (1 + VF2 * (k - 1)) for z, k in zip(zs, Ks))) < 1e-12
            assert_close(VF2, VF, rtol=1e-10, atol=1e-13, label=f"VF n={n}")
            assert_close(xs2, xs, rtol=1e-9, atol=1e-14, label="xs")
            assert_close(ys2, ys, rtol=1e-9, atol=1e-14, label="ys")
            if n >= 3:
                VF3, _, _ = Rachford_Rice_solution_LN2(list(zs), list(Ks))
                assert_close(rc.Rachford_Rice_solution_LN2(list(zs), list(Ks))[0], VF3, rtol=1e-10, atol=1e-13, label="LN2")
            n_ok += 1
    assert n_ok > 500


def test_rachford_rice_batch(rng):
    from chemicals.rachford_rice import flash_inner_loop
    n, m = 2000, 6
    Z = rng.dirichlet(np.ones(m), size=n)
    K = np.exp(rng.normal(0, 1.0, (n, m)))
    K[:, 0] = 5.0; K[:, -1] = 0.1
    VF, X, Y = rc.flash_inner_loop_batch(Z, K)
    for i in range(0, n, 37):
        v, x, y = flash_inner_loop(list(Z[i]), list(K[i]))
        assert_close(VF[i], v, rtol=1e-10, atol=1e-13); assert_close(X[i], x, rtol=1e-9, atol=1e-14)


def test_flash_wilson(rng):
    from chemicals.flash_basic import flash_wilson
    Tcs = [190.564, 305.32, 369.83, 425.12, 469.7]; Pcs = [4599000.0, 4872000.0, 4248000.0, 3796000.0, 3370000.0]
    oms = [0.008, 0.098, 0.152, 0.193, 0.251]
    for _ in range(200):
        zs = list(rng.dirichlet(np.ones(5)))
        T = rng.uniform(220, 360); P = rng.uniform(5e5, 4e6)
        try:
            ref = flash_wilson(zs, Tcs, Pcs, oms, T=T, P=P)
        except Exception:
            continue
        got = rc.flash_wilson(zs, Tcs, Pcs, oms, T=T, P=P)
        assert_close(got[2], ref[2], rtol=1e-10, atol=1e-13, label="TP VF"); assert_close(got[3], ref[3], rtol=1e-9)
        VF = rng.uniform(0.05, 0.95)
        # chemicals stops its Newton solve at a residual of ~1e-8 for (T, VF) and
        # (P, VF) specs; ours converges to round-off, so compare at 1e-7 and check
        # that our own Rachford-Rice residual is at machine precision.
        def rr_resid(T, P, VF):
            Ks = [pc / P * np.exp(5.37 * (1 + o) * (1 - tc / T)) for pc, tc, o in zip(Pcs, Tcs, oms)]
            return sum(z * (k - 1) / (1 + VF * (k - 1)) for z, k in zip(zs, Ks))
        ref = flash_wilson(zs, Tcs, Pcs, oms, T=T, VF=VF); got = rc.flash_wilson(zs, Tcs, Pcs, oms, T=T, VF=VF)
        assert_close(got[1], ref[1], rtol=1e-7, label="TVF P"); assert_close(got[4], ref[4], rtol=1e-6)
        assert abs(rr_resid(*got[:3])) < 1e-12
        ref = flash_wilson(zs, Tcs, Pcs, oms, P=P, VF=VF); got = rc.flash_wilson(zs, Tcs, Pcs, oms, P=P, VF=VF)
        assert_close(got[0], ref[0], rtol=1e-7, label="PVF T"); assert_close(got[3], ref[3], rtol=1e-6)
        assert abs(rr_resid(*got[:3])) < 1e-12
        for vf in (0.0, 1.0):
            ref = flash_wilson(zs, Tcs, Pcs, oms, T=T, VF=vf); got = rc.flash_wilson(zs, Tcs, Pcs, oms, T=T, VF=vf)
            assert_close(got[1], ref[1], rtol=1e-12, label=f"T VF={vf}")
    Ts = rng.uniform(250, 320, 500); Ps = rng.uniform(1e6, 3e6, 500); zs = [0.2] * 5
    VF, X, Y = rc.flash_wilson_TP_batch(zs, Tcs, Pcs, oms, Ts, Ps)
    for i in range(0, 500, 25):
        assert_close(VF[i], flash_wilson(zs, Tcs, Pcs, oms, T=Ts[i], P=Ps[i])[2], rtol=1e-10, atol=1e-13)


def test_scalar_returns_float():
    assert isinstance(rc.Antoine(300.0, 8.7687, 395.744, -6.469), float)
    assert rc.Antoine(100.0, 8.7687, 395.744, -6.469) == pytest.approx(34478.367349639, rel=1e-12)
