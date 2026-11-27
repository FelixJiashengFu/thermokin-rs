"""Validate thermokin_rs.pyeql (LGPL companion package) against pyEQL 1.x.

pyEQL works with pint quantities; the Rust functions take plain floats in
pyEQL's internal units (K, mol/kg, kg^0.5/mol^0.5). Water density and the
dielectric constant are checked against the `iapws` package that pyEQL uses.
"""
import numpy as np
import pytest
import mpmath as mp
from pyEQL import ureg
import pyEQL.activity_correction as ac
import pyEQL.equilibrium as peq
from iapws import IAPWS97
from conftest import assert_close
import thermokin_rs.pyeql as rp

Ts = np.linspace(273.15, 368.15, 12)


def q(v, u):
    return ureg.Quantity(v, u)


def test_water_properties_match_iapws():
    for T in Ts:
        w = IAPWS97(T=float(T), P=0.101325)
        assert_close(rp.water_density(float(T)), w.rho, rtol=1e-13)
        assert_close(rp.water_dielectric_constant(float(T)), w.epsilon, rtol=1e-13)


def test_debye_parameters():
    for T in Ts:
        Tq = f"{T} K"
        assert_close(rp._debye_parameter_B(T), ac._debye_parameter_B(Tq).magnitude, rtol=1e-12)
        assert_close(rp._debye_parameter_activity(T), ac._debye_parameter_activity(Tq).magnitude, rtol=1e-12)
        assert_close(rp._debye_parameter_osmotic(T), ac._debye_parameter_osmotic(Tq).magnitude, rtol=1e-12)
        assert_close(rp._debye_parameter_volume(T), ac._debye_parameter_volume(Tq).magnitude, rtol=1e-12)


@pytest.mark.parametrize("name", ["debyehuckel", "guntelberg", "davies"])
def test_simple_activity_models(name, rng):
    fn_ref = getattr(ac, f"get_activity_coefficient_{name}")
    fn = getattr(rp, f"get_activity_coefficient_{name}")
    I = 10 ** rng.uniform(-5, -0.3, 60)
    z = rng.integers(1, 4, 60).astype(float)
    T = rng.uniform(275, 360, 60)
    ref = np.array([fn_ref(q(I[i], "mol/kg"), z=int(z[i]), temperature=f"{T[i]} K").magnitude for i in range(60)])
    assert_close(fn(I, z, T), ref, rtol=1e-12)
    # scalar path and defaults (z=1, 25 °C)
    assert_close(fn(0.01), fn_ref(q(0.01, "mol/kg")).magnitude, rtol=1e-12)


def pitzer_args(rng, k):
    return dict(
        I=10 ** rng.uniform(-3, 0.7, k), m=10 ** rng.uniform(-3, 0.5, k),
        a1=rng.choice([2.0, 1.4], k), a2=rng.choice([0.0, 12.0], k),
        b0=rng.uniform(-0.1, 0.3, k), b1=rng.uniform(0.0, 1.5, k), b2=rng.uniform(-50, 0, k) * (rng.random(k) < 0.3),
        C=rng.uniform(-0.01, 0.01, k), zc=rng.integers(1, 3, k).astype(float), za=-rng.integers(1, 3, k).astype(float),
        nc=rng.integers(1, 3, k).astype(float), na=rng.integers(1, 3, k).astype(float), T=rng.uniform(278, 350, k))


def test_pitzer_activity_and_osmotic(rng):
    k = 80
    p = pitzer_args(rng, k)
    g = rp.get_activity_coefficient_pitzer(p["I"], p["m"], p["a1"], p["a2"], p["b0"], p["b1"], p["b2"], p["C"],
                                           p["zc"], p["za"], p["nc"], p["na"], p["T"])
    phi = rp.get_osmotic_coefficient_pitzer(p["I"], p["m"], p["a1"], p["a2"], p["b0"], p["b1"], p["b2"], p["C"],
                                            p["zc"], p["za"], p["nc"], p["na"], p["T"])
    for i in range(k):
        args = (q(p["I"][i], "mol/kg"), q(p["m"][i], "mol/kg"), p["a1"][i], p["a2"][i], p["b0"][i], p["b1"][i], p["b2"][i],
                p["C"][i], int(p["zc"][i]), int(p["za"][i]), int(p["nc"][i]), int(p["na"][i]))
        rg = ac.get_activity_coefficient_pitzer(*args, temperature=f"{p['T'][i]} K").magnitude
        ro = ac.get_osmotic_coefficient_pitzer(*args, temperature=f"{p['T'][i]} K").magnitude
        # pyEQL's f1 loses ~1e-16/x² digits for small alpha*sqrt(I); allow for that
        assert_close(g[i], rg, rtol=1e-10, label=f"gamma {i}")
        assert_close(phi[i], ro, rtol=1e-11, label=f"phi {i}")


def test_pitzer_apparent_volume(rng):
    k = 40
    p = pitzer_args(rng, k)
    V_o = rng.uniform(-10, 40, k)
    out = rp.get_apparent_volume_pitzer(p["I"], p["m"], p["a1"], p["a2"], p["b0"] * 1e-5, p["b1"] * 1e-5, p["b2"] * 1e-5,
                                        p["C"] * 1e-6, V_o, p["zc"], p["za"], p["nc"], p["na"], 298.15)
    for i in range(k):
        ref = ac.get_apparent_volume_pitzer(q(p["I"][i], "mol/kg"), q(p["m"][i], "mol/kg"), p["a1"][i], p["a2"][i],
                                            p["b0"][i] * 1e-5, p["b1"][i] * 1e-5, p["b2"][i] * 1e-5, p["C"][i] * 1e-6, V_o[i],
                                            int(p["zc"][i]), int(p["za"][i]), int(p["nc"][i]), int(p["na"][i]),
                                            temperature="298.15 K").magnitude
        assert_close(out[i], ref, rtol=1e-10, atol=1e-12, label=f"V {i}")


def test_pitzer_f1_f2_vs_mpmath():
    mp.mp.dps = 40
    xs = np.concatenate([10 ** np.linspace(-8, -0.0001, 30), np.linspace(0.999, 30, 30)])
    f1 = lambda x: 2 * (1 - (1 + x) * mp.e ** (-x)) / x ** 2
    f2 = lambda x: -2 * (1 - (1 + x + x ** 2 / 2) * mp.e ** (-x)) / x ** 2
    ref1 = np.array([float(f1(mp.mpf(x))) for x in xs])
    ref2 = np.array([float(f2(mp.mpf(x))) for x in xs])
    assert_close(rp._pitzer_f1(xs), ref1, rtol=3e-15)
    assert_close(rp._pitzer_f2(xs), ref2, rtol=3e-15)
    # pyEQL's closed form for comparison: fine for x >= 0.1, cancellation below
    x = 1e-6
    exact = float(f1(mp.mpf(x)))
    assert abs(rp._pitzer_f1(x) / exact - 1) < 3e-15
    assert abs(float(ac._pitzer_f1(x)) / exact - 1) > 1e-8  # upstream closed form loses digits here
    assert rp._pitzer_f1(0.0) == 0.0 == ac._pitzer_f1(0)


def test_equilibrium_helpers(rng):
    for _ in range(30):
        K, dH, T = 10 ** rng.uniform(-10, 2), rng.uniform(-8e4, 8e4), rng.uniform(275, 370)
        ref = peq.adjust_temp_vanthoff(K, q(dH, "J/mol"), q(T, "K")).magnitude
        assert_close(rp.adjust_temp_vanthoff(K, dH, T), ref, rtol=1e-12)
        ref = peq.adjust_temp_arrhenius(K, q(dH, "J/mol"), q(T, "K")).magnitude
        assert_close(rp.adjust_temp_arrhenius(K, dH, T), ref, rtol=1e-12)
        c = rng.normal(size=5) * [1, 10, 1e-2, 1e-5, 1e3]
        # upstream mixes dimensionless c1 with c2/T, so it only runs on plain floats
        ref = peq.adjust_temp_pitzer(*c, T, 298.15)
        assert_close(rp.adjust_temp_pitzer(*c, T), ref, rtol=1e-12, atol=1e-12)
    pk = [2.148, 7.198, 12.375]
    for pH in np.linspace(0, 14, 29):
        for n in range(4):
            assert_close(rp.alpha(n, pH, pk), peq.alpha(n, pH, pk), rtol=1e-12, atol=1e-300)
    arr = rp.alpha(1, np.linspace(0, 14, 29), pk)
    assert_close(arr, [peq.alpha(1, p, pk) for p in np.linspace(0, 14, 29)], rtol=1e-12)
    with pytest.raises(ValueError):
        rp.alpha(0, 7.0, [])


def test_alpha_extreme_ph_does_not_underflow():
    # pyEQL's direct products underflow to 0/0 for strongly polyprotic acids at high pH
    pk = [1.0, 3.0, 5.0, 7.0, 9.0, 11.0, 13.0] * 8
    a = rp.alpha(len(pk), 14.0, pk)
    assert 0.0 < a <= 1.0


def test_ionic_strength():
    m = np.array([[0.1, 0.1, 0.0], [0.05, 0.1, 0.05]])
    z = [1.0, -1.0, 2.0]
    assert_close(rp.ionic_strength(m, z), [0.1, 0.5 * (0.05 + 0.1 + 0.2)], rtol=1e-15)
