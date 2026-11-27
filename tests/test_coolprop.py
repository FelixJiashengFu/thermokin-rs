"""Validate thermokin_rs.coolprop against CoolProp 8.x (and teqp for αʳ).

The Rust side reads each fluid's definition from CoolProp's own JSON, so the
comparison is like-for-like: same EOS terms, reducing state and reference
state. Checked here:

* α⁰, αʳ and their derivatives for all 137 CoolProp fluids (AbstractState),
  and αʳ derivatives against teqp's independent implementation;
* saturation (Akasaka's method) against CoolProp's superancillaries over
  [Tmin, 0.999 Tc], plus Gibbs-energy equality of the two phases;
* T-P, P-H, P-S, P-Q, T-Q, T-D states against PropsSI on a grid spanning
  liquid, vapour and supercritical states;
* vectorised calls, NaN on failure, and the PropsSI wrapper.
"""
import json
import numpy as np
import pytest
import CoolProp
import CoolProp.CoolProp as CP
import thermokin_rs.coolprop as tk

ALL = CP.FluidsList()
REPRESENTATIVE = ["Water", "CarbonDioxide", "R134a", "Methane", "Nitrogen", "Ammonia", "n-Heptane",
                  "Propane", "R1234yf", "Hydrogen", "Helium", "Argon", "Methanol", "R125", "MM", "Toluene"]
# (δ, τ) points: dilute gas, liquid-like, near-critical (but not exactly at the
# critical point, where the IAPWS-95 non-analytic terms make α_ττ diverge)
DT_POINTS = [(0.3, 1.5), (2.2, 0.9), (0.01, 2.5), (1.3, 1.2), (1.05, 0.98), (2.8, 1.6)]


def rel(a, b, floor):
    return abs(a - b) / max(abs(b), floor)


@pytest.mark.parametrize("name", ALL)
def test_helmholtz_derivatives_match_coolprop(name):
    f = tk.fluid(name)
    AS = CoolProp.AbstractState("HEOS", name)
    for d, t in DT_POINTS:
        AS.specify_phase(CoolProp.iphase_gas)
        AS.update(CoolProp.DmolarT_INPUTS, d * f.rhomolar_reducing, f.T_reducing / t)
        ref_r = [AS.alphar(), AS.dalphar_dDelta(), AS.d2alphar_dDelta2(), AS.dalphar_dTau(), AS.d2alphar_dTau2(), AS.d2alphar_dDelta_dTau()]
        ref_0 = [AS.alpha0(), AS.dalpha0_dDelta(), AS.d2alpha0_dDelta2(), AS.dalpha0_dTau(), AS.d2alpha0_dTau2(), AS.d2alpha0_dDelta_dTau()]
        AS.unspecify_phase()
        for a, b in zip(f.alphar(d, t) + f.alpha0(d, t), ref_r + ref_0):
            assert rel(a, b, 1e-3) < 2e-11, (name, d, t, a, b)


@pytest.mark.parametrize("name", ["Water", "Methane", "CarbonDioxide", "R134a", "Ammonia", "Propane", "Argon"])
def test_residual_helmholtz_matches_teqp(name):
    # Nitrogen is left out: teqp's bundled nitrogen file differs from CoolProp's at 1e-6
    teqp = pytest.importorskip("teqp")
    m = teqp.build_multifluid_model([name], teqp.get_datapath())
    f = tk.fluid(name)
    z = np.array([1.0])
    for d, t in DT_POINTS:
        T, rho = f.T_reducing / t, d * f.rhomolar_reducing
        a = f.alphar(d, t)
        ours = [a[0], t * a[3], d * a[1], t * t * a[4], d * d * a[2], t * d * a[5]]
        ref = [m.get_Ar00(T, rho, z), m.get_Ar10(T, rho, z), m.get_Ar01(T, rho, z),
               m.get_Ar20(T, rho, z), m.get_Ar02(T, rho, z), m.get_Ar11(T, rho, z)]
        for x, y in zip(ours, ref):
            assert rel(x, y, 1e-3) < 1e-11, (name, d, t, x, y)


def test_every_fluid_loads():
    names = [tk.fluid(n).name for n in ALL]
    assert len(names) == len(ALL) == 137


def sat_sweep(name, n=25):
    f = tk.fluid(name)
    for T in np.linspace(f.T_min + 1e-6, 0.999 * f.T_critical, n):
        yield f, T


@pytest.mark.parametrize("name", [n for n in ALL if n != "PropyleneGlycol" and not tk.fluid(n).pseudo_pure])
def test_saturation_matches_superancillaries(name):
    AS = CoolProp.AbstractState("HEOS", name)
    for f, T in sat_sweep(name):
        p, rl, rv = f.saturation_T(T)
        assert rel(rl, CP.PropsSI("Dmolar", "T", T, "Q", 0, name), 0) < 1e-10, (name, T)
        assert rel(rv, CP.PropsSI("Dmolar", "T", T, "Q", 1, name), 0) < 1e-10, (name, T)
        # p is the vapour-side pressure; check it against CoolProp's EOS at that density
        AS.specify_phase(CoolProp.iphase_gas)
        AS.update(CoolProp.DmolarT_INPUTS, rv, T)
        assert rel(p, AS.p(), 0) < 5e-12   # p is taken at the last Newton iterate (step < 1e-12)
        gV = AS.gibbsmolar()
        AS.update(CoolProp.DmolarT_INPUTS, rl, T)
        assert abs(AS.gibbsmolar() - gV) < 1e-10 * f.gas_constant * T * 100
        AS.unspecify_phase()


def test_propylene_glycol_superancillary_is_off_below_337K():
    """Upstream finding: CoolProp 8.1's PropyleneGlycol superancillary departs
    from its own EOS at low T (its check points start at 337 K). With
    superancillaries disabled CoolProp agrees with the Rust solver."""
    f = tk.fluid("PropyleneGlycol")
    p, rl, rv = f.saturation_T(300.0)
    sa = CP.PropsSI("Dmolar", "T", 300.0, "Q", 1, "PropyleneGlycol")
    assert abs(rv / sa - 1) > 1e-3          # SA is off by ~0.3 % here
    CP.set_config_bool(CP.ENABLE_SUPERANCILLARIES, False)
    try:
        assert rel(rv, CP.PropsSI("Dmolar", "T", 300.0, "Q", 1, "PropyleneGlycol"), 0) < 1e-9
        assert rel(rl, CP.PropsSI("Dmolar", "T", 300.0, "Q", 0, "PropyleneGlycol"), 0) < 1e-12
    finally:
        CP.set_config_bool(CP.ENABLE_SUPERANCILLARIES, True)
    # Gibbs equality holds at the Rust solution
    AS = CoolProp.AbstractState("HEOS", "PropyleneGlycol")
    AS.specify_phase(CoolProp.iphase_gas)
    AS.update(CoolProp.DmolarT_INPUTS, rv, 300.0); gV = AS.gibbsmolar()
    AS.update(CoolProp.DmolarT_INPUTS, rl, 300.0); gL = AS.gibbsmolar()
    assert abs(gL - gV) < 1e-9


def grid(name, nT=7, np_=7):
    f = tk.fluid(name)
    Tmin, Tmax = CP.PropsSI("Tmin", name), CP.PropsSI("Tmax", name)
    pmax = CP.PropsSI("pmax", name)
    for T in np.linspace(Tmin + 2, min(1.8 * f.T_critical, Tmax), nT):
        for p in np.geomspace(1e3, min(0.8 * pmax, 3 * f.p_critical), np_):
            yield f, float(T), float(p)


PROPS = ["Dmolar", "Hmolar", "Smolar", "Umolar", "Cpmolar", "Cvmolar", "A"]


@pytest.mark.parametrize("name", [n for n in ALL if not tk.fluid(n).pseudo_pure])
def test_TP_and_PH_PS_flashes_match_propssi(name):
    n = 0
    for f, T, p in grid(name):
        try:
            ref = [CP.PropsSI(k, "T", T, "P", p, name) for k in PROPS]
        except ValueError:
            continue  # outside CoolProp's domain
        got = f.props(PROPS, "T", T, "P", p)
        R = f.gas_constant
        floors = [1.0, R * T, R, R * T, R, R, 1.0]
        for k, a, b, fl in zip(PROPS, got, ref, floors):
            assert rel(a, b, fl) < 1e-9, (name, T, p, k, a, b)
        # inverse flashes recover T
        assert rel(f.props("T", "P", p, "Hmolar", ref[1]), T, 0) < 1e-10, (name, T, p, "PH")
        assert rel(f.props("T", "P", p, "Smolar", ref[2]), T, 0) < 1e-10, (name, T, p, "PS")
        n += 1
    assert n >= 20


@pytest.mark.parametrize("name", REPRESENTATIVE)
def test_two_phase_states(name):
    f = tk.fluid(name)
    for T in np.linspace(f.T_min + 0.02 * (f.T_critical - f.T_min), 0.98 * f.T_critical, 5):
        for Q in (0.0, 0.3, 1.0):
            for k in ("P", "Dmolar", "Hmolar", "Smolar"):
                # CoolProp's superancillary p is a fit; at sub-pascal pressures it sits ~1e-7
                # from the EOS (the vapour-side EOS pressure is checked in the saturation test)
                tol = 1e-6 if k == "P" else 1e-9
                assert rel(f.props(k, "T", T, "Q", Q), CP.PropsSI(k, "T", T, "Q", Q, name), 1.0) < tol, (name, T, Q, k)
        p = f.props("P", "T", T, "Q", 0)
        assert rel(f.props("T", "P", p, "Q", 0.5), T, 0) < 1e-10
        p_sa = CP.PropsSI("P", "T", T, "Q", 0, name)
        # (CoolProp inverts its superancillary fit; at millipascal pressures that fit is ~1e-5 from the EOS)
        assert rel(f.props("T", "P", p_sa, "Q", 0.5), CP.PropsSI("T", "P", p_sa, "Q", 0.5, name), 0) < 1e-5
        hL, hV = CP.PropsSI("Hmolar", "T", T, "Q", 0, name), CP.PropsSI("Hmolar", "T", T, "Q", 1, name)
        h = 0.25 * hL + 0.75 * hV
        assert abs(f.props("Q", "P", p, "Hmolar", h) - 0.75) < 1e-8
        # T-D inside the dome reports the mixture
        rho = 1.0 / (0.6 / CP.PropsSI("Dmolar", "T", T, "Q", 0, name) + 0.4 / CP.PropsSI("Dmolar", "T", T, "Q", 1, name))
        assert abs(f.props("Q", "T", T, "Dmolar", rho) - 0.4) < 1e-9


def test_mass_basis_aliases_match_propssi():
    w = tk.fluid("Water")
    for k in ("D", "H", "S", "U", "C", "O", "A", "G", "Z"):
        assert rel(w.props(k, "T", 350.0, "P", 2e5), CP.PropsSI(k, "T", 350.0, "P", 2e5, "Water"), 1.0) < 1e-10, k
    assert rel(w.props("T", "P", 2e5, "H", CP.PropsSI("H", "T", 350.0, "P", 2e5, "Water")), 350.0, 0) < 1e-12
    D = CP.PropsSI("D", "T", 350.0, "P", 2e5, "Water")
    assert rel(w.props("H", "T", 350.0, "D", D), CP.PropsSI("H", "T", 350.0, "D", D, "Water"), 1.0) < 1e-11


def test_vectorised_calls_and_failures():
    w = tk.fluid("Water")
    T = np.linspace(280, 900, 200).reshape(20, 10)
    h = w.props("H", "T", T, "P", 101325.0)
    assert h.shape == T.shape
    for i in (0, 57, 199):
        assert h.ravel()[i] == w.props("H", "T", float(T.ravel()[i]), "P", 101325.0)
    ref = np.array([CP.PropsSI("H", "T", t, "P", 101325.0, "Water") for t in T.ravel()]).reshape(T.shape)
    assert np.max(np.abs(h - ref) / np.abs(ref).max()) < 1e-11
    Tback, rho = w.props(["T", "D"], "P", 101325.0, "H", h)
    assert np.max(np.abs(Tback - T)) < 1e-9
    # out-of-domain entries become NaN in arrays and raise for scalars
    bad = w.props("H", "T", np.array([300.0, -5.0]), "P", 101325.0)
    assert np.isfinite(bad[0]) and np.isnan(bad[1])
    with pytest.raises(ValueError):
        w.props("H", "T", -5.0, "P", 101325.0)
    with pytest.raises(ValueError):
        w.props("H", "T", 300.0, "H", 1e5)   # unsupported pair
    assert tk.PropsSI("H", "T", 300.0, "P", 101325.0, "HEOS::Water") == w.props("H", "T", 300.0, "P", 101325.0)


def test_pseudo_pure_single_phase():
    air = tk.fluid("Air")
    assert air.pseudo_pure
    for T, p in [(300.0, 101325.0), (500.0, 5e6), (150.0, 1e6), (90.0, 2e4)]:
        for k in ("Dmolar", "Hmolar", "Smolar", "Cpmolar", "A"):
            assert rel(air.props(k, "T", T, "P", p), CP.PropsSI(k, "T", T, "P", p, "Air"), 1.0) < 1e-9, (T, p, k)
        h = CP.PropsSI("Hmolar", "T", T, "P", p, "Air")
        assert rel(air.props("T", "P", p, "Hmolar", h), T, 0) < 1e-10
    with pytest.raises(ValueError):
        air.saturation_T(100.0)
