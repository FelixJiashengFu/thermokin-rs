"""Validate thermokin_rs.chempy against ChemPy (and SciPy for integration).

* Mass-action right-hand side and Jacobian vs the SymPy-generated callbacks
  ChemPy hands to pyodesys (exact up to rounding).
* Stiff integration vs ChemPy/pyodesys (LSODA) and SciPy Radau, all run at
  tight tolerances, compared with an absolute+relative tolerance.
* Equilibrium speciation vs ``EqSystem.root`` (NumSysLog), plus residuals of
  both the mass-action laws and the conservation laws.
"""
import numpy as np
import pytest
from chempy import ReactionSystem, Substance
from chempy.kinetics.ode import get_odesys
from chempy.equilibria import EqSystem
from scipy.integrate import solve_ivp
import thermokin_rs.chempy as tkc

FENTON = """
2 H2O2 -> 2 H2O + O2; 1e-3
H2O2 + Fe+2 -> Fe+3 + OH- + OH; 76
H2O2 + OH -> HO2 + H2O; 2.7e7
Fe+3 + HO2 -> Fe+2 + O2 + H+; 1.2e6
Fe+2 + OH -> Fe+3 + OH-; 3.2e8
OH + OH -> H2O2; 5.5e9
"""

ROBERTSON = """
A -> B; 0.04
B + C -> A + C; 1e4
2 B -> B + C; 3e7
"""


@pytest.fixture(scope="module")
def fenton():
    rsys = ReactionSystem.from_string(FENTON)
    c0 = {k: 0.0 for k in rsys.substances}
    c0.update({"H2O2": 1e-2, "Fe+2": 1e-4, "H2O": 55.4, "H+": 1e-3})
    return rsys, c0


@pytest.mark.parametrize("text", [FENTON, ROBERTSON])
def test_rhs_and_jacobian_match_chempy(text, rng):
    rsys = ReactionSystem.from_string(text, checks=(), substance_factory=Substance)
    odesys, _ = get_odesys(rsys)
    ma = tkc.from_chempy(rsys)
    for _ in range(50):
        c = 10 ** rng.uniform(-8, 0, len(rsys.substances))
        f_ref = np.asarray(odesys.f_cb(0.0, c, []), float)
        j_ref = np.asarray(odesys.j_cb(0.0, c, []), float)
        scale = np.abs(f_ref).max()
        assert np.max(np.abs(ma.rhs(c) - f_ref)) <= 1e-14 * scale
        assert np.max(np.abs(ma.jac(c) - j_ref)) <= 1e-14 * np.abs(j_ref).max()
        # also against ReactionSystem.rates (per-substance dict)
        rd = rsys.rates(dict(zip(rsys.substances, c)))
        f2 = np.array([rd.get(k, 0.0) for k in rsys.substances])
        assert np.max(np.abs(ma.rhs(c) - f2)) <= 1e-13 * scale


def close_ode(a, b, rtol, atol):
    return np.all(np.abs(a - b) <= rtol * np.abs(b) + atol)


def test_integration_matches_chempy_and_scipy(fenton):
    rsys, c0d = fenton
    odesys, _ = get_odesys(rsys)
    ma = tkc.from_chempy(rsys)
    c0 = rsys.as_per_substance_array(c0d)
    t = np.concatenate([[0.0], np.logspace(-6, 3, 40)])
    _, c = ma.integrate(t, c0, rtol=1e-12, atol=1e-18)
    ref = odesys.integrate(t, c0d, integrator="scipy", atol=1e-18, rtol=1e-12).yout
    radau = solve_ivp(lambda tt, y: odesys.f_cb(tt, y, []), (0, t[-1]), c0, method="Radau", t_eval=t,
                      rtol=1e-13, atol=1e-20, jac=lambda tt, y: odesys.j_cb(tt, y, [])).y.T
    assert close_ode(c, ref, 1e-7, 1e-17)
    assert close_ode(c, radau, 1e-7, 1e-17)
    # mass balance of iron is conserved by construction
    fe = [list(rsys.substances).index(s) for s in ("Fe+2", "Fe+3")]
    assert np.allclose(c[:, fe].sum(axis=1), 1e-4, rtol=1e-12)


def test_robertson_stiff_long_time():
    rsys = ReactionSystem.from_string(ROBERTSON, checks=(), substance_factory=Substance)
    ma = tkc.from_chempy(rsys)
    t = np.concatenate([[0.0], np.logspace(-5, 10, 31)])
    c0 = rsys.as_per_substance_array({"A": 1.0, "B": 0.0, "C": 0.0})
    _, c = ma.integrate(t, c0, rtol=1e-10, atol=1e-16)
    odesys, _ = get_odesys(rsys)
    ref = solve_ivp(lambda tt, y: odesys.f_cb(tt, y, []), (0, t[-1]), c0, method="Radau", t_eval=t,
                    rtol=1e-12, atol=1e-18, jac=lambda tt, y: odesys.j_cb(tt, y, [])).y.T
    assert close_ode(c, ref, 1e-6, 1e-15)
    assert np.allclose(c.sum(axis=1), 1.0, rtol=1e-9)


def test_integrate_batch_matches_single(fenton, rng):
    rsys, c0d = fenton
    ma = tkc.from_chempy(rsys)
    c0 = rsys.as_per_substance_array(c0d)
    t = np.concatenate([[0.0], np.logspace(-6, 2, 10)])
    ks = np.array([[tkc.rate_constant(r) for r in rsys.rxns]] * 8) * rng.uniform(0.5, 2.0, (8, len(rsys.rxns)))
    batch = ma.integrate_batch(t, c0, ks, rtol=1e-10, atol=1e-16)
    for i in (0, 3, 7):
        _, ci = ma.integrate(t, c0, k=list(ks[i]), rtol=1e-10, atol=1e-16)
        assert np.array_equal(batch[i], ci)


CARBONATE = """HCO3- = H+ + CO3-2; 10**-10.3
H2CO3 = H+ + HCO3-; 10**-6.3
H2O = H+ + OH-; 10**-14/55.4
"""

PHOSPHATE = """H3PO4 = H+ + H2PO4-; 10**-2.148
H2PO4- = H+ + HPO4-2; 10**-7.198
HPO4-2 = H+ + PO4-3; 10**-12.375
H2O = H+ + OH-; 10**-14/55.4
NH4+ = H+ + NH3; 10**-9.25
"""


@pytest.mark.parametrize("text,base", [
    (CARBONATE, {"H2O": 55.4, "H+": 1e-7, "OH-": 1e-7, "CO3-2": 0, "HCO3-": 1e-3, "H2CO3": 0}),
    (PHOSPHATE, {"H2O": 55.4, "H+": 1e-7, "OH-": 1e-7, "H3PO4": 1e-3, "H2PO4-": 0, "HPO4-2": 0, "PO4-3": 0, "NH4+": 2e-3, "NH3": 0}),
])
def test_equilibrium_matches_chempy(text, base, rng):
    eqsys = EqSystem.from_string(text)
    eq = tkc.from_chempy(eqsys)
    nu = np.asarray(eqsys.stoichs(), float)
    lnK = np.log(np.asarray(eqsys.eq_constants(), float))
    A = np.asarray(eqsys.composition_balance_vectors()[0], float)
    keys = list(eqsys.substances)
    for trial in range(12):
        c0 = dict(base)
        # vary the acid / base loading over several decades
        for k in c0:
            if k not in ("H2O",) and c0[k] > 0:
                c0[k] = c0[k] * 10 ** rng.uniform(-2, 1)
        if "OH-" in c0:
            c0["OH-"] = 10 ** rng.uniform(-7, -2)
        x_ref, _, sane = eqsys.root(c0)
        assert sane
        c0a = eqsys.as_per_substance_array(c0)
        x, info = eq.root(c0a)
        assert info["success"]
        # ChemPy's own conservation residual is up to ~1e-11 relative (ours ~1e-15)
        assert np.max(np.abs(x / x_ref - 1)) < 1e-9, (trial, dict(zip(keys, x)), dict(zip(keys, x_ref)))
        # mass-action residual and conservation residual (relative to each law's scale)
        assert np.max(np.abs(nu @ np.log(x) - lnK)) < 1e-12
        scale = np.abs(A) @ c0a
        assert np.max(np.abs(A @ x - A @ c0a) / np.where(scale > 0, scale, 1.0)) < 1e-13


def test_equilibrium_batch_titration():
    eqsys = EqSystem.from_string(CARBONATE)
    eq = tkc.from_chempy(eqsys)
    keys = list(eqsys.substances)
    rows = []
    for oh in np.geomspace(1e-7, 2e-3, 40):
        c0 = {"H2O": 55.4, "H+": 1e-7, "OH-": oh, "CO3-2": 0, "HCO3-": 1e-3, "H2CO3": 0}
        rows.append(eqsys.as_per_substance_array(c0))
    rows = np.array(rows)
    out = eq.root_batch(rows)
    for i in (0, 13, 39):
        assert np.array_equal(out[i], eq.root(rows[i])[0])
    pH = -np.log10(out[:, keys.index("H+")])
    assert np.all(np.diff(pH) > 0)  # adding base raises pH monotonically


def test_absent_element_species_are_exactly_zero():
    eqsys = EqSystem.from_string(CARBONATE)
    eq = tkc.from_chempy(eqsys)
    keys = list(eqsys.substances)
    c0 = eqsys.as_per_substance_array({"H2O": 55.4, "H+": 1e-7, "OH-": 1e-7, "CO3-2": 0, "HCO3-": 0, "H2CO3": 0})
    x, info = eq.root(c0)
    for s in ("CO3-2", "HCO3-", "H2CO3"):
        assert x[keys.index(s)] == 0.0
    assert abs(x[keys.index("H+")] / 1e-7 - 1) < 1e-6
