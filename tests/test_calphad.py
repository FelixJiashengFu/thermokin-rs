"""Validate thermokin_rs.calphad against pycalphad 0.12.

Two binary databases bundled with pycalphad's test suite: Al-Zn (Mey; liquid,
fcc with a miscibility gap, hcp) and Cu-Mg (liquid, fcc, hcp, and the
stoichiometric CuMg2; the two-sublattice Laves phase Cu2Mg is outside the
supported models). Checked: phase Gibbs energies against
``pycalphad.calculate``, and stable phases, phase compositions, phase
amounts and chemical potentials against ``pycalphad.equilibrium`` on a grid.
"""
import os
import numpy as np
import pytest
from pycalphad import Database, calculate, equilibrium, variables as v
import pycalphad.tests.databases as dbs
import thermokin_rs.calphad as tkc

BASE = os.path.dirname(dbs.__file__)
CASES = {
    "AlZn": ("alzn_mey.tdb", ["AL", "ZN", "VA"], ["LIQUID", "FCC_A1", "HCP_A3"], np.arange(400.0, 951.0, 50.0)),
    "CuMg": ("cumg.tdb", ["CU", "MG", "VA"], ["LIQUID", "FCC_A1", "HCP_A3", "CUMG2"], np.arange(500.0, 1401.0, 100.0)),
}


@pytest.fixture(scope="module", params=list(CASES))
def case(request):
    fn, comps, phases, Ts = CASES[request.param]
    db = Database(os.path.join(BASE, fn))
    return db, comps, phases, Ts, tkc.from_pycalphad(db, comps, phases)


def test_phase_gibbs_energies_match_calculate(case):
    db, comps, phases, _, sysm = case
    for ph in phases:
        for T in (350.0, 700.0, 1100.0, 1600.0):
            r = calculate(db, comps, ph, T=T, P=101325, N=1, pdens=60)
            Y = r.Y.values[0, 0, 0]
            gm = r.GM.values[0, 0, 0]
            mix = [i for i, c in enumerate(db.phases[ph].constituents) if len(c) > 1]
            if mix:
                # site fraction of the second element on the mixing sublattice
                cons = [sorted(s.name for s in c) for c in db.phases[ph].constituents]
                col = sum(len(c) for c in cons[:mix[0]]) + 1
                x, g = sysm.gm(ph, T, Y[:, col])
            else:
                x, g = sysm.gm(ph, T, np.zeros(1))
                gm = gm[:1]
            assert np.max(np.abs(g - gm) / np.abs(gm)) < 1e-13, (ph, T)


def test_equilibrium_grid_matches_pycalphad(case):
    db, comps, phases, Ts, sysm = case
    xs = np.linspace(0.005, 0.995, 34)
    eq = equilibrium(db, comps, phases, {v.X(sysm.components[1]): xs, v.T: Ts, v.P: 101325, v.N: 1})
    g = sysm.equilibrium_grid(Ts, xs)
    names = sysm.phase_names
    for i, T in enumerate(Ts):
        for j, x in enumerate(xs):
            ref = sorted((p, eq.X.values[0, 0, i, j, k, 1], eq.NP.values[0, 0, i, j, k])
                         for k, p in enumerate(eq.Phase.values[0, 0, i, j]) if p)
            got = sorted((names[kk], g["X"][i, j, k], g["NP"][i, j, k]) for k, kk in enumerate(g["phase"][i, j]) if kk >= 0)
            assert [r[0] for r in ref] == [r[0] for r in got], (T, x, ref, got)
            ref.sort(key=lambda r: r[1])
            got.sort(key=lambda r: r[1])
            for a, b in zip(ref, got):
                assert abs(a[1] - b[1]) < 1e-8 and abs(a[2] - b[2]) < 1e-7, (T, x, ref, got)
            if not (len(got) == 1 and got[0][0] == "CUMG2"):  # μ is not unique for a lone stoichiometric phase
                assert np.max(np.abs(eq.MU.values[0, 0, i, j] - g["MU"][i, j])) < 1e-6, (T, x)
            assert abs(eq.GM.values[0, 0, i, j] - g["GM"][i, j]) < 1e-3


def test_miscibility_gap_and_tielines():
    fn, comps, phases, _ = CASES["AlZn"]
    db = Database(os.path.join(BASE, fn))
    sysm = tkc.from_pycalphad(db, comps, phases)
    lines = sysm.tielines([600.0])[0]
    gap = [l for l in lines if l[0] == l[2] == "FCC_A1"]
    assert len(gap) == 1
    _, x1, _, x2 = gap[0]
    eq = equilibrium(db, comps, phases, {v.X("ZN"): 0.5 * (x1 + x2), v.T: 600.0, v.P: 101325, v.N: 1})
    X = sorted(eq.X.values[0, 0, 0, 0, :2, 1])
    assert abs(X[0] - x1) < 1e-8 and abs(X[1] - x2) < 1e-8
    # scalar equilibrium agrees with the grid call
    e = sysm.equilibrium(600.0, 0.5 * (x1 + x2))
    assert e["Phase"] == ["FCC_A1", "FCC_A1"] and abs(sum(e["NP"]) - 1) < 1e-15


def test_unsupported_models_are_rejected_or_skipped():
    db = Database(os.path.join(BASE, "cumg.tdb"))
    with pytest.raises(NotImplementedError):
        tkc.from_pycalphad(db, ["CU", "MG", "VA"], ["LIQUID", "CU2MG"])   # two mixing sublattices
    auto = tkc.from_pycalphad(db, ["CU", "MG", "VA"])
    assert "CU2MG" not in auto.phase_names and "CUMG2" in auto.phase_names
    mag = Database(os.path.join(BASE, "crfe_bcc_magnetic.tdb"))
    with pytest.raises(NotImplementedError):
        tkc.from_pycalphad(mag, ["CR", "FE", "VA"], ["BCC_A2"])          # Inden–Hillert–Jarl magnetism


def test_tdb_expression_conversion():
    import sympy
    T = sympy.Symbol("T")
    e = sympy.Piecewise((1.0 + 2.0 * T + 3.0 * T * sympy.log(T) + 4.0 / T, (T >= 298.15) & (T < 1000)),
                        (5.0 * T ** 2, (T >= 1000) & (T < 3000)), (0, True))
    pieces = tkc.tfunc_pieces(e)
    sysm = tkc.BinarySystem(("A", "B"), [dict(name="X", a=0.0, nA_fixed=1.0, nB_fixed=0.0, gA=pieces, gB=[], L=[])])
    for t in (300.0, 999.0, 1000.0, 2500.0, 3500.0, 200.0):
        ref = float(e.subs(T, t))
        assert abs(sysm.gm("X", t, [0.0])[1][0] - ref) <= 1e-12 * max(1.0, abs(ref))
