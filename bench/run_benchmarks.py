"""Benchmark thermokin-rs against the upstream libraries.

    python bench/run_benchmarks.py            # 3 rounds of 1-thread and all-thread passes, writes bench/RESULTS.md
    python bench/run_benchmarks.py --rounds 5 # more rounds on a noisy machine
    python bench/run_benchmarks.py --one out.json   # one pass in this process (used internally)

Every case does the same work both ways: the upstream call as users write it
(a Python loop over states, or the library's own vectorised entry point where
it has one) against one thermokin-rs call on arrays. Rust times are reported
with RAYON_NUM_THREADS=1 and with all cores, from separate processes because
rayon fixes its pool size at start-up. Times are best-of-N wall clock; the
passes are repeated in interleaved rounds and each entry keeps its minimum
over the rounds, so a burst of load from elsewhere on a shared machine does
not land on one side of a comparison only.
"""
import json
import os
import platform
import subprocess
import sys
import time
import warnings

import numpy as np

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))


def best(fn, reps):
    t = np.inf
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        t = min(t, time.perf_counter() - t0)
    return t


CASES = []


def case(lib, label, n_label):
    def deco(f):
        CASES.append((lib, label, n_label, f))
        return f
    return deco


rng = np.random.default_rng(7)


# ------------------------------------------------------------------ chemicals
@case("chemicals", "Lee–Kesler vapour pressure", "100k states")
def _():
    import chemicals
    import thermokin_rs.chemicals as rc
    n = 100_000
    T, Tc, Pc, w = rng.uniform(200, 500, n), rng.uniform(500, 700, n), rng.uniform(2e6, 6e6, n), rng.uniform(0.0, 0.5, n)
    up = lambda: [chemicals.Lee_Kesler(T[i], Tc[i], Pc[i], w[i]) for i in range(n)]
    return up, lambda: rc.Lee_Kesler(T, Tc, Pc, w), n, None


@case("chemicals", "COSTALD liquid volume", "100k states")
def _():
    import chemicals
    import thermokin_rs.chemicals as rc
    n = 100_000
    T, Tc, Vc, w = rng.uniform(200, 450, n), rng.uniform(500, 700, n), rng.uniform(2e-4, 5e-4, n), rng.uniform(0.0, 0.5, n)
    up = lambda: [chemicals.COSTALD(T[i], Tc[i], Vc[i], w[i]) for i in range(n)]
    return up, lambda: rc.COSTALD(T, Tc, Vc, w), n, None


# --------------------------------------------------------------------- fluids
@case("fluids", "Colebrook friction factor", "100k states")
def _():
    import fluids
    import thermokin_rs.fluids as rf
    n = 100_000
    Re, eD = 10 ** rng.uniform(3.5, 8, n), 10 ** rng.uniform(-6, -2, n)
    up = lambda: [fluids.Colebrook(Re[i], eD[i]) for i in range(n)]
    numba_fn = None
    try:
        import numba
        import fluids.numba as fnb
        cb = fnb.Colebrook

        @numba.njit(cache=False)
        def loop(Re, eD, out):
            for i in range(Re.shape[0]):
                out[i] = cb(Re[i], eD[i])
            return out
        loop(Re[:4], eD[:4], np.empty(4))
        numba_fn = lambda: loop(Re, eD, np.empty(n))
    except Exception:
        pass
    return up, lambda: rf.Colebrook(Re, eD), n, numba_fn


# ------------------------------------------------------------------------- ht
@case("ht", "Gnielinski Nusselt number", "100k states")
def _():
    import ht
    import thermokin_rs.ht as rh
    n = 100_000
    Re, Pr, fd = 10 ** rng.uniform(3.5, 6, n), rng.uniform(0.7, 50, n), rng.uniform(0.01, 0.05, n)
    up = lambda: [ht.conv_internal.turbulent_Gnielinski(Re[i], Pr[i], fd[i]) for i in range(n)]
    return up, lambda: rh.turbulent_Gnielinski(Re, Pr, fd), n, None


# ---------------------------------------------------------------------- thermo
@case("thermo", "PR flash, 8-component natural gas", "200 (T, P) states")
def _():
    from thermo import ChemicalConstantsPackage, PRMIX, CEOSGas, CEOSLiquid, FlashVL
    import thermokin_rs.thermo as tkt
    ids = ['methane', 'ethane', 'propane', 'n-butane', 'n-pentane', 'n-hexane', 'nitrogen', 'carbon dioxide']
    zs = [0.5, 0.1, 0.1, 0.08, 0.07, 0.05, 0.05, 0.05]
    c, p = ChemicalConstantsPackage.from_IDs(ids)
    kw = dict(Tcs=c.Tcs, Pcs=c.Pcs, omegas=c.omegas)
    fl = FlashVL(c, p, liquid=CEOSLiquid(PRMIX, eos_kwargs=kw, HeatCapacityGases=p.HeatCapacityGases),
                 gas=CEOSGas(PRMIX, eos_kwargs=kw, HeatCapacityGases=p.HeatCapacityGases))
    n = 200
    Ts, Ps = rng.uniform(180, 320, n), 10 ** rng.uniform(5.5, 6.9, n)
    fast = tkt.CubicMix("PR", c.Tcs, c.Pcs, c.omegas)
    up = lambda: [fl.flash(T=Ts[i], P=Ps[i], zs=zs) for i in range(n)]
    return up, lambda: fast.flash_TP_batch(Ts, Ps, np.tile(zs, (n, 1))), n, None


@case("thermo", "Dortmund UNIFAC γ, 3 components", "5k compositions")
def _():
    from thermo import UNIFAC
    import thermo.unifac as tu
    import thermokin_rs.thermo as tkt
    groups = [{1: 1, 2: 1, 14: 1}, {16: 1}, {1: 1, 18: 1}]
    ref = UNIFAC.from_subgroups(T=330.0, xs=[1 / 3] * 3, chemgroups=groups, subgroups=tu.DOUFSG,
                                interaction_data=tu.DOUFIP2016, version=1)
    fast = tkt.from_thermo(ref)
    n = 5000
    xs = rng.dirichlet([1, 1, 1], n)
    Ts = rng.uniform(300, 380, n)
    up = lambda: [ref.to_T_xs(Ts[i], list(xs[i])).gammas() for i in range(n)]
    return up, lambda: fast.gammas(Ts, xs), n, None


# ---------------------------------------------------------------------- ChemPy
@case("ChemPy", "carbonate speciation (EqSystem.root)", "40 titration points")
def _():
    from chempy.equilibria import EqSystem
    import thermokin_rs.chempy as tkc
    eqsys = EqSystem.from_string("HCO3- = H+ + CO3-2; 10**-10.3\nH2CO3 = H+ + HCO3-; 10**-6.3\nH2O = H+ + OH-; 10**-14/55.4\n")
    eq = tkc.from_chempy(eqsys)
    c0s = [{"H2O": 55.4, "H+": 1e-7, "OH-": oh, "CO3-2": 0, "HCO3-": 1e-3, "H2CO3": 0} for oh in np.geomspace(1e-7, 2e-3, 40)]
    rows = np.array([eqsys.as_per_substance_array(c) for c in c0s])
    return (lambda: [eqsys.root(c) for c in c0s]), (lambda: eq.root_batch(rows)), 40, None


@case("ChemPy", "Fenton kinetics, stiff ODE to t = 1000 s", "8 rate-constant sets")
def _():
    from chempy import ReactionSystem
    from chempy.kinetics.ode import get_odesys
    import thermokin_rs.chempy as tkc
    text = """2 H2O2 -> 2 H2O + O2; 1e-3
H2O2 + Fe+2 -> Fe+3 + OH- + OH; 76
H2O2 + OH -> HO2 + H2O; 2.7e7
Fe+3 + HO2 -> Fe+2 + O2 + H+; 1.2e6
Fe+2 + OH -> Fe+3 + OH-; 3.2e8
OH + OH -> H2O2; 5.5e9"""
    rsys = ReactionSystem.from_string(text)
    odesys, _ = get_odesys(rsys)
    c0 = {k: 0.0 for k in rsys.substances}
    c0.update({"H2O2": 1e-2, "Fe+2": 1e-4, "H2O": 55.4, "H+": 1e-3})
    ma = tkc.from_chempy(rsys)
    t = np.concatenate([[0.0], np.logspace(-6, 3, 40)])
    ks = np.array([[tkc.rate_constant(r) for r in rsys.rxns]] * 8) * rng.uniform(0.5, 2, (8, len(rsys.rxns)))
    names = [r.param for r in rsys.rxns]
    c0a = rsys.as_per_substance_array(c0)

    def up():
        for k in ks:
            for r, kk in zip(rsys.rxns, k):
                r.param = float(kk)
            od, _ = get_odesys(rsys)
            od.integrate(t, c0, integrator="scipy", atol=1e-16, rtol=1e-10)
        for r, kk in zip(rsys.rxns, names):
            r.param = kk
    return up, (lambda: ma.integrate_batch(t, c0a, ks, rtol=1e-10, atol=1e-16)), 8, None


# ---------------------------------------------------------------------- pyEQL
@case("pyEQL", "Pitzer activity coefficient", "2k solutions")
def _():
    from pyEQL import ureg
    import pyEQL.activity_correction as ac
    import thermokin_rs.pyeql as rp
    n = 2000
    I, m = 10 ** rng.uniform(-3, 0.5, n), 10 ** rng.uniform(-3, 0.3, n)
    T = rng.uniform(280, 350, n)
    args = (2.0, 0.0, 0.0765, 0.2664, 0.0, 0.00127, 1.0, -1.0, 1.0, 1.0)
    up = lambda: [ac.get_activity_coefficient_pitzer(ureg.Quantity(I[i], "mol/kg"), ureg.Quantity(m[i], "mol/kg"), *args[:6],
                                                     1, -1, 1, 1, temperature=f"{T[i]} K") for i in range(n)]
    return up, (lambda: rp.get_activity_coefficient_pitzer(I, m, *args, T)), n, None


# --------------------------------------------------------------------- Cantera
@case("Cantera", "GRI-Mech 3.0 net production rates", "2k (T, P, Y) states")
def _():
    import cantera as ct
    import thermokin_rs.cantera as tkct
    gas = ct.Solution("gri30.yaml")
    mech = tkct.from_cantera(gas)
    n = 2000
    T, P = rng.uniform(800, 2500, n), 10 ** rng.uniform(4, 6.5, n)
    Y = rng.dirichlet(np.ones(gas.n_species) * 0.3, n)

    def up():
        out = np.empty((n, gas.n_species))
        for i in range(n):
            gas.TPY = T[i], P[i], Y[i]
            out[i] = gas.net_production_rates
        return out
    return up, (lambda: mech.net_production_rates(T, P, Y)), n, None


@case("Cantera", "H₂/O₂ ignition, const-P reactor to 1 ms", "8 initial temperatures")
def _():
    import cantera as ct
    import thermokin_rs.cantera as tkct
    gas = ct.Solution("h2o2.yaml")
    gas.TPX = 1100.0, ct.one_atm, "H2:2, O2:1, AR:4"
    Y0 = gas.Y.copy()
    mech = tkct.from_cantera(gas)
    t = np.linspace(0, 1e-3, 101)
    T0s = np.linspace(1000, 1350, 8)

    def up():
        for T0 in T0s:
            gas.TPY = T0, ct.one_atm, Y0
            r = ct.IdealGasConstPressureReactor(gas, clone=False)
            net = ct.ReactorNet([r])
            net.rtol, net.atol = 1e-9, 1e-15
            for ti in t[1:]:
                net.advance(ti)
    return up, (lambda: mech.reactor_const_p_batch(T0s, ct.one_atm, Y0, t, rtol=1e-9, atol=1e-15)), 8, None


# --------------------------------------------------------------------- CoolProp
def _coolprop_setup():
    import CoolProp
    import thermokin_rs.coolprop as tk
    return CoolProp, tk


@case("CoolProp", "Water h(T, p), single phase", "5k states")
def _():
    CoolProp, tk = _coolprop_setup()
    w = tk.fluid("Water")
    AS = CoolProp.AbstractState("HEOS", "Water")
    n = 5000
    T, p = rng.uniform(300, 900, n), 10 ** rng.uniform(5, 7.3, n)
    T = np.where(np.abs(np.array([w.props("T", "P", pp, "Q", 0) if pp < 2.2e7 else 0 for pp in p]) - T) < 0.5, T + 1.0, T)

    def up():
        for i in range(n):
            AS.update(CoolProp.PT_INPUTS, p[i], T[i])
            AS.hmolar()
    return up, (lambda: w.props("Hmolar", "T", T, "P", p)), n, None


@case("CoolProp", "Water T(p, h) flash, liquid/vapour/two-phase", "5k states")
def _():
    CoolProp, tk = _coolprop_setup()
    w = tk.fluid("Water")
    AS = CoolProp.AbstractState("HEOS", "Water")
    n = 5000
    p = 10 ** rng.uniform(5, 7.3, n)
    h = rng.uniform(5e3, 6e4, n)

    def up():
        for i in range(n):
            try:
                AS.update(CoolProp.HmolarP_INPUTS, h[i], p[i])
                AS.T()
            except ValueError:
                pass
    return up, (lambda: w.props("T", "P", p, "Hmolar", h)), n, None


@case("CoolProp", "R134a saturation p(T)", "5k temperatures")
def _():
    CoolProp, tk = _coolprop_setup()
    f = tk.fluid("R134a")
    AS = CoolProp.AbstractState("HEOS", "R134a")
    n = 5000
    T = rng.uniform(180, 370, n)

    def up():
        for i in range(n):
            AS.update(CoolProp.QT_INPUTS, 0.0, T[i])
            AS.p()
    return up, (lambda: f.props("P", "T", T, "Q", 0.0)), n, None


# --------------------------------------------------------------------- pycalphad
@case("pycalphad", "Al–Zn equilibria (liquid, fcc, hcp)", "12 T × 45 x grid")
def _():
    from pycalphad import Database, equilibrium, variables as v
    import pycalphad.tests.databases as dbs
    import thermokin_rs.calphad as tkc
    db = Database(os.path.join(os.path.dirname(dbs.__file__), "alzn_mey.tdb"))
    comps, phases = ["AL", "ZN", "VA"], ["LIQUID", "FCC_A1", "HCP_A3"]
    s = tkc.from_pycalphad(db, comps, phases)
    Ts, xs = np.linspace(400, 950, 12), np.linspace(0.01, 0.99, 45)
    up = lambda: equilibrium(db, comps, phases, {v.X("ZN"): xs, v.T: Ts, v.P: 101325, v.N: 1})
    return up, (lambda: s.equilibrium_grid(Ts, xs)), Ts.size * xs.size, None


def run_one(path):
    out = {"threads": os.environ.get("RAYON_NUM_THREADS", str(os.cpu_count())), "cases": []}
    for lib, label, nlab, setup in CASES:
        try:
            up, rust, n, numba_fn = setup()
            rust()  # warm-up
            t_rust = best(rust, 5)
            t_up = best(up, 1 if t_rust * 1e3 > 1 else 2) if os.environ.get("RAYON_NUM_THREADS") == "1" else None
            t_nb = best(numba_fn, 3) if numba_fn and os.environ.get("RAYON_NUM_THREADS") == "1" else None
            out["cases"].append(dict(lib=lib, label=label, n=n, n_label=nlab, rust=t_rust, upstream=t_up, numba=t_nb))
            print(f"{lib:10s} {label:50s} rust {t_rust * 1e3:9.3f} ms" + (f"  upstream {t_up * 1e3:10.1f} ms" if t_up else ""), flush=True)
        except Exception as e:  # report, keep going
            out["cases"].append(dict(lib=lib, label=label, error=f"{type(e).__name__}: {e}"))
            print(f"{lib:10s} {label:50s} ERROR {e}", flush=True)
    with open(path, "w") as fh:
        json.dump(out, fh, indent=1)


def fmt_t(s):
    if s >= 1.0:
        return f"{s:.3g} s"
    return f"{s * 1e3:.3g} ms" if s >= 1e-3 else f"{s * 1e6:.3g} µs"


def fmt_x(x):
    return f"{x:,.0f}×" if x >= 100 else f"{x:.3g}×"


def merge(runs):
    """Per-case minimum of each timing over several passes."""
    out = dict(runs[0], rounds=len(runs), cases=[])
    for cs in zip(*(r["cases"] for r in runs)):
        ok = [c for c in cs if "error" not in c]
        if len(ok) < len(cs):
            out["cases"].append(next(c for c in cs if "error" in c))
            continue
        m = dict(ok[0])
        for k in ("rust", "upstream", "numba"):
            vals = [c[k] for c in ok if c.get(k) is not None]
            m[k] = min(vals) if vals else None
        out["cases"].append(m)
    return out


def main(rounds):
    p1, pn = os.path.join(HERE, "results_1thread.json"), os.path.join(HERE, "results_nthread.json")
    env1 = dict(os.environ, RAYON_NUM_THREADS="1")
    envn = {k: v for k, v in os.environ.items() if k != "RAYON_NUM_THREADS"}
    runs1, runsn = [], []
    for r in range(rounds):
        print(f"--- round {r + 1}/{rounds}", flush=True)
        subprocess.run([sys.executable, __file__, "--one", p1], env=env1, check=True)
        subprocess.run([sys.executable, __file__, "--one", pn], env=envn, check=True)
        runs1.append(json.load(open(p1)))
        runsn.append(json.load(open(pn)))
    r1, rn = merge(runs1), merge(runsn)
    for path, r in ((p1, r1), (pn, rn)):
        with open(path, "w") as fh:
            json.dump(r, fh, indent=1)
    import importlib.metadata as md

    def ver(name):
        try:
            return md.version(name)
        except Exception:
            return "?"
    lines = ["# Benchmark results", "",
             f"Machine: {platform.processor() or platform.machine()}, {os.cpu_count()} logical cores, Python {platform.python_version()}, {platform.system()}.",
             "Upstream versions: " + ", ".join(f"{n} {ver(n)}" for n in ["chemicals", "fluids", "ht", "thermo", "chempy", "pyEQL", "cantera", "CoolProp", "pycalphad", "numba"]) + ".",
             "", "Each row is the same work done both ways. *Upstream* is the original library called the way its docs show "
             "(a Python loop over states unless the library has its own array entry point). *Rust ×1* pins rayon to one thread, "
             "*Rust ×N* uses every core. Speed-ups are against the upstream time. "
             f"Each entry is the minimum over {rounds} interleaved rounds.", "",
             "| Library | Case | Size | Upstream | numba | Rust ×1 | Rust ×N | Speed-up ×1 | Speed-up ×N |",
             "|---|---|---|---:|---:|---:|---:|---:|---:|"]
    for a, b in zip(r1["cases"], rn["cases"]):
        if "error" in a or "error" in b:
            lines.append(f"| {a['lib']} | {a['label']} | | error: {a.get('error') or b.get('error')} | | | | | |")
            continue
        nb = fmt_t(a["numba"]) if a.get("numba") else "—"
        lines.append(f"| {a['lib']} | {a['label']} | {a['n_label']} | {fmt_t(a['upstream'])} | {nb} | {fmt_t(a['rust'])} | {fmt_t(b['rust'])} | "
                     f"{fmt_x(a['upstream'] / a['rust'])} | {fmt_x(a['upstream'] / b['rust'])} |")
    with open(os.path.join(HERE, "RESULTS.md"), "w") as fh:
        fh.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[1] == "--one":
        run_one(sys.argv[2])
    else:
        main(int(sys.argv[sys.argv.index("--rounds") + 1]) if "--rounds" in sys.argv else 3)
