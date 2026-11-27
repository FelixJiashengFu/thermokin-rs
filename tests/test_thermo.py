"""Validate thermokin_rs.thermo against the installed `thermo` package (and,
for the cubic flash, against the independent Fortran code ThermoPack).

* Cubic EOS: volumes, ln φ, H_dep, S_dep and PIP of PRMIX / SRKMIX on random
  states and compositions (with non-zero kij), to rounding error.
* PT flash: a T–P grid for an 8-component natural gas, compared with
  ``thermo.FlashVL`` after tightening its successive-substitution tolerance
  from 1e-13 to 1e-26 (with the default tolerance thermo stops ~1e-8 away
  from the solution; see ``test_flash_default_tolerance_is_loose``).
* NRTL / Wilson / UNIQUAC / UNIFAC (6 versions): γ and Gᴱ for batches of
  random compositions and temperatures.
"""
import numpy as np
import pytest
import thermo
from thermo import (ChemicalConstantsPackage, PRMIX, SRKMIX, CEOSGas, CEOSLiquid, FlashVL,
                    NRTL, Wilson, UNIQUAC, UNIFAC)
import thermo.unifac as tu
from conftest import assert_close
import thermokin_rs.thermo as tkt

IDS = ['methane', 'ethane', 'propane', 'n-butane', 'n-pentane', 'n-hexane', 'nitrogen', 'carbon dioxide']
ZS = [0.5, 0.1, 0.1, 0.08, 0.07, 0.05, 0.05, 0.05]


@pytest.fixture(scope="module")
def gas_pkg():
    constants, properties = ChemicalConstantsPackage.from_IDs(IDS)
    return constants, properties


def random_kijs(rng, n, scale=0.05):
    k = rng.uniform(-scale, scale, (n, n))
    k = 0.5 * (k + k.T)
    np.fill_diagonal(k, 0.0)
    return k


# ----------------------------------------------------------------- cubic EOS
@pytest.mark.parametrize("cls", [PRMIX, SRKMIX])
def test_cubic_eos_states(cls, gas_pkg, rng):
    c, _ = gas_pkg
    n = len(IDS)
    kijs = random_kijs(rng, n)
    fast = tkt.CubicMix("PR" if cls is PRMIX else "SRK", c.Tcs, c.Pcs, c.omegas, kijs)
    compared = {"l": 0, "g": 0}
    for _ in range(300):
        zs = rng.dirichlet(np.ones(n))
        T = rng.uniform(120, 600)
        P = 10 ** rng.uniform(4, 7.5)
        ref = cls(Tcs=c.Tcs, Pcs=c.Pcs, omegas=c.omegas, kijs=kijs.tolist(), zs=zs.tolist(), T=T, P=P)
        st = fast.state(T, P, zs)
        for s in "lg":
            if not hasattr(ref, "V_" + s):
                continue
            # thermo labels a lone root "l" or "g"; ours reports it on both sides
            compared[s] += 1
            assert_close(st["V_" + s], getattr(ref, "V_" + s), rtol=1e-12, label=f"V_{s}")
            assert_close(st["lnphis_" + s], getattr(ref, "lnphis_" + s), rtol=1e-10, atol=1e-12, label=f"lnphis_{s}")
            assert_close(st["H_dep_" + s], getattr(ref, "H_dep_" + s), rtol=1e-10, atol=1e-8, label=f"H_dep_{s}")
            assert_close(st["S_dep_" + s], getattr(ref, "S_dep_" + s), rtol=1e-10, atol=1e-10, label=f"S_dep_{s}")
            assert_close(st["PIP_" + s], getattr(ref, "PIP_" + s), rtol=1e-9, label=f"PIP_{s}")
    assert compared["l"] > 50 and compared["g"] > 50


def test_cubic_pure_component_matches_thermo_pure_eos(rng):
    from thermo import PR, SRK
    Tc, Pc, w = 507.6, 3025000.0, 0.2975  # n-hexane
    for kind, cls in [("PR", PR), ("SRK", SRK)]:
        fast = tkt.CubicMix(kind, [Tc], [Pc], [w])
        for T, P in [(300.0, 1e5), (400.0, 2e5), (500.0, 3e6), (650.0, 5e6)]:
            ref = cls(Tc=Tc, Pc=Pc, omega=w, T=T, P=P)
            st = fast.state(T, P, [1.0])
            for s in "lg":
                if hasattr(ref, "V_" + s):
                    assert_close(st["V_" + s], getattr(ref, "V_" + s), rtol=1e-12)
                    assert_close(st["lnphis_" + s][0], np.log(getattr(ref, "phi_" + s)), rtol=1e-10, atol=1e-12)


# --------------------------------------------------------------- PT flash
def thermo_flasher(c, p, eos=PRMIX, kijs=None, tight=True):
    kw = dict(Tcs=c.Tcs, Pcs=c.Pcs, omegas=c.omegas)
    if kijs is not None:
        kw["kijs"] = kijs
    gas = CEOSGas(eos, eos_kwargs=kw, HeatCapacityGases=p.HeatCapacityGases)
    liq = CEOSLiquid(eos, eos_kwargs=kw, HeatCapacityGases=p.HeatCapacityGases)
    fl = FlashVL(c, p, liquid=liq, gas=gas)
    if tight:
        fl.PT_SS_TOL = 1e-26
    return fl


def gibbs_RT(fast, T, P, VF, xs, ys):
    """Total G/RT (vs ideal gas) of a flash result evaluated with our EOS."""
    def g(x, root):
        x = np.asarray(x)
        lp = fast.lnphis(T, P, x, root)
        m = x > 0
        return float(np.sum(x[m] * (np.log(x[m]) + lp[m])))
    if 0.0 < VF < 1.0:
        return VF * g(ys, "g") + (1 - VF) * g(xs, "l")
    return g(xs, "min")


def label(res):
    if res.phase_count == 2:
        return "VL"
    return "V" if res.gas is not None else "L"


def ref_split(res):
    """(VF, x, y) of a two-phase thermo result, taking the less dense phase as
    the vapour; near the critical point thermo may name both phases liquids."""
    phs = sorted(zip(res.betas, res.phases), key=lambda bp: bp[1].V())
    (b_l, ph_l), (b_g, ph_g) = phs[0], phs[-1]
    return b_g, ph_l.zs, ph_g.zs


@pytest.mark.parametrize("eos", [PRMIX, SRKMIX])
def test_flash_grid_vs_thermo(eos, gas_pkg):
    c, p = gas_pkg
    fl = thermo_flasher(c, p, eos)
    fast = tkt.CubicMix("PR" if eos is PRMIX else "SRK", c.Tcs, c.Pcs, c.omegas)
    Ts = np.linspace(140, 330, 20)
    Ps = np.geomspace(1e5, 1.2e7, 18)
    n_vl = n_same = 0
    disagreements = []
    for T in Ts:
        for P in Ps:
            T, P = float(T), float(P)
            ref = fl.flash(T=T, P=P, zs=ZS)
            r = fast.flash_TP(T, P, ZS)
            lr = label(ref)
            if lr == r["phase"]:
                n_same += 1
                if lr == "VL":
                    n_vl += 1
                    vf, x, y = ref_split(ref)
                    assert abs(r["VF"] - vf) < 1e-9, (T, P, r["VF"], vf)
                    assert_close(r["xs"], x, rtol=1e-8, atol=1e-12, label="xs")
                    assert_close(r["ys"], y, rtol=1e-8, atol=1e-12, label="ys")
                    # our own fugacity residual is ~1e-13 or better
                    lnf_l = np.log(r["xs"]) + fast.lnphis(T, P, r["xs"], "l")
                    lnf_g = np.log(r["ys"]) + fast.lnphis(T, P, r["ys"], "g")
                    assert np.max(np.abs(lnf_l - lnf_g)) < 1e-11
            else:
                # Different phase split: the answer with the lower Gibbs energy is right.
                g_ours = gibbs_RT(fast, T, P, r["VF"], r["xs"], r["ys"])
                if ref.phase_count == 2:
                    g_ref = gibbs_RT(fast, T, P, *ref_split(ref))
                else:
                    g_ref = gibbs_RT(fast, T, P, 0.0, ZS, ZS)
                disagreements.append((T, P, lr, r["phase"], g_ours - g_ref))
    # single-phase label disagreements with the same Gibbs energy are allowed
    # (supercritical fluid named "V" by one code and "L" by the other) but
    # never a split with a higher Gibbs energy than thermo's answer
    for T, P, lr, lo, dg in disagreements:
        assert dg <= 1e-10, (T, P, lr, lo, dg)
    assert n_vl > 80
    assert n_same >= 0.97 * len(Ts) * len(Ps), disagreements


def test_flash_default_tolerance_is_loose(gas_pkg):
    """Documents why the grid test tightens thermo's tolerance."""
    c, p = gas_pkg
    loose = thermo_flasher(c, p, tight=False).flash(T=250.0, P=3e6, zs=ZS).VF
    tight = thermo_flasher(c, p, tight=True).flash(T=250.0, P=3e6, zs=ZS).VF
    fast = tkt.CubicMix("PR", c.Tcs, c.Pcs, c.omegas).flash_TP(250.0, 3e6, ZS)["VF"]
    assert abs(fast - tight) < 1e-13
    assert 1e-9 < abs(loose - tight) < 1e-6


def test_flash_with_kijs_and_zero_component(gas_pkg, rng):
    c, p = gas_pkg
    n = len(IDS)
    kijs = random_kijs(rng, n, 0.08)
    fl = thermo_flasher(c, p, kijs=kijs.tolist())
    fast = tkt.CubicMix("PR", c.Tcs, c.Pcs, c.omegas, kijs)
    zs = np.array(ZS)
    zs[5] = 0.0  # no hexane
    zs /= zs.sum()
    for T, P in [(200.0, 2e6), (230.0, 4e6), (180.0, 5e5)]:
        ref = fl.flash(T=T, P=P, zs=zs.tolist())
        r = fast.flash_TP(T, P, zs)
        assert r["phase"] == label(ref)
        if r["phase"] == "VL":
            assert abs(r["VF"] - ref_split(ref)[0]) < 1e-9
            assert r["xs"][5] == 0.0 and r["ys"][5] == 0.0


def test_flash_batch_matches_scalar(gas_pkg, rng):
    c, _ = gas_pkg
    fast = tkt.CubicMix("PR", c.Tcs, c.Pcs, c.omegas)
    Ts = rng.uniform(150, 320, 300)
    Ps = 10 ** rng.uniform(5, 7, 300)
    b = fast.flash_TP_batch(Ts, Ps, ZS)
    codes = {"L": 0, "V": 1, "VL": 2}
    for i in range(0, 300, 7):
        r = fast.flash_TP(float(Ts[i]), float(Ps[i]), ZS)
        assert codes[r["phase"]] == b["phase"][i]
        assert r["VF"] == b["VF"][i]
        assert np.array_equal(r["xs"], b["xs"][i])
    zs_rows = rng.dirichlet(np.ones(len(IDS)), 300)
    b2 = fast.flash_TP_batch(250.0, 2e6, zs_rows)
    r = fast.flash_TP(250.0, 2e6, zs_rows[17])
    assert r["VF"] == b2["VF"][17]


def test_flash_vs_thermopack():
    """Independent cross-check against ThermoPack (SINTEF, Fortran), using
    ThermoPack's own critical constants and kij so both codes solve the
    identical PR model."""
    tp_cubic = pytest.importorskip("thermopack.cubic")
    names = 'C1,C2,C3,NC4,NC5,NC6,N2,CO2'
    tp = tp_cubic.cubic(names, 'PR')
    n = len(ZS)
    Tcs, Pcs, ws = [], [], []
    for i in range(1, n + 1):
        Tc, Vc, Pc = tp.get_critical_parameters(i)
        Tcs.append(Tc); Pcs.append(Pc); ws.append(tp.acentric_factor(i) if callable(getattr(tp, "acentric_factor", None)) else None)
    if any(w is None for w in ws):
        pytest.skip("acentric factors not exposed by this ThermoPack build")
    kij = np.array([[tp.get_kij(i + 1, j + 1) if i != j else 0.0 for j in range(n)] for i in range(n)])
    fast = tkt.CubicMix("PR", Tcs, Pcs, ws, kij)
    checked = 0
    for T in np.linspace(180, 290, 12):
        for P in np.geomspace(5e5, 6e6, 10):
            T, P = float(T), float(P)
            ref = tp.two_phase_tpflash(T, P, ZS)
            r = fast.flash_TP(T, P, ZS)
            if 0.0 < ref.betaV < 1.0 and r["phase"] == "VL":
                checked += 1
                assert abs(r["VF"] - ref.betaV) < 1e-7, (T, P, r["VF"], ref.betaV)
                assert_close(r["xs"], ref.x, rtol=1e-6, atol=1e-10)
                assert_close(r["ys"], ref.y, rtol=1e-6, atol=1e-10)
    assert checked > 40


# -------------------------------------------------------- activity models
def rows(rng, n, m):
    return rng.dirichlet(np.ones(n), m)


def compare_model(ref_model, fast, rng, Tlo, Thi, m=60, rtol=1e-12):
    n = ref_model.N
    xs = rows(rng, n, m)
    Ts = rng.uniform(Tlo, Thi, m)
    g = fast.gammas(Ts, xs)
    ge = fast.GE(Ts, xs)
    for i in range(m):
        r = ref_model.to_T_xs(T=float(Ts[i]), xs=xs[i].tolist())
        assert_close(g[i], r.gammas(), rtol=rtol, label=f"gammas row {i}")
        assert_close(ge[i], r.GE(), rtol=1e-10, atol=1e-9, label=f"GE row {i}")
    # scalar call path
    r = ref_model.to_T_xs(T=float(Ts[0]), xs=xs[0].tolist())
    assert_close(fast.gammas(float(Ts[0]), xs[0]), r.gammas(), rtol=rtol)


def test_nrtl(rng):
    n = 4
    mats = {k: rng.uniform(-1, 1, (n, n)) * s for k, s in
            dict(tau_as=1.0, tau_bs=300.0, tau_es=0.05, tau_fs=1e-4, tau_gs=1e3, tau_hs=1e-7).items()}
    for v in mats.values():
        np.fill_diagonal(v, 0.0)
    alpha_cs = rng.uniform(0.2, 0.47, (n, n)); alpha_cs = 0.5 * (alpha_cs + alpha_cs.T)
    alpha_ds = rng.uniform(-1e-4, 1e-4, (n, n))
    ref = NRTL(T=300.0, xs=[0.25] * 4, **{k: v.tolist() for k, v in mats.items()}, alpha_cs=alpha_cs.tolist(), alpha_ds=alpha_ds.tolist())
    compare_model(ref, tkt.from_thermo(ref), rng, 280, 400)


def test_wilson(rng):
    n = 5
    lam_as = rng.uniform(-1, 1, (n, n)); np.fill_diagonal(lam_as, 0)
    lam_bs = rng.uniform(-400, 200, (n, n)); np.fill_diagonal(lam_bs, 0)
    lam_cs = rng.uniform(-0.05, 0.05, (n, n)); np.fill_diagonal(lam_cs, 0)
    ref = Wilson(T=300.0, xs=[0.2] * 5, lambda_as=lam_as.tolist(), lambda_bs=lam_bs.tolist(), lambda_cs=lam_cs.tolist())
    compare_model(ref, tkt.from_thermo(ref), rng, 280, 400)


def test_uniquac(rng):
    n = 3
    rs = [2.5735, 0.92, 2.1055]
    qs = [2.336, 1.4, 1.972]
    tau_bs = rng.uniform(-500, 300, (n, n)); np.fill_diagonal(tau_bs, 0)
    tau_as = rng.uniform(-0.5, 0.5, (n, n)); np.fill_diagonal(tau_as, 0)
    ref = UNIQUAC(T=300.0, xs=[1 / 3] * 3, rs=rs, qs=qs, tau_as=tau_as.tolist(), tau_bs=tau_bs.tolist())
    compare_model(ref, tkt.from_thermo(ref), rng, 280, 380, rtol=1e-11)


UNIFAC_CASES = [
    (0, "UFSG", "UFIP", [{1: 1, 2: 1, 14: 1}, {16: 1}, {1: 1, 18: 1}]),
    (1, "DOUFSG", "DOUFIP2016", [{1: 1, 2: 1, 14: 1}, {16: 1}, {1: 1, 18: 1}]),
    (2, "PSRKSG", "PSRKIP", [{1: 2, 2: 4}, {1: 1, 2: 1, 14: 1}, {16: 1}]),
    (3, "VTPRSG", "VTPRIP", [{1: 2, 2: 4}, {1: 1, 2: 1, 14: 1}]),
    (4, "LUFSG", "LUFIP", [{1: 2, 2: 4}, {1: 1, 2: 1, 14: 1}]),
    (5, "NISTKTUFSG", "NISTKTUFIP", [{1: 2, 2: 4}, {1: 1, 2: 1, 14: 1}]),
]


@pytest.mark.parametrize("version,sg,ip,groups", UNIFAC_CASES, ids=[f"v{c[0]}" for c in UNIFAC_CASES])
def test_unifac(version, sg, ip, groups, rng):
    if not hasattr(tu, sg) or not hasattr(tu, ip):
        pytest.skip(f"{sg}/{ip} not in this thermo version")
    n = len(groups)
    try:
        ref = UNIFAC.from_subgroups(T=330.0, xs=[1 / n] * n, chemgroups=groups, subgroups=getattr(tu, sg),
                                    interaction_data=getattr(tu, ip), version=version)
        ref.gammas()
    except (KeyError, TypeError) as e:
        pytest.skip(f"group set not parameterised in {ip}: {e}")
    compare_model(ref, tkt.from_thermo(ref), rng, 290, 400, rtol=1e-11)


def test_unifac_published_example():
    # thermo docstring example (original UNIFAC)
    ref = [1.280438413209422, 1.4854786193966332, 1.7998612686669022]
    m = UNIFAC.from_subgroups(T=330, xs=[0.3, 0.5, 0.2], chemgroups=[{1: 1, 2: 1, 14: 1}, {16: 1}, {1: 1, 18: 1}], version=0)
    assert_close(tkt.from_thermo(m).gammas(330.0, [0.3, 0.5, 0.2]), ref, rtol=1e-14)


def test_activity_infinite_dilution_is_finite(rng):
    m = UNIFAC.from_subgroups(T=330, xs=[0.3, 0.5, 0.2], chemgroups=[{1: 1, 2: 1, 14: 1}, {16: 1}, {1: 1, 18: 1}], version=0)
    fast = tkt.from_thermo(m)
    g = fast.gammas(330.0, [0.0, 0.6, 0.4])
    ref = m.to_T_xs(T=330.0, xs=[0.0, 0.6, 0.4]).gammas()
    assert np.all(np.isfinite(g))
    assert_close(g, ref, rtol=1e-12)
