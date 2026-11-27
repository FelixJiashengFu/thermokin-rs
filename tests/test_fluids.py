"""Validate thermokin_rs.fluids against the installed `fluids` package."""
import numpy as np
import pytest
import fluids
from conftest import assert_close
from thermokin_rs import fluids as rf

N = 2000


def loop(fn, *cols, **kw):
    out = np.empty(len(cols[0]))
    for i in range(len(out)):
        try:
            out[i] = fn(*[c[i] for c in cols], **kw)
        except (ValueError, ZeroDivisionError, OverflowError):
            out[i] = np.nan
    return out


@pytest.fixture(scope="module")
def flow(rng):
    Re = 10 ** rng.uniform(np.log10(2100), 8, N)
    eD = np.where(rng.random(N) < 0.2, 0.0, 10 ** rng.uniform(-7, -1.3, N))
    return Re, eD


@pytest.mark.parametrize("name", ["Clamond", "Colebrook", "Swamee_Jain_1976", "Churchill_1977", "Haaland", "Serghides_1"])
def test_friction(name, flow):
    Re, eD = flow
    tol = 1e-12 if name != "Churchill_1977" else 1e-11
    if name == "Colebrook":
        tol = 1e-13   # fluids' closed form loses digits for eD*Re in ~300-2700, see below
    m = eD > 0 if name in ("Haaland",) else slice(None)
    assert_close(getattr(rf, name)(Re[m], eD[m]), loop(getattr(fluids, name), Re[m], eD[m]), rtol=tol, label=name)


def test_colebrook_vs_mpmath(rng):
    # exact solution of 1/sqrt(f) = -2 log10(eD/3.7 + 2.51/(Re sqrt(f))) in 40-digit arithmetic
    import mpmath as mp
    mp.mp.dps = 40
    Re = 10 ** rng.uniform(np.log10(2100), 9, 300)
    eD = np.where(rng.random(300) < 0.1, 0.0, 10 ** rng.uniform(-8, -0.5, 300))

    def exact(re, ed):
        re, ed = mp.mpf(re), mp.mpf(ed)
        g = lambda x: x + 2 * mp.log10(ed / mp.mpf("3.7") + mp.mpf("2.51") * x / re)
        return float(1 / mp.findroot(g, mp.mpf(1) / mp.sqrt(mp.mpf(fluids.Clamond(float(re), float(ed))))) ** 2)
    ref = np.array([exact(r, e) for r, e in zip(Re, eD)])
    assert_close(rf.Colebrook(Re, eD), ref, rtol=4e-15, label="Colebrook")


def test_friction_factor_dispatch(flow, rng):
    Re, eD = flow
    Re2 = np.concatenate([Re, rng.uniform(10, 2039, 200)])
    eD2 = np.concatenate([eD, rng.uniform(0, 1e-3, 200)])
    assert_close(rf.friction_factor(Re2, eD2), loop(fluids.friction_factor, Re2, eD2), label="friction_factor")
    for meth in ("Haaland", "Swamee_Jain_1976", "Churchill_1977", "Colebrook"):
        ref = loop(lambda r, e: fluids.friction_factor(r, e, Method=meth), Re2, eD2)
        assert_close(rf.friction_factor(Re2, eD2, Method=meth), ref, rtol=1e-10, label=meth)
    ref = loop(lambda r, e: fluids.friction_factor(r, e, Darcy=False), Re2, eD2)
    assert_close(rf.friction_factor(Re2, eD2, Darcy=False), ref, label="Fanning")


def test_one_phase_dP(rng):
    m = rng.uniform(0.01, 50, N); rho = rng.uniform(1, 1200, N); mu = rng.uniform(1e-5, 1e-2, N)
    D = rng.uniform(0.01, 0.5, N); rough = rng.uniform(0, 1e-4, N); L = rng.uniform(1, 1000, N)
    ref = loop(lambda *a: fluids.one_phase_dP(*a[:4], roughness=a[4], L=a[5]), m, rho, mu, D, rough, L)
    assert_close(rf.one_phase_dP(m, rho, mu, D, roughness=rough, L=L), ref, label="one_phase_dP")


DRAG = ["Stokes", "Barati", "Barati_high", "Rouse", "Engelund_Hansen", "Clift_Gauvin", "Morsi_Alexander", "Graf",
        "Flemmer_Banks", "Khan_Richardson", "Swamee_Ojha", "Yen", "Haider_Levenspiel", "Cheng", "Terfous",
        "Mikhailov_Freire", "Clift", "Ceylan", "Almedeij", "Song_Xu", None]


@pytest.mark.parametrize("method", DRAG)
def test_drag_sphere(method, rng):
    Re = 10 ** rng.uniform(-3, 6, N)
    ref = loop(lambda r: fluids.drag_sphere(r, Method=method), Re)
    assert_close(rf.drag_sphere(Re, Method=method), ref, rtol=1e-12, label=str(method))


def test_v_terminal(rng):
    n = 300
    D = 10 ** rng.uniform(-5, -1.5, n); rhop = rng.uniform(1100, 8000, n); rho = rng.uniform(1, 1000, n); mu = rng.uniform(1e-5, 1e-3, n)
    ref = loop(fluids.v_terminal, D, rhop, rho, mu)
    assert_close(rf.v_terminal(D, rhop, rho, mu), ref, rtol=1e-9, label="v_terminal")


def test_isothermal_gas(rng):
    n = 500
    rho = rng.uniform(1, 50, n); fd = rng.uniform(0.008, 0.03, n); P1 = rng.uniform(1e6, 1e7, n)
    L = rng.uniform(100, 5e4, n); D = rng.uniform(0.1, 1.0, n)
    Pcf = loop(fluids.compressible.P_isothermal_critical_flow, P1, fd, D, L)
    # fluids forms x = -exp(-(1 + L fd/D)); once x is subnormal (|x| < 2.2e-308) its
    # Lambert W loses digits, so compare with fluids only where x is a normal float
    normal = np.exp(-(1 + L * fd / D)) > 2.3e-308
    assert_close(rf.P_isothermal_critical_flow(P1, fd, D, L)[normal], Pcf[normal], rtol=1e-11, label="Pcf")
    # ... and check the subnormal regime against a 50-digit mpmath evaluation instead
    import mpmath
    mpmath.mp.dps = 50
    for i in np.flatnonzero(~normal)[:25]:
        Li, fdi, Di = (mpmath.mpf(float(v)) for v in (L[i], fd[i], D[i]))
        w = mpmath.lambertw(-mpmath.exp(-(1 + Li * fdi / Di)), -1)
        exact = float(P1[i] * mpmath.exp((Di * (w + 1) + Li * fdi) / (2 * Di)))
        assert_close(rf.P_isothermal_critical_flow(P1[i], fd[i], D[i], L[i]), exact, rtol=1e-13, label="Pcf exact")
    # set up P2 from our (accurate) Pcf; the comparisons below drop points where
    # fluids' own Pcf underflowed (long pipes) via NaN in the reference
    P2 = rf.P_isothermal_critical_flow(P1, fd, D, L)
    P2 = P2 + rng.uniform(0.05, 0.95, n) * (P1 - P2)
    m = loop(lambda *a: fluids.isothermal_gas(a[0], a[1], P1=a[2], P2=a[3], L=a[4], D=a[5]), rho, fd, P1, P2, L, D)
    assert_close(rf.isothermal_gas(rho, fd, P1=P1, P2=P2, L=L, D=D), m, rtol=1e-11, label="m", min_frac=0.3)
    Lc = loop(lambda *a: fluids.isothermal_gas(a[0], a[1], P1=a[2], P2=a[3], D=a[4], m=a[5]), rho, fd, P1, P2, D, m)
    assert_close(rf.isothermal_gas(rho, fd, P1=P1, P2=P2, D=D, m=m), Lc, rtol=1e-9, label="L", min_frac=0.3)
    P2c = loop(lambda *a: fluids.isothermal_gas(a[0], a[1], P1=a[2], L=a[3], D=a[4], m=a[5]), rho, fd, P1, L, D, m)
    P2r = rf.isothermal_gas(rho, fd, P1=P1, L=L, D=D, m=m)
    # fluids solves for P2 through W_-1(arg) with arg = -B P1/m² exp(-(B P1 - C m²)/m²); like
    # Pcf above, arg goes subnormal for some inputs and fluids' P2 then loses up to ~6 digits.
    # Compare with fluids where arg is a normal float, and everywhere check that our P2
    # reproduces m through fluids' own (closed-form) m(P2).
    C, B = fd * L / D, (np.pi / 4 * D ** 2) ** 2 * rho
    with np.errstate(all="ignore"):
        arg_normal = B / m ** 2 * P1 * np.exp(-(B * P1 - C * m ** 2) / m ** 2) > 2.3e-308
    assert_close(P2r[arg_normal], P2c[arg_normal], rtol=1e-12, label="P2", min_frac=0.3)
    m_back = loop(lambda *a: fluids.isothermal_gas(a[0], a[1], P1=a[2], P2=a[3], L=a[4], D=a[5]), rho, fd, P1, P2r, L, D)
    assert_close(m_back, m, rtol=1e-10, label="m(P2)", min_frac=0.3)  # m(P2) amplifies P2 rounding ~10x near P1
    # self-consistency over the full range (incl. long pipes fluids cannot handle):
    m_r = rf.isothermal_gas(rho, fd, P1=P1, P2=P2, L=L, D=D)
    assert np.isfinite(m_r).all()
    assert_close(rf.isothermal_gas(rho, fd, P1=P1, L=L, D=D, m=m_r), P2, rtol=1e-9, label="P2 roundtrip")
    assert_close(rf.isothermal_gas(rho, fd, P1=P1, P2=P2, D=D, m=m_r), L, rtol=1e-9, label="L roundtrip")


@pytest.mark.parametrize("fn", ["Panhandle_A", "Weymouth"])
def test_gas_equations(fn, rng):
    f = getattr(fluids, fn); g = getattr(rf, fn)
    for _ in range(100):
        SG, Tavg = rng.uniform(0.55, 0.8), rng.uniform(270, 320)
        L, D, P1 = rng.uniform(1e3, 1e5), rng.uniform(0.1, 1.2), rng.uniform(3e6, 9e6)
        P2 = P1 * rng.uniform(0.3, 0.95)
        Q = f(SG, Tavg, L=L, D=D, P1=P1, P2=P2)
        assert_close(g(SG, Tavg, L=L, D=D, P1=P1, P2=P2), Q, label="Q")
        assert_close(g(SG, Tavg, L=L, Q=Q, P1=P1, P2=P2), f(SG, Tavg, L=L, Q=Q, P1=P1, P2=P2), label="D")
        assert_close(g(SG, Tavg, L=L, D=D, Q=Q, P2=P2), f(SG, Tavg, L=L, D=D, Q=Q, P2=P2), label="P1")
        assert_close(g(SG, Tavg, L=L, D=D, P1=P1, Q=Q), f(SG, Tavg, L=L, D=D, P1=P1, Q=Q), label="P2")
        assert_close(g(SG, Tavg, D=D, P1=P1, P2=P2, Q=Q), f(SG, Tavg, D=D, P1=P1, P2=P2, Q=Q), label="L")


def test_atmosphere(rng):
    Z = np.concatenate([rng.uniform(-610, 86000, 1000), np.array([0.0, 11e3, 20e3, 32e3, 47e3, 51e3, 71e3, 84852.0])])
    dT = rng.uniform(-10, 10, len(Z))
    got = rf.ATMOSPHERE_1976(Z, dT)
    for key in ("T", "P", "rho", "v_sonic", "mu", "k", "g", "H"):
        ref = np.array([getattr(fluids.ATMOSPHERE_1976(z, d), key) for z, d in zip(Z, dT)])
        assert_close(got[key], ref, rtol=1e-13, label=key)
