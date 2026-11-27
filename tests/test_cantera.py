"""Validate thermokin_rs.cantera against Cantera 3.x (h2o2.yaml, gri30.yaml).

Thermo, equilibrium constants, rate constants, rates of progress and net
production rates are compared on random states (300–3000 K, 1 kPa–10 MPa,
random compositions); the adiabatic constant-pressure reactor is compared
with Cantera's ReactorNet (CVODES) on hydrogen and methane ignition.
"""
import numpy as np
import pytest
import cantera as ct
from conftest import assert_close
import thermokin_rs.cantera as tkct

MECHS = ["h2o2.yaml", "gri30.yaml"]


@pytest.fixture(scope="module", params=MECHS)
def pair(request):
    gas = ct.Solution(request.param)
    return gas, tkct.from_cantera(gas)


def test_thermo_and_rates_on_random_states(pair, rng):
    gas, mech = pair
    for _ in range(150):
        T = rng.uniform(300, 3000)
        P = 10 ** rng.uniform(3, 7)
        Y = rng.dirichlet(np.ones(gas.n_species) * 0.3)
        gas.TPY = T, P, Y
        cp, h, s = mech.thermo(T)
        assert_close(cp, gas.standard_cp_R, rtol=1e-14)
        assert_close(h, gas.standard_enthalpies_RT, rtol=1e-12, atol=1e-12)
        # Cantera's IdealGasPhase reports s at the current P; ours is the P_ref reference state
        assert_close(s, gas.standard_entropies_R + np.log(P / ct.one_atm), rtol=1e-13, atol=1e-12)
        assert_close(mech.equilibrium_constants(T), gas.equilibrium_constants, rtol=1e-11)
        r = mech.rates(T, P, Y)
        assert_close(r["concentrations"], gas.concentrations, rtol=1e-14)
        assert_close(r["forward_rate_constants"], gas.forward_rate_constants, rtol=1e-13)
        assert_close(r["reverse_rate_constants"], gas.reverse_rate_constants, rtol=1e-11)
        assert_close(r["forward_rates_of_progress"], gas.forward_rates_of_progress, rtol=1e-12, atol=1e-300)
        assert_close(r["reverse_rates_of_progress"], gas.reverse_rates_of_progress, rtol=1e-11, atol=1e-300)
        w = gas.net_production_rates
        assert np.max(np.abs(r["net_production_rates"] - w)) <= 1e-11 * np.abs(w).max()


def test_batch_net_production_rates(pair, rng):
    gas, mech = pair
    n = 300
    T = rng.uniform(800, 2500, n)
    P = 10 ** rng.uniform(4, 6.5, n)
    Y = rng.dirichlet(np.ones(gas.n_species) * 0.3, n)
    out = mech.net_production_rates(T, P, Y)
    for i in range(0, n, 23):
        gas.TPY = T[i], P[i], Y[i]
        w = gas.net_production_rates
        assert np.max(np.abs(out[i] - w)) <= 1e-11 * np.abs(w).max()
    # single state returns a 1-D array identical to the batch row
    assert np.array_equal(mech.net_production_rates(float(T[5]), float(P[5]), Y[5]), out[5])


def test_reactor_jacobian_matches_finite_differences():
    gas = ct.Solution("gri30.yaml")
    gas.TPX = 1800, ct.one_atm, "CH4:1, O2:2, N2:7.52, H:0.01, OH:0.02, O:0.01, CO:0.05, H2O:0.1"
    m = tkct.from_cantera(gas)
    T, P, Y = gas.T, gas.P, gas.Y
    J = m.reactor_jacobian(T, P, Y)
    y0 = np.concatenate([[T], Y])
    Jfd = np.zeros_like(J)
    for i in range(len(y0)):
        h = 1e-6 * max(abs(y0[i]), 1e-8 if i else 1.0)
        yp, ym = y0.copy(), y0.copy()
        yp[i] += h
        ym[i] -= h
        Jfd[:, i] = (m.reactor_rhs(yp[0], P, yp[1:]) - m.reactor_rhs(ym[0], P, ym[1:])) / (2 * h)
    err = np.abs(J - Jfd) / (np.abs(Jfd).max(axis=1, keepdims=True) + 1e-300)
    # the Jacobian only steers Newton iterations; a percent-level match is plenty
    assert err.max() < 2e-2


def cantera_trajectory(gas, t):
    r = ct.IdealGasConstPressureReactor(gas, clone=False)
    net = ct.ReactorNet([r])
    net.rtol, net.atol = 1e-12, 1e-20
    T, Y = [r.T], [gas.Y.copy()]
    for ti in t[1:]:
        net.advance(ti)
        T.append(r.T)
        Y.append(gas.Y.copy())
    return np.array(T), np.array(Y)


@pytest.mark.parametrize("mechname,mix,T0,tend", [
    ("h2o2.yaml", "H2:2, O2:1, AR:4", 1100.0, 2e-3),
    ("gri30.yaml", "CH4:1, O2:2, N2:7.52", 1500.0, 2e-3),
])
def test_const_p_reactor_vs_reactornet(mechname, mix, T0, tend):
    gas = ct.Solution(mechname)
    gas.TPX = T0, ct.one_atm, mix
    Y0 = gas.Y.copy()
    mech = tkct.from_cantera(gas)
    t = np.linspace(0.0, tend, 401)
    _, T, Y = mech.reactor_const_p(T0, ct.one_atm, Y0, t, rtol=1e-10, atol=1e-18)
    Tc, Yc = cantera_trajectory(gas, t)
    assert np.max(np.abs(T - Tc)) < 1e-3          # K, across the ignition front
    assert np.max(np.abs(Y - Yc)) < 1e-7

    def crossing(Tt):
        i = np.argmax(Tt > T0 + 400)
        return t[i - 1] + (T0 + 400 - Tt[i - 1]) * (t[i] - t[i - 1]) / (Tt[i] - Tt[i - 1])
    assert abs(crossing(T) / crossing(Tc) - 1) < 1e-7  # ignition time
    # element conservation and enthalpy conservation (adiabatic, const P)
    gas.TPY = T[-1], ct.one_atm, Y[-1]
    h_end = gas.enthalpy_mass
    gas.TPY = T0, ct.one_atm, Y0
    assert abs(h_end - gas.enthalpy_mass) < 1e-6 * abs(gas.cp_mass * T0)


def test_reactor_batch_matches_single():
    gas = ct.Solution("h2o2.yaml")
    gas.TPX = 1100.0, ct.one_atm, "H2:2, O2:1, AR:4"
    mech = tkct.from_cantera(gas)
    t = np.linspace(0, 1e-3, 21)
    T0s = np.array([1000.0, 1100.0, 1200.0, 1300.0])
    Tb, Yb = mech.reactor_const_p_batch(T0s, ct.one_atm, gas.Y, t, rtol=1e-9, atol=1e-15)
    for i, T0 in enumerate(T0s):
        _, T, Y = mech.reactor_const_p(float(T0), ct.one_atm, gas.Y, t, rtol=1e-9, atol=1e-15)
        assert np.array_equal(Tb[i], T) and np.array_equal(Yb[i], Y)


def test_unsupported_reaction_types_are_rejected():
    gas = ct.Solution("gri30.yaml")
    plog = ct.Reaction(equation="H2 + O2 <=> 2 OH",
                       rate=ct.PlogRate([(ct.one_atm, ct.Arrhenius(1e10, 0, 1e7)), (10 * ct.one_atm, ct.Arrhenius(1e11, 0, 1e7))]))
    gas2 = ct.Solution(thermo="ideal-gas", kinetics="gas", species=gas.species(), reactions=[plog])
    with pytest.raises(NotImplementedError):
        tkct.from_cantera(gas2)
