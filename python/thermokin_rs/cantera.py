"""Rust re-implementation of Cantera's ideal-gas thermo, gas kinetics
(elementary, three-body, Lindemann and Troe falloff) and an adiabatic
constant-pressure reactor, with parallel batch evaluation::

    import cantera as ct, thermokin_rs.cantera as tkct
    gas = ct.Solution("gri30.yaml")
    mech = tkct.from_cantera(gas)
    wdot = mech.net_production_rates(T_array, P, Y_matrix)   # many states at once
"""
import numpy as np
from ._core import cantera as _c

Mechanism = _c.Mechanism
__all__ = ["Mechanism", "from_cantera"]

_TYPES = {"Arrhenius": "elementary", "three-body-Arrhenius": "three-body",
          "falloff-Lindemann": "lindemann", "falloff-Troe": "troe"}


def _arr(rate, R):
    return (float(rate.pre_exponential_factor), float(rate.temperature_exponent), float(rate.activation_energy) / R)


def from_cantera(gas):
    """Build a :class:`Mechanism` from a ``cantera.Solution`` (ideal gas with
    NASA7 thermo; elementary, three-body, Lindemann and Troe reactions)."""
    import cantera as ct
    R = ct.gas_constant
    idx = {s: k for k, s in enumerate(gas.species_names)}
    nasa = []
    p_ref = None
    for sp in gas.species():
        if type(sp.thermo).__name__ != "NasaPoly2":
            raise NotImplementedError(f"species {sp.name}: only NASA7 (NasaPoly2) thermo is supported")
        nasa.append(np.asarray(sp.thermo.coeffs, float))
        p_ref = sp.thermo.reference_pressure
    rxns = []
    for r in gas.reactions():
        t = _TYPES.get(r.reaction_type)
        if t is None:
            raise NotImplementedError(f"reaction '{r.equation}': type {r.reaction_type} is not supported")
        d = dict(type=t, reversible=bool(r.reversible),
                 reac=[(idx[s], float(v)) for s, v in r.reactants.items()],
                 prod=[(idx[s], float(v)) for s, v in r.products.items()],
                 orders=[(idx[s], float(v)) for s, v in r.orders.items()])
        if r.orders:
            # Cantera keeps stoichiometric orders for species not listed in `orders`
            listed = set(r.orders)
            d["orders"] += [(idx[s], float(v)) for s, v in r.reactants.items() if s not in listed]
        if t in ("elementary", "three-body"):
            d["high"] = _arr(r.rate, R)
        else:
            d["high"] = _arr(r.rate.high_rate, R)
            d["low"] = _arr(r.rate.low_rate, R)
            if t == "troe":
                d["troe"] = [float(c) for c in r.rate.falloff_coeffs]
        if t != "elementary":
            tb = r.third_body
            default = float(tb.default_efficiency)
            d["default_efficiency"] = default
            d["efficiencies"] = [(idx[s], float(e) - default) for s, e in tb.efficiencies.items() if float(e) != default]
            d["mass_action"] = bool(tb.mass_action) if t == "three-body" else False
        rxns.append(d)
    return Mechanism(list(gas.molecular_weights), np.array(nasa), rxns, float(p_ref))
