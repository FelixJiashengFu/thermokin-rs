"""Rust kernels for ChemPy: mass-action kinetics and equilibrium speciation.

:func:`from_chempy` converts a ``chempy.ReactionSystem`` (mass-action rate
constants) into :class:`MassAction`, or a ``chempy.equilibria.EqSystem`` into
:class:`EqSystem`; species are ordered as in ``rsys.substances``::

    from chempy import ReactionSystem
    import thermokin_rs.chempy as tkc
    rsys = ReactionSystem.from_string("2 H2O2 -> 2 H2O + O2; 1e-3\\n...")
    ma = tkc.from_chempy(rsys)
    t, c = ma.integrate(t, rsys.as_per_substance_array(c0))
"""
import numpy as np
from ._core import chempy as _c

MassAction, EqSystem = _c.MassAction, _c.EqSystem

__all__ = ["MassAction", "EqSystem", "from_chempy", "rate_constant"]


def rate_constant(rxn, variables=None):
    """Numeric mass-action rate constant of a ChemPy reaction."""
    p = rxn.param
    try:
        return float(p)
    except TypeError:
        pass
    args = getattr(p, "args", None)  # MassAction(k) / MassAction(Arrhenius(...))
    if args is not None and len(args) == 1:
        a = args[0]
        try:
            return float(a)
        except TypeError:
            return float(a(variables or {}))
    raise TypeError(f"cannot evaluate rate constant of {rxn!r}; pass numeric parameters or `variables`")


def from_chempy(obj, variables=None):
    """Rust model for a ChemPy ``ReactionSystem`` or ``EqSystem``."""
    from chempy.equilibria import EqSystem as _CEq
    keys = list(obj.substances)
    idx = {k: i for i, k in enumerate(keys)}
    if isinstance(obj, _CEq):
        return EqSystem(np.asarray(obj.stoichs(), dtype=float), [float(k) for k in obj.eq_constants()])
    n, m = len(keys), len(obj.rxns)
    reac, inact, prod = (np.zeros((m, n)) for _ in range(3))
    for j, r in enumerate(obj.rxns):
        for d, mat in ((r.reac, reac), (r.inact_reac or {}, inact), (r.prod, prod)):
            for s, v in d.items():
                mat[j, idx[s]] = v
    return MassAction(reac, inact, prod, [rate_constant(r, variables) for r in obj.rxns])
