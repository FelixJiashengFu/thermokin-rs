"""Rust evaluator for CoolProp's pure-fluid Helmholtz-energy equations of
state. The fluid definitions are read from CoolProp itself, so the numbers
are CoolProp's (same EOS, same reference states)::

    import thermokin_rs.coolprop as tkcp
    water = tkcp.fluid("Water")
    h = water.props("H", "T", T_array, "P", 101325.0)      # J/kg, like PropsSI
    T, rho = water.props(["T", "D"], "P", p_array, "H", h_array)

Supported input pairs: T-P, T-D, T-Q, P-Q, P-H, P-S (mass or molar H, S, D).
"""
from functools import lru_cache
from ._core import coolprop as _c

Fluid = _c.Fluid
__all__ = ["Fluid", "fluid", "from_json", "PropsSI"]


def from_json(text):
    """Build a :class:`Fluid` from CoolProp's fluid JSON string."""
    return Fluid(text)


@lru_cache(maxsize=None)
def fluid(name):
    """Load fluid `name` from the installed CoolProp package (cached)."""
    import CoolProp.CoolProp as CP
    return Fluid(CP.get_fluid_param_string(name, "JSON"))


def PropsSI(output, name1, value1, name2, value2, fluid_name):
    """Drop-in for ``CoolProp.CoolProp.PropsSI`` on the supported pairs,
    vectorised over NumPy arrays (``fluid_name`` may carry a ``HEOS::`` prefix)."""
    name = fluid_name.split("::", 1)[1] if "::" in fluid_name else fluid_name
    return fluid(name).props(output, name1, value1, name2, value2)
