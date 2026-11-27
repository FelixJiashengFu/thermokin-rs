"""Rust kernels for the `thermo` library: mixture cubic EOS (PR, SRK), a
stability-tested PT flash, and the NRTL / Wilson / UNIQUAC / UNIFAC models.

The classes take plain numeric parameters.  :func:`from_thermo` converts an
existing ``thermo`` object (``PRMIX``/``SRKMIX``, ``NRTL``, ``Wilson``,
``UNIQUAC``, ``UNIFAC``) into its Rust counterpart, so the upstream
databases (e.g. UNIFAC group assignments) can still be used to set up the
model::

    import thermo, thermokin_rs.thermo as tkt
    ge = thermo.UNIFAC.from_subgroups(T=330, xs=[.3, .5, .2], chemgroups=..., version=1)
    fast = tkt.from_thermo(ge)
    fast.gammas(T_array, xs_matrix)   # one row per state, evaluated in parallel
"""
from ._core import thermo as _t

CubicMix, NRTL, Wilson, UNIQUAC, UNIFAC = _t.CubicMix, _t.NRTL, _t.Wilson, _t.UNIQUAC, _t.UNIFAC
PRMIX, SRKMIX = _t.PRMIX, _t.SRKMIX

__all__ = ["CubicMix", "NRTL", "Wilson", "UNIQUAC", "UNIFAC", "PRMIX", "SRKMIX", "from_thermo"]


def from_thermo(obj):
    """Build the Rust model equivalent to a ``thermo`` model object."""
    name = type(obj).__name__
    if name in ("PRMIX", "SRKMIX"):
        return CubicMix("PR" if name == "PRMIX" else "SRK", list(obj.Tcs), list(obj.Pcs), list(obj.omegas), obj.kijs)
    if name == "NRTL":
        return NRTL(obj.N, obj.tau_as, obj.tau_bs, obj.tau_es, obj.tau_fs, obj.tau_gs, obj.tau_hs, obj.alpha_cs, obj.alpha_ds)
    if name == "Wilson":
        return Wilson(obj.N, obj.lambda_as, obj.lambda_bs, obj.lambda_cs, obj.lambda_ds, obj.lambda_es, obj.lambda_fs)
    if name == "UNIQUAC":
        return UNIQUAC(list(obj.rs), list(obj.qs), obj.tau_as, obj.tau_bs, obj.tau_cs, obj.tau_ds, obj.tau_es, obj.tau_fs)
    if name == "UNIFAC":
        return UNIFAC(list(obj.rs), list(obj.qs), list(obj.Qs), obj.vs, obj.psi_a, obj.psi_b, obj.psi_c, obj.version)
    raise TypeError(f"no Rust counterpart for {name}")
