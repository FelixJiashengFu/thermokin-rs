"""thermokin_rs — Rust-accelerated kernels for Python thermodynamics/kinetics libraries.

Each submodule mirrors the API of one upstream library (``chemicals``, ``fluids``,
``ht``, ``thermo``, ``chempy``, ``pyEQL``, ``cantera``, ``coolprop``, ``pycalphad``)
for the hot paths it covers.  See README.md for coverage, validation and benchmarks.
"""
import sys as _sys
from . import _core

__version__ = _core.__version__

def _expose(name):
    mod = getattr(_core, name)
    _sys.modules[f"{__name__}.{name}"] = mod
    return mod

chemicals = _expose("chemicals")
fluids = _expose("fluids")
ht = _expose("ht")
