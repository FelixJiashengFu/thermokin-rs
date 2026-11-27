"""Rust port of pyEQL's numerical kernels (``pyEQL.activity_correction`` and
``pyEQL.equilibrium``). LGPL-3.0-or-later, like pyEQL.

Inputs are plain floats or NumPy arrays (broadcast element-wise) in the units
pyEQL uses internally: temperature in K, ionic strength and molality in
mol/kg, Pitzer alpha/b in kg^0.5 mol^-0.5. Import it as
``thermokin_rs.pyeql`` once both packages are installed.
"""
from ._pyeql import *  # noqa: F401,F403
from ._pyeql import __all__  # noqa: F401
