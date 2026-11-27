# Third-party notices

thermokin-rs re-implements, in Rust, algorithms and coefficient tables from the
open-source projects below. Each crate that is derived from one of them keeps
that project's licence; the full licence texts, with the upstream copyright
lines, are in [`licenses/`](licenses/). thermokin-rs is not affiliated with or
endorsed by any of these projects.

| Crate / package | Derived from | Upstream licence | Licence text |
|---|---|---|---|
| `tk-chemicals` | [chemicals](https://github.com/CalebBell/chemicals) 1.5.2, © Caleb Bell | MIT | [`licenses/chemicals-MIT.txt`](licenses/chemicals-MIT.txt) |
| `tk-fluids` | [fluids](https://github.com/CalebBell/fluids) 1.3.1, © Caleb Bell | MIT | [`licenses/fluids-MIT.txt`](licenses/fluids-MIT.txt) |
| `tk-ht` | [ht](https://github.com/CalebBell/ht) 1.2.0, © Caleb Bell | MIT | [`licenses/ht-MIT.txt`](licenses/ht-MIT.txt) |
| `tk-thermo` | [thermo](https://github.com/CalebBell/thermo) 0.6.1, © Caleb Bell | MIT | [`licenses/thermo-MIT.txt`](licenses/thermo-MIT.txt) |
| `tk-chempy` | [ChemPy](https://github.com/bjodah/chempy) 0.10.2, © Björn Dahlgren | BSD-2-Clause | [`licenses/chempy-BSD-2-Clause.txt`](licenses/chempy-BSD-2-Clause.txt) |
| `tk-core` (`ode.rs`) | [SciPy](https://github.com/scipy/scipy) `scipy.integrate.BDF`, © SciPy Developers | BSD-3-Clause | [`licenses/scipy-BSD-3-Clause.txt`](licenses/scipy-BSD-3-Clause.txt) |
| `tk-cantera` | [Cantera](https://github.com/Cantera/cantera) 3.2.0, © California Institute of Technology and Cantera developers | BSD-3-Clause | [`licenses/cantera-BSD-3-Clause.txt`](licenses/cantera-BSD-3-Clause.txt) |
| `tk-coolprop` | [CoolProp](https://github.com/CoolProp/CoolProp) 8.1.0, © Ian H. Bell and CoolProp developers | MIT | [`licenses/CoolProp-MIT.txt`](licenses/CoolProp-MIT.txt) |
| `tk-calphad` | [pycalphad](https://github.com/pycalphad/pycalphad) 0.12.0, © Richard Otis, Zi-Kui Liu, Brandon Bocklund, Caltech | MIT | [`licenses/pycalphad-MIT.txt`](licenses/pycalphad-MIT.txt) |
| `tk-pyeql`, `python-pyeql` | [pyEQL](https://github.com/KingsburyLab/pyEQL) 1.7.5, © Ryan S. Kingsbury | LGPL-3.0-or-later | [`licenses/pyEQL-LGPL-3.0.txt`](licenses/pyEQL-LGPL-3.0.txt), [`licenses/LGPL-3.0.txt`](licenses/LGPL-3.0.txt), [`licenses/GPL-3.0.txt`](licenses/GPL-3.0.txt) |

## How the licences combine

* `tk-core` and `tk-pyutil` are original code under MIT OR Apache-2.0, except
  `tk-core/src/ode.rs`, a port of SciPy's BDF integrator (BSD-3-Clause); the
  crate is therefore `(MIT OR Apache-2.0) AND BSD-3-Clause`.
* The main Python wheel `thermokin-rs` links every crate except `tk-pyeql`, so
  it is distributed under `MIT AND BSD-2-Clause AND BSD-3-Clause`. All three
  are permissive; keep the notices in `licenses/` with any redistribution.
* pyEQL is LGPL, so its port lives in a separate crate (`tk-pyeql`) and a
  separate wheel (`thermokin-rs-pyeql`, built from `python-pyeql/`). The main
  wheel never links it; `thermokin_rs.pyeql` only re-exports the companion
  package at import time when it is installed. That wheel ships the LGPL-3.0
  and GPL-3.0 texts and pyEQL's notice (`python-pyeql/COPYING.LESSER`,
  `python-pyeql/COPYING`, `python-pyeql/NOTICE-pyEQL.txt`).
  pyEQL 1.7.5 declares `License-Expression: LGPL-3.0-or-later` in its package
  metadata, and the derived code uses the same expression.

## Data read at run time (not redistributed)

* `tk-coolprop` reads each fluid's equation-of-state definition from the
  installed CoolProp package (`CoolProp.get_fluid_param_string(name, "JSON")`);
  no CoolProp fluid files are bundled here.
* `tk-calphad` reads thermodynamic databases (TDB files) through pycalphad; the
  test suite uses the databases that ship with pycalphad's own tests.
* `tk-cantera` builds its mechanism from a `cantera.Solution`, so mechanism
  files (e.g. GRI-Mech 3.0, `h2o2.yaml`) come from the user's Cantera install.
* Parameter databases (the `thermo` UNIFAC group and interaction tables, the
  per-compound coefficient tables of `chemicals`) are not copied into this
  repository: they are passed in from the installed upstream packages, through
  `from_thermo` or the same arguments the upstream function takes. The fixed
  constants of each individual correlation are part of the ported code.
