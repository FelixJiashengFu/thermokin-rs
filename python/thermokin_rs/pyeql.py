"""pyEQL kernels. They live in the separately licensed package
``thermokin-rs-pyeql`` (LGPL-3.0-or-later, like pyEQL) so that the rest of
thermokin-rs stays MIT/Apache-2.0; this module simply re-exports it."""
try:
    from thermokin_rs_pyeql import *  # noqa: F401,F403
    from thermokin_rs_pyeql import __all__  # noqa: F401
except ImportError as e:  # pragma: no cover
    raise ImportError("thermokin_rs.pyeql needs the LGPL companion package: "
                      "pip install ./python-pyeql (or maturin develop -m python-pyeql/Cargo.toml)") from e
