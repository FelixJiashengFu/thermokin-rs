import numpy as np
import pytest


def assert_close(rust, ref, rtol=1e-12, atol=0.0, label="", min_frac=0.5):
    rust = np.asarray(rust, dtype=float)
    ref = np.asarray(ref, dtype=float)
    assert rust.shape == ref.shape, (label, rust.shape, ref.shape)
    # NaN in the reference marks inputs the original library rejects (raises on);
    # those points are outside the shared domain and are not compared.
    both_nan = np.isnan(ref)
    assert (~both_nan).sum() >= max(1, int(min_frac * ref.size)), f"{label}: too few comparable points"
    ok = both_nan | np.isclose(rust, ref, rtol=rtol, atol=atol)
    if not ok.all():
        i = np.flatnonzero(~ok.ravel())[0]
        raise AssertionError(f"{label}: {(~ok).sum()} mismatches; first at {i}: rust={rust.ravel()[i]!r} ref={ref.ravel()[i]!r}")


@pytest.fixture(scope="session")
def rng():
    return np.random.default_rng(20261127)
