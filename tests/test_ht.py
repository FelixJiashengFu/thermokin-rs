"""Validate thermokin_rs.ht against the installed `ht` package."""
import numpy as np
import pytest
import ht
from conftest import assert_close
from thermokin_rs import ht as rh

N = 1500


def loop(fn, *cols, **kw):
    out = np.empty(len(cols[0]))
    for i in range(len(out)):
        try:
            out[i] = fn(*[c[i] for c in cols], **kw)
        except (ValueError, ZeroDivisionError, OverflowError):
            out[i] = np.nan
    return out


SUBTYPES = [("counterflow", None), ("parallel", None), ("S&T", None), ("S&T", 3), ("crossflow approximate", None),
            ("crossflow, mixed Cmin", None), ("crossflow, mixed Cmax", None), ("boiler", None)]


@pytest.mark.parametrize("subtype,shells", SUBTYPES)
def test_effectiveness_roundtrip(subtype, shells, rng):
    NTU = 10 ** rng.uniform(-2, 1.2, N); Cr = rng.uniform(0.01, 1.0, N)
    kw = dict(subtype=subtype, n_shell_tube=shells)
    eff_ref = loop(lambda n, c: ht.effectiveness_from_NTU(n, c, **kw), NTU, Cr)
    eff = rh.effectiveness_from_NTU(NTU, Cr, **kw)
    assert_close(eff, eff_ref, rtol=1e-12, label="eff " + subtype)
    if subtype == "crossflow approximate":
        return  # inverse via secant in ht; checked separately at looser tolerance
    ntu_ref = loop(lambda e, c: ht.NTU_from_effectiveness(e, c, **kw), eff_ref, Cr)
    assert_close(rh.NTU_from_effectiveness(eff_ref, Cr, **kw), ntu_ref, rtol=1e-9, label="NTU " + subtype)


def test_counterflow_cr1():
    NTU = np.linspace(0.1, 5, 50)
    assert_close(rh.effectiveness_from_NTU(NTU, 1.0), loop(lambda n: ht.effectiveness_from_NTU(n, 1.0), NTU))


def test_crossflow_unmixed(rng):
    n = 200
    NTU = 10 ** rng.uniform(-1.5, 1.0, n); Cr = rng.uniform(0.05, 1.0, n)
    ref = loop(lambda a, b: ht.effectiveness_from_NTU(a, b, subtype="crossflow"), NTU, Cr)
    eff = rh.effectiveness_from_NTU(NTU, Cr, subtype="crossflow")
    assert_close(eff, ref, rtol=1e-11, label="crossflow exact")
    ref_n = loop(lambda a, b: ht.NTU_from_effectiveness(a, b, subtype="crossflow"), ref[:40], Cr[:40])
    assert_close(rh.NTU_from_effectiveness(ref[:40], Cr[:40], subtype="crossflow"), ref_n, rtol=1e-7, label="crossflow inverse")


def test_lmtd_and_F(rng):
    Thi = rng.uniform(350, 500, N); Tci = rng.uniform(280, 340, N)
    Tho = Tci + rng.uniform(0.2, 0.9, N) * (Thi - Tci)
    Tco = Tci + rng.uniform(0.05, 0.6, N) * (Tho - Tci)
    for cf in (True, False):
        assert_close(rh.LMTD(Thi, Tho, Tci, Tco, counterflow=cf), loop(lambda *a: ht.LMTD(*a, counterflow=cf), Thi, Tho, Tci, Tco), label=f"LMTD {cf}")
    for shells in (1, 2, 4):
        ref = loop(lambda *a: ht.F_LMTD_Fakheri(*a, shells=shells), Thi, Tho, Tci, Tco)
        assert_close(rh.F_LMTD_Fakheri(Thi, Tho, Tci, Tco, shells=shells), ref, rtol=1e-11, label=f"F shells={shells}")


def test_internal_convection(rng):
    Re = 10 ** rng.uniform(2, 7, N); Pr = 10 ** rng.uniform(-2.5, 3, N); eD = rng.uniform(0, 1e-3, N)
    ref = loop(lambda r, p, e: ht.Nu_conv_internal(r, p, eD=e), Re, Pr, eD)
    got = np.array([rh.Nu_conv_internal(r, p, eD=e) for r, p, e in zip(Re, Pr, eD)])
    assert_close(got, ref, rtol=1e-12, label="Nu_conv_internal default")
    for meth in ("Gnielinski", "Churchill-Zajic", "Petukhov-Kirillov-Popov", "Dittus-Boelter", "Sieder-Tate", "Colburn"):
        T = Re > 3000
        ref = loop(lambda r, p: ht.Nu_conv_internal(r, p, eD=1e-5, Method=meth), Re[T], Pr[T])
        assert_close(rh.Nu_conv_internal(Re[T], Pr[T], eD=1e-5, Method=meth), ref, rtol=1e-12, label=meth)
    fd = rng.uniform(0.01, 0.05, N)
    for fn in ("turbulent_Gnielinski", "turbulent_Churchill_Zajic", "turbulent_Petukhov_Kirillov_Popov", "turbulent_Martinelli"):
        assert_close(getattr(rh, fn)(Re, Pr, fd), loop(getattr(ht, fn), Re, Pr, fd), rtol=1e-12, label=fn)
    for heating in (True, False):
        for revised in (True, False):
            ref = loop(lambda r, p: ht.turbulent_Dittus_Boelter(r, p, heating=heating, revised=revised), Re, Pr)
            assert_close(rh.turbulent_Dittus_Boelter(Re, Pr, heating=heating, revised=revised), ref, label="DB")


def test_external_and_free(rng):
    Re = 10 ** rng.uniform(-1, 6, N); Pr = 10 ** rng.uniform(-2, 3, N); Gr = 10 ** rng.uniform(0, 12, N)
    assert_close(rh.Nu_cylinder_Churchill_Bernstein(Re, Pr), loop(ht.Nu_cylinder_Churchill_Bernstein, Re, Pr), label="CB")
    assert_close(rh.Nu_cylinder_Zukauskas(Re, Pr), loop(ht.Nu_cylinder_Zukauskas, Re, Pr), label="Zuk")
    Prw = Pr * rng.uniform(0.5, 2, N)
    assert_close(rh.Nu_cylinder_Zukauskas(Re, Pr, Prw), loop(ht.Nu_cylinder_Zukauskas, Re, Pr, Prw), label="Zuk Prw")
    for fn in ("Nu_vertical_plate_Churchill", "Nu_sphere_Churchill", "Nu_horizontal_cylinder_Churchill_Chu"):
        assert_close(getattr(rh, fn)(Pr, Gr), loop(getattr(ht, fn), Pr, Gr), rtol=1e-12, label=fn)
