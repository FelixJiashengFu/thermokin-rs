"""Binary CALPHAD phase equilibria in Rust, built from a pycalphad Database::

    from pycalphad import Database
    import thermokin_rs.calphad as tkc
    db = Database("alzn_mey.tdb")
    sysm = tkc.from_pycalphad(db, ["AL", "ZN", "VA"], ["LIQUID", "FCC_A1", "HCP_A3"])
    eq = sysm.equilibrium(600.0, 0.3)               # x(ZN) = 0.3
    grid = sysm.equilibrium_grid(T_array, x_array)  # whole phase diagram, all cores
    lines = sysm.tielines(T_array)                  # phase boundaries

Supported phase models: one mixing sublattice with Redlich–Kister excess
terms (other sublattices holding a single species, e.g. VA), and
stoichiometric compounds. Magnetic (TC/BMAGN) contributions and phases with
two mixing sublattices are rejected with NotImplementedError.
"""
import numpy as np
from ._core import calphad as _c

BinarySystem = _c.BinarySystem
__all__ = ["BinarySystem", "from_pycalphad", "tfunc_pieces"]


def _species_names(subl):
    return tuple(sorted(getattr(s, "name", str(s)) for s in subl))


def tfunc_pieces(expr, symbols=None):
    """Convert a pycalphad/TDB expression of T (Piecewise, FUNCTION references
    resolved through `symbols`) into [(T_lo, T_hi, [(c, n, m), ...]), ...]
    meaning Σ c·T^n·ln(T)^m on [T_lo, T_hi), zero elsewhere."""
    import sympy
    T = sympy.Symbol("T")
    e = sympy.sympify(expr)
    symbols = {str(k): sympy.sympify(v) for k, v in (symbols or {}).items()}
    for _ in range(20):
        free = {s for s in e.free_symbols if s.name not in ("T", "P")}
        if not free:
            break
        missing = [s.name for s in free if s.name not in symbols]
        if missing:
            raise ValueError(f"undefined TDB function(s): {missing}")
        e = e.xreplace({s: symbols[s.name] for s in free})
    if any(s.name == "P" for s in e.free_symbols):
        raise NotImplementedError("pressure-dependent parameters are not supported")
    # breakpoints from every condition
    bps = set()
    for rel in e.atoms(sympy.core.relational.Relational):
        for a in rel.args:
            if a.is_number:
                bps.add(float(a))
    edges = [-np.inf] + sorted(bps) + [np.inf]

    def resolve(x, Tm):
        if isinstance(x, sympy.Piecewise):
            for val, cond in x.args:
                c = cond if isinstance(cond, bool) else cond.subs(T, Tm)
                if bool(c):
                    return resolve(val, Tm)
            return sympy.S.Zero
        if x.args:
            return x.func(*[resolve(a, Tm) for a in x.args])
        return x

    pieces = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        if np.isinf(lo) and np.isinf(hi):
            Tm = 300.0
        elif np.isinf(lo):
            Tm = hi - 1.0 if hi > 2.0 else hi / 2
        elif np.isinf(hi):
            Tm = lo + 1.0
        else:
            Tm = 0.5 * (lo + hi)
        if Tm <= 0:
            continue
        body = sympy.expand(resolve(e, sympy.Float(Tm)))
        terms = []
        for term, coeff in body.as_coefficients_dict().items():
            n, m = 0.0, 0
            for base, ex in term.as_powers_dict().items():
                if base == T:
                    n += float(ex)
                elif base == sympy.log(T):
                    m += int(ex)
                elif base == 1:
                    pass
                else:
                    raise NotImplementedError(f"unsupported term {term} in a TDB expression")
            terms.append((float(coeff), n, m))
        terms = [t for t in terms if t[0] != 0.0]
        if terms:
            pieces.append((float(lo), float(hi), terms))
    return pieces


def from_pycalphad(db, comps, phases=None, n_samples=400):
    """Build a :class:`BinarySystem` for the two elements in `comps` (VA may
    be included). Composition x refers to the second element in alphabetical
    order, which is also how pycalphad orders Redlich–Kister parameters.
    With ``phases=None`` every phase whose model is supported is used and the
    rest are skipped; naming a phase that cannot be modelled raises."""
    from tinydb import where
    els = sorted(c.upper() for c in comps if c.upper() != "VA")
    if len(els) != 2:
        raise ValueError("exactly two elements are needed")
    A, B = els
    allowed = {A, B, "VA"}
    explicit = phases is not None
    names = list(phases) if explicit else sorted(db.phases)
    specs = []
    for name in names:
        try:
            spec = _phase_spec(db, name, A, B, allowed)
        except NotImplementedError:
            if explicit:
                raise
            continue
        if spec is not None:
            specs.append(spec)
    return BinarySystem((A, B), specs, n_samples)


def _phase_spec(db, name, A, B, allowed):
    from tinydb import where
    ph = db.phases[name]
    subls = []
    for ratio, cons in zip(ph.sublattices, ph.constituents):
        sp = sorted({getattr(s, "name", str(s)) for s in cons} & allowed)
        if not sp:
            return None  # phase needs an element outside the system
        subls.append((float(ratio), sp))
    mixing = [i for i, (_, sp) in enumerate(subls) if len(sp) > 1]
    for i in mixing:
        if set(subls[i][1]) != {A, B}:
            raise NotImplementedError(f"{name}: sublattice {i} mixes {subls[i][1]}; only (A, B) mixing is supported")
    if len(mixing) > 1:
        raise NotImplementedError(f"{name}: more than one mixing sublattice")
    params = db.search(where("phase_name") == name)

    def keyed(p):
        return tuple(_species_names(s) for s in p["constituent_array"])

    def relevant(p):
        return all(set(k) <= allowed | {"*"} for k in keyed(p))

    params = [p for p in params if relevant(p)]
    for p in params:
        if p["parameter_type"] in ("TC", "BMAGN", "NT", "BM"):
            if tfunc_pieces(p["parameter"], db.symbols):
                raise NotImplementedError(f"{name}: magnetic ({p['parameter_type']}) contributions are not supported")
        elif p["parameter_type"] not in ("G", "L"):
            raise NotImplementedError(f"{name}: parameter type {p['parameter_type']} is not supported")

    def match(key, want):
        return len(key) == len(want) and all(k == w or k == ("*",) for k, w in zip(key, want))

    nA = sum(r for i, (r, sp) in enumerate(subls) if i not in mixing and sp[0] == A)
    nB = sum(r for i, (r, sp) in enumerate(subls) if i not in mixing and sp[0] == B)

    def endmember(species_on_mixing):
        want = tuple((species_on_mixing,) if i in mixing else (subls[i][1][0],) for i in range(len(subls)))
        hits = [p for p in params if p["parameter_type"] == "G" and p["parameter_order"] == 0 and match(keyed(p), want)]
        if len(hits) != 1:
            raise NotImplementedError(f"{name}: endmember {want} has {len(hits)} G parameters")
        return tfunc_pieces(hits[0]["parameter"], db.symbols), want

    if not mixing:
        want = tuple((sp[0],) for _, sp in subls)
        hits = [p for p in params if p["parameter_type"] == "G" and match(keyed(p), want)]
        if len(hits) != 1:
            raise NotImplementedError(f"{name}: compound {want} has {len(hits)} G parameters")
        extra = [p for p in params if p not in hits and p["parameter_type"] in ("G", "L")]
        if extra:
            raise NotImplementedError(f"{name}: unexpected parameters {[keyed(p) for p in extra]}")
        return dict(name=name, a=0.0, nA_fixed=nA, nB_fixed=nB, gA=tfunc_pieces(hits[0]["parameter"], db.symbols), gB=[], L=[])
    m = mixing[0]
    gA, wA = endmember(A)
    gB, wB = endmember(B)
    wAB = tuple((A, B) if i == m else (subls[i][1][0],) for i in range(len(subls)))
    Ls = {}
    for p in params:
        k = keyed(p)
        if p["parameter_type"] not in ("G", "L"):
            continue
        if match(k, wA) or match(k, wB):
            if p["parameter_order"] != 0:
                raise NotImplementedError(f"{name}: endmember parameter with order {p['parameter_order']}")
            continue
        if match(k, wAB):
            Ls[int(p["parameter_order"])] = tfunc_pieces(p["parameter"], db.symbols)
            continue
        raise NotImplementedError(f"{name}: unsupported parameter on {k}")
    L = [Ls.get(i, []) for i in range(max(Ls) + 1)] if Ls else []
    return dict(name=name, a=subls[m][0], nA_fixed=nA, nB_fixed=nB, gA=gA, gB=gB, L=L)
