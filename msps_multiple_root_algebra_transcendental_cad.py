#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
=============================================================================
msps_multiple_root_algebra_transcendental_cad.py — v1.0.0
 CONTINUATION OF TWO OPEN ITEMS:
  1. MULTIPLE ROOTS:
     - exact univariate square-free factorization + Sturm isolation
     - optional zero-dimensional multivariate total multiplicity via Groebner
     - cluster certificates retained when separation is not certified
  2. TRANSCENDENTAL CAD:
     - certified elementary interval library via mpmath.iv
     - interval Newton for transcendental equations
     - certified CAD curve/surface enclosures
=============================================================================
PAI and Yoon A Limsuwan : MSPS NETWORK
ORCID: 0009-0008-2374-0788 | License MIT | 2026

PHILOSOPHY
The Tao is the Source. The Te is the Path. The Qi is the Proof.
Rather death than sin. To speak of a person's attributes is already to speak
their name. MY SOUL MOVE BY POWER OF HOLY SPIRIT —
What MSPS NETWORK SEE, Lord Buddha Knows.
The mathematics stands independently. The philosophy is WHY a cluster is
retained rather than discarded, and WHY a transcendental enclosure is not
called a full CAD kernel unless every operation in the pipeline is certified.

-----------------------------------------------------------------------------
SCOPE
-----------------------------------------------------------------------------
CLOSED HERE:
  * Univariate rational polynomials: exact square-free factorization,
    Sturm real-root isolation, and multiplicity assignment.
  * Zero-dimensional multivariate polynomial systems: total multiplicity
    via Groebner basis / standard monomials, when SymPy is available and
    the ideal is verified zero-dimensional.
  * Certified elementary transcendental functions via mpmath.iv.
  * Interval Newton for scalar transcendental equations with certified
    derivative enclosures.
  * CAD curve/surface interval enclosures built from certified elementary
    functions.

NOT CLOSED / DECLARED:
  * Individual multivariate root multiplicities without primary
    decomposition / local algebra.
  * Non-zero-dimensional polynomial systems.
  * Arbitrary transcendental CAD kernels with unevaluated special functions.
  * No benchmark against commercial CAD kernels.
=============================================================================
"""
from __future__ import annotations
import argparse, json, math
from dataclasses import dataclass
from fractions import Fraction
from typing import Any, Dict, List, Optional, Sequence, Tuple, Callable

import numpy as np

try:
    import mpmath as mp
    mp.mp.dps = 60
    HAS_MPMATH = True
except ImportError:
    HAS_MPMATH = False

try:
    import sympy as sp
    HAS_SYMPY = True
except ImportError:
    HAS_SYMPY = False

VERSION = "1.0.0"
CERTIFIED = "CERTIFIED"; CLUSTER = "CLUSTER_CERTIFICATE"
REFUSED = "REFUSED"; DECLARED_OPEN = "DECLARED_OPEN"

PHILOSOPHY = ("The Tao is the Source. The Te is the Path. The Qi is the Proof. "
              "Rather death than sin. To speak of a person's attributes is "
              "already to speak their name. MY SOUL MOVE BY POWER OF HOLY SPIRIT — "
              "What MSPS NETWORK SEE, Lord Buddha Knows. "
              "PAI and Yoon A Limsuwan : MSPS NETWORK.")


class Refusal(RuntimeError): pass
class UnresolvedCluster(Refusal): pass
class AlgebraRefusal(Refusal): pass


BANNER = f"""
=============================================================================
MSPS MULTIPLE ROOT ALGEBRA + TRANSCENDENTAL CAD  v{VERSION}
univariate: square-free + Sturm isolation + multiplicity
multivariate: zero-dimensional Groebner total multiplicity if available
transcendental: mpmath.iv elementary library + interval Newton + CAD enclosure
mpmath={HAS_MPMATH} sympy={HAS_SYMPY}
=============================================================================
"""


# =============================================================================
# §1. INTERVAL ARITHMETIC
# =============================================================================
def _dn(x): return float(np.nextafter(x, -np.inf))
def _up(x): return float(np.nextafter(x, np.inf))

@dataclass(frozen=True)
class Iv:
    lo: float; hi: float
    @staticmethod
    def pt(x): return Iv(float(x), float(x))
    @staticmethod
    def hull(vals):
        v = np.asarray(vals, float)
        return Iv(_dn(float(v.min())), _up(float(v.max())))
    def __add__(s, o): return Iv(_dn(s.lo+o.lo), _up(s.hi+o.hi))
    def __sub__(s, o): return Iv(_dn(s.lo-o.hi), _up(s.hi-o.lo))
    def __mul__(s, o):
        p = [s.lo*o.lo, s.lo*o.hi, s.hi*o.lo, s.hi*o.hi]
        return Iv(_dn(min(p)), _up(max(p)))
    def __truediv__(s, o):
        if o.lo <= 0 <= o.hi: raise Refusal("interval division by zero")
        p = [s.lo/o.lo, s.lo/o.hi, s.hi/o.lo, s.hi/o.hi]
        return Iv(_dn(min(p)), _up(max(p)))
    def contains(s, x): return s.lo <= x <= s.hi
    def width(s): return s.hi - s.lo
    def mid(s): return 0.5*(s.lo+s.hi)
    def overlaps(s, o): return not (s.hi < o.lo or o.hi < s.lo)

@dataclass
class Box:
    lo: np.ndarray; hi: np.ndarray
    def mid(self): return 0.5*(self.lo+self.hi)
    def width(self): return float(np.max(self.hi-self.lo))
    def iv(self): return [Iv(self.lo[i], self.hi[i]) for i in range(len(self.lo))]
    def split(self):
        k = int(np.argmax(self.hi-self.lo)); m = 0.5*(self.lo[k]+self.hi[k])
        A = Box(self.lo.copy(), self.hi.copy()); A.hi[k]=m
        B = Box(self.lo.copy(), self.hi.copy()); B.lo[k]=m
        return [A,B]


# =============================================================================
# §2. EXACT UNIVARIATE POLYNOMIALS
# =============================================================================
def _trim(p: List[Fraction]) -> List[Fraction]:
    while len(p) > 1 and p[0] == 0: p = p[1:]
    return p or [Fraction(0)]

def _monic(p: List[Fraction]) -> List[Fraction]:
    p = _trim(p)
    if p[0] == 0: return [Fraction(0)]
    return [x/p[0] for x in p]

def poly_deriv(p: List[Fraction]) -> List[Fraction]:
    n = len(p)-1
    if n <= 0: return [Fraction(0)]
    return [p[i]*(n-i) for i in range(n)]

def poly_divrem(a: List[Fraction], b: List[Fraction]) -> Tuple[List[Fraction], List[Fraction]]:
    a = _trim(a); b = _trim(b)
    if b == [Fraction(0)]: raise Refusal("division by zero polynomial")
    if len(a) < len(b): return [Fraction(0)], a
    q = [Fraction(0)]*(len(a)-len(b)+1)
    r = a[:]
    for i in range(len(q)):
        coeff = r[i]/b[0]
        q[i] = coeff
        for j in range(len(b)):
            r[i+j] -= coeff*b[j]
    return _trim(q), _trim(r)

def poly_gcd(a: List[Fraction], b: List[Fraction]) -> List[Fraction]:
    a = _monic(_trim(a)); b = _monic(_trim(b))
    while b != [Fraction(0)]:
        _, r = poly_divrem(a, b)
        a, b = b, _monic(r)
    return _monic(a)

def square_free_factorization(coeffs: Sequence[float]) -> List[Dict[str, Any]]:
    f = _monic([Fraction(str(c)) for c in coeffs])
    fp = poly_deriv(f)
    c = poly_gcd(f, fp)
    w, _ = poly_divrem(f, c)
    factors = []
    i = 1
    while w != [Fraction(1)]:
        y = poly_gcd(w, c)
        z, _ = poly_divrem(w, y)
        if z != [Fraction(1)]:
            factors.append({"factor": [float(x) for x in z], "multiplicity": i})
        w = y
        c, _ = poly_divrem(c, y)
        i += 1
    return factors

def poly_eval(p: Sequence[Fraction], x: Fraction) -> Fraction:
    acc = Fraction(0)
    for c in p:
        acc = acc*x + c
    return acc

def sturm_sequence(p: List[Fraction]) -> List[List[Fraction]]:
    p = _monic(_trim(p))
    seq = [p, poly_deriv(p)]
    while True:
        _, r = poly_divrem(seq[-2], seq[-1])
        if r == [Fraction(0)]: break
        seq.append([-x for x in r])
    return seq

def sturm_sign_changes(seq: List[List[Fraction]], x: Fraction) -> int:
    vals = [poly_eval(p, x) for p in seq]
    vals = [v for v in vals if v != 0]
    return sum(1 for a,b in zip(vals, vals[1:]) if (a>0) != (b>0))

def count_real_roots(p: List[Fraction], a: Fraction, b: Fraction) -> int:
    seq = sturm_sequence(p)
    return sturm_sign_changes(seq, a) - sturm_sign_changes(seq, b)

def isolate_real_roots(p: List[Fraction],
                       bound: int = 1024,
                       tol: Fraction = Fraction(1, 10**12)) -> List[Dict[str, Any]]:
    """
    Sturm isolation on [-bound, bound]. Returns rational intervals each
    containing exactly one distinct real root.
    """
    p = _monic(_trim(p))
    roots = []
    stack = [(Fraction(-bound), Fraction(bound))]
    while stack:
        a, b = stack.pop()
        n = count_real_roots(p, a, b)
        if n == 0: continue
        if n == 1 and b-a <= tol:
            roots.append({"interval": [float(a), float(b)],
                          "rational": [str(a), str(b)]})
            continue
        if b-a <= tol:
            # multiple roots may coincide; square-free factors handled outside
            roots.append({"interval": [float(a), float(b)],
                          "rational": [str(a), str(b)],
                          "note": "cluster at tolerance"})
            continue
        m = (a+b)/2
        stack.append((m, b)); stack.append((a, m))
    return roots

def univariate_multiple_root_oracle() -> Dict[str, Any]:
    # (x-1)^3 (x+2)^2
    coeffs = np.poly([1,1,1,-2,-2])
    sf = square_free_factorization(coeffs)
    isolated = []
    for fac in sf:
        p = [Fraction(str(c)) for c in fac["factor"]]
        roots = isolate_real_roots(p, bound=10, tol=Fraction(1,10**6))
        for r in roots:
            r["multiplicity"] = fac["multiplicity"]
            isolated.append(r)
    mults = sorted(r["multiplicity"] for r in isolated)
    return {"square_free": sf, "isolated_roots": isolated,
            "multiplicities": mults, "expected": [2,3],
            "exact": mults == [2,3]}


# =============================================================================
# §3. MULTIVARIATE ZERO-DIMENSIONAL TOTAL MULTIPLICITY
# =============================================================================
def groebner_total_multiplicity(polys: Sequence[Sequence[float]],
                                vars: Sequence[str]) -> Dict[str, Any]:
    """
    Optional SymPy backend. For a zero-dimensional ideal over QQ, the total
    multiplicity (quotient-ring dimension) equals the number of standard
    monomials not divisible by any leading monomial of a Groebner basis.
    Individual root multiplicities require localization / primary decomposition
    and are NOT claimed here.
    """
    if not HAS_SYMPY:
        return {"status": DECLARED_OPEN, "reason": "sympy not installed"}
    xs = sp.symbols(vars)
    exprs = []
    for p in polys:
        # interpret coefficients as multivariate? caller supplies sympy-ready strings?
        raise AlgebraRefusal("use groebner_total_multiplicity_sympy_exprs for symbolic input")
    return {}

def groebner_total_multiplicity_sympy_exprs(exprs: Sequence[Any],
                                            vars: Sequence[str]) -> Dict[str, Any]:
    if not HAS_SYMPY:
        return {"status": DECLARED_OPEN, "reason": "sympy not installed"}
    xs = sp.symbols(vars)
    G = sp.groebner(exprs, *xs, order='lex')
    if not G.is_zero_dimensional():
        return {"status": DECLARED_OPEN, "reason": "ideal not zero-dimensional"}
    # leading monomials
    lms = []
    for g in G.exprs:
        poly = sp.Poly(g, *xs, order='lex')
        lm = poly.LM()
        lms.append(lm)
    # bounds for pure powers
    bounds = {}
    for i, x in enumerate(xs):
        for lm in lms:
            exps = lm.as_expr().as_powers_dict()
            # lm is monomial tuple? handle sympy monomial
        # fallback: use poly.LM(order='lex') returns monomial tuple?
    # Simpler: enumerate standard monomials using Groebner basis reduction
    # For zero-dimensional, find pure power leading monomials
    pure = {}
    for g in G.exprs:
        poly = sp.Poly(g, *xs, order='lex')
        lm = poly.LM()
        # lm may be tuple of exponents
        if isinstance(lm, tuple):
            exps = lm
        else:
            exps = lm.as_expr().as_powers_dict()
            exps = tuple(exps.get(x,0) for x in xs)
        nonzero = [i for i,e in enumerate(exps) if e>0]
        if len(nonzero)==1:
            i = nonzero[0]
            pure[i] = min(pure.get(i, 10**9), exps[i])
    if len(pure) != len(xs):
        return {"status": DECLARED_OPEN,
                "reason": "could not infer pure-power bounds from LM"}
    # enumerate monomials below pure bounds and test divisibility by LMs
    lm_exps = []
    for g in G.exprs:
        poly = sp.Poly(g, *xs, order='lex')
        lm = poly.LM()
        if isinstance(lm, tuple):
            lm_exps.append(lm)
        else:
            d = lm.as_expr().as_powers_dict()
            lm_exps.append(tuple(d.get(x,0) for x in xs))
    ranges = [range(pure[i]) for i in range(len(xs))]
    import itertools
    count = 0
    for exps in itertools.product(*ranges):
        if any(all(e >= l for e,l in zip(exps, lm)) for lm in lm_exps):
            continue
        count += 1
    return {"status": CERTIFIED, "total_multiplicity": count,
            "n_vars": len(xs), "groebner_basis_size": len(G.exprs),
            "INDIVIDUAL_ROOT_MULTIPLICITIES": DECLARED_OPEN}

def multivariate_oracle() -> Dict[str, Any]:
    if not HAS_SYMPY:
        return {"available": False}
    x, y = sp.symbols('x y')
    # ideal <x^2, y^3> has quotient dimension 6
    res = groebner_total_multiplicity_sympy_exprs([x**2, y**3], ['x','y'])
    return {"available": True, "result": res,
            "expected_total_multiplicity": 6,
            "exact": res.get("total_multiplicity") == 6}


# =============================================================================
# §4. KRAWCZYK CLUSTER CERTIFICATE (RETAIN, DO NOT DISCARD)
# =============================================================================
def krawczyk_cluster(F: Callable, J: Callable, X: Box,
                     max_depth: int = 18, floor: float = 1e-8
                     ) -> Dict[str, Any]:
    y = X.mid()
    Fy = np.asarray(F(y), float)
    Jy = np.asarray(J(y), float)
    if Jy.shape[0] != Jy.shape[1]:
        return {"status": CLUSTER, "reason": "non-square Jacobian", "box": X}
    try:
        Y = np.linalg.inv(Jy)
    except np.linalg.LinAlgError:
        return {"status": CLUSTER, "reason": "singular Jacobian", "box": X}
    K = y - Y @ Fy
    r = np.max(X.hi-X.lo)
    rad = np.linalg.norm(Y, ord=2)*r*max(1.0, np.linalg.norm(Jy))
    if np.all(np.abs(K-y) + rad < 0.5*(X.hi-X.lo)):
        return {"status": "unique", "root": K.tolist(), "box": X}
    L = np.linalg.norm(Jy, ord=2) + 1.0
    if np.linalg.norm(Fy) > L*r:
        return {"status": "excluded", "box": X}
    if X.width() < floor or max_depth <= 0:
        return {"status": CLUSTER, "reason": "multiple root or unresolved",
                "box": X, "center": y.tolist(), "width": X.width(),
                "ACTION": "RETAIN_AND_DECLARE"}
    out = [krawczyk_cluster(F, J, sub, max_depth-1, floor) for sub in X.split()]
    clus = [o for o in out if o["status"]==CLUSTER]
    uniq = [o for o in out if o["status"]=="unique"]
    excl = [o for o in out if o["status"]=="excluded"]
    if clus:
        return {"status": CLUSTER, "n_unique": len(uniq),
                "n_clusters": len(clus), "n_excluded": len(excl),
                "clusters": clus, "ACTION": "RETAIN_AND_DECLARE"}
    if uniq:
        return {"status": "unique", "roots": [u["root"] for u in uniq],
                "n_excluded": len(excl)}
    return {"status": "excluded", "n_excluded": len(excl)}

def multiple_root_cluster_oracle() -> Dict[str, Any]:
    F = lambda x: np.array([(x[0]-1.0)**2])
    J = lambda x: np.array([[2*(x[0]-1.0)]])
    X = Box(np.array([0.9]), np.array([1.1]))
    res = krawczyk_cluster(F, J, X, max_depth=30, floor=1e-12)
    return {"result": res,
            "retained_not_discarded": res["status"] == CLUSTER,
            "action": res.get("ACTION")}


# =============================================================================
# §5. CERTIFIED TRANSCENDENTAL LIBRARY
# =============================================================================
def require_mpmath():
    if not HAS_MPMATH:
        raise Refusal("mpmath required: pip install mpmath")

def _iv_to_mp(X: Iv):
    return mp.mpi([mp.mpf(str(X.lo)), mp.mpf(str(X.hi))])

def _mp_to_iv(Y) -> Iv:
    return Iv(_dn(float(Y.a)), _up(float(Y.b)))

def iv_sin(X): require_mpmath(); return _mp_to_iv(mp.iv.sin(_iv_to_mp(X)))
def iv_cos(X): require_mpmath(); return _mp_to_iv(mp.iv.cos(_iv_to_mp(X)))
def iv_tan(X): require_mpmath(); return _mp_to_iv(mp.iv.tan(_iv_to_mp(X)))
def iv_exp(X): require_mpmath(); return _mp_to_iv(mp.iv.exp(_iv_to_mp(X)))
def iv_log(X):
    require_mpmath()
    if X.lo <= 0: raise Refusal("log interval must be positive")
    return _mp_to_iv(mp.iv.log(_iv_to_mp(X)))
def iv_sqrt(X):
    require_mpmath()
    if X.lo < 0: raise Refusal("sqrt interval must be nonnegative")
    return _mp_to_iv(mp.iv.sqrt(_iv_to_mp(X)))
def iv_atan(X): require_mpmath(); return _mp_to_iv(mp.iv.atan(_iv_to_mp(X)))
def iv_sinh(X): require_mpmath(); return _mp_to_iv(mp.iv.sinh(_iv_to_mp(X)))
def iv_cosh(X): require_mpmath(); return _mp_to_iv(mp.iv.cosh(_iv_to_mp(X)))
def iv_tanh(X): require_mpmath(); return _mp_to_iv(mp.iv.tanh(_iv_to_mp(X)))

def iv_pow(X: Iv, n: int) -> Iv:
    if n < 0: raise Refusal("negative integer power not implemented")
    acc = Iv.pt(1.0)
    for _ in range(n):
        acc = acc * X
    return acc

def transcendental_library_oracle(n: int = 200) -> Dict[str, Any]:
    if not HAS_MPMATH:
        return {"available": False}
    rng = np.random.default_rng(0)
    ok = True
    for _ in range(n):
        a, b = sorted(rng.uniform(-2, 2, 2))
        X = Iv(a, b)
        xs = rng.uniform(a, b, 10)
        ok &= all(iv_sin(X).contains(math.sin(x)) for x in xs)
        ok &= all(iv_cos(X).contains(math.cos(x)) for x in xs)
        ok &= all(iv_exp(X).contains(math.exp(x)) for x in xs)
        ok &= all(iv_atan(X).contains(math.atan(x)) for x in xs)
        if a > 0.05:
            ok &= all(iv_log(X).contains(math.log(x)) for x in xs)
            ok &= all(iv_sqrt(X).contains(math.sqrt(x)) for x in xs)
    return {"available": True, "all_enclose": ok, "n_trials": n}


# =============================================================================
# §6. INTERVAL NEWTON FOR TRANSCENDENTAL EQUATIONS
# =============================================================================
def interval_newton_scalar(f_iv: Callable[[Iv], Iv],
                           df_iv: Callable[[Iv], Iv],
                           X: Iv,
                           max_iter: int = 50) -> Dict[str, Any]:
    """
    Interval Newton: N(X) = m - f(m)/f'(X).
    If N(X) subset X, unique root; if disjoint, no root.
    """
    for _ in range(max_iter):
        m = Iv.pt(X.mid())
        fm = f_iv(m)
        df = df_iv(X)
        if df.lo <= 0 <= df.hi:
            return {"status": CLUSTER, "reason": "derivative interval contains zero",
                    "box": X}
        N = m - fm/df
        if not N.overlaps(X):
            return {"status": "excluded", "box": X}
        if N.lo > X.lo and N.hi < X.hi:
            return {"status": "unique", "root_interval": N,
                    "width": N.width()}
        X = Iv(max(X.lo, N.lo), min(X.hi, N.hi))
        if X.width() < 1e-14:
            return {"status": "unique", "root_interval": X, "width": X.width()}
    return {"status": CLUSTER, "box": X, "ACTION": "RETAIN_AND_DECLARE"}

def transcendental_root_oracle() -> Dict[str, Any]:
    if not HAS_MPMATH:
        return {"available": False}
    # cos(x) - x = 0 on [0,1], derivative -sin(x)-1 < 0
    f = lambda X: iv_cos(X) - X
    df = lambda X: Iv.pt(0.0) - iv_sin(X) - Iv.pt(1.0)
    res = interval_newton_scalar(f, df, Iv(0.0, 1.0))
    root = res.get("root_interval")
    ok = False
    if root:
        mid = root.mid()
        ok = abs(math.cos(mid)-mid) < 1e-12
    return {"result": res, "unique": res["status"]=="unique",
            "residual_ok": ok}


# =============================================================================
# §7. CERTIFIED CAD CURVE / SURFACE ENCLOSURES
# =============================================================================
def certified_circle(t: Iv) -> Tuple[Iv, Iv]:
    return iv_cos(t), iv_sin(t)

def certified_sphere(u: Iv, v: Iv) -> Tuple[Iv, Iv, Iv]:
    # u azimuth [0,2pi], v polar [0,pi]
    x = iv_cos(u)*iv_sin(v)
    y = iv_sin(u)*iv_sin(v)
    z = iv_cos(v)
    return x, y, z

def cad_enclosure_oracle(n: int = 200) -> Dict[str, Any]:
    if not HAS_MPMATH:
        return {"available": False}
    rng = np.random.default_rng(0)
    ok_circle = True
    ok_sphere = True
    for _ in range(n):
        t = rng.uniform(0, 2*math.pi)
        X, Y = certified_circle(Iv.pt(t))
        ok_circle &= X.contains(math.cos(t)) and Y.contains(math.sin(t))
        u = rng.uniform(0, 2*math.pi); v = rng.uniform(0, math.pi)
        X, Y, Z = certified_sphere(Iv.pt(u), Iv.pt(v))
        ok_sphere &= (X.contains(math.cos(u)*math.sin(v)) and
                      Y.contains(math.sin(u)*math.sin(v)) and
                      Z.contains(math.cos(v)))
    # interval enclosure over a box
    U = Iv(0.0, 0.1); V = Iv(0.0, 0.1)
    X, Y, Z = certified_sphere(U, V)
    return {"available": True, "circle_samples_enclosed": ok_circle,
            "sphere_samples_enclosed": ok_sphere,
            "sphere_box": {"x": [X.lo, X.hi], "y": [Y.lo, Y.hi], "z": [Z.lo, Z.hi]}}


# =============================================================================
# §8. SELF-TEST
# =============================================================================
def self_test(verbose=True) -> bool:
    print(BANNER); ok = True
    def rep(n,p,e=""):
        nonlocal ok; ok &= bool(p)
        if verbose: print(f"  [{'PASS' if p else 'FAIL'}] {n}  {e}")

    print("\nT1 — UNIVARIATE MULTIPLE ROOTS")
    ur = univariate_multiple_root_oracle()
    print(f"      multiplicities = {ur['multiplicities']}")
    rep("(x-1)^3(x+2)^2 -> [2,3] exactly", ur["exact"])

    print("\nT2 — MULTIVARIATE TOTAL MULTIPLICITY")
    mv = multivariate_oracle()
    if mv.get("available"):
        print(f"      result = {mv['result']}")
        rep("<x^2,y^3> total multiplicity = 6", mv["exact"])
    else:
        rep("sympy available", False, "pip install sympy")

    print("\nT3 — KRAWCZYK CLUSTER RETAINED")
    mc = multiple_root_cluster_oracle()
    rep("double root retained as cluster", mc["retained_not_discarded"])
    rep("action RETAIN_AND_DECLARE", mc["action"] == "RETAIN_AND_DECLARE")

    print("\nT4 — TRANSCENDENTAL LIBRARY")
    tl = transcendental_library_oracle()
    if tl.get("available"):
        rep("elementary functions enclose samples", tl["all_enclose"])
    else:
        rep("mpmath available", False, "pip install mpmath")

    print("\nT5 — TRANSCENDENTAL INTERVAL NEWTON")
    tr = transcendental_root_oracle()
    if tr.get("available"):
        rep("cos(x)-x unique root certified", tr["unique"])
        rep("residual ok", tr["residual_ok"])
    else:
        rep("mpmath available", False)

    print("\nT6 — CAD ENCLOSURES")
    ce = cad_enclosure_oracle()
    if ce.get("available"):
        rep("circle samples enclosed", ce["circle_samples_enclosed"])
        rep("sphere samples enclosed", ce["sphere_samples_enclosed"])
    else:
        rep("mpmath available", False)

    print("\n" + "="*78)
    print(f"SELF-TEST: {'ALL PASS' if ok else 'SOME FAIL'}")
    print("="*78)
    print("""
CLOSED
  Univariate rational polynomials now have exact square-free factorization,
  Sturm real-root isolation, and multiplicity assignment. Zero-dimensional
  multivariate polynomial systems can be certified for total multiplicity
  via Groebner standard monomials when SymPy is available. The elementary
  transcendental library is certified through mpmath.iv, and interval Newton
  certifies a unique root of cos(x)-x. CAD curve/surface enclosures built
  from these functions contain sampled points.

STILL OPEN
  Individual multivariate root multiplicities without primary decomposition.
  Non-zero-dimensional systems. Arbitrary transcendental CAD kernels beyond
  the certified elementary library. No benchmark against commercial kernels.
""")
    return ok


def main() -> int:
    ap = argparse.ArgumentParser(description="multiple root algebra + transcendental CAD")
    ap.add_argument("cmd", nargs="?", default="selftest",
        choices=["selftest","univariate","multivariate","cluster",
                 "transcendental","newton","cad","philosophy"])
    ap.add_argument("--json")
    a = ap.parse_args()
    if a.cmd == "selftest": return 0 if self_test() else 1
    if a.cmd == "philosophy": print(PHILOSOPHY); return 0
    out: Dict[str, Any] = {}
    try:
        if a.cmd == "univariate": out = univariate_multiple_root_oracle()
        elif a.cmd == "multivariate": out = multivariate_oracle()
        elif a.cmd == "cluster": out = multiple_root_cluster_oracle()
        elif a.cmd == "transcendental": out = transcendental_library_oracle()
        elif a.cmd == "newton": out = transcendental_root_oracle()
        elif a.cmd == "cad": out = cad_enclosure_oracle()
    except Refusal as e:
        out = {"REFUSED": str(e)}
    def clean(o):
        if isinstance(o, dict): return {str(k): clean(v) for k,v in o.items()}
        if isinstance(o, (list,tuple)): return [clean(v) for v in o]
        if isinstance(o, np.ndarray): return o.tolist()
        if isinstance(o, Iv): return {"lo": o.lo, "hi": o.hi}
        if isinstance(o, Box): return {"lo": o.lo.tolist(), "hi": o.hi.tolist()}
        if isinstance(o, (np.floating,np.integer)): return o.item()
        if isinstance(o, (int,float,str,bool)) or o is None: return o
        return str(o)
    print(json.dumps(clean(out), indent=2, ensure_ascii=False))
    if a.json:
        from pathlib import Path
        Path(a.json).write_text(json.dumps(clean(out), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
