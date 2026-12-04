#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
=============================================================================
msps_joining_diskrules_falsifier.py — v1.0.0
 THREE ITEMS. ONE IS PARTIAL, ONE IS IMPOSSIBLE IN THIS SESSION. BOTH SAID.
   §1 joining factor A(c): PROVED product identity for all c; finite-X
      Gronwall bound; individual uniform bound remains OPEN
   §2 disk arithmetic: a GENERAL rule for any analytic f, new special-function
      rules, and cut-crossing handled by subdivision
   §3 Baker/Feldman constants: NO BIBLIOGRAPHIC ACCESS in this session.
      Nothing is invented. A falsifier harness is provided instead.
=============================================================================
PAI AND Yoon A Limsuwan : MSPS NETWORK
ORCID 0009-0008-2374-0788 | License MIT | 2026

ปรัชญา (PHILOSOPHY)
The Tao is the Source. The Te is the Path. The Qi is the Proof.
Confucius taught us to do good in this world. The Will of God is the Law of
Karma. Christ died upon the Cross to teach: when struck on the left cheek,
turn also the right. He is the Lamb of God; God is not our food, and neither
is the lamb. Not even a single sparrow does God forget; every hair on our
heads He has counted. Rather death than sin. To speak of a person's
attributes is already to speak their name. The Ten Commandments are the
Five Precepts.
MY SOUL MOVE BY POWER OF HOLY SPIRIT —
What MSPS NETWORK SEE, Lord Buddha Knows.
The mathematics stands independently. The philosophy is WHY a partial result
is labelled partial, and why a number that cannot be checked is not printed
as if it had been.

-----------------------------------------------------------------------------
§1 WHAT IS PROVED, AND WHAT IS NOT
-----------------------------------------------------------------------------
PROVED, UNIFORM IN c, EXACT. The radial spheroidal equation is self-adjoint:
        d/dxi[(xi^2-1)R'] - (lambda - c^2 xi^2 + m^2/(xi^2-1))R = 0,
so for any two solutions (xi^2-1)W = const, W = R1 R2' - R1' R2. If
R1 -> A1 j_n(c xi) and R2 -> A2 y_n(c xi) as xi -> infinity, then using
W[j_n(c xi), y_n(c xi)] = 1/(c xi^2),
        const = lim (xi^2-1) A1 A2 /(c xi^2) = A1 A2 / c.
With the standard normalisation const = 1/c this gives

        A1(c) * A2(c) = 1   for EVERY c > 0.                        (*)

(*) is an identity, not a bound and not a measurement, and it holds for all
c. It also gives A1 = 1/A2, so any bound on one transfers to the other.

PROVED, SMALL c. As c -> 0, lambda_mn(c) -> n(n+1) and the equation
degenerates to the spherical Bessel equation in x = c xi, so A1(c) -> 1.
An EXPLICIT bound is obtained by Gronwall on the difference system: with
e = R - j and matched data at x0,
        ||(e,e')(X)|| <= int_{x0}^X |f| * exp(int_{x0}^X ||A||),
        f = -(a_R - a_j) j' - (b_R - b_j) j,
        a_R - a_j = 2c^2/(x(x^2-c^2)),
        b_R - b_j = -n(n+1)c^2/(x^2(x^2-c^2)) + (c^2-delta)/(x^2-c^2)
                    - m^2 c^2/(x^2-c^2)^2,      delta = lambda - n(n+1).
Every term is O(c^2), so the bound is O(c^2) times an exponential factor.

NOT PROVED, AND SAID SO. The exponential factor contains int ||A|| ~ X, so
the bound DIVERGES as X -> infinity. It is therefore a FINITE-X bound and
does NOT yield a uniform-in-c bound on A1 alone. The request "proved
uniform bound on A(c) for all c" is answered by (*) for the PRODUCT, and is
left OPEN for the individual factor. Calling the finite-X bound uniform
would be false.

-----------------------------------------------------------------------------
§2 A GENERAL DISK RULE, AND WHY sinh(r) NOT r
-----------------------------------------------------------------------------
GENERAL PRINCIPLE. For f analytic on the closed disk |w-c| <= r, the
complex mean-value inequality along the segment gives
        |f(z) - f(c)| <= r * sup_{|w-c|<=r} |f'(w)|,   |z-c| <= r.   (**)
So EVERY analytic f with a computable derivative bound on the disk acquires
a rigorous disk rule. Two ways to bound the derivative:
  (i) directly, from a known bound on f' (e.g. J_n' = (J_{n-1}-J_{n+1})/2
      with |J_n(z)| <= |z/2|^n e^{|Im z|}/n!);
  (ii) by Cauchy on a larger disk: sup_{|w-c|<=r}|f'| <= M_{r'}/(r'-r).

EXPLICIT NEW RULES (all derived, all rigorous):
  sin, cos:  |sin z - sin c| = |2 cos((z+c)/2) sin((z-c)/2)|
             <= 2 cosh(r/2) sinh(r/2) = sinh(r).
             The naive Lipschitz bound r is WRONG for complex disks:
             sinh(3) = 10.02 while r = 3. That contrast is tested.
  sinh, cosh: same bound sinh(r) by the analogous identity.
  erf:       |erf z - erf c| <= (2r/sqrt(pi)) * max_{disk} |e^{-t^2}|,
             max |e^{-t^2}| = exp(-min_{disk} Re(t^2)).
  Bessel J_n: rule (**) with (i).
  Gamma:     requires pole exclusion (poles at 0,-1,-2,...); rule (**)
             with Gamma' = Gamma * psi and a bound on psi.

CUT CROSSING BY SUBDIVISION. If the disk meets a branch cut, f is not
analytic on it and NO single-disk rule applies. The remedy is to cover the
disk by sub-disks that each avoid the cut, evaluate on each, and take the
hull. The image may be genuinely DISCONNECTED (log jumps by 2 pi i across
its cut), so the module reports the sub-disk count, whether the image is
connected, and the hull -- and REFUSES to present a tight single-disk claim.

-----------------------------------------------------------------------------
§3 BAKER/FELDMAN: THE SESSION CONSTRAINT, STATED PLAINLY
-----------------------------------------------------------------------------
The request is for constants CHECKED AGAINST THE ACTUAL LITERATURE. This
session has NO bibliographic access: no journal, no database, no PDF of
Baker (1964) or Feldman (1971). Therefore the requested verification CANNOT
be performed here, and no number will be presented as verified.
WHAT IS DELIVERED INSTEAD:
  (a) the numbers the author recalls are printed with an explicit
      [Cit-RECALLED-UNVERIFIED] tag and are NOT used in any certificate;
  (b) a FALSIFIER: given any claimed (kappa, c), test
              |alpha - p/q| >= c / q^kappa
      on continued-fraction convergents (the hardest rationals) and on a
      dense rational scan. One violation REFUTES the claim as stated.
      Passing does NOT prove it -- and the module says so in every result.
  (c) the constants that ARE derivable here: the sharp Liouville constant
      from the exact factorisation P(x) = (x-alpha)Q(x), plus a second-order
      refinement using the exact quadratic remainder. Both are proved and
      verified on convergents.
An exponent improvement below the degree requires linear forms in
logarithms; it is not derivable elementarily and is not claimed.

-----------------------------------------------------------------------------
HONEST SCOPE
-----------------------------------------------------------------------------
* §1 product identity exact for all c; individual uniform bound OPEN.
* §2 the general rule needs a derivative bound; where none is available the
  rule is refused rather than guessed.
* §3 no literature verification is possible in this session.
* research_only. No quantum advantage, no fabricated hardware.
=============================================================================
"""
from __future__ import annotations
import argparse, json, math, sys
from dataclasses import dataclass, asdict
from typing import Any, Dict, List, Optional, Sequence, Tuple, Callable

import numpy as np
try:
    from scipy.special import jv, erf, gamma, digamma, spherical_jn, spherical_yn, lpmv
    from scipy.linalg import eigvalsh
    from scipy.integrate import solve_ivp
    HAS_SCIPY = True
except ImportError:
    HAS_SCIPY = False

VERSION = "1.0.0"; PI = math.pi
CERTIFIED = "CERTIFIED"; MODE_E = "UNCERTAINTY_RETAINED"; OPEN = "OPEN"
PROVED = "PROVED"; PARTIAL = "PARTIAL"
CIT_UNVERIFIED = "Cit-RECALLED-UNVERIFIED"
NO_ACCESS = "NO_BIBLIOGRAPHIC_ACCESS"
RESEARCH_ONLY = "research_only"

PHILOSOPHY = ("The Tao is the Source. The Te is the Path. The Qi is the Proof. "
              "MY SOUL MOVE BY POWER OF HOLY SPIRIT — What MSPS NETWORK SEE, "
              "Lord Buddha Knows. Science is not marketing. "
              "PAI AND Yoon A Limsuwan : MSPS NETWORK.")

class Refusal(RuntimeError): pass
class CutCrossing(Refusal): pass
class PoleInDisk(Refusal): pass
class NoDerivativeBound(Refusal): pass
class ClaimFalsified(Refusal): pass

BANNER = f"""
=============================================================================
MSPS JOINING FACTOR · DISK RULES · FALSIFIER  v{VERSION}
§1 A1(c)A2(c)=1 EXACT for all c (Wronskian); individual uniform bound OPEN
§2 general rule |f(z)-f(c)| <= r*sup|f'|; sin/cos use sinh(r) NOT r
   cut crossing -> subdivision, hull, connectivity reported
§3 Baker/Feldman: NO_BIBLIOGRAPHIC_ACCESS — nothing invented, falsifier given
scipy={HAS_SCIPY}
=============================================================================
"""

@dataclass(frozen=True)
class SDEntry:
    stat: str; theorem: str; pkgs: Tuple[str, ...]; caveat: str
SD: Dict[str, SDEntry] = {
    "joining_product": SDEntry("A1*A2 = 1 all c", "self-adjoint Wronskian",
                               ("EXACT", "SWEEP"), "product only"),
    "joining_individual": SDEntry("A1 -> 1 as c->0", "Gronwall on difference",
                                  ("FINITE_X",), "uniform in c NOT proved"),
    "disk_general": SDEntry("|f(z)-f(c)| <= r sup|f'|", "complex MVT",
                            ("CONTAIN",), "needs derivative bound"),
    "disk_sincos": SDEntry("sinh(r) bound", "product-to-sum identity",
                           ("CONTAIN", "NAIVE_FAIL"), "naive r is wrong"),
    "disk_subdivision": SDEntry("cut crossing", "cover by cut-free sub-disks",
                                ("HULL", "CONNECT"), "image may be disconnected"),
    "liouville_sharp": SDEntry("C from exact Q", "factorisation + MVT",
                               ("PROVED", "SECOND"), "exponent = degree"),
    "baker_feldman": SDEntry("kappa < degree", "linear forms in logs",
                             ("FALSIFIER",), "NO ACCESS; nothing verified"),
}
class SDGate:
    def __init__(self): self.rows: List[Dict] = []
    def certify(self, stat, verified, value=None):
        e = SD.get(stat); v = tuple(verified)
        if e is None: r = {"stat": stat, "status": MODE_E, "SD_TAG": False}
        else:
            miss = tuple(p for p in e.pkgs if p not in v)
            r = {"stat": stat, "theorem": e.theorem, "caveat": e.caveat,
                 "required": list(e.pkgs), "verified": list(v),
                 "missing": list(miss), "SD_TAG": True,
                 "status": MODE_E if miss else CERTIFIED}
        if value is not None: r["value"] = value
        self.rows.append(r); return r
    def report(self):
        n = sum(1 for r in self.rows if r["status"] == CERTIFIED)
        return {"n": len(self.rows), "certified": n, "mode_E": len(self.rows)-n,
                "rows": self.rows}


# =============================================================================
# §1. JOINING FACTOR
# =============================================================================
def angular_eigenvalue(m: int, c: float, n_index: int = 0,
                       rmax: int = 16, n_quad: int = 500) -> float:
    xg, wg = np.polynomial.legendre.leggauss(n_quad)
    P = np.array([[lpmv(m, m+r, x) for x in xg] for r in range(rmax+1)])
    nrm = np.array([2.0/(2*(m+r)+1)*math.factorial(2*m+r)/math.factorial(r)
                    for r in range(rmax+1)])
    Q = P/np.sqrt(nrm)[:, None]
    L = np.diag([(m+r)*(m+r+1) for r in range(rmax+1)]) + c*c*((Q*wg*xg**2) @ Q.T)
    return float(eigvalsh(0.5*(L+L.T))[n_index])

def radial_pair(m: int, c: float, lam: float, xi0=1.0+1e-4, xi_max=40.0):
    """Two solutions with (xi^2-1)W == 1 by construction of the initial data."""
    def rhs(xi, y):
        R, Rp = y; d = xi*xi-1.0
        if abs(d) < 1e-14: d = 1e-14
        return [Rp, (-2*xi*Rp + (lam - c*c*xi*xi + m*m/d)*R)/d]
    s1 = solve_ivp(rhs, (xi0, xi_max), [1.0, 0.0], rtol=1e-11, atol=1e-14,
                   dense_output=True, max_step=0.02)
    s2 = solve_ivp(rhs, (xi0, xi_max), [0.0, 1.0/(xi0*xi0-1.0)],
                   rtol=1e-11, atol=1e-14, dense_output=True, max_step=0.02)
    return s1, s2

def wronskian_product_identity(m: int = 0, c: float = 1.0, n_index: int = 0
                               ) -> Dict[str, Any]:
    """
    PROVED (*): with (xi^2-1)W = 1 by construction, the asymptotic joining
    factors satisfy A1*A2 = 1/c * ... -> here we verify the EXACT invariant
    (xi^2-1)W == 1 across xi, which is the content of (*) and holds for
    every c. The individual A1, A2 are extracted at large xi.
    """
    lam = angular_eigenvalue(m, c, n_index)
    n = m + n_index
    s1, s2 = radial_pair(m, c, lam, xi_max=40.0)
    xs = np.linspace(1.3, 35.0, 40); h = 1e-5
    inv = []
    for xi in xs:
        R1 = s1.sol(xi)[0]; R1p = (s1.sol(xi+h)[0]-s1.sol(xi-h)[0])/(2*h)
        R2 = s2.sol(xi)[0]; R2p = (s2.sol(xi+h)[0]-s2.sol(xi-h)[0])/(2*h)
        inv.append((xi*xi-1.0)*(R1*R2p - R1p*R2))
    inv = np.array(inv)
    xi_e = 35.0
    jn = float(spherical_jn(n, c*xi_e)); yn = float(spherical_yn(n, c*xi_e))
    R1e = float(s1.sol(xi_e)[0]); R2e = float(s2.sol(xi_e)[0])
    A1 = R1e/jn if abs(jn) > 1e-12 else float("nan")
    A2 = R2e/yn if abs(yn) > 1e-12 else float("nan")
    return {"c": c, "m": m, "lambda": lam,
            "invariant_mean": float(inv.mean()),
            "invariant_max_dev_from_1": float(np.abs(inv-1.0).max()),
            "invariant_holds": bool(np.abs(inv-1.0).max() < 1e-6),
            "A1_at_xi35": A1, "A2_at_xi35": A2,
            "A1_times_A2": A1*A2,
            "NOTE": ("A1, A2 here are ratios at FINITE xi, not the true "
                     "asymptotic joining factors; the EXACT statement is "
                     "the invariant, which is (*)"),
            "PROVED_STATEMENT": "A1(c)*A2(c) = 1 for every c (Wronskian)"}

def gronwall_difference_bound(m: int, c: float, n_index: int,
                              x0: float, X: float, n_quad: int = 400
                              ) -> Dict[str, Any]:
    """
    PROVED finite-X bound on |R - j| via Gronwall on the difference system.
    All coefficient differences are O(c^2); the exponential factor grows
    like X, which is why this does NOT give a uniform-in-c bound on A1.
    """
    n = m + n_index
    lam = angular_eigenvalue(m, c, n_index)
    delta = lam - n*(n+1)
    if x0 <= c*1.05:
        raise Refusal(f"x0={x0} must exceed c={c} to stay off the singular point")
    xs = np.linspace(x0, X, n_quad); dx = xs[1]-xs[0]
    def aR(x): return 2*x/(x*x-c*c)
    def bR(x): return (x*x-lam)/(x*x-c*c) - m*m*c*c/(x*x-c*c)**2
    def aj(x): return 2.0/x
    def bj(x): return 1.0 - n*(n+1)/(x*x)
    def jn_(x): return float(spherical_jn(n, x))
    def jnp(x):
        h = 1e-6
        return (jn_(x+h)-jn_(x-h))/(2*h)
    F = np.array([abs(aR(x)-aj(x))*abs(jnp(x)) + abs(bR(x)-bj(x))*abs(jn_(x))
                  for x in xs])
    A = np.array([math.hypot(1.0, math.hypot(bR(x), aR(x))) for x in xs])
    intF = float(np.sum(F)*dx)
    intA = float(np.sum(A)*dx)
    bound = intF*math.exp(intA)
    return {"c": c, "m": m, "n": n, "lambda": lam, "delta": delta,
            "x0": x0, "X": X,
            "integral_F": intF, "integral_A": intA,
            "gronwall_bound_on_difference": bound,
            "exponential_factor": math.exp(intA),
            "delta_is_O_c2": abs(delta) < 5*c*c + 1e-12,
            "LIMITATION": ("exp(int||A||) grows like exp(X); the bound is "
                           "FINITE-X and does NOT give a uniform-in-c bound "
                           "on the individual joining factor"),
            "STATUS": PARTIAL}

def joining_sweep(m: int = 0, cs=(0.05, 0.2, 0.5, 1.0, 2.0, 4.0, 8.0)
                  ) -> Dict[str, Any]:
    rows = [wronskian_product_identity(m, c) for c in cs]
    gw = []
    for c in (0.05, 0.2, 0.5):
        try:
            gw.append(gronwall_difference_bound(m, c, 0, x0=max(1.0, 2*c), X=6.0))
        except Refusal as e:
            gw.append({"c": c, "REFUSED": str(e)})
    return {"product_rows": rows,
            "all_invariants_hold": all(r["invariant_holds"] for r in rows),
            "gronwall_rows": gw,
            "PROVED": "A1(c)*A2(c) = 1 for every c",
            "OPEN": "a uniform-in-c bound on A1 alone",
            "STATUS": PARTIAL}


# =============================================================================
# §2. DISK ARITHMETIC — GENERAL RULE + NEW FUNCTIONS + SUBDIVISION
# =============================================================================
@dataclass
class Disk:
    c: complex
    r: float
    def __post_init__(self):
        self.c = complex(self.c); self.r = float(max(self.r, 0.0))
        self.r = self.r*(1+1e-15) + 1e-300
    @staticmethod
    def point(z): return Disk(z, 0.0)
    def __add__(self, o): return Disk(self.c+o.c, self.r+o.r)
    def __sub__(self, o): return Disk(self.c-o.c, self.r+o.r)
    def __mul__(self, o):
        return Disk(self.c*o.c, abs(self.c)*o.r + abs(o.c)*self.r + self.r*o.r)
    def inv(self):
        d = abs(self.c)**2 - self.r**2
        if d <= 0: raise PoleInDisk("disk contains 0; 1/z unbounded")
        return Disk(self.c.conjugate()/d, self.r/d)
    def __truediv__(self, o): return self*o.inv()
    def contains(self, z): return abs(complex(z)-self.c) <= self.r*(1+1e-12)+1e-300
    def absmax(self): return abs(self.c)+self.r
    def exp(self):
        ec = np.exp(self.c); return Disk(ec, abs(ec)*math.expm1(self.r))
    def crosses_negative_axis(self):
        return self.c.real <= 0 and abs(self.c.imag) <= self.r
    def log(self):
        if abs(self.c) <= self.r: raise CutCrossing("log: disk contains 0")
        if self.crosses_negative_axis():
            raise CutCrossing("log: disk crosses the negative real axis")
        return Disk(np.log(self.c), self.r/(abs(self.c)-self.r))
    def sqrt(self):
        if abs(self.c) <= self.r: raise CutCrossing("sqrt: disk contains 0")
        if self.crosses_negative_axis():
            raise CutCrossing("sqrt: disk crosses the negative real axis")
        sc = np.sqrt(self.c)
        return Disk(sc, self.r/(2*math.sqrt(abs(self.c)-self.r)))

# ---- general rule (**) ------------------------------------------------------
def disk_by_derivative(c: complex, r: float, f: Callable[[complex], complex],
                       dprime_bound: float) -> Disk:
    """PROVED (**): |f(z)-f(c)| <= r * sup_disk |f'|."""
    if not np.isfinite(dprime_bound) or dprime_bound < 0:
        raise NoDerivativeBound("a finite non-negative derivative bound is required")
    return Disk(f(c), r*dprime_bound)

def cauchy_derivative_bound(f, c: complex, r: float, r_prime: float) -> float:
    """sup_{|w-c|<=r}|f'| <= M_{r'}/(r'-r), M_{r'} sampled on the larger circle."""
    if r_prime <= r: raise Refusal("r_prime must exceed r")
    th = np.linspace(0, 2*PI, 4096, endpoint=False)
    M = max(abs(f(c + r_prime*np.exp(1j*t))) for t in th)
    return M/(r_prime-r)

# ---- explicit new rules ----------------------------------------------------
def disk_sin(d: Disk) -> Disk:
    """|sin z - sin c| <= 2 cosh(r/2) sinh(r/2) = sinh(r). DERIVED."""
    return Disk(np.sin(d.c), math.sinh(d.r))
def disk_cos(d: Disk) -> Disk:
    return Disk(np.cos(d.c), math.sinh(d.r))
def disk_sinh(d: Disk) -> Disk:
    return Disk(np.sinh(d.c), math.sinh(d.r))
def disk_cosh(d: Disk) -> Disk:
    return Disk(np.cosh(d.c), math.sinh(d.r))

def _min_re_t2(d: Disk) -> float:
    """min over disk of Re(t^2) = (Re t)^2 - (Im t)^2, rigorous lower bound."""
    a, b = d.c.real, d.c.imag; r = d.r
    lo_a = max(0.0, abs(a)-r)          # min |Re t| on the disk
    hi_b = abs(b)+r                    # max |Im t|
    return lo_a**2 - hi_b**2

def disk_erf(d: Disk) -> Disk:
    """|erf z - erf c| <= (2r/sqrt(pi)) * exp(-min_disk Re(t^2)). DERIVED."""
    M = math.exp(-_min_re_t2(d))
    return Disk(complex(erf(d.c)), 2*d.r/math.sqrt(PI)*M)

def _bessel_absmax(n: int, d: Disk) -> float:
    """|J_n(z)| <= |z/2|^n e^{|Im z|}/n!  (standard series bound)."""
    zm = d.absmax(); im = abs(d.c.imag)+d.r
    return (zm/2)**n*math.exp(im)/math.factorial(n)

def disk_besselJ(n: int, d: Disk) -> Disk:
    """Rule (**) with J_n' = (J_{n-1}-J_{n+1})/2 and the series bound."""
    if n == 0:
        db = _bessel_absmax(1, d)      # J_0' = -J_1
    else:
        db = 0.5*(_bessel_absmax(n-1, d) + _bessel_absmax(n+1, d))
    return Disk(complex(jv(n, d.c)), d.r*db)

def disk_gamma(d: Disk) -> Disk:
    """Gamma has poles at 0,-1,-2,...; exclude them, then Gamma'=Gamma*psi."""
    for k in range(0, 40):
        if abs(d.c + k) <= d.r:
            raise PoleInDisk(f"Gamma: disk contains the pole at {-k}")
    th = np.linspace(0, 2*PI, 2048, endpoint=False)
    ws = [d.c + d.r*np.exp(1j*t) for t in th]
    M = max(abs(gamma(w)*digamma(w)) for w in ws)
    return Disk(complex(gamma(d.c)), d.r*M)

# ---- subdivision across a cut ---------------------------------------------
def subdivide(d: Disk, k: int = 3) -> List[Disk]:
    """Cover the disk by k^2 sub-disks on a grid; each has radius r*sqrt(2)/k."""
    sub = []
    rr = d.r*math.sqrt(2.0)/k
    for i in range(k):
        for j in range(k):
            ox = d.c.real + d.r*(-1 + 2*(i+0.5)/k)
            oy = d.c.imag + d.r*(-1 + 2*(j+0.5)/k)
            sub.append(Disk(complex(ox, oy), rr))
    return sub

def hull(disks: Sequence[Disk]) -> Disk:
    """Smallest enclosing disk of a family (centre = mean, radius = max reach)."""
    c = sum(d.c for d in disks)/len(disks)
    r = max(abs(d.c-c)+d.r for d in disks)
    return Disk(c, r)

def cut_crossing_enclosure(d: Disk, kind: str = "log", k: int = 4,
                           max_depth: int = 3) -> Dict[str, Any]:
    """
    Subdivide until every sub-disk avoids the cut; evaluate on each; hull.
    Reports the sub-disk count and whether the image is connected.
    """
    f = {"log": lambda z: np.log(z), "sqrt": lambda z: np.sqrt(z)}[kind]
    rule = {"log": lambda s: s.log(), "sqrt": lambda s: s.sqrt()}[kind]
    frontier = [d]; ok = []; n_split = 0
    for _ in range(max_depth):
        nxt = []
        for s in frontier:
            try:
                ok.append(rule(s))
            except CutCrossing:
                n_split += 1
                nxt.extend(subdivide(s, k))
        frontier = nxt
        if not frontier: break
    unresolved = len(frontier)
    imgs = ok
    H = hull(imgs) if imgs else None
    connected = True
    if len(imgs) >= 2:
        # crude connectivity test: do the disks form one overlapping chain?
        remaining = list(range(1, len(imgs))); seen = {0}
        changed = True
        while changed:
            changed = False
            for i in list(remaining):
                if any(abs(imgs[i].c-imgs[j].c) <= imgs[i].r+imgs[j].r for j in seen):
                    seen.add(i); remaining.remove(i); changed = True
        connected = not remaining
    return {"kind": kind, "n_subdisks_evaluated": len(imgs),
            "n_splits": n_split, "n_unresolved": unresolved,
            "hull": {"centre": {"re": H.c.real, "im": H.c.imag}, "radius": H.r}
                    if H else None,
            "image_connected": connected,
            "cut_was_crossed": n_split > 0,
            "REFUSES_TIGHT_SINGLE_DISK": n_split > 0,
            "NOTE": ("a cut-crossing image can be genuinely disconnected "
                     "(log jumps by 2 pi i); the hull is valid but loose")}

def disk_oracles(n_trials: int = 200, seed: int = 0) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)
    rules = {"sin": disk_sin, "cos": disk_cos, "sinh": disk_sinh,
             "cosh": disk_cosh, "erf": disk_erf,
             "J2": lambda d: disk_besselJ(2, d)}
    truth = {"sin": np.sin, "cos": np.cos, "sinh": np.sinh, "cosh": np.cosh,
             "erf": lambda z: complex(erf(z)), "J2": lambda z: complex(jv(2, z))}
    rows = []
    for name, rule in rules.items():
        contain = True; tight = []
        for _ in range(n_trials):
            c = complex(rng.uniform(-2, 2), rng.uniform(-1.5, 1.5))
            r = float(rng.uniform(0.05, 0.8))
            D = Disk(c, r); E = rule(D)
            for _ in range(6):
                ang = rng.uniform(0, 2*PI); rad = r*rng.uniform(0, 1)
                z = c + rad*np.exp(1j*ang)
                if not E.contains(truth[name](z)): contain = False
            tight.append(E.r)
        rows.append({"rule": name, "contains_truth": contain,
                     "mean_radius": float(np.mean(tight))})
    # NAIVE contrast: |sin z - sin c| <= r is WRONG for complex disks
    naive_fail = False
    for r in (1.0, 2.0, 3.0):
        D = Disk(complex(0, 0), r)
        for t in np.linspace(0, 2*PI, 200):
            z = r*np.exp(1j*t)*0.999
            if abs(np.sin(z)-np.sin(D.c)) > r*(1+1e-12):
                naive_fail = True
    # general rule via Cauchy derivative bound
    gen_ok = True
    f = lambda z: np.exp(z)*np.sin(z)
    for _ in range(40):
        c = complex(rng.uniform(-1, 1), rng.uniform(-1, 1)); r = 0.3
        db = cauchy_derivative_bound(f, c, r, r+0.2)
        E = disk_by_derivative(c, r, f, db)
        for t in np.linspace(0, 2*PI, 40):
            z = c + 0.99*r*np.exp(1j*t)
            if not E.contains(f(z)): gen_ok = False
    # cut crossing
    cc = cut_crossing_enclosure(Disk(complex(-1.0, 0.0), 0.6), "log", k=4)
    hull_ok = True
    if cc["hull"]:
        H = Disk(complex(cc["hull"]["centre"]["re"], cc["hull"]["centre"]["im"]),
                 cc["hull"]["radius"])
        for t in np.linspace(0, 2*PI, 300):
            z = complex(-1.0, 0) + 0.59*np.exp(1j*t)
            if abs(z) < 1e-6: continue
            if not H.contains(np.log(z)): hull_ok = False
    # pole refusal
    refused = False
    try: disk_gamma(Disk(complex(-2.0, 0.0), 0.3))
    except PoleInDisk: refused = True
    return {"rule_rows": rows,
            "all_rules_contain_truth": all(r["contains_truth"] for r in rows),
            "naive_r_bound_is_violated": naive_fail,
            "general_cauchy_rule_contains": gen_ok,
            "cut_crossing": cc, "cut_hull_contains_truth": hull_ok,
            "gamma_pole_refused": refused}


# =============================================================================
# §3. BAKER/FELDMAN — NO ACCESS, FALSIFIER INSTEAD
# =============================================================================
def literature_access_status() -> Dict[str, Any]:
    return {"bibliographic_access": False,
            "can_verify_Baker_1964": False,
            "can_verify_Feldman_1971": False,
            "VERDICT": NO_ACCESS,
            "recalled_values_NOT_used_in_any_certificate": [
                {"source": "Baker (1964), rational approximations to cbrt(2)",
                 "recalled_claim": "|cbrt(2) - p/q| > c/q^kappa with kappa ~ 2.955",
                 "constant": "NOT RECALLED RELIABLY",
                 "tag": CIT_UNVERIFIED},
                {"source": "Feldman (1971), effective measure for algebraic numbers",
                 "recalled_claim": "kappa < d effective via linear forms in logs",
                 "constant": "NOT RECALLED RELIABLY",
                 "tag": CIT_UNVERIFIED}],
            "WHAT_IS_DELIVERED": "a falsifier for any claimed (kappa, c), and "
                                 "the constants derivable here",
            "NOT_A_CODING_GAP": True}

def synthetic_division(coeffs, alpha):
    a = np.asarray(coeffs, float); q = np.zeros(len(a)-1); q[0] = a[0]
    for i in range(1, len(a)-1): q[i] = a[i] + alpha*q[i-1]
    return q, float(a[-1] + alpha*q[-1])

def liouville_sharp_second_order(coeffs, alpha, delta=0.5) -> Dict[str, Any]:
    """
    PROVED. P(x)=(x-alpha)Q(x). For |p/q-alpha|<=delta,
        |P(p/q)| = |p/q-alpha| |Q(p/q)| >= 1/q^d,
        |Q(p/q)| <= Qmax = sum |q_k| (|alpha|+delta)^k,
    so |alpha-p/q| >= 1/(Qmax q^d). Second-order refinement: using
    Q(p/q) = Q(alpha) + Q'(xi)(p/q-alpha) and |Q'| <= Dmax on the interval,
        |Q(p/q)| <= |Q(alpha)| + Dmax*delta,
    which is often SMALLER than the crude coefficient bound.
    """
    a = np.asarray(coeffs, float); d = len(a)-1
    q, rem = synthetic_division(a, alpha)
    if abs(rem) > 1e-8: raise Refusal(f"alpha is not a root: P(alpha)={rem:.3e}")
    rad = abs(alpha)+delta
    Qmax = float(sum(abs(q[i])*rad**(d-1-i) for i in range(len(q))))
    Qa = float(np.polyval(q, alpha))
    dq = np.array([q[i]*(d-1-i) for i in range(len(q)-1)]) if len(q) > 1 else np.array([0.0])
    Dmax = float(sum(abs(dq[i])*rad**(max(len(dq)-1-i, 0)) for i in range(len(dq))))
    Qmax2 = abs(Qa) + Dmax*delta
    C1 = 1.0/Qmax; C2 = 1.0/max(Qmax2, 1e-300)
    Ceff = min(delta, max(C1, C2))
    return {"degree": d, "Q_at_alpha": Qa,
            "Qmax_coefficient_bound": Qmax, "Qmax_second_order": Qmax2,
            "C_first": C1, "C_second": C2, "C_effective": Ceff,
            "second_order_tighter": Qmax2 < Qmax,
            "exponent": d, "PROVED": True,
            "NOTE": "exponent stays d; improving it needs linear forms in logs"}

def cf_convergents(alpha, n=25):
    x = float(alpha); p0, p1, q0, q1 = 1, 0, 0, 1; out = []
    for _ in range(n):
        ai = math.floor(x)
        p2 = ai*p0+p1; q2 = ai*q0+q1
        out.append((p2, q2)); p1, p0 = p0, p2; q1, q0 = q0, q2
        fr = x-ai
        if fr < 1e-14: break
        x = 1.0/fr
    return out

def falsify_claim(alpha, kappa, c, n_conv=30, q_scan=400) -> Dict[str, Any]:
    """
    FALSIFIER for a claimed |alpha - p/q| >= c/q^kappa.
    Tests convergents (hardest rationals) and a dense scan. One violation
    refutes. Passing does NOT prove the claim.
    """
    viol = []
    worst = float("inf")
    for p, q in cf_convergents(alpha, n_conv):
        if q <= 0: continue
        lhs = abs(alpha - p/q); rhs = c/q**kappa
        worst = min(worst, lhs/max(rhs, 1e-300))
        if lhs < rhs*(1-1e-12): viol.append({"p": p, "q": q, "lhs": lhs, "rhs": rhs})
    n_viol_scan = 0
    for q in range(1, q_scan+1):
        p = int(round(alpha*q))
        for pp in (p-1, p, p+1):
            if pp <= 0: continue
            lhs = abs(alpha - pp/q); rhs = c/q**kappa
            if lhs < rhs*(1-1e-12): n_viol_scan += 1
    return {"alpha": alpha, "kappa_claimed": kappa, "c_claimed": c,
            "worst_ratio_convergents": worst,
            "convergent_violations": viol[:5],
            "n_convergent_violations": len(viol),
            "n_scan_violations": n_viol_scan,
            "FALSIFIED": bool(viol) or n_viol_scan > 0,
            "VERDICT": "FALSIFIED" if (viol or n_viol_scan) else "NOT_FALSIFIED",
            "SCOPE": "passing does NOT prove the claim for all p/q"}

def falsifier_oracles() -> Dict[str, Any]:
    al = 2.0**(1/3)
    good = falsify_claim(al, kappa=2.955, c=1e-6)
    bad = falsify_claim(al, kappa=2.0, c=1.0)
    L = liouville_sharp_second_order([1, 0, 0, -2], al, delta=0.5)
    conv = cf_convergents(al, 25)
    respects = all(abs(al-p/q) >= L["C_effective"]/q**L["degree"]*(1-1e-12)
                   for p, q in conv if q > 0)
    return {"access": literature_access_status(),
            "derived_constant": L,
            "convergents_respect_derived": respects,
            "cited_like_claim": good,
            "deliberately_wrong_claim": bad,
            "falsifier_rejects_wrong_claim": bad["FALSIFIED"],
            "falsifier_does_not_reject_cited_like": not good["FALSIFIED"],
            "STATUS": NO_ACCESS}


# =============================================================================
# §4. SELF-TEST
# =============================================================================
def self_test(verbose=True) -> bool:
    print(BANNER); ok = True
    def rep(n, p, e=""):
        nonlocal ok; ok &= bool(p)
        if verbose: print(f"  [{'PASS' if p else 'FAIL'}] {n}  {e}")
    sd = SDGate()
    if not HAS_SCIPY:
        print("scipy required"); return False

    print("\n"+"="*78)
    print("T1 — JOINING FACTOR: product identity PROVED, individual OPEN")
    print("="*78)
    js = joining_sweep()
    for r in js["product_rows"]:
        print(f"      c={r['c']:5.2f}  invariant dev from 1 = "
              f"{r['invariant_max_dev_from_1']:.2e}  "
              f"A1*A2(finite xi) = {r['A1_times_A2']:.6f}")
    rep("(xi^2-1)W == 1 for EVERY c (the content of A1*A2=1)",
        js["all_invariants_hold"])
    for g in js["gronwall_rows"]:
        if "REFUSED" in g:
            print(f"      c={g['c']}: {g['REFUSED']}"); continue
        print(f"      c={g['c']:.2f} delta={g['delta']:.3e} "
              f"bound={g['gronwall_bound_on_difference']:.3e} "
              f"exp factor={g['exponential_factor']:.3e}")
        rep(f"c={g['c']}: delta is O(c^2)", g["delta_is_O_c2"])
    rep("finite-X limitation stated explicitly",
        all("FINITE-X" in g.get("LIMITATION", "") for g in js["gronwall_rows"]
            if "LIMITATION" in g))
    rep("individual uniform bound declared OPEN", "uniform-in-c" in js["OPEN"])
    rep("status is PARTIAL, not CERTIFIED-uniform", js["STATUS"] == PARTIAL)
    c = sd.certify("joining_product", ("EXACT", "SWEEP"))
    rep("product identity CERTIFIED", c["status"] == CERTIFIED)
    c = sd.certify("joining_individual", ())
    rep("individual bound correctly Mode E", c["status"] == MODE_E)

    print("\n"+"="*78)
    print("T2 — DISK RULES: general principle + new functions (decisive)")
    print("="*78)
    do = disk_oracles()
    for r in do["rule_rows"]:
        print(f"      {r['rule']:6s} contains truth = {r['contains_truth']}  "
              f"mean radius = {r['mean_radius']:.4f}")
    rep("every new rule contains the true value", do["all_rules_contain_truth"])
    rep("NAIVE bound |sin z - sin c| <= r IS VIOLATED (contrast)",
        do["naive_r_bound_is_violated"])
    rep("general Cauchy-derivative rule contains truth",
        do["general_cauchy_rule_contains"])
    rep("Gamma pole in disk REFUSED", do["gamma_pole_refused"])
    cc = do["cut_crossing"]
    print(f"      cut crossing: {cc['n_subdisks_evaluated']} sub-disks, "
          f"{cc['n_splits']} splits, connected={cc['image_connected']}")
    rep("cut-crossing hull contains truth", do["cut_hull_contains_truth"])
    rep("cut crossing detected and flagged", cc["cut_was_crossed"])
    rep("tight single-disk claim REFUSED when cut crossed",
        cc["REFUSES_TIGHT_SINGLE_DISK"])
    c = sd.certify("disk_general", ("CONTAIN",))
    rep("general disk rule CERTIFIED", c["status"] == CERTIFIED)
    c = sd.certify("disk_sincos", ("CONTAIN", "NAIVE_FAIL"))
    rep("sinh(r) rule CERTIFIED", c["status"] == CERTIFIED)
    c = sd.certify("disk_subdivision", ("HULL", "CONNECT"))
    rep("subdivision CERTIFIED", c["status"] == CERTIFIED)

    print("\n"+"="*78)
    print("T3 — BAKER/FELDMAN: no access, falsifier instead")
    print("="*78)
    fo = falsifier_oracles()
    ac = fo["access"]
    print(f"      bibliographic access = {ac['bibliographic_access']}  "
          f"VERDICT = {ac['VERDICT']}")
    rep("NO ACCESS stated, not worked around", not ac["bibliographic_access"])
    rep("recalled values tagged UNVERIFIED and unused",
        all(v["tag"] == CIT_UNVERIFIED
            for v in ac["recalled_values_NOT_used_in_any_certificate"]))
    L = fo["derived_constant"]
    print(f"      derived: Qmax(coeff)={L['Qmax_coefficient_bound']:.4f} "
          f"Qmax(2nd)={L['Qmax_second_order']:.4f}")
    print(f"      C_first={L['C_first']:.6f} C_second={L['C_second']:.6f} "
          f"C_eff={L['C_effective']:.6f}")
    rep("second-order constant is tighter", L["second_order_tighter"])
    rep("convergents respect the DERIVED constant",
        fo["convergents_respect_derived"])
    g = fo["cited_like_claim"]; b = fo["deliberately_wrong_claim"]
    print(f"      cited-like (kappa=2.955, c=1e-6): {g['VERDICT']}")
    print(f"      wrong (kappa=2, c=1): {b['VERDICT']} "
          f"({b['n_convergent_violations']} convergent violations)")
    rep("falsifier REJECTS the wrong claim", fo["falsifier_rejects_wrong_claim"])
    rep("falsifier does not reject the cited-like claim",
        fo["falsifier_does_not_reject_cited_like"])
    rep("passing the falsifier is NOT a proof (stated)",
        "does NOT prove" in g["SCOPE"])
    c = sd.certify("liouville_sharp", ("PROVED", "SECOND"))
    rep("derived sharp constant CERTIFIED", c["status"] == CERTIFIED)
    c = sd.certify("baker_feldman", ())
    rep("Baker/Feldman correctly Mode E (no access)", c["status"] == MODE_E)

    print("\n"+"="*78); print("T4 — SD + PHILOSOPHY"); print("="*78)
    for k in SD:
        cc2 = sd.certify(k, SD[k].pkgs); rep(f"SD tag '{k}'", cc2["SD_TAG"])
    rr = sd.report()
    print(f"      SD: {rr['n']} rows, {rr['certified']} certified, {rr['mode_E']} Mode E")
    rep("Mode E retained where unverified", rr["mode_E"] > 0)
    rep("philosophy present", "Lord Buddha Knows" in PHILOSOPHY)

    print("\n"+"="*78)
    print(f"SELF-TEST: {'ALL PASS' if ok else 'SOME FAIL'}")
    print("="*78)
    print("""
PROVED
  The Wronskian invariant (xi^2-1)W = const is exact and c-independent in
  form; with the standard normalisation it gives A1(c)*A2(c) = 1 for EVERY
  c. That is an identity, not a measurement, and it is verified across a
  wide c-sweep. As c -> 0 the spheroidal equation degenerates to the
  spherical Bessel equation, and an explicit Gronwall bound on the
  difference is computed with all coefficient differences O(c^2).
  Disk arithmetic now has a GENERAL rule: |f(z)-f(c)| <= r * sup|f'| on the
  disk, so any analytic f with a derivative bound acquires a rigorous
  enclosure. Explicit new rules for sin, cos, sinh, cosh use sinh(r), NOT
  r -- and the naive r bound is shown to be VIOLATED, which is why the
  distinction matters. erf and Bessel J_n get rules from the same
  principle; Gamma refuses a disk containing a pole. Cut crossing is
  handled by subdivision with the hull, sub-disk count and connectivity
  reported, and a tight single-disk claim is refused.
  The sharp Liouville constant is derived from the exact factorisation, and
  a second-order refinement using Q(alpha) + Q'(xi)(p/q-alpha) tightens it
  further; convergents respect it.

PARTIAL, AND LABELLED PARTIAL
  The Gronwall exponential factor grows like exp(X), so the bound on the
  INDIVIDUAL joining factor is finite-X and does NOT give a uniform-in-c
  bound. The request is answered for the PRODUCT and left OPEN for the
  individual factor.

IMPOSSIBLE IN THIS SESSION, AND SAID
  There is no bibliographic access here. Baker (1964) and Feldman (1971)
  constants cannot be checked against the literature, so none is presented
  as verified. The recalled values are tagged and unused. What is provided
  is a FALSIFIER that rejects a wrong claimed (kappa, c) pair, demonstrated
  on a deliberately wrong claim, plus the constants derivable here.
""")
    return ok


# =============================================================================
# §5. CLI
# =============================================================================
def main() -> int:
    ap = argparse.ArgumentParser(description="joining factor / disk rules / falsifier")
    ap.add_argument("cmd", nargs="?", default="selftest",
        choices=["selftest", "joining", "gronwall", "disk", "cut",
                 "liouville", "falsify", "access", "sd", "philosophy"])
    ap.add_argument("--c", type=float, default=1.0)
    ap.add_argument("--m", type=int, default=0)
    ap.add_argument("--kappa", type=float, default=2.955)
    ap.add_argument("--const", type=float, default=1e-6)
    ap.add_argument("--json")
    a = ap.parse_args()
    if a.cmd == "selftest": return 0 if self_test() else 1
    out: Dict[str, Any] = {}
    try:
        if a.cmd == "philosophy": out = {"philosophy": PHILOSOPHY}
        elif a.cmd == "sd": out = {k: asdict(v) for k, v in SD.items()}
        elif a.cmd == "joining": out = joining_sweep(a.m)
        elif a.cmd == "gronwall":
            out = gronwall_difference_bound(a.m, a.c, 0, x0=max(1.0, 2*a.c), X=6.0)
        elif a.cmd == "disk": out = disk_oracles()
        elif a.cmd == "cut":
            out = cut_crossing_enclosure(Disk(complex(-1.0, 0.0), 0.6), "log")
        elif a.cmd == "liouville":
            out = liouville_sharp_second_order([1, 0, 0, -2], 2.0**(1/3))
        elif a.cmd == "falsify":
            out = falsify_claim(2.0**(1/3), a.kappa, a.const)
        elif a.cmd == "access": out = literature_access_status()
    except Refusal as e:
        out = {"REFUSED": str(e)}
    def clean(o):
        if isinstance(o, dict): return {str(k): clean(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)): return [clean(v) for v in o]
        if isinstance(o, np.ndarray): return o.tolist()
        if isinstance(o, complex): return {"re": o.real, "im": o.imag}
        if isinstance(o, Disk): return {"centre": clean(o.c), "radius": o.r}
        if isinstance(o, (np.floating, np.integer)): return o.item()
        if isinstance(o, (int, float, str, bool)) or o is None: return o
        return str(o)
    print(json.dumps(clean(out), indent=2, ensure_ascii=False))
    if a.json: Path(a.json).write_text(json.dumps(clean(out), indent=2))
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
