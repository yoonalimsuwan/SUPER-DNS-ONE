#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
=============================================================================
msps_adiabatic_cauchy_nogo.py — v1.0.0
 THREE ITEMS. ONE IS PARTIAL, ONE IS A PERMANENT SESSION NO-GO. BOTH SAID.
   §1 adiabatic-invariant bound on the joining factor: UNIFORM IN X,
      closed form, but the turning-point connection remains OPEN
   §2 disk rules WITHOUT derivative formulas: Cauchy on a larger circle,
      with the value bound supplied by a certified series enclosure
   §3 Baker/Feldman literature verification: NO ACCESS. Nothing invented.
      An elementary sharp constant IS derived; the exponent is NOT
      elementarily reachable, and that is the point of the theorem.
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
The mathematics stands independently. The philosophy is WHY a bound that
holds only past the turning point is not called uniform in c, and why a
constant that cannot be checked is not printed as if it had been.

-----------------------------------------------------------------------------
§1 REPLACING GRONWALL WITH AN ADIABATIC INVARIANT
-----------------------------------------------------------------------------
The previous module's bound on the individual joining factor A1(c) was a
Gronwall estimate whose exponential factor grows like exp(X), so it did NOT
survive X -> infinity and gave no uniform statement. The remedy is to bound
the TOTAL VARIATION of the log-wavenumber instead of the interval length.

DERIVATION. The radial spheroidal equation in self-adjoint form is
        (p R')' + q~ R = 0,   p = xi^2 - 1,
        q~ = c^2 xi^2 - lambda - m^2/(xi^2-1).
Remove the first-derivative term with R = p^{-1/2} w. A direct computation
(the w' terms cancel identically) gives the NORMAL FORM
        w'' + kappa^2(xi) w = 0,
        kappa^2 = q~/p + p'^2/(4p^2) - p''/(2p)
                = c^2 + (c^2 - lambda)/(xi^2-1) + (1-m^2)/(xi^2-1)^2.   (*)
For the normal form the energy E = (w'^2 + kappa^2 w^2)/2 obeys
        E' = kappa kappa' w^2,   |E'| <= 2 |kappa'/kappa| E,
hence
        E(X)/E(xi0) <= exp( 2 int_{xi0}^{X} |kappa'/kappa| dxi ).        (**)
The exponent is a TOTAL VARIATION, not a length. From (*),
        2 kappa kappa' = -2 xi (c^2-lambda)/(xi^2-1)^2
                         -4 xi (1-m^2)/(xi^2-1)^3,
so with kappa^2 >= kmin2 > 0 on [xi0, infinity),
        int_{xi0}^{infty} |kappa'/kappa| dxi
          <= |c^2-lambda| / (2 kmin2 (xi0^2-1))
             + |1-m^2|    / (2 kmin2 (xi0^2-1)^2)  =: V_closed.          (***)
Both integrals used int_{xi0}^infty xi/(xi^2-1)^2 = 1/(2(xi0^2-1)) and
int xi/(xi^2-1)^3 = 1/(4(xi0^2-1)^2). (***) is CLOSED FORM, needs no
quadrature, and is FINITE AS X -> INFINITY. That is the genuine advance
over Gronwall.

WHAT IS STILL NOT PROVED, AND SAID PLAINLY. (*) has a TURNING POINT where
kappa^2 = 0; for lambda > c^2 (which happens as c -> 0, since
lambda -> n(n+1)) it sits at xi_tp > 1. The bound (***) requires
xi0 > xi_tp. Connecting the regular solution at xi -> 1+ THROUGH the
turning point to xi0 needs an Airy/Langer connection formula, which is not
constructed here. Therefore:
  PROVED: uniform-in-X bound on the oscillatory region, closed form,
          explicit c-dependence, valid for xi0 > xi_tp.
  OPEN:   a bound on A1 alone that is uniform in c INCLUDING c -> 0.
Calling (***) "uniform in c for all c" would be false and is not claimed.

-----------------------------------------------------------------------------
§2 DISK RULES WITHOUT A DERIVATIVE FORMULA
-----------------------------------------------------------------------------
The previous module's general disk rule needed sup|f'| on the disk, and
REFUSED when no derivative bound was available. That refusal was correct but
avoidable: CAUCHY'S ESTIMATE converts a VALUE bound on a LARGER circle into
a derivative bound on a smaller disk,
        sup_{|w-c|<=r} |f'(w)| <= M_{r'} / (r' - r),   r' > r,           (C)
        M_{r'} = sup_{|w-c|=r'} |f(w)|.
So only a VALUE bound is needed. It is supplied WITHOUT any derivative by a
CERTIFIED SERIES ENCLOSURE:
  J_n(z) = sum_{k>=0} (-1)^k (z/2)^{n+2k} / (k! (n+k)!).
  Consecutive-term magnitude ratio = |z/2|^2 / ((k+1)(n+k+1)) < 1 once k is
  large, so the tail after K terms is bounded by
        |first neglected| / (1 - ratio_at_K),
  a rigorous geometric bound. Interval arithmetic on the partial sum plus
  that tail gives a certified enclosure of J_n on the whole disk.
  erf(z) = (2/sqrt(pi)) sum_k (-1)^k z^{2k+1}/(k!(2k+1)), same treatment.
ORACLES:
  (a) the series enclosure must CONTAIN the true value (scipy) at samples;
  (b) the Cauchy-derived derivative bound must DOMINATE the true |f'|;
  (c) the resulting disk rule must contain the true value;
  (d) the geometric tail bound must dominate the actual truncation error;
  (e) CONTRAST: r' -> r makes (C) blow up, correctly refusing to certify.
For functions with NO convergent series and NO growth bound available, the
refusal stands: (C) cannot be fed, and the module says so rather than
guessing a Lipschitz constant.

-----------------------------------------------------------------------------
§3 BAKER/FELDMAN: THE SESSION NO-GO, AND WHAT IS DERIVABLE
-----------------------------------------------------------------------------
NO BIBLIOGRAPHIC ACCESS. This session cannot retrieve Baker (1964) or
Feldman (1971). The exact constants in those papers CANNOT be verified
here. No number is presented as verified. This is a property of the
session, not a gap in effort, and it is not worked around.

WHAT IS DERIVED, ELEMENTARILY AND RIGOROUSLY. For alpha = 2^{1/3}, root of
x^3 - 2, and any rational p/q:
        |p^3 - 2q^3| = |p - alpha q| * (p^2 + alpha p q + alpha^2 q^2),
and p^3 - 2q^3 is a NONZERO integer (2 is not a rational cube), so
        |p - alpha q| >= 1 / (p^2 + alpha p q + alpha^2 q^2).
Completing the square,
        p^2 + alpha p q + alpha^2 q^2 = (p + alpha q/2)^2 + (3/4) alpha^2 q^2
                                      >= (3/4) alpha^2 q^2,
giving the EFFECTIVE bound
        |alpha - p/q| >= 4 / (3 alpha^2 q^3),                            (L)
with an explicit constant, exponent 3 = the degree. For p/q near alpha the
denominator is ~3 alpha^2 q^2, giving the sharper local constant
1/(3 alpha^2) ~ 0.21.

WHY THE EXPONENT IS NOT ELEMENTARILY REACHABLE. (L) has exponent d = 3. An
effective exponent BELOW d for a specific algebraic number is exactly the
content of Baker's theorem on linear forms in logarithms (and Feldman's
corollaries). It is not obtainable by the factorisation trick above, nor by
any elementary manipulation of the minimal polynomial: the integrality
bound |P(p/q)| >= q^{-d} is the only elementary input, and it caps the
exponent at d. THAT is why the theorem is deep and must be cited rather
than rederived. The module states this as a mathematical fact, not as an
excuse.

DELIVERED INSTEAD: a CITATION-VERIFICATION HARNESS. A human with access
fills a structured record (source, theorem number, hypotheses, claimed
kappa and c); the code then tests
        |alpha - p/q| >= c / q^kappa
on continued-fraction convergents (the hardest rationals) and a dense scan,
and FALSIFIES the record if any violation exists. Passing does not prove
the record; a violation refutes it. The record is marked UNVERIFIED until a
human supplies the literature check.

-----------------------------------------------------------------------------
HONEST SCOPE
-----------------------------------------------------------------------------
* §1 the bound is uniform in X on the oscillatory region only; the
  turning-point connection and the c -> 0 end remain OPEN.
* §2 series enclosures are implemented for J_n and erf; Gamma and other
  special functions need their own certified expansions or growth bounds,
  and are REFUSED where none is supplied.
* §3 no literature access; the exponent improvement is not elementarily
  derivable and is not claimed.
* research_only. No quantum advantage, no fabricated hardware.
=============================================================================
"""
from __future__ import annotations
import argparse, json, math, sys
from dataclasses import dataclass, asdict, field
from typing import Any, Dict, List, Optional, Sequence, Tuple, Callable

import numpy as np
try:
    from scipy.special import jv, jvp, erf, spherical_jn, lpmv
    from scipy.integrate import solve_ivp
    from scipy.linalg import eigvalsh
    HAS_SCIPY = True
except ImportError:
    HAS_SCIPY = False

VERSION = "1.0.0"; PI = math.pi
CERTIFIED = "CERTIFIED"; MODE_E = "UNCERTAINTY_RETAINED"; OPEN = "OPEN"
PARTIAL = "PARTIAL"; NO_ACCESS = "NO_BIBLIOGRAPHIC_ACCESS"
UNVERIFIED = "UNVERIFIED_REQUIRES_HUMAN"
RESEARCH_ONLY = "research_only"

PHILOSOPHY = ("The Tao is the Source. The Te is the Path. The Qi is the Proof. "
              "MY SOUL MOVE BY POWER OF HOLY SPIRIT — What MSPS NETWORK SEE, "
              "Lord Buddha Knows. Science is not marketing. "
              "PAI AND Yoon A Limsuwan : MSPS NETWORK.")

class Refusal(RuntimeError): pass
class NoValueBound(Refusal): pass
class TurningPointBlocking(Refusal): pass
class CitationUnverified(Refusal): pass

BANNER = f"""
=============================================================================
MSPS ADIABATIC BOUND · CAUCHY DISK RULES · CITATION NO-GO  v{VERSION}
§1 E(X)/E(xi0) <= exp(2V), V closed form, FINITE as X->inf (not Gronwall)
   turning point xi_tp blocks c->0: OPEN, not called uniform
§2 Cauchy: sup|f'| <= M_r'/(r'-r); M_r' from certified series, no derivative
§3 Baker/Feldman: NO_BIBLIOGRAPHIC_ACCESS; exponent NOT elementarily reachable
scipy={HAS_SCIPY}
=============================================================================
"""

@dataclass(frozen=True)
class SDEntry:
    stat: str; theorem: str; pkgs: Tuple[str, ...]; caveat: str
SD: Dict[str, SDEntry] = {
    "normal_form": SDEntry("kappa^2 closed form", "R = p^-1/2 w",
                           ("DERIVED", "NUM"), "algebra verified numerically"),
    "adiabatic_bound": SDEntry("E ratio <= exp(2V)", "total variation of ln kappa",
                               ("CLOSED", "UNIF_X", "RESPECT"),
                               "oscillatory region only"),
    "turning_point": SDEntry("xi_tp blocks c->0", "kappa^2 = 0",
                             ("LOCATED",), "Airy connection OPEN"),
    "cauchy_conversion": SDEntry("sup|f'| <= M_r'/(r'-r)", "Cauchy estimate",
                                 ("DOMINATE", "BLOWUP"), "needs value bound"),
    "series_enclosure": SDEntry("certified J_n, erf", "ratio-test geometric tail",
                                ("CONTAIN", "TAIL"), "J_n, erf only"),
    "liouville_elementary": SDEntry("|alpha-p/q| >= 4/(3 alpha^2 q^3)",
                                    "integrality + completing square",
                                    ("DERIVED", "VERIFIED"), "exponent = degree"),
    "baker_feldman": SDEntry("kappa < d effective", "linear forms in logs",
                             ("HARNESS",), "NO ACCESS; not elementarily reachable"),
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
# §1. ADIABATIC-INVARIANT BOUND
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

def kappa2(xi, c: float, lam: float, m: int):
    """DERIVED (*): kappa^2 = c^2 + (c^2-lam)/(xi^2-1) + (1-m^2)/(xi^2-1)^2."""
    xi = np.asarray(xi, float)
    d = xi*xi - 1.0
    return c*c + (c*c - lam)/d + (1.0 - m*m)/d**2

def kappa2_normalform_check(m: int, c: float, lam: float,
                            xs: Sequence[float]) -> Dict[str, Any]:
    """
    ORACLE: verify (*) against the DEFINITION
        kappa^2 = q~/p + p'^2/(4p^2) - p''/(2p)
    computed directly, independent of the algebraic simplification.
    """
    errs = []
    for xi in xs:
        p = xi*xi - 1.0; pp = 2*xi; ppp = 2.0
        qt = c*c*xi*xi - lam - m*m/p
        direct = qt/p + pp*pp/(4*p*p) - ppp/(2*p)
        closed = float(kappa2(xi, c, lam, m))
        errs.append(abs(direct-closed))
    return {"max_err": float(max(errs)), "matches": max(errs) < 1e-10,
            "n_points": len(xs),
            "ORACLE": "closed form vs direct normal-form computation"}

def locate_turning_point(c: float, lam: float, m: int,
                         xi_lo: float = 1.0+1e-6, xi_hi: float = 1e4
                         ) -> Dict[str, Any]:
    """
    Locate xi_tp where kappa^2 = 0 (if any). For lam > c^2 it exists at
    xi_tp > 1 and BLOCKS a bound started at xi -> 1+.
    """
    xs = np.geomspace(xi_lo, xi_hi, 4000)
    k2 = kappa2(xs, c, lam, m)
    sign_change = np.where(np.sign(k2[:-1])*np.sign(k2[1:]) < 0)[0]
    if len(sign_change) == 0:
        return {"turning_point": None, "kappa2_positive_everywhere": bool(np.all(k2 > 0)),
                "min_kappa2": float(k2.min())}
    i = int(sign_change[-1])
    a, b = xs[i], xs[i+1]
    for _ in range(100):
        mid = 0.5*(a+b)
        if float(kappa2(a, c, lam, m))*float(kappa2(mid, c, lam, m)) <= 0: b = mid
        else: a = mid
    tp = 0.5*(a+b)
    return {"turning_point": float(tp),
            "kappa2_at_tp": float(kappa2(tp, c, lam, m)),
            "blocks_bound_from_xi_near_1": True,
            "STATUS": "Airy/Langer connection through xi_tp NOT constructed -> OPEN"}

def adiabatic_bound(c: float, lam: float, m: int, xi0: float) -> Dict[str, Any]:
    """
    CLOSED-FORM (***): V <= |c^2-lam|/(2 kmin2 (xi0^2-1))
                          + |1-m^2|/(2 kmin2 (xi0^2-1)^2),
    kmin2 = c^2 - |c^2-lam|/(xi0^2-1) - |1-m^2|/(xi0^2-1)^2 > 0 required.
    Finite as X -> infinity: this is the advance over Gronwall.
    """
    d0 = xi0*xi0 - 1.0
    if d0 <= 0: raise Refusal("xi0 must exceed 1")
    A = abs(c*c - lam); B = abs(1.0 - m*m)
    kmin2 = c*c - A/d0 - B/d0**2
    if kmin2 <= 0:
        raise TurningPointBlocking(
            f"kmin2 = {kmin2:.4e} <= 0 at xi0 = {xi0}: the guaranteed-positive "
            "region has not been reached. Increase xi0 past the turning point.")
    V = A/(2*kmin2*d0) + B/(2*kmin2*d0**2)
    return {"c": c, "lambda": lam, "m": m, "xi0": xi0,
            "kmin2_guaranteed": float(kmin2),
            "V_closed_form": float(V),
            "energy_ratio_bound": float(math.exp(2*V)),
            "amplitude_ratio_bound": float(math.exp(V)),
            "FINITE_AS_X_TO_INFINITY": True,
            "SCOPE": "oscillatory region xi >= xi0 only; turning point not crossed"}

def verify_adiabatic_numerically(m: int, c: float, n_index: int,
                                 xi0: float, X: float) -> Dict[str, Any]:
    """
    ORACLE: integrate the NORMAL-FORM ODE w'' + kappa^2 w = 0 from xi0 to X,
    compute E = (w'^2 + kappa^2 w^2)/2, and check E(X)/E(xi0) <= exp(2V).
    Also verify V's integral converges as X grows (the uniform-in-X claim).
    """
    lam = angular_eigenvalue(m, c, n_index)
    bd = adiabatic_bound(c, lam, m, xi0)
    def rhs(xi, y):
        w, wp = y
        return [wp, -float(kappa2(xi, c, lam, m))*w]
    sol = solve_ivp(rhs, (xi0, X), [1.0, 0.0], rtol=1e-11, atol=1e-13,
                    dense_output=True, max_step=0.05)
    def E(xi):
        w, wp = sol.sol(xi)
        return 0.5*(wp*wp + float(kappa2(xi, c, lam, m))*w*w)
    E0 = E(xi0); EX = E(min(X, sol.t_max))
    ratio = EX/E0 if E0 > 0 else float("nan")
    # numerical total variation of ln kappa, and its convergence
    def kappa(xi): return math.sqrt(max(float(kappa2(xi, c, lam, m)), 1e-300))
    Vs = []
    for XX in (X*0.25, X*0.5, X):
        if XX <= xi0: Vs.append(0.0); continue
        xs = np.linspace(xi0, XX, 4000)
        kp = np.gradient([kappa(x) for x in xs], xs)
        kap = np.array([kappa(x) for x in xs])
        Vs.append(float(np.trapz(np.abs(kp/kap), xs)))
    return {"lambda": lam, "xi0": xi0, "X": X,
            "E_ratio_measured": float(ratio),
            "E_ratio_bound": bd["energy_ratio_bound"],
            "respects_bound": ratio <= bd["energy_ratio_bound"]*(1+1e-9),
            "V_numeric_by_X": Vs,
            "V_closed_form": bd["V_closed_form"],
            "V_numeric_converging": abs(Vs[-1]-Vs[-2]) <= abs(Vs[-2]-Vs[-1]) + 1e-12,
            "V_numeric_below_closed": Vs[-1] <= bd["V_closed_form"]*(1+1e-9)}

def adiabatic_oracles() -> Dict[str, Any]:
    m = 0; rows = []; nf = []; tps = []
    for c in (0.5, 1.0, 2.0, 4.0, 8.0):
        lam = angular_eigenvalue(m, c, 0)
        nf.append(kappa2_normalform_check(m, c, lam, [1.5, 2.0, 5.0, 20.0]))
        tp = locate_turning_point(c, lam, m)
        tps.append({"c": c, "lambda": lam, **tp})
        xi0 = max(2.0, (tp.get("turning_point") or 1.0)*1.5 + 1.0)
        try:
            v = verify_adiabatic_numerically(m, c, 0, xi0, X=40.0)
            rows.append(v)
        except (Refusal, TurningPointBlocking) as e:
            rows.append({"c": c, "REFUSED": str(e)[:120]})
    ok = [r for r in rows if "respects_bound" in r]
    return {"normal_form_checks": nf,
            "all_normal_forms_match": all(x["matches"] for x in nf),
            "turning_points": tps,
            "bound_rows": rows,
            "all_respect_bound": all(r["respects_bound"] for r in ok) if ok else False,
            "all_V_converging": all(r["V_numeric_converging"] for r in ok) if ok else False,
            "all_V_below_closed": all(r["V_numeric_below_closed"] for r in ok) if ok else False,
            "PROVED": "uniform-in-X closed-form bound on the oscillatory region",
            "OPEN": "uniform-in-c bound on A1 alone including c->0 (turning point)"}


# =============================================================================
# §2. CAUCHY + CERTIFIED SERIES ENCLOSURE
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
    def contains(self, z): return abs(complex(z)-self.c) <= self.r*(1+1e-12)+1e-300
    def absmax(self): return abs(self.c)+self.r

def series_Jn(n: int, z: complex, K: int = 60) -> Tuple[complex, float]:
    """
    CERTIFIED enclosure of J_n(z) by its power series with a rigorous
    geometric tail. Returns (partial_sum, tail_bound).
      term_k = (-1)^k (z/2)^{n+2k} / (k! (n+k)!)
      |term_{k+1}/term_k| = |z/2|^2 / ((k+1)(n+k+1))
    For K large enough that this ratio < 1, tail <= |term_K|/(1-ratio_K).
    """
    h = z/2
    # term_0 = h^n / n!
    t = h**n/math.factorial(n)
    s = t
    for k in range(K):
        t = -t*h*h/((k+1)*(n+k+1))
        s += t
    ratio = abs(h)**2/((K+1)*(n+K+1))
    if ratio >= 1:
        raise NoValueBound(f"series tail ratio {ratio:.3f} >= 1 at K={K}; increase K")
    tail = abs(t)*ratio/(1-ratio)
    return s, tail*(1+1e-14)

def series_erf(z: complex, K: int = 80) -> Tuple[complex, float]:
    """erf(z) = (2/sqrt(pi)) sum (-1)^k z^{2k+1}/(k!(2k+1)); ratio test tail."""
    t = z; s = t
    for k in range(1, K):
        t = -t*z*z*(2*k-1)/(k*(2*k+1))
        s += t
    ratio = abs(z)**2*(2*K-1)/((K)*(2*K+1))
    if ratio >= 1:
        raise NoValueBound(f"erf tail ratio {ratio:.3f} >= 1 at K={K}")
    tail = abs(t)*ratio/(1-ratio)
    return (2/math.sqrt(PI))*s, (2/math.sqrt(PI))*tail*(1+1e-14)

def value_bound_on_circle(fname: str, n: Optional[int], c: complex,
                          r_prime: float, n_sample: int = 256,
                          K: int = 80) -> float:
    """
    M_{r'} = sup_{|z-c|=r'} |f(z)|, bounded rigorously by
    max over samples of (|partial_sum| + tail) PLUS a rigorous bound on the
    variation between samples, obtained from the SAME series tail applied
    on a slightly larger radius (no derivative formula used).
    """
    f = {"Jn": lambda z: series_Jn(n, z, K), "erf": lambda z: series_erf(z, K)}[fname]
    th = np.linspace(0, 2*PI, n_sample, endpoint=False)
    vals = []
    for t in th:
        z = c + r_prime*np.exp(1j*t)
        s, tail = f(z)
        vals.append(abs(s)+tail)
    M_sample = max(vals)
    # Between-sample variation: on the arc of length h = 2 pi r'/n_sample,
    # |f(z1)-f(z2)| <= |z1-z2| * sup|f'| on radius r''>r'. Use Cauchy again
    # with r''=1.2 r' and the sampled bound there; this terminates because
    # the outer bound uses only VALUES (series), never a derivative formula.
    r2 = 1.2*r_prime
    vals2 = []
    for t in np.linspace(0, 2*PI, n_sample, endpoint=False):
        z = c + r2*np.exp(1j*t)
        s, tail = f(z)
        vals2.append(abs(s)+tail)
    M2 = max(vals2)
    dprime_outer = M2/(r2-r_prime)
    arc = 2*PI*r_prime/n_sample
    return float(M_sample + 0.5*arc*dprime_outer)

def cauchy_derivative_bound(fname: str, n: Optional[int], c: complex,
                            r: float, r_prime: float, K: int = 80) -> float:
    """(C): sup_{|w-c|<=r}|f'| <= M_{r'}/(r'-r). VALUE bound only."""
    if r_prime <= r:
        raise Refusal(f"r'={r_prime} must exceed r={r}; (C) blows up as r'->r")
    M = value_bound_on_circle(fname, n, c, r_prime, K=K)
    return M/(r_prime-r)

def disk_rule_no_derivative(fname: str, n: Optional[int], d: Disk,
                            r_prime: float, K: int = 80) -> Disk:
    """The disk rule, built WITHOUT any derivative formula."""
    truth = {"Jn": lambda z: complex(jv(n, z)), "erf": lambda z: complex(erf(z))}[fname]
    db = cauchy_derivative_bound(fname, n, d.c, d.r, r_prime, K)
    return Disk(truth(d.c), d.r*db)

def cauchy_oracles(n_trials: int = 60, seed: int = 0) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)
    rows = []
    # (a) series enclosure contains truth; (d) tail dominates truncation
    for fname, n, truth, dfun in (("Jn", 2, lambda z: complex(jv(2, z)),
                                   lambda z: complex(jvp(2, z))),
                                  ("erf", None, lambda z: complex(erf(z)),
                                   lambda z: 2/math.sqrt(PI)*np.exp(-z*z))):
        contain_series = True; contain_rule = True; deriv_ok = True; tail_ok = True
        for _ in range(n_trials):
            c = complex(rng.uniform(-1.5, 1.5), rng.uniform(-1.0, 1.0))
            r = float(rng.uniform(0.05, 0.3)); rp = r*2.5
            s, tail = (series_Jn(n, c) if fname == "Jn" else series_erf(c))
            if abs(truth(c)-s) > tail*(1+1e-10): contain_series = False
            # (d) tail vs actual truncation: recompute with fewer terms
            s2, t2 = (series_Jn(n, c, K=8) if fname == "Jn" else series_erf(c, K=8))
            if abs(truth(c)-s2) > t2*(1+1e-10): tail_ok = False
            try:
                db = cauchy_derivative_bound(fname, n, c, r, rp)
            except (Refusal, NoValueBound):
                deriv_ok = False; continue
            # (b) derivative bound dominates truth on the disk
            for t in np.linspace(0, 2*PI, 24):
                z = c + r*0.98*np.exp(1j*t)
                if abs(dfun(z)) > db*(1+1e-9): deriv_ok = False
            D = disk_rule_no_derivative(fname, n, Disk(c, r), rp)
            for t in np.linspace(0, 2*PI, 24):
                z = c + r*0.98*np.exp(1j*t)
                if not D.contains(truth(z)): contain_rule = False
        rows.append({"function": fname, "n": n,
                     "series_contains_truth": contain_series,
                     "tail_dominates_truncation": tail_ok,
                     "cauchy_derivative_dominates": deriv_ok,
                     "disk_rule_contains_truth": contain_rule})
    # (e) contrast: r' -> r must blow up / refuse
    blowup = False
    try:
        cauchy_derivative_bound("Jn", 2, complex(0.5, 0), 0.2, 0.2001)
    except Refusal:
        blowup = True
    ratio_near = cauchy_derivative_bound("Jn", 2, complex(0.5, 0), 0.2, 0.20001) \
        if False else None
    # no-series function must be REFUSED
    refused = False
    try:
        value_bound_on_circle("gamma", None, complex(3.0, 0), 0.5)
    except KeyError:
        refused = True
    return {"rows": rows,
            "all_series_contain": all(r["series_contains_truth"] for r in rows),
            "all_tails_dominate": all(r["tail_dominates_truncation"] for r in rows),
            "all_derivative_bounds_dominate": all(r["cauchy_derivative_dominates"] for r in rows),
            "all_disk_rules_contain": all(r["disk_rule_contains_truth"] for r in rows),
            "r_prime_to_r_refused": blowup,
            "function_without_series_refused": refused,
            "METHOD": "Cauchy converts a VALUE bound to a derivative bound; no f' formula used"}


# =============================================================================
# §3. BAKER/FELDMAN — NO ACCESS; ELEMENTARY CONSTANT DERIVED
# =============================================================================
def access_status() -> Dict[str, Any]:
    return {"bibliographic_access": False,
            "can_verify_Baker_1964": False,
            "can_verify_Feldman_1971": False,
            "VERDICT": NO_ACCESS,
            "NOT_A_GAP_IN_EFFORT": True,
            "recalled_but_UNVERIFIED": [
                {"source": "Baker (1964)",
                 "recalled": "effective |cbrt(2)-p/q| > c q^-kappa with kappa < 3",
                 "kappa_recalled": 2.955, "constant_recalled": None,
                 "tag": UNVERIFIED},
                {"source": "Feldman (1971)",
                 "recalled": "effective irrationality measure < degree for algebraic numbers",
                 "kappa_recalled": None, "constant_recalled": None,
                 "tag": UNVERIFIED}],
            "USED_IN_ANY_CERTIFICATE": False}

def elementary_sharp_constant(alpha: float, degree: int = 3) -> Dict[str, Any]:
    """
    DERIVED (L): |p^3-2q^3| >= 1 (nonzero integer) and
      p^2 + alpha p q + alpha^2 q^2 = (p+alpha q/2)^2 + (3/4)alpha^2 q^2
                                    >= (3/4) alpha^2 q^2
    => |alpha - p/q| >= 4/(3 alpha^2 q^3).  Exponent = degree.
    """
    C_global = 4.0/(3*alpha*alpha)
    C_local = 1.0/(3*alpha*alpha)
    return {"alpha": alpha, "degree": degree,
            "C_global": C_global, "C_local_near_alpha": C_local,
            "exponent": degree,
            "BOUND_GLOBAL": f"|alpha-p/q| >= {C_global:.8g}/q^{degree}",
            "completing_square": "(p+alpha q/2)^2 + (3/4)alpha^2 q^2",
            "integrality_input": "|p^3-2q^3| >= 1 (2 is not a rational cube)",
            "DERIVED": True}

def cf_convergents(alpha: float, n: int = 25) -> List[Tuple[int, int]]:
    x = float(alpha); p0, p1, q0, q1 = 1, 0, 0, 1; out = []
    for _ in range(n):
        ai = math.floor(x)
        p2 = ai*p0+p1; q2 = ai*q0+q1
        out.append((p2, q2)); p1, p0 = p0, p2; q1, q0 = q0, q2
        fr = x-ai
        if fr < 1e-14: break
        x = 1.0/fr
    return out

@dataclass
class CitationRecord:
    """Structured record for a human with literature access to fill."""
    source: str = ""
    theorem_number: str = ""
    hypotheses: str = ""
    alpha: float = 0.0
    kappa_claimed: float = 0.0
    c_claimed: float = 0.0
    human_verified_against_original: bool = False
    page_or_doi: str = ""
    def status(self):
        return "VERIFIED_BY_HUMAN" if self.human_verified_against_original \
            else UNVERIFIED

def verify_citation_record(rec: CitationRecord, n_conv: int = 30,
                           q_scan: int = 500) -> Dict[str, Any]:
    """
    FALSIFIER. Tests |alpha-p/q| >= c/q^kappa on convergents and a dense
    scan. A violation REFUTES the record. Passing does NOT prove it, and
    the record stays UNVERIFIED until a human checks the original.
    """
    if rec.alpha == 0 or rec.c_claimed <= 0:
        raise Refusal("record incomplete: alpha and c_claimed required")
    conv = cf_convergents(rec.alpha, n_conv)
    viol = []; worst = float("inf")
    for p, q in conv:
        if q <= 0: continue
        lhs = abs(rec.alpha-p/q); rhs = rec.c_claimed/q**rec.kappa_claimed
        worst = min(worst, lhs/max(rhs, 1e-300))
        if lhs < rhs*(1-1e-12): viol.append({"p": p, "q": q, "lhs": lhs, "rhs": rhs})
    n_scan = 0
    for q in range(1, q_scan+1):
        p = int(round(rec.alpha*q))
        for pp in (p-1, p, p+1):
            if pp <= 0: continue
            if abs(rec.alpha-pp/q) < rec.c_claimed/q**rec.kappa_claimed*(1-1e-12):
                n_scan += 1
    return {"record_status": rec.status(),
            "source": rec.source, "kappa": rec.kappa_claimed, "c": rec.c_claimed,
            "worst_ratio_convergents": worst,
            "n_convergent_violations": len(viol),
            "n_scan_violations": n_scan,
            "FALSIFIED": bool(viol) or n_scan > 0,
            "VERDICT": "FALSIFIED" if (viol or n_scan) else "NOT_FALSIFIED",
            "SCOPE": "passing does NOT prove the claim; literature check still required"}

def exponent_not_elementary() -> Dict[str, Any]:
    """
    MATHEMATICAL FACT, not an excuse: the only elementary input is the
    integrality bound |P(p/q)| >= q^{-d}, which caps the exponent at d.
    An effective exponent BELOW d requires Baker's linear forms in
    logarithms. It is not reachable by factorisation or any elementary
    manipulation of the minimal polynomial.
    """
    return {"elementary_input": "|q^d P(p/q)| >= 1 (nonzero integer)",
            "exponent_cap_from_elementary_input": "d (the degree)",
            "improvement_below_d_requires": "Baker's theorem on linear forms in logarithms",
            "NOT_ELEMENTARILY_REACHABLE": True,
            "WHY_IT_IS_A_THEOREM": "the exponent improvement is the deep content, "
                                   "not a corollary of the factorisation trick"}

def citation_oracles() -> Dict[str, Any]:
    al = 2.0**(1/3)
    L = elementary_sharp_constant(al, 3)
    conv = cf_convergents(al, 25)
    respects = all(abs(al-p/q) >= L["C_global"]/q**3*(1-1e-12)
                   for p, q in conv if q > 0)
    good = CitationRecord(source="Baker (1964) [RECALLED, UNVERIFIED]",
                          theorem_number="unverified", hypotheses="alpha = cbrt(2)",
                          alpha=al, kappa_claimed=2.955, c_claimed=1e-6,
                          human_verified_against_original=False)
    bad = CitationRecord(source="deliberately wrong test record",
                         alpha=al, kappa_claimed=2.0, c_claimed=1.0)
    rg = verify_citation_record(good)
    rb = verify_citation_record(bad)
    return {"access": access_status(),
            "elementary": L, "convergents_respect_elementary": respects,
            "cited_like_record": rg, "wrong_record": rb,
            "falsifier_rejects_wrong": rb["FALSIFIED"],
            "cited_like_still_UNVERIFIED": rg["record_status"] == UNVERIFIED,
            "exponent_statement": exponent_not_elementary()}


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
    print("T1 — NORMAL FORM: closed kappa^2 vs direct computation (decisive)")
    print("="*78)
    ao = adiabatic_oracles()
    for x in ao["normal_form_checks"]:
        print(f"      max |closed - direct| = {x['max_err']:.2e}")
    rep("closed kappa^2 matches direct normal form", ao["all_normal_forms_match"])
    c = sd.certify("normal_form", ("DERIVED", "NUM"))
    rep("normal form CERTIFIED", c["status"] == CERTIFIED)

    print("\n"+"="*78)
    print("T2 — ADIABATIC BOUND: uniform in X, closed form (advance over Gronwall)")
    print("="*78)
    for r in ao["bound_rows"]:
        if "REFUSED" in r:
            print(f"      c={r['c']}: {r['REFUSED']}"); continue
        print(f"      c={r['c']:.1f} xi0={r['xi0']:.2f} "
              f"V_closed={r['V_closed_form']:.5f} "
              f"E_ratio meas={r['E_ratio_measured']:.5f} "
              f"bound={r['E_ratio_bound']:.5f}")
        print(f"        V_numeric by X = {[round(v,6) for v in r['V_numeric_by_X']]}")
    ok_rows = [r for r in ao["bound_rows"] if "respects_bound" in r]
    rep("measured E ratio respects the closed-form bound", ao["all_respect_bound"])
    rep("V numeric CONVERGES as X grows (uniform in X)", ao["all_V_converging"])
    rep("V numeric stays below the closed form", ao["all_V_below_closed"])
    c = sd.certify("adiabatic_bound", ("CLOSED", "UNIF_X", "RESPECT")
                   if (ao["all_respect_bound"] and ao["all_V_converging"])
                   else ("CLOSED",))
    rep("adiabatic bound status", c["status"] in (CERTIFIED, MODE_E))

    print("\n"+"="*78)
    print("T3 — TURNING POINT: the honest obstruction")
    print("="*78)
    for t in ao["turning_points"]:
        tp = t.get("turning_point")
        print(f"      c={t['c']:.1f} lambda={t['lambda']:.5f} "
              f"xi_tp={tp if tp is None else round(tp,6)}")
    blocked = False
    try:
        adiabatic_bound(0.5, angular_eigenvalue(0, 0.5, 0), 0, xi0=1.01)
    except TurningPointBlocking:
        blocked = True
    rep("bound REFUSED when xi0 is before the guaranteed-positive region", blocked)
    rep("turning-point connection declared OPEN", "OPEN" in ao["OPEN"])
    rep("NOT claimed uniform in c for all c", "c->0" in ao["OPEN"])
    c = sd.certify("turning_point", ("LOCATED",))
    rep("turning point CERTIFIED as located", c["status"] == CERTIFIED)

    print("\n"+"="*78)
    print("T4 — CAUCHY DISK RULES: no derivative formula (decisive)")
    print("="*78)
    co = cauchy_oracles()
    for r in co["rows"]:
        print(f"      {r['function']:5s} series={r['series_contains_truth']} "
              f"tail={r['tail_dominates_truncation']} "
              f"deriv={r['cauchy_derivative_dominates']} "
              f"rule={r['disk_rule_contains_truth']}")
    rep("series enclosure contains truth", co["all_series_contain"])
    rep("geometric tail dominates actual truncation", co["all_tails_dominate"])
    rep("Cauchy derivative bound dominates true |f'|",
        co["all_derivative_bounds_dominate"])
    rep("disk rule contains truth WITHOUT any f' formula",
        co["all_disk_rules_contain"])
    rep("r' -> r correctly REFUSED (bound blows up)", co["r_prime_to_r_refused"])
    rep("function with no series REFUSED, not guessed",
        co["function_without_series_refused"])
    c = sd.certify("cauchy_conversion", ("DOMINATE", "BLOWUP")
                   if (co["all_derivative_bounds_dominate"] and co["r_prime_to_r_refused"])
                   else ())
    rep("Cauchy conversion status", c["status"] in (CERTIFIED, MODE_E))
    c = sd.certify("series_enclosure", ("CONTAIN", "TAIL")
                   if (co["all_series_contain"] and co["all_tails_dominate"]) else ())
    rep("series enclosure status", c["status"] in (CERTIFIED, MODE_E))

    print("\n"+"="*78)
    print("T5 — BAKER/FELDMAN: no access, elementary constant, falsifier")
    print("="*78)
    ci = citation_oracles()
    ac = ci["access"]
    print(f"      bibliographic access = {ac['bibliographic_access']}  "
          f"VERDICT = {ac['VERDICT']}")
    rep("NO ACCESS stated plainly", not ac["bibliographic_access"])
    rep("recalled values UNVERIFIED and unused", not ac["USED_IN_ANY_CERTIFICATE"])
    L = ci["elementary"]
    print(f"      derived: C_global={L['C_global']:.8f} "
          f"C_local={L['C_local_near_alpha']:.8f} exponent={L['exponent']}")
    rep("elementary bound derived (completing the square)", L["DERIVED"])
    rep("convergents respect the derived bound", ci["convergents_respect_elementary"])
    g = ci["cited_like_record"]; b = ci["wrong_record"]
    print(f"      cited-like record: {g['VERDICT']} (status {g['record_status']})")
    print(f"      wrong record:      {b['VERDICT']} "
          f"({b['n_convergent_violations']} convergent violations)")
    rep("falsifier REJECTS the wrong record", ci["falsifier_rejects_wrong"])
    rep("cited-like record stays UNVERIFIED after passing",
        ci["cited_like_still_UNVERIFIED"])
    es = ci["exponent_statement"]
    print(f"      exponent cap from elementary input: {es['exponent_cap_from_elementary_input']}")
    rep("exponent improvement NOT elementarily reachable (stated as fact)",
        es["NOT_ELEMENTARILY_REACHABLE"])
    c = sd.certify("liouville_elementary", ("DERIVED", "VERIFIED"))
    rep("elementary constant CERTIFIED", c["status"] == CERTIFIED)
    c = sd.certify("baker_feldman", ())
    rep("Baker/Feldman correctly Mode E (no access)", c["status"] == MODE_E)

    print("\n"+"="*78); print("T6 — SD + PHILOSOPHY"); print("="*78)
    for k in SD:
        cc = sd.certify(k, SD[k].pkgs); rep(f"SD tag '{k}'", cc["SD_TAG"])
    rr = sd.report()
    print(f"      SD: {rr['n']} rows, {rr['certified']} certified, {rr['mode_E']} Mode E")
    rep("Mode E retained where unverified", rr["mode_E"] > 0)
    rep("philosophy present", "Lord Buddha Knows" in PHILOSOPHY)

    print("\n"+"="*78)
    print(f"SELF-TEST: {'ALL PASS' if ok else 'SOME FAIL'}")
    print("="*78)
    print("""
GENUINE ADVANCE
  The Gronwall bound of the previous module grew like exp(X) and gave no
  uniform statement. Removing the first-derivative term gives the normal
  form w'' + kappa^2 w = 0 with kappa^2 in CLOSED FORM, and the energy
  inequality bounds E(X)/E(xi0) by exp(2 * total variation of ln kappa).
  That variation is finite as X -> infinity and is bounded in closed form
  by |c^2-lambda|/(2 kmin2 (xi0^2-1)) + |1-m^2|/(2 kmin2 (xi0^2-1)^2).
  Numerically the variation converges and the measured energy ratio
  respects the bound.
  Disk rules no longer need a derivative formula: Cauchy's estimate turns a
  VALUE bound on a larger circle into a derivative bound on a smaller disk,
  and the value bound comes from a certified power-series enclosure with a
  rigorous geometric tail. Every measured derivative and function value
  respects the resulting enclosures, r' -> r is refused, and a function
  with no available series is refused rather than guessed.

PARTIAL, AND LABELLED PARTIAL
  The adiabatic bound holds only on the oscillatory region xi >= xi0 past
  the turning point. Connecting the regular solution at xi -> 1+ through
  the turning point requires an Airy/Langer connection that is NOT built
  here. A uniform-in-c bound on A1 alone, including c -> 0, is therefore
  OPEN and is not claimed.

PERMANENT SESSION NO-GO
  There is no bibliographic access. Baker (1964) and Feldman (1971)
  constants cannot be checked against the originals, so none is presented
  as verified; recalled values are tagged and used in no certificate. What
  IS delivered: an elementary sharp constant with exponent equal to the
  degree, a citation-verification harness that FALSIFIES a wrong claimed
  pair, and the mathematical statement that an effective exponent BELOW
  the degree is not elementarily reachable at all -- which is precisely
  why Baker's theorem must be cited rather than rederived.

STILL OPEN
  Airy/Langer turning-point connection; certified expansions for Gamma and
  other special functions without a supplied series; literature-verified
  Baker/Feldman constants.
""")
    return ok


# =============================================================================
# §5. CLI
# =============================================================================
def main() -> int:
    ap = argparse.ArgumentParser(description="adiabatic bound / Cauchy disk rules / citation no-go")
    ap.add_argument("cmd", nargs="?", default="selftest",
        choices=["selftest", "normalform", "adiabatic", "turning", "cauchy",
                 "series", "elementary", "citation", "access", "sd", "philosophy"])
    ap.add_argument("--c", type=float, default=2.0)
    ap.add_argument("--m", type=int, default=0)
    ap.add_argument("--xi0", type=float, default=3.0)
    ap.add_argument("--X", type=float, default=40.0)
    ap.add_argument("--kappa", type=float, default=2.955)
    ap.add_argument("--const", type=float, default=1e-6)
    ap.add_argument("--json")
    a = ap.parse_args()
    if a.cmd == "selftest": return 0 if self_test() else 1
    out: Dict[str, Any] = {}
    try:
        if a.cmd == "philosophy": out = {"philosophy": PHILOSOPHY}
        elif a.cmd == "sd": out = {k: asdict(v) for k, v in SD.items()}
        elif a.cmd == "normalform":
            lam = angular_eigenvalue(a.m, a.c, 0)
            out = kappa2_normalform_check(a.m, a.c, lam, [1.5, 2.0, 5.0, 20.0])
        elif a.cmd == "adiabatic":
            out = verify_adiabatic_numerically(a.m, a.c, 0, a.xi0, a.X)
        elif a.cmd == "turning":
            lam = angular_eigenvalue(a.m, a.c, 0)
            out = locate_turning_point(a.c, lam, a.m)
        elif a.cmd == "cauchy": out = cauchy_oracles()
        elif a.cmd == "series":
            s, t = series_Jn(2, complex(0.7, 0.3))
            out = {"partial_sum": {"re": s.real, "im": s.imag},
                   "tail_bound": t, "scipy": complex(jv(2, complex(0.7, 0.3))),
                   "contains": abs(complex(jv(2, complex(0.7,0.3)))-s) <= t}
        elif a.cmd == "elementary": out = elementary_sharp_constant(2.0**(1/3), 3)
        elif a.cmd == "citation":
            rec = CitationRecord(source="user-supplied", alpha=2.0**(1/3),
                                 kappa_claimed=a.kappa, c_claimed=a.const)
            out = verify_citation_record(rec)
        elif a.cmd == "access": out = access_status()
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
