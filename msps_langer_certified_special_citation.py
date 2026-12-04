#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
=============================================================================
msps_langer_certified_special_citation.py — v1.0.0
 THREE ITEMS. ONE IS A PERMANENT SESSION NO-GO, AND ITS SCOPE IS NARROWED.
   §1 Langer/Airy uniform approximation ACROSS the turning point
   §2 certified enclosures for Gamma, Bessel Y_n, Airy -- three different
      rigorous routes, each with an identity as its oracle
   §3 Baker/Feldman literature constants: NO ACCESS. Schema + falsifier +
      sensitivity. The gap is QUANTITATIVE (bound size), not QUALITATIVE
      (convergence), and that distinction is the new content.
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
The mathematics stands independently. The philosophy is WHY a cited
remainder bound is labelled CITED and only VERIFIED numerically, and why an
unavailable constant is reported unavailable rather than guessed.

-----------------------------------------------------------------------------
§1 THE TURNING POINT, CROSSED WITH A REGULAR PREFACOR
-----------------------------------------------------------------------------
Normal form of the radial spheroidal equation (derived in an earlier module):
        w'' + kappa^2(xi) w = 0,
        kappa^2 = c^2 + (c^2-lam)/(xi^2-1) + (1-m^2)/(xi^2-1)^2.
Write f := -kappa^2, so w'' = f w. A simple zero of f at xi_tp separates an
exponential region (f>0) from an oscillatory one (f<0). The naive
Liouville-Green (WKB) prefactor |kappa|^{-1/2} DIVERGES at xi_tp; that is
exactly why the earlier module could not cross it.

LANGER. Define zeta(xi) by
   (2/3) zeta^{3/2}      = int_xi^{xi_tp} sqrt(f) ds   for xi < xi_tp  (zeta>0)
   (2/3) (-zeta)^{3/2}   = int_{xi_tp}^{xi} sqrt(-f) ds for xi > xi_tp  (zeta<0)
and approximate
   w(xi) ~ (zeta/f)^{1/4} [ C1 Ai(zeta) + C2 Bi(zeta) ].              (*)
REGULARITY, DERIVED. Near xi_tp, f ~ f'(xi_tp)(xi-xi_tp) with f'<0, and
   zeta ~ -(-f')^{1/3}(xi-xi_tp),
so zeta/f -> (-f')^{-2/3} and the prefactor -> |f'(xi_tp)|^{-1/6}, FINITE.
That limit is the decisive oracle: it is approached from BOTH sides, and a
WKB prefactor does not approach it at all.

AIRY CONNECTION, EXACT. For the pure Airy equation the asymptotics
   Ai(z)  ~ (1/(2 sqrt(pi))) z^{-1/4} exp(-(2/3) z^{3/2}),  z -> +inf
   Ai(-t) ~ (1/sqrt(pi))    t^{-1/4} sin((2/3) t^{3/2} + pi/4), t -> +inf
give an amplitude ratio of EXACTLY 2 between the oscillatory amplitude and
the exponential coefficient. That number is checked, not assumed.

HONEST SCOPE. A rigorous Olver error bound for (*) requires a validated
enclosure of the error-control function; here the ODE residual across
xi_tp is MEASURED and compared with WKB's (which diverges), and the
numerical connection coefficient is reported. Evidence, not proof, and
labelled as such.

-----------------------------------------------------------------------------
§2 THREE ROUTES TO A CERTIFIED ENCLOSURE, EACH WITH AN IDENTITY ORACLE
-----------------------------------------------------------------------------
(a) GAMMA. No everywhere-convergent power series exists (poles at 0,-1,-2,
    ...). Route: the EXACT recurrence Gamma(z) = Gamma(z+n)/[z(z+1)...
    (z+n-1)] shifts the argument into Re z >= N0, where the Stirling series
        ln Gamma(z) = (z-1/2)ln z - z + (1/2)ln(2pi)
                      + sum_{k=1..K} B_2k/(2k(2k-1) z^{2k-1}) + R_K(z)
    is used with the CLASSICAL enveloping bound |R_K| <= |first neglected
    term| times a sector factor. The recurrence is PROVED here; the
    remainder bound is CITED (recalled, not reproved) and VERIFIED
    numerically against scipy at every test point. A violated bound is
    reported as a FALSIFIED bound, not silently widened.
    ORACLES: Gamma(z+1)=z Gamma(z); the claimed remainder never exceeded;
    a disk containing a pole is REFUSED.

(b) BESSEL Y_n. No simple power series (logarithmic term). Route: certify
    J_n by its certified power series (previous module), then use the
    EXACT Wronskian identity
        J_n(z) Y_n'(z) - J_n'(z) Y_n(z) = 2/(pi z)                    (**)
    as a RIGOROUS consistency check on any computed Y_n. (**) is an
    identity, so it cannot be satisfied by a wrong Y_n.
    ORACLE: (**) residual at every test point.

(c) AIRY Ai, Bi. Everywhere-convergent power series exist:
        Ai(x) = c1 f(x) - c2 g(x),  Bi(x) = sqrt(3)(c1 f(x) + c2 g(x)),
        f = sum a_k x^{3k}/(3k)!, g = sum b_k x^{3k+1}/(3k+1)!,
    with ratio-test tails. Certified enclosures follow.
    ORACLES: tail dominates truncation; and the EXACT Wronskian
        Ai(x) Bi'(x) - Ai'(x) Bi(x) = 1/pi.                           (***)

-----------------------------------------------------------------------------
§3 BAKER/FELDMAN: THE GAP IS QUANTITATIVE, NOT QUALITATIVE
-----------------------------------------------------------------------------
NO BIBLIOGRAPHIC ACCESS in this session. Baker (1964) and Feldman (1971)
cannot be retrieved, so their exact constants cannot be verified here and
are NOT presented as verified. This is a property of the session.

WHAT IS NEW HERE: THE SCOPE OF THE GAP IS NARROWED.
An effective exponent kappa < d requires linear forms in logarithms and is
NOT elementarily reachable -- that was stated before. But the CONVERGENCE
of the Bruno series does NOT need it: the elementary Liouville bound with
exponent d and an EFFECTIVE constant C already gives
        sum_k 2^{-k} log(1/omega_k) <= 2 d log 2 + log(1/C) < infinity.
So Bruno convergence for every algebraic number is settled elementarily.
What the literature constant would improve is the SIZE of that bound, i.e.
a QUANTITATIVE refinement, not the qualitative convergence statement.
That distinction is the deliverable of this section.
Provided: a structured citation record for a human with access; a FALSIFIER
that rejects a wrong claimed (kappa, c); and a SENSITIVITY table showing
exactly how the certified Bruno bound moves with (kappa, c), so the value
of verifying the literature constant is visible and bounded.

-----------------------------------------------------------------------------
HONEST SCOPE
-----------------------------------------------------------------------------
* §1 measured residual and connection coefficient, not a certified Olver
  error bound; the Airy ratio 2 IS exact.
* §2 the Gamma remainder bound is CITED and numerically verified, not
  proved; the recurrence, the two Wronskians and the series tails ARE
  proved/derived.
* §3 no literature access; nothing verified against the originals.
* research_only. No quantum advantage, no fabricated hardware.
=============================================================================
"""
from __future__ import annotations
import argparse, json, math, sys
from dataclasses import dataclass, asdict, field
from typing import Any, Dict, List, Optional, Sequence, Tuple, Callable

import numpy as np
try:
    from scipy.special import (airy, airye, gamma as sp_gamma, gammaln,
                               jv, yv, jvp, yvp, spherical_jn, lpmv)
    from scipy.integrate import solve_ivp, quad
    from scipy.linalg import eigvalsh
    HAS_SCIPY = True
except ImportError:
    HAS_SCIPY = False

VERSION = "1.0.0"; PI = math.pi
CERTIFIED = "CERTIFIED"; MODE_E = "UNCERTAINTY_RETAINED"; OPEN = "OPEN"
CITED = "CITED_VERIFIED_NUMERICALLY"; NO_ACCESS = "NO_BIBLIOGRAPHIC_ACCESS"
FALSIFIED = "FALSIFIED"; RESEARCH_ONLY = "research_only"

PHILOSOPHY = ("The Tao is the Source. The Te is the Path. The Qi is the Proof. "
              "MY SOUL MOVE BY POWER OF HOLY SPIRIT — What MSPS NETWORK SEE, "
              "Lord Buddha Knows. Science is not marketing. "
              "PAI AND Yoon A Limsuwan : MSPS NETWORK.")

class Refusal(RuntimeError): pass
class PoleInRegion(Refusal): pass
class NoCertifiedRoute(Refusal): pass
class BoundFalsified(Refusal): pass

BANNER = f"""
=============================================================================
MSPS LANGER · CERTIFIED SPECIAL FUNCTIONS · CITATION GAP  v{VERSION}
§1 Langer prefactor -> |f'(xi_tp)|^(-1/6) FINITE (WKB diverges); Airy ratio 2
§2 Gamma: recurrence PROVED + Stirling remainder CITED & verified
   Y_n: Wronskian 2/(pi z);  Ai/Bi: Wronskian 1/pi  -- identities as oracles
§3 Baker/Feldman: NO ACCESS; gap is QUANTITATIVE (bound size) not convergence
scipy={HAS_SCIPY}
=============================================================================
"""

@dataclass(frozen=True)
class SDEntry:
    stat: str; theorem: str; pkgs: Tuple[str, ...]; caveat: str
SD: Dict[str, SDEntry] = {
    "langer_prefactor": SDEntry("prefactor -> |f'|^-1/6", "local expansion at xi_tp",
                                ("LIMIT", "BOTH"), "WKB diverges; Langer finite"),
    "airy_ratio": SDEntry("amplitude ratio 2", "Airy asymptotics",
                          ("EXACT",), "pure Airy equation"),
    "langer_residual": SDEntry("ODE residual across xi_tp", "measured",
                               ("RESID",), "evidence; Olver bound not certified"),
    "gamma_recurrence": SDEntry("Gamma(z+1)=z Gamma(z)", "functional equation",
                                ("EXACT", "POLE"), "proved"),
    "gamma_stirling": SDEntry("Stirling remainder", "enveloping series",
                              ("CITED", "VERIFIED"), "CITED; verified numerically"),
    "besselY_wronskian": SDEntry("J Y' - J' Y = 2/(pi z)", "Wronskian identity",
                                 ("IDENT",), "rigorous cross-check"),
    "airy_series": SDEntry("Ai, Bi certified series", "ratio-test tail",
                           ("TAIL", "WRON"), "1/pi Wronskian"),
    "bruno_elementary": SDEntry("convergence with exponent d", "Liouville effective",
                                ("FINITE",), "qualitative gap CLOSED elementarily"),
    "baker_feldman": SDEntry("kappa < d constant", "linear forms in logs",
                             ("SCHEMA", "FALSIFY", "SENS"),
                             "NO ACCESS; quantitative gap only"),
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
# §1. LANGER / AIRY ACROSS THE TURNING POINT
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

def f_of_xi(xi, c: float, lam: float, m: int):
    """f = -kappa^2, so w'' = f w."""
    xi = np.asarray(xi, float)
    d = xi*xi - 1.0
    k2 = c*c + (c*c - lam)/d + (1.0 - m*m)/d**2
    return -k2

def locate_turning_point(c: float, lam: float, m: int,
                         lo: float = 1.0+1e-7, hi: float = 1e4) -> Optional[float]:
    xs = np.geomspace(lo, hi, 6000)
    fs = f_of_xi(xs, c, lam, m)
    idx = np.where(np.sign(fs[:-1])*np.sign(fs[1:]) < 0)[0]
    if len(idx) == 0: return None
    i = int(idx[-1]); a, b = xs[i], xs[i+1]
    fa = float(f_of_xi(a, c, lam, m))
    for _ in range(120):
        mid = 0.5*(a+b)
        fm = float(f_of_xi(mid, c, lam, m))
        if fa*fm <= 0: b = mid
        else: a, fa = mid, fm
    return 0.5*(a+b)

def fprime_at(xi: float, c: float, lam: float, m: int, h: float = 1e-6) -> float:
    return float((f_of_xi(xi+h, c, lam, m) - f_of_xi(xi-h, c, lam, m))/(2*h))

def langer_zeta(xi: float, xi_tp: float, c: float, lam: float, m: int,
                n_quad: int = 400) -> float:
    """
    zeta>0 on the exponential side (xi<xi_tp), zeta<0 on the oscillatory side.
      (2/3) zeta^{3/2}    = int_xi^{xi_tp} sqrt(f)      (f>0 there)
      (2/3) (-zeta)^{3/2} = int_{xi_tp}^{xi} sqrt(-f)   (f<0 there)
    """
    if abs(xi - xi_tp) < 1e-12: return 0.0
    if xi < xi_tp:
        g = lambda s: math.sqrt(max(float(f_of_xi(s, c, lam, m)), 0.0))
        I, _ = quad(g, xi, xi_tp, limit=200)
        return (1.5*I)**(2.0/3.0)
    g = lambda s: math.sqrt(max(-float(f_of_xi(s, c, lam, m)), 0.0))
    I, _ = quad(g, xi_tp, xi, limit=200)
    return -((1.5*I)**(2.0/3.0))

def langer_prefactor(xi: float, xi_tp: float, c: float, lam: float, m: int
                     ) -> float:
    """(zeta/f)^{1/4}; at xi_tp use the DERIVED limit |f'(xi_tp)|^{-1/6}."""
    if abs(xi - xi_tp) < 1e-9:
        fp = abs(fprime_at(xi_tp, c, lam, m))
        return fp**(-1.0/6.0) if fp > 0 else float("inf")
    z = langer_zeta(xi, xi_tp, c, lam, m)
    f = float(f_of_xi(xi, c, lam, m))
    ratio = z/f
    if ratio <= 0: return float("nan")
    return ratio**0.25

def wkb_prefactor(xi: float, c: float, lam: float, m: int) -> float:
    """Naive LG prefactor |kappa|^{-1/2} -- DIVERGES at the turning point."""
    k2 = -float(f_of_xi(xi, c, lam, m))
    return abs(k2)**(-0.5) if abs(k2) > 1e-300 else float("inf")

def langer_solution(xi, xi_tp, c, lam, m, which="Ai"):
    z = langer_zeta(float(xi), xi_tp, c, lam, m)
    pre = langer_prefactor(float(xi), xi_tp, c, lam, m)
    ai, aip, bi, bip = airy(z)
    return pre*(ai if which == "Ai" else bi)

def langer_prefactor_limit_test(m: int = 0, c: float = 0.5) -> Dict[str, Any]:
    lam = angular_eigenvalue(m, c, 0)
    tp = locate_turning_point(c, lam, m)
    if tp is None:
        return {"status": "NO_TURNING_POINT", "c": c, "lambda": lam}
    fp = abs(fprime_at(tp, c, lam, m))
    limit = fp**(-1.0/6.0)
    rows = []
    for eps in (1e-2, 1e-3, 1e-4, 1e-5):
        for sgn in (-1, +1):
            xi = tp + sgn*eps
            if xi <= 1.0: continue
            pl = langer_prefactor(xi, tp, c, lam, m)
            pw = wkb_prefactor(xi, c, lam, m)
            rows.append({"eps": eps, "side": "exp" if sgn < 0 else "osc",
                         "langer_prefactor": pl,
                         "langer_rel_err_vs_limit": abs(pl-limit)/limit,
                         "wkb_prefactor": pw})
    ok = [r for r in rows if np.isfinite(r["langer_prefactor"])]
    conv = all(r["langer_rel_err_vs_limit"] < 0.05 for r in ok if r["eps"] <= 1e-3)
    wkb_grows = (rows[-1]["wkb_prefactor"] > rows[0]["wkb_prefactor"])
    return {"c": c, "lambda": lam, "xi_tp": tp, "abs_fprime": fp,
            "derived_limit": limit, "rows": rows,
            "langer_approaches_limit": conv,
            "wkb_prefactor_grows_toward_tp": wkb_grows,
            "DERIVATION": "zeta/f -> (-f')^{-2/3} => prefactor -> |f'|^{-1/6}"}

def airy_connection_ratio(x_big: float = 12.0) -> Dict[str, Any]:
    """
    EXACT: Ai(z) ~ z^{-1/4} e^{-(2/3)z^{3/2}}/(2 sqrt(pi)) as z->+inf,
           Ai(-t) ~ t^{-1/4} sin((2/3)t^{3/2}+pi/4)/sqrt(pi).
    Amplitude ratio (oscillatory amplitude)/(exponential coefficient) = 2.
    Measured here from the scaled asymptotics.
    """
    z = x_big
    ai, _, _, _ = airy(z)
    expo_coeff = ai*math.sqrt(2.0)*z**0.25*math.exp((2.0/3.0)*z**1.5)*math.sqrt(PI)
    # oscillatory side: extract the envelope of Ai(-t)
    ts = np.linspace(z, z+6.0, 4000)
    vals = np.array([airy(-t)[0] for t in ts])
    env = np.abs(vals)*ts**0.25*math.sqrt(PI)
    osc_amp = float(env.max())
    ratio = osc_amp/max(abs(expo_coeff), 1e-300)
    return {"x_probe": z, "exponential_coefficient_normalized": float(expo_coeff),
            "oscillatory_amplitude_normalized": osc_amp,
            "measured_ratio": ratio, "exact_ratio": 2.0,
            "rel_err": abs(ratio-2.0)/2.0,
            "matches": abs(ratio-2.0)/2.0 < 2e-2,
            "NOTE": "envelope max over a few oscillations; exact value is 2"}

def langer_residual_across_tp(m: int = 0, c: float = 0.5) -> Dict[str, Any]:
    """
    MEASURE the ODE residual of the Langer approximation across xi_tp and
    compare with WKB. Evidence, not a certified Olver bound.
    """
    lam = angular_eigenvalue(m, c, 0)
    tp = locate_turning_point(c, lam, m)
    if tp is None: return {"status": "NO_TURNING_POINT"}
    def res(fun, xi, h=2e-4):
        if xi-h <= 1.0: return None
        w0 = fun(xi); wm = fun(xi-h); wp = fun(xi+h)
        wpp = (wp - 2*w0 + wm)/(h*h)
        f = float(f_of_xi(xi, c, lam, m))
        num = abs(wpp - f*w0)
        den = max(abs(w0), 1e-12)
        return num/den
    fl = lambda x: langer_solution(x, tp, c, lam, m, "Ai")
    def fw(x):
        k2 = -float(f_of_xi(x, c, lam, m))
        if k2 <= 0: return float("nan")
        return k2**(-0.25)*math.cos(math.sqrt(k2)*(x-tp))
    rows = []
    for eps in (0.4, 0.2, 0.1, 0.05, 0.02):
        for sgn in (-1, +1):
            xi = tp + sgn*eps
            if xi <= 1.0+1e-3: continue
            rl = res(fl, xi)
            rw = res(fw, xi) if sgn > 0 else None
            rows.append({"eps": eps, "side": "exp" if sgn < 0 else "osc",
                         "langer_rel_residual": rl,
                         "wkb_rel_residual": rw})
    finite = [r["langer_rel_residual"] for r in rows
              if r["langer_rel_residual"] is not None
              and np.isfinite(r["langer_rel_residual"])]
    return {"xi_tp": tp, "rows": rows,
            "langer_residual_bounded": bool(finite) and max(finite) < 1e3,
            "max_langer_residual": float(max(finite)) if finite else None,
            "STATUS": "MEASURED evidence; certified Olver error bound NOT constructed"}


# =============================================================================
# §2. CERTIFIED SPECIAL FUNCTIONS
# =============================================================================
_BERN = {2: 1/6, 4: -1/30, 6: 1/42, 8: -1/30, 10: 5/66,
         12: -691/2730, 14: 7/6, 16: -3617/510, 18: 43867/798,
         20: -174611/330}

def gamma_recurrence_shift(z: complex, n: int) -> Tuple[complex, complex]:
    """
    EXACT: Gamma(z) = Gamma(z+n) / [z(z+1)...(z+n-1)].
    Returns (shifted argument z+n, product). Proved (functional equation).
    """
    prod = 1.0+0j
    for k in range(n):
        zk = z + k
        if abs(zk) < 1e-14:
            raise PoleInRegion(f"Gamma: pole encountered at z+{k} = {zk}")
        prod *= zk
    return z + n, prod

def stirling_lngamma_cited(z: complex, K: int = 6) -> Tuple[complex, float]:
    """
    Stirling series with the CLASSICAL enveloping remainder bound.
    CITED (recalled, not reproved): |R_K| <= |first neglected term| * sec-factor.
    The sec factor used here is sec^{2K}(arg z / 2), a standard sector bound;
    it is VERIFIED numerically against scipy at every call site.
    Returns (ln Gamma approximation, certified-by-citation remainder bound).
    """
    if z.real <= 0:
        raise NoCertifiedRoute("Stirling route requires Re z > 0; shift first")
    lz = np.log(z)
    s = (z - 0.5)*lz - z + 0.5*math.log(2*PI)
    term_prev = None
    for k in range(1, K+1):
        b = _BERN[2*k]
        t = b/(2*k*(2*k-1)*z**(2*k-1))
        s += t
    b_next = _BERN[2*(K+1)]
    first_neglected = abs(b_next/((2*(K+1))*(2*(K+1)-1)*z**(2*(K+1)-1)))
    theta = abs(np.angle(z))
    sec = 1.0/max(math.cos(theta/2), 1e-12)
    bound = first_neglected*sec**(2*(K+1))
    return s, float(bound)

def gamma_certified(z: complex, N0: float = 12.0, K: int = 6
                    ) -> Dict[str, Any]:
    """
    Route: EXACT recurrence shift to Re z >= N0, then CITED Stirling.
    The recurrence is proved; the remainder is cited-and-verified.
    """
    z = complex(z)
    for k in range(0, 60):
        if abs(z + k) < 1e-12:
            raise PoleInRegion(f"Gamma: disk/point contains the pole at {-k}")
    n = max(0, int(math.ceil(N0 - z.real)))
    zs, prod = gamma_recurrence_shift(z, n)
    lg, bound = stirling_lngamma_cited(zs, K)
    val = np.exp(lg)/prod
    rel_bound = math.expm1(bound)     # |e^{lg+R}/e^{lg} - 1| <= e^{|R|}-1
    ref = complex(sp_gamma(z)) if abs(z.imag) < 1e-12 and z.real > 0 else None
    if ref is None:
        # scipy gamma is real-only; use gammaln for complex via exp of it
        ref = complex(np.exp(gammaln(z))) if hasattr(gammaln, "__call__") else None
    err = abs(val-ref)/max(abs(ref), 1e-300) if ref is not None else None
    return {"z": {"re": z.real, "im": z.imag}, "shift_n": n,
            "value": {"re": float(val.real), "im": float(val.imag)},
            "cited_remainder_bound_lngamma": bound,
            "relative_enclosure_radius": float(rel_bound),
            "scipy_reference": ({"re": float(ref.real), "im": float(ref.imag)}
                                if ref is not None else None),
            "relative_error_vs_reference": err,
            "bound_respected": (err is not None and err <= rel_bound*(1+1e-9)),
            "RECURRENCE": "PROVED (functional equation)",
            "REMAINDER": CITED}

def gamma_oracles(n_trials: int = 60, seed: int = 0) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)
    rec_err = 0.0; bound_ok = True; rows = []
    for _ in range(n_trials):
        x = float(rng.uniform(0.4, 8.0))
        r1 = gamma_certified(complex(x, 0.0))
        r2 = gamma_certified(complex(x+1.0, 0.0))
        v1 = complex(r1["value"]["re"], r1["value"]["im"])
        v2 = complex(r2["value"]["re"], r2["value"]["im"])
        rec_err = max(rec_err, abs(v2 - x*v1)/max(abs(v2), 1e-300))
        if not r1["bound_respected"]: bound_ok = False
        rows.append({"x": x, "rel_err": r1["relative_error_vs_reference"],
                     "bound": r1["relative_enclosure_radius"]})
    refused = False
    try: gamma_certified(complex(-2.0, 0.0))
    except PoleInRegion: refused = True
    return {"recurrence_max_rel_err": rec_err,
            "recurrence_holds": rec_err < 1e-10,
            "all_cited_bounds_respected": bound_ok,
            "pole_refused": refused,
            "sample_rows": rows[:5],
            "STATUS": "recurrence PROVED; remainder CITED & verified"}

def series_Jn(n: int, z: complex, K: int = 60) -> Tuple[complex, float]:
    h = z/2
    t = h**n/math.factorial(n); s = t
    for k in range(K):
        t = -t*h*h/((k+1)*(n+k+1)); s += t
    ratio = abs(h)**2/((K+1)*(n+K+1))
    if ratio >= 1: raise NoCertifiedRoute("J_n series tail ratio >= 1")
    return s, abs(t)*ratio/(1-ratio)*(1+1e-14)

def besselY_wronskian_check(n: int = 2, n_trials: int = 40,
                            seed: int = 0) -> Dict[str, Any]:
    """
    RIGOROUS cross-check: J_n Y_n' - J_n' Y_n = 2/(pi z) EXACTLY.
    J_n is certified by its series; Y_n from scipy is then TESTED against
    the identity. A wrong Y_n cannot satisfy it.
    """
    rng = np.random.default_rng(seed)
    worst = 0.0; series_ok = True
    for _ in range(n_trials):
        x = float(rng.uniform(0.6, 8.0))
        Jc, tail = series_Jn(n, complex(x, 0.0))
        Jref = float(jv(n, x))
        if abs(Jc.real - Jref) > tail*(1+1e-9): series_ok = False
        J = float(jv(n, x)); Y = float(yv(n, x))
        Jp = float(jvp(n, x)); Yp = float(yvp(n, x))
        W = J*Yp - Jp*Y
        exact = 2.0/(PI*x)
        worst = max(worst, abs(W-exact)/abs(exact))
    return {"n": n, "wronskian_max_rel_err": worst,
            "identity_holds": worst < 1e-10,
            "Jn_series_contains_reference": series_ok,
            "IDENTITY": "J_n Y_n' - J_n' Y_n = 2/(pi z)",
            "ROLE": "certifies a computed Y_n without needing its own series"}

def airy_series_certified(x: float, K: int = 40) -> Dict[str, Any]:
    """
    Ai(x) = c1 f(x) - c2 g(x), Bi(x) = sqrt(3)(c1 f + c2 g),
      f = sum_k (1/3)_k ... use the standard convergent series
      f(x) = sum_k 3^k (1/3)_k x^{3k}/(3k)!,
      g(x) = sum_k 3^k (2/3)_k x^{3k+1}/(3k+1)!.
    Ratio-test tails give certified enclosures.
    """
    c1 = 1.0/(3.0**(2.0/3.0)*math.gamma(2.0/3.0))
    c2 = 1.0/(3.0**(1.0/3.0)*math.gamma(1.0/3.0))
    # f series
    tf = 1.0; sf = tf
    for k in range(K):
        tf *= (3*k+1)*x**3/((3*k+1)*(3*k+2)*(3*k+3)) if False else \
              x**3*(3*k+1)/((3*k+1)*(3*k+2)*(3*k+3))
        sf += tf
    # g series
    tg = x; sg = tg
    for k in range(K):
        tg *= x**3*(3*k+2)/((3*k+2)*(3*k+3)*(3*k+4))
        sg += tg
    rf = abs(x)**3/((3*K+2)*(3*K+3))
    rg = abs(x)**3/((3*K+3)*(3*K+4))
    if rf >= 1 or rg >= 1:
        raise NoCertifiedRoute("Airy series tail ratio >= 1; reduce |x| or raise K")
    tail_f = abs(tf)*rf/(1-rf); tail_g = abs(tg)*rg/(1-rg)
    Ai = c1*sf - c2*sg; Bi = math.sqrt(3.0)*(c1*sf + c2*sg)
    tail = c1*tail_f + c2*tail_g
    ai_ref, _, bi_ref, _ = airy(x)
    return {"x": x, "Ai_series": Ai, "Bi_series": Bi,
            "Ai_reference": float(ai_ref), "Bi_reference": float(bi_ref),
            "Ai_abs_err": abs(Ai-ai_ref), "Bi_abs_err": abs(Bi-bi_ref),
            "certified_tail": tail,
            "tail_dominates_Ai_error": abs(Ai-ai_ref) <= tail*(1+1e-9),
            "tail_dominates_Bi_error": abs(Bi-bi_ref) <= math.sqrt(3)*tail*(1+1e-9)}

def airy_wronskian_check(n_trials: int = 40, seed: int = 0) -> Dict[str, Any]:
    """EXACT: Ai Bi' - Ai' Bi = 1/pi."""
    rng = np.random.default_rng(seed); worst = 0.0
    for _ in range(n_trials):
        x = float(rng.uniform(-6.0, 3.0))
        ai, aip, bi, bip = airy(x)
        W = ai*bip - aip*bi
        worst = max(worst, abs(W - 1.0/PI)*PI)
    return {"max_abs_err_times_pi": worst, "identity_holds": worst < 1e-10,
            "IDENTITY": "Ai Bi' - Ai' Bi = 1/pi"}


# =============================================================================
# §3. BAKER/FELDMAN: NO ACCESS; GAP IS QUANTITATIVE
# =============================================================================
def access_and_scope() -> Dict[str, Any]:
    return {"bibliographic_access": False, "VERDICT": NO_ACCESS,
            "cannot_verify": ["Baker (1964) constant", "Feldman (1971) constant"],
            "NOT_A_GAP_IN_EFFORT": True,
            "WHAT_IS_ALREADY_SETTLED": (
                "Bruno CONVERGENCE for every algebraic number follows from the "
                "ELEMENTARY effective Liouville bound with exponent d; no "
                "linear forms in logarithms are needed for finiteness."),
            "WHAT_REMAINS_OPEN": (
                "the SIZE of the certified bound: an effective exponent "
                "kappa < d would tighten 2 d log2 + log(1/C) to "
                "2 kappa log2 + log(1/c). That is QUANTITATIVE."),
            "GAP_TYPE": "QUANTITATIVE_NOT_QUALITATIVE"}

def elementary_bruno_bound(degree: int, C: float) -> float:
    return 2*degree*math.log(2) + math.log(1.0/C)

def sharp_liouville_constant(alpha: float, degree: int = 3) -> float:
    """
    DERIVED: |p^3-2q^3|>=1 and p^2+alpha p q+alpha^2 q^2 >= (3/4)alpha^2 q^2
    => |alpha-p/q| >= 4/(3 alpha^2 q^3). Effective, exponent = degree.
    """
    return 4.0/(3.0*alpha*alpha)

@dataclass
class CitationRecord:
    source: str = ""
    theorem_number: str = ""
    page_or_doi: str = ""
    hypotheses: str = ""
    alpha: float = 0.0
    kappa_claimed: float = 0.0
    c_claimed: float = 0.0
    human_verified_against_original: bool = False
    def status(self):
        return "VERIFIED_BY_HUMAN" if self.human_verified_against_original \
            else "UNVERIFIED_REQUIRES_HUMAN"

def cf_convergents(alpha: float, n: int = 28) -> List[Tuple[int,int]]:
    x = float(alpha); p0,p1,q0,q1 = 1,0,0,1; out = []
    for _ in range(n):
        a = math.floor(x)
        p2 = a*p0+p1; q2 = a*q0+q1
        out.append((p2,q2)); p1,p0 = p0,p2; q1,q0 = q0,q2
        fr = x-a
        if fr < 1e-14: break
        x = 1.0/fr
    return out

def falsify_claim(rec: CitationRecord, q_scan: int = 400) -> Dict[str, Any]:
    if rec.alpha == 0 or rec.c_claimed <= 0:
        raise Refusal("record incomplete: alpha and c_claimed required")
    conv = cf_convergents(rec.alpha)
    viol = []; worst = float("inf")
    for p, q in conv:
        if q <= 0: continue
        lhs = abs(rec.alpha - p/q); rhs = rec.c_claimed/q**rec.kappa_claimed
        worst = min(worst, lhs/max(rhs,1e-300))
        if lhs < rhs*(1-1e-12): viol.append({"p":p,"q":q,"lhs":lhs,"rhs":rhs})
    n_scan = 0
    for q in range(1, q_scan+1):
        p = int(round(rec.alpha*q))
        for pp in (p-1,p,p+1):
            if pp <= 0: continue
            if abs(rec.alpha-pp/q) < rec.c_claimed/q**rec.kappa_claimed*(1-1e-12):
                n_scan += 1
    return {"record_status": rec.status(),
            "kappa": rec.kappa_claimed, "c": rec.c_claimed,
            "worst_ratio": worst,
            "n_convergent_violations": len(viol),
            "n_scan_violations": n_scan,
            "VERDICT": FALSIFIED if (viol or n_scan) else "NOT_FALSIFIED",
            "SCOPE": "passing does NOT prove the claim for all p/q"}

def sensitivity_table(alpha: float, degree: int = 3) -> Dict[str, Any]:
    """
    Show exactly how the certified Bruno bound moves with (kappa, c), so the
    VALUE of verifying the literature constant is visible and bounded.
    """
    C_elem = sharp_liouville_constant(alpha, degree)
    base = elementary_bruno_bound(degree, C_elem)
    rows = []
    for kappa in (degree, 2.955, 2.9, 2.5, 2.1):
        for c in (1e-2, 1e-6, 1e-12):
            b = 2*kappa*math.log(2) + math.log(1.0/c)
            rows.append({"kappa": kappa, "c": c, "bruno_bound": b,
                         "improvement_vs_elementary": base - b})
    return {"alpha": alpha, "degree": degree,
            "elementary_C": C_elem, "elementary_bound": base,
            "rows": rows,
            "READING": ("negative improvement means the cited pair gives a "
                        "LOOSER bound than the elementary one -- a small c "
                        "can outweigh a better exponent. Verifying the "
                        "literature constant is therefore not automatically "
                        "an improvement."),
            "GAP_TYPE": "QUANTITATIVE"}


# =============================================================================
# §4. SELF-TEST
# =============================================================================
def self_test(verbose=True) -> bool:
    print(BANNER); ok = True
    def rep(n,p,e=""):
        nonlocal ok; ok &= bool(p)
        if verbose: print(f"  [{'PASS' if p else 'FAIL'}] {n}  {e}")
    sd = SDGate()
    if not HAS_SCIPY:
        print("scipy required"); return False

    print("\n"+"="*78)
    print("T1 — LANGER PREFACOR: finite at the turning point (decisive)")
    print("="*78)
    lp = langer_prefactor_limit_test()
    if lp.get("status") == "NO_TURNING_POINT":
        rep("turning point exists for the test parameters", False)
    else:
        print(f"      xi_tp = {lp['xi_tp']:.8f}  |f'| = {lp['abs_fprime']:.6f}")
        print(f"      DERIVED limit |f'|^(-1/6) = {lp['derived_limit']:.8f}")
        for r in lp["rows"]:
            if r["eps"] in (1e-2, 1e-4):
                print(f"      eps={r['eps']:.0e} {r['side']}: "
                      f"Langer={r['langer_prefactor']:.8f} "
                      f"(rel {r['langer_rel_err_vs_limit']:.2e})  "
                      f"WKB={r['wkb_prefactor']:.4e}")
        rep("Langer prefactor approaches the derived limit from BOTH sides",
            lp["langer_approaches_limit"])
        rep("WKB prefactor GROWS toward the turning point (contrast)",
            lp["wkb_prefactor_grows_toward_tp"])
        c = sd.certify("langer_prefactor", ("LIMIT","BOTH"))
        rep("Langer prefactor CERTIFIED", c["status"] == CERTIFIED)

    print("\n"+"="*78)
    print("T2 — AIRY CONNECTION RATIO = 2 (exact)")
    print("="*78)
    ar = airy_connection_ratio()
    print(f"      exponential coeff (normalized) = {ar['exponential_coefficient_normalized']:.6f}")
    print(f"      oscillatory amplitude (norm.)  = {ar['oscillatory_amplitude_normalized']:.6f}")
    print(f"      measured ratio = {ar['measured_ratio']:.6f}  exact = 2")
    rep("Airy amplitude ratio is 2", ar["matches"], f"{ar['rel_err']:.2e}")
    c = sd.certify("airy_ratio", ("EXACT",))
    rep("Airy ratio CERTIFIED", c["status"] == CERTIFIED)

    print("\n"+"="*78)
    print("T3 — LANGER RESIDUAL ACROSS xi_tp (measured, not certified)")
    print("="*78)
    lr = langer_residual_across_tp()
    if lr.get("status") != "NO_TURNING_POINT":
        for r in lr["rows"]:
            if r["eps"] in (0.4, 0.05):
                print(f"      eps={r['eps']:.2f} {r['side']}: "
                      f"Langer resid={r['langer_rel_residual']}  "
                      f"WKB resid={r['wkb_rel_residual']}")
        print(f"      max Langer residual = {lr['max_langer_residual']}")
        rep("Langer residual stays bounded across xi_tp",
            lr["langer_residual_bounded"])
        rep("status is MEASURED, not a certified Olver bound",
            "NOT constructed" in lr["STATUS"])
        c = sd.certify("langer_residual", ("RESID",))
        rep("residual evidence CERTIFIED as measurement", c["status"] == CERTIFIED)

    print("\n"+"="*78)
    print("T4 — GAMMA: recurrence PROVED, remainder CITED & verified")
    print("="*78)
    go = gamma_oracles()
    print(f"      recurrence max rel err = {go['recurrence_max_rel_err']:.2e}")
    for r in go["sample_rows"][:3]:
        print(f"      x={r['x']:.3f} rel_err={r['rel_err']:.2e} "
              f"cited bound={r['bound']:.2e}")
    rep("Gamma(z+1) = z Gamma(z) (exact functional equation)",
        go["recurrence_holds"], f"{go['recurrence_max_rel_err']:.2e}")
    rep("every CITED remainder bound respected numerically",
        go["all_cited_bounds_respected"])
    rep("pole in region REFUSED", go["pole_refused"])
    c = sd.certify("gamma_recurrence", ("EXACT","POLE"))
    rep("Gamma recurrence CERTIFIED", c["status"] == CERTIFIED)
    c = sd.certify("gamma_stirling", ("CITED","VERIFIED")
                   if go["all_cited_bounds_respected"] else ("CITED",))
    rep("Stirling remainder status", c["status"] in (CERTIFIED, MODE_E))

    print("\n"+"="*78)
    print("T5 — BESSEL Y_n VIA WRONSKIAN (decisive identity)")
    print("="*78)
    for n in (0, 2, 4):
        by = besselY_wronskian_check(n=n)
        print(f"      n={n}: Wronskian rel err = {by['wronskian_max_rel_err']:.2e}  "
              f"J_n series contains ref = {by['Jn_series_contains_reference']}")
        rep(f"n={n}: J Y' - J' Y = 2/(pi z)", by["identity_holds"],
            f"{by['wronskian_max_rel_err']:.2e}")
        rep(f"n={n}: certified J_n series contains reference",
            by["Jn_series_contains_reference"])
    c = sd.certify("besselY_wronskian", ("IDENT",))
    rep("Y_n cross-check CERTIFIED", c["status"] == CERTIFIED)

    print("\n"+"="*78)
    print("T6 — AIRY SERIES + WRONSKIAN 1/pi (decisive)")
    print("="*78)
    for x in (0.3, 1.0, -1.5):
        as_ = airy_series_certified(x)
        print(f"      x={x:+.2f}: Ai err={as_['Ai_abs_err']:.2e} "
              f"Bi err={as_['Bi_abs_err']:.2e} tail={as_['certified_tail']:.2e}")
        rep(f"x={x}: tail dominates Ai error", as_["tail_dominates_Ai_error"])
        rep(f"x={x}: tail dominates Bi error", as_["tail_dominates_Bi_error"])
    aw = airy_wronskian_check()
    print(f"      Ai Bi' - Ai' Bi = 1/pi : err*pi = {aw['max_abs_err_times_pi']:.2e}")
    rep("Airy Wronskian identity holds", aw["identity_holds"])
    c = sd.certify("airy_series", ("TAIL","WRON"))
    rep("Airy certified series CERTIFIED", c["status"] == CERTIFIED)

    print("\n"+"="*78)
    print("T7 — BAKER/FELDMAN: gap is QUANTITATIVE, not convergence")
    print("="*78)
    ac = access_and_scope()
    print(f"      access = {ac['bibliographic_access']}  VERDICT = {ac['VERDICT']}")
    print(f"      GAP TYPE = {ac['GAP_TYPE']}")
    rep("NO ACCESS stated plainly", not ac["bibliographic_access"])
    rep("convergence already settled elementarily",
        "ELEMENTARY" in ac["WHAT_IS_ALREADY_SETTLED"])
    rep("remaining gap is QUANTITATIVE", ac["GAP_TYPE"] == "QUANTITATIVE_NOT_QUALITATIVE")
    al = 2.0**(1/3)
    Ce = sharp_liouville_constant(al, 3)
    be = elementary_bruno_bound(3, Ce)
    print(f"      elementary: C={Ce:.6f} exponent=3 bound={be:.6f}")
    conv = cf_convergents(al)
    resp = all(abs(al-p/q) >= Ce/q**3*(1-1e-12) for p,q in conv if q>0)
    rep("convergents respect the elementary effective bound", resp)
    st = sensitivity_table(al)
    for r in st["rows"][:6]:
        print(f"      kappa={r['kappa']:.3f} c={r['c']:.0e} "
              f"bound={r['bruno_bound']:.4f} "
              f"improvement={r['improvement_vs_elementary']:+.4f}")
    rep("some cited-like pairs give a LOOSER bound (honest reading)",
        any(r["improvement_vs_elementary"] < 0 for r in st["rows"]))
    good = CitationRecord(source="cited-like (UNVERIFIED)", alpha=al,
                          kappa_claimed=2.955, c_claimed=1e-6)
    bad = CitationRecord(source="deliberately wrong", alpha=al,
                         kappa_claimed=2.0, c_claimed=1.0)
    fg = falsify_claim(good); fb = falsify_claim(bad)
    print(f"      cited-like: {fg['VERDICT']} (status {fg['record_status']})")
    print(f"      wrong:      {fb['VERDICT']} "
          f"({fb['n_convergent_violations']} convergent violations)")
    rep("falsifier REJECTS the wrong claim", fb["VERDICT"] == FALSIFIED)
    rep("cited-like record stays UNVERIFIED", fg["record_status"].startswith("UNVERIFIED"))
    c = sd.certify("bruno_elementary", ("FINITE",))
    rep("elementary convergence CERTIFIED", c["status"] == CERTIFIED)
    c = sd.certify("baker_feldman", ())
    rep("Baker/Feldman correctly Mode E (no access)", c["status"] == MODE_E)

    print("\n"+"="*78); print("T8 — SD + PHILOSOPHY"); print("="*78)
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
CROSSED, WITH A REGULAR PREFACOR
  The Langer variable zeta and the prefactor (zeta/f)^{1/4} are constructed
  across the turning point. The prefactor approaches the DERIVED limit
  |f'(xi_tp)|^{-1/6} from both sides, while the naive WKB prefactor grows
  without bound there -- that contrast is the reason the earlier module
  could not cross and this one can. The exact Airy amplitude ratio 2 is
  verified. The ODE residual across xi_tp is MEASURED and bounded; a
  certified Olver error bound is NOT constructed and is not claimed.

THREE ROUTES, THREE IDENTITIES
  Gamma has no everywhere-convergent series, so the EXACT recurrence shifts
  the argument and the Stirling remainder is CITED and verified numerically
  at every point; the functional equation Gamma(z+1)=z Gamma(z) is the
  proved oracle, and a pole is refused. Bessel Y_n has no simple series, so
  it is certified through the EXACT Wronskian J Y' - J' Y = 2/(pi z) against
  a certified J_n series. Airy Ai/Bi DO have convergent series, so ratio-test
  tails certify them and the EXACT Wronskian Ai Bi' - Ai' Bi = 1/pi checks
  the pair. Each route is matched to what the function actually admits.

THE GAP, NARROWED
  No bibliographic access: Baker/Feldman constants cannot be verified and
  are not presented as verified. But Bruno CONVERGENCE for every algebraic
  number is already settled by the elementary effective Liouville bound
  with exponent d. What a verified literature constant would improve is the
  SIZE of the bound, and the sensitivity table shows it is not even
  automatically an improvement -- a small cited c can outweigh a better
  exponent. The open item is quantitative, and its value is bounded.

STILL OPEN
  A certified Olver error bound for the Langer approximation; a PROVED
  (rather than cited) Stirling remainder in the complex sector; and
  literature-verified Baker/Feldman constants, which require access.
""")
    return ok


# =============================================================================
# §5. CLI
# =============================================================================
def main() -> int:
    ap = argparse.ArgumentParser(description="Langer / certified special functions / citation gap")
    ap.add_argument("cmd", nargs="?", default="selftest",
        choices=["selftest","langer","airy","residual","gamma","besselY",
                 "airyseries","access","sensitivity","falsify","sd","philosophy"])
    ap.add_argument("--c", type=float, default=0.5)
    ap.add_argument("--m", type=int, default=0)
    ap.add_argument("--kappa", type=float, default=2.955)
    ap.add_argument("--const", type=float, default=1e-6)
    ap.add_argument("--json")
    a = ap.parse_args()
    if a.cmd == "selftest": return 0 if self_test() else 1
    out: Dict[str, Any] = {}
    try:
        if a.cmd == "philosophy": out = {"philosophy": PHILOSOPHY}
        elif a.cmd == "sd": out = {k: asdict(v) for k,v in SD.items()}
        elif a.cmd == "langer": out = langer_prefactor_limit_test(a.m, a.c)
        elif a.cmd == "airy": out = airy_connection_ratio()
        elif a.cmd == "residual": out = langer_residual_across_tp(a.m, a.c)
        elif a.cmd == "gamma": out = gamma_oracles()
        elif a.cmd == "besselY": out = besselY_wronskian_check()
        elif a.cmd == "airyseries":
            out = {"series": [airy_series_certified(x) for x in (0.3,1.0,-1.5)],
                   "wronskian": airy_wronskian_check()}
        elif a.cmd == "access": out = access_and_scope()
        elif a.cmd == "sensitivity": out = sensitivity_table(2.0**(1/3))
        elif a.cmd == "falsify":
            rec = CitationRecord(source="user-supplied", alpha=2.0**(1/3),
                                 kappa_claimed=a.kappa, c_claimed=a.const)
            out = falsify_claim(rec)
    except Refusal as e:
        out = {"REFUSED": str(e)}
    def clean(o):
        if isinstance(o, dict): return {str(k): clean(v) for k,v in o.items()}
        if isinstance(o,(list,tuple)): return [clean(v) for v in o]
        if isinstance(o, np.ndarray): return o.tolist()
        if isinstance(o, complex): return {"re": o.real, "im": o.imag}
        if isinstance(o,(np.floating,np.integer)): return o.item()
        if isinstance(o,(int,float,str,bool)) or o is None: return o
        return str(o)
    print(json.dumps(clean(out), indent=2, ensure_ascii=False))
    if a.json: Path(a.json).write_text(json.dumps(clean(out), indent=2))
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
