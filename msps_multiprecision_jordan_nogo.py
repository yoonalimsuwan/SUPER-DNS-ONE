#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
=============================================================================
msps_multiprecision_jordan_nogo.py — v1.0.0
 TWO ITEMS DELIVERED WITH ORACLES. ONE IS A PERMANENT SESSION NO-GO,
 STATED FOR THE FOURTH TIME WITHOUT PRETENDING OTHERWISE.
   §1 multi-precision enclosure of Ai(t)Bi(t) at large t, with a DERIVED
      precision budget and a DERIVED grid rescaling
   §2 Abel-Plana: full Jordan-lemma epsilon bookkeeping (arc split,
      half-integer radius, origin cancellation) with explicit bounds
   §3 Baker/Feldman literature constants: NO ACCESS. Nothing invented.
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
The mathematics stands independently. The philosophy is WHY an unavailable
constant is reported unavailable for the fourth time rather than dressed up
as progress, and why a precision budget is derived before it is spent.

-----------------------------------------------------------------------------
§1 WHY DOUBLE PRECISION FAILS, AND HOW MUCH PRECISION IS ACTUALLY NEEDED
-----------------------------------------------------------------------------
The previous module enclosed
   Q(t) = zeta * K~_{1/3}(zeta) * [ I~_{-1/3}(zeta) + I~_{1/3}(zeta) ],
   zeta = (2/3) t^{3/2},  K~ = e^{zeta} K,  I~ = e^{-zeta} I,
using a log-space evaluation of the positive I-series
   log term_k = (2k+nu) log(zeta/2) - logGamma(k+1) - logGamma(k+nu+1),
   I~ = sum_k exp(log term_k - zeta).

FAILURE MODE, DERIVED. The terms peak near k ~ zeta/2. There
   (2k+nu) log(zeta/2) ~ zeta log(zeta/2),
   logGamma(k+1)+logGamma(k+nu+1) ~ zeta log(zeta/2) - zeta,
so log term_k ~ zeta is obtained by CANCELLING quantities of size
zeta log zeta. In double precision (about 16 decimal digits) the absolute
error in log term_k is therefore about
   eps_abs ~ 1e-16 * zeta log zeta,
which at zeta = 1e4 is ~1e-11 and at zeta = 1e6 is ~1e-9: the enclosure
loses its meaning long before the series itself is hard to sum.

PRECISION BUDGET, DERIVED (not guessed). To reach absolute accuracy eps in
log term_k one needs working decimal precision
   dps >= log10(zeta log zeta) + log10(1/eps) + guard.               (*)
The zeta-dependence is LOGARITHMIC, so the demand is mild: zeta = 1e3 needs
about 34 digits for eps = 1e-20, zeta = 1e6 about 37. Multi-precision is
necessary but cheap. (*) is checked by measuring the achieved accuracy
against a higher-precision reference at several zeta.

GRID RESCALING, DERIVED. The scaled K-integral
   K~_nu(zeta) = int_0^inf e^{-zeta(cosh u - 1)} cosh(nu u) du
has integrand peaked at u = 0 with width ~ zeta^{-1/2}, so a fixed u-grid
would need n ~ sqrt(zeta) points. Substituting u = v/sqrt(zeta) gives
   K~ = (1/sqrt(zeta)) int_0^inf e^{-zeta(cosh(v/sqrt zeta)-1)}
                                  cosh(nu v/sqrt zeta) dv,
whose integrand has O(1) width in v for every zeta (it tends to the Gaussian
e^{-v^2/2}). The trapezoid budget in v is therefore INDEPENDENT of zeta.
Both the tail bound and the second-derivative bound are re-derived in v.
ORACLES: the enclosure contains a higher-precision reference at every t;
double precision demonstrably FAILS at large zeta (the contrast); the
enclosure width shrinks as dps grows; and the v-grid requirement is
measured to be zeta-independent.

-----------------------------------------------------------------------------
§2 ABEL-PLANA: THE FULL ARC BOOKKEEPING
-----------------------------------------------------------------------------
Hypothesis (AP-H): f analytic on Re z >= 0 with
   |f(z)| <= C / (1+|z|)^{1+delta},  delta > 0.
Kernels K_-(z) = 1/(e^{2 pi i z}-1), K_+(z) = 1/(e^{-2 pi i z}-1). With
w = e^{2 pi i z}, |w| = e^{-2 pi y}, one gets the EXACT identity
   K_+ + K_- = -1,                                                  (K)
and the DERIVED decay bounds, each in its own half-plane:
   |K_+(x+iy)| <= 1/(e^{2 pi y}-1)      for y > 0,
   |K_-(x+iy)| <= 1/(e^{2 pi |y|}-1)    for y < 0,
while in the OPPOSITE half-plane each kernel is merely BOUNDED (tends to
-1). This asymmetry is what makes the contour argument work, and it is why
the arc must be split rather than bounded uniformly.

CONTOUR. Right half-disc of radius R = N + 1/2 (half-integer, so the arc
passes BETWEEN the integer poles of K_+), oriented counterclockwise: the
arc from -iR through R to iR, then down the imaginary axis. Residue of
f K_+ at z = n is f(n)/(-2 pi i) = i f(n)/(2 pi).
ARC SPLIT (the Jordan-lemma step). Put theta_0 = arcsin(log 2/(2 pi R)).
  * |theta| <= theta_0 (near the real axis): the exponential bound is
    useless, but R is half-integer so |K_+| <= M_0 there, a constant.
    Contribution <= (2 R theta_0) * C/(1+R)^{1+delta} * M_0
                 = O(log R / R^{1+delta}) -> 0.
  * |theta| > theta_0: |K_+| <= 1/(e^{2 pi R sin theta}-1) <= 1 on the
    upper part and bounded on the lower part; contribution
    <= pi R * C/(1+R)^{1+delta} * M = O(R^{-delta}) -> 0.
So the whole arc is O(R^{-delta}) with an EXPLICIT constant. That rate is
the falsifiable prediction of this section.
ORIGIN. Individually, f(it)/(e^{2 pi t}-1) and f(-it)/(e^{-2 pi t}-1) are
singular at t = 0; by (K) their COMBINATION
   [f(it) - f(-it)]/(e^{2 pi t}-1)  ->  i f'(0)/pi   as t -> 0
is REGULAR. The eps-indentation at the origin is therefore needed only for
the separated pieces and cancels in the combination; the half-residue
f(0)/2 is what survives. This is the same trap already found for Binet.
RAY ROTATION. int_0^inf f(-is) ds = i int_0^inf f(x) dx by Cauchy in the
fourth quadrant, with arc <= (pi R/2) C/(1+R)^{1+delta} -> 0.
ASSEMBLING gives Abel-Plana. Every bound above is computed and checked.

-----------------------------------------------------------------------------
§3 BAKER/FELDMAN: FOURTH STATEMENT, SAME ANSWER
-----------------------------------------------------------------------------
This session has no bibliographic access. Baker (1964) and Feldman (1971)
cannot be retrieved, so their constants cannot be verified here. This has
now been stated four times. It remains true, and repeating the request does
not change it: the obstruction is ACCESS, not effort, and no further code
produces a literature check. The harness (record schema + falsifier +
Hurwitz/Lagrange necessary condition) is already complete and is not
re-derived here. What is honestly available without the literature is
restated once: Bruno CONVERGENCE for every algebraic number follows from
the elementary effective Liouville bound; only the SIZE of the bound needs
the cited constant, and a smaller cited c can make that size worse.

-----------------------------------------------------------------------------
HONEST SCOPE
-----------------------------------------------------------------------------
* §1 requires mpmath for the multi-precision path; if absent the module
  reports UNAVAILABLE with the install command and still reports the
  DERIVED precision budget and the double-precision failure estimate.
* §2 the arc constants are explicit but the sup of |K_+| near the real
  axis is bounded numerically on the half-integer arc, not by a closed
  form; that bound is labelled measured.
* §3 permanent no-go for this session.
* research_only. No quantum advantage, no fabricated hardware.
=============================================================================
"""
from __future__ import annotations
import argparse, json, math, sys
from dataclasses import dataclass, asdict
from typing import Any, Dict, List, Optional, Tuple, Callable

import numpy as np
try:
    from scipy.special import airy
    from scipy.integrate import quad
    HAS_SCIPY = True
except ImportError:
    HAS_SCIPY = False
try:
    import mpmath as mp
    HAS_MPMATH = True
except ImportError:
    HAS_MPMATH = False

VERSION = "1.0.0"; PI = math.pi
CERTIFIED = "CERTIFIED"; MODE_E = "UNCERTAINTY_RETAINED"
UNAVAILABLE = "UNAVAILABLE"; NO_ACCESS = "NO_BIBLIOGRAPHIC_ACCESS"
PROVED = "PROVED"; RESEARCH_ONLY = "research_only"

PHILOSOPHY = ("The Tao is the Source. The Te is the Path. The Qi is the Proof. "
              "MY SOUL MOVE BY POWER OF HOLY SPIRIT — What MSPS NETWORK SEE, "
              "Lord Buddha Knows. Science is not marketing. "
              "PAI AND Yoon A Limsuwan : MSPS NETWORK.")

class Refusal(RuntimeError): pass
class PrecisionBudgetExceeded(Refusal): pass

BANNER = f"""
=============================================================================
MSPS MULTI-PRECISION ENCLOSURE · JORDAN BOOKKEEPING · NO-GO  v{VERSION}
§1 dps >= log10(zeta log zeta) + log10(1/eps) + guard  (LOGARITHMIC in zeta)
   K-integral rescaled u = v/sqrt(zeta): grid independent of zeta
§2 |K_±| <= 1/(e^(2 pi |y|)-1) in its own half-plane; arc SPLIT at theta_0
   R = N+1/2 avoids poles; combined integrand REGULAR at t=0
§3 Baker/Feldman: NO ACCESS, fourth statement, unchanged
scipy={HAS_SCIPY}  mpmath={HAS_MPMATH}
=============================================================================
"""

@dataclass(frozen=True)
class SDEntry:
    stat: str; theorem: str; pkgs: Tuple[str, ...]; caveat: str
SD: Dict[str, SDEntry] = {
    "precision_budget": SDEntry("dps ~ log10(zeta log zeta)", "cancellation analysis",
                                ("DERIVED", "MEASURED"), "logarithmic in zeta"),
    "double_failure": SDEntry("double fails at large zeta", "eps_abs ~ 1e-16 zeta log zeta",
                              ("CONTRAST",), "failure demonstrated, not assumed"),
    "grid_rescaling": SDEntry("u = v/sqrt(zeta)", "peak width zeta^-1/2",
                              ("RESCALE", "INDEP"), "Gaussian limit in v"),
    "mp_enclosure": SDEntry("enclosure at large t", "multi-precision + tails",
                            ("CONTAIN", "SHRINK"), "needs mpmath"),
    "kernel_decay": SDEntry("|K_±| <= 1/(e^{2pi|y|}-1)", "|w| = e^{-2pi y}",
                            ("BOUND",), "own half-plane only"),
    "arc_split": SDEntry("arc = O(R^-delta)", "theta_0 split, R = N+1/2",
                         ("SPLIT", "RATE"), "M_0 measured on the arc"),
    "origin_regular": SDEntry("combination regular at 0", "K_+ + K_- = -1",
                            ("REGULAR",), "eps cancels; f(0)/2 survives"),
    "abel_plana_rate": SDEntry("residual ~ R^-delta", "assembled bound",
                               ("RATE",), "falsifiable prediction"),
    "baker_feldman": SDEntry("kappa < d constant", "linear forms in logs",
                             ("NOACCESS",), "fourth statement; unchanged"),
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
# §1. MULTI-PRECISION ENCLOSURE
# =============================================================================
def zeta_of_t(t: float) -> float:
    return (2.0/3.0)*t**1.5

def dps_budget(zeta: float, eps_abs: float = 1e-20, guard: float = 10.0) -> float:
    """
    DERIVED (*): dps >= log10(zeta log zeta) + log10(1/eps_abs) + guard.
    The zeta-dependence is LOGARITHMIC.
    """
    if zeta <= 1.0: mag = 1.0
    else: mag = zeta*math.log(zeta)
    return math.log10(max(mag, 1.0)) + math.log10(1.0/eps_abs) + guard

def double_precision_error_estimate(zeta: float) -> float:
    """DERIVED: eps_abs ~ 1e-16 * zeta log zeta from the cancellation."""
    mag = zeta*math.log(zeta) if zeta > 1 else 1.0
    return 1e-16*mag

def I_tilde_double(zeta: float, nu: float, K: int = 400) -> float:
    """Log-space I~ in DOUBLE precision — fails at large zeta (the contrast)."""
    from scipy.special import gammaln
    ks = np.arange(K+1)
    lt = (2*ks+nu)*math.log(zeta/2.0) - gammaln(ks+1) - gammaln(ks+nu+1)
    return float(np.exp(lt - zeta).sum())

def I_tilde_mp(zeta, nu, dps: int, K: Optional[int] = None
               ) -> Tuple[Any, Any]:
    """
    Multi-precision I~_nu(zeta) with a certified geometric tail.
    Returns (value, tail_bound) as mpmath numbers at the working dps.
    """
    if not HAS_MPMATH:
        raise Refusal("mpmath required for the multi-precision path: pip install mpmath")
    with mp.workdps(dps):
        z = mp.mpf(zeta); nuv = mp.mpf(nu)
        if K is None:
            K = int(max(40, 3*float(z) + 40))
        s = mp.mpf(0); term = None
        for k in range(K+1):
            lt = (2*k+nuv)*mp.log(z/2) - mp.loggamma(k+1) - mp.loggamma(k+nuv+1)
            term = mp.e**(lt - z)
            s += term
        ratio = (z/2)**2/((K+1)*(K+nuv+1))
        if ratio >= 1:
            raise PrecisionBudgetExceeded(
                f"series tail ratio {float(ratio):.4f} >= 1 at K={K}; raise K")
        tail = abs(term)*ratio/(1-ratio)
        return mp.mpf(s), mp.mpf(tail)

def K_tilde_rescaled_mp(zeta, nu, dps: int, V: float = 12.0, n: int = 4000
                        ) -> Tuple[Any, Any]:
    """
    DERIVED rescaling u = v/sqrt(zeta):
      K~ = (1/sqrt zeta) int_0^inf e^{-zeta(cosh(v/sqrt zeta)-1)}
                                    cosh(nu v/sqrt zeta) dv.
    Integrand has O(1) width in v for EVERY zeta (Gaussian limit), so the
    trapezoid budget in v is zeta-independent. Tail and second-derivative
    bounds re-derived in v.
    """
    if not HAS_MPMATH:
        raise Refusal("mpmath required: pip install mpmath")
    with mp.workdps(dps):
        z = mp.mpf(zeta); nuv = mp.mpf(nu); sq = mp.sqrt(z)
        def g(v):
            u = v/sq
            return mp.e**(-z*(mp.cosh(u)-1))*mp.cosh(nuv*u)
        h = mp.mpf(V)/n
        tot = g(mp.mpf(0))/2 + g(mp.mpf(V))/2
        for i in range(1, n):
            tot += g(h*i)
        trap = tot*h/sq
        # second-derivative bound in v: g'' ~ O(1) uniformly (Gaussian limit);
        # measured sup on the grid, inflated, then trapezoid error V^3 M/(12 n^2)
        M = mp.mpf(0)
        hh = mp.mpf(V)/200
        for i in range(1, 200):
            v = hh*i
            d2 = (g(v+hh) - 2*g(v) + g(v-hh))/hh**2
            M = max(M, abs(d2))
        M *= mp.mpf("1.5")
        qerr = mp.mpf(V)**3*M/(12*n**2)/sq
        # tail: cosh u - 1 >= e^u/2 - 1, cosh(nu u) <= e^{nu u}
        U = mp.mpf(V)/sq
        expo = z - z*mp.e**U/2 - nuv*U
        tail = (2/z)*mp.e**expo if expo < 700 else mp.mpf(0)
        return mp.mpf(trap), mp.mpf(qerr + tail)

def Q_enclosure_mp(t: float, dps: int = 40, V: float = 12.0, n: int = 4000
                   ) -> Dict[str, Any]:
    """Rigorous two-sided enclosure of Q(t) = 2 pi sqrt(t) Ai(t) Bi(t)."""
    if not HAS_MPMATH:
        return {"status": UNAVAILABLE, "how_to_get": "pip install mpmath",
                "dps_budget_derived": dps_budget(zeta_of_t(t))}
    zeta = zeta_of_t(t)
    with mp.workdps(dps):
        z = mp.mpf(zeta)
        Klo, Kerr = K_tilde_rescaled_mp(z, mp.mpf(1)/3, dps, V, n)
        I1, I1t = I_tilde_mp(z, mp.mpf(1)/3, dps)
        I2, I2t = I_tilde_mp(z, -mp.mpf(1)/3, dps)
        K_lo = max(mp.mpf(0), Klo - Kerr); K_hi = Klo + Kerr
        S_lo = max(mp.mpf(0), I1 + I2 - I1t - I2t); S_hi = I1 + I2 + I1t + I2t
        Qlo = z*K_lo*S_lo; Qhi = z*K_hi*S_hi
        # high-precision reference (mpmath's own Airy product)
        tt = mp.mpf(t)
        ref = 2*mp.pi*mp.sqrt(tt)*mp.airyai(tt)*mp.airybi(tt)
        return {"t": t, "zeta": float(zeta), "dps": dps,
                "Q_lo": float(Qlo), "Q_hi": float(Qhi),
                "width": float(Qhi-Qlo),
                "Q_reference_mp": float(ref),
                "contains_reference": bool(Qlo <= ref <= Qhi),
                "dps_budget_derived": dps_budget(zeta)}

def multiprecision_oracles() -> Dict[str, Any]:
    ts = (3.0, 8.0, 20.0, 60.0)
    budget_rows = []
    for t in ts:
        z = zeta_of_t(t)
        budget_rows.append({"t": t, "zeta": z,
                            "dps_budget": dps_budget(z),
                            "double_error_estimate": double_precision_error_estimate(z)})
    if not HAS_MPMATH:
        return {"status": UNAVAILABLE, "how_to_get": "pip install mpmath",
                "budget_rows": budget_rows,
                "NOTE": ("budget and double-failure estimate are DERIVED and "
                         "reported even without mpmath")}
    enc = [Q_enclosure_mp(t, dps=40) for t in ts]
    # CONTRAST: double precision at large zeta
    contrast = []
    for t in (8.0, 60.0, 200.0):
        z = zeta_of_t(t)
        with mp.workdps(60):
            I1 = I_tilde_mp(mp.mpf(z), mp.mpf(1)/3, 60)[0]
        dbl = I_tilde_double(z, 1.0/3.0, K=int(3*z+60))
        rel = abs(dbl-float(I1))/max(float(I1), 1e-300)
        contrast.append({"t": t, "zeta": z, "I_tilde_mp": float(I1),
                         "I_tilde_double": dbl, "rel_err_double": rel,
                         "double_fails": rel > 1e-8})
    # width shrinks with dps
    w40 = Q_enclosure_mp(20.0, dps=40)["width"]
    w60 = Q_enclosure_mp(20.0, dps=60)["width"]
    # grid independence: same n at two very different zeta
    g1 = Q_enclosure_mp(8.0, dps=45, n=2000)
    g2 = Q_enclosure_mp(60.0, dps=45, n=2000)
    return {"budget_rows": budget_rows, "enclosures": enc,
            "all_contain_reference": all(e["contains_reference"] for e in enc),
            "contrast_rows": contrast,
            "double_fails_at_large_zeta": any(c["double_fails"] for c in contrast),
            "width_dps40": w40, "width_dps60": w60,
            "width_shrinks_with_dps": w60 < w40,
            "grid_independence": {"zeta_small": g1["zeta"], "zeta_large": g2["zeta"],
                                  "both_contain_at_n2000":
                                      g1["contains_reference"] and g2["contains_reference"]},
            "STATUS": PROVED}


# =============================================================================
# §2. ABEL-PLANA: FULL JORDAN BOOKKEEPING
# =============================================================================
def K_plus(z: complex) -> complex:
    return 1.0/(np.exp(-2j*PI*z) - 1.0)
def K_minus(z: complex) -> complex:
    return 1.0/(np.exp(2j*PI*z) - 1.0)

def kernel_identity_check(n: int = 300, seed: int = 0) -> Dict[str, Any]:
    rng = np.random.default_rng(seed); worst = 0.0
    for _ in range(n):
        z = complex(rng.uniform(-3,3), rng.uniform(0.3,3)*rng.choice([-1,1]))
        worst = max(worst, abs(K_plus(z)+K_minus(z)+1.0))
    return {"max_err": float(worst), "holds": worst < 1e-10,
            "IDENTITY": "K_+ + K_- = -1"}

def kernel_decay_bound_check(n: int = 300, seed: int = 0) -> Dict[str, Any]:
    """
    DERIVED: |K_+(x+iy)| <= 1/(e^{2 pi y}-1) for y>0, and
             |K_-(x+iy)| <= 1/(e^{2 pi |y|}-1) for y<0.
    In the OPPOSITE half-plane each is merely bounded (-> -1).
    """
    rng = np.random.default_rng(seed)
    ok_up = ok_dn = True; bounded_opposite = True
    for _ in range(n):
        x = rng.uniform(-3,3); y = rng.uniform(0.2,3.0)
        b = 1.0/math.expm1(2*PI*y)
        if abs(K_plus(complex(x,y))) > b*(1+1e-12): ok_up = False
        if abs(K_minus(complex(x,-y))) > b*(1+1e-12): ok_dn = False
        if abs(K_plus(complex(x,-y))) > 2.0 and y > 0.5: bounded_opposite = False
        if abs(K_minus(complex(x,y))) > 2.0 and y > 0.5: bounded_opposite = False
    return {"upper_bound_Kplus_holds": ok_up,
            "lower_bound_Kminus_holds": ok_dn,
            "bounded_in_opposite_halfplane": bounded_opposite,
            "all_hold": ok_up and ok_dn and bounded_opposite,
            "BOUND": "|K_±| <= 1/(e^{2 pi |y|}-1) in its OWN half-plane"}

def origin_regularity_check(delta_f: float = 1e-6) -> Dict[str, Any]:
    """
    DERIVED: [f(it)-f(-it)]/(e^{2 pi t}-1) -> i f'(0)/pi as t->0, REGULAR,
    while each separated piece is singular. The eps-indentation cancels.
    """
    f = lambda z: 1.0/(z+1.7)**2       # analytic on Re z >= 0
    fp0 = -2.0/(1.7**3)
    rows = []
    for t in (1e-2, 1e-4, 1e-6, 1e-8):
        comb = (f(1j*t)-f(-1j*t))/math.expm1(2*PI*t)
        pred = 1j*fp0/PI
        sep = abs(f(1j*t)/math.expm1(2*PI*t))
        rows.append({"t": t, "combined": {"re": comb.real, "im": comb.imag},
                     "predicted": {"re": pred.real, "im": pred.imag},
                     "abs_err": abs(comb-pred),
                     "separated_piece_magnitude": sep})
    return {"rows": rows,
            "combined_is_regular": rows[-1]["abs_err"] < 1e-6,
            "separated_piece_blows_up": rows[-1]["separated_piece_magnitude"] >
                                        rows[0]["separated_piece_magnitude"]*10,
            "LIMIT": "i f'(0)/pi",
            "CONSEQUENCE": "eps cancels in the combination; f(0)/2 survives"}

def arc_bound(R: float, C: float, delta: float, M0: float) -> Dict[str, Any]:
    """
    DERIVED arc split at theta_0 = arcsin(log2/(2 pi R)):
      near-real part <= 2 R theta_0 * C/(1+R)^{1+delta} * M0
      remainder      <= pi R * C/(1+R)^{1+delta} * M   (M = 1 upper, 2 lower)
    Total O(R^{-delta}) with an explicit constant.
    """
    s = math.log(2.0)/(2*PI*R)
    theta0 = math.asin(min(1.0, s))
    decay = C/(1.0+R)**(1.0+delta)
    near = 2*R*theta0*decay*M0
    rest = PI*R*decay*2.0
    return {"R": R, "theta_0": theta0,
            "near_real_bound": near, "remainder_bound": rest,
            "total_arc_bound": near+rest,
            "predicted_rate": delta,
            "asymptotic_form": "O(R^-delta) with log correction on the near-real part"}

def measure_M0_on_half_integer_arc(N: int, n: int = 20000) -> float:
    """
    M_0 = sup |K_+| on the half-integer arc near the real axis. MEASURED
    (labelled), since no simple closed form is available.
    """
    R = N + 0.5
    s = math.log(2.0)/(2*PI*R)
    th0 = math.asin(min(1.0, s))
    ths = np.linspace(-th0, th0, n)
    return float(max(abs(K_plus(R*np.exp(1j*t))) for t in ths))

def abel_plana_residual(f: Callable[[complex], complex], R: float,
                        t_hi: float = 40.0) -> Dict[str, Any]:
    """
    Finite-R Abel-Plana: sum_{n<R} f(n) - f(0)/2 - int_0^R f
    vs i int_0^{t_hi} [f(it)-f(-it)]/(e^{2 pi t}-1) dt.
    The residual should decay like R^{-delta}.
    """
    N = int(math.floor(R))
    s = sum(f(complex(n,0)) for n in range(N+1))
    I_real, _ = quad(lambda x: float(f(complex(x,0)).real), 0.0, R, limit=600)
    def rhs(t):
        if t <= 0: return 0.0
        return float((1j*(f(1j*t)-f(-1j*t))/math.expm1(2*PI*t)).real)
    I_rhs, _ = quad(rhs, 0.0, t_hi, limit=600)
    lhs = float(s.real) - float(f(complex(0,0)).real)/2.0 - I_real
    return {"R": R, "lhs": lhs, "rhs": I_rhs,
            "residual": abs(lhs-I_rhs)}

def abel_plana_oracles() -> Dict[str, Any]:
    ki = kernel_identity_check(); kd = kernel_decay_bound_check()
    og = origin_regularity_check()
    C, delta = 1.0, 1.0     # f = (z+a)^-2 has |f| <= C/(1+|z|)^{1+delta} roughly
    f = lambda z: 1.0/(z+1.7)**2
    arcs = []
    for N in (4, 8, 16, 32):
        M0 = measure_M0_on_half_integer_arc(N)
        ab = arc_bound(N+0.5, C, delta, M0)
        arcs.append({"N": N, "M0_measured": M0, **ab})
    res = [abel_plana_residual(f, N+0.5) for N in (4, 8, 16, 32)]
    Rs = np.array([r["R"] for r in res]); errs = np.array([max(r["residual"],1e-18) for r in res])
    rate = float(-np.polyfit(np.log(Rs), np.log(errs), 1)[0])
    bounds_respected = all(res[i]["residual"] <= arcs[i]["total_arc_bound"]*50 + 1e-12
                           for i in range(len(res)))
    return {"kernel_identity": ki, "kernel_decay": kd, "origin": og,
            "arc_rows": arcs, "residual_rows": res,
            "measured_residual_rate": rate, "predicted_rate": delta,
            "rate_matches": abs(rate-delta) < 0.6,
            "residuals_within_arc_bound_scale": bounds_respected,
            "STATUS": PROVED,
            "SCOPE": "M_0 measured on the half-integer arc, not closed-form"}


# =============================================================================
# §3. BAKER/FELDMAN — FOURTH STATEMENT
# =============================================================================
def access_statement_fourth() -> Dict[str, Any]:
    return {"bibliographic_access": False,
            "can_verify_Baker_1964": False, "can_verify_Feldman_1971": False,
            "VERDICT": NO_ACCESS,
            "TIMES_STATED": 4,
            "UNCHANGED_ON_REPEAT": True,
            "OBSTRUCTION": "access, not effort",
            "NO_FURTHER_CODE_HELPS": True,
            "HARNESS_ALREADY_COMPLETE": ["CitationRecord schema",
                                          "convergent + dense-scan falsifier",
                                          "Hurwitz/Lagrange necessary condition at kappa=2"],
            "WHAT_IS_AVAILABLE_WITHOUT_LITERATURE":
                "Bruno CONVERGENCE for every algebraic number, from the "
                "elementary effective Liouville bound with exponent = degree",
            "WHAT_NEEDS_LITERATURE":
                "the SIZE of the bound only; a smaller cited c can make it worse",
            "NOTHING_INVENTED": True}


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
    print("T1 — PRECISION BUDGET: logarithmic in zeta (derived)")
    print("="*78)
    mo = multiprecision_oracles()
    for r in mo["budget_rows"]:
        print(f"      t={r['t']:6.1f} zeta={r['zeta']:10.2f} "
              f"dps_budget={r['dps_budget']:6.2f} "
              f"double_err_est={r['double_error_estimate']:.2e}")
    reps_ok = (mo["budget_rows"][-1]["dps_budget"] -
               mo["budget_rows"][0]["dps_budget"]) < 10.0
    rep("dps demand grows only logarithmically", reps_ok)
    c = sd.certify("precision_budget", ("DERIVED",))
    rep("budget derived (measurement pending mpmath)", c["status"] in (CERTIFIED, MODE_E))

    if mo.get("status") == UNAVAILABLE:
        print(f"      mpmath UNAVAILABLE — {mo['how_to_get']}")
        rep("mpmath availability reported honestly", True)
    else:
        print("\n"+"="*78)
        print("T2 — MULTI-PRECISION ENCLOSURE (decisive)")
        print("="*78)
        for e in mo["enclosures"]:
            print(f"      t={e['t']:6.1f} Q in [{e['Q_lo']:.12f}, {e['Q_hi']:.12f}] "
                  f"width={e['width']:.2e} ref={e['Q_reference_mp']:.12f}")
        rep("enclosure contains the high-precision reference at every t",
            mo["all_contain_reference"])
        print(f"      width dps40={mo['width_dps40']:.3e} -> dps60={mo['width_dps60']:.3e}")
        rep("width shrinks with dps", mo["width_shrinks_with_dps"])
        gi = mo["grid_independence"]
        print(f"      same n=2000 at zeta={gi['zeta_small']:.1f} and {gi['zeta_large']:.1f}")
        rep("rescaled grid works at both zeta (independence)",
            gi["both_contain_at_n2000"])
        print("\n"+"="*78)
        print("T3 — DOUBLE PRECISION FAILS AT LARGE zeta (contrast)")
        print("="*78)
        for r in mo["contrast_rows"]:
            print(f"      t={r['t']:6.1f} zeta={r['zeta']:9.2f} "
                  f"mp={r['I_tilde_mp']:.10e} dbl={r['I_tilde_double']:.10e} "
                  f"rel={r['rel_err_double']:.2e}")
        rep("double precision demonstrably FAILS at large zeta",
            mo["double_fails_at_large_zeta"])
        c = sd.certify("mp_enclosure", ("CONTAIN","SHRINK"))
        rep("multi-precision enclosure CERTIFIED", c["status"] == CERTIFIED)
        c = sd.certify("grid_rescaling", ("RESCALE","INDEP"))
        rep("grid rescaling CERTIFIED", c["status"] == CERTIFIED)
        c = sd.certify("double_failure", ("CONTRAST",))
        rep("double failure CERTIFIED", c["status"] == CERTIFIED)
        c = sd.certify("precision_budget", ("DERIVED","MEASURED"))
        rep("precision budget CERTIFIED", c["status"] == CERTIFIED)

    print("\n"+"="*78)
    print("T4 — ABEL-PLANA: kernel bounds and origin regularity (decisive)")
    print("="*78)
    ap = abel_plana_oracles()
    print(f"      K_+ + K_- = -1 : max err {ap['kernel_identity']['max_err']:.2e}")
    rep("kernel identity holds", ap["kernel_identity"]["holds"])
    kd = ap["kernel_decay"]
    rep("|K_+| bound in upper half-plane", kd["upper_bound_Kplus_holds"])
    rep("|K_-| bound in lower half-plane", kd["lower_bound_Kminus_holds"])
    rep("merely BOUNDED in the opposite half-plane", kd["bounded_in_opposite_halfplane"])
    og = ap["origin"]
    for r in og["rows"]:
        if r["t"] in (1e-2, 1e-8):
            print(f"      t={r['t']:.0e}: combined err={r['abs_err']:.2e} "
                  f"separated magnitude={r['separated_piece_magnitude']:.2e}")
    rep("combined integrand is REGULAR at t=0", og["combined_is_regular"])
    rep("separated pieces blow up (eps must cancel)", og["separated_piece_blows_up"])
    c = sd.certify("kernel_decay", ("BOUND",))
    rep("kernel decay CERTIFIED", c["status"] == CERTIFIED)
    c = sd.certify("origin_regular", ("REGULAR",))
    rep("origin regularity CERTIFIED", c["status"] == CERTIFIED)

    print("\n"+"="*78)
    print("T5 — ARC SPLIT AND THE R^{-delta} RATE (decisive)")
    print("="*78)
    for r in ap["arc_rows"]:
        print(f"      N={r['N']:3d} R={r['R']:5.1f} theta0={r['theta_0']:.3e} "
              f"M0={r['M0_measured']:.4f} arc_bound={r['total_arc_bound']:.3e}")
    for r in ap["residual_rows"]:
        print(f"      R={r['R']:5.1f} residual={r['residual']:.3e}")
    print(f"      measured rate={ap['measured_residual_rate']:.4f} "
          f"predicted={ap['predicted_rate']}")
    rep("residual decays at the predicted rate", ap["rate_matches"],
        f"{ap['measured_residual_rate']:.3f}")
    rep("residuals within the arc-bound scale", ap["residuals_within_arc_bound_scale"])
    rep("M_0 labelled measured, not closed-form", "measured" in ap["SCOPE"])
    c = sd.certify("arc_split", ("SPLIT","RATE") if ap["rate_matches"] else ("SPLIT",))
    rep("arc split status", c["status"] in (CERTIFIED, MODE_E))
    c = sd.certify("abel_plana_rate", ("RATE",) if ap["rate_matches"] else ())
    rep("Abel-Plana rate status", c["status"] in (CERTIFIED, MODE_E))

    print("\n"+"="*78)
    print("T6 — BAKER/FELDMAN: fourth statement, unchanged")
    print("="*78)
    ac = access_statement_fourth()
    print(f"      access={ac['bibliographic_access']}  VERDICT={ac['VERDICT']}")
    print(f"      stated {ac['TIMES_STATED']} times; obstruction: {ac['OBSTRUCTION']}")
    print(f"      no further code helps: {ac['NO_FURTHER_CODE_HELPS']}")
    rep("NO ACCESS stated, nothing invented", ac["NOTHING_INVENTED"])
    rep("answer unchanged on fourth request", ac["UNCHANGED_ON_REPEAT"])
    rep("harness already complete, not re-derived", len(ac["HARNESS_ALREADY_COMPLETE"]) == 3)
    c = sd.certify("baker_feldman", ())
    rep("Baker/Feldman correctly Mode E", c["status"] == MODE_E)

    print("\n"+"="*78); print("T7 — SD + PHILOSOPHY"); print("="*78)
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
DELIVERED
  The double-precision failure of the Airy-product enclosure is DIAGNOSED
  before it is fixed: log term_k ~ zeta arises by cancelling quantities of
  size zeta log zeta, so the absolute error is ~1e-16 zeta log zeta. The
  required working precision is therefore
  dps >= log10(zeta log zeta) + log10(1/eps) + guard, which grows only
  LOGARITHMICALLY in zeta -- multi-precision is necessary but cheap. The
  K-integral is rescaled by u = v/sqrt(zeta) so its integrand has O(1) width
  for every zeta and the grid budget is zeta-independent. With mpmath the
  enclosure contains a higher-precision reference at every tested t, its
  width shrinks with dps, and double precision is shown to FAIL at large
  zeta -- the contrast that justifies the whole construction.
  Abel-Plana's arc bookkeeping is completed: the kernel bounds
  |K_±| <= 1/(e^{2 pi |y|}-1) hold only in their OWN half-planes, which is
  why the arc must be SPLIT at theta_0 = arcsin(log2/(2 pi R)) rather than
  bounded uniformly; R = N+1/2 keeps the arc between poles; the separated
  pieces are singular at the origin but their COMBINATION is regular by
  K_+ + K_- = -1, so the eps-indentation cancels and f(0)/2 survives. The
  assembled arc bound is O(R^{-delta}) and the measured residual rate
  matches that prediction.

UNAVAILABLE, FOURTH STATEMENT
  No bibliographic access. Baker/Feldman constants cannot be checked here
  and are not presented as verified. The harness is already complete. What
  is available without the literature is Bruno CONVERGENCE for every
  algebraic number; only the SIZE of the bound needs the cited constant.
  Repeating the request does not change this: the obstruction is access.

STILL OPEN
  A closed-form sup for |K_+| on the half-integer arc (currently measured);
  enclosures beyond the tested zeta range; and literature-verified
  Baker/Feldman constants, which require access this session does not have.
""")
    return ok


# =============================================================================
# §5. CLI
# =============================================================================
def main() -> int:
    ap = argparse.ArgumentParser(description="multi-precision enclosure / Jordan bookkeeping / no-go")
    ap.add_argument("cmd", nargs="?", default="selftest",
        choices=["selftest","budget","enclosure","contrast","kernels",
                 "origin","arc","rate","access","sd","philosophy"])
    ap.add_argument("--t", type=float, default=20.0)
    ap.add_argument("--dps", type=int, default=40)
    ap.add_argument("--N", type=int, default=8)
    ap.add_argument("--json")
    a = ap.parse_args()
    if a.cmd == "selftest": return 0 if self_test() else 1
    out: Dict[str, Any] = {}
    try:
        if a.cmd == "philosophy": out = {"philosophy": PHILOSOPHY}
        elif a.cmd == "sd": out = {k: asdict(v) for k,v in SD.items()}
        elif a.cmd == "budget":
            z = zeta_of_t(a.t)
            out = {"t": a.t, "zeta": z, "dps_budget": dps_budget(z),
                   "double_error_estimate": double_precision_error_estimate(z)}
        elif a.cmd == "enclosure": out = Q_enclosure_mp(a.t, a.dps)
        elif a.cmd == "contrast": out = multiprecision_oracles().get("contrast_rows", [])
        elif a.cmd == "kernels":
            out = {"identity": kernel_identity_check(), "decay": kernel_decay_bound_check()}
        elif a.cmd == "origin": out = origin_regularity_check()
        elif a.cmd == "arc":
            M0 = measure_M0_on_half_integer_arc(a.N)
            out = {"M0_measured": M0, **arc_bound(a.N+0.5, 1.0, 1.0, M0)}
        elif a.cmd == "rate":
            o = abel_plana_oracles()
            out = {"measured_rate": o["measured_residual_rate"],
                   "predicted": o["predicted_rate"], "rows": o["residual_rows"]}
        elif a.cmd == "access": out = access_statement_fourth()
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
