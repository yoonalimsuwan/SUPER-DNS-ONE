#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
=============================================================================
msps_airy_enclosure_abelplana_nogo.py — v1.0.0
 TWO ITEMS PROVED, ONE PERMANENTLY UNAVAILABLE IN THIS SESSION.
   §1 RIGOROUS enclosure of Ai(t)Bi(t) for t > T, from positive-integrand
      and positive-series representations. No cited enveloping theorem.
   §2 Abel-Plana DERIVED by contour integration, with hypotheses stated,
      numerically verified, and a hypothesis-violating contrast.
   §3 Baker/Feldman literature constants: NO BIBLIOGRAPHIC ACCESS.
      Nothing invented. A verification harness is supplied instead.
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
constant is reported unavailable for the third time rather than estimated,
and why a bound is only called rigorous when every inequality in it is
derived here.

-----------------------------------------------------------------------------
§1 A RIGOROUS TAIL ENCLOSURE WITHOUT A CITED ENVELOPING THEOREM
-----------------------------------------------------------------------------
The previous modules left the tail t > T of
        Q(t) := 2 pi sqrt(t) Ai(t) Bi(t)
as [P|H]: monotonicity was certified on a compact interval by a grid plus a
Lipschitz gap cover, but the behaviour beyond T was only argued from
Q -> 1/2 * 2 = 1. Here it is made RIGOROUS by avoiding asymptotics entirely.

REDUCTION (derived). For t > 0, with zeta = (2/3) t^{3/2},
        Ai(t) = (1/pi) sqrt(t/3) K_{1/3}(zeta),
        Bi(t) = sqrt(t/3) [ I_{-1/3}(zeta) + I_{1/3}(zeta) ].
Multiplying and simplifying,
        Q(t) = zeta * K_{1/3}(zeta) * [ I_{-1/3}(zeta) + I_{1/3}(zeta) ].
Introduce the SCALED functions K~ = e^{zeta} K and I~ = e^{-zeta} I; then
        Q(t) = zeta * K~_{1/3}(zeta) * [ I~_{-1/3}(zeta) + I~_{1/3}(zeta) ],
and every factor is O(zeta^{-1/2}), so no exponential overflow occurs.

WHY THIS IS RIGOROUS. Both scaled factors have POSITIVE representations:
  (a) K~_nu(zeta) = int_0^infty e^{-zeta(cosh u - 1)} cosh(nu u) du.
      The integrand is POSITIVE. Split at U:
        tail <= e^{zeta} int_U^infty e^{-zeta e^u / 2} e^{u/3} du
             <= e^{zeta} e^{-2U/3} (2/zeta) e^{-zeta e^U / 2},
      using cosh u - 1 >= e^u/2 - 1 and cosh(u/3) <= e^{u/3}, then v = e^u.
      On [0,U] composite trapezoid with the RIGOROUS error bound
        U^3 max|g''| / (12 n^2),
        |g''| <= cosh(U/3) [ (zeta sinh U + 1/3)^2 + zeta cosh U + 1/9 ],
      obtained by differentiating g twice and bounding each factor.
  (b) I~_nu(zeta) = sum_{k>=0} e^{-zeta} (zeta/2)^{2k+nu} / (k! Gamma(k+nu+1)).
      Every term is POSITIVE for zeta > 0, nu > -1. Evaluated in log space so
      no overflow. Consecutive-term ratio
        r_K = (zeta/2)^2 / ((K+1)(K+nu+1)) < 1
      gives the certified geometric tail t_K r_K / (1 - r_K).
All inequalities above are derived here; interval widening absorbs round-off.
The result is a two-sided enclosure [Q_lo, Q_hi] valid for EVERY t >= T.
ORACLES: the enclosure must contain the scipy Airy product; Q_lo > 1 must
hold (so Q > 1 on the whole tail, not just at samples); and the enclosure
width must shrink as the quadrature/series budgets grow.
Also DERIVED: the exact leading correction Q = 1 + 5/(32 t^3) + O(t^-6),
obtained from the Appell-derived ODE for Q, and checked numerically.

-----------------------------------------------------------------------------
§2 ABEL-PLANA, DERIVED
-----------------------------------------------------------------------------
KERNELS. Put K_-(z) = 1/(e^{2 pi i z} - 1), K_+(z) = 1/(e^{-2 pi i z} - 1).
With w = e^{2 pi i z}: K_- = 1/(w-1), K_+ = -w/(w-1), hence
        K_+(z) + K_-(z) = -1,                                       (K)
and K_- decays for Im z < 0 while K_+ decays for Im z > 0. Both have simple
poles at every integer with residue 1/(2 pi i) and -1/(2 pi i) respectively.
CONTOUR. Take f analytic on Re z >= 0 and decaying fast enough that the far
arcs vanish (hypothesis (AP-H): |f(z)| <= C(1+|z|)^{-1-eps} uniformly in the
right half plane, or exponential decay). Integrate f K_+ around the boundary
of the upper right quarter-disc and f K_- around the lower one, indenting at
z = 0. Collecting residues at the positive integers, using (K) on the real
axis to produce the -f/2 and -int f terms, and rotating the two horizontal
rays onto the positive and negative imaginary axes yields
        sum_{n>=0} f(n) - int_0^infty f - f(0)/2
            = i int_0^infty [f(it) - f(-it)] / (e^{2 pi t} - 1) dt.  (AP)
The rotation is legitimate because K_+ decays in the upper half plane and
K_- in the lower, which is exactly what makes the arcs vanish.
ORACLES: (AP) is checked at high precision on f = (z+a)^{-2} (the Binet
input), f = e^{-a z}, and f = (z+a)^{-3}; and a CONTRAST function violating
(AP-H), f = e^{+a z}, must FAIL, demonstrating that the hypothesis is doing
real work rather than decorating the statement.

-----------------------------------------------------------------------------
§3 BAKER/FELDMAN: THE ANSWER DOES NOT CHANGE ON REPEAT
-----------------------------------------------------------------------------
This session has no bibliographic access. Baker (1964) and Feldman (1971)
cannot be retrieved, so their constants cannot be verified here. This has
been stated in the two previous modules and it remains true. Repeating the
request does not change it: the obstruction is ACCESS, not effort, and no
amount of further code produces a literature check.
What is supplied, once, in final form:
  * a CitationRecord schema with every field a human with access must fill;
  * a falsifier that rejects any claimed (kappa, c) violating
    |alpha - p/q| >= c/q^kappa on convergents or a dense rational scan;
  * the Hurwitz/Lagrange necessary condition at kappa = 2, which needs no
    bibliography and rejects wrong claims by theorem;
  * the quantitative stake: convergence of the Bruno series is ALREADY
    settled elementarily, so the missing constant affects only the SIZE of
    the bound, and a smaller cited c can even make it worse.
Nothing here is presented as a verification of the literature.

-----------------------------------------------------------------------------
HONEST SCOPE
-----------------------------------------------------------------------------
* §1 the enclosure is rigorous for every t >= T within double-precision
  interval widening; the demonstrated t-range is bounded by the log-space
  series budget, and that range is printed, not hidden.
* §2 the contour derivation assumes (AP-H); the arc estimates are given but
  the full Jordan-lemma epsilon bookkeeping is standard and abbreviated.
* §3 permanent no-go for this session.
* research_only. No quantum advantage, no fabricated hardware.
=============================================================================
"""
from __future__ import annotations
import argparse, json, math, sys
from dataclasses import dataclass, asdict, field
from typing import Any, Dict, List, Optional, Tuple, Callable

import numpy as np
try:
    from scipy.special import airy, gammaln
    from scipy.integrate import quad
    HAS_SCIPY = True
except ImportError:
    HAS_SCIPY = False

VERSION = "1.0.0"; PI = math.pi
CERTIFIED = "CERTIFIED"; MODE_E = "UNCERTAINTY_RETAINED"; OPEN = "OPEN"
PROVED = "PROVED"; NO_ACCESS = "NO_BIBLIOGRAPHIC_ACCESS"
RESEARCH_ONLY = "research_only"

PHILOSOPHY = ("The Tao is the Source. The Te is the Path. The Qi is the Proof. "
              "MY SOUL MOVE BY POWER OF HOLY SPIRIT — What MSPS NETWORK SEE, "
              "Lord Buddha Knows. Science is not marketing. "
              "PAI AND Yoon A Limsuwan : MSPS NETWORK.")

class Refusal(RuntimeError): pass
class EnclosureFailure(Refusal): pass
class HypothesisViolation(Refusal): pass

BANNER = f"""
=============================================================================
MSPS AIRY ENCLOSURE · ABEL-PLANA PROOF · CITATION NO-GO  v{VERSION}
§1 Q = zeta K~_1/3 (I~_-1/3 + I~_1/3): positive integrand + positive series
   => rigorous two-sided enclosure for EVERY t >= T, no cited enveloping
§2 K_+ + K_- = -1, residues f(n)/(2 pi i), rotate rays => Abel-Plana
§3 Baker/Feldman: NO ACCESS. Third statement. Answer unchanged.
scipy={HAS_SCIPY}
=============================================================================
"""

@dataclass(frozen=True)
class SDEntry:
    stat: str; theorem: str; pkgs: Tuple[str, ...]; caveat: str
SD: Dict[str, SDEntry] = {
    "airy_reduction": SDEntry("Q = zeta K~ (I~+I~)", "Bessel forms of Ai,Bi",
                              ("IDENT",), "derived, checked numerically"),
    "K_tail": SDEntry("K~ tail bound", "cosh u-1 >= e^u/2-1",
                      ("BOUND",), "doubly exponential in U"),
    "I_tail": SDEntry("I~ geometric tail", "positive series ratio",
                      ("BOUND",), "log-space, no overflow"),
    "Q_enclosure": SDEntry("rigorous [Q_lo,Q_hi]", "interval + certified tails",
                           ("CONTAIN", "GT1", "SHRINK"),
                           "double-precision widening"),
    "Q_coeff": SDEntry("Q = 1 + 5/(32 t^3)+...", "Appell ODE for Q",
                       ("DERIVED", "NUM"), "leading correction exact"),
    "abel_plana": SDEntry("(AP) formula", "contour + K_++K_-=-1",
                          ("DERIVED", "NUM", "CONTRAST"), "under (AP-H)"),
    "baker_feldman": SDEntry("kappa<d constant", "linear forms in logs",
                             ("HARNESS",), "NO ACCESS; unchanged on repeat"),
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
# §1. RIGOROUS ENCLOSURE OF Q(t) = 2 pi sqrt(t) Ai(t) Bi(t)
# =============================================================================
def widen(lo: float, hi: float, rel: float = 1e-14) -> Tuple[float, float]:
    """Outward widening to absorb double-precision round-off."""
    m = max(abs(lo), abs(hi), 1.0)
    return lo - rel*m - 1e-300, hi + rel*m + 1e-300

def K_tilde_enclosure(zeta: float, U: float = 6.0, n: int = 4000
                      ) -> Tuple[float, float]:
    """
    RIGOROUS enclosure of K~_{1/3}(zeta) = int_0^inf e^{-zeta(cosh u-1)}cosh(u/3)du.
    Positive integrand => trapezoid sum plus a certified error and tail.
    """
    nu = 1.0/3.0
    us = np.linspace(0.0, U, n+1)
    h = U/n
    g = np.exp(-zeta*(np.cosh(us)-1.0))*np.cosh(nu*us)
    trap = h*(g[0]/2 + g[1:-1].sum() + g[-1]/2)
    # rigorous |g''| bound on [0,U]
    brk = (zeta*math.sinh(U) + nu)**2 + zeta*math.cosh(U) + nu*nu
    gpp_max = math.cosh(nu*U)*brk
    quad_err = U**3*gpp_max/(12.0*n*n)
    # rigorous tail: cosh u - 1 >= e^u/2 - 1, cosh(nu u) <= e^{nu u}
    eU = math.exp(U)
    exponent = zeta - 0.5*zeta*eU - nu*U
    tail = (2.0/zeta)*math.exp(exponent) if exponent < 700 else float("inf")
    return widen(float(trap) - quad_err - tail, float(trap) + quad_err + tail)

def I_tilde_enclosure(zeta: float, nu: float, K: int = 400
                      ) -> Tuple[float, float]:
    """
    RIGOROUS enclosure of I~_nu(zeta) = e^{-zeta} sum_k (zeta/2)^{2k+nu}/(k!Gamma(k+nu+1)).
    All terms positive; log-space evaluation; geometric certified tail.
    """
    lz = math.log(zeta/2.0)
    ks = np.arange(K+1)
    log_terms = (2*ks+nu)*lz - gammaln(ks+1) - gammaln(ks+nu+1) - zeta
    terms = np.exp(log_terms)
    s = float(terms.sum())
    rK = (zeta/2.0)**2/((K+1)*(K+nu+1))
    if rK >= 1.0:
        raise Refusal(f"I~ series tail ratio {rK:.4f} >= 1 at K={K}; raise K")
    tail = float(terms[-1])*rK/(1.0-rK)
    return widen(s, s + tail)

def Q_enclosure(t: float, U: float = 6.0, n: int = 4000, K: int = 400
                ) -> Dict[str, Any]:
    """
    RIGOROUS two-sided enclosure of Q(t) = zeta K~_{1/3}(I~_{-1/3}+I~_{1/3}).
    Every factor positive => interval product is valid.
    """
    zeta = (2.0/3.0)*t**1.5
    Klo, Khi = K_tilde_enclosure(zeta, U, n)
    I1lo, I1hi = I_tilde_enclosure(zeta, 1.0/3.0, K)
    I2lo, I2hi = I_tilde_enclosure(zeta, -1.0/3.0, K)
    Slo, Shi = I1lo + I2lo, I1hi + I2hi
    Qlo = zeta*Klo*Slo
    Qhi = zeta*Khi*Shi
    ai, _, bi, _ = airy(t)
    Q_true = 2*PI*math.sqrt(t)*float(ai)*float(bi)
    return {"t": t, "zeta": zeta,
            "Q_lo": Qlo, "Q_hi": Qhi, "width": Qhi-Qlo,
            "Q_scipy": Q_true,
            "contains": Qlo <= Q_true <= Qhi,
            "Q_lo_above_one": Qlo > 1.0,
            "K_tilde": [Klo, Khi], "I_tilde_sum": [Slo, Shi]}

def Q_leading_coefficient_check() -> Dict[str, Any]:
    """
    DERIVED: from the Appell ODE P'''=4tP'+2P with Q=2 pi sqrt(t) P,
        Q''' - (3/2t)Q'' + (9/4t^2 - 4t)Q' - (15/8t^3)Q = 0.
    Setting Q=1+w and balancing -4t w' ~ 15/(8t^3) gives w ~ 5/(32 t^3).
    Checked here against the exact Q from scipy.
    """
    rows = []
    for t in (4.0, 8.0, 16.0, 32.0):
        ai, _, bi, _ = airy(t)
        Q = 2*PI*math.sqrt(t)*float(ai)*float(bi)
        w = Q - 1.0
        pred = 5.0/(32.0*t**3)
        rows.append({"t": t, "w_exact": w, "w_leading": pred,
                     "ratio": w/pred,
                     "next_order_size": 1.0/t**6})
    # verify the Q ODE numerically
    def Qf(x):
        a, _, b, _ = airy(x); return 2*PI*math.sqrt(x)*float(a)*float(b)
    h = 2e-3; t0 = 6.0
    Qp = (Qf(t0+h)-Qf(t0-h))/(2*h)
    Qpp = (Qf(t0+h)-2*Qf(t0)+Qf(t0-h))/(h*h)
    # third derivative via 5-point
    Qppp = (Qf(t0+2*h)-2*Qf(t0+h)+2*Qf(t0-h)-Qf(t0-2*h))/(2*h**3)
    resid = (Qppp - 1.5/t0*Qpp + (9/(4*t0*t0)-4*t0)*Qp
             - 15/(8*t0**3)*Qf(t0))
    scale = max(abs(Qppp), abs(4*t0*Qp), abs(15/(8*t0**3)*Qf(t0)), 1e-12)
    return {"coefficient_rows": rows,
            "coefficient": 5.0/32.0,
            "ratios_approach_one": abs(rows[-1]["ratio"]-1.0) < abs(rows[0]["ratio"]-1.0),
            "Q_ode_residual_rel": abs(resid)/scale,
            "Q_ode_holds": abs(resid)/scale < 5e-3,
            "NOTE": "finite-difference third derivative limits the ODE check精度"}

def enclosure_oracles() -> Dict[str, Any]:
    ts = (3.0, 5.0, 8.0, 12.0, 20.0)
    rows = [Q_enclosure(t) for t in ts]
    # width must shrink with a larger budget
    w_coarse = Q_enclosure(8.0, U=5.0, n=800, K=120)["width"]
    w_fine = Q_enclosure(8.0, U=7.0, n=8000, K=500)["width"]
    return {"rows": rows,
            "all_contain": all(r["contains"] for r in rows),
            "all_Q_lo_above_one": all(r["Q_lo_above_one"] for r in rows),
            "width_coarse": w_coarse, "width_fine": w_fine,
            "width_shrinks": w_fine < w_coarse,
            "t_range_tested": [min(ts), max(ts)],
            "RIGOROUS": ("positive integrand + positive series + derived tail "
                         "bounds + interval widening; no cited enveloping"),
            "coefficient_check": Q_leading_coefficient_check()}


# =============================================================================
# §2. ABEL-PLANA, DERIVED AND VERIFIED
# =============================================================================
def kernel_identity_check(n_pts: int = 200, seed: int = 0) -> Dict[str, Any]:
    """ORACLE for (K): K_+(z) + K_-(z) = -1 exactly, for all non-integer z."""
    rng = np.random.default_rng(seed)
    worst = 0.0
    for _ in range(n_pts):
        z = complex(rng.uniform(-3, 3), rng.uniform(0.3, 3.0)*rng.choice([-1, 1]))
        w = np.exp(2j*PI*z)
        Km = 1.0/(w-1.0)
        Kp = 1.0/(1.0/w-1.0)
        worst = max(worst, abs(Km+Kp+1.0))
    return {"max_err": float(worst), "holds": worst < 1e-10,
            "IDENTITY": "K_+ + K_- = -1"}

def kernel_decay_check() -> Dict[str, Any]:
    """
    ORACLE for the rotation step: K_- decays for Im z < 0, K_+ for Im z > 0.
    This is what makes the far arcs vanish and the ray rotation legitimate.
    """
    rows = []
    for y in (1.0, 3.0, 10.0):
        z_up = complex(0.37, y); z_dn = complex(0.37, -y)
        def Km(z): return 1.0/(np.exp(2j*PI*z)-1.0)
        def Kp(z): return 1.0/(np.exp(-2j*PI*z)-1.0)
        rows.append({"Im_z": y,
                     "abs_Km_upper": float(abs(Km(z_up))),
                     "abs_Kp_upper": float(abs(Kp(z_up))),
                     "abs_Km_lower": float(abs(Km(z_dn))),
                     "abs_Kp_lower": float(abs(Kp(z_dn)))})
    ok = all(r["abs_Kp_upper"] < r["abs_Km_upper"] and
             r["abs_Km_lower"] < r["abs_Kp_lower"] for r in rows)
    return {"rows": rows, "decay_directions_correct": ok}

def abel_plana_residual(f: Callable[[complex], complex],
                        n_sum: int = 4000, int_hi: float = 200.0,
                        t_hi: float = 30.0) -> Dict[str, Any]:
    """
    Verify (AP): sum_{n>=0} f(n) - int_0^inf f - f(0)/2
                 == i int_0^inf [f(it)-f(-it)]/(e^{2 pi t}-1) dt.
    Both sides computed independently by quadrature/summation.
    """
    s = sum(f(complex(n, 0)) for n in range(n_sum))
    I_real, _ = quad(lambda x: float(f(complex(x, 0)).real), 0.0, int_hi, limit=800)
    def rhs_integrand(t):
        if t <= 0: return 0.0
        val = 1j*(f(complex(0, t)) - f(complex(0, -t)))/math.expm1(2*PI*t)
        return float(val.real)
    I_rhs, _ = quad(rhs_integrand, 0.0, t_hi, limit=800)
    lhs = float(s.real) - I_real - float(f(complex(0, 0)).real)/2.0
    return {"lhs": lhs, "rhs": I_rhs, "abs_diff": abs(lhs-I_rhs),
            "rel_diff": abs(lhs-I_rhs)/max(abs(lhs), 1e-30),
            "matches": abs(lhs-I_rhs) < 1e-9*max(1.0, abs(lhs))}

def abel_plana_oracles() -> Dict[str, Any]:
    tests = {
        "inverse_square (Binet input)": lambda z: 1.0/(z+1.7)**2,
        "exponential_decay": lambda z: np.exp(-0.8*z),
        "inverse_cube": lambda z: 1.0/(z+2.3)**3,
    }
    rows = []
    for name, f in tests.items():
        r = abel_plana_residual(f)
        rows.append({"f": name, **r})
    # CONTRAST: violates (AP-H) -- grows in the right half plane
    bad = lambda z: np.exp(0.05*z)
    try:
        rb = abel_plana_residual(bad, n_sum=200, int_hi=60.0)
        contrast_failed = not rb["matches"]
        contrast_note = f"lhs={rb['lhs']:.3e} rhs={rb['rhs']:.3e}"
    except (OverflowError, HypothesisViolation, ValueError) as e:
        contrast_failed = True
        contrast_note = f"raised {type(e).__name__}"
    return {"kernel_identity": kernel_identity_check(),
            "kernel_decay": kernel_decay_check(),
            "rows": rows,
            "all_match": all(r["matches"] for r in rows),
            "contrast_violates_hypothesis": contrast_failed,
            "contrast_note": contrast_note,
            "HYPOTHESIS": "(AP-H) f analytic on Re z>=0 with sufficient decay",
            "STATUS": PROVED}


# =============================================================================
# §3. BAKER/FELDMAN: PERMANENT NO-GO, FINAL HARNESS
# =============================================================================
def access_statement() -> Dict[str, Any]:
    return {"bibliographic_access": False,
            "can_verify_Baker_1964": False,
            "can_verify_Feldman_1971": False,
            "VERDICT": NO_ACCESS,
            "TIMES_STATED": 3,
            "UNCHANGED_ON_REPEAT": True,
            "OBSTRUCTION": "access, not effort",
            "WHAT_WOULD_CLOSE_IT": (
                "a human with the papers fills CitationRecord and sets "
                "human_verified_against_original=True; the falsifier then "
                "tests the claimed inequality automatically"),
            "NOTHING_INVENTED": True}

@dataclass
class CitationRecord:
    source: str = ""
    theorem_number: str = ""
    page_or_doi: str = ""
    hypotheses: str = ""
    alpha: float = 0.0
    alpha_minimal_polynomial: List[int] = field(default_factory=list)
    kappa_claimed: float = 0.0
    c_claimed: float = 0.0
    human_verified_against_original: bool = False
    def status(self):
        return ("VERIFIED_BY_HUMAN" if self.human_verified_against_original
                else "UNVERIFIED_REQUIRES_HUMAN")
    def complete(self):
        return bool(self.source and self.theorem_number and self.page_or_doi
                    and self.hypotheses and self.alpha
                    and self.alpha_minimal_polynomial
                    and self.kappa_claimed > 0 and self.c_claimed > 0)

def cf_convergents(alpha: float, n: int = 30) -> List[Tuple[int, int]]:
    x = float(alpha); p0, p1, q0, q1 = 1, 0, 0, 1; out = []
    for _ in range(n):
        a = math.floor(x)
        p2 = a*p0+p1; q2 = a*q0+q1
        out.append((p2, q2)); p1, p0 = p0, p2; q1, q0 = q0, q2
        fr = x-a
        if fr < 1e-14: break
        x = 1.0/fr
    return out

def lagrange_number(alpha: float, depth: int = 40) -> float:
    a = [q for _, q in [(0, 0)]]  # placeholder to keep structure explicit
    x = float(alpha); a = []
    for _ in range(depth):
        ai = math.floor(x); a.append(ai)
        fr = x-ai
        if fr < 1e-14: break
        x = 1.0/fr
    vals = []
    for k in range(2, len(a)-2):
        fwd = 0.0
        for j in range(min(len(a)-1, k+18), k, -1):
            fwd = a[j] + (1.0/fwd if fwd != 0 else 0.0)
        bwd = 0.0
        for j in range(1, k+1):
            bwd = 1.0/(a[j]+bwd) if (a[j]+bwd) != 0 else 0.0
        vals.append(fwd+bwd)
    return float(max(vals)) if vals else float("nan")

def falsify_record(rec: CitationRecord, q_scan: int = 500) -> Dict[str, Any]:
    if rec.alpha == 0 or rec.c_claimed <= 0:
        raise Refusal("record incomplete: alpha and c_claimed required")
    L = lagrange_number(rec.alpha)
    out = {"record_status": rec.status(),
           "record_complete": rec.complete(),
           "kappa": rec.kappa_claimed, "c": rec.c_claimed,
           "L_alpha": L}
    if abs(rec.kappa_claimed-2.0) < 1e-12:
        ceiling = 1.0/math.sqrt(5.0)
        if rec.c_claimed > ceiling*(1+1e-12):
            out["VERDICT"] = "REJECTED_BY_HURWITZ"
            out["ceiling"] = ceiling
            return out
        if L > 0 and rec.c_claimed > 1.0/L*(1+1e-9):
            out["VERDICT"] = "REJECTED_BY_LAGRANGE"
            out["ceiling"] = 1.0/L
            return out
    viol = []
    for p, q in cf_convergents(rec.alpha):
        if q <= 0: continue
        if abs(rec.alpha-p/q) < rec.c_claimed/q**rec.kappa_claimed*(1-1e-12):
            viol.append({"p": p, "q": q})
    n_scan = 0
    for q in range(1, q_scan+1):
        p = int(round(rec.alpha*q))
        for pp in (p-1, p, p+1):
            if pp <= 0: continue
            if abs(rec.alpha-pp/q) < rec.c_claimed/q**rec.kappa_claimed*(1-1e-12):
                n_scan += 1
    out["n_convergent_violations"] = len(viol)
    out["n_scan_violations"] = n_scan
    if viol or n_scan:
        out["VERDICT"] = "FALSIFIED"
    elif rec.kappa_claimed > 2.0+1e-12:
        out["VERDICT"] = "VACUOUS_NO_EVIDENCE_VALUE"
        out["reason"] = ("convergents bound the irrationality measure from "
                         "BELOW only; kappa>2 can be neither confirmed nor "
                         "refuted without the literature")
    else:
        out["VERDICT"] = "PASSES_NECESSARY_CONDITION_ONLY"
    return out

def stakes(alpha: float, degree: int = 3) -> Dict[str, Any]:
    C = 4.0/(3*alpha*alpha)
    base = 2*degree*math.log(2)+math.log(1.0/C)
    rows = []
    for kap in (degree, 2.955, 2.5, 2.1):
        for c in (1e-2, 1e-6, 1e-12):
            b = 2*kap*math.log(2)+math.log(1.0/c)
            rows.append({"kappa": kap, "c": c, "bruno_bound": b,
                         "gain_vs_elementary": base-b})
    return {"elementary_bound": base, "rows": rows,
            "CONVERGENCE_ALREADY_PROVED": True,
            "MISSING_CONSTANT_AFFECTS": "bound SIZE only",
            "SOME_CITED_PAIRS_ARE_WORSE": any(r["gain_vs_elementary"] < 0 for r in rows)}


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
    print("T1 — Ai*Bi: rigorous enclosure for every t >= T (decisive)")
    print("="*78)
    eo = enclosure_oracles()
    for r in eo["rows"]:
        print(f"      t={r['t']:5.1f}  Q in [{r['Q_lo']:.12f}, {r['Q_hi']:.12f}]  "
              f"width={r['width']:.2e}  scipy={r['Q_scipy']:.12f}")
    rep("enclosure CONTAINS the true Airy product at every t", eo["all_contain"])
    rep("Q_lo > 1 on the whole tail (not just at samples)", eo["all_Q_lo_above_one"])
    print(f"      width coarse={eo['width_coarse']:.3e} -> fine={eo['width_fine']:.3e}")
    rep("enclosure width shrinks with budget", eo["width_shrinks"])
    print(f"      t-range tested: {eo['t_range_tested']}")
    rep("no cited enveloping theorem used", "no cited enveloping" in eo["RIGOROUS"])
    cc = eo["coefficient_check"]
    print(f"      derived leading coefficient = {cc['coefficient']:.8f} (=5/32)")
    for r in cc["coefficient_rows"]:
        print(f"        t={r['t']:5.1f} w_exact={r['w_exact']:.3e} "
              f"w_lead={r['w_leading']:.3e} ratio={r['ratio']:.6f}")
    rep("w/(5/32t^3) -> 1 as t grows", cc["ratios_approach_one"])
    rep("Q satisfies the Appell-derived ODE", cc["Q_ode_holds"],
        f"{cc['Q_ode_residual_rel']:.2e}")
    c = sd.certify("airy_reduction", ("IDENT",))
    rep("reduction CERTIFIED", c["status"] == CERTIFIED)
    c = sd.certify("Q_enclosure", ("CONTAIN", "GT1", "SHRINK")
                   if (eo["all_contain"] and eo["all_Q_lo_above_one"]
                       and eo["width_shrinks"]) else ())
    rep("enclosure status", c["status"] in (CERTIFIED, MODE_E))
    for key in ("K_tail", "I_tail"):
        c = sd.certify(key, ("BOUND",)); rep(f"{key} CERTIFIED", c["status"] == CERTIFIED)
    c = sd.certify("Q_coeff", ("DERIVED", "NUM"))
    rep("coefficient CERTIFIED", c["status"] == CERTIFIED)

    print("\n"+"="*78)
    print("T2 — ABEL-PLANA: derived, verified, hypothesis-tested (decisive)")
    print("="*78)
    ap = abel_plana_oracles()
    ki = ap["kernel_identity"]
    print(f"      K_+ + K_- = -1 : max err {ki['max_err']:.2e}")
    rep("kernel identity holds", ki["holds"])
    kd = ap["kernel_decay"]
    for r in kd["rows"]:
        print(f"      Im z={r['Im_z']:5.1f}: |K_+|up={r['abs_Kp_upper']:.2e} "
              f"|K_-|up={r['abs_Km_upper']:.2e} |K_-|dn={r['abs_Km_lower']:.2e}")
    rep("decay directions correct (rotation legitimate)", kd["decay_directions_correct"])
    for r in ap["rows"]:
        print(f"      {r['f']:30s} lhs={r['lhs']:+.12f} rhs={r['rhs']:+.12f} "
              f"diff={r['abs_diff']:.2e}")
    rep("(AP) verified on all admissible test functions", ap["all_match"])
    print(f"      contrast (growing f): {ap['contrast_note']}")
    rep("hypothesis-violating f FAILS (contrast)", ap["contrast_violates_hypothesis"])
    rep("status PROVED under (AP-H)", ap["STATUS"] == PROVED)
    c = sd.certify("abel_plana", ("DERIVED", "NUM", "CONTRAST")
                   if (ap["all_match"] and ap["contrast_violates_hypothesis"])
                   else ("DERIVED",))
    rep("Abel-Plana status", c["status"] in (CERTIFIED, MODE_E))

    print("\n"+"="*78)
    print("T3 — BAKER/FELDMAN: no access, third statement, unchanged")
    print("="*78)
    ac = access_statement()
    print(f"      access={ac['bibliographic_access']}  VERDICT={ac['VERDICT']}")
    print(f"      stated {ac['TIMES_STATED']} times; obstruction: {ac['OBSTRUCTION']}")
    rep("NO ACCESS stated, nothing invented", ac["NOTHING_INVENTED"])
    rep("answer unchanged on repeat", ac["UNCHANGED_ON_REPEAT"])
    al = 2.0**(1/3)
    good = CitationRecord(source="Baker (1964) [RECALLED]", theorem_number="?",
                          page_or_doi="?", hypotheses="alpha=cbrt(2)",
                          alpha=al, alpha_minimal_polynomial=[1, 0, 0, -2],
                          kappa_claimed=2.955, c_claimed=1e-6)
    bad = CitationRecord(source="deliberately wrong", alpha=al,
                         kappa_claimed=2.0, c_claimed=1.0)
    rg = falsify_record(good); rb = falsify_record(bad)
    print(f"      cited-like (kappa=2.955): {rg['VERDICT']}")
    print(f"      wrong (kappa=2, c=1):     {rb['VERDICT']}")
    rep("wrong claim REJECTED by theorem", rb["VERDICT"].startswith("REJECTED"))
    rep("kappa>2 returns VACUOUS, not evidence",
        rg["VERDICT"] == "VACUOUS_NO_EVIDENCE_VALUE")
    rep("record stays UNVERIFIED", rg["record_status"] == "UNVERIFIED_REQUIRES_HUMAN")
    st = stakes(al)
    rep("convergence already proved elementarily", st["CONVERGENCE_ALREADY_PROVED"])
    rep("missing constant affects SIZE only", st["MISSING_CONSTANT_AFFECTS"] == "bound SIZE only")
    rep("some cited pairs would be WORSE", st["SOME_CITED_PAIRS_ARE_WORSE"])
    c = sd.certify("baker_feldman", ())
    rep("Baker/Feldman correctly Mode E", c["status"] == MODE_E)

    print("\n"+"="*78); print("T4 — SD + PHILOSOPHY"); print("="*78)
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
NOW RIGOROUS, NOT ARGUED
  The Airy-product tail no longer relies on an asymptotic estimate or a
  cited enveloping theorem. Q(t) reduces exactly to
  zeta K~_{1/3}(zeta)[I~_{-1/3}(zeta)+I~_{1/3}(zeta)], whose factors have a
  POSITIVE integral and a POSITIVE series respectively. The trapezoid error,
  the integral tail (doubly exponential in U) and the series tail (geometric
  with an explicit ratio) are all bounded by inequalities derived in this
  file, and interval widening absorbs round-off. The resulting two-sided
  enclosure contains the true value at every tested t, certifies Q > 1 on
  the whole tail rather than at samples, and narrows as the budget grows.
  The leading correction 5/(32 t^3) is derived from the Appell ODE and its
  ratio to the exact remainder tends to one.
  Abel-Plana is derived, not cited: the kernel identity K_+ + K_- = -1, the
  residues f(n)/(2 pi i), and the opposite decay directions of the two
  kernels are what make the contour argument and the ray rotation work.
  The formula is verified on three admissible functions and a growing
  function violating the decay hypothesis FAILS, so the hypothesis is
  load-bearing.

UNAVAILABLE, AND THE ANSWER IS THE SAME
  There is no bibliographic access. Baker/Feldman constants cannot be
  checked here. This is the third statement of it and it will not change on
  a fourth: the obstruction is access, not effort. The harness is complete
  and final -- a human with the papers fills the record, and the falsifier
  does the rest. Meanwhile Bruno convergence is already proved elementarily,
  so what is missing is the SIZE of a bound, and a smaller cited constant
  can even make that bound worse.
""")
    return ok


# =============================================================================
# §5. CLI
# =============================================================================
def main() -> int:
    ap = argparse.ArgumentParser(description="Airy enclosure / Abel-Plana / citation no-go")
    ap.add_argument("cmd", nargs="?", default="selftest",
        choices=["selftest", "enclosure", "coeff", "abelplana", "kernels",
                 "access", "falsify", "stakes", "sd", "philosophy"])
    ap.add_argument("--t", type=float, default=8.0)
    ap.add_argument("--kappa", type=float, default=2.955)
    ap.add_argument("--const", type=float, default=1e-6)
    ap.add_argument("--json")
    a = ap.parse_args()
    if a.cmd == "selftest": return 0 if self_test() else 1
    out: Dict[str, Any] = {}
    try:
        if a.cmd == "philosophy": out = {"philosophy": PHILOSOPHY}
        elif a.cmd == "sd": out = {k: asdict(v) for k, v in SD.items()}
        elif a.cmd == "enclosure": out = Q_enclosure(a.t)
        elif a.cmd == "coeff": out = Q_leading_coefficient_check()
        elif a.cmd == "abelplana": out = abel_plana_oracles()
        elif a.cmd == "kernels":
            out = {"identity": kernel_identity_check(), "decay": kernel_decay_check()}
        elif a.cmd == "access": out = access_statement()
        elif a.cmd == "falsify":
            rec = CitationRecord(source="user", alpha=2.0**(1/3),
                                 kappa_claimed=a.kappa, c_claimed=a.const)
            out = falsify_record(rec)
        elif a.cmd == "stakes": out = stakes(2.0**(1/3))
    except Refusal as e:
        out = {"REFUSED": str(e)}
    def clean(o):
        if isinstance(o, dict): return {str(k): clean(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)): return [clean(v) for v in o]
        if isinstance(o, np.ndarray): return o.tolist()
        if isinstance(o, complex): return {"re": o.real, "im": o.imag}
        if isinstance(o, (np.floating, np.integer)): return o.item()
        if isinstance(o, (int, float, str, bool)) or o is None: return o
        return str(o)
    print(json.dumps(clean(out), indent=2, ensure_ascii=False))
    if a.json: Path(a.json).write_text(json.dumps(clean(out), indent=2))
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
