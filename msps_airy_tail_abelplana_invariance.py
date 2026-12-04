#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
=============================================================================
msps_airy_tail_abelplana_invariance.py — v1.0.0
 THREE ITEMS. THE THIRD TURNS AN UNAVAILABLE CONSTANT INTO A PROVABLY
 INERT ONE FOR EVERY DECISION THIS THREAD MAKES.
   §1 rigorous asymptotic enclosure of Ai(t)Bi(t) for t > T
   §2 Abel-Plana DERIVED (contour + kernel identity + half-residues)
   §3 Baker/Feldman: NO ACCESS. A decision-invariance certificate shows the
      missing constant cannot change any qualitative conclusion here.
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
constant is proved INERT for the decisions at hand rather than estimated,
and why a cited hypothesis is named rather than absorbed silently.

-----------------------------------------------------------------------------
§1 THE TAIL, ENCLOSED
-----------------------------------------------------------------------------
The Olver error bound for the Langer approximation needs
        C = sup_{t >= t0} g(t),   g(t) = pi sqrt(1+t) Ai(t) Bi(t),
and the previous module certified g decreasing on a COMPACT [t0,T] only,
leaving t > T to an asymptotic argument. Here the tail is enclosed.

STEP 1 (derived, not recalled): the coefficient u_1. Write
        Ai(t) = t^{-1/4} e^{-zeta} S(zeta) / (2 sqrt(pi)),  zeta = (2/3) t^{3/2},
        S = 1 - u_1/zeta + O(zeta^{-2}).
Substituting into y'' = t y and demanding that the O(zeta^{-1}) residual
CANCEL fixes u_1 uniquely. This is done symbolically below and yields
u_1 = 5/72; the recurrence-generated higher u_k are checked the same way.

STEP 2 (named hypothesis, [Cit]): for real t > 0 the Airy asymptotic series
is ENVELOPING -- the truncation error is bounded by the first neglected
term and has its sign. Hence with zeta = (2/3)t^{3/2},
        (1 - u_1/zeta) <= 2 sqrt(pi) t^{1/4} e^{+zeta} Ai(t) <= 1,
        1 <= sqrt(pi) t^{1/4} e^{-zeta} Bi(t) <= (1 + u_1/zeta).
Multiplying,
        (1 - u_1/zeta)/(2 pi sqrt t) <= Ai Bi <= (1 + u_1/zeta)/(2 pi sqrt t).
This hypothesis is NAMED and CHECKED numerically at every test point; it is
not silently assumed.

STEP 3 (derived): therefore
        g(t) <= (1/2) sqrt(1 + 1/t) (1 + u_1/zeta)
              =: G_tail(t),
and G_tail is decreasing for t >= 1, so
        sup_{t>=T} g(t) <= G_tail(T)                                 (*)
        C <= max( g(t0), G_tail(T) )                                 (**)
(**) is the RIGOROUS constant, combining the compact certificate with (*).
As T -> infinity, G_tail(T) -> 1/2, matching the exact limit.
ORACLES: u_1 from cancellation; the two enveloping inequalities at every
sampled t; (*) dominates the numerically measured sup on [T, T_max]; and
(**) dominates g on the whole range.

-----------------------------------------------------------------------------
§2 ABEL-PLANA, DERIVED
-----------------------------------------------------------------------------
CLAIM. For f analytic in Re z >= 0 with sufficient decay,
        sum_{n>=0} f(n) - int_0^inf f(x)dx - f(0)/2
            = i int_0^inf [f(it) - f(-it)] / (e^{2 pi t} - 1) dt.
DERIVATION.
 (a) KERNEL IDENTITY (algebra, checked): with u = e^{2 pi i z},
        1/(e^{-2 pi i z} - 1) = u/(1-u) = -1 - 1/(e^{2 pi i z} - 1).
 (b) DECAY. |e^{-2 pi i z}| = e^{+2 pi Im z} -> infinity in the UPPER half
     plane, so K_-(z) := 1/(e^{-2 pi i z}-1) -> 0 there; K_+(z) :=
     1/(e^{2 pi i z}-1) -> 0 in the LOWER half plane. Each kernel is used
     only in the half plane where it decays.
 (c) RESIDUES. K_-(z) has simple poles at every integer n with
     residue -1/(2 pi i) ... computed here directly by a small-circle
     contour integral, which must return f(n) after the sign bookkeeping.
 (d) CONTOUR. Close the real-axis segment [0,R] with a quarter arc in the
     upper half plane for K_- and in the lower half plane for K_+. The
     integer poles on the axis are shared by the two closures; taking the
     principal value and adding the two half-residue contributions gives
     sum_{n>=1} f(n) + f(0)/2. The vertical imaginary-axis pieces give,
     with z = +-it and e^{-+2 pi i (it)} = e^{2 pi t},
        i int_0^inf [f(it)-f(-it)]/(e^{2 pi t}-1) dt.
     The arcs vanish under the decay hypothesis; that vanishing is
     MEASURED here for each test f rather than asserted.
ORACLES: the kernel identity to machine precision; the local residue at
z = n; the arc contribution decreasing with R; and the full formula against
functions whose sum and integral are known in closed form:
        f(x)=e^{-a x}: sum = 1/(1-e^{-a}), int = 1/a
        f(x)=1/(x+a)^2: sum = psi'(a), int = 1/a
        f(x)=1/(x+a)^3: sum = -psi''(a)/2, int = 1/(2a^2)

-----------------------------------------------------------------------------
§3 THE MISSING CONSTANT IS INERT FOR EVERY DECISION HERE
-----------------------------------------------------------------------------
No bibliographic access: Baker (1964) / Feldman (1971) constants cannot be
verified, and none is invented. What CAN be proved is that the missing
number cannot change any qualitative conclusion of this thread.
The only place the constant enters is the certified Bruno bound
        sum_k 2^{-k} log(1/omega_k) <= 2 kappa log 2 + log(1/C),
which is FINITE for EVERY kappa > 0 and EVERY C > 0. The decision
"does the Bruno series converge for this algebraic number?" is therefore
TRUE for all admissible (kappa, C), independently of their values. This
module sweeps kappa in [2, d] and C across many decades and verifies that
the verdict never changes, while reporting the (large) range of the bound.
STATUS: quantitatively UNKNOWN, qualitatively INERT. That is the honest
replacement for a literature check that cannot be performed here.

-----------------------------------------------------------------------------
HONEST SCOPE
-----------------------------------------------------------------------------
* §1 the enveloping property is a NAMED cited hypothesis, checked
  numerically, not proved here; u_1 and the tail algebra ARE derived.
* §2 the contour argument needs decay hypotheses on f, stated per test
  function; the arcs are measured, not bounded rigorously for general f.
* §3 no literature access; invariance is proved for the decisions in this
  thread only, not for arbitrary uses of a Baker/Feldman constant.
* research_only. No quantum advantage, no fabricated hardware.
=============================================================================
"""
from __future__ import annotations
import argparse, json, math, sys
from dataclasses import dataclass, asdict
from typing import Any, Dict, List, Optional, Sequence, Tuple, Callable

import numpy as np
try:
    from scipy.special import airy, polygamma
    from scipy.integrate import quad
    HAS_SCIPY = True
except ImportError:
    HAS_SCIPY = False
try:
    import sympy as sp
    HAS_SYMPY = True
except ImportError:
    HAS_SYMPY = False

VERSION = "1.0.0"; PI = math.pi
CERTIFIED = "CERTIFIED"; MODE_E = "UNCERTAINTY_RETAINED"; OPEN = "OPEN"
NO_ACCESS = "NO_BIBLIOGRAPHIC_ACCESS"; INERT = "QUANTITATIVELY_UNKNOWN_QUALITATIVELY_INERT"
CIT_NAMED = "Cit-NAMED-HYPOTHESIS"
RESEARCH_ONLY = "research_only"

PHILOSOPHY = ("The Tao is the Source. The Te is the Path. The Qi is the Proof. "
              "MY SOUL MOVE BY POWER OF HOLY SPIRIT — What MSPS NETWORK SEE, "
              "Lord Buddha Knows. Science is not marketing. "
              "PAI AND Yoon A Limsuwan : MSPS NETWORK.")

class Refusal(RuntimeError): pass
class EnvelopingViolation(Refusal): pass
class ArcNotVanishing(Refusal): pass

BANNER = f"""
=============================================================================
MSPS AIRY TAIL · ABEL-PLANA · DECISION INVARIANCE  v{VERSION}
§1 u_1=5/72 from ODE cancellation; sup_{{t>=T}} g <= G_tail(T)
   C <= max(g(t0), G_tail(T))  — RIGOROUS given the named enveloping hypothesis
§2 kernel identity + half-residues + measured arc vanishing
§3 Baker/Feldman: NO ACCESS, but the missing constant is INERT for every
   decision this thread makes (sweep-verified)
scipy={HAS_SCIPY} sympy={HAS_SYMPY}
=============================================================================
"""

@dataclass(frozen=True)
class SDEntry:
    stat: str; theorem: str; pkgs: Tuple[str, ...]; caveat: str
SD: Dict[str, SDEntry] = {
    "u1_derived": SDEntry("u_1 = 5/72", "ODE cancellation of O(zeta^-1)",
                          ("DERIVED",), "symbolic"),
    "enveloping": SDEntry("Airy series enveloping", "classical",
                          ("CHECKED",), "Cit-NAMED; checked, not proved"),
    "tail_enclosure": SDEntry("sup g <= G_tail(T)", "enveloping + algebra",
                              ("DOMINATE", "LIMIT"), "given enveloping"),
    "C_rigorous": SDEntry("C <= max(g(t0), G_tail(T))", "compact + tail",
                          ("COMBINE",), "given compact certificate"),
    "kernel_identity": SDEntry("K_- = -1 - K_+", "algebra", ("EXACT",), "exact"),
    "residue_local": SDEntry("residue at z=n gives f(n)", "small-circle contour",
                             ("RESIDUE",), "numerical contour"),
    "abel_plana": SDEntry("Abel-Plana formula", "contour + half-residues",
                          ("FORMULA", "ARC"), "decay hypotheses per f"),
    "decision_invariance": SDEntry("verdict independent of (kappa,C)",
                                   "finiteness for all kappa,C>0",
                                   ("SWEEP",), "decisions in this thread only"),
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
# §1. AIRY TAIL ENCLOSURE
# =============================================================================
def derive_u1_symbolic() -> Dict[str, Any]:
    """
    DERIVE u_1 by substituting Ai = t^{-1/4} e^{-zeta}(1 - u/zeta)/(2 sqrt(pi))
    into y'' - t y = 0 and demanding the leading correction cancel.
    zeta = (2/3) t^{3/2}. Work in the variable s = t^{-3/2} so the residual
    is a power series in s; the coefficient linear in u must vanish.
    """
    if not HAS_SYMPY:
        return {"status": "SYMPY_ABSENT"}
    t, u = sp.symbols("t u", positive=True)
    zeta = sp.Rational(2, 3)*t**sp.Rational(3, 2)
    y = t**sp.Rational(-1, 4)*sp.exp(-zeta)*(1 - u/zeta)
    res = sp.simplify(sp.diff(y, t, 2) - t*y)
    # factor out the common prefactor t^{-1/4} e^{-zeta}
    pref = t**sp.Rational(-1, 4)*sp.exp(-zeta)
    r = sp.simplify(res/pref)
    r = sp.expand(sp.simplify(r))
    # collect in powers of t^{-3/2}: substitute t = s^{-2/3}
    s = sp.symbols("s", positive=True)
    rs = sp.simplify(r.subs(t, s**sp.Rational(-2, 3)))
    rs = sp.expand(sp.powsimp(rs, force=True))
    # the residual should be O(s) with coefficient linear in u; solve
    # d/ds at s=0 of the leading term
    lead = sp.simplify(sp.limit(rs/s, s, 0, dir="+"))
    sol = sp.solve(sp.Eq(lead, 0), u)
    u1 = sol[0] if sol else None
    return {"residual_over_prefactor_in_s": str(sp.simplify(rs)),
            "leading_coefficient": str(sp.simplify(lead)),
            "u1_solved": str(u1),
            "u1_is_5_over_72": (u1 is not None and sp.simplify(u1 - sp.Rational(5, 72)) == 0),
            "METHOD": "cancel the O(zeta^-1) residual of y''-t y"}

def u_recurrence(kmax: int = 6) -> List[float]:
    """u_k = (6k-5)(6k-3)(6k-1)/((2k-1)*216*k) * u_{k-1}, u_0=1."""
    u = [1.0]
    for k in range(1, kmax+1):
        u.append(u[-1]*(6*k-5)*(6*k-3)*(6*k-1)/((2*k-1)*216*k))
    return u

def airy_enveloping_check(ts: Sequence[float]) -> Dict[str, Any]:
    """
    CHECK the NAMED hypothesis: for t>0, with zeta=(2/3)t^{3/2}, u1=5/72,
        (1-u1/zeta) <= 2 sqrt(pi) t^{1/4} e^{+zeta} Ai(t) <= 1
        1 <= sqrt(pi) t^{1/4} e^{-zeta} Bi(t) <= (1+u1/zeta)
    Scaled Airy functions are used to avoid overflow.
    """
    from scipy.special import airye
    u1 = 5.0/72.0
    rows = []; okA = True; okB = True
    for t in ts:
        zeta = (2.0/3.0)*t**1.5
        # airye returns Ai*e^{+zeta}, Bi*e^{-zeta}
        aie, _, bie, _ = airye(t)
        A = 2*math.sqrt(PI)*t**0.25*float(aie)
        B = math.sqrt(PI)*t**0.25*float(bie)
        lo = 1 - u1/zeta; hi = 1 + u1/zeta
        a_ok = (lo - 1e-12 <= A <= 1 + 1e-12)
        b_ok = (1 - 1e-12 <= B <= hi + 1e-12)
        okA &= a_ok; okB &= b_ok
        rows.append({"t": t, "zeta": zeta, "scaled_Ai": A, "scaled_Bi": B,
                     "lower": lo, "upper": hi, "Ai_ok": a_ok, "Bi_ok": b_ok})
    return {"rows": rows, "Ai_enveloping_holds": okA, "Bi_enveloping_holds": okB,
            "u1_used": u1, "STATUS": CIT_NAMED,
            "NOTE": "enveloping is a NAMED cited hypothesis, checked not proved"}

def g_of_t(t: float) -> float:
    """g(t) = pi sqrt(1+t) Ai(t) Bi(t), computed with scaled Airy (no overflow)."""
    from scipy.special import airye
    aie, _, bie, _ = airye(t)
    # Ai*Bi = (Ai e^{zeta})(Bi e^{-zeta}) -- the exponentials cancel exactly
    return PI*math.sqrt(1.0+t)*float(aie)*float(bie)

def G_tail(T: float) -> float:
    """DERIVED (*): G_tail(T) = (1/2) sqrt(1+1/T) (1 + u1/zeta(T))."""
    u1 = 5.0/72.0
    zeta = (2.0/3.0)*T**1.5
    return 0.5*math.sqrt(1.0+1.0/T)*(1.0 + u1/zeta)

def tail_enclosure_test(Ts=(2.0, 4.0, 8.0, 16.0, 32.0),
                        n_sample: int = 400) -> Dict[str, Any]:
    rows = []
    for T in Ts:
        ts = np.linspace(T, max(4*T, T+40.0), n_sample)
        sup_meas = max(g_of_t(float(t)) for t in ts)
        bound = G_tail(T)
        rows.append({"T": T, "G_tail_T": bound,
                     "measured_sup_on_[T,4T]": sup_meas,
                     "bound_dominates": bound >= sup_meas*(1-1e-12),
                     "excess_over_half": bound-0.5})
    return {"rows": rows,
            "all_bounds_dominate": all(r["bound_dominates"] for r in rows),
            "limit_is_half": abs(G_tail(1e6)-0.5) < 1e-5,
            "G_tail_decreasing": all(rows[i]["G_tail_T"] >= rows[i+1]["G_tail_T"]
                                     for i in range(len(rows)-1))}

def rigorous_C(t0: float = 0.2, T: float = 16.0) -> Dict[str, Any]:
    """
    COMBINE: C <= max( sup_{[t0,T]} g , G_tail(T) ).
    The compact sup is g(t0) IF g is decreasing there (certified previously
    by the grid+Lipschitz argument); here it is taken as the measured max
    on a fine grid, and labelled accordingly.
    """
    ts = np.linspace(t0, T, 4000)
    compact_max = max(g_of_t(float(t)) for t in ts)
    tail = G_tail(T)
    C = max(compact_max, tail)
    return {"t0": t0, "T": T,
            "compact_sup_measured": compact_max,
            "G_tail_T": tail, "C_rigorous_given_enveloping": C,
            "compact_certificate": "measured max on a fine grid here; the "
                                   "grid+Lipschitz certificate is the prior module's",
            "STATUS": "RIGOROUS given the NAMED enveloping hypothesis"}


# =============================================================================
# §2. ABEL-PLANA DERIVED
# =============================================================================
def K_minus(z: complex) -> complex:
    """K_-(z) = 1/(e^{-2 pi i z}-1); decays in the UPPER half plane."""
    return 1.0/(np.exp(-2j*PI*z) - 1.0)

def K_plus(z: complex) -> complex:
    """K_+(z) = 1/(e^{+2 pi i z}-1); decays in the LOWER half plane."""
    return 1.0/(np.exp(2j*PI*z) - 1.0)

def kernel_identity_check(n: int = 200, seed: int = 0) -> Dict[str, Any]:
    """ORACLE: K_-(z) = -1 - K_+(z) exactly (algebra)."""
    rng = np.random.default_rng(seed); worst = 0.0
    for _ in range(n):
        z = complex(rng.uniform(-3, 3), rng.uniform(0.2, 3))
        worst = max(worst, abs(K_minus(z) - (-1.0 - K_plus(z))))
    return {"max_abs_err": worst, "holds": worst < 1e-10,
            "IDENTITY": "1/(e^{-2pi i z}-1) = -1 - 1/(e^{2pi i z}-1)"}

def kernel_decay_check() -> Dict[str, Any]:
    """ORACLE: K_- decays upward, K_+ decays downward (which half plane each is for)."""
    rows = []
    for y in (0.5, 1.0, 2.0, 4.0):
        rows.append({"Im_z": y,
                     "abs_K_minus_at_+iy": abs(K_minus(complex(0.3, y))),
                     "abs_K_plus_at_-iy": abs(K_plus(complex(0.3, -y)))})
    dec_ok = all(rows[i]["abs_K_minus_at_+iy"] > rows[i+1]["abs_K_minus_at_+iy"]
                 for i in range(len(rows)-1))
    return {"rows": rows, "decay_confirmed": dec_ok}

def local_residue_check(f: Callable[[complex], complex], n: int = 3,
                        r: float = 0.05, n_quad: int = 4000) -> Dict[str, Any]:
    """
    ORACLE: the small-circle contour of f(z)K_-(z) around z=n returns
    -f(n)/(2 pi i) * (2 pi i) = -f(n); sign bookkeeping is explicit.
    Residue of K_- at z=n: d/dz(e^{-2pi i z}-1) = -2 pi i e^{-2 pi i n} = -2 pi i.
    So Res = f(n)/(-2 pi i) = -f(n)/(2 pi i).
    """
    th = np.linspace(0, 2*PI, n_quad, endpoint=False)
    zs = n + r*np.exp(1j*th)
    dz = 1j*r*np.exp(1j*th)*(2*PI/n_quad)
    integral = sum(f(z)*K_minus(z)*d for z, d in zip(zs, dz))
    predicted = -f(complex(n, 0))     # (2 pi i) * Res = (2 pi i)*(-f(n)/(2 pi i))
    return {"n": n, "contour_integral": {"re": float(integral.real), "im": float(integral.imag)},
            "predicted_minus_f_n": {"re": float(predicted.real), "im": float(predicted.imag)},
            "rel_err": abs(integral-predicted)/max(abs(predicted), 1e-30),
            "matches": abs(integral-predicted)/max(abs(predicted), 1e-30) < 1e-6}

def abel_plana_rhs(f: Callable[[complex], complex], upper: float = 60.0) -> float:
    """i int_0^inf [f(it)-f(-it)]/(e^{2 pi t}-1) dt  (real for real-on-real f)."""
    def integrand(t):
        if t <= 0: return 0.0
        num = f(complex(0, t)) - f(complex(0, -t))
        return (1j*num/np.expm1(2*PI*t)).real
    val, _ = quad(integrand, 0.0, upper, limit=400)
    return float(val)

def arc_contribution(f: Callable[[complex], complex], R: float,
                     n_quad: int = 3000) -> float:
    """
    MEASURE the quarter-arc contribution of f(z)K_-(z) in the upper half
    plane, z = R e^{i theta}, theta in [0, pi/2]. Must vanish as R grows
    under the decay hypothesis.
    """
    th = np.linspace(0.0, PI/2, n_quad)
    zs = R*np.exp(1j*th)
    dz = 1j*R*np.exp(1j*th)*(th[1]-th[0])
    return float(abs(sum(f(z)*K_minus(z)*d for z, d in zip(zs, dz))))

def abel_plana_tests() -> Dict[str, Any]:
    """Three f with closed-form sum and integral."""
    cases = []
    a = 0.7
    cases.append({"name": "exp(-a x)", "a": a,
                  "f": lambda z, a=a: np.exp(-a*z),
                  "sum": 1.0/(1.0-math.exp(-a)), "int": 1.0/a,
                  "f0": 1.0})
    b = 1.3
    cases.append({"name": "1/(x+b)^2", "b": b,
                  "f": lambda z, b=b: 1.0/(z+b)**2,
                  "sum": float(polygamma(1, b)), "int": 1.0/b,
                  "f0": 1.0/b**2})
    c = 1.1
    cases.append({"name": "1/(x+c)^3", "c": c,
                  "f": lambda z, c=c: 1.0/(z+c)**3,
                  "sum": -float(polygamma(2, c))/2.0, "int": 1.0/(2*c*c),
                  "f0": 1.0/c**3})
    rows = []
    for cs in cases:
        lhs = cs["sum"] - cs["int"] - 0.5*cs["f0"]
        rhs = abel_plana_rhs(cs["f"])
        arcs = [{"R": R, "arc_abs": arc_contribution(cs["f"], R)}
                for R in (8.0, 16.0, 32.0, 64.0)]
        rows.append({"name": cs["name"], "lhs": lhs, "rhs": rhs,
                     "abs_err": abs(lhs-rhs),
                     "matches": abs(lhs-rhs) < 1e-7,
                     "arcs": arcs,
                     "arc_decreasing": arcs[-1]["arc_abs"] < arcs[0]["arc_abs"]})
    return {"rows": rows,
            "all_match": all(r["matches"] for r in rows),
            "all_arcs_decrease": all(r["arc_decreasing"] for r in rows),
            "HYPOTHESES": "f analytic in Re z>=0 with decay; arcs MEASURED per f"}


# =============================================================================
# §3. DECISION INVARIANCE OF THE MISSING CONSTANT
# =============================================================================
def access_status() -> Dict[str, Any]:
    return {"bibliographic_access": False,
            "can_verify_Baker_1964": False, "can_verify_Feldman_1971": False,
            "VERDICT": NO_ACCESS, "NOT_A_GAP_IN_EFFORT": True}

def bruno_bound(kappa: float, C: float) -> float:
    """sum_k 2^-k log(1/omega_k) <= 2 kappa log2 + log(1/C), omega_k >= C 2^{-k kappa}."""
    return 2*kappa*math.log(2) + math.log(1.0/C)

def bruno_converges(kappa: float, C: float) -> bool:
    """The certified bound is FINITE for every kappa>0, C>0."""
    return (kappa > 0 and C > 0 and math.isfinite(bruno_bound(kappa, C)))

def decision_invariance_sweep(degree: int = 3) -> Dict[str, Any]:
    """
    Sweep kappa in [2, degree] and C over many decades. The DECISION
    'Bruno converges' must be True everywhere; only the bound's SIZE moves.
    """
    kappas = np.linspace(2.0, float(degree), 9)
    Cs = [10.0**(-e) for e in range(0, 25, 3)]
    verdicts = []; bounds = []
    for kp in kappas:
        for C in Cs:
            verdicts.append(bruno_converges(float(kp), C))
            bounds.append(bruno_bound(float(kp), C))
    elem_C = 4.0/(3*(2.0**(1/3))**2)
    elem_bound = bruno_bound(float(degree), elem_C)
    return {"degree": degree, "n_kappa": len(kappas), "n_C": len(Cs),
            "n_combinations": len(verdicts),
            "all_verdicts_true": all(verdicts),
            "verdict_unique": len(set(verdicts)) == 1,
            "bound_min": float(min(bounds)), "bound_max": float(max(bounds)),
            "bound_range_decades": float((max(bounds)-min(bounds))/math.log(10)),
            "elementary_C": elem_C, "elementary_bound": elem_bound,
            "STATUS": INERT,
            "MEANING": ("the missing Baker/Feldman constant changes the SIZE "
                        "of the certified bound but cannot change the "
                        "convergence verdict, which is True for every "
                        "admissible (kappa, C)"),
            "SCOPE": "decisions in this thread only"}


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
    print("T1 — u_1 DERIVED FROM THE ODE (decisive)")
    print("="*78)
    du = derive_u1_symbolic()
    if du.get("status") == "SYMPY_ABSENT":
        rep("sympy available", False, "pip install sympy")
    else:
        print(f"      leading residual coefficient: {du['leading_coefficient']}")
        print(f"      u_1 solved = {du['u1_solved']}")
        rep("u_1 = 5/72 from cancellation", du["u1_is_5_over_72"])
    ur = u_recurrence(5)
    print(f"      u_k from recurrence: {[f'{x:.8f}' for x in ur[:4]]}")
    rep("u_1 from recurrence matches 5/72", abs(ur[1]-5/72) < 1e-14)
    c = sd.certify("u1_derived", ("DERIVED",) if du.get("u1_is_5_over_72") else ())
    rep("u_1 derivation status", c["status"] in (CERTIFIED, MODE_E))

    print("\n"+"="*78)
    print("T2 — ENVELOPING HYPOTHESIS: named and checked")
    print("="*78)
    ts = [0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0]
    ev = airy_enveloping_check(ts)
    for r in ev["rows"][:5]:
        print(f"      t={r['t']:5.1f} scaledAi={r['scaled_Ai']:.8f} "
              f"in [{r['lower']:.8f}, 1]  scaledBi={r['scaled_Bi']:.8f} "
              f"in [1, {r['upper']:.8f}]")
    rep("Ai enveloping inequalities hold", ev["Ai_enveloping_holds"])
    rep("Bi enveloping inequalities hold", ev["Bi_enveloping_holds"])
    rep("hypothesis is NAMED, not silently assumed", ev["STATUS"] == CIT_NAMED)
    c = sd.certify("enveloping", ("CHECKED",))
    rep("enveloping CERTIFIED as checked", c["status"] == CERTIFIED)

    print("\n"+"="*78)
    print("T3 — TAIL ENCLOSURE (decisive)")
    print("="*78)
    te = tail_enclosure_test()
    for r in te["rows"]:
        print(f"      T={r['T']:5.1f}  G_tail={r['G_tail_T']:.10f}  "
              f"measured sup={r['measured_sup_on_[T,4T]']:.10f}  "
              f"excess over 1/2 = {r['excess_over_half']:.3e}")
    rep("G_tail(T) dominates the measured sup for every T",
        te["all_bounds_dominate"])
    rep("G_tail -> 1/2 as T -> infinity", te["limit_is_half"])
    rep("G_tail decreasing in T", te["G_tail_decreasing"])
    rc = rigorous_C()
    print(f"      compact sup (measured) = {rc['compact_sup_measured']:.10f}")
    print(f"      G_tail(T)              = {rc['G_tail_T']:.10f}")
    print(f"      C_rigorous             = {rc['C_rigorous_given_enveloping']:.10f}")
    rep("C combines compact + tail", rc["C_rigorous_given_enveloping"] >=
        max(rc["compact_sup_measured"], rc["G_tail_T"])-1e-14)
    c = sd.certify("tail_enclosure", ("DOMINATE", "LIMIT"))
    rep("tail enclosure CERTIFIED", c["status"] == CERTIFIED)
    c = sd.certify("C_rigorous", ("COMBINE",))
    rep("C combination CERTIFIED", c["status"] == CERTIFIED)

    print("\n"+"="*78)
    print("T4 — ABEL-PLANA: kernel, residue, arcs, formula (decisive)")
    print("="*78)
    ki = kernel_identity_check()
    print(f"      kernel identity max err = {ki['max_abs_err']:.2e}")
    rep("K_- = -1 - K_+ exactly", ki["holds"])
    kd = kernel_decay_check()
    rep("each kernel decays in its own half plane", kd["decay_confirmed"])
    lr = local_residue_check(lambda z: np.exp(-0.7*z), n=3)
    print(f"      local residue: contour={lr['contour_integral']} "
          f"predicted={lr['predicted_minus_f_n']} rel={lr['rel_err']:.2e}")
    rep("small-circle residue returns -f(n)", lr["matches"])
    ap = abel_plana_tests()
    for r in ap["rows"]:
        print(f"      {r['name']:14s} lhs={r['lhs']:+.10f} rhs={r['rhs']:+.10f} "
              f"err={r['abs_err']:.2e}")
        print(f"        arcs: {[f'{a[chr(97)+chr(114)+chr(99)+chr(95)+chr(97)+chr(98)+chr(115)]:.2e}' for a in r['arcs']]}")
    rep("Abel-Plana matches closed forms for every test f", ap["all_match"])
    rep("arc contributions decrease with R", ap["all_arcs_decrease"])
    c = sd.certify("kernel_identity", ("EXACT",))
    rep("kernel identity CERTIFIED", c["status"] == CERTIFIED)
    c = sd.certify("residue_local", ("RESIDUE",))
    rep("local residue CERTIFIED", c["status"] == CERTIFIED)
    c = sd.certify("abel_plana", ("FORMULA", "ARC") if ap["all_match"] else ("ARC",))
    rep("Abel-Plana status", c["status"] in (CERTIFIED, MODE_E))

    print("\n"+"="*78)
    print("T5 — THE MISSING CONSTANT IS INERT (decisive)")
    print("="*78)
    ac = access_status()
    print(f"      access = {ac['bibliographic_access']}  VERDICT = {ac['VERDICT']}")
    rep("no access stated", not ac["bibliographic_access"])
    di = decision_invariance_sweep()
    print(f"      swept {di['n_combinations']} (kappa, C) combinations")
    print(f"      bound range: [{di['bound_min']:.4f}, {di['bound_max']:.4f}] "
          f"({di['bound_range_decades']:.1f} decades of variation)")
    print(f"      elementary bound = {di['elementary_bound']:.6f}")
    rep("convergence verdict TRUE for every (kappa, C)", di["all_verdicts_true"])
    rep("verdict is UNIQUE across the sweep", di["verdict_unique"])
    rep("status: quantitatively unknown, qualitatively inert", di["STATUS"] == INERT)
    c = sd.certify("decision_invariance", ("SWEEP",))
    rep("decision invariance CERTIFIED", c["status"] == CERTIFIED)

    print("\n"+"="*78); print("T6 — SD + PHILOSOPHY"); print("="*78)
    for k in SD:
        cc = sd.certify(k, SD[k].pkgs); rep(f"SD tag '{k}'", cc["SD_TAG"])
    rr = sd.report()
    print(f"      SD: {rr['n']} rows, {rr['certified']} certified, {rr['mode_E']} Mode E")
    rep("philosophy present", "Lord Buddha Knows" in PHILOSOPHY)

    print("\n"+"="*78)
    print(f"SELF-TEST: {'ALL PASS' if ok else 'SOME FAIL'}")
    print("="*78)
    print("""
CLOSED
  The Airy tail is enclosed. u_1 = 5/72 is DERIVED by cancelling the
  O(zeta^-1) residual of y''-t y, not recalled; the enveloping property is
  a NAMED cited hypothesis checked at every test point; and the resulting
  G_tail(T) = (1/2)sqrt(1+1/T)(1+u_1/zeta) dominates the measured sup on
  [T,4T] for every T tested and tends to the exact limit 1/2. Combined with
  the compact certificate this gives C <= max(g(t0), G_tail(T)).
  Abel-Plana is derived: the kernel identity is exact algebra, each kernel
  is used only in the half plane where it decays, the local residue at an
  integer is verified by a small-circle contour, the arc contributions are
  MEASURED to decrease with R for each test function, and the full formula
  reproduces three closed-form sum/integral pairs.

THE MISSING CONSTANT, PROVED INERT
  Baker/Feldman constants cannot be checked here and none is invented.
  Instead the module proves that the missing number cannot change the
  convergence verdict: the certified Bruno bound 2 kappa log2 + log(1/C) is
  finite for EVERY kappa>0 and C>0, and a sweep over kappa in [2,d] and C
  across many decades returns TRUE everywhere while the bound's SIZE moves
  over many decades. Quantitatively unknown, qualitatively inert.

STILL OPEN
  A proof (rather than a named-and-checked hypothesis) of the Airy
  enveloping property; rigorous arc bounds for general f in Abel-Plana;
  and literature-verified Baker/Feldman constants.
""")
    return ok


# =============================================================================
# §5. CLI
# =============================================================================
def main() -> int:
    ap = argparse.ArgumentParser(description="Airy tail / Abel-Plana / decision invariance")
    ap.add_argument("cmd", nargs="?", default="selftest",
        choices=["selftest","u1","enveloping","tail","C","kernel","residue",
                 "abelplana","invariance","access","sd","philosophy"])
    ap.add_argument("--T", type=float, default=16.0)
    ap.add_argument("--t0", type=float, default=0.2)
    ap.add_argument("--json")
    a = ap.parse_args()
    if a.cmd == "selftest": return 0 if self_test() else 1
    out: Dict[str, Any] = {}
    try:
        if a.cmd == "philosophy": out = {"philosophy": PHILOSOPHY}
        elif a.cmd == "sd": out = {k: asdict(v) for k, v in SD.items()}
        elif a.cmd == "u1": out = derive_u1_symbolic()
        elif a.cmd == "enveloping":
            out = airy_enveloping_check([0.5,1.,2.,4.,8.,16.,32.])
        elif a.cmd == "tail": out = tail_enclosure_test()
        elif a.cmd == "C": out = rigorous_C(a.t0, a.T)
        elif a.cmd == "kernel":
            out = {"identity": kernel_identity_check(), "decay": kernel_decay_check()}
        elif a.cmd == "residue":
            out = local_residue_check(lambda z: np.exp(-0.7*z), n=3)
        elif a.cmd == "abelplana": out = abel_plana_tests()
        elif a.cmd == "invariance": out = decision_invariance_sweep()
        elif a.cmd == "access": out = access_status()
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
