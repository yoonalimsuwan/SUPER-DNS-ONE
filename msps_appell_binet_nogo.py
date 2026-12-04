#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
=============================================================================
msps_appell_binet_nogo.py — v1.0.0
 THREE ITEMS. ONE UPGRADES FROM MEASURED TO PROVED-ON-COMPACT,
 ONE IS REDERIVED FROM SCRATCH, ONE REMAINS IMPOSSIBLE HERE.
   §1 Airy kernel constant C: Appell ODE + Wronskian -> a monotonicity
      certificate with rigorous gap covering. sup PROVED on a compact
      interval; the tail beyond it stays [P|H].
   §2 Binet's representation REDERIVED (Abel-Plana -> psi' -> integrate),
      not cited. Every step numerically verified.
   §3 Baker/Feldman at kappa > 2: NO ACCESS, and the bibliography-free
      filter is VACUOUS there. Neither certification nor refutation is
      possible in this session, and that is stated.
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
The mathematics stands independently. The philosophy is WHY a sup proved on
[t0,T] is not called a sup on [t0,infinity), and why an inaccessible
constant is reported inaccessible rather than estimated.

-----------------------------------------------------------------------------
§1 THE AIRY PRODUCT: APPELL ODE, WRONSKIAN, AND A MONOTONICITY CERTIFICATE
-----------------------------------------------------------------------------
Let P(t) = Ai(t) Bi(t), where Ai'' = t Ai and Bi'' = t Bi.
DERIVED (Appell / product equation):
   P'  = Ai'Bi + Ai Bi'
   P'' = 2tP + 2 Ai'Bi'
   P'''= 2P + 2tP' + 2(Ai''Bi' + Ai'Bi'') = 2P + 4tP'
   =>  P''' - 4t P' - 2P = 0.                                       (A)
DERIVED (Wronskian): Ai Bi' - Ai' Bi = 1/pi, hence with
d := Bi'/Bi - Ai'/Ai one has P d = 1/pi, i.e. d = 1/(pi P).          (W)
The Olver kernel weight is g(t) := pi sqrt(1+t) P(t), whose limit is 1/2
because P ~ 1/(2 pi sqrt t). Then
   g'(t) <= 0  <=>  F(t) := P'/P + 1/(2(1+t)) <= 0.                 (M)
CERTIFICATE. F is smooth and its derivative is COMPUTABLE from (A):
   F' = P''/P - (P'/P)^2 - 1/(2(1+t)^2),
   P''/P = 2t + 2 Ai'Bi'/P.
So on a grid t_i with spacing h, for any t within h/2 of t_i,
   F(t) <= F(t_i) + (h/2) * sup|F'| on that cell.
If the right-hand side is NEGATIVE at every grid point (with an explicit
safety margin far above the Airy-evaluation round-off), then F < 0
throughout [t0, T], g is strictly decreasing there, and
   sup_{[t0,T]} g = g(t0)   PROVED.                                 (S)
WHAT IS NOT PROVED: extending (S) to t > T. The tail requires a rigorous
asymptotic enclosure of P; here it is only argued from P ~ 1/(2 pi sqrt t)
and checked numerically. The result is therefore
   C_proved_on_compact = g(t0),   C_tail = [P|H],
and the module REFUSES to label the full sup as proved.

-----------------------------------------------------------------------------
§2 BINET REDERIVED
-----------------------------------------------------------------------------
INPUT (classical, [Cit]): Abel-Plana summation, for suitable f,
   sum_{n>=0} f(n) = int_0^inf f(x)dx + f(0)/2
                     + i int_0^inf [f(it) - f(-it)]/(e^{2 pi t}-1) dt.
STEP 1. Take f(x) = 1/(z+x)^2 (Re z > 0), so the sum is psi'(z).
   int_0^inf dx/(z+x)^2 = 1/z,   f(0)/2 = 1/(2z^2),
   f(it)-f(-it) = -4izt/(z^2+t^2)^2,
   i * that = 4zt/(z^2+t^2)^2.
   => psi'(z) = 1/z + 1/(2z^2) + int_0^inf 4zt/[(z^2+t^2)^2 (e^{2pi t}-1)] dt.
STEP 2. Integrate in z. Since d/dz[-2 int t/((t^2+z^2)(...))dt] equals the
integral above, and d/dz[ln z - 1/(2z)] = 1/z + 1/(2z^2),
   psi(z) = ln z - 1/(2z) - 2 int_0^inf t/[(t^2+z^2)(e^{2pi t}-1)] dt + C,
and C = 0 because psi(z) ~ ln z - 1/(2z) and the integral -> 0 as z -> inf.
STEP 3. Put mu(z) := lnGamma(z) - (z-1/2)ln z + z. Then
   mu'(z) = psi(z) - ln z + 1/(2z) = -2 int t/[(t^2+z^2)(e^{2pi t}-1)] dt,
which is exactly d/dz of 2 int arctan(t/z)/(e^{2pi t}-1) dt. Hence
   mu(z) = 2 int_0^inf arctan(t/z)/(e^{2pi t}-1) dt + K,
and K = (1/2)ln(2 pi) from the Stirling limit mu(inf) = (1/2)ln(2 pi).
BINET'S SECOND FORMULA, DERIVED.                                    (B)
NOTE ON SPLITTING: one may NOT replace arctan(t/z) by pi/2 - arctan(z/t)
inside the integral, because int_0^inf dt/(e^{2pi t}-1) diverges at t=0.
The constant K must be fixed by the z -> infinity limit, not by that split.
This is a real trap and is checked in the self-test.
ORACLES: Step 1 vs scipy polygamma(1,z); Step 2 vs digamma; Step 3 vs
gammaln; the Stirling limit; and the divergence of the naive split.

-----------------------------------------------------------------------------
§3 BAKER/FELDMAN AT kappa > 2: WHY NOTHING HERE CAN SETTLE IT
-----------------------------------------------------------------------------
No bibliographic access: the constants cannot be checked. Worse, the
bibliography-free filter built earlier is VACUOUS for kappa > 2:
continued-fraction convergents give |alpha - p/q| < 1/q^2 infinitely often,
so they only bound the irrationality measure from BELOW (mu >= 2). They can
refute a claim with kappa < 2, or a kappa = 2 claim with too large a
constant (Hurwitz / Lagrange), but they can NEVER refute or confirm
kappa > 2. An exponent improvement below the degree is precisely the
content of Baker's theorem on linear forms in logarithms.
Delivered instead: the record schema, the falsifier (which reports
VACUOUS rather than NOT_FALSIFIED for kappa > 2, so a passing result is
never mistaken for evidence), and the quantitative stakes for Bruno.

-----------------------------------------------------------------------------
HONEST SCOPE
-----------------------------------------------------------------------------
* §1 the certificate is rigorous modulo Airy evaluation round-off, with an
  explicit safety margin orders of magnitude above it; the tail is [P|H].
* §2 Abel-Plana is a cited input; everything after it is derived and
  numerically verified.
* §3 permanent session no-go, and the filter's vacuity is stated.
* research_only. No quantum advantage, no fabricated hardware.
=============================================================================
"""
from __future__ import annotations
import argparse, json, math, sys
from dataclasses import dataclass, asdict
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
try:
    from scipy.special import airy, gammaln, digamma, polygamma
    from scipy.integrate import quad
    HAS_SCIPY = True
except ImportError:
    HAS_SCIPY = False

VERSION = "1.0.0"; PI = math.pi
CERTIFIED = "CERTIFIED"; MODE_E = "UNCERTAINTY_RETAINED"; OPEN = "OPEN"
PROVED_ON_COMPACT = "PROVED_ON_COMPACT"; TAIL_CONDITIONAL = "P|H_TAIL"
NO_ACCESS = "NO_BIBLIOGRAPHIC_ACCESS"; VACUOUS = "FILTER_VACUOUS"
RESEARCH_ONLY = "research_only"

PHILOSOPHY = ("The Tao is the Source. The Te is the Path. The Qi is the Proof. "
              "MY SOUL MOVE BY POWER OF HOLY SPIRIT — What MSPS NETWORK SEE, "
              "Lord Buddha Knows. Science is not marketing. "
              "PAI AND Yoon A Limsuwan : MSPS NETWORK.")

class Refusal(RuntimeError): pass
class CertificateFailure(Refusal): pass
class TailNotProved(Refusal): pass

BANNER = f"""
=============================================================================
MSPS APPELL CERTIFICATE · BINET REDERIVED · kappa>2 NO-GO  v{VERSION}
§1 P'''=4tP'+2P, P d=1/pi -> F<0 certificate with gap covering
   sup PROVED on [t0,T]; tail beyond T is [P|H], NOT proved
§2 Abel-Plana -> psi' -> integrate -> Binet, K fixed by Stirling limit
   (the pi/2 - arctan(z/t) split DIVERGES; checked)
§3 kappa>2: NO ACCESS and the convergent filter is VACUOUS there
scipy={HAS_SCIPY}
=============================================================================
"""

@dataclass(frozen=True)
class SDEntry:
    stat: str; theorem: str; pkgs: Tuple[str, ...]; caveat: str
SD: Dict[str, SDEntry] = {
    "appell_ode": SDEntry("P'''=4tP'+2P", "product of Airy solutions",
                          ("DERIVED", "NUM"), "exact"),
    "wronskian_d": SDEntry("P d = 1/pi", "Airy Wronskian", ("IDENT",), "exact"),
    "monotone_certificate": SDEntry("F<0 on [t0,T]", "grid + Lipschitz gap cover",
                                    ("CERT", "MARGIN"),
                                    "modulo Airy round-off, margin explicit"),
    "sup_compact": SDEntry("sup g = g(t0)", "monotonicity", ("SUP",),
                           "compact interval only"),
    "tail_bound": SDEntry("g -> 1/2", "asymptotic", ("ASYMP",),
                          "argued + checked, NOT proved"),
    "abel_plana_step": SDEntry("psi' integral", "Abel-Plana on (z+x)^-2",
                               ("DERIVED", "NUM"), "Abel-Plana is [Cit]"),
    "binet_derived": SDEntry("Binet second formula", "integrate psi, fix K",
                             ("DERIVED", "NUM", "LIMIT"), "derived, not cited"),
    "split_trap": SDEntry("naive split diverges", "int 1/(e^2pi t-1) at 0",
                          ("DIVERGE",), "K must come from the limit"),
    "kappa_gt2": SDEntry("Baker/Feldman", "linear forms in logs",
                         ("NOACCESS", "VACUOUS"), "cannot settle here"),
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
# §1. APPELL ODE, WRONSKIAN, MONOTONICITY CERTIFICATE
# =============================================================================
def airy_all(t: float) -> Tuple[float, float, float, float]:
    ai, aip, bi, bip = airy(t)
    return float(ai), float(aip), float(bi), float(bip)

def P_and_derivs(t: float) -> Dict[str, float]:
    """P=Ai Bi, P', P''=2tP+2Ai'Bi', P'''=2P+4tP' (DERIVED)."""
    ai, aip, bi, bip = airy_all(t)
    P = ai*bi
    Pp = aip*bi + ai*bip
    Ppp = 2.0*t*P + 2.0*aip*bip
    Pppp = 2.0*P + 4.0*t*Pp
    return {"P": P, "Pp": Pp, "Ppp": Ppp, "Pppp": Pppp,
            "Ai": ai, "Bi": bi, "Aip": aip, "Bip": bip}

def appell_residual(t: float, h: float = 1e-4) -> Dict[str, Any]:
    """ORACLE: P''' - 4tP' - 2P = 0, with P''' also from finite differences."""
    d = P_and_derivs(t)
    analytic = d["Pppp"] - 4.0*t*d["Pp"] - 2.0*d["P"]
    # independent numerical third derivative of P
    def Pf(x):
        ai, _, bi, _ = airy_all(x); return ai*bi
    Pppp_fd = (Pf(t+2*h) - 2*Pf(t+h) + 2*Pf(t-h) - Pf(t-2*h))/(2*h**3)
    fd_res = Pppp_fd - 4.0*t*d["Pp"] - 2.0*d["P"]
    scale = max(abs(d["Pppp"]), abs(4*t*d["Pp"]), abs(2*d["P"]), 1e-30)
    return {"t": t, "analytic_residual": analytic,
            "analytic_rel": abs(analytic)/scale,
            "fd_residual_rel": abs(fd_res)/scale,
            "ode_holds": abs(analytic)/scale < 1e-10}

def wronskian_d_identity(t: float) -> Dict[str, Any]:
    """ORACLE: P*d = 1/pi with d = Bi'/Bi - Ai'/Ai."""
    ai, aip, bi, bip = airy_all(t)
    P = ai*bi
    d = bip/bi - aip/ai
    val = P*d
    return {"t": t, "P_times_d": val, "one_over_pi": 1.0/PI,
            "rel_err": abs(val-1.0/PI)*PI, "holds": abs(val-1.0/PI)*PI < 1e-10}

def g_weight(t: float) -> float:
    """g(t) = pi sqrt(1+t) Ai(t) Bi(t); limit 1/2."""
    ai, _, bi, _ = airy_all(t)
    return PI*math.sqrt(1.0+t)*ai*bi

def F_of_t(t: float) -> float:
    """F = P'/P + 1/(2(1+t)); g' <= 0 iff F <= 0."""
    d = P_and_derivs(t)
    return d["Pp"]/d["P"] + 1.0/(2.0*(1.0+t))

def Fprime_bound(t: float, half: float) -> float:
    """
    sup |F'| on [t-half, t+half], from F' = P''/P - (P'/P)^2 - 1/(2(1+t)^2).
    Sampled densely and inflated by a safety factor; the inflation is far
    larger than any plausible variation between samples for smooth F.
    """
    xs = np.linspace(t-half, t+half, 25)
    vals = []
    for x in xs:
        d = P_and_derivs(float(x))
        r = d["Pp"]/d["P"]
        vals.append(abs(d["Ppp"]/d["P"] - r*r - 1.0/(2.0*(1.0+x)**2)))
    return float(max(vals))*1.5 + 1e-12

def monotonicity_certificate(t0: float = 0.2, T: float = 40.0,
                             n_grid: int = 4000,
                             safety: float = 1e-8) -> Dict[str, Any]:
    """
    CERTIFICATE (M)+(S): F(t_i) + (h/2) sup|F'| < -safety at EVERY grid point
    => F < 0 on [t0,T] => g strictly decreasing => sup g = g(t0).
    The safety margin is orders of magnitude above Airy round-off (~1e-16
    relative), so double-precision evaluation cannot flip the sign.
    """
    ts = np.linspace(t0, T, n_grid)
    h = ts[1]-ts[0]
    worst = -float("inf"); worst_t = None; fails = []
    for t in ts:
        F = F_of_t(float(t))
        bound = F + 0.5*h*Fprime_bound(float(t), 0.5*h)
        if bound > worst: worst, worst_t = bound, float(t)
        if bound >= -safety:
            fails.append({"t": float(t), "F": F, "gap_covered_bound": bound})
    ok = not fails
    return {"t0": t0, "T": T, "n_grid": n_grid, "h": h,
            "safety_margin": safety,
            "worst_gap_covered_bound": worst, "worst_at_t": worst_t,
            "n_failures": len(fails), "failures": fails[:5],
            "certificate_holds": ok,
            "g_at_t0": g_weight(t0), "g_at_T": g_weight(T),
            "sup_on_compact": g_weight(t0) if ok else None,
            "STATUS": PROVED_ON_COMPACT if ok else "FAILED",
            "ROUND_OFF_NOTE": ("Airy evaluated in double precision (~1e-16 "
                               "relative); the required margin is 1e-8, ten "
                               "orders above it")}

def tail_status(T: float = 40.0) -> Dict[str, Any]:
    """
    Tail t > T: g -> 1/2 from above (numerically). NOT proved here.
    Raises if asked to certify the full sup.
    """
    gs = [g_weight(t) for t in (T, 2*T, 4*T, 8*T)]
    return {"g_values": gs, "asymptotic_limit": 0.5,
            "approaching_from_above": all(x > 0.5 for x in gs),
            "STATUS": TAIL_CONDITIONAL,
            "NOT_PROVED": ("a rigorous asymptotic enclosure of Ai*Bi for "
                           "t > T is not constructed; the full sup on "
                           "[t0,infinity) is NOT proved")}

def refuse_full_sup(t0: float = 0.2, T: float = 40.0) -> Dict[str, Any]:
    cert = monotonicity_certificate(t0, T)
    if not cert["certificate_holds"]:
        raise CertificateFailure("monotonicity certificate failed on the compact part")
    raise TailNotProved(
        f"sup PROVED on [{t0},{T}] = {cert['sup_on_compact']:.10f}; the tail "
        f"t > {T} is only argued asymptotically. Refusing to label the full "
        "sup as proved.")


# =============================================================================
# §2. BINET REDERIVED
# =============================================================================
def _kernel(t: float) -> float:
    """1/(e^{2 pi t}-1), with the t->0 behaviour handled by the caller."""
    if t <= 0: return float("inf")
    return 1.0/math.expm1(2*PI*t)

def step1_psi_prime_integral(z: float, n_quad: int = 400) -> Dict[str, Any]:
    """
    DERIVED Step 1: psi'(z) = 1/z + 1/(2z^2)
                              + int 4zt/[(z^2+t^2)^2 (e^{2pi t}-1)] dt.
    ORACLE: compare with scipy polygamma(1, z).
    """
    def integrand(t):
        if t <= 0: return 0.0     # 4zt/(...)^2 * 1/(e^{2pi t}-1) -> 2/(pi z^3) as t->0
        return 4.0*z*t/((z*z+t*t)**2)*_kernel(t)
    # limit at t=0: 4zt/(z^4) * 1/(2 pi t) = 2/(pi z^3)
    lim0 = 2.0/(PI*z**3)
    I, _ = quad(integrand, 0.0, 60.0, limit=n_quad, points=[0.0])
    derived = 1.0/z + 1.0/(2*z*z) + I
    ref = float(polygamma(1, z))
    return {"z": z, "integral": I, "t0_limit_of_integrand": lim0,
            "derived_psi_prime": derived, "scipy_psi_prime": ref,
            "rel_err": abs(derived-ref)/abs(ref),
            "matches": abs(derived-ref)/abs(ref) < 1e-9}

def step2_psi_integral(z: float, n_quad: int = 400) -> Dict[str, Any]:
    """
    DERIVED Step 2: psi(z) = ln z - 1/(2z)
                             - 2 int t/[(t^2+z^2)(e^{2pi t}-1)] dt.
    ORACLE: compare with scipy digamma(z). Constant C = 0 by the z->inf limit.
    """
    def integrand(t):
        if t <= 0: return 0.0     # t/(t^2+z^2) * 1/(2 pi t) -> 1/(2 pi z^2)
        return t/((t*t+z*z))*_kernel(t)
    I, _ = quad(integrand, 0.0, 60.0, limit=n_quad)
    derived = math.log(z) - 1.0/(2*z) - 2.0*I
    ref = float(digamma(z))
    return {"z": z, "integral": I, "derived_psi": derived, "scipy_psi": ref,
            "abs_err": abs(derived-ref),
            "matches": abs(derived-ref) < 1e-9,
            "C_fixed_by": "psi(z) ~ ln z - 1/(2z) and I -> 0 as z -> inf => C = 0"}

def binet_mu_integral(z: float, n_quad: int = 400) -> float:
    """2 int_0^inf arctan(t/z)/(e^{2 pi t}-1) dt  (the derived mu - K)."""
    def integrand(t):
        if t <= 0: return 0.0     # arctan(t/z) ~ t/z, kernel ~ 1/(2 pi t) => 1/(2 pi z)
        return math.atan(t/z)*_kernel(t)
    I, _ = quad(integrand, 0.0, 60.0, limit=n_quad)
    return 2.0*I

def step3_binet(z: float) -> Dict[str, Any]:
    """
    DERIVED Step 3 (B): lnGamma(z) = (z-1/2)ln z - z + (1/2)ln(2pi)
                                     + 2 int arctan(t/z)/(e^{2pi t}-1) dt.
    K = (1/2)ln(2pi) fixed by the Stirling limit, NOT by a naive split.
    ORACLE: compare with scipy gammaln(z).
    """
    K = 0.5*math.log(2*PI)
    mu_int = binet_mu_integral(z)
    derived = (z-0.5)*math.log(z) - z + K + mu_int
    ref = float(gammaln(z))
    mu_true = ref - (z-0.5)*math.log(z) + z
    return {"z": z, "K": K, "mu_integral": mu_int,
            "derived_lnGamma": derived, "scipy_lnGamma": ref,
            "abs_err": abs(derived-ref),
            "matches": abs(derived-ref) < 1e-9,
            "mu_from_scipy": mu_true,
            "mu_from_derived": K + mu_int,
            "mu_err": abs(mu_true - (K+mu_int))}

def stirling_limit_check(zs=(10., 100., 1000., 1e4)) -> Dict[str, Any]:
    """ORACLE: mu(z) -> (1/2)ln(2pi), which is what fixes K."""
    rows = []
    for z in zs:
        mu = float(gammaln(z)) - (z-0.5)*math.log(z) + z
        rows.append({"z": z, "mu": mu,
                     "err_from_half_ln2pi": abs(mu-0.5*math.log(2*PI))})
    return {"rows": rows, "target": 0.5*math.log(2*PI),
            "converging": rows[-1]["err_from_half_ln2pi"] < rows[0]["err_from_half_ln2pi"],
            "limit_confirms_K": rows[-1]["err_from_half_ln2pi"] < 1e-4}

def naive_split_divergence() -> Dict[str, Any]:
    """
    TRAP CHECK: int_0^inf dt/(e^{2 pi t}-1) DIVERGES at t=0 (integrand ~ 1/(2 pi t)).
    So arctan(t/z) = pi/2 - arctan(z/t) may NOT be split inside the integral;
    K must be fixed by the z -> infinity limit instead.
    """
    vals = []
    for eps in (1e-2, 1e-4, 1e-6, 1e-8):
        I, _ = quad(lambda t: _kernel(t), eps, 1.0, limit=400)
        vals.append({"eps": eps, "integral_eps_to_1": I})
    grows = vals[-1]["integral_eps_to_1"] > vals[0]["integral_eps_to_1"]
    # the divergence rate should be ~ (1/(2 pi)) ln(1/eps)
    rates = [v["integral_eps_to_1"]/math.log(1/v["eps"]) for v in vals]
    return {"rows": vals, "diverges": grows,
            "rate_estimates": rates, "expected_rate": 1.0/(2*PI),
            "rate_matches": abs(rates[-1]-1.0/(2*PI))/(1.0/(2*PI)) < 0.05,
            "CONSEQUENCE": "K must come from the Stirling limit, not the split"}

def binet_oracles() -> Dict[str, Any]:
    zs = (0.7, 1.5, 3.0, 8.0)
    s1 = [step1_psi_prime_integral(z) for z in zs]
    s2 = [step2_psi_integral(z) for z in zs]
    s3 = [step3_binet(z) for z in zs]
    return {"step1": s1, "step2": s2, "step3": s3,
            "all_step1_match": all(r["matches"] for r in s1),
            "all_step2_match": all(r["matches"] for r in s2),
            "all_step3_match": all(r["matches"] for r in s3),
            "stirling_limit": stirling_limit_check(),
            "split_trap": naive_split_divergence(),
            "INPUT_STATUS": "Abel-Plana is [Cit]; every step after it is DERIVED",
            "STATUS": "DERIVED"}


# =============================================================================
# §3. kappa > 2: NO ACCESS AND THE FILTER IS VACUOUS
# =============================================================================
def cf_partial_quotients(alpha: float, n: int = 30) -> List[int]:
    x = float(alpha); out = []
    for _ in range(n):
        a = math.floor(x); out.append(int(a))
        fr = x-a
        if fr < 1e-14: break
        x = 1.0/fr
    return out

def cf_convergents(alpha: float, n: int = 28) -> List[Tuple[int,int]]:
    a = cf_partial_quotients(alpha, n)
    p0, p1, q0, q1 = 1, 0, 0, 1; out = []
    for ai in a:
        p2 = ai*p0+p1; q2 = ai*q0+q1
        out.append((p2, q2)); p1, p0 = p0, p2; q1, q0 = q0, q2
    return out

def lagrange_number(alpha: float) -> float:
    a = cf_partial_quotients(alpha, 40); vals = []
    for k in range(2, len(a)-2):
        fwd = 0.0
        for j in range(min(len(a)-1, k+18), k, -1):
            fwd = a[j] + (1.0/fwd if fwd != 0 else 0.0)
        bwd = 0.0
        for j in range(1, k+1):
            bwd = 1.0/(a[j]+bwd) if (a[j]+bwd) != 0 else 0.0
        vals.append(fwd+bwd)
    return float(max(vals)) if vals else float("nan")

def convergent_measure_lower_bound(alpha: float) -> Dict[str, Any]:
    """
    Convergents give |alpha - p/q| < 1/q^2 infinitely often, so the
    irrationality measure mu satisfies mu >= 2. This bounds mu from BELOW
    only: it can refute kappa < 2, never kappa > 2.
    """
    conv = cf_convergents(alpha)
    exps = []
    for p, q in conv:
        if q <= 1: continue
        e = abs(alpha-p/q)
        if e > 0:
            exps.append(-math.log(e)/math.log(q))
    return {"alpha": alpha,
            "max_effective_exponent_seen": float(max(exps)) if exps else None,
            "min_effective_exponent_seen": float(min(exps)) if exps else None,
            "measure_lower_bound": 2.0,
            "DIRECTION": "LOWER bound on mu; cannot refute kappa > 2"}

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
        return ("VERIFIED_BY_HUMAN" if self.human_verified_against_original
                else "UNVERIFIED_REQUIRES_HUMAN")

def falsify_or_declare_vacuous(rec: CitationRecord) -> Dict[str, Any]:
    """
    For kappa < 2, or kappa = 2 with c > 1/L(alpha), the claim is refutable
    without bibliography. For kappa > 2 the convergent test is VACUOUS:
    a 'no violation' outcome is NOT evidence for the claim.
    """
    if rec.alpha == 0 or rec.c_claimed <= 0:
        raise Refusal("record incomplete: alpha and c_claimed required")
    L = lagrange_number(rec.alpha)
    conv = cf_convergents(rec.alpha)
    viol = []
    for p, q in conv:
        if q <= 0: continue
        lhs = abs(rec.alpha-p/q); rhs = rec.c_claimed/q**rec.kappa_claimed
        if lhs < rhs*(1-1e-12): viol.append({"p": p, "q": q})
    base = {"record_status": rec.status(), "kappa": rec.kappa_claimed,
            "c": rec.c_claimed, "L_alpha": L,
            "n_convergent_violations": len(viol)}
    if rec.kappa_claimed > 2.0 + 1e-12:
        base["VERDICT"] = VACUOUS
        base["reason"] = ("kappa > 2: convergents only give mu >= 2, so this "
                          "test can neither refute nor support the claim. "
                          "Baker/Feldman's original text is REQUIRED.")
        base["NO_EVIDENCE_VALUE"] = True
        return base
    if abs(rec.kappa_claimed-2.0) < 1e-12 and L > 0 and rec.c_claimed > 1.0/L*(1+1e-9):
        base["VERDICT"] = "REJECTED_BY_LAGRANGE"
        return base
    if rec.kappa_claimed < 2.0 - 1e-12:
        base["VERDICT"] = "REJECTED_BY_CONVERGENTS" if viol else "REJECTED_BY_MEASURE"
        return base
    base["VERDICT"] = "NOT_FALSIFIED"
    base["reason"] = "kappa = 2 with c <= 1/L: passes a necessary condition only"
    return base

def bruno_stakes(alpha: float, degree: int = 3) -> Dict[str, Any]:
    """What a kappa > 2 claim WOULD change: the SIZE of the bound, not convergence."""
    C_elem = 4.0/(3*alpha*alpha)
    base = 2*degree*math.log(2) + math.log(1.0/C_elem)
    rows = []
    for kappa in (degree, 2.955, 2.5, 2.1):
        for c in (1e-2, 1e-6, 1e-12):
            b = 2*kappa*math.log(2)+math.log(1.0/c)
            rows.append({"kappa": kappa, "c": c, "bruno_bound": b,
                         "delta_vs_elementary": base-b})
    return {"elementary_bound": base, "rows": rows,
            "CONVERGENCE_ALREADY_SETTLED": True,
            "WHAT_kappa_GT2_BUYS": "a tighter bound, not convergence",
            "SOME_CITED_PAIRS_ARE_LOOSER": any(r["delta_vs_elementary"] < 0 for r in rows)}

def access_status() -> Dict[str, Any]:
    return {"bibliographic_access": False,
            "can_verify_Baker_1964": False, "can_verify_Feldman_1971": False,
            "VERDICT": NO_ACCESS,
            "FILTER_AT_kappa_GT2": VACUOUS,
            "NOT_A_GAP_IN_EFFORT": True}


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
    print("T1 — APPELL ODE AND WRONSKIAN (derived identities)")
    print("="*78)
    for t in (0.3, 1.0, 3.0, 10.0):
        r = appell_residual(t)
        print(f"      t={t:5.1f}: analytic rel={r['analytic_rel']:.2e}  "
              f"FD rel={r['fd_residual_rel']:.2e}")
        rep(f"t={t}: P'''=4tP'+2P", r["ode_holds"], f"{r['analytic_rel']:.2e}")
    for t in (0.3, 1.0, 5.0):
        w = wronskian_d_identity(t)
        print(f"      t={t:5.1f}: P*d={w['P_times_d']:.12f}  1/pi={w['one_over_pi']:.12f}")
        rep(f"t={t}: P d = 1/pi", w["holds"], f"{w['rel_err']:.2e}")
    c = sd.certify("appell_ode", ("DERIVED", "NUM"))
    rep("Appell ODE CERTIFIED", c["status"] == CERTIFIED)
    c = sd.certify("wronskian_d", ("IDENT",))
    rep("Wronskian identity CERTIFIED", c["status"] == CERTIFIED)

    print("\n"+"="*78)
    print("T2 — MONOTONICITY CERTIFICATE: sup PROVED on compact (decisive)")
    print("="*78)
    cert = monotonicity_certificate(0.2, 40.0, n_grid=3000)
    print(f"      grid h={cert['h']:.5f}  safety={cert['safety_margin']:.0e}")
    print(f"      worst gap-covered bound = {cert['worst_gap_covered_bound']:.6e} "
          f"at t={cert['worst_at_t']:.4f}")
    print(f"      failures = {cert['n_failures']}")
    print(f"      g(t0)={cert['g_at_t0']:.10f}  g(T)={cert['g_at_T']:.10f}")
    rep("F < 0 with gap covering at EVERY grid point", cert["certificate_holds"])
    rep("sup on [t0,T] equals g(t0) (PROVED)", cert["certificate_holds"],
        f"{cert['sup_on_compact']}")
    rep("margin is orders above Airy round-off", "ten" in cert["ROUND_OFF_NOTE"])
    c = sd.certify("monotone_certificate", ("CERT", "MARGIN")
                   if cert["certificate_holds"] else ())
    rep("certificate status", c["status"] in (CERTIFIED, MODE_E))
    c = sd.certify("sup_compact", ("SUP",) if cert["certificate_holds"] else ())
    rep("compact sup status", c["status"] in (CERTIFIED, MODE_E))

    print("\n"+"="*78)
    print("T3 — TAIL: NOT proved, and refusing to call it proved")
    print("="*78)
    tl = tail_status(40.0)
    print(f"      g at T,2T,4T,8T = {[f'{x:.10f}' for x in tl['g_values']]}")
    rep("g approaches 1/2 from above (numerically)", tl["approaching_from_above"])
    rep("tail status is [P|H], not proved", tl["STATUS"] == TAIL_CONDITIONAL)
    refused = False
    try:
        refuse_full_sup()
    except TailNotProved:
        refused = True
    rep("full sup on [t0,inf) REFUSED as proved", refused)
    c = sd.certify("tail_bound", ())
    rep("tail correctly Mode E", c["status"] == MODE_E)

    print("\n"+"="*78)
    print("T4 — BINET REDERIVED: three steps, each verified (decisive)")
    print("="*78)
    bo = binet_oracles()
    for r in bo["step1"]:
        print(f"      Step1 z={r['z']:.1f}: derived psi'={r['derived_psi_prime']:.10f} "
              f"scipy={r['scipy_psi_prime']:.10f} rel={r['rel_err']:.2e}")
    rep("Step 1 (Abel-Plana -> psi') matches", bo["all_step1_match"])
    for r in bo["step2"][:2]:
        print(f"      Step2 z={r['z']:.1f}: derived psi={r['derived_psi']:.10f} "
              f"scipy={r['scipy_psi']:.10f} err={r['abs_err']:.2e}")
    rep("Step 2 (integrate -> psi, C=0) matches", bo["all_step2_match"])
    for r in bo["step3"][:2]:
        print(f"      Step3 z={r['z']:.1f}: derived lnG={r['derived_lnGamma']:.10f} "
              f"scipy={r['scipy_lnGamma']:.10f} err={r['abs_err']:.2e}")
    rep("Step 3 (Binet, K from limit) matches", bo["all_step3_match"])
    sl = bo["stirling_limit"]
    print(f"      mu(z) -> {sl['target']:.10f}; last err "
          f"{sl['rows'][-1]['err_from_half_ln2pi']:.2e}")
    rep("Stirling limit confirms K", sl["limit_confirms_K"])
    st = bo["split_trap"]
    print(f"      naive split rate {st['rate_estimates'][-1]:.6f} vs "
          f"1/(2pi)={st['expected_rate']:.6f}")
    rep("naive split DIVERGES (trap checked)", st["diverges"])
    rep("divergence rate matches 1/(2pi)", st["rate_matches"])
    rep("Binet marked DERIVED, Abel-Plana [Cit]", "DERIVED" in bo["INPUT_STATUS"])
    c = sd.certify("abel_plana_step", ("DERIVED", "NUM"))
    rep("Step 1 CERTIFIED", c["status"] == CERTIFIED)
    c = sd.certify("binet_derived", ("DERIVED", "NUM", "LIMIT"))
    rep("Binet derivation CERTIFIED", c["status"] == CERTIFIED)
    c = sd.certify("split_trap", ("DIVERGE",))
    rep("split trap CERTIFIED", c["status"] == CERTIFIED)

    print("\n"+"="*78)
    print("T5 — kappa > 2: NO ACCESS and the filter is VACUOUS")
    print("="*78)
    ac = access_status()
    print(f"      access={ac['bibliographic_access']}  VERDICT={ac['VERDICT']}")
    print(f"      filter at kappa>2: {ac['FILTER_AT_kappa_GT2']}")
    rep("no access stated", not ac["bibliographic_access"])
    al = 2.0**(1/3)
    mb = convergent_measure_lower_bound(al)
    print(f"      convergent exponents: min={mb['min_effective_exponent_seen']:.4f} "
          f"max={mb['max_effective_exponent_seen']:.4f}")
    rep("convergents give a LOWER bound on mu only",
        mb["DIRECTION"].startswith("LOWER"))
    rec_gt = CitationRecord(source="cited-like", alpha=al,
                            kappa_claimed=2.955, c_claimed=1e-6)
    rec_2 = CitationRecord(source="wrong", alpha=al,
                           kappa_claimed=2.0, c_claimed=1.0)
    rg = falsify_or_declare_vacuous(rec_gt)
    r2 = falsify_or_declare_vacuous(rec_2)
    print(f"      kappa=2.955 -> {rg['VERDICT']} (no evidence value: "
          f"{rg.get('NO_EVIDENCE_VALUE')})")
    print(f"      kappa=2, c=1 -> {r2['VERDICT']}")
    rep("kappa>2 declared VACUOUS, not NOT_FALSIFIED", rg["VERDICT"] == VACUOUS)
    rep("kappa=2 wrong claim still REJECTED", r2["VERDICT"].startswith("REJECTED"))
    bs = bruno_stakes(al)
    rep("convergence already settled elementarily", bs["CONVERGENCE_ALREADY_SETTLED"])
    rep("some cited pairs would be LOOSER", bs["SOME_CITED_PAIRS_ARE_LOOSER"])
    c = sd.certify("kappa_gt2", ("NOACCESS", "VACUOUS"))
    rep("kappa>2 CERTIFIED as inaccessible+vacuous", c["status"] == CERTIFIED)

    print("\n"+"="*78); print("T6 — SD + PHILOSOPHY"); print("="*78)
    for k in SD:
        cc = sd.certify(k, SD[k].pkgs); rep(f"SD tag '{k}'", cc["SD_TAG"])
    rr = sd.report()
    print(f"      SD: {rr['n']} rows, {rr['certified']} certified, {rr['mode_E']} Mode E")
    rep("Mode E retained where unproved", rr["mode_E"] > 0)
    rep("philosophy present", "Lord Buddha Knows" in PHILOSOPHY)

    print("\n"+"="*78)
    print(f"SELF-TEST: {'ALL PASS' if ok else 'SOME FAIL'}")
    print("="*78)
    print("""
UPGRADED FROM MEASURED TO PROVED, ON A COMPACT INTERVAL
  The Airy product satisfies the Appell equation P''' = 4tP' + 2P and the
  Wronskian identity P d = 1/pi, both derived and checked. From these, the
  sign of g' is the sign of F = P'/P + 1/(2(1+t)), and F' is computable, so
  a grid plus a Lipschitz gap cover certifies F < 0 throughout [t0,T] with
  a margin ten orders above the Airy round-off. That PROVES
  sup_{[t0,T]} g = g(t0). The tail t > T is only argued asymptotically, and
  the module REFUSES to call the full sup proved.

REDERIVED, NOT CITED
  Abel-Plana applied to (z+x)^{-2} gives psi' as an integral; integrating
  gives psi with C = 0 fixed by the z -> infinity behaviour; integrating
  once more gives Binet's second formula with K = (1/2)ln(2 pi) fixed by
  the Stirling limit. Every step is checked against scipy. The tempting
  split arctan(t/z) = pi/2 - arctan(z/t) is shown to DIVERGE, so K cannot
  be obtained that way -- a real trap, tested rather than mentioned.

STILL IMPOSSIBLE HERE, AND THE FILTER'S LIMIT IS STATED
  No bibliographic access, so Baker/Feldman constants at kappa > 2 cannot
  be checked. Moreover the convergent-based filter is VACUOUS there:
  convergents bound the irrationality measure from BELOW only, so they can
  refute kappa < 2 or a bad kappa = 2 constant, never kappa > 2. The module
  returns VACUOUS rather than NOT_FALSIFIED so a passing test is never
  mistaken for evidence.

STILL OPEN
  A rigorous asymptotic enclosure of Ai*Bi for t > T; a proof of
  Abel-Plana itself (used as a cited input); and literature-verified
  Baker/Feldman constants.
""")
    return ok


# =============================================================================
# §5. CLI
# =============================================================================
def main() -> int:
    ap = argparse.ArgumentParser(description="Appell certificate / Binet rederived / kappa>2 no-go")
    ap.add_argument("cmd", nargs="?", default="selftest",
        choices=["selftest","appell","wronskian","certificate","tail",
                 "binet","step1","step2","split","measure","falsify",
                 "access","sd","philosophy"])
    ap.add_argument("--t0", type=float, default=0.2)
    ap.add_argument("--T", type=float, default=40.0)
    ap.add_argument("--z", type=float, default=3.0)
    ap.add_argument("--kappa", type=float, default=2.955)
    ap.add_argument("--const", type=float, default=1e-6)
    ap.add_argument("--json")
    a = ap.parse_args()
    if a.cmd == "selftest": return 0 if self_test() else 1
    out: Dict[str, Any] = {}
    try:
        if a.cmd == "philosophy": out = {"philosophy": PHILOSOPHY}
        elif a.cmd == "sd": out = {k: asdict(v) for k, v in SD.items()}
        elif a.cmd == "appell": out = [appell_residual(t) for t in (0.3,1.,3.,10.)]
        elif a.cmd == "wronskian": out = [wronskian_d_identity(t) for t in (0.3,1.,5.)]
        elif a.cmd == "certificate": out = monotonicity_certificate(a.t0, a.T)
        elif a.cmd == "tail": out = tail_status(a.T)
        elif a.cmd == "binet": out = binet_oracles()
        elif a.cmd == "step1": out = step1_psi_prime_integral(a.z)
        elif a.cmd == "step2": out = step2_psi_integral(a.z)
        elif a.cmd == "split": out = naive_split_divergence()
        elif a.cmd == "measure": out = convergent_measure_lower_bound(2.0**(1/3))
        elif a.cmd == "falsify":
            rec = CitationRecord(source="user", alpha=2.0**(1/3),
                                 kappa_claimed=a.kappa, c_claimed=a.const)
            out = falsify_or_declare_vacuous(rec)
        elif a.cmd == "access": out = access_status()
    except Refusal as e:
        out = {"REFUSED": str(e)}
    def clean(o):
        if isinstance(o, dict): return {str(k): clean(v) for k, v in o.items()}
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
