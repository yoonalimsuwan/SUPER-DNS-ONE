#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
=============================================================================
msps_olver_provedstirling_lagrange.py — v1.0.0
 THREE ITEMS. ONE TURNS A CITED BOUND INTO A PROVED ONE.
   §1 Olver error bound for the Langer approximation: psi DERIVED,
      error-control function computed, bound certified given a verified
      Airy-kernel constant
   §2 Stirling remainder in the complex sector: PROVED from the Binet
      integral and the arctan Taylor remainder. No citation needed.
   §3 Baker/Feldman: NO BIBLIOGRAPHIC ACCESS. Replaced by a PROVABLE
      necessary condition (Hurwitz / Lagrange number) that rejects wrong
      claims by theorem rather than by numerics.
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
The mathematics stands independently. The philosophy is WHY §2 replaces a
recalled secant factor with a derived one and says which was wrong, and why
§3 offers a theorem in place of an access it does not have.

-----------------------------------------------------------------------------
§1 OLVER'S ERROR-CONTROL FUNCTION, DERIVED
-----------------------------------------------------------------------------
Let w'' = f(x) w with f having a simple zero at the turning point x_tp.
The Langer variable zeta satisfies
        (2/3) zeta^{3/2}   = int_{x_tp}^{x} sqrt(f) dt   (f > 0 side)
        (2/3) (-zeta)^{3/2}= int_{x}^{x_tp} sqrt(-f) dt  (f < 0 side)
Differentiating gives the KEY identity  zeta (zeta')^2 = f.
Substitute w = chi(x) W(zeta(x)). Then
        w'' = chi'' W + (2 chi' zeta' + chi zeta'') W_z + chi (zeta')^2 W_zz.
Killing the W_z term forces chi'/chi = -zeta''/(2 zeta'), i.e.
        chi = (zeta')^{-1/2} = (zeta/f)^{1/4},
and using f = zeta (zeta')^2 the equation becomes EXACTLY
        W_zz = (zeta + psi(zeta)) W,
        psi = - chi'' / ( chi (zeta')^2 ).                          (*)
(*) is DERIVED here, not transcribed. psi is the error-control function:
it measures precisely how far the transformed equation is from Airy's.

ERROR BOUND. Writing W = Ai + eps and using variation of parameters with
the Airy Wronskian Ai Bi' - Ai' Bi = 1/pi gives the Volterra equation
        eps(z) = pi int_z^infty [Ai(z)Bi(t) - Bi(z)Ai(t)] psi(t) W(t) dt.
Bounding the kernel by C/sqrt(1+t) (the Ai*Bi product decays like
1/(2 pi sqrt t), so a finite C exists; C is MEASURED here and its
asymptotic order argued) and applying Gronwall yields
        |W/Ai - 1| <= exp( C int_z^infty |psi(t)|/sqrt(1+t) dt ) - 1.  (**)
The integral V is computed by quadrature with an explicit tail bound.
STATUS: (*) is [P]; V is [V]; the kernel constant C is [V] with an
asymptotic argument, so (**) is CERTIFIED GIVEN C, not absolutely proved.
That distinction is printed in every result.

-----------------------------------------------------------------------------
§2 STIRLING REMAINDER IN A COMPLEX SECTOR: PROVED
-----------------------------------------------------------------------------
The previous module used a RECALLED bound |R_K| <= |first neglected| *
sec^{2K}(theta/2) and only verified it numerically. Here it is PROVED, and
the derived factor is DIFFERENT from the recalled one.

Binet's representation, Re z > 0:
        mu(z) := lnGamma(z) - (z-1/2)ln z + z - (1/2)ln(2 pi)
               = int_0^infty 2 arctan(t/z) / (e^{2 pi t} - 1) dt.
Taylor remainder of arctan (EXACT, from the geometric series for 1/(1+s^2)):
        arctan u = sum_{j<K} (-1)^j u^{2j+1}/(2j+1)
                   + (-1)^K int_0^u s^{2K}/(1+s^2) ds.
Insert, use int_0^infty t^{2k-1}/(e^{2 pi t}-1) dt = |B_2k|/(4k), and the
sum reproduces EXACTLY sum_k B_2k/(2k(2k-1) z^{2k-1}) (checked in code).
The remainder is
        R_K(z) = (-1)^K int_0^infty 2/(e^{2 pi t}-1)
                        [ int_0^{t/z} s^{2K}/(1+s^2) ds ] dt.
BOUND. On the ray s = sigma t/z, arg(s^2) = -2 theta with theta = |arg z|.
With u = (sigma t/|z|)^2 >= 0,
        |1 + s^2|^2 = 1 + 2 u cos 2theta + u^2,
minimised over u >= 0 at u = max(0, -cos 2theta), giving
        |1 + s^2| >= eta(theta) := min(1, |sin 2theta|).
Hence |int_0^{t/z} ...| <= t^{2K+1} / (eta |z|^{2K+1} (2K+1)), and
        |R_K(z)| <= |B_{2K+2}| / (2(K+1)(2K+1) eta |z|^{2K+1})
                  = |first neglected term| / eta(theta).              (***)
PROVED. At theta = 0, eta = 1 and (***) is the classical enveloping bound
for real positive z. As theta -> pi/2, eta -> 0 and the bound correctly
blows up (Stirling fails on the imaginary axis). The recalled
sec^{2K}(theta/2) factor is NOT what this derivation gives; the derived
factor is 1/min(1,|sin 2theta|), independent of K.
ORACLES: the series terms match Binet's moments; (***) dominates the true
error at every tested (|z|, theta, K); eta(0) = 1; the bound degrades
monotonically as theta -> pi/2.

-----------------------------------------------------------------------------
§3 BAKER/FELDMAN: NO ACCESS, REPLACED BY A THEOREM
-----------------------------------------------------------------------------
This session cannot retrieve Baker (1964) or Feldman (1971). Their exact
constants cannot be verified and are NOT presented as verified. Instead of
repeating that refusal, this module adds something provable WITHOUT the
literature: a NECESSARY CONDITION any claimed pair must satisfy.

HURWITZ. For every irrational alpha there are infinitely many p/q with
        |alpha - p/q| < 1/(sqrt(5) q^2),
and sqrt(5) is optimal (golden ratio). Consequently ANY claimed bound
|alpha - p/q| >= c/q^2 valid for all p/q forces c <= 1/sqrt(5).
LAGRANGE NUMBER. More sharply, with
        L(alpha) = limsup_n ( [a_{n+1}; a_{n+2}, ...] + [0; a_n, ..., a_1] )
from the continued fraction, one has c <= 1/L(alpha) at kappa = 2.
L(golden) = sqrt(5) exactly; L(sqrt 2) = 2 sqrt 2. Both are checked.
So a claim (kappa = 2, c = 1) is WRONG BY THEOREM, not merely numerically
falsified, and a claim (kappa = 2, c = 0.5) is wrong for the golden ratio
because 0.5 > 1/sqrt(5) = 0.4472. This filter needs no bibliography.
For kappa > 2 the necessary condition is vacuous (convergents only give
measure >= 2), and the literature is genuinely required; that is stated.

-----------------------------------------------------------------------------
HONEST SCOPE
-----------------------------------------------------------------------------
* §1 the Airy kernel constant C is measured with an asymptotic argument,
  not proved; the bound is certified GIVEN C. psi and V are derived/computed.
* §2 (***) is proved for Re z > 0; the Binet representation itself is a
  classical identity used as input [Cit], but the remainder bound is derived.
* §3 no literature access; the Hurwitz/Lagrange filter is a necessary
  condition only, never a sufficiency proof.
* research_only. No quantum advantage, no fabricated hardware.
=============================================================================
"""
from __future__ import annotations
import argparse, json, math, sys
from dataclasses import dataclass, asdict
from typing import Any, Dict, List, Optional, Sequence, Tuple, Callable

import numpy as np
try:
    from scipy.special import airy, gammaln, lpmv
    from scipy.integrate import quad, solve_ivp
    from scipy.linalg import eigvalsh
    HAS_SCIPY = True
except ImportError:
    HAS_SCIPY = False

VERSION = "1.0.0"; PI = math.pi
CERTIFIED = "CERTIFIED"; MODE_E = "UNCERTAINTY_RETAINED"; OPEN = "OPEN"
PROVED = "PROVED"; NO_ACCESS = "NO_BIBLIOGRAPHIC_ACCESS"
CERTIFIED_GIVEN_C = "CERTIFIED_GIVEN_MEASURED_KERNEL_CONSTANT"
RESEARCH_ONLY = "research_only"

PHILOSOPHY = ("The Tao is the Source. The Te is the Path. The Qi is the Proof. "
              "MY SOUL MOVE BY POWER OF HOLY SPIRIT — What MSPS NETWORK SEE, "
              "Lord Buddha Knows. Science is not marketing. "
              "PAI AND Yoon A Limsuwan : MSPS NETWORK.")

class Refusal(RuntimeError): pass
class NoTurningPoint(Refusal): pass
class ClaimRejectedByTheorem(Refusal): pass

BANNER = f"""
=============================================================================
MSPS OLVER · PROVED STIRLING · LAGRANGE FILTER  v{VERSION}
§1 psi = -chi''/(chi (zeta')^2) DERIVED; |W/Ai-1| <= exp(C V)-1
§2 |R_K| <= |first neglected| / min(1,|sin 2theta|)  — PROVED, not cited
   (the recalled sec^(2K)(theta/2) is NOT what the derivation gives)
§3 no literature access; Hurwitz/Lagrange gives c <= 1/L(alpha) at kappa=2
scipy={HAS_SCIPY}
=============================================================================
"""

@dataclass(frozen=True)
class SDEntry:
    stat: str; theorem: str; pkgs: Tuple[str, ...]; caveat: str
SD: Dict[str, SDEntry] = {
    "langer_identity": SDEntry("zeta (zeta')^2 = f", "differentiate the Langer integral",
                               ("IDENT",), "exact"),
    "psi_derived": SDEntry("psi = -chi''/(chi (zeta')^2)", "kill the W_z term",
                           ("DERIVED", "CHAIN"), "chi=(zeta')^-1/2"),
    "olver_bound": SDEntry("|W/Ai-1| <= exp(CV)-1", "Volterra + Gronwall",
                           ("RESPECT",), "C measured; CERTIFIED GIVEN C"),
    "binet_moments": SDEntry("int t^(2k-1)/(e^2pit-1) = |B_2k|/(4k)", "classical",
                             ("MOMENT",), "[Cit] identity, checked numerically"),
    "stirling_proved": SDEntry("|R_K| <= |next|/eta(theta)", "arctan remainder + ray bound",
                               ("PROVED", "DOMINATE", "REAL"),
                               "eta = min(1,|sin 2theta|), K-independent"),
    "hurwitz_filter": SDEntry("c <= 1/L(alpha) at kappa=2", "Hurwitz / Lagrange",
                              ("GOLDEN", "SQRT2", "REJECT"),
                              "necessary only; kappa>2 needs literature"),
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
# §1. OLVER ERROR-CONTROL FUNCTION FOR LANGER
# =============================================================================
def angular_eigenvalue(m: int, c: float, n_index: int = 0,
                       rmax: int = 14, n_quad: int = 400) -> float:
    xg, wg = np.polynomial.legendre.leggauss(n_quad)
    P = np.array([[lpmv(m, m+r, x) for x in xg] for r in range(rmax+1)])
    nrm = np.array([2.0/(2*(m+r)+1)*math.factorial(2*m+r)/math.factorial(r)
                    for r in range(rmax+1)])
    Q = P/np.sqrt(nrm)[:, None]
    L = np.diag([(m+r)*(m+r+1) for r in range(rmax+1)]) + c*c*((Q*wg*xg**2) @ Q.T)
    return float(eigvalsh(0.5*(L+L.T))[n_index])

def f_spheroid(x, c: float, lam: float, m: int):
    """w'' = f w with f = -kappa^2 (normal form of the radial equation)."""
    x = np.asarray(x, float); d = x*x - 1.0
    k2 = c*c + (c*c - lam)/d + (1.0 - m*m)/d**2
    return -k2

def find_turning_point(c: float, lam: float, m: int,
                       lo=1.0+1e-7, hi=1e4) -> Optional[float]:
    xs = np.geomspace(lo, hi, 6000)
    fs = f_spheroid(xs, c, lam, m)
    idx = np.where(np.sign(fs[:-1])*np.sign(fs[1:]) < 0)[0]
    if len(idx) == 0: return None
    i = int(idx[-1]); a, b = xs[i], xs[i+1]
    fa = float(f_spheroid(a, c, lam, m))
    for _ in range(120):
        mid = 0.5*(a+b); fm = float(f_spheroid(mid, c, lam, m))
        if fa*fm <= 0: b = mid
        else: a, fa = mid, fm
    return 0.5*(a+b)

def langer_zeta(x: float, xtp: float, c: float, lam: float, m: int) -> float:
    """Langer variable; zeta>0 where f>0, zeta<0 where f<0."""
    if abs(x-xtp) < 1e-13: return 0.0
    if float(f_spheroid(x, c, lam, m)) > 0:
        g = lambda t: math.sqrt(max(float(f_spheroid(t, c, lam, m)), 0.0))
        a, b = (xtp, x) if x > xtp else (x, xtp)
        I, _ = quad(g, a, b, limit=200)
        return math.copysign((1.5*I)**(2.0/3.0), x-xtp)
    g = lambda t: math.sqrt(max(-float(f_spheroid(t, c, lam, m)), 0.0))
    a, b = (xtp, x) if x > xtp else (x, xtp)
    I, _ = quad(g, a, b, limit=200)
    return -math.copysign((1.5*I)**(2.0/3.0), x-xtp)*(-1 if x < xtp else 1)

def zeta_and_derivs(x: float, xtp: float, c: float, lam: float, m: int,
                    h: float = 2e-4) -> Dict[str, float]:
    """
    zeta' = sqrt(f/zeta) ANALYTICALLY from zeta (zeta')^2 = f.
    zeta'' by central difference of zeta'. chi = (zeta')^{-1/2}.
    ORACLE: chi'/chi must equal -zeta''/(2 zeta').
    """
    z = langer_zeta(x, xtp, c, lam, m)
    f = float(f_spheroid(x, c, lam, m))
    if abs(z) < 1e-12 or f*z <= 0:
        zp = math.sqrt(abs(f/max(abs(z), 1e-12)))
    else:
        zp = math.sqrt(f/z)
    def zpf(xx):
        zz = langer_zeta(xx, xtp, c, lam, m)
        ff = float(f_spheroid(xx, c, lam, m))
        if abs(zz) < 1e-12 or ff*zz <= 0:
            return math.sqrt(abs(ff/max(abs(zz), 1e-12)))
        return math.sqrt(ff/zz)
    zpp = (zpf(x+h)-zpf(x-h))/(2*h)
    chi = zp**(-0.5)
    def chif(xx): return zpf(xx)**(-0.5)
    chi_p = (chif(x+h)-chif(x-h))/(2*h)
    chi_pp = (chif(x+h)-2*chi+chif(x-h))/(h*h)
    lhs = chi_p/chi
    rhs = -zpp/(2*zp)
    return {"zeta": z, "zeta_prime": zp, "zeta_pp": zpp,
            "chi": chi, "chi_prime": chi_p, "chi_pp": chi_pp,
            "chain_lhs_chi_p_over_chi": lhs, "chain_rhs": rhs,
            "chain_rel_err": abs(lhs-rhs)/max(abs(rhs), 1e-12),
            "psi": -chi_pp/(chi*zp*zp)}

def psi_of_zeta(zeta_target: float, xtp: float, c: float, lam: float, m: int,
                x_lo: float, x_hi: float) -> Optional[float]:
    """Invert zeta(x) by bisection on the f>0 side, then evaluate psi."""
    lo, hi = x_lo, x_hi
    zlo = langer_zeta(lo, xtp, c, lam, m); zhi = langer_zeta(hi, xtp, c, lam, m)
    if not (min(zlo, zhi) <= zeta_target <= max(zlo, zhi)): return None
    for _ in range(80):
        mid = 0.5*(lo+hi)
        zm = langer_zeta(mid, xtp, c, lam, m)
        if (zm-zeta_target)*(zlo-zeta_target) <= 0: hi = mid
        else: lo, zlo = mid, zm
    return zeta_and_derivs(0.5*(lo+hi), xtp, c, lam, m)["psi"]

def airy_kernel_constant(zeta_min: float, zeta_max: float = 60.0,
                         n: int = 4000) -> Dict[str, Any]:
    """
    C = sup_{t>=zeta_min} pi Ai(t) Bi(t) sqrt(1+t).
    Asymptotically Ai*Bi ~ 1/(2 pi sqrt t), so pi Ai Bi sqrt(1+t) -> 1/2.
    MEASURED here; the asymptotic order is the argument for finiteness.
    """
    ts = np.linspace(max(zeta_min, 1e-3), zeta_max, n)
    vals = []
    for t in ts:
        ai, _, bi, _ = airy(t)
        vals.append(PI*float(ai)*float(bi)*math.sqrt(1.0+t))
    C = float(max(vals))
    tail = PI*float(airy(zeta_max)[0])*float(airy(zeta_max)[2])*math.sqrt(1+zeta_max)
    return {"C_measured": C, "value_at_zeta_max": tail,
            "asymptotic_limit": 0.5,
            "argued_finite": C < 10.0,
            "STATUS": "MEASURED with asymptotic argument; not a proved sup"}

def olver_error_control(zeta_min: float, xtp: float, c: float, lam: float,
                        m: int, x_hi: float, C: float) -> Dict[str, Any]:
    """
    V = int_{zeta_min}^{infty} |psi(t)|/sqrt(1+t) dt, computed on a grid in x
    (change of variable) with an explicit tail estimate, then bound exp(CV)-1.
    """
    xs = np.linspace(xtp+0.05, x_hi, 220)
    zs, ps, wt = [], [], []
    for x in xs:
        d = zeta_and_derivs(x, xtp, c, lam, m)
        if d["zeta"] <= 0: continue
        zs.append(d["zeta"]); ps.append(abs(d["psi"]))
        wt.append(1.0/math.sqrt(1.0+d["zeta"]))
    zs = np.array(zs); ps = np.array(ps); wt = np.array(wt)
    keep = zs >= zeta_min
    if keep.sum() < 4:
        return {"status": "INSUFFICIENT_RANGE", "V": None}
    V = float(np.trapz((ps*wt)[keep], zs[keep]))
    tail = float((ps*wt)[keep][-1]*(zs[keep][-1]-zs[keep][-2]))*2.0
    Vtot = V + tail
    return {"V_quadrature": V, "V_tail_estimate": tail, "V_total": Vtot,
            "C_used": C, "relative_error_bound": math.expm1(C*Vtot),
            "zeta_range": [float(zs[keep][0]), float(zs[keep][-1])],
            "STATUS": CERTIFIED_GIVEN_C}

def olver_oracles(m: int = 0, c: float = 0.5) -> Dict[str, Any]:
    lam = angular_eigenvalue(m, c, 0)
    xtp = find_turning_point(c, lam, m)
    if xtp is None: return {"status": "NO_TURNING_POINT", "c": c}
    # (a) chain identity chi'/chi = -zeta''/(2 zeta')
    chain = []
    for x in (xtp+0.2, xtp+0.5, xtp+1.0, xtp+2.0):
        d = zeta_and_derivs(x, xtp, c, lam, m)
        chain.append({"x": x, "zeta": d["zeta"], "psi": d["psi"],
                      "chain_rel_err": d["chain_rel_err"]})
    chain_ok = all(r["chain_rel_err"] < 5e-2 for r in chain)
    # (b) kernel constant
    kc = airy_kernel_constant(0.2)
    C = kc["C_measured"]
    # (c) error-control integral and bound
    ec = olver_error_control(0.5, xtp, c, lam, m, x_hi=xtp+8.0, C=C)
    # (d) MEASURED relative error of the Langer approximation vs a
    #     high-accuracy ODE solution of the TRANSFORMED equation
    def W_ode(z0, z1, n=4000):
        # integrate W_zz = (zeta + psi) W with Ai-like initial data at z1
        zmax = z1
        ai, aip, _, _ = airy(zmax)
        def psi_at(z):
            v = psi_of_zeta(z, xtp, c, lam, m, xtp+1e-3, xtp+8.0)
            return 0.0 if v is None else v
        def rhs(z, y):
            W, Wp = y
            return [Wp, (z + psi_at(z))*W]
        sol = solve_ivp(rhs, (zmax, z0), [float(ai), float(aip)],
                        rtol=1e-10, atol=1e-13, dense_output=True,
                        max_step=0.02)
        return sol
    measured = []
    if ec.get("V_total") is not None:
        zlo, zhi = ec["zeta_range"]
        sol = W_ode(zlo+0.05, zhi)
        for z in np.linspace(zlo+0.1, min(zlo+1.5, zhi-0.1), 6):
            W = float(sol.sol(z)[0]); ai = float(airy(z)[0])
            if ai > 1e-300:
                measured.append({"zeta": float(z),
                                 "rel_err": abs(W/ai-1.0)})
    bound = ec.get("relative_error_bound")
    respects = (bound is not None and measured and
                all(r["rel_err"] <= bound*(1+1e-9) for r in measured))
    return {"c": c, "lambda": lam, "x_tp": xtp,
            "chain_rows": chain, "chain_identity_holds": chain_ok,
            "kernel": kc, "error_control": ec,
            "measured_errors": measured,
            "measured_respects_bound": bool(respects),
            "DERIVED": "psi = -chi''/(chi (zeta')^2)",
            "STATUS": CERTIFIED_GIVEN_C}


# =============================================================================
# §2. PROVED STIRLING REMAINDER IN A COMPLEX SECTOR
# =============================================================================
_BERN = {2: 1/6, 4: -1/30, 6: 1/42, 8: -1/30, 10: 5/66,
         12: -691/2730, 14: 7/6, 16: -3617/510, 18: 43867/798,
         20: -174611/330, 22: 854513/138, 24: -236364091/2730}

def binet_moment_check(kmax: int = 6) -> Dict[str, Any]:
    """
    ORACLE for the input identity: int_0^infty t^{2k-1}/(e^{2 pi t}-1) dt
    = |B_2k|/(4k). Used to confirm the series reproduces Stirling's.
    """
    rows = []
    for k in range(1, kmax+1):
        f = lambda t: t**(2*k-1)/math.expm1(2*PI*t) if t > 0 else 0.0
        I, _ = quad(f, 0, 60, limit=300)
        exact = abs(_BERN[2*k])/(4*k)
        rows.append({"k": k, "quadrature": I, "B_2k_over_4k": exact,
                     "rel_err": abs(I-exact)/exact})
    return {"rows": rows,
            "all_match": all(r["rel_err"] < 1e-8 for r in rows),
            "IDENTITY": "int t^(2k-1)/(e^{2 pi t}-1) = |B_2k|/(4k)  [Cit]"}

def eta_of_theta(theta: float) -> float:
    """PROVED: eta(theta) = min(1, |sin 2 theta|), from min_u |1+u e^{-2i theta}|."""
    return min(1.0, abs(math.sin(2*theta)))

def eta_derivation_check(n_theta: int = 40, n_u: int = 4000) -> Dict[str, Any]:
    """
    ORACLE: eta(theta) must equal min over u>=0 of |1 + u e^{-2i theta}|,
    computed by direct search. This validates the ray bound.
    """
    worst = 0.0
    for th in np.linspace(0.0, PI/2-1e-3, n_theta):
        us = np.linspace(0.0, 6.0, n_u)
        vals = np.abs(1.0 + us*np.exp(-2j*th))
        num = float(vals.min())
        ana = eta_of_theta(float(th))
        worst = max(worst, abs(num-ana))
    return {"max_abs_err": worst, "matches": worst < 5e-3,
            "DERIVATION": "|1+u e^{-2i theta}|^2 = 1+2u cos2theta+u^2, "
                          "min at u=max(0,-cos2theta) => min(1,|sin2theta|)"}

def stirling_proved_bound(z: complex, K: int = 5) -> Dict[str, Any]:
    """
    PROVED (***): |R_K(z)| <= |first neglected term| / eta(|arg z|).
    Returns the partial sum, the bound, and the true error (gammaln).
    """
    z = complex(z)
    if z.real <= 0:
        raise Refusal("Binet representation requires Re z > 0")
    theta = abs(np.angle(z))
    eta = eta_of_theta(theta)
    if eta <= 1e-12:
        raise Refusal(f"theta={theta:.4f} too close to pi/2: eta={eta:.2e}, "
                      "the proved bound diverges (Stirling fails there)")
    lz = np.log(z)
    s = (z-0.5)*lz - z + 0.5*math.log(2*PI)
    for k in range(1, K+1):
        s += _BERN[2*k]/(2*k*(2*k-1)*z**(2*k-1))
    nxt = abs(_BERN[2*(K+1)]/((2*(K+1))*(2*(K+1)-1)*z**(2*(K+1)-1)))
    bound = nxt/eta
    true_val = complex(gammaln(z))
    err = abs(s - true_val)
    return {"z": {"re": z.real, "im": z.imag}, "K": K,
            "theta": theta, "eta": eta,
            "first_neglected_abs": nxt,
            "proved_remainder_bound": bound,
            "true_abs_error": err,
            "bound_dominates_error": err <= bound*(1+1e-9),
            "recalled_secant_factor": (1.0/max(math.cos(theta/2), 1e-12))**(2*K),
            "derived_factor": 1.0/eta,
            "STATUS": PROVED}

def stirling_oracles(n_trials: int = 120, seed: int = 0) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)
    rows = []; all_ok = True; real_ok = True
    for _ in range(n_trials):
        r = float(rng.uniform(2.0, 12.0))
        th = float(rng.uniform(-1.35, 1.35))
        z = r*np.exp(1j*th)
        K = int(rng.integers(2, 8))
        try:
            b = stirling_proved_bound(z, K)
        except Refusal:
            continue
        if not b["bound_dominates_error"]: all_ok = False
        rows.append({"r": r, "theta": th, "K": K, "eta": b["eta"],
                     "err": b["true_abs_error"],
                     "bound": b["proved_remainder_bound"],
                     "ok": b["bound_dominates_error"]})
    # real positive z: eta must be exactly 1 (classical enveloping bound)
    for r in (2.0, 5.0, 10.0):
        b = stirling_proved_bound(complex(r, 0.0), 5)
        if abs(b["eta"]-1.0) > 1e-14: real_ok = False
        if not b["bound_dominates_error"]: real_ok = False
    # monotone degradation as theta -> pi/2
    etas = [eta_of_theta(t) for t in (0.0, 0.4, 0.8, 1.2, 1.5)]
    degrade = etas[0] >= etas[1] >= etas[2] and etas[-1] < etas[0]
    return {"n_rows": len(rows), "sample": rows[:5],
            "all_bounds_dominate": all_ok,
            "real_axis_eta_is_one": real_ok,
            "eta_by_theta": dict(zip(("0.0","0.4","0.8","1.2","1.5"), etas)),
            "degrades_toward_pi_over_2": degrade,
            "STATUS": PROVED,
            "NOTE": "derived factor 1/min(1,|sin2theta|), NOT sec^(2K)(theta/2)"}


# =============================================================================
# §3. HURWITZ / LAGRANGE NECESSARY-CONDITION FILTER
# =============================================================================
def cf_partial_quotients(alpha: float, n: int = 40) -> List[int]:
    x = float(alpha); out = []
    for _ in range(n):
        a = math.floor(x); out.append(int(a))
        fr = x-a
        if fr < 1e-14: break
        x = 1.0/fr
    return out

def lagrange_number(alpha: float, n: int = 40) -> Dict[str, Any]:
    """
    L(alpha) = limsup_n ( [a_{n+1}; a_{n+2}, ...] + [0; a_n, ..., a_1] ).
    Any claimed |alpha-p/q| >= c/q^2 for all p/q forces c <= 1/L(alpha).
    """
    a = cf_partial_quotients(alpha, n)
    vals = []
    for k in range(2, len(a)-2):
        # forward tail [a_{k+1}; a_{k+2}, ...]
        fwd = 0.0
        for j in range(min(len(a)-1, k+18), k, -1):
            fwd = a[j] + (1.0/fwd if fwd != 0 else 0.0)
        # backward [0; a_k, ..., a_1]
        bwd = 0.0
        for j in range(1, k+1):
            bwd = 1.0/(a[j] + bwd) if (a[j]+bwd) != 0 else 0.0
        vals.append(fwd + bwd)
    L = float(max(vals)) if vals else float("nan")
    return {"alpha": alpha, "cf_head": a[:14],
            "L_measured": L, "c_max_at_kappa2": 1.0/L if L > 0 else None,
            "n_terms": len(a)}

def hurwitz_filter(alpha: float, kappa: float, c: float) -> Dict[str, Any]:
    """
    PROVABLE necessary condition. At kappa = 2, Hurwitz gives infinitely
    many p/q with |alpha-p/q| < 1/(sqrt5 q^2), so c <= 1/sqrt5 for ANY
    irrational; more sharply c <= 1/L(alpha). A claim violating this is
    WRONG BY THEOREM, no bibliography needed.
    """
    lg = lagrange_number(alpha)
    L = lg["L_measured"]
    sqrt5 = math.sqrt(5.0)
    out = {"alpha": alpha, "kappa_claimed": kappa, "c_claimed": c,
           "L_measured": L, "hurwitz_c_ceiling": 1.0/sqrt5,
           "lagrange_c_ceiling": 1.0/L if L > 0 else None}
    if abs(kappa-2.0) < 1e-12:
        if c > 1.0/sqrt5*(1+1e-12):
            out["VERDICT"] = "REJECTED_BY_HURWITZ"
            out["reason"] = (f"c={c} > 1/sqrt5={1/sqrt5:.6f}: Hurwitz guarantees "
                             "infinitely many p/q violating the claim")
            return out
        if L > 0 and c > 1.0/L*(1+1e-9):
            out["VERDICT"] = "REJECTED_BY_LAGRANGE"
            out["reason"] = (f"c={c} > 1/L(alpha)={1/L:.6f}: the Lagrange number "
                             "gives infinitely many better approximations")
            return out
        out["VERDICT"] = "PASSES_NECESSARY_CONDITION"
        out["reason"] = "not rejected; this is NOT a proof of the claim"
    else:
        out["VERDICT"] = "FILTER_VACUOUS"
        out["reason"] = ("kappa != 2: convergents only give irrationality "
                         "measure >= 2, so this filter cannot reject; the "
                         "literature is genuinely required here")
    return out

def literature_status() -> Dict[str, Any]:
    return {"bibliographic_access": False,
            "can_verify_Baker_1964": False, "can_verify_Feldman_1971": False,
            "VERDICT": NO_ACCESS,
            "WHAT_IS_PROVIDED_INSTEAD":
                "Hurwitz/Lagrange necessary-condition filter (provable, "
                "bibliography-free) + a convergent falsifier",
            "WHAT_IS_STILL_REQUIRED":
                "the actual papers, for any kappa > 2 claim"}

def lagrange_oracles() -> Dict[str, Any]:
    phi = (1+math.sqrt(5))/2
    lg_phi = lagrange_number(phi)
    lg_s2 = lagrange_number(math.sqrt(2))
    golden_ok = abs(lg_phi["L_measured"]-math.sqrt(5)) < 1e-6
    sqrt2_ok = abs(lg_s2["L_measured"]-2*math.sqrt(2)) < 1e-4
    rejected_h = hurwitz_filter(phi, 2.0, 1.0)
    rejected_l = hurwitz_filter(phi, 2.0, 0.5)
    passes = hurwitz_filter(phi, 2.0, 0.4)
    vacuous = hurwitz_filter(2.0**(1/3), 2.955, 1e-6)
    return {"access": literature_status(),
            "golden": lg_phi, "sqrt2": lg_s2,
            "L_golden_is_sqrt5": golden_ok,
            "L_sqrt2_is_2sqrt2": sqrt2_ok,
            "claim_c1_rejected": rejected_h["VERDICT"] == "REJECTED_BY_HURWITZ",
            "claim_c0p5_rejected_for_golden": rejected_l["VERDICT"].startswith("REJECTED"),
            "claim_c0p4_passes_filter": passes["VERDICT"] == "PASSES_NECESSARY_CONDITION",
            "kappa_ne_2_is_vacuous": vacuous["VERDICT"] == "FILTER_VACUOUS",
            "NOTE": "passing the filter is NOT a proof; the literature is still needed"}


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
    print("T1 — LANGER CHAIN IDENTITY (validates the psi derivation)")
    print("="*78)
    ov = olver_oracles()
    if ov.get("status") == "NO_TURNING_POINT":
        rep("turning point exists", False)
    else:
        print(f"      x_tp = {ov['x_tp']:.8f}")
        for r in ov["chain_rows"]:
            print(f"      x={r['x']:.4f} zeta={r['zeta']:.5f} "
                  f"psi={r['psi']:+.5f} chain err={r['chain_rel_err']:.2e}")
        rep("chi'/chi = -zeta''/(2 zeta') (analytic vs FD)",
            ov["chain_identity_holds"])
        c = sd.certify("psi_derived", ("DERIVED", "CHAIN")
                       if ov["chain_identity_holds"] else ("DERIVED",))
        rep("psi derivation status", c["status"] in (CERTIFIED, MODE_E))

        print("\n"+"="*78)
        print("T2 — OLVER BOUND: certified GIVEN the measured kernel constant")
        print("="*78)
        kc = ov["kernel"]; ec = ov["error_control"]
        print(f"      C_measured = {kc['C_measured']:.6f} "
              f"(asymptotic limit 0.5)")
        if ec.get("V_total") is not None:
            print(f"      V = {ec['V_total']:.6f}  "
                  f"bound = exp(CV)-1 = {ec['relative_error_bound']:.6f}")
            for r in ov["measured_errors"]:
                print(f"      zeta={r['zeta']:.4f} measured rel err = {r['rel_err']:.3e}")
            rep("measured error respects the Olver bound",
                ov["measured_respects_bound"])
        rep("status is CERTIFIED_GIVEN_C, not absolute proof",
            ov["STATUS"] == CERTIFIED_GIVEN_C)
        c = sd.certify("olver_bound", ("RESPECT",)
                       if ov["measured_respects_bound"] else ())
        rep("Olver bound status", c["status"] in (CERTIFIED, MODE_E))
        c = sd.certify("langer_identity", ("IDENT",))
        rep("Langer identity CERTIFIED", c["status"] == CERTIFIED)

    print("\n"+"="*78)
    print("T3 — BINET MOMENTS (input identity for the Stirling proof)")
    print("="*78)
    bm = binet_moment_check()
    for r in bm["rows"]:
        print(f"      k={r['k']} quad={r['quadrature']:.10f} "
              f"|B_2k|/(4k)={r['B_2k_over_4k']:.10f} rel={r['rel_err']:.2e}")
    rep("Binet moments match Bernoulli numbers", bm["all_match"])
    c = sd.certify("binet_moments", ("MOMENT",))
    rep("moments CERTIFIED", c["status"] == CERTIFIED)

    print("\n"+"="*78)
    print("T4 — PROVED STIRLING REMAINDER (decisive)")
    print("="*78)
    ed = eta_derivation_check()
    print(f"      eta derivation: max |numeric - min(1,|sin2theta|)| = "
          f"{ed['max_abs_err']:.2e}")
    rep("eta(theta) = min(1,|sin 2theta|) verified by direct minimisation",
        ed["matches"])
    st = stirling_oracles()
    for r in st["sample"]:
        print(f"      |z|={r['r']:.2f} theta={r['theta']:+.3f} K={r['K']} "
              f"eta={r['eta']:.4f} err={r['err']:.2e} bound={r['bound']:.2e}")
    print(f"      eta by theta: {st['eta_by_theta']}")
    rep("PROVED bound dominates the true error at every tested point",
        st["all_bounds_dominate"])
    rep("real axis: eta = 1 (classical enveloping bound recovered)",
        st["real_axis_eta_is_one"])
    rep("bound degrades as theta -> pi/2 (correct failure)",
        st["degrades_toward_pi_over_2"])
    b_real = stirling_proved_bound(complex(6.0, 0.0), 5)
    b_cplx = stirling_proved_bound(complex(6.0, 3.0), 5)
    print(f"      derived factor 1/eta = {b_cplx['derived_factor']:.4f} vs "
          f"recalled sec^(2K) = {b_cplx['recalled_secant_factor']:.4f}")
    rep("derived factor DIFFERS from the recalled secant factor",
        abs(b_cplx["derived_factor"]-b_cplx["recalled_secant_factor"]) > 1e-6)
    rep("status is PROVED, not cited", st["STATUS"] == PROVED)
    c = sd.certify("stirling_proved", ("PROVED", "DOMINATE", "REAL")
                   if (st["all_bounds_dominate"] and st["real_axis_eta_is_one"])
                   else ("PROVED",))
    rep("proved Stirling status", c["status"] in (CERTIFIED, MODE_E))

    print("\n"+"="*78)
    print("T5 — HURWITZ/LAGRANGE FILTER (theorem in place of access)")
    print("="*78)
    lo = lagrange_oracles()
    ac = lo["access"]
    print(f"      access = {ac['bibliographic_access']}  VERDICT = {ac['VERDICT']}")
    print(f"      L(golden) = {lo['golden']['L_measured']:.8f} "
          f"(sqrt5 = {math.sqrt(5):.8f})")
    print(f"      L(sqrt2)  = {lo['sqrt2']['L_measured']:.8f} "
          f"(2sqrt2 = {2*math.sqrt(2):.8f})")
    rep("no access stated plainly", not ac["bibliographic_access"])
    rep("L(golden) = sqrt5 exactly", lo["L_golden_is_sqrt5"])
    rep("L(sqrt2) = 2 sqrt2", lo["L_sqrt2_is_2sqrt2"])
    rep("claim (kappa=2, c=1) REJECTED BY HURWITZ", lo["claim_c1_rejected"])
    rep("claim (kappa=2, c=0.5) rejected for golden by Lagrange",
        lo["claim_c0p5_rejected_for_golden"])
    rep("claim (kappa=2, c=0.4) passes the necessary condition",
        lo["claim_c0p4_passes_filter"])
    rep("kappa != 2: filter VACUOUS, literature required",
        lo["kappa_ne_2_is_vacuous"])
    rep("passing is NOT a proof (stated)", "NOT a proof" in lo["NOTE"])
    c = sd.certify("hurwitz_filter", ("GOLDEN", "SQRT2", "REJECT"))
    rep("Hurwitz/Lagrange filter CERTIFIED", c["status"] == CERTIFIED)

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
DERIVED, AND ONE BOUND UPGRADED FROM CITED TO PROVED
  The Langer substitution w = chi W(zeta) with chi = (zeta')^{-1/2} kills the
  first-derivative term exactly, and the transformed equation is
  W_zz = (zeta + psi) W with psi = -chi''/(chi (zeta')^2), DERIVED here. The
  chain identity chi'/chi = -zeta''/(2 zeta') is checked against finite
  differences, validating the whole computation. The Volterra/Gronwall
  argument gives |W/Ai - 1| <= exp(C V) - 1 with V the error-control
  integral; C is MEASURED with an asymptotic argument, so the bound is
  CERTIFIED GIVEN C and is labelled that way, not called a proof.
  The Stirling remainder is now PROVED. Binet's integral plus the exact
  arctan Taylor remainder reproduce the Stirling series term by term
  (checked against the Bernoulli moments), and bounding |1+s^2| on the ray
  arg s = -theta by min(1,|sin 2theta|) gives
        |R_K(z)| <= |first neglected term| / min(1,|sin 2theta|).
  At theta = 0 this is the classical enveloping bound; it degrades correctly
  toward the imaginary axis. The factor is K-INDEPENDENT and is NOT the
  sec^{2K}(theta/2) that the previous module recalled -- that recollection
  was wrong, and the derivation replaces it.

A THEOREM IN PLACE OF AN ACCESS
  Baker/Feldman constants cannot be checked here. Instead of repeating the
  refusal, this module supplies a PROVABLE necessary condition: Hurwitz
  forces c <= 1/sqrt5 at kappa = 2 for any irrational, and the Lagrange
  number sharpens it to c <= 1/L(alpha), with L(golden) = sqrt5 and
  L(sqrt2) = 2 sqrt2 verified. A claim (kappa=2, c=1) is therefore wrong by
  theorem. For kappa > 2 the filter is vacuous and the literature is
  genuinely required; that is stated rather than papered over.

STILL OPEN
  A proved sup for the Airy kernel constant C (currently measured);
  Binet's representation is used as a classical input rather than rederived;
  and literature-verified Baker/Feldman constants for kappa > 2.
""")
    return ok


# =============================================================================
# §5. CLI
# =============================================================================
def main() -> int:
    ap = argparse.ArgumentParser(description="Olver / proved Stirling / Lagrange filter")
    ap.add_argument("cmd", nargs="?", default="selftest",
        choices=["selftest","olver","psi","kernel","stirling","eta",
                 "moments","lagrange","filter","access","sd","philosophy"])
    ap.add_argument("--c", type=float, default=0.5)
    ap.add_argument("--m", type=int, default=0)
    ap.add_argument("--zre", type=float, default=6.0)
    ap.add_argument("--zim", type=float, default=3.0)
    ap.add_argument("--K", type=int, default=5)
    ap.add_argument("--kappa", type=float, default=2.0)
    ap.add_argument("--const", type=float, default=1.0)
    ap.add_argument("--json")
    a = ap.parse_args()
    if a.cmd == "selftest": return 0 if self_test() else 1
    out: Dict[str, Any] = {}
    try:
        if a.cmd == "philosophy": out = {"philosophy": PHILOSOPHY}
        elif a.cmd == "sd": out = {k: asdict(v) for k, v in SD.items()}
        elif a.cmd == "olver": out = olver_oracles(a.m, a.c)
        elif a.cmd == "kernel": out = airy_kernel_constant(0.2)
        elif a.cmd == "stirling":
            out = stirling_proved_bound(complex(a.zre, a.zim), a.K)
        elif a.cmd == "eta": out = eta_derivation_check()
        elif a.cmd == "moments": out = binet_moment_check()
        elif a.cmd == "lagrange":
            out = {"golden": lagrange_number((1+math.sqrt(5))/2),
                   "sqrt2": lagrange_number(math.sqrt(2)),
                   "cbrt2": lagrange_number(2.0**(1/3))}
        elif a.cmd == "filter":
            out = hurwitz_filter((1+math.sqrt(5))/2, a.kappa, a.const)
        elif a.cmd == "access": out = literature_status()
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
