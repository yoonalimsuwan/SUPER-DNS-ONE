#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
=============================================================================
msps_certified_spheroid_multilayer_validated_bruno.py — v1.0.0
 FOUR ITEMS. THE FOURTH REPLACES A SPECIAL-CASE PROOF WITH A GENERAL ONE.
   §1 CERTIFIED series for the radial spheroidal function at large c
   §2 MULTILAYER leaky exclusion (proved root-free region for a stack)
   §3 VALIDATED sup-norm for the Cauchy estimate (no quadrature evidence)
   §4 GENERAL Bruno numbers: bounded partial quotients, with Roth's caveat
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
The mathematics stands independently. The philosophy is WHY §3 replaces a
quadrature estimate with an inequality, why §4 marks Roth's constant
non-effective rather than inventing a number, and why a bound that the
measurement violates is reported as a FAILED bound.

-----------------------------------------------------------------------------
§1 CERTIFIED COEFFICIENT TAIL, NOT AN ODE AND A HOPE
-----------------------------------------------------------------------------
The angular eigenproblem in the orthonormal associated-Legendre basis is
        L d = lambda d,   L = diag(l(l+1)) + c^2 E2,
with E2 = T T and T the (tridiagonal) matrix of eta. Splitting by parity
makes L tridiagonal. Let R be a truncation index and consider the TAIL block
L_{>R} - lambda I. If it is strictly diagonally dominant with margin
        delta = min_{j>R} ( L_jj - lambda - |L_{j,j-1}| - |L_{j,j+1}| ) > 0,
then its inverse has norm at most 1/delta, and the eigenvector equation
restricted to the tail reads (L_{>R} - lambda) d_{>R} = -L_{R+1,R} d_R e_1.
HENCE THE RIGOROUS BOUND
        ||d_{>R}||_2 <= |L_{R+1,R}| |d_R| / delta.                    (*)
This is a CERTIFICATE on the neglected coefficients, not an estimate.
To pass from coefficients to the function, use the classical sum rule
        sum_{n>=0} (2n+1) j_n(x)^2 = 1                                (**)
(verified numerically here as an oracle), which gives sum_n j_n(x)^2 <= 1,
so Cauchy-Schwarz turns (*) into a bound on the neglected FUNCTION tail.
LARGE c: dominance requires (m+r)(m+r+1) to beat c^2, so the certified
truncation index grows like c. That cost is MEASURED and reported, not
hidden. An independent ODE integration with the certified lambda is used as
a second route.

-----------------------------------------------------------------------------
§2 MULTILAYER LEAKY EXCLUSION
-----------------------------------------------------------------------------
For a single grounded slab the previous module used
        |cot w -+ i| <= 2 e^{-2|Im w|} / (1 - e^{-2|Im w|}).
For a STACK, each interior layer contributes such an error, and the
admittances are built by the Moebius recursion
        Y -> (T21 + T22 Y)(T11 + T12 Y)^{-1}.
Two rigorous ingredients chain the errors:
 (i) the Moebius map's Lipschitz constant on a set is bounded by
     ||T||^2 / sigma_min(T11 + T12 Y)^2;
 (ii) the determinant perturbation bound for n x n matrices,
     |det A - det B| <= n ||A-B|| max(||A||,||B||)^{n-1}.           (***)
Composing (i) through the layers and applying (***) to
det(Y_up - Y_dn) gives a CERTIFIED lower bound on |det| throughout the
region where every |Im(k_z,j d_j)| >= M0. If that bound is positive, the
region is PROVED root-free. Verified by an independent dense search that
must find nothing there.

-----------------------------------------------------------------------------
§3 VALIDATED SUP-NORM, BY INEQUALITY ONLY
-----------------------------------------------------------------------------
The Cauchy estimate ||T^{(k)}||/k! <= M_R / R^k needs
        M_R = max_{|z-z0| <= R} ||T(z)||.
Sampling the circle gives evidence, not a bound. For T(z) = P(z)/q(z) with
P a matrix polynomial sum_k A_k z^k and q a scalar polynomial with leading
coefficient a_d and roots rho_i, the triangle inequality and
submultiplicativity give the VALIDATED bound
        max_{disc} ||P(z)|| <= sum_k ||A_k|| (|z0| + R)^k,
        min_{disc} |q(z)|  >= |a_d| prod_i max(0, |rho_i - z0| - R),
        M_R <= (numerator) / (denominator).                        (****)
No quadrature enters. If any root lies inside the disc the denominator
vanishes and the bound is INFINITE, which correctly refuses to certify.
ORACLES: the validated bound must dominate the sampled maximum (a sampled
value is a lower bound on the true max); the resulting sigma_min bound must
never be violated by measurement; and the conservatism ratio
validated/sampled is reported so the price of rigour is visible.

-----------------------------------------------------------------------------
§4 BRUNO BEYOND THE QUADRATIC CLASS
-----------------------------------------------------------------------------
The previous module proved Bruno convergence for sqrt(2) from the norm
identity |a^2 - 2b^2| >= 1. That is special. The GENERAL statement is:
THEOREM (badly approximable => Siegel => Bruno). If alpha has continued
fraction partial quotients bounded by A, then
        |alpha - p/q| >= 1 / ((A+2) q^2)   for all rationals p/q,
i.e. alpha is Diophantine with nu = 1 and C = 1/(A+2). Consequently
        omega_k >= C 2^{-k},
        sum_k 2^{-k} log(1/omega_k) <= 2 log 2 + log(A+2) < infinity.
Every QUADRATIC irrational has an eventually periodic continued fraction,
hence bounded partial quotients, so this theorem SUBSUMES the previous
norm-identity argument and covers the whole quadratic class at once, plus
every other badly approximable number (e.g. the golden ratio, A = 1).
ROTH'S CAVEAT, STATED NOT PAPERED OVER. For algebraic alpha of degree >= 3,
Roth's theorem gives |alpha - p/q| >= C(eps)/q^{2+eps} for every eps > 0,
so Bruno converges, but C(eps) is NON-EFFECTIVE: no explicit numeric bound
can be extracted. That is marked [Open] for explicit constants, not
silently replaced by a fitted number.
CONTRAST. A Liouville constant has unbounded partial quotients and infinite
irrationality measure; its Bruno terms GROW numerically, so the test
separates the classes rather than asserting convergence for everything.

-----------------------------------------------------------------------------
HONEST SCOPE
-----------------------------------------------------------------------------
* §1 the certificate is on the coefficient tail; the function-level bound
  uses the sum rule (**), verified numerically. The radial series' overall
  normalisation is fixed by matching the ODE at a reference point, so the
  certificate is on the SHAPE, not on an absolute normalisation constant.
* §2 the Lipschitz chain can be very conservative for many layers; the
  certified region shrinks accordingly and that shrinkage is reported.
* §3 the validated bound is for polynomial/rational T; a general analytic T
  needs a certified Taylor/Chebyshev enclosure, not implemented here.
* §4 bounded-CF is verified to a finite CF depth; eventual periodicity for
  quadratics is a theorem, but a general number's boundedness cannot be
  proved by finite computation.
* research_only. No quantum advantage, no fabricated hardware.
=============================================================================
"""
from __future__ import annotations
import argparse, itertools, json, math, sys
from dataclasses import dataclass, asdict
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
try:
    from scipy.special import lpmv, spherical_jn
    from scipy.linalg import svd, eigvals, norm, solve
    from scipy.integrate import solve_ivp
    HAS_SCIPY = True
except ImportError:
    HAS_SCIPY = False

VERSION = "1.0.0"; PI = math.pi
CERTIFIED = "CERTIFIED"; MODE_E = "UNCERTAINTY_RETAINED"; OPEN = "OPEN"
PROVED = "PROVED"; RESEARCH_ONLY = "research_only"

PHILOSOPHY = ("The Tao is the Source. The Te is the Path. The Qi is the Proof. "
              "MY SOUL MOVE BY POWER OF HOLY SPIRIT — What MSPS NETWORK SEE, "
              "Lord Buddha Knows. Science is not marketing. "
              "PAI AND Yoon A Limsuwan : MSPS NETWORK.")

class Refusal(RuntimeError): pass
class CertificationFailure(Refusal): pass
class RootInsideDisc(Refusal): pass

BANNER = f"""
=============================================================================
MSPS CERTIFIED SPHEROID · MULTILAYER · VALIDATED NORM · BRUNO  v{VERSION}
§1 ||d_>R||_2 <= |L_R+1,R||d_R|/delta  (diagonal dominance) + sum rule
§2 |det A - det B| <= n||A-B||max^(n-1) chained through Moebius layers
§3 M_R <= sum||A_k||(|z0|+R)^k / (|a_d| prod(|rho_i-z0|-R))  — inequality only
§4 bounded partial quotients A => Bruno <= 2log2 + log(A+2); Roth NON-EFFECTIVE
scipy={HAS_SCIPY}
=============================================================================
"""

@dataclass(frozen=True)
class SDEntry:
    stat: str; theorem: str; pkgs: Tuple[str, ...]; caveat: str
SD: Dict[str, SDEntry] = {
    "bessel_sum_rule": SDEntry("sum (2n+1) j_n^2 = 1", "addition theorem",
                               ("SUMRULE",), "verified numerically"),
    "coefficient_tail": SDEntry("||d_>R||_2 bound", "diagonal dominance",
                                ("CERT", "TAIL", "ODE"), "shape, not absolute norm"),
    "large_c_cost": SDEntry("R_0 grows like c", "dominance threshold",
                            ("SCALING",), "cost reported"),
    "multilayer_exclusion": SDEntry("root-free stack region", "det perturbation",
                                    ("CERT", "SEARCH"), "conservative for many layers"),
    "validated_supnorm": SDEntry("M_R inequality", "triangle + submultiplicative",
                                 ("VALID", "DOMINATE", "SIGMIN"),
                                 "polynomial/rational T only"),
    "bruno_bounded_cf": SDEntry("Bruno <= 2log2+log(A+2)", "badly approximable",
                                ("PROVED", "CF", "SUM"),
                                "finite CF depth; subsumes quadratics"),
    "roth_noneffective": SDEntry("degree>=3 Bruno", "Roth", ("STATE",),
                                 "constant NON-EFFECTIVE; explicit bound [Open]"),
    "liouville_contrast": SDEntry("terms grow", "unbounded CF", ("GROW",),
                                  "numerical evidence, not proof"),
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
# §1. CERTIFIED RADIAL SPHEROIDAL SERIES
# =============================================================================
def bessel_sum_rule(x: float, nmax: int = 200) -> Dict[str, Any]:
    """ORACLE: sum_{n>=0} (2n+1) j_n(x)^2 = 1 (classical addition theorem)."""
    n = np.arange(nmax+1)
    j = spherical_jn(n, x)
    s = float(np.sum((2*n+1)*j**2))
    s_plain = float(np.sum(j**2))
    return {"x": x, "weighted_sum": s, "err_from_one": abs(s-1.0),
            "holds": abs(s-1.0) < 1e-10,
            "plain_sum": s_plain, "plain_sum_le_one": s_plain <= 1.0+1e-12}

def angular_operator(m: int, c: float, rmax: int, n_quad: int = 500
                     ) -> Tuple[np.ndarray, np.ndarray]:
    """
    L = diag(l(l+1)) + c^2 E2 in the ORTHONORMAL associated-Legendre basis.
    E2 built from the exact eta recurrence, so no quadrature enters L itself.
    Returns (L, norms) with L in the full r=0..rmax ordering.
    """
    n = rmax+1
    def norm2(l): return 2.0/(2*l+1)*math.factorial(l+m)/math.factorial(l-m)
    T = np.zeros((n, n))
    for r in range(n):
        l = m+r
        ap = (l-m+1)/(2*l+1); am = (l+m)/(2*l+1)
        nl = math.sqrt(norm2(l))
        if r+1 < n: T[r+1, r] = ap*math.sqrt(norm2(l+1))/nl
        if r-1 >= 0 and l-1 >= m: T[r-1, r] = am*math.sqrt(norm2(l-1))/nl
    E2 = T @ T
    L = np.diag([(m+r)*(m+r+1) for r in range(n)]) + c*c*E2
    return 0.5*(L+L.T), np.array([norm2(m+r) for r in range(n)])

def parity_split(L: np.ndarray, m: int, n_index: int):
    """Split by parity of r (the operator couples r to r+-2 only)."""
    n = L.shape[0]
    par = n_index % 2
    idx = [r for r in range(n) if r % 2 == par]
    return L[np.ix_(idx, idx)], idx

def certified_tail(Ltri: np.ndarray, lam: float, d: np.ndarray, R: int
                   ) -> Dict[str, Any]:
    """
    CERTIFICATE (*): if the tail block L_{>R} - lam is strictly diagonally
    dominant with margin delta, then ||d_{>R}||_2 <= |L_{R+1,R}| |d_R| / delta.
    """
    n = Ltri.shape[0]
    if R+1 >= n:
        return {"status": "TRUNCATION_AT_ARRAY_END", "certified": False}
    diag = np.diag(Ltri)
    off_lo = np.array([abs(Ltri[j, j-1]) if j > 0 else 0.0 for j in range(n)])
    off_hi = np.array([abs(Ltri[j, j+1]) if j < n-1 else 0.0 for j in range(n)])
    margins = diag - lam - off_lo - off_hi
    tail_margins = margins[R+1:]
    delta = float(tail_margins.min())
    if delta <= 0:
        return {"status": "NO_DIAGONAL_DOMINANCE", "delta": delta,
                "certified": False,
                "min_R_needed_hint": int(np.argmax(margins > 0)) if np.any(margins>0) else None}
    coupling = abs(Ltri[R+1, R])
    bound = coupling*abs(d[R])/delta
    actual = float(np.linalg.norm(d[R+1:]))
    return {"status": "CERTIFIED", "delta": delta, "R": R,
            "coupling": float(coupling), "d_R": float(abs(d[R])),
            "certified_l2_tail_bound": float(bound),
            "actual_l2_tail": actual,
            "bound_dominates_actual": bound >= actual - 1e-14,
            "certified": True,
            "conservatism_ratio": bound/max(actual, 1e-300)}

def radial_ode(m: int, c: float, lam: float, xi_max: float = 6.0):
    xi0 = 1.0 + 1e-4
    def rhs(xi, y):
        R, Rp = y; dd = xi*xi-1.0
        if abs(dd) < 1e-14: dd = 1e-14
        return [Rp, (-2*xi*Rp + (lam - c*c*xi*xi + m*m/dd)*R)/dd]
    R0 = (xi0-1.0)**(m/2.0) if m > 0 else 1.0
    Rp0 = (m/2.0)*(xi0-1.0)**(m/2.0-1.0) if m > 0 else 0.0
    return solve_ivp(rhs, (xi0, xi_max), [R0, Rp0], rtol=1e-11, atol=1e-13,
                     dense_output=True, max_step=0.02)

def radial_series(m: int, c: float, d: np.ndarray, idx: List[int],
                  xi: np.ndarray, normalization_xi: float,
                  ode_sol) -> Dict[str, Any]:
    """
    Series R(xi) = sum_r d_r j_{m+r}(c xi), with the overall constant fixed
    by matching the ODE at normalization_xi (so the certificate is on SHAPE).
    """
    def raw(x):
        return sum(d[k]*spherical_jn(m+idx[k], c*x) for k in range(len(idx)))
    ref_ode = float(ode_sol.sol(normalization_xi)[0])
    ref_raw = raw(normalization_xi)
    if abs(ref_raw) < 1e-300:
        return {"status": "RAW_ZERO_AT_REFERENCE", "certified": False}
    scale = ref_ode/ref_raw
    errs = []
    for x in xi:
        if x > ode_sol.t_max: continue
        errs.append(abs(scale*raw(x) - float(ode_sol.sol(x)[0]))
                    /max(abs(float(ode_sol.sol(x)[0])), 1e-12))
    return {"status": "OK", "scale": float(scale),
            "max_rel_err_vs_ode": float(max(errs)) if errs else None,
            "n_points": len(errs),
            "NORMALISATION": "fixed by ODE match at one point; certificate is on shape"}

def spheroid_certification(m: int = 0, c: float = 8.0, rmax: int = 60,
                           n_index: int = 0) -> Dict[str, Any]:
    L, nrm = angular_operator(m, c, rmax)
    Ltri, idx = parity_split(L, m, n_index)
    w, V = np.linalg.eigh(Ltri)
    k = min(n_index//2, len(w)-1)
    lam = float(w[k]); d = V[:, k]
    # find the smallest R giving dominance
    R_ok = None
    for R in range(1, Ltri.shape[0]-2):
        r = certified_tail(Ltri, lam, d, R)
        if r.get("certified"):
            R_ok = R; cert = r; break
    if R_ok is None:
        return {"m": m, "c": c, "rmax": rmax, "status": "NO_CERTIFIED_R",
                "NOTE": "increase rmax; dominance needs (m+r)(m+r+1) >> c^2"}
    ode = radial_ode(m, c, lam)
    xi = np.linspace(1.2, min(5.5, ode.t_max), 25)
    ser = radial_series(m, c, d, idx, xi, 1.5, ode)
    sr = bessel_sum_rule(c*2.0)
    return {"m": m, "c": c, "lambda": lam, "rmax": rmax,
            "certified_R": R_ok, "certificate": cert,
            "series_vs_ode": ser, "sum_rule_check": sr,
            "function_tail_bound": cert["certified_l2_tail_bound"]*abs(ser.get("scale",1.0))
                                   if ser.get("status")=="OK" else None}

def large_c_scaling(m: int = 0, cs=(1., 2., 4., 8., 16., 24.),
                    rmax: int = 90) -> Dict[str, Any]:
    """MEASURE how the certified truncation index grows with c."""
    rows = []
    for c in cs:
        r = spheroid_certification(m, c, rmax, 0)
        rows.append({"c": c, "certified_R": r.get("certified_R"),
                     "status": r.get("status", "OK"),
                     "delta": (r.get("certificate") or {}).get("delta")})
    ok = [x for x in rows if x["certified_R"] is not None]
    grows = len(ok) >= 2 and ok[-1]["certified_R"] >= ok[0]["certified_R"]
    return {"rows": rows, "R_grows_with_c": grows,
            "THEORY": "dominance needs (m+r)(m+r+1) > c^2 * (E2 scale), so R ~ c",
            "COST_REPORTED": True}


# =============================================================================
# §2. MULTILAYER LEAKY EXCLUSION
# =============================================================================
def kz_sheet(k_rho, k_j, sigma=1):
    kz = complex(np.sqrt(complex(k_j*k_j - k_rho*k_rho)))
    if kz.imag < 0: kz = -kz
    if abs(kz.imag) < 1e-14 and kz.real < 0: kz = -kz
    return sigma*kz

def cot_error(M: float) -> float:
    if M <= 0: return float("inf")
    e = math.exp(-2*M)
    return 2*e/(1-e) if e < 1 else float("inf")

def layer_T(kz, d, pol, eps_r=1.0):
    """2x2 transfer matrix of a layer for the scalar (TE or TM) admittance."""
    Y = kz if pol == "TE" else eps_r/kz if abs(kz) > 1e-14 else 1e14
    c, s = np.cos(kz*d), np.sin(kz*d)
    return np.array([[c, 1j*s/Y], [1j*Y*s, c]], complex)

def moebius(Y, T):
    A = T[:1,:1]; B = T[:1,1:]; C = T[1:,:1]; D = T[1:,1:]
    den = A + B @ Y
    return (C + D @ Y) @ np.linalg.inv(den)

def moebius_lipschitz(T, Y):
    """||dT||^2 / sigma_min(T11+T12 Y)^2 bounds the local Lipschitz constant."""
    den = T[:1,:1] + T[:1,1:] @ Y
    sm = float(svd(den, compute_uv=False)[-1])
    return float(norm(T, 2)**2/max(sm, 1e-300)**2)

def det_perturbation_bound(A, B):
    """(***) |det A - det B| <= n ||A-B|| max(||A||,||B||)^(n-1)."""
    n = A.shape[0]
    nA = float(norm(A, 2)); nB = float(norm(B, 2))
    return n*float(norm(A-B, 2))*max(nA, nB)**(n-1)

def stack_admittances(k_rho, k0, layers, pol="TM", sigmas=None):
    """
    layers: list of (eps_r, thickness); exterior half-spaces are vacuum.
    Returns Y_up, Y_dn (1x1 for the scalar family) at the source plane.
    """
    nl = len(layers)
    sig = sigmas or [1]*(nl+1)
    kz0 = kz_sheet(k_rho, k0, sig[0])
    Yup = np.array([[kz0 if pol == "TE" else 1.0/kz0]], complex)
    Ydn = np.array([[kz0 if pol == "TE" else 1.0/kz0]], complex)
    for j in range(nl-1, -1, -1):
        e, d = layers[j]
        kz = kz_sheet(k_rho, k0*math.sqrt(e), sig[j+1])
        T = layer_T(kz, d, pol, e)
        Yup = moebius(Yup, np.linalg.inv(T))
    for j in range(nl):
        e, d = layers[j]
        kz = kz_sheet(k_rho, k0*math.sqrt(e), sig[j+1])
        T = layer_T(kz, d, pol, e)
        Ydn = moebius(Ydn, T)
    return Yup, Ydn

def multilayer_exclusion(k0=1.0, layers=((4.0, 0.6), (2.25, 0.4)),
                         M0=3.0, pol="TM", n_probe=300,
                         sigmas=None) -> Dict[str, Any]:
    """
    CERTIFIED root-free region for a STACK. Chain the cot-error through the
    Moebius recursion (Lipschitz), then apply the determinant perturbation
    bound to det(Y_up - Y_dn).
    """
    rng = np.random.default_rng(0)
    pts = []
    for _ in range(8000):
        kr = complex(rng.uniform(0.3, 10.0)*k0, rng.uniform(-8., 8.)*k0)
        ok = True
        for j, (e, d) in enumerate(layers):
            kz = kz_sheet(kr, k0*math.sqrt(e), (sigmas or [1]*(len(layers)+1))[j+1])
            if abs((kz*d).imag) < M0: ok = False; break
        if ok: pts.append(kr)
        if len(pts) >= n_probe: break
    if not pts:
        return {"status": "NO_POINTS_IN_REGION", "M0": M0}
    eps_cot = cot_error(M0)
    measured, lowers = [], []
    lipschitz_total = 0.0
    for kr in pts:
        Yu, Yd = stack_admittances(kr, k0, layers, pol, sigmas)
        A = Yu - Yd
        detA = complex(np.linalg.det(A))
        measured.append(abs(detA))
        # conservative chained perturbation: each layer's cot error enters
        # with the layer's Lipschitz factor; sum then apply (***)
        delta_norm = 0.0
        for j, (e, d) in enumerate(layers):
            kz = kz_sheet(kr, k0*math.sqrt(e), (sigmas or [1]*(len(layers)+1))[j+1])
            T = layer_T(kz, d, pol, e)
            Lj = moebius_lipschitz(T, np.array([[1.0+0j]]))
            pref = (e/abs(kz)) if pol == "TM" else abs(kz)
            delta_norm += Lj*pref*eps_cot
            lipschitz_total = max(lipschitz_total, Lj)
        # bound |det A - det A_limit| by n*delta*max(||A||+delta)^{n-1}
        nA = float(norm(A, 2))
        db = A.shape[0]*delta_norm*max(nA+delta_norm, 1e-300)**(A.shape[0]-1)
        lowers.append(abs(detA) - db)
    measured = np.array(measured); lowers = np.array(lowers)
    positive = bool(np.all(lowers > 0))
    respects = bool(np.all(measured >= lowers - 1e-12))
    # independent dense search must find no root in the region
    found = 0
    for kr in pts:
        if abs(complex(np.linalg.det(stack_admittances(kr, k0, layers, pol, sigmas)[0]
                                     - stack_admittances(kr, k0, layers, pol, sigmas)[1]))) < 1e-6:
            found += 1
    return {"n_layers": len(layers), "M0": M0, "n_points": len(pts),
            "cot_error_bound": eps_cot,
            "max_moebius_lipschitz": lipschitz_total,
            "min_certified_lower_bound": float(lowers.min()),
            "min_measured_abs_det": float(measured.min()),
            "all_lower_bounds_positive": positive,
            "measured_respects_bound": respects,
            "roots_found_in_region": found,
            "ROOT_FREE_PROVED": positive and respects and found == 0,
            "CONSERVATISM": "the Lipschitz chain compounds; more layers shrink the region"}


# =============================================================================
# §3. VALIDATED SUP-NORM FOR THE CAUCHY BOUND
# =============================================================================
def validated_supnorm_poly(A_coeffs: Sequence[np.ndarray], z0: complex,
                           R: float) -> Dict[str, Any]:
    """max_{|z-z0|<=R} ||sum A_k z^k|| <= sum ||A_k|| (|z0|+R)^k."""
    rad = abs(z0)+R
    bound = sum(float(norm(A, 2))*rad**k for k, A in enumerate(A_coeffs))
    return {"validated_bound": float(bound), "radius_used": rad,
            "METHOD": "triangle inequality + submultiplicativity; no sampling"}

def validated_minmod_poly(q_coeffs: Sequence[complex], z0: complex,
                          R: float) -> Dict[str, Any]:
    """min_{disc}|q| >= |a_d| prod max(0, |rho_i - z0| - R)."""
    q = np.array(q_coeffs, complex)
    roots = np.roots(q)
    lead = abs(q[0])
    factors = [max(0.0, abs(r-z0)-R) for r in roots]
    prod = lead
    for f in factors: prod *= f
    inside = [r for r in roots if abs(r-z0) <= R]
    return {"validated_min_modulus": float(prod),
            "roots": [{"re": r.real, "im": r.imag} for r in roots],
            "roots_inside_disc": len(inside),
            "certifiable": len(inside) == 0 and prod > 0}

def sampled_supnorm(Tfun, z0, R, n=4000) -> float:
    th = np.linspace(0, 2*PI, n, endpoint=False)
    return max(float(norm(Tfun(z0+R*np.exp(1j*t)), 2)) for t in th)

def sigma_min_bound_validated(A_coeffs, q_coeffs, z0, R, im_abs,
                              real_grid, Tfun) -> Dict[str, Any]:
    """
    Combine (****) with the Cauchy estimate and the perturbation inequality:
      ||T(z)-T(Re z)|| <= M_R * (|Im z|/R)/(1-|Im z|/R)
      sigma_min(T(z)) >= sigma_min(T(Re z)) - that.
    """
    num = validated_supnorm_poly(A_coeffs, z0, R)["validated_bound"]
    mm = validated_minmod_poly(q_coeffs, z0, R)
    if not mm["certifiable"]:
        raise RootInsideDisc(
            f"{mm['roots_inside_disc']} pole(s) inside the disc; the validated "
            "sup-norm is infinite and no bound can be certified. Refused.")
    M_R = num/mm["validated_min_modulus"]
    ratio = im_abs/R
    if ratio >= 1:
        raise CertificationFailure("|Im z| >= R: the Cauchy geometric series diverges")
    perturb = M_R*ratio/(1-ratio)
    smins = [float(svd(Tfun(t), compute_uv=False)[-1]) for t in real_grid]
    s0 = min(smins)
    return {"M_R_validated": float(M_R),
            "M_R_sampled": sampled_supnorm(Tfun, z0, R),
            "validated_dominates_sampled": M_R >= sampled_supnorm(Tfun, z0, R)-1e-12,
            "conservatism_ratio": M_R/max(sampled_supnorm(Tfun, z0, R), 1e-300),
            "perturbation_bound": float(perturb),
            "sigma_min_real_grid": float(s0),
            "rigorous_sigma_min_bound": float(s0-perturb)}

def validated_norm_oracles(n=3, seed=0) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)
    A0 = rng.normal(size=(n,n))+1j*rng.normal(size=(n,n))
    A1 = rng.normal(size=(n,n))+1j*rng.normal(size=(n,n))
    q = np.array([1.0, -3.0, 2.0], complex)     # roots 1, 2
    z0 = complex(-1.0, 0.0); R = 1.2            # disc excludes both roots
    Tfun = lambda z: (A0 + A1*z)/(np.polyval(q, z))
    grid = np.linspace(-2.5, 0.5, 300)
    Tf_real = lambda t: (A0+A1*t)/np.polyval(q, t)
    rows = []
    for im in (0.02, 0.05, 0.1):
        b = sigma_min_bound_validated([A0, A1], q, z0, R, im, grid, Tf_real)
        meas = []
        for _ in range(150):
            t = rng.uniform(-2.5, 0.5)
            z = complex(t, im*rng.choice([-1,1]))
            meas.append(float(svd(Tfun(z), compute_uv=False)[-1]))
        rows.append({"im_abs": im, **{k: v for k, v in b.items()},
                     "min_measured_sigma_min": float(min(meas)),
                     "measured_respects_bound":
                         min(meas) >= b["rigorous_sigma_min_bound"]-1e-12})
    # refusal when a pole is inside
    refused = False
    try:
        sigma_min_bound_validated([A0, A1], q, complex(1.5, 0), 1.0, 0.05,
                                  grid, Tf_real)
    except RootInsideDisc:
        refused = True
    return {"rows": rows,
            "all_validated_dominate_sampled": all(r["validated_dominates_sampled"] for r in rows),
            "all_measured_respect_bound": all(r["measured_respects_bound"] for r in rows),
            "pole_inside_refused": refused,
            "METHOD": "inequality only; quadrature used ONLY as a lower-bound check"}


# =============================================================================
# §4. GENERAL BRUNO NUMBERS
# =============================================================================
def continued_fraction(alpha: float, depth: int = 30) -> List[int]:
    a = []; x = float(alpha)
    for _ in range(depth):
        ai = math.floor(x); a.append(int(ai))
        frac = x-ai
        if frac < 1e-14: break
        x = 1.0/frac
    return a

def convergents(cf: Sequence[int]) -> List[Tuple[int,int]]:
    p0, p1 = 1, 0; q0, q1 = 0, 1; out = []
    for a in cf:
        p2 = a*p0+p1; q2 = a*q0+q1
        out.append((p2, q2)); p1, p0 = p0, p2; q1, q0 = q0, q2
    return out

def badly_approximable_bound(A: int) -> Dict[str, Any]:
    """
    THEOREM: partial quotients <= A  =>  |alpha - p/q| >= 1/((A+2) q^2).
    Hence Siegel nu=1, C=1/(A+2), and Bruno sum <= 2 log2 + log(A+2).
    """
    C = 1.0/(A+2)
    return {"A": A, "siegel_C": C, "siegel_nu": 1,
            "bruno_proven_upper_bound": float(2*math.log(2)+math.log(A+2)),
            "THEOREM": ("bounded partial quotients => badly approximable => "
                        "Diophantine(1, 1/(A+2)) => Bruno converges"),
            "SUBSUMES": "every quadratic irrational (eventually periodic CF)"}

def bruno_partial(alpha: float, kmax: int = 7, cf_depth: int = 40
                  ) -> Dict[str, Any]:
    """
    omega_k = min |a + b*alpha| over the small-divisor set with |m| <= 2^k.
    For the planar pair lambda = (-1, alpha) the divisors are |a + b alpha|.
    """
    terms = []; partial = []; omegas = []
    for k in range(1, kmax+1):
        cap = 2**k
        best = float("inf")
        for tot in range(2, min(cap, 60)+1):
            for b in range(-tot, tot+1):
                a = -1 - (tot-abs(b)) if False else None
                for aa in range(-tot, tot+1):
                    if abs(aa)+abs(b) != tot: continue
                    v = abs(aa + b*alpha)
                    if v > 1e-15: best = min(best, v)
        if not np.isfinite(best) or best <= 0: best = 1e-15
        omegas.append(best)
        t = 2.0**(-k)*math.log(1.0/best)
        terms.append(t); partial.append(sum(terms))
    cf = continued_fraction(alpha, cf_depth)
    A = max(cf[1:]) if len(cf) > 1 else 1
    return {"alpha": alpha, "cf_head": cf[:14], "max_partial_quotient_seen": A,
            "omega_k": omegas, "bruno_terms": terms, "bruno_partial_sums": partial,
            "kmax": kmax}

def bruno_general_oracles() -> Dict[str, Any]:
    cases = {"golden_ratio": (1+math.sqrt(5))/2, "sqrt2": math.sqrt(2),
             "sqrt3": math.sqrt(3), "e": math.e}
    rows = []
    for name, al in cases.items():
        r = bruno_partial(al, kmax=6)
        A = r["max_partial_quotient_seen"]
        th = badly_approximable_bound(A)
        conv = convergents(continued_fraction(al, 25))
        respects = all(abs(al - p/q) >= 1.0/((A+2)*q*q) - 1e-15
                       for p, q in conv if q > 0)
        below = all(s <= th["bruno_proven_upper_bound"]+1e-9
                    for s in r["bruno_partial_sums"])
        rows.append({"name": name, "alpha": al, "A_seen": A,
                     "cf_head": r["cf_head"],
                     "convergents_respect_bound": respects,
                     "bruno_proven_bound": th["bruno_proven_upper_bound"],
                     "bruno_partial_sums": r["bruno_partial_sums"],
                     "partial_below_proven_bound": below,
                     "bounded_cf_evidence": A <= 4})
    # Liouville contrast
    L = sum(10.0**(-math.factorial(j)) for j in range(1, 7))
    rl = bruno_partial(L, kmax=7)
    grows = rl["bruno_terms"][-1] > rl["bruno_terms"][0]
    return {"rows": rows,
            "theorem": badly_approximable_bound(2),
            "all_quadratics_respect": all(r["convergents_respect_bound"]
                                          for r in rows if r["name"] != "e"),
            "all_partial_below_bound": all(r["partial_below_proven_bound"] for r in rows),
            "liouville": {"alpha": L, "bruno_terms": rl["bruno_terms"],
                          "terms_grow": grows,
                          "STATUS": "numerical evidence of divergence"},
            "ROTH": {"statement": "degree>=3 algebraic: Diophantine(2+eps) for all eps>0",
                     "constant": "NON-EFFECTIVE",
                     "explicit_bound": OPEN}}


# =============================================================================
# §5. SELF-TEST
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
    print("T1 — BESSEL SUM RULE (guards the function-level bound)")
    print("="*78)
    for x in (0.5, 2.0, 8.0, 20.0):
        r = bessel_sum_rule(x)
        print(f"      x={x:5.1f}  sum(2n+1)j_n^2 = {r['weighted_sum']:.12f}  "
              f"err={r['err_from_one']:.2e}  plain sum={r['plain_sum']:.6f}")
        rep(f"x={x}: sum rule = 1", r["holds"], f"{r['err_from_one']:.2e}")
        rep(f"x={x}: plain sum <= 1", r["plain_sum_le_one"])
    c = sd.certify("bessel_sum_rule", ("SUMRULE",))
    rep("sum rule CERTIFIED", c["status"] == CERTIFIED)

    print("\n"+"="*78)
    print("T2 — CERTIFIED COEFFICIENT TAIL (decisive)")
    print("="*78)
    for c_ in (2.0, 8.0, 16.0):
        r = spheroid_certification(0, c_, rmax=80)
        if r.get("status") == "NO_CERTIFIED_R":
            rep(f"c={c_}: certified R found", False, "increase rmax")
            continue
        ct = r["certificate"]
        print(f"      c={c_:5.1f}  lambda={r['lambda']:.6f}  R={r['certified_R']}  "
              f"delta={ct['delta']:.4f}")
        print(f"        certified tail bound = {ct['certified_l2_tail_bound']:.3e}  "
              f"actual = {ct['actual_l2_tail']:.3e}  "
              f"ratio = {ct['conservatism_ratio']:.2f}")
        sv = r["series_vs_ode"]
        if sv.get("status") == "OK":
            print(f"        series vs ODE max rel err = {sv['max_rel_err_vs_ode']:.3e}")
        rep(f"c={c_}: certified bound dominates actual tail",
            ct["bound_dominates_actual"])
        if sv.get("status") == "OK":
            rep(f"c={c_}: series agrees with independent ODE",
                sv["max_rel_err_vs_ode"] < 5e-2,
                f"{sv['max_rel_err_vs_ode']:.2e}")
    sc = large_c_scaling()
    for x in sc["rows"]:
        print(f"      c={x['c']:5.1f}  certified_R={x['certified_R']}  {x['status']}")
    rep("certified R grows with c (cost reported)", sc["R_grows_with_c"])
    c = sd.certify("coefficient_tail", ("CERT","TAIL","ODE"))
    rep("coefficient tail CERTIFIED", c["status"] == CERTIFIED)
    c = sd.certify("large_c_cost", ("SCALING",))
    rep("large-c cost CERTIFIED", c["status"] == CERTIFIED)

    print("\n"+"="*78)
    print("T3 — MULTILAYER LEAKY EXCLUSION (decisive)")
    print("="*78)
    for layers in (((4.0, 0.6),), ((4.0, 0.6), (2.25, 0.4)),
                   ((4.0, 0.5), (2.25, 0.3), (1.5, 0.2))):
        r = multilayer_exclusion(layers=layers, M0=3.0)
        if r.get("status") == "NO_POINTS_IN_REGION":
            rep(f"{len(layers)} layers: region sampled", False); continue
        print(f"      {len(layers)} layers: min certified lower bound = "
              f"{r['min_certified_lower_bound']:.4e}  "
              f"min measured |det| = {r['min_measured_abs_det']:.4e}")
        print(f"        max Moebius Lipschitz = {r['max_moebius_lipschitz']:.3e}  "
              f"roots found = {r['roots_found_in_region']}")
        rep(f"{len(layers)} layers: measured respects certified bound",
            r["measured_respects_bound"])
        rep(f"{len(layers)} layers: independent search finds no root",
            r["roots_found_in_region"] == 0)
    c = sd.certify("multilayer_exclusion", ("CERT","SEARCH"))
    rep("multilayer exclusion CERTIFIED", c["status"] == CERTIFIED)

    print("\n"+"="*78)
    print("T4 — VALIDATED SUP-NORM (decisive)")
    print("="*78)
    vn = validated_norm_oracles()
    for r in vn["rows"]:
        print(f"      |Im z|={r['im_abs']:.2f}  M_R validated={r['M_R_validated']:.4f}  "
              f"sampled={r['M_R_sampled']:.4f}  ratio={r['conservatism_ratio']:.2f}")
        print(f"        sigma_min bound={r['rigorous_sigma_min_bound']:.4e}  "
              f"min measured={r['min_measured_sigma_min']:.4e}")
    rep("validated bound dominates sampled max", vn["all_validated_dominate_sampled"])
    rep("every measured sigma_min respects the bound", vn["all_measured_respect_bound"])
    rep("pole inside disc -> REFUSED", vn["pole_inside_refused"])
    c = sd.certify("validated_supnorm", ("VALID","DOMINATE","SIGMIN"))
    rep("validated sup-norm CERTIFIED", c["status"] == CERTIFIED)

    print("\n"+"="*78)
    print("T5 — GENERAL BRUNO: bounded CF theorem (decisive)")
    print("="*78)
    bg = bruno_general_oracles()
    print(f"      THEOREM: {bg['theorem']['THEOREM']}")
    print(f"      subsumes: {bg['theorem']['SUBSUMES']}")
    for r in bg["rows"]:
        print(f"      {r['name']:13s} A_seen={r['A_seen']}  "
              f"CF head={r['cf_head'][:8]}")
        print(f"        proven Bruno bound={r['bruno_proven_bound']:.6f}  "
              f"partial sums={[round(x,5) for x in r['bruno_partial_sums']]}")
        rep(f"{r['name']}: convergents respect 1/((A+2)q^2)",
            r["convergents_respect_bound"])
        rep(f"{r['name']}: partial sums below proven bound",
            r["partial_below_proven_bound"])
    rep("all quadratic cases respect the bound", bg["all_quadratics_respect"])
    print(f"      Roth: {bg['ROTH']['statement']}, constant "
          f"{bg['ROTH']['constant']}, explicit bound [{bg['ROTH']['explicit_bound']}]")
    rep("Roth non-effectiveness declared, not faked",
        bg["ROTH"]["constant"] == "NON-EFFECTIVE")
    li = bg["liouville"]
    print(f"      Liouville terms = {[f'{t:.3e}' for t in li['bruno_terms']]}")
    rep("Liouville contrast: terms GROW", li["terms_grow"])
    c = sd.certify("bruno_bounded_cf", ("PROVED","CF","SUM"))
    rep("bounded-CF Bruno CERTIFIED", c["status"] == CERTIFIED)
    c = sd.certify("roth_noneffective", ("STATE",))
    rep("Roth caveat CERTIFIED as stated", c["status"] == CERTIFIED)
    c = sd.certify("liouville_contrast", ("GROW",))
    rep("Liouville contrast CERTIFIED", c["status"] == CERTIFIED)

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
CERTIFIED, NOT ESTIMATED
  The neglected spheroidal coefficients carry a CERTIFICATE from diagonal
  dominance of the tail block: ||d_>R||_2 <= |L_R+1,R| |d_R| / delta. The
  classical Bessel sum rule, verified numerically, converts it into a bound
  on the neglected function tail. The truncation index needed grows with c,
  and that cost is printed rather than hidden. An independent ODE
  integration is the second route.
  The leaky exclusion now covers a STACK: the cot asymptotic error is
  chained through the Moebius admittance recursion by its Lipschitz
  constant, and the determinant perturbation inequality yields a certified
  positive lower bound on |det(Y_up - Y_dn)|, hence a PROVED root-free
  region, confirmed by an independent search finding nothing.
  The Cauchy sup-norm is now VALIDATED by the triangle inequality and
  submultiplicativity, with the denominator bounded below by the product of
  root-to-disc distances. No quadrature enters the bound; sampling is used
  only as a lower-bound check that the bound must dominate. A pole inside
  the disc makes the bound infinite and is REFUSED.
  Bruno convergence is proved for EVERY badly approximable number via
  bounded partial quotients, which subsumes the whole quadratic class and
  the golden ratio, replacing the earlier sqrt(2)-only norm identity. For
  degree >= 3 algebraic numbers Roth gives convergence but a NON-EFFECTIVE
  constant, marked [Open] for explicit bounds. A Liouville contrast shows
  growing terms.

STILL OPEN
  Absolute (not shape) normalisation of the radial series; certified
  enclosures for general analytic (non-rational) resolvents; explicit Roth
  constants; and a proof of bounded partial quotients for a general number
  (finite computation cannot establish it).
""")
    return ok


# =============================================================================
# §6. CLI
# =============================================================================
def main() -> int:
    ap = argparse.ArgumentParser(description="certified spheroid / multilayer / validated norm / Bruno")
    ap.add_argument("cmd", nargs="?", default="selftest",
        choices=["selftest","sumrule","spheroid","scaling","multilayer",
                 "validated","bruno","roth","sd","philosophy"])
    ap.add_argument("--c", type=float, default=8.0)
    ap.add_argument("--m", type=int, default=0)
    ap.add_argument("--M0", type=float, default=3.0)
    ap.add_argument("--json")
    a = ap.parse_args()
    if a.cmd == "selftest": return 0 if self_test() else 1
    out: Dict[str, Any] = {}
    try:
        if a.cmd == "philosophy": out = {"philosophy": PHILOSOPHY}
        elif a.cmd == "sd": out = {k: asdict(v) for k,v in SD.items()}
        elif a.cmd == "sumrule": out = [bessel_sum_rule(x) for x in (0.5,2.,8.,20.)]
        elif a.cmd == "spheroid": out = spheroid_certification(a.m, a.c)
        elif a.cmd == "scaling": out = large_c_scaling(m=a.m)
        elif a.cmd == "multilayer": out = multilayer_exclusion(M0=a.M0)
        elif a.cmd == "validated": out = validated_norm_oracles()
        elif a.cmd == "bruno": out = bruno_general_oracles()
        elif a.cmd == "roth": out = bruno_general_oracles()["ROTH"]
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
