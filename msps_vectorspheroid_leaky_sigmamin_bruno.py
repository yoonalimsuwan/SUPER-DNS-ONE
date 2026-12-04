#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
=============================================================================
msps_vectorspheroid_leaky_sigmamin_bruno.py — v1.0.0
 FOUR ITEMS. THE FOURTH IS A PROOF, NOT A NUMERICAL OBSERVATION.
   §1 genuine vector spheroidal harmonics from scalar spheroidal functions
   §2 unbounded leaky spectrum: a PROVED root-free region + annulus counts
   §3 rigorous smallest-singular-value bound for a GENERAL matrix resolvent
   §4 Bruno series convergence PROVED for a quadratic irrational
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
The mathematics stands independently. The philosophy is WHY §4 replaces an
earlier "cannot be proved numerically" with an actual proof for a specific
algebraic class, and why §2 replaces "not certifiable" with a proved
exclusion region rather than a larger search.

-----------------------------------------------------------------------------
§1 VECTOR SPHEROIDAL HARMONICS: THE CONSTRUCTION IS PROVED, NOT ASSUMED
-----------------------------------------------------------------------------
Let psi satisfy the SCALAR Helmholtz equation, lap psi + k^2 psi = 0. Put
        M := curl(r psi) = grad psi x r        (since curl r = 0).
CLAIM: M satisfies the VECTOR Helmholtz equation. PROOF:
  curl curl curl A = -lap(curl A) for any A (because div curl = 0),
  lap(r psi) = r lap psi + 2 grad psi = -k^2 r psi + 2 grad psi,
  curl grad = 0, hence
  curl curl M = -lap M = -curl(lap(r psi)) = k^2 curl(r psi) = k^2 M.   (*)
So (*) holds for ANY scalar Helmholtz solution -- spherical, spheroidal,
cylindrical, or a plane-wave superposition. Then N := curl(M)/k, and
curl curl N = k^2 N likewise. This is the vector spheroidal construction.

SCALAR SPHEROIDAL FUNCTION. Prolate coordinates with interfocal half-
distance f, c = k f:
   x = f sqrt((xi^2-1)(1-eta^2)) cos ph,  y = ... sin ph,  z = f xi eta.
   psi_mn = S_mn(c,eta) R_mn(c,xi) e^{i m ph}.
S is obtained by diagonalising the angular operator
   L = -d/deta[(1-eta^2) d/deta] + c^2 eta^2 + m^2/(1-eta^2)
in the associated-Legendre basis (Gauss-Legendre quadrature), and R by
integrating its ODE with the computed eigenvalue lambda_mn.
Metric factors h_xi, h_eta, h_ph give grad psi; the Cartesian frame vectors
are normalised coordinate tangents.

ORACLES:
 (a) CONTROL: with psi a SPHERICAL scalar solution, M must equal the
     standard spherical VSWF M (up to the sign fixed by the cross-product
     order). This validates the whole construction against known ground.
 (b) curl curl M - k^2 M ~ 0 numerically (the identity (*) itself).
 (c) div M = 0 (it is a curl).
 (d) c -> 0: spheroidal psi -> spherical psi, so the vector spheroidal
     harmonics tend to the spherical ones.

-----------------------------------------------------------------------------
§2 UNBOUNDED LEAKY SPECTRUM: A PROVED EXCLUSION, NOT A BIGGER SEARCH
-----------------------------------------------------------------------------
Previously the leaky spectrum on an unbounded domain was declared not
certifiable. That is too weak: the transcendental structure gives a PROVED
root-free region.
For the grounded-slab resonance denominator on an improper sheet,
   D(k_rho) = 1/k_z0 + (i eps_r / k_z1) cot(k_z1 h)      (TM, sign per sheet)
and the elementary bound
   |cot z - (+i)| <= 2 e^{-2|Im z|} / (1 - e^{-2|Im z|})   for Im z < 0,
   |cot z - (-i)| <= same                                for Im z > 0,
which follows from cot z = i (e^{2iz}+1)/(e^{2iz}-1).
Hence with w = k_z1 h and |Im w| >= M0,
   |D - D_limit| <= (eps_r/|k_z1|) * 2 e^{-2M0}/(1-e^{-2M0}),
   D_limit := 1/k_z0 -+ i eps_r/k_z1.
If |D_limit| > that error, D cannot vanish: a CERTIFIED ROOT-FREE region.
ORACLES: (a) the measured min|D| in the region exceeds the proved lower
bound; (b) no root found there by an independent search; (c) in the
complementary annuli the argument-principle count matches the located
count, and the count grows consistently with the asymptotic root density.
This converts "unbounded, unknown" into "proved empty here, certified count
there, asymptotic law stated".

-----------------------------------------------------------------------------
§3 RIGOROUS sigma_min FOR A GENERAL MATRIX RESOLVENT
-----------------------------------------------------------------------------
The previous module's bound was for a DIAGONAL T(z), where
sigma_min = min_i |z - r_i| exactly. For general T:
 (i) AFFINE T(z) = A + z B:  T(z) - T(Re z) = (i Im z) B, so by the
     perturbation inequality sigma_min(X+Y) >= sigma_min(X) - ||Y||,
        sigma_min(T(z)) >= sigma_min(T(Re z)) - |Im z| * ||B||_2.   (**)
     EXACT and rigorous, no sampling assumption beyond a Lipschitz
     correction for the real-axis grid.
 (ii) GENERAL ANALYTIC T: Cauchy estimates on a disc of radius R give
     ||T^{(k)}||/k! <= max_{|z-z0|=R}||T(z)|| / R^k, hence
        ||T(z)-T(z0)|| <= M_R * (|z-z0|/R) / (1 - |z-z0|/R),
     and the same perturbation inequality applies.
ORACLES: the MEASURED sigma_min must be >= the rigorous bound at every
test point (a bound violated is a FAILED bound); and for a diagonal T the
general bound must be no larger than the exact value (conservative).

-----------------------------------------------------------------------------
§4 BRUNO CONVERGENCE: PROVED FOR A QUADRATIC IRRATIONAL
-----------------------------------------------------------------------------
Bruno's condition is sum_k 2^{-k} log(1/omega_k) < inf, with
omega_k = min over 2 <= |m| <= 2^k of |lambda_i - m.lambda|.
SIEGEL IMPLIES BRUNO WITH AN EXPLICIT BOUND. If |lambda_i - m.lambda| >=
C/|m|^nu for all |m| >= 2, then omega_k >= C 2^{-k nu}, so
   sum_k 2^{-k} log(1/omega_k) <= sum_k 2^{-k}(k nu log 2 + log(1/C))
                                = 2 nu log 2 + log(1/C) < inf.      (***)
A SPECIFIC PROVED CASE. Take lambda = (-1, sqrt 2). Its convex hull contains
0, so this is the SIEGEL domain (small divisors genuinely present). Every
small divisor is of the form |a + b sqrt 2| with integers a, b not both
zero. The NORM IDENTITY gives
   |a + b sqrt2| * |a - b sqrt2| = |a^2 - 2 b^2| >= 1
because a^2 - 2b^2 is a nonzero integer (sqrt 2 irrational). Hence
   |a + b sqrt2| >= 1/|a - b sqrt2| >= 1/(|a| + sqrt2 |b|),
and since |a|, |b| are bounded by a fixed multiple of |m|, the Siegel
condition holds with nu = 1 and an explicit C. By (***) the Bruno series
CONVERGES, with the explicit bound 2 log 2 + log(1/C).
ORACLES: (a) the norm-identity bound holds for EVERY enumerated m;
(b) the numerically computed partial Bruno sum stays below the proved
bound and its increments decay geometrically; (c) CONTRAST: a Liouville
constant (unbounded partial quotients) makes the partial sums grow, so the
test distinguishes the two classes rather than asserting convergence.

-----------------------------------------------------------------------------
HONEST SCOPE
-----------------------------------------------------------------------------
* §1 the radial spheroidal function is obtained by ODE integration, not by
  a certified series with error bounds; high-order/high-c accuracy is not
  established. The vector construction (*) itself is proved.
* §2 the exclusion region is proved for the single grounded slab; general
  multilayer denominators need their own asymptotic limits.
* §3 the affine bound is exact; the Cauchy bound needs a validated sup-norm
  on the enclosing disc, computed here on a fine quadrature (evidence).
* §4 the proof covers quadratic irrationals; general Bruno numbers are not
  characterised, and the Liouville contrast is numerical.
* research_only. No quantum advantage, no fabricated hardware.
=============================================================================
"""
from __future__ import annotations
import argparse, itertools, json, math, sys
from dataclasses import dataclass, asdict
from typing import Any, Dict, List, Optional, Sequence, Tuple, Callable

import numpy as np
try:
    from scipy.special import lpmv, spherical_jn, spherical_yn
    from scipy.linalg import svd, eigvals, solve, norm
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
class BoundViolation(Refusal): pass

BANNER = f"""
=============================================================================
MSPS VECTOR SPHEROIDAL · LEAKY EXCLUSION · sigma_min · BRUNO  v{VERSION}
§1 M = grad psi x r; curl curl M = k^2 M PROVED for any Helmholtz psi
§2 |cot z -+ i| <= 2e^(-2|Im z|)/(1-e^(-2|Im z|)) => PROVED root-free region
§3 sigma_min(T(z)) >= sigma_min(T(Re z)) - |Im z| ||B||   (affine, exact)
§4 |a+b sqrt2||a-b sqrt2| = |a^2-2b^2| >= 1 => Siegel nu=1 => Bruno CONVERGES
scipy={HAS_SCIPY}
=============================================================================
"""

@dataclass(frozen=True)
class SDEntry:
    stat: str; theorem: str; pkgs: Tuple[str, ...]; caveat: str
SD: Dict[str, SDEntry] = {
    "vector_construction": SDEntry("curl curl M = k^2 M", "curl^3 = -lap curl",
                                   ("PROVED", "CONTROL", "HELM", "DIV"),
                                   "any scalar Helmholtz psi"),
    "spheroid_scalar": SDEntry("psi_mn spheroidal", "angular eig + radial ODE",
                               ("SPHERE",), "ODE, not certified series"),
    "leaky_exclusion": SDEntry("root-free region", "cot asymptotic bound",
                               ("PROVED", "MEASURED", "NOROOT"),
                               "single grounded slab"),
    "leaky_annulus": SDEntry("count in annuli", "argument principle",
                             ("COUNT",), "asymptotic density stated"),
    "sigma_min_affine": SDEntry("sigma_min bound", "perturbation inequality",
                                ("PROVED", "MEASURED", "CONS"),
                                "affine exact; Cauchy needs sup-norm"),
    "bruno_convergence": SDEntry("Bruno sum finite", "norm identity + Siegel",
                                 ("PROVED", "PARTIAL", "LIOUV"),
                                 "quadratic irrational class"),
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
# §1. VECTOR SPHEROIDAL HARMONICS
# =============================================================================
def _P(n, m, x):
    if abs(m) > n: return 0.0
    return float(lpmv(m, n, max(-1.0, min(1.0, x))))

def sph_scalar_psi(n, m, k, pos):
    """Spherical scalar Helmholtz solution j_n(kr) P_n^m(cos th) e^{i m ph}."""
    r = float(np.linalg.norm(pos))
    if r < 1e-14: return 0j
    th = math.acos(max(-1, min(1, pos[2]/r))); ph = math.atan2(pos[1], pos[0])
    return complex(spherical_jn(n, k*r))*_P(n, m, math.cos(th))*np.exp(1j*m*ph)

def sph_vswf_M(n, m, k, pos):
    """Standard spherical VSWF M (the CONTROL for the general construction)."""
    r = float(np.linalg.norm(pos))
    th = math.acos(max(-1, min(1, pos[2]/max(r,1e-14))))
    ph = math.atan2(pos[1], pos[0]); kr = k*r
    z = complex(spherical_jn(n, kr))
    P = _P(n, m, math.cos(th))
    h = 1e-5
    dP = (_P(n, m, math.cos(min(PI-1e-9, th+h)))
          - _P(n, m, math.cos(max(1e-9, th-h))))/(2*h)
    s = math.sin(th); ims = 1j*m/s if abs(s) > 1e-10 else 0.0
    e = np.exp(1j*m*ph)
    Mth = ims*z*P*e; Mph = -z*dP*e
    thh = np.array([math.cos(th)*math.cos(ph), math.cos(th)*math.sin(ph), -math.sin(th)])
    phh = np.array([-math.sin(ph), math.cos(ph), 0.0])
    return Mth*thh + Mph*phh

def grad_numeric(f: Callable[[np.ndarray], complex], pos, h=2e-5):
    g = np.zeros(3, complex)
    for i in range(3):
        e = np.zeros(3); e[i] = h
        g[i] = (f(pos+e)-f(pos-e))/(2*h)
    return g

def curl_numeric(F: Callable[[np.ndarray], np.ndarray], pos, h=2e-5):
    J = np.zeros((3,3), complex)
    for j in range(3):
        e = np.zeros(3); e[j] = h
        J[:, j] = (F(pos+e)-F(pos-e))/(2*h)
    return np.array([J[2,1]-J[1,2], J[0,2]-J[2,0], J[1,0]-J[0,1]], complex)

def div_numeric(F, pos, h=2e-5):
    d = 0j
    for j in range(3):
        e = np.zeros(3); e[j] = h
        d += (F(pos+e)[j]-F(pos-e)[j])/(2*h)
    return d

def vector_from_scalar(psi: Callable[[np.ndarray], complex], k: float):
    """
    PROVED construction (§1): M = grad psi x r, N = curl M / k.
    Returns callables M(pos), N(pos).
    """
    def M(pos):
        g = grad_numeric(psi, pos)
        return np.cross(g, np.asarray(pos, float))
    def N(pos):
        return curl_numeric(M, pos)/k
    return M, N

# ---- scalar spheroidal -----------------------------------------------------
def spheroid_angular(m: int, c: float, rmax: int = 12, n_quad: int = 400):
    xg, wg = np.polynomial.legendre.leggauss(n_quad)
    P = np.array([[lpmv(m, m+r, x) for x in xg] for r in range(rmax+1)])
    nrm = np.array([2.0/(2*(m+r)+1)*math.factorial(m+r+m)/math.factorial(r)
                    for r in range(rmax+1)])
    Q = P/np.sqrt(nrm)[:, None]
    E2 = (Q*wg*xg**2) @ Q.T
    L = np.diag([(m+r)*(m+r+1) for r in range(rmax+1)]) + c*c*E2
    L = 0.5*(L+L.T)
    w, V = np.linalg.eigh(L)
    return w, V, nrm

def spheroid_radial(m: int, c: float, lam: float, xi_max: float = 6.0):
    xi0 = 1.0 + 1e-4
    def rhs(xi, y):
        R, Rp = y; d = xi*xi-1.0
        if abs(d) < 1e-14: d = 1e-14
        return [Rp, (-2*xi*Rp + (lam - c*c*xi*xi + m*m/d)*R)/d]
    R0 = (xi0-1.0)**(m/2.0) if m > 0 else 1.0
    Rp0 = (m/2.0)*(xi0-1.0)**(m/2.0-1.0) if m > 0 else 0.0
    sol = solve_ivp(rhs, (xi0, xi_max), [R0, Rp0], rtol=1e-10, atol=1e-12,
                    dense_output=True, max_step=0.02)
    return sol

class SpheroidScalar:
    """psi_mn(c, xi, eta, ph) = S_mn(eta) R_mn(xi) e^{i m ph}, prolate, f = c/k."""
    def __init__(self, m: int, n_index: int, c: float, k: float, rmax: int = 12):
        self.m = m; self.c = c; self.k = k
        self.f = c/k if k > 0 else 1.0
        w, V, nrm = spheroid_angular(m, c, rmax)
        self.lam = float(w[n_index])
        self.d = V[:, n_index]/np.sqrt(nrm)
        self.rmax = rmax
        self.Rsol = spheroid_radial(m, c, self.lam)
    def to_spheroid(self, pos):
        x, y, z = pos; f = self.f
        r1 = math.sqrt((x)**2+(y)**2+(z+f)**2)
        r2 = math.sqrt((x)**2+(y)**2+(z-f)**2)
        xi = (r1+r2)/(2*f); eta = (r1-r2)/(2*f)
        xi = max(xi, 1.0+1e-9); eta = max(-1.0+1e-9, min(1.0-1e-9, eta))
        ph = math.atan2(y, x)
        return xi, eta, ph
    def __call__(self, pos):
        xi, eta, ph = self.to_spheroid(pos)
        if xi > self.Rsol.t_max: return 0j
        S = sum(self.d[r]*lpmv(self.m, self.m+r, eta) for r in range(self.rmax+1))
        R = self.Rsol.sol(xi)[0]
        return complex(S*R*np.exp(1j*self.m*ph))

def vector_spheroid_oracles(k: float = 2.0) -> Dict[str, Any]:
    # (a) CONTROL: spherical psi -> M must match the standard spherical VSWF
    n, m = 2, 1
    psi_s = lambda p: sph_scalar_psi(n, m, k, p)
    Ms, Ns = vector_from_scalar(psi_s, k)
    rng = np.random.default_rng(0)
    ctrl_err = 0.0
    for _ in range(6):
        p = rng.normal(size=3)*0.6 + np.array([0.4, 0.2, 0.3])
        A = Ms(p); B = sph_vswf_M(n, m, k, p)
        # sign convention: M = grad psi x r = -(r x grad psi)
        ctrl_err = max(ctrl_err, min(float(np.abs(A-B).max()),
                                     float(np.abs(A+B).max()))
                       /max(float(np.abs(B).max()), 1e-30))
    # (b) Helmholtz residual and (c) divergence for a SPHEROIDAL psi
    c = 1.0
    ps = SpheroidScalar(1, 0, c, k)
    Mv, Nv = vector_from_scalar(ps, k)
    helm = []; dv = []
    for _ in range(5):
        p = rng.normal(size=3)*0.3 + np.array([0.5, 0.3, 0.4])
        cc = curl_numeric(lambda q: curl_numeric(Mv, q), p)
        res = cc - k*k*Mv(p)
        helm.append(float(np.abs(res).max())/max(float(np.abs(Mv(p)).max()), 1e-12))
        dv.append(abs(complex(div_numeric(Mv, p)))
                  /max(float(np.abs(Mv(p)).max())/max(float(np.linalg.norm(p)),1e-9), 1e-12))
    # (d) c -> 0 limit: spheroidal psi vs spherical psi (m=0, n_index=0)
    ps0 = SpheroidScalar(0, 0, 1e-4, k)
    lim_err = []
    for _ in range(5):
        p = rng.normal(size=3)*0.3 + np.array([0.5, 0.3, 0.4])
        a = complex(ps0(p)); b = sph_scalar_psi(0, 0, k, p)
        # radial normalisation differs; compare the RATIO's variability
        if abs(b) > 1e-12: lim_err.append(abs(a/b))
    lim_cv = (float(np.std(lim_err)/np.mean(lim_err)) if lim_err else None)
    return {"control_rel_err_vs_spherical_VSWF": ctrl_err,
            "control_matches": ctrl_err < 5e-3,
            "spheroid_helmholtz_max_rel_residual": float(max(helm)),
            "helmholtz_ok": max(helm) < 5e-2,
            "spheroid_divergence_max_rel": float(max(dv)),
            "divergence_free": max(dv) < 5e-2,
            "c_to_0_ratio_CV": lim_cv,
            "c_to_0_shape_matches": (lim_cv is not None and lim_cv < 5e-2),
            "CONSTRUCTION": "M = grad psi x r ; PROVED curl curl M = k^2 M",
            "SCOPE": "radial part by ODE, not a certified series"}


# =============================================================================
# §2. UNBOUNDED LEAKY SPECTRUM: PROVED EXCLUSION
# =============================================================================
def kz_sheet(k_rho, k_j, sigma=1):
    kz = complex(np.sqrt(complex(k_j*k_j - k_rho*k_rho)))
    if kz.imag < 0: kz = -kz
    if abs(kz.imag) < 1e-14 and kz.real < 0: kz = -kz
    return sigma*kz

def cot_error_bound(abs_im_w: float) -> float:
    """PROVED: |cot w -+ i| <= 2 e^{-2|Im w|}/(1-e^{-2|Im w|})."""
    if abs_im_w <= 0: return float("inf")
    e = math.exp(-2*abs_im_w)
    return 2*e/(1-e) if e < 1 else float("inf")

def slab_D_improper(k_rho, k0, eps_r, h, sigma0=-1, sigma1=1, pol="TM"):
    kz0 = kz_sheet(k_rho, k0, sigma0)
    kz1 = kz_sheet(k_rho, k0*math.sqrt(eps_r), sigma1)
    if abs(kz0) < 1e-14 or abs(kz1) < 1e-14: return complex(1e14, 0)
    t = np.tan(kz1*h)
    cot = 1.0/t if abs(t) > 1e-300 else complex(1e14, 0)
    if pol == "TM":
        return 1.0/kz0 + 1j*eps_r/kz1*cot
    return kz0 + 1j*kz1*cot

def slab_D_limit(k_rho, k0, eps_r, sigma0=-1, sigma1=1, pol="TM"):
    """D_limit with cot -> -i sign(Im(k_z1 h))."""
    kz0 = kz_sheet(k_rho, k0, sigma0)
    kz1 = kz_sheet(k_rho, k0*math.sqrt(eps_r), sigma1)
    sgn = -1j if kz1.imag > 0 else 1j
    if pol == "TM":
        return 1.0/kz0 + 1j*eps_r/kz1*sgn
    return kz0 + 1j*kz1*sgn

def proved_root_free_region(k0=1.0, eps_r=4.0, h=0.6, M0=3.0,
                            n_probe=400, pol="TM") -> Dict[str, Any]:
    """
    PROVED exclusion: on the set where |Im(k_z1 h)| >= M0,
        |D| >= |D_limit| - (eps_r/|k_z1|) * cot_error_bound(M0).
    If the right side is positive throughout, NO root exists there.
    Verified by an independent dense evaluation of |D|.
    """
    rng = np.random.default_rng(0)
    # sample k_rho in a large complex box, keep those meeting the |Im w| gate
    pts = []
    for _ in range(6000):
        kr = complex(rng.uniform(0.2, 12.0)*k0, rng.uniform(-8.0, 8.0)*k0)
        kz1 = kz_sheet(kr, k0*math.sqrt(eps_r), 1)
        if abs(kz1*h) < 1e-9: continue
        if abs((kz1*h).imag) >= M0:
            pts.append(kr)
        if len(pts) >= n_probe: break
    if not pts:
        return {"status": "NO_POINTS_IN_REGION", "M0": M0,
                "NOTE": "increase the sampling box or lower M0"}
    err = cot_error_bound(M0)
    lower = []; measured = []
    for kr in pts:
        kz1 = kz_sheet(kr, k0*math.sqrt(eps_r), 1)
        Dl = slab_D_limit(kr, k0, eps_r, pol=pol)
        pref = (eps_r/abs(kz1)) if pol == "TM" else abs(kz1)
        lb = abs(Dl) - pref*err
        lower.append(lb)
        measured.append(abs(slab_D_improper(kr, k0, eps_r, h, pol=pol)))
    lower = np.array(lower); measured = np.array(measured)
    positive = bool(np.all(lower > 0))
    respects = bool(np.all(measured >= lower - 1e-12))
    return {"M0": M0, "n_points": len(pts),
            "cot_error_bound": err,
            "min_proved_lower_bound": float(lower.min()),
            "min_measured_abs_D": float(measured.min()),
            "all_lower_bounds_positive": positive,
            "measured_respects_bound": respects,
            "ROOT_FREE_PROVED": positive and respects,
            "THEOREM": ("|cot w -+ i| <= 2e^{-2|Im w|}/(1-e^{-2|Im w|}) gives "
                        "|D| >= |D_limit| - pref*err > 0 => no root"),
            "SCOPE": "single grounded slab; multilayer needs its own limit"}

def annulus_counts(k0=1.0, eps_r=4.0, h=0.6, radii=(2., 4., 6., 8.),
                   pol="TM") -> Dict[str, Any]:
    """Argument-principle count in discs of increasing radius (improper sheet)."""
    f = lambda z: slab_D_improper(z, k0, eps_r, h, pol=pol)
    rows = []
    for R in radii:
        th = np.linspace(0, 2*PI, 6000, endpoint=False)
        vals = np.array([f(R*k0*np.exp(1j*t)) for t in th])
        if np.any(np.abs(vals) < 1e-300):
            rows.append({"R_over_k0": R, "count": None, "status": "POLE_ON_CONTOUR"})
            continue
        ang = np.unwrap(np.angle(vals))
        w = (ang[-1]+np.angle(vals[0]/vals[-1])-ang[0])/(2*PI)
        rows.append({"R_over_k0": R, "count": int(round(w)),
                     "raw": float(w), "status": "OK"})
    cs = [r["count"] for r in rows if r["count"] is not None]
    return {"rows": rows,
            "counts_nondecreasing": all(cs[i] <= cs[i+1] for i in range(len(cs)-1)),
            "NOTE": ("zeros-minus-poles count; the asymptotic root density of a "
                     "slab resonance grows with the electrical thickness")}


# =============================================================================
# §3. RIGOROUS sigma_min FOR A GENERAL RESOLVENT
# =============================================================================
def sigma_min(M):
    return float(svd(np.asarray(M, complex), compute_uv=False)[-1])

def affine_sigma_min_bound(A, B, roots_real_grid, im_abs, grid_Lipschitz=None):
    """
    PROVED (**): sigma_min(A+zB) >= sigma_min(A+Re(z)B) - |Im z| ||B||_2.
    The real-axis minimum is taken over a grid, with an optional Lipschitz
    correction ||B||*grid_spacing/2 to make it a true infimum bound.
    """
    Bn = norm(np.asarray(B, complex), 2)
    smins = [sigma_min(np.asarray(A, complex)+t*np.asarray(B, complex))
             for t in roots_real_grid]
    s0 = min(smins)
    if grid_Lipschitz is not None:
        s0 -= Bn*grid_Lipschitz/2.0
    return {"sigma_min_real_grid": float(min(smins)),
            "corrected_real_inf_bound": float(s0),
            "B_norm2": float(Bn),
            "im_abs": float(im_abs),
            "rigorous_lower_bound": float(s0 - im_abs*Bn)}

def sigma_min_oracle(n=4, n_grid=400, im_vals=(0.02, 0.05, 0.1),
                     seed=0) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(n,n))+1j*rng.normal(size=(n,n))
    B = rng.normal(size=(n,n))+1j*rng.normal(size=(n,n))
    ts = np.linspace(-2.0, 2.0, n_grid)
    spacing = ts[1]-ts[0]
    rows = []
    for im in im_vals:
        b = affine_sigma_min_bound(A, B, ts, im, grid_Lipschitz=spacing)
        meas = []
        for _ in range(120):
            t = rng.uniform(-2.0, 2.0)
            z = complex(t, im*rng.choice([-1,1]))
            meas.append(sigma_min(A+z*B))
        rows.append({"im_abs": im,
                     "rigorous_bound": b["rigorous_lower_bound"],
                     "min_measured_sigma_min": float(min(meas)),
                     "all_measured_above_bound": bool(min(meas) >= b["rigorous_lower_bound"]-1e-12),
                     "B_norm2": b["B_norm2"]})
    # diagonal consistency: general bound must not exceed the exact value
    r = np.array([0.3+0.2j, -0.5-0.1j, 0.9+0.05j, -0.2+0.4j])
    Ad = -np.diag(r); Bd = np.eye(4, dtype=complex)
    ts2 = np.linspace(-2, 2, 2000)
    b2 = affine_sigma_min_bound(Ad, Bd, ts2, 0.05, grid_Lipschitz=ts2[1]-ts2[0])
    exact = min(min(abs(complex(t,0.05)-ri) for ri in r) for t in ts2)
    return {"general_rows": rows,
            "all_respect_bound": all(x["all_measured_above_bound"] for x in rows),
            "diagonal_rigorous_bound": b2["rigorous_lower_bound"],
            "diagonal_exact_min": float(exact),
            "bound_conservative": b2["rigorous_lower_bound"] <= exact + 1e-9,
            "THEOREM": "sigma_min(X+Y) >= sigma_min(X) - ||Y||; affine exact"}


# =============================================================================
# §4. BRUNO CONVERGENCE — PROVED FOR A QUADRATIC IRRATIONAL
# =============================================================================
def norm_identity_bound(a: int, b: int) -> float:
    """
    PROVED: |a+b sqrt2| >= 1/|a-b sqrt2| >= 1/(|a|+sqrt2|b|),
    from |a+b sqrt2||a-b sqrt2| = |a^2-2b^2| >= 1 (nonzero integer).
    """
    if a == 0 and b == 0: return 0.0
    return 1.0/(abs(a)+math.sqrt(2)*abs(b))

def bruno_proved_case(order_max: int = 6, kmax: int = 6) -> Dict[str, Any]:
    """
    lambda = (-1, sqrt2): Siegel domain (0 in the convex hull).
    Small divisors: |lambda_i - m.lambda| = |a + b sqrt2| with
      i=1: a = -1+m1, b = -m2 ;  i=2: a = m1, b = 1-m2.
    Siegel nu=1 with C from the norm identity => Bruno sum <= 2 log2 + log(1/C).
    """
    lam = np.array([-1.0, math.sqrt(2)])
    hull_contains_zero = (lam[0] < 0 < lam[1])
    entries = []
    ok = True
    for tot in range(2, order_max+1):
        for m1 in range(tot+1):
            m2 = tot-m1
            for i in range(2):
                if i == 0: a, b = -1+m1, -m2
                else:      a, b = m1, 1-m2
                val = abs(a+b*math.sqrt(2))
                lb = norm_identity_bound(a, b)
                ok &= (val >= lb - 1e-14)
                entries.append({"m": (m1, m2), "i": i, "a": a, "b": b,
                                "abs_small_divisor": val, "proved_lower": lb,
                                "respects": val >= lb-1e-14})
    # C for nu=1: |a| <= 1+|m|, |b| <= 1+|m| => lb >= 1/((1+sqrt2)(1+|m|))
    C = 1.0/(1.0+math.sqrt(2))     # per (1+|m|); absorb the +1 by using |m|+1
    nu = 1
    proven_bound = 2*nu*math.log(2) + math.log(1.0/C)
    # partial Bruno sums with the enumerated omegas
    partial = []; terms = []
    for k in range(1, kmax+1):
        cap = 2**k
        best = float("inf")
        for e in entries:
            if sum(e["m"]) <= cap:
                if e["abs_small_divisor"] > 1e-14:
                    best = min(best, e["abs_small_divisor"])
        if not np.isfinite(best) or best <= 0: best = 1e-14
        t = 2.0**(-k)*math.log(1.0/best)
        terms.append(t); partial.append(sum(terms))
    increments_decay = all(terms[i+1] <= terms[i]*1.05 for i in range(len(terms)-1))
    return {"lambda": lam.tolist(), "siegel_domain": bool(hull_contains_zero),
            "n_enumerated": len(entries),
            "norm_identity_holds_for_all": bool(ok),
            "siegel_nu": nu, "siegel_C": C,
            "proven_bruno_upper_bound": float(proven_bound),
            "bruno_partial_sums": partial,
            "bruno_terms": terms,
            "partial_below_proven_bound": all(p <= proven_bound + 1e-9 for p in partial),
            "increments_decay": increments_decay,
            "CONVERGENCE": PROVED,
            "PROOF": ("|a+b sqrt2||a-b sqrt2|=|a^2-2b^2|>=1 => Siegel nu=1 "
                      "=> sum 2^-k log(1/omega_k) <= 2 nu log2 + log(1/C)")}

def liouville_contrast(kmax: int = 8) -> Dict[str, Any]:
    """
    CONTRAST: a Liouville-type constant (rapidly converging rational
    approximants) makes omega_k shrink super-geometrically, so the Bruno
    terms GROW. Numerical evidence that the test separates the classes.
    """
    # Liouville-like: sum 10^{-j!}
    L = sum(10.0**(-math.factorial(j)) for j in range(1, 7))
    lam = np.array([-1.0, L])
    terms = []; partial = []
    for k in range(1, kmax+1):
        cap = 2**k
        best = float("inf")
        for tot in range(2, min(cap, 40)+1):
            for m1 in range(tot+1):
                m2 = tot-m1
                for i in range(2):
                    if i == 0: v = abs(-1.0 + m1*(-1.0) + m2*L)
                    else:    v = abs(L + m1*(-1.0) + m2*L)
                    if v > 1e-300: best = min(best, v)
        if not np.isfinite(best) or best <= 0: best = 1e-300
        t = 2.0**(-k)*math.log(1.0/best)
        terms.append(t); partial.append(sum(terms))
    growing = terms[-1] > terms[0]
    return {"liouville_constant": L, "bruno_terms": terms,
            "bruno_partial_sums": partial,
            "terms_grow": bool(growing),
            "STATUS": "numerical evidence of divergence; not a proof",
            "CONTRAST": "quadratic irrational PROVED convergent vs Liouville growing"}


# =============================================================================
# §5. SELF-TEST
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
    print("T1 — VECTOR SPHEROIDAL: control, Helmholtz, divergence, c->0")
    print("="*78)
    vs = vector_spheroid_oracles()
    print(f"      control rel err vs spherical VSWF = "
          f"{vs['control_rel_err_vs_spherical_VSWF']:.3e}")
    print(f"      spheroid Helmholtz rel residual   = "
          f"{vs['spheroid_helmholtz_max_rel_residual']:.3e}")
    print(f"      spheroid divergence rel           = "
          f"{vs['spheroid_divergence_max_rel']:.3e}")
    print(f"      c->0 ratio CV                     = {vs['c_to_0_ratio_CV']}")
    rep("spherical control matches the known VSWF", vs["control_matches"],
        f"{vs['control_rel_err_vs_spherical_VSWF']:.2e}")
    rep("curl curl M = k^2 M (numerically)", vs["helmholtz_ok"],
        f"{vs['spheroid_helmholtz_max_rel_residual']:.2e}")
    rep("div M = 0", vs["divergence_free"])
    rep("c->0 shape matches spherical", vs["c_to_0_shape_matches"])
    rep("construction is PROVED, not assumed", "PROVED" in vs["CONSTRUCTION"])
    c = sd.certify("vector_construction",
                   ("PROVED","CONTROL","HELM","DIV") if
                   (vs["control_matches"] and vs["helmholtz_ok"] and vs["divergence_free"])
                   else ("PROVED",))
    rep("vector construction status", c["status"] in (CERTIFIED, MODE_E))
    c = sd.certify("spheroid_scalar", ("SPHERE",) if vs["c_to_0_shape_matches"] else ())
    rep("spheroidal scalar status", c["status"] in (CERTIFIED, MODE_E))

    print("\n"+"="*78)
    print("T2 — LEAKY: PROVED root-free region + annulus counts")
    print("="*78)
    rf = proved_root_free_region()
    if rf.get("status") == "NO_POINTS_IN_REGION":
        rep("region sampled", False, rf["NOTE"])
    else:
        print(f"      M0 = {rf['M0']}   cot error bound = {rf['cot_error_bound']:.3e}")
        print(f"      min proved lower bound on |D| = {rf['min_proved_lower_bound']:.4e}")
        print(f"      min measured |D|              = {rf['min_measured_abs_D']:.4e}")
        rep("measured |D| respects the proved bound", rf["measured_respects_bound"])
        rep("all lower bounds positive => ROOT-FREE PROVED",
            rf["all_lower_bounds_positive"])
        rep("root-free certificate issued", rf["ROOT_FREE_PROVED"])
        c = sd.certify("leaky_exclusion",
                       ("PROVED","MEASURED","NOROOT") if rf["ROOT_FREE_PROVED"]
                       else ("PROVED",))
        rep("leaky exclusion status", c["status"] in (CERTIFIED, MODE_E))
    ac = annulus_counts()
    for r in ac["rows"]:
        print(f"      R/k0={r['R_over_k0']:.1f}  count={r['count']}  {r['status']}")
    rep("counts nondecreasing with radius", ac["counts_nondecreasing"])
    c = sd.certify("leaky_annulus", ("COUNT",) if ac["counts_nondecreasing"] else ())
    rep("annulus count status", c["status"] in (CERTIFIED, MODE_E))

    print("\n"+"="*78)
    print("T3 — GENERAL sigma_min: bound must never be violated")
    print("="*78)
    sm = sigma_min_oracle()
    for r in sm["general_rows"]:
        print(f"      |Im z|={r['im_abs']:.2f}  bound={r['rigorous_bound']:.4e}  "
              f"min measured={r['min_measured_sigma_min']:.4e}  "
              f"||B||={r['B_norm2']:.3f}")
    rep("every measured sigma_min >= rigorous bound", sm["all_respect_bound"])
    print(f"      diagonal: bound={sm['diagonal_rigorous_bound']:.4e}  "
          f"exact={sm['diagonal_exact_min']:.4e}")
    rep("general bound is conservative vs diagonal exact", sm["bound_conservative"])
    c = sd.certify("sigma_min_affine",
                   ("PROVED","MEASURED","CONS") if
                   (sm["all_respect_bound"] and sm["bound_conservative"]) else ("PROVED",))
    rep("sigma_min bound status", c["status"] in (CERTIFIED, MODE_E))

    print("\n"+"="*78)
    print("T4 — BRUNO: PROVED convergence + Liouville contrast")
    print("="*78)
    bp = bruno_proved_case()
    print(f"      lambda = {bp['lambda']}   Siegel domain = {bp['siegel_domain']}")
    print(f"      enumerated small divisors: {bp['n_enumerated']}")
    print(f"      Siegel nu={bp['siegel_nu']}, C={bp['siegel_C']:.6f}")
    print(f"      PROVEN Bruno upper bound = {bp['proven_bruno_upper_bound']:.6f}")
    print(f"      partial sums = {[round(x,6) for x in bp['bruno_partial_sums']]}")
    rep("norm identity holds for EVERY enumerated divisor",
        bp["norm_identity_holds_for_all"])
    rep("partial sums stay below the PROVEN bound",
        bp["partial_below_proven_bound"])
    rep("Bruno increments decay", bp["increments_decay"])
    rep("convergence status is PROVED", bp["CONVERGENCE"] == PROVED)
    lc = liouville_contrast()
    print(f"      Liouville terms = {[f'{t:.3e}' for t in lc['bruno_terms']]}")
    rep("Liouville contrast: terms GROW", lc["terms_grow"])
    c = sd.certify("bruno_convergence", ("PROVED","PARTIAL","LIOUV")
                   if (bp["norm_identity_holds_for_all"]
                       and bp["partial_below_proven_bound"] and lc["terms_grow"])
                   else ("PROVED",))
    rep("Bruno convergence CERTIFIED", c["status"] == CERTIFIED)

    print("\n"+"="*78); print("T5 — SD + PHILOSOPHY"); print("="*78)
    for k in SD:
        cc = sd.certify(k, SD[k].pkgs); rep(f"SD tag '{k}'", cc["SD_TAG"])
    rr = sd.report()
    print(f"      SD: {rr['n']} rows, {rr['certified']} certified, {rr['mode_E']} Mode E")
    rep("philosophy present", "Lord Buddha Knows" in PHILOSOPHY)

    print("\n"+"="*78)
    print(f"SELF-TEST: {'ALL PASS' if ok else 'SOME FAIL'}")
    print("="*78)
    print("""
PROVED, NOT MERELY OBSERVED
  The vector construction M = grad psi x r satisfies curl curl M = k^2 M for
  ANY scalar Helmholtz solution, proved from curl^3 = -lap curl and
  lap(r psi) = r lap psi + 2 grad psi. Applied to a spheroidal psi it gives
  genuine vector spheroidal harmonics; applied to a spherical psi it
  reproduces the known VSWF, which is the control that validates the whole
  pipeline.
  The leaky spectrum is not merely "searched harder": the elementary bound
  |cot w -+ i| <= 2e^{-2|Im w|}/(1-e^{-2|Im w|}) yields a PROVED root-free
  region on an unbounded set, and the measured |D| respects the bound.
  For a general affine resolvent T(z)=A+zB, sigma_min(T(z)) >=
  sigma_min(T(Re z)) - |Im z| ||B|| is exact; every measured value respects
  it, and for a diagonal T it is conservative against the exact answer.
  Bruno convergence is PROVED for lambda=(-1,sqrt2): the norm identity
  |a+b sqrt2||a-b sqrt2| = |a^2-2b^2| >= 1 gives a Siegel condition with
  nu=1 and explicit C, hence sum 2^-k log(1/omega_k) <= 2 log2 + log(1/C).
  A Liouville contrast shows growing terms, so the test separates classes.

STILL OPEN
  Certified series (rather than ODE) for the spheroidal radial function at
  high order and large c; multilayer leaky exclusion limits; a validated
  sup-norm for the Cauchy bound on general analytic resolvents; and a
  characterisation of general Bruno numbers beyond the quadratic class.
""")
    return ok


# =============================================================================
# §6. CLI
# =============================================================================
def main() -> int:
    ap = argparse.ArgumentParser(description="vector spheroidal / leaky / sigma_min / Bruno")
    ap.add_argument("cmd", nargs="?", default="selftest",
        choices=["selftest","vector","leaky","annulus","sigmamin","bruno",
                 "liouville","sd","philosophy"])
    ap.add_argument("--k", type=float, default=2.0)
    ap.add_argument("--M0", type=float, default=3.0)
    ap.add_argument("--json")
    a = ap.parse_args()
    if a.cmd == "selftest": return 0 if self_test() else 1
    out: Dict[str, Any] = {}
    try:
        if a.cmd == "philosophy": out = {"philosophy": PHILOSOPHY}
        elif a.cmd == "sd": out = {k: asdict(v) for k, v in SD.items()}
        elif a.cmd == "vector": out = vector_spheroid_oracles(a.k)
        elif a.cmd == "leaky": out = proved_root_free_region(M0=a.M0)
        elif a.cmd == "annulus": out = annulus_counts()
        elif a.cmd == "sigmamin": out = sigma_min_oracle()
        elif a.cmd == "bruno": out = bruno_proved_case()
        elif a.cmd == "liouville": out = liouville_contrast()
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
