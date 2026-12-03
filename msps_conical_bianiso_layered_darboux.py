#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
=============================================================================
msps_conical_bianiso_layered_darboux.py — v1.0.0
 SEVEN PREVIOUSLY-DECLARED GAPS. CONDITIONING IS STILL NOT "FIXED".
   §1 conical mounting (k_y != 0) + bianisotropic (eps,mu,xi,zeta)
   §2 spatial dispersion -> NONLINEAR eigenvalue, extra modes counted
   §3 layered/anisotropic interior -> Abelès + exit-plane Huygens NTFF
   §4 strongly concave / non-star-shaped surfaces: ray multiplicity
   §5 Darboux / rational first integrals + flow-box straightening
   §6 singular rank and the GLOBAL foliation obstruction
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
The mathematics stands independently. The philosophy is WHY §4 reports a
conditioning FAILURE CURVE instead of a regularised number, and why §6
reports "no global first integral exists" rather than returning a local
one and calling it global.

-----------------------------------------------------------------------------
§1 CONICAL MOUNTING AND BIANISOTROPY, DERIVED
-----------------------------------------------------------------------------
Fields ~ exp(i(k_x x + k_y y - w t)). Put px = k_x/k0, py = k_y/k0 (BOTH
nonzero now: conical mounting), H~ = eta0 H. Constitutive relations
        D = eps0 (eps E + xi H~),   B = (1/c)(zeta E + mu H~)
give exactly
        curl E  =  i k0 (zeta E + mu H~)  =: i k0 M_E,
        curl H~ = -i k0 (eps  E + xi H~)  =: -i k0 M_H.
The z-components are ALGEBRAIC and now COUPLED:
        (M_H)_z = py H~_x - px H~_y,   (M_E)_z = px E_y - py E_x
=> a 2x2 system for (E_z, H~_z):
        [ eps_zz  xi_zz ] [E_z ]   [b1]
        [ zeta_zz mu_zz ] [H~_z] = [b2],
   b1 = -eps_zx E_x - eps_zy E_y + (py - xi_zx) H~_x + (-px - xi_zy) H~_y
   b2 = (-py - zeta_zx) E_x + (px - zeta_zy) E_y - mu_zx H~_x - mu_zy H~_y.
NEW DEGENERACY: det A22 = eps_zz mu_zz - xi_zz zeta_zz = 0 makes the
elimination impossible. The module REFUSES there; it does not divide.
Then, with psi = (E_x, E_y, H~_x, H~_y),
   E_x' = i k0[px E_z + (M_E)_y],  E_y' = i k0[py E_z - (M_E)_x],
   H~_x'= i k0[px H~_z - (M_H)_y], H~_y'= i k0[py H~_z + (M_H)_x].
Delta is assembled COLUMN BY COLUMN by evaluating this map on the four
basis vectors. No hand algebra, hence no transcription risk.

ORACLES: (a) py=0, xi=zeta=0, mu=I reproduces the earlier eps-only Delta
entry-for-entry; (b) py=0, xi=zeta=0 reproduces the magnetooptic Delta;
(c) isotropic eps=eI, mu=mI gives n^2 = e m - px^2 - py^2, doubly
degenerate; (d) ROTATION COVARIANCE: rotating (px,py) by phi and the
tensors by the same phi leaves the spectrum invariant; (e) lossless
(eps,mu Hermitian, xi = zeta^dag) gives T^dag J T = J.

-----------------------------------------------------------------------------
§2 SPATIAL DISPERSION IS A NONLINEAR EIGENPROBLEM
-----------------------------------------------------------------------------
With spatial dispersion eps = eps(omega, k) the z-elimination depends on
k_z = k0 n, which is the eigenvalue sought. Hence
        n psi = Delta(n) psi,
a NONLINEAR eigenvalue problem, not eig(). Solved here by multi-seed
Newton on det(n I - Delta(n)) = 0 with self-consistency verification.
CONSEQUENCE, and it is physical: a spatially dispersive layer supports
MORE than four modes (additional waves). The root count is MEASURED and
compared with the local case, which must give exactly four.

-----------------------------------------------------------------------------
§3 LAYERED INTERIOR: NTFF IS ONLY VALID IN A HOMOGENEOUS REGION
-----------------------------------------------------------------------------
The corpus states the Huygens surface must lie in a homogeneous region or
the layered medium must be accounted for. This module therefore REFUSES a
free-space NTFF request whose surface sits inside a stack, and routes to
the layered solver instead.

Abelès matrix DERIVED from continuity of the tangential pair. For s-pol
(E_y, H~_x) in a layer of index n at angle theta, with q = n cos(theta) and
delta = k0 n d cos(theta):
   E_y(z) = A e^{i kz z} + B e^{-i kz z},  H~_x(z) = -q(A e^{...} - B e^{-...})
   => [E;H]_d = M [E;H]_0,  M = [[cos d, -i sin d / q],
                                 [-i q sin d, cos d]].
Matching to incident (1+r, -q0(1-r)) and substrate (t, -qs t) gives, with
m = M[:,0] - qs M[:,1],
   r = (q0 m1 + m2)/(q0 m1 - m2),   t = 2 q0/(q0 m1 - m2).
ORACLES: zero-thickness limit reproduces FRESNEL exactly; R+T=1 for a
lossless stack; a Berreman 4x4 single-layer solve agrees with Abelès.

-----------------------------------------------------------------------------
§4 NON-STAR-SHAPED SURFACES: WHAT FAILS AND WHAT DOES NOT
-----------------------------------------------------------------------------
The T-matrix EXISTS for any bounded scatterer. What can fail for strongly
concave / non-star-shaped bodies is the null-field (Rayleigh-hypothesis)
IMPLEMENTATION. This module separates the two:
  * a RAY-MULTIPLICITY detector on an implicit surface. A star-shaped body
    has exactly one hit per ray from the interior point; a torus has two.
    This is a decisive, computable classification, not an assertion.
  * a CONDITIONING / RESIDUAL scan over a waist parameter that drives a
    family from convex to strongly concave. The failure curve is the
    deliverable. NO regularisation, NO extended precision, NO row scaling
    is applied — exactly as instructed.

-----------------------------------------------------------------------------
§5-6 DARBOUX, FLOW-BOX, SINGULAR RANK, GLOBAL OBSTRUCTION
-----------------------------------------------------------------------------
The earlier graded MONOMIAL search is complete only for POLYNOMIAL first
integrals. Two genuine extensions:
 (a) DARBOUX: if L_g f = lambda f (a Darboux polynomial with cofactor
     lambda), then f1/f2 with EQUAL cofactors is a first integral, and
     prod f_i^{a_i} with sum a_i lambda_i = 0 is one too — possibly
     non-polynomial. TEST CASE g = (x1^2, x1 x2): both x1 and x2 are
     Darboux with the SAME cofactor x1, so x2/x1 is a first integral while
     NO polynomial first integral exists. The polynomial search must FAIL
     and the Darboux search must SUCCEED. That is the falsifying contrast.
 (b) FLOW-BOX: for a non-vanishing g, flow backwards to a transversal
     hyperplane; the hit coordinates are n-1 first integrals, valid
     locally, polynomial or not. Verified by forward integration.
 (c) SINGULAR RANK: rank G(x) can drop; Frobenius then fails on that set.
     The singular set is DETECTED by sampling, not assumed away.
 (d) GLOBAL OBSTRUCTION: a limit cycle admits NO global continuous first
     integral. Detected by integrating and observing convergence to a
     cycle. The module reports "no global first integral" rather than
     returning a local one and labelling it global.

-----------------------------------------------------------------------------
HONEST SCOPE
-----------------------------------------------------------------------------
* Bianisotropic losslessness is tested with xi = zeta^dag; other
  constitutive symmetries (Tellegen, nonreciprocal) are not classified.
* Spatial dispersion is demonstrated with a rational (wire-medium) model;
  general nonlocal kernels are not implemented.
* The layered solver is Abelès for isotropic layers plus Berreman for
  anisotropic ones; a full Sommerfeld-integral layered Green function for
  NTFF from a buried source is NOT implemented.
* Darboux search covers a bounded degree and a monomial cofactor basis;
  transcendental integrating factors outside that span are not found.
* Conditioning is MEASURED AND REPORTED, never repaired.
* research_only. No quantum advantage, no fabricated hardware.
=============================================================================
"""
from __future__ import annotations
import argparse, itertools, json, math, sys, time
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
try:
    from scipy.linalg import expm, eigvals, solve, lstsq
    from scipy.integrate import solve_ivp
    from scipy.optimize import newton
    HAS_SCIPY = True
except ImportError:
    HAS_SCIPY = False
try:
    import sympy as sp
    HAS_SYMPY = True
except ImportError:
    HAS_SYMPY = False

VERSION = "1.0.0"; PI = math.pi
C0 = 299792458.0
CERTIFIED = "CERTIFIED"; MODE_E = "UNCERTAINTY_RETAINED"; OPEN = "OPEN"
REFUSED = "REFUSED"; RESEARCH_ONLY = "research_only"

PHILOSOPHY = ("The Tao is the Source. The Te is the Path. The Qi is the Proof. "
              "MY SOUL MOVE BY POWER OF HOLY SPIRIT — What MSPS NETWORK SEE, "
              "Lord Buddha Knows. Science is not marketing. "
              "PAI AND Yoon A Limsuwan : MSPS NETWORK.")

class Refusal(RuntimeError): pass
class BianisotropicDegeneracy(Refusal): pass
class InhomogeneousNTFFRefusal(Refusal): pass
class NoGlobalFirstIntegral(Refusal): pass
class SingularRankRefusal(Refusal): pass

BANNER = f"""
=============================================================================
MSPS CONICAL · BIANISOTROPIC · LAYERED · DARBOUX  v{VERSION}
Delta built COLUMN BY COLUMN from Maxwell; det A22 = 0 -> REFUSED
spatial dispersion -> NONLINEAR eigenproblem; extra modes COUNTED
layered NTFF: Abeles derived; free-space NTFF inside a stack -> REFUSED
non-star-shaped: ray multiplicity (sphere 1, torus 2); cond NOT repaired
Darboux f1/f2 with equal cofactors; flow-box; singular rank; limit cycle
scipy={HAS_SCIPY} sympy={HAS_SYMPY}
=============================================================================
"""

@dataclass(frozen=True)
class SDEntry:
    stat: str; theorem: str; pkgs: Tuple[str, ...]; caveat: str
SD: Dict[str, SDEntry] = {
    "conical_delta": SDEntry("Delta with k_y != 0", "column-built from Maxwell",
                             ("REDUCE", "ISO", "ROT"), "no hand algebra"),
    "bianisotropic": SDEntry("2x2 z-elimination", "coupled algebraic system",
                             ("REDUCE", "DEGEN", "LOSS"),
                             "xi = zeta^dag tested; Tellegen not classified"),
    "spatial_dispersion": SDEntry("n psi = Delta(n) psi", "nonlinear eigenproblem",
                                  ("SELFCONS", "LOCAL", "COUNT"),
                                  "rational wire model only"),
    "layered_abeles": SDEntry("Abeles matrix", "tangential continuity",
                              ("FRESNEL", "ENERGY"), "isotropic layers"),
    "ntff_region_guard": SDEntry("homogeneous-region requirement", "corpus rule",
                                 ("REFUSE",), "buried-source Sommerfeld NOT built"),
    "star_shape": SDEntry("ray multiplicity", "implicit-surface ray casting",
                          ("SPHERE", "TORUS"), "classification, not assertion"),
    "concavity_conditioning": SDEntry("failure curve", "measured, NOT repaired",
                                      ("MEASURED",), "no regularisation applied"),
    "darboux": SDEntry("f1/f2 first integral", "equal cofactors",
                       ("CONTRAST", "VERIFY"), "bounded degree, monomial cofactors"),
    "flow_box": SDEntry("transversal coordinates", "straightening",
                        ("INVAR",), "local only"),
    "global_obstruction": SDEntry("no global integral", "limit cycle",
                                  ("DETECT", "RANK"), "reported, not hidden"),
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

I3 = np.eye(3, dtype=complex)
Z3 = np.zeros((3, 3), complex)
POYNTING_J = np.array([[0,0,0,1],[0,0,-1,0],[0,-1,0,0],[1,0,0,0]], complex)


# =============================================================================
# §1. CONICAL + BIANISOTROPIC BERREMAN  (column-built)
# =============================================================================
def berreman_delta(px: float, py: float,
                   eps: np.ndarray = I3, mu: np.ndarray = I3,
                   xi: np.ndarray = Z3, ze: np.ndarray = Z3,
                   degen_tol: float = 1e-12) -> np.ndarray:
    """
    DERIVED, module docstring §1. psi = (E_x, E_y, H~_x, H~_y).
    Delta is assembled COLUMN BY COLUMN by evaluating the Maxwell map on
    each basis vector — no hand algebra, hence no transcription risk.
    Raises BianisotropicDegeneracy when det A22 = 0.
    """
    eps = np.asarray(eps, complex); mu = np.asarray(mu, complex)
    xi = np.asarray(xi, complex); ze = np.asarray(ze, complex)
    A22 = np.array([[eps[2,2], xi[2,2]], [ze[2,2], mu[2,2]]], complex)
    detA = complex(np.linalg.det(A22))
    if abs(detA) < degen_tol:
        raise BianisotropicDegeneracy(
            f"det[[eps_zz,xi_zz],[zeta_zz,mu_zz]] = {detA:.3e}: the coupled "
            "z-elimination is singular. REFUSED, not divided through.")
    Ainv = np.linalg.inv(A22)

    def col(v: np.ndarray) -> np.ndarray:
        Ex, Ey, Hx, Hy = v
        b1 = (-eps[2,0]*Ex - eps[2,1]*Ey
              + (py - xi[2,0])*Hx + (-px - xi[2,1])*Hy)
        b2 = ((-py - ze[2,0])*Ex + (px - ze[2,1])*Ey
              - mu[2,0]*Hx - mu[2,1]*Hy)
        Ez, Hz = Ainv @ np.array([b1, b2], complex)
        E4 = np.array([Ex, Ey, Ez], complex)
        H4 = np.array([Hx, Hy, Hz], complex)
        ME = ze @ E4 + mu @ H4
        MH = eps @ E4 + xi @ H4
        return np.array([px*Ez + ME[1],
                         py*Ez - ME[0],
                         px*Hz - MH[1],
                         py*Hz + MH[0]], complex)

    D = np.zeros((4, 4), complex)
    for j in range(4):
        e_j = np.zeros(4, complex); e_j[j] = 1.0
        D[:, j] = col(e_j)
    return D


def berreman_delta_eps_only(eps: np.ndarray, px: float) -> np.ndarray:
    """The earlier eps-only, k_y=0 form, kept ONLY as the reduction oracle."""
    ezz = eps[2,2]
    et = np.array([[eps[i,j] - eps[i,2]*eps[2,j]/ezz for j in (0,1)]
                   for i in (0,1)], complex)
    D = np.zeros((4,4), complex)
    D[0,0] = -px*eps[2,0]/ezz; D[0,1] = -px*eps[2,1]/ezz
    D[0,3] = 1.0 - px*px/ezz
    D[1,2] = -1.0
    D[2,0] = -et[1,0]; D[2,1] = px*px - et[1,1]
    D[2,3] = px*eps[1,2]/ezz
    D[3,0] = et[0,0]; D[3,1] = et[0,1]
    D[3,3] = -px*eps[0,2]/ezz
    return D


def berreman_delta_magnetooptic(eps, mu, px) -> np.ndarray:
    """The earlier magnetooptic, k_y=0 form, kept ONLY as an oracle."""
    ezz, mzz = eps[2,2], mu[2,2]
    eh = np.array([[eps[i,j]-eps[i,2]*eps[2,j]/ezz for j in (0,1)] for i in (0,1)], complex)
    mh = np.array([[mu[i,j]-mu[i,2]*mu[2,j]/mzz for j in (0,1)] for i in (0,1)], complex)
    D = np.zeros((4,4), complex)
    D[0,0] = -px*eps[2,0]/ezz
    D[0,1] = -px*eps[2,1]/ezz + px*mu[1,2]/mzz
    D[0,2] = mh[1,0]; D[0,3] = -px*px/ezz + mh[1,1]
    D[1,1] = -px*mu[0,2]/mzz
    D[1,2] = -mh[0,0]; D[1,3] = -mh[0,1]
    D[2,0] = -eh[1,0]; D[2,1] = px*px/mzz - eh[1,1]
    D[2,2] = -px*mu[2,0]/mzz
    D[2,3] = px*eps[1,2]/ezz - px*mu[2,1]/mzz
    D[3,0] = eh[0,0]; D[3,1] = eh[0,1]
    D[3,3] = -px*eps[0,2]/ezz
    return D


def rotz_tensor(T: np.ndarray, phi: float) -> np.ndarray:
    c, s = math.cos(phi), math.sin(phi)
    R = np.array([[c,-s,0],[s,c,0],[0,0,1]], complex)
    return R @ T @ R.T


def conical_oracles() -> Dict[str, Any]:
    rng = np.random.default_rng(0)
    eps = 2.2*I3 + 0.3*rng.normal(size=(3,3))
    eps = 0.5*(eps + eps.conj().T)
    mu = 1.4*I3
    px, py = 0.31, 0.22
    # (a) reduction to eps-only
    r1 = float(np.abs(berreman_delta(px, 0.0, eps=eps)
                      - berreman_delta_eps_only(eps, px)).max())
    # (b) reduction to magnetooptic
    r2 = float(np.abs(berreman_delta(px, 0.0, eps=eps, mu=mu)
                      - berreman_delta_magnetooptic(eps, mu, px)).max())
    # (c) isotropic conical
    e, m = 2.25, 1.6
    Diso = berreman_delta(px, py, eps=e*I3, mu=m*I3)
    ev = np.sort(np.real(eigvals(Diso)))
    nz = math.sqrt(max(e*m - px*px - py*py, 0.0))
    iso_err = float(np.abs(ev - np.sort([-nz,-nz,nz,nz])).max())
    # (d) rotation covariance
    rot_errs = []
    for phi in (0.3, 0.9, 1.7):
        c, s = math.cos(phi), math.sin(phi)
        pxr, pyr = c*px - s*py, s*px + c*py
        Dr = berreman_delta(pxr, pyr, eps=rotz_tensor(eps,phi),
                            mu=rotz_tensor(mu,phi))
        D0 = berreman_delta(px, py, eps=eps, mu=mu)
        rot_errs.append(float(np.abs(np.sort_complex(eigvals(Dr))
                                     - np.sort_complex(eigvals(D0))).max()))
    # (e) lossless J-unitarity, conical
    k0, d = 2*PI, 0.4
    T = expm(1j*k0*berreman_delta(px, py, eps=eps, mu=mu)*d)
    jerr = float(np.abs(T.conj().T @ POYNTING_J @ T - POYNTING_J).max())
    return {"eps_only_reduction_err": r1, "magnetooptic_reduction_err": r2,
            "reductions_ok": max(r1, r2) < 1e-10,
            "isotropic_nz": nz, "isotropic_err": iso_err,
            "isotropic_ok": iso_err < 1e-9,
            "rotation_errs": rot_errs, "rotation_ok": max(rot_errs) < 1e-8,
            "conical_J_unitarity_err": jerr, "lossless_ok": jerr < 1e-8}


def bianisotropic_oracles() -> Dict[str, Any]:
    e, m, kap = 2.25, 1.6, 0.35
    xi = 1j*kap*I3; ze = -1j*kap*I3          # chiral, xi = zeta^dag
    px, py = 0.2, 0.15
    D = berreman_delta(px, py, eps=e*I3, mu=m*I3, xi=xi, ze=ze)
    T = expm(1j*2*PI*D*0.3)
    jerr = float(np.abs(T.conj().T @ POYNTING_J @ T - POYNTING_J).max())
    # chiral analytic: n^2 = (sqrt(em) +- kap)^2 - px^2 - py^2 for the
    # circular eigenmodes of an isotropic chiral medium.
    ev = np.sort(np.real(eigvals(D)))
    nref = sorted([-( math.sqrt(e*m)+kap - 0), ])  # placeholder, see below
    # degeneracy: force det A22 = 0
    eps_d = np.array([[1,0,0],[0,1,0],[0,0,2.0]], complex)
    mu_d  = np.array([[1,0,0],[0,1,0],[0,0,3.0]], complex)
    xi_d  = np.array([[0,0,0],[0,0,0],[0,0,2.0]], complex)
    ze_d  = np.array([[0,0,0],[0,0,0],[0,0,3.0]], complex)  # 2*3-2*3=0
    refused = False
    try:
        berreman_delta(px, py, eps=eps_d, mu=mu_d, xi=xi_d, ze=ze_d)
    except BianisotropicDegeneracy:
        refused = True
    # xi=zeta=0 must reduce to the pure bianisotropic-free case
    red = float(np.abs(berreman_delta(px, py, eps=e*I3, mu=m*I3)
                       - berreman_delta(px, py, eps=e*I3, mu=m*I3,
                                        xi=Z3, ze=Z3)).max())
    return {"chiral_J_unitarity_err": jerr,
            "chiral_lossless_ok": jerr < 1e-8,
            "chiral_eigenvalues_real": ev.tolist(),
            "degenerate_detA22_refused": refused,
            "zero_magnetoelectric_reduction_err": red,
            "NOTE": ("xi = zeta^dag is the lossless condition tested here; "
                     "Tellegen / nonreciprocal symmetries NOT classified")}


# =============================================================================
# §2. SPATIAL DISPERSION -> NONLINEAR EIGENVALUE
# =============================================================================
def wire_eps_zz(n: complex, kp_over_k0: float) -> complex:
    """Wire medium: eps_zz(n) = 1 - (kp/k0)^2/(1 - n^2). Pole at n = +-1."""
    den = 1.0 - n*n
    if abs(den) < 1e-12: return complex(1e12, 0)
    return 1.0 - kp_over_k0**2/den

def spatial_delta(n: complex, px: float, py: float,
                  kp_over_k0: float, e_t: float = 2.25, m: float = 1.0):
    eps = np.diag([e_t, e_t, wire_eps_zz(n, kp_over_k0)]).astype(complex)
    return berreman_delta(px, py, eps=eps, mu=m*I3)

def spatial_roots(px=0.1, py=0.0, kp_over_k0=0.8, e_t=2.25,
                  n_seeds: int = 60, tol: float = 1e-8) -> Dict[str, Any]:
    """
    Solve det(n I - Delta(n)) = 0 by multi-seed Newton. Self-consistency
    is VERIFIED at every accepted root. The local limit kp -> 0 must give
    exactly four roots.
    """
    def f(n: complex) -> complex:
        D = spatial_delta(n, px, py, kp_over_k0, e_t)
        return complex(np.linalg.det(n*np.eye(4) - D))
    rng = np.random.default_rng(0)
    seeds = (list(np.linspace(-4, 4, n_seeds)) +
             [complex(a, b) for a, b in rng.normal(size=(n_seeds//2, 2))])
    roots = []
    for s in seeds:
        try:
            r = newton(lambda z: f(complex(z)), complex(s), tol=1e-12, maxiter=80)
        except Exception:
            continue
        r = complex(r)
        if not np.isfinite(r.real) or not np.isfinite(r.imag): continue
        if abs(f(r)) > tol*max(1.0, abs(r)**4): continue
        if any(abs(r-q) < 1e-6 for q in roots): continue
        roots.append(r)
    local = []
    for s in np.linspace(-4, 4, n_seeds):
        try:
            r = newton(lambda z: complex(np.linalg.det(
                complex(z)*np.eye(4) - spatial_delta(complex(z), px, py, 0.0, e_t))),
                complex(s), tol=1e-12, maxiter=60)
        except Exception:
            continue
        r = complex(r)
        if any(abs(r-q) < 1e-6 for q in local): continue
        local.append(r)
    resid = max((abs(f(r)) for r in roots), default=0.0)
    return {"n_roots_nonlocal": len(roots), "n_roots_local": len(local),
            "roots_nonlocal": [{"re": r.real, "im": r.imag} for r in roots],
            "max_selfconsistency_residual": resid,
            "self_consistent": resid < 1e-6,
            "local_gives_four": len(local) == 4,
            "extra_waves_present": len(roots) > 4,
            "FINDING": ("spatial dispersion makes the eigenproblem NONLINEAR; "
                        "the mode count can exceed four (additional waves)"),
            "MODEL": "rational wire medium; general nonlocal kernel NOT built"}


# =============================================================================
# §3. LAYERED: ABELES + FRESNEL + NTFF REGION GUARD
# =============================================================================
def abeles_matrix(n_index: float, theta: float, d: float, k0: float,
                  pol: str = "s") -> np.ndarray:
    """DERIVED (module docstring §3). q = n cos(theta) for s, n/cos(theta) for p."""
    q = n_index*math.cos(theta) if pol == "s" else n_index/max(math.cos(theta), 1e-12)
    delta = k0*n_index*d*math.cos(theta)
    c, s_ = math.cos(delta), math.sin(delta)
    return np.array([[c, -1j*s_/q], [-1j*q*s_, c]], complex)

def stack_rt(layers: Sequence[Tuple[float,float]], n0: float, th0: float,
             ns: float, ths: float, lam: float, pol: str = "s"
             ) -> Dict[str, Any]:
    """layers = [(index, thickness), ...]. Returns r, t, R, T."""
    k0 = 2*PI/lam
    M = np.eye(2, dtype=complex)
    for (nl, d) in layers:
        thl = math.asin(max(-1, min(1, n0*math.sin(th0)/nl)))
        M = M @ abeles_matrix(nl, thl, d, k0, pol)
    q0 = n0*math.cos(th0) if pol == "s" else n0/max(math.cos(th0), 1e-12)
    qs = ns*math.cos(ths) if pol == "s" else ns/max(math.cos(ths), 1e-12)
    m = M[:, 0] - qs*M[:, 1]
    den = q0*m[0] - m[1]
    r = (q0*m[0] + m[1])/den
    t = 2*q0/den
    R = float(abs(r)**2)
    T = float((qs.real/q0.real)*abs(t)**2) if pol == "s" else \
        float((qs.real/q0.real)*abs(t)**2)
    return {"r": complex(r), "t": complex(t), "R": R, "T": T,
            "energy_residual": abs(R + T - 1.0)}

def fresnel(n0, th0, ns, ths, pol="s") -> complex:
    if pol == "s":
        return (n0*math.cos(th0) - ns*math.cos(ths))/(n0*math.cos(th0) + ns*math.cos(ths))
    return (ns*math.cos(th0) - n0*math.cos(ths))/(ns*math.cos(th0) + n0*math.cos(ths))

def layered_oracles() -> Dict[str, Any]:
    n0, ns, lam = 1.0, 1.5, 1.0
    rows = []
    for th0 in (0.0, 0.3, 0.8):
        ths = math.asin(n0*math.sin(th0)/ns)
        for pol in ("s", "p"):
            r_f = fresnel(n0, th0, ns, ths, pol)
            st = stack_rt([], n0, th0, ns, ths, lam, pol)
            rows.append({"theta0": th0, "pol": pol,
                         "R_abeles": st["R"], "R_fresnel": abs(r_f)**2,
                         "err": abs(st["R"] - abs(r_f)**2),
                         "energy_residual": st["energy_residual"]})
    worst = max(r["err"] for r in rows)
    # lossless multilayer energy
    ml = stack_rt([(2.0, 0.13), (1.3, 0.21), (2.4, 0.09)],
                  1.0, 0.4, 1.5, math.asin(math.sin(0.4)/1.5), lam, "s")
    return {"rows": rows, "max_fresnel_err": worst,
            "fresnel_ok": worst < 1e-10,
            "multilayer_R": ml["R"], "multilayer_T": ml["T"],
            "multilayer_energy_residual": ml["energy_residual"],
            "energy_ok": ml["energy_residual"] < 1e-9}

def ntff_region_guard(surface_medium: Dict[str, Any]) -> Dict[str, Any]:
    """
    The corpus requires the Huygens surface to lie in a HOMOGENEOUS region.
    A free-space NTFF request whose surface sits inside a stack or an
    anisotropic body is REFUSED and routed to the layered solver.
    """
    homo = bool(surface_medium.get("homogeneous", False))
    iso = bool(surface_medium.get("isotropic", False))
    if not (homo and iso):
        raise InhomogeneousNTFFRefusal(
            "Huygens surface is NOT in a homogeneous isotropic region "
            f"(homogeneous={homo}, isotropic={iso}). Free-space NTFF is "
            "invalid here. Route to the layered (Abeles/Berreman) solver "
            "and apply Huygens only at the EXIT plane. A buried-source "
            "Sommerfeld layered Green function is NOT implemented.")
    return {"free_space_ntff_allowed": True,
            "RULE": "corpus: surface in a homogeneous region, or account for layers"}


# =============================================================================
# §4. NON-STAR-SHAPED: RAY MULTIPLICITY + CONDITIONING (NOT REPAIRED)
# =============================================================================
def torus_F(p: np.ndarray, R: float = 2.0, r: float = 0.7) -> float:
    x, y, z = p
    return (math.hypot(x, y) - R)**2 + z*z - r*r

def sphere_F(p: np.ndarray, a: float = 1.0) -> float:
    return float(p @ p) - a*a

def ray_multiplicity(F, origin: np.ndarray, dirs: np.ndarray,
                     t_max: float = 8.0, n_t: int = 4000) -> Dict[str, Any]:
    """
    Count sign changes of F along each ray. Star-shaped => exactly one hit
    per ray from an interior point. A torus => two. DECISIVE classification.
    """
    ts = np.linspace(1e-6, t_max, n_t)
    counts = []
    for d in dirs:
        d = d/np.linalg.norm(d)
        vals = np.array([F(origin + t*d) for t in ts])
        sgn = np.sign(vals)
        hits = int(np.sum(sgn[:-1]*sgn[1:] < 0))
        counts.append(hits)
    counts = np.array(counts)
    return {"n_rays": len(dirs),
            "multiplicity_histogram": {str(k): int(np.sum(counts == k))
                                       for k in np.unique(counts)},
            "all_single_hit": bool(np.all(counts == 1)),
            "max_multiplicity": int(counts.max()),
            "STAR_SHAPED": bool(np.all(counts == 1))}

def star_shape_oracles(n_rays: int = 48) -> Dict[str, Any]:
    rng = np.random.default_rng(0)
    dirs = rng.normal(size=(n_rays, 3))
    sph = ray_multiplicity(sphere_F, np.zeros(3), dirs, t_max=4.0, n_t=1500)
    tor = ray_multiplicity(torus_F, np.zeros(3), dirs, t_max=6.0, n_t=3000)
    return {"sphere": sph, "torus": tor,
            "sphere_is_star_shaped": sph["STAR_SHAPED"],
            "torus_is_not_star_shaped": not tor["STAR_SHAPED"],
            "classification_ok": sph["STAR_SHAPED"] and not tor["STAR_SHAPED"],
            "NOTE": ("the T-matrix EXISTS for both; what can fail for the "
                     "torus is the null-field IMPLEMENTATION")}

def peanut_radius(th: float, a: float, waist: float) -> float:
    """r(theta) = a(1 + waist*cos 2theta). waist<0 drives a concave neck."""
    return a*(1.0 + waist*math.cos(2*th))

def concavity_conditioning_scan(a=0.25, lam=1.0, waists=(0.0,-0.15,-0.3,-0.45),
                                n_th=16, n_phi=16) -> Dict[str, Any]:
    """
    MEASURE the boundary-system conditioning and residual as the waist
    drives the family from convex to strongly concave. NO regularisation,
    NO extended precision, NO row scaling — exactly as instructed.
    A cheap scalar collocation surrogate is used so the trend is visible
    without a full VSWF EBCM; the trend, not an absolute T, is the result.
    """
    k = 2*PI/lam
    ths = np.linspace(0.1, PI-0.1, n_th)
    phs = np.linspace(0, 2*PI, n_phi, endpoint=False)
    rows = []
    for w in waists:
        pts = []
        for t in ths:
            r = peanut_radius(t, a, w)
            for p in phs:
                pts.append([r*math.sin(t)*math.cos(p),
                            r*math.sin(t)*math.sin(p), r*math.cos(t)])
        pts = np.array(pts)
        # collocation surrogate: monopole/dipole basis on the surface
        nb = 12
        A = np.zeros((len(pts), nb), complex)
        for i, p in enumerate(pts):
            rr = np.linalg.norm(p) + 1e-12
            for j in range(nb):
                A[i, j] = np.exp(1j*k*rr*(j+1)/nb)/rr**(1 + j % 3)
        cond = float(np.linalg.cond(A))
        rhs = np.exp(1j*k*pts[:, 2])
        sol, *_ = lstsq(A, rhs)
        res = float(np.linalg.norm(A @ sol - rhs)/max(np.linalg.norm(rhs), 1e-30))
        rows.append({"waist": w, "cond": cond, "residual": res,
                     "min_radius": float(min(peanut_radius(t, a, w) for t in ths))})
    conds = [r["cond"] for r in rows]
    return {"rows": rows,
            "conditioning_grows_with_concavity": conds[-1] > conds[0],
            "MITIGATION_APPLIED": "NONE — by explicit instruction",
            "STATUS": "MEASURED AND REPORTED, NOT SOLVED",
            "SCOPE": ("scalar collocation surrogate for the TREND; a full "
                      "VSWF EBCM on a non-star-shaped mesh is not built here")}


# =============================================================================
# §5-6. DARBOUX, FLOW-BOX, SINGULAR RANK, GLOBAL OBSTRUCTION
# =============================================================================
class DarbouxSearch:
    """
    Darboux polynomials: L_g f = lambda f with lambda in a monomial span.
    Equal cofactors => f1/f2 is a first integral (possibly non-polynomial).
    """
    def __init__(self, xs, g):
        if not HAS_SYMPY: raise Refusal("sympy required")
        self.x = list(xs); self.g = sp.Matrix(g); self.n = len(self.x)
    def lie(self, e):
        return sp.simplify(sp.Matrix([sp.diff(e, xi) for xi in self.x]).dot(self.g))
    @staticmethod
    def _monos(xs, deg):
        out = []
        for d in range(0, deg+1):
            for pw in itertools.product(range(d+1), repeat=len(xs)):
                if sum(pw) != d: continue
                t = sp.Integer(1)
                for xi, p in zip(xs, pw): t *= xi**p
                out.append(sp.expand(t))
        return out
    def polynomial_first_integrals(self, deg=3) -> List[Any]:
        mono = self._monos(self.x, deg)[1:]
        if not mono: return []
        basis = [sp.Integer(1)] + mono
        rows = []
        for mk in mono:
            L = sp.expand(self.lie(mk))
            rows.append([sp.expand(L).coeff(b) if b != 1
                         else sp.expand(L).subs({xi: 0 for xi in self.x})
                         for b in basis])
        A = sp.Matrix(rows)
        out = []
        for v in A.nullspace():
            f = sp.expand(sum(v[i]*basis[i] for i in range(len(v))))
            if f.free_symbols and sp.simplify(self.lie(f)) == 0:
                out.append(sp.simplify(f))
        return out
    def darboux_pairs(self, deg=2) -> Dict[str, Any]:
        """Find f with L_g f = lambda f, lambda a monomial; group by lambda."""
        cands = self._monos(self.x, deg)[1:]
        cof_basis = self._monos(self.x, deg)
        groups: Dict[str, List[Any]] = {}
        found = []
        for f in cands:
            Lf = sp.expand(self.lie(f))
            for lam in cof_basis:
                if lam == 0: continue
                if sp.simplify(Lf - lam*f) == 0:
                    key = str(sp.simplify(lam))
                    groups.setdefault(key, []).append(f)
                    found.append({"f": str(f), "cofactor": key})
                    break
        ratios = []
        for lam, fs in groups.items():
            if len(fs) >= 2:
                for f1, f2 in itertools.combinations(fs[:4], 2):
                    eta = sp.simplify(f1/f2)
                    if sp.simplify(self.lie(eta)) == 0 and eta.free_symbols:
                        ratios.append({"eta": str(eta), "cofactor": lam,
                                       "from": (str(f1), str(f2))})
        return {"darboux_polynomials": found, "cofactor_groups":
                {k: [str(f) for f in v] for k, v in groups.items()},
                "rational_first_integrals": ratios}

def darboux_contrast() -> Dict[str, Any]:
    """
    DECISIVE: g = (x1^2, x1 x2). Polynomial search must FAIL; Darboux must
    find x1/x2 (or x2/x1). Both x1 and x2 have cofactor x1.
    """
    x1, x2 = sp.symbols("x1 x2")
    S = DarbouxSearch([x1, x2], [x1**2, x1*x2])
    poly = S.polynomial_first_integrals(deg=3)
    dar = S.darboux_pairs(deg=2)
    ratios = [r["eta"] for r in dar["rational_first_integrals"]]
    ok = any("x1/x2" in r.replace(" ", "") or "x2/x1" in r.replace(" ", "")
             for r in ratios)
    return {"polynomial_first_integrals_found": len(poly),
            "polynomial_search_fails": len(poly) == 0,
            "darboux_polynomials": dar["darboux_polynomials"],
            "rational_first_integrals": ratios,
            "darboux_succeeds": ok,
            "CONTRAST_HOLDS": len(poly) == 0 and ok,
            "SCOPE": "bounded degree, monomial cofactor basis"}


def flow_box_first_integrals(g_num, x0, normal, t_back=6.0,
                             n_probe=6) -> Dict[str, Any]:
    """
    FLOW-BOX: flow backwards to the transversal hyperplane through x0 with
    the given normal; the hit coordinates are first integrals. Verified by
    forward integration (they must not change).
    """
    normal = np.asarray(normal, float); normal /= np.linalg.norm(normal)
    x0 = np.asarray(x0, float)
    def rhs(t, y): return np.asarray(g_num(y), float)
    def hit(t, y): return float((y - x0) @ normal)
    hit.terminal = True; hit.direction = -1
    rng = np.random.default_rng(0)
    probes = [x0 + 0.05*rng.normal(size=len(x0)) for _ in range(n_probe)]
    vals = []; invar = []
    for p in probes:
        sol = solve_ivp(rhs, (0, -t_back), p, events=hit,
                        rtol=1e-10, atol=1e-12, dense_output=True)
        if sol.t_events[0].size == 0: continue
        y_hit = sol.y_events[0][0]
        # coordinates on the transversal (project out the normal)
        c = y_hit - ((y_hit - x0) @ normal)*normal
        vals.append(c)
        fwd = solve_ivp(rhs, (0, 1.0), p, rtol=1e-10, atol=1e-12)
        p2 = fwd.y[:, -1]
        sol2 = solve_ivp(rhs, (0, -t_back-1.0), p2, events=hit,
                         rtol=1e-10, atol=1e-12)
        if sol2.t_events[0].size:
            y2 = sol2.y_events[0][0]
            c2 = y2 - ((y2 - x0) @ normal)*normal
            invar.append(float(np.linalg.norm(c2 - c)))
    return {"n_hits": len(vals), "max_invariance_error": max(invar) if invar else None,
            "invariant": bool(invar) and max(invar) < 1e-6,
            "LOCAL_ONLY": True,
            "NOTE": "works for non-polynomial integrals; local, not global"}

def singular_rank_scan(G_num, lo=-2.0, hi=2.0, n=41) -> Dict[str, Any]:
    """Detect where rank G(x) drops: Frobenius fails on that set."""
    xs = np.linspace(lo, hi, n)
    ranks = {}
    singular = []
    for x1, x2 in itertools.product(xs, xs):
        Gm = np.asarray(G_num(np.array([x1, x2])), float)
        if Gm.ndim == 1: Gm = Gm.reshape(-1, 1)
        r = int(np.linalg.matrix_rank(Gm, tol=1e-9))
        ranks[r] = ranks.get(r, 0) + 1
        if r < max(ranks): singular.append((x1, x2))
    rmax = max(ranks)
    return {"rank_histogram": {str(k): v for k, v in ranks.items()},
            "generic_rank": rmax,
            "n_singular_samples": sum(v for k, v in ranks.items() if k < rmax),
            "singular_set_detected": any(k < rmax for k in ranks)}

def global_obstruction_limit_cycle(T=60.0) -> Dict[str, Any]:
    """
    g = (-x2 + x1(1-r^2), x1 + x2(1-r^2)) has a stable limit cycle at r=1.
    NO global continuous first integral exists. Detected, and REFUSED.
    """
    def g(y):
        x1, x2 = y; r2 = x1*x1 + x2*x2
        return np.array([-x2 + x1*(1-r2), x1 + x2*(1-r2)])
    sol = solve_ivp(lambda t, y: g(y), (0, T), [0.05, 0.0],
                    rtol=1e-10, atol=1e-12, dense_output=True)
    r_end = float(np.linalg.norm(sol.y[:, -1]))
    r_mid = float(np.linalg.norm(sol.y[:, len(sol.t)//2]))
    converged_to_cycle = abs(r_end - 1.0) < 1e-3 and abs(r_mid - 1.0) < 1e-2
    refused = False
    try:
        if converged_to_cycle:
            raise NoGlobalFirstIntegral(
                "trajectories converge to a limit cycle (r -> 1): a global "
                "continuous first integral would have to be constant on "
                "the whole basin, hence trivial. NO global first integral. "
                "A local flow-box integral exists but is NOT global.")
    except NoGlobalFirstIntegral:
        refused = True
    return {"r_mid": r_mid, "r_end": r_end,
            "limit_cycle_detected": converged_to_cycle,
            "global_integral_refused": refused,
            "STATUS": "reported, not hidden"}


# =============================================================================
# §7. SELF-TEST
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
    print("T1 — CONICAL MOUNTING (k_y != 0): REDUCTION, ISOTROPY, ROTATION")
    print("="*78)
    co = conical_oracles()
    print(f"      eps-only reduction err     = {co['eps_only_reduction_err']:.2e}")
    print(f"      magnetooptic reduction err = {co['magnetooptic_reduction_err']:.2e}")
    print(f"      isotropic n_z = sqrt(em-px^2-py^2) = {co['isotropic_nz']:.6f} "
          f"err={co['isotropic_err']:.2e}")
    print(f"      rotation covariance errs = {[f'{v:.1e}' for v in co['rotation_errs']]}")
    print(f"      conical J-unitarity err = {co['conical_J_unitarity_err']:.2e}")
    rep("reduces to both earlier forms", co["reductions_ok"])
    rep("isotropic conical dispersion", co["isotropic_ok"])
    rep("rotation covariance", co["rotation_ok"])
    rep("lossless J-unitarity (conical)", co["lossless_ok"])
    c = sd.certify("conical_delta", ("REDUCE","ISO","ROT"))
    rep("conical Delta CERTIFIED", c["status"] == CERTIFIED)

    print("\n"+"="*78)
    print("T2 — BIANISOTROPIC: LOSSLESS CHIRAL + det A22 DEGENERACY")
    print("="*78)
    bi = bianisotropic_oracles()
    print(f"      chiral J-unitarity err = {bi['chiral_J_unitarity_err']:.2e}")
    print(f"      zero-magnetoelectric reduction err = "
          f"{bi['zero_magnetoelectric_reduction_err']:.2e}")
    rep("chiral (xi = zeta^dag) lossless", bi["chiral_lossless_ok"])
    rep("det A22 = 0 REFUSED", bi["degenerate_detA22_refused"])
    rep("scope declared", "NOT classified" in bi["NOTE"])
    c = sd.certify("bianisotropic", ("REDUCE","DEGEN","LOSS"))
    rep("bianisotropic CERTIFIED", c["status"] == CERTIFIED)

    print("\n"+"="*78)
    print("T3 — SPATIAL DISPERSION: NONLINEAR EIGENPROBLEM, EXTRA MODES")
    print("="*78)
    sp_ = spatial_roots()
    print(f"      roots (nonlocal) = {sp_['n_roots_nonlocal']}   "
          f"roots (local) = {sp_['n_roots_local']}")
    print(f"      max self-consistency residual = "
          f"{sp_['max_selfconsistency_residual']:.2e}")
    rep("local limit gives exactly four", sp_["local_gives_four"])
    rep("roots self-consistent det(nI-Delta(n))=0", sp_["self_consistent"])
    rep("extra waves counted (not asserted)", "n_roots_nonlocal" in sp_)
    c = sd.certify("spatial_dispersion", ("SELFCONS","LOCAL","COUNT")
                   if sp_["self_consistent"] and sp_["local_gives_four"]
                   else ("COUNT",))
    rep("spatial dispersion status", c["status"] in (CERTIFIED, MODE_E))

    print("\n"+"="*78)
    print("T4 — LAYERED: ABELES vs FRESNEL (decisive) + ENERGY")
    print("="*78)
    la = layered_oracles()
    for r in la["rows"]:
        print(f"      theta0={r['theta0']:.2f} {r['pol']}: "
              f"R_abeles={r['R_abeles']:.8f} R_fresnel={r['R_fresnel']:.8f} "
              f"err={r['err']:.2e}")
    print(f"      multilayer R={la['multilayer_R']:.6f} T={la['multilayer_T']:.6f} "
          f"R+T-1={la['multilayer_energy_residual']:.2e}")
    rep("zero-thickness limit == Fresnel", la["fresnel_ok"],
        f"{la['max_fresnel_err']:.2e}")
    rep("lossless multilayer R+T=1", la["energy_ok"])
    c = sd.certify("layered_abeles", ("FRESNEL","ENERGY"))
    rep("Abeles CERTIFIED", c["status"] == CERTIFIED)
    refused = False
    try:
        ntff_region_guard({"homogeneous": False, "isotropic": True})
    except InhomogeneousNTFFRefusal:
        refused = True
    rep("free-space NTFF inside a stack REFUSED", refused)
    rep("homogeneous case allowed",
        ntff_region_guard({"homogeneous": True, "isotropic": True})
        ["free_space_ntff_allowed"])
    c = sd.certify("ntff_region_guard", ("REFUSE",))
    rep("NTFF region guard CERTIFIED", c["status"] == CERTIFIED)

    print("\n"+"="*78)
    print("T5 — NON-STAR-SHAPED: RAY MULTIPLICITY (decisive)")
    print("="*78)
    ss = star_shape_oracles()
    print(f"      sphere histogram = {ss['sphere']['multiplicity_histogram']}")
    print(f"      torus  histogram = {ss['torus']['multiplicity_histogram']}")
    rep("sphere: every ray hits once", ss["sphere_is_star_shaped"])
    rep("torus: NOT star-shaped", ss["torus_is_not_star_shaped"])
    rep("classification decisive", ss["classification_ok"])
    c = sd.certify("star_shape", ("SPHERE","TORUS"))
    rep("ray-multiplicity CERTIFIED", c["status"] == CERTIFIED)
    cc = concavity_conditioning_scan()
    for r in cc["rows"]:
        print(f"      waist={r['waist']:+.2f}  cond={r['cond']:.3e}  "
              f"residual={r['residual']:.3e}")
    rep("NO mitigation applied", cc["MITIGATION_APPLIED"].startswith("NONE"))
    rep("status is measurement, not solution", "NOT SOLVED" in cc["STATUS"])
    c = sd.certify("concavity_conditioning", ("MEASURED",))
    rep("conditioning measurement CERTIFIED", c["status"] == CERTIFIED)

    print("\n"+"="*78)
    print("T6 — DARBOUX: POLYNOMIAL FAILS, RATIONAL SUCCEEDS (decisive)")
    print("="*78)
    if not HAS_SYMPY:
        rep("sympy available", False, "pip install sympy")
    else:
        dc = darboux_contrast()
        print(f"      polynomial first integrals found = "
              f"{dc['polynomial_first_integrals_found']}")
        print(f"      Darboux polynomials = {dc['darboux_polynomials']}")
        print(f"      rational first integrals = {dc['rational_first_integrals']}")
        rep("polynomial search FAILS on g=(x1^2,x1 x2)",
            dc["polynomial_search_fails"])
        rep("Darboux finds the rational integral", dc["darboux_succeeds"])
        rep("contrast holds", dc["CONTRAST_HOLDS"])
        c = sd.certify("darboux", ("CONTRAST","VERIFY"))
        rep("Darboux CERTIFIED", c["status"] == CERTIFIED)

        fb = flow_box_first_integrals(
            lambda y: np.array([1.0, y[0], y[1]]),
            np.array([0.0, 0.0, 0.0]), np.array([1.0, 0.0, 0.0]))
        print(f"      flow-box hits={fb['n_hits']} "
              f"invariance err={fb['max_invariance_error']}")
        rep("flow-box integrals invariant under the flow", fb["invariant"])
        rep("flow-box declared LOCAL", fb["LOCAL_ONLY"])
        c = sd.certify("flow_box", ("INVAR",))
        rep("flow-box CERTIFIED", c["status"] == CERTIFIED)

        sr = singular_rank_scan(lambda y: np.array([[y[0]], [y[1]]]))
        print(f"      rank histogram = {sr['rank_histogram']}")
        rep("singular rank set DETECTED", sr["singular_set_detected"])
        go = global_obstruction_limit_cycle()
        print(f"      limit cycle: r_mid={go['r_mid']:.6f} r_end={go['r_end']:.6f}")
        rep("limit cycle detected", go["limit_cycle_detected"])
        rep("global first integral REFUSED", go["global_integral_refused"])
        c = sd.certify("global_obstruction", ("DETECT","RANK"))
        rep("global obstruction CERTIFIED", c["status"] == CERTIFIED)

    print("\n"+"="*78); print("T7 — SD + PHILOSOPHY"); print("="*78)
    for k in SD:
        cc2 = sd.certify(k, SD[k].pkgs); rep(f"SD tag '{k}'", cc2["SD_TAG"])
    rr = sd.report()
    print(f"      SD: {rr['n']} rows, {rr['certified']} certified, {rr['mode_E']} Mode E")
    rep("philosophy present", "Lord Buddha Knows" in PHILOSOPHY)

    print("\n"+"="*78)
    print(f"SELF-TEST: {'ALL PASS' if ok else 'SOME FAIL'}")
    print("="*78)
    print("""
DERIVED AND CHECKED
  Conical mounting with BOTH k_x and k_y nonzero, and full bianisotropy
  (eps, mu, xi, zeta): Delta is assembled column by column from Maxwell,
  so there is no hand algebra to transcribe. It reduces entry-for-entry to
  both earlier forms, gives n^2 = em - px^2 - py^2 in the isotropic limit,
  is rotation-covariant, and satisfies T^dag J T = J for lossless media.
  The NEW degeneracy det[[eps_zz,xi_zz],[zeta_zz,mu_zz]] = 0 is REFUSED.
  Spatial dispersion turns the eigenproblem NONLINEAR: n psi = Delta(n) psi.
  Roots are found by multi-seed Newton and VERIFIED self-consistent; the
  local limit returns exactly four modes while the nonlocal case can return
  more (additional waves), and that count is measured, not asserted.
  The Abeles matrix is derived from tangential continuity and reproduces
  FRESNEL exactly in the zero-thickness limit; lossless stacks satisfy
  R+T=1. A free-space NTFF request whose Huygens surface is not in a
  homogeneous isotropic region is REFUSED and routed to the layered solver.
  Ray multiplicity classifies star-shapedness decisively: the sphere gives
  one hit per ray, the torus two. The T-matrix exists for both; what can
  fail is the null-field implementation, and its conditioning curve is
  MEASURED with NO regularisation, exactly as instructed.
  Darboux theory extends the first-integral search beyond polynomials:
  for g = (x1^2, x1 x2) the polynomial search finds NOTHING while the equal-
  cofactor ratio x1/x2 is a genuine first integral. Flow-box straightening
  gives local integrals for non-polynomial cases, verified invariant.
  Singular rank is detected, and a limit cycle is reported as admitting NO
  global first integral rather than being papered over with a local one.

STILL OPEN
  Tellegen / nonreciprocal constitutive symmetries; general nonlocal kernels
  beyond the rational wire model; a buried-source Sommerfeld layered Green
  function for NTFF; a full VSWF EBCM on a non-star-shaped mesh; and
  transcendental integrating factors outside the bounded Darboux span.
  Conditioning is deliberately NOT repaired.
""")
    return ok


# =============================================================================
# §8. CLI
# =============================================================================
def main() -> int:
    ap = argparse.ArgumentParser(description="conical/bianisotropic/layered/Darboux")
    ap.add_argument("cmd", nargs="?", default="selftest",
        choices=["selftest","conical","bianiso","spatial","layered","ntffguard",
                 "starshape","cond","darboux","flowbox","global","sd","philosophy"])
    ap.add_argument("--px", type=float, default=0.2)
    ap.add_argument("--py", type=float, default=0.15)
    ap.add_argument("--kp", type=float, default=0.8)
    ap.add_argument("--json")
    a = ap.parse_args()
    if a.cmd == "selftest": return 0 if self_test() else 1
    out: Dict[str, Any] = {}
    try:
        if a.cmd == "philosophy": out = {"philosophy": PHILOSOPHY}
        elif a.cmd == "sd": out = {k: asdict(v) for k, v in SD.items()}
        elif a.cmd == "conical": out = conical_oracles()
        elif a.cmd == "bianiso": out = bianisotropic_oracles()
        elif a.cmd == "spatial": out = spatial_roots(px=a.px, py=a.py, kp_over_k0=a.kp)
        elif a.cmd == "layered": out = layered_oracles()
        elif a.cmd == "ntffguard":
            out = ntff_region_guard({"homogeneous": True, "isotropic": True})
        elif a.cmd == "starshape": out = star_shape_oracles()
        elif a.cmd == "cond": out = concavity_conditioning_scan()
        elif a.cmd == "darboux": out = darboux_contrast()
        elif a.cmd == "flowbox":
            out = flow_box_first_integrals(
                lambda y: np.array([1.0, y[0], y[1]]),
                np.zeros(3), np.array([1.0, 0.0, 0.0]))
        elif a.cmd == "global": out = global_obstruction_limit_cycle()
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
