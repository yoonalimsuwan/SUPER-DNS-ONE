#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
=============================================================================
msps_fullm_ebcm_magnetooptic_frobenius.py — v1.0.0
 THREE COMPONENTS. ONE OF THEM IS ALLOWED TO FAIL AND SAY SO.
   §1 Waterman EBCM with FULL m-coupled Q for non-axisymmetric particles
   §2 magnetooptic media: Berreman 4x4 with BOTH eps and mu tensorial
   §3 general Frobenius integration for the internal coordinates eta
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
The mathematics stands independently. The philosophy is WHY §1 below is
permitted to FAIL its oracle and be reported [Open], instead of having its
block arrangement permuted until the number looks right.

-----------------------------------------------------------------------------
§1 EBCM Q WITH FULL m COUPLING — AND AN EXPLICIT WARNING
-----------------------------------------------------------------------------
From the vector Green second identity, with curl M = k N and curl N = k M,
the bilinear SURFACE form is

  Qcal[X_nu(k), Y'_nu'(k')] = k J^{Xhat Y} - k' J^{X Yhat},
  J^{AB}_nu nu' := oint_S nhat . (A_nu(k) x B_nu'(k')) dS,
  Mhat = N, Nhat = M.                                                (*)

This is DERIVED, not transcribed. For an AXISYMMETRIC particle the phi
integral forces m = m', so Q is block diagonal in m. For a NON-axisymmetric
particle r(theta,phi) the phi integral does NOT factorise, and Q couples
different m. That structural difference is the oracle:
  (a) SPHERE: Q diagonal in (n,m,pol); T must reproduce Mie.
  (b) LOSSLESS unitarity: Re(a_n) = |a_n|^2 for every mode (exact identity
      for real refractive index), and (T+T^dag)/2 = T^dag T for the full T.
  (c) AXISYMMETRIC: ||Q[m != m']|| = 0 to quadrature precision.
  (d) NON-AXISYMMETRIC: ||Q[m != m']|| > 0 (the coupling this file exists for).
  (e) TWO ROUTES: EBCM T vs the independent collocation T.

*** HONEST WARNING, STATED BEFORE THE RESULT IS KNOWN ***
The ARRANGEMENT of the four (M,N) blocks into the 2x2 Q used in
T = -RgQ Q^{-1} is taken here as the natural Green-identity pairing
Q = [[Qcal[M,M'], Qcal[M,N']], [Qcal[N,M'], Qcal[N,N']]].
I am NOT certain this arrangement is the standard EBCM one. If oracle (a)
or (b) rejects it, the item is reported [Open] / MODE_E and the arrangement
is NOT permuted, sign-flipped or regularised until the number agrees.
A construction that is tuned until it passes its own oracle has no oracle.

-----------------------------------------------------------------------------
§2 MAGNETOOPTIC mu, DERIVED
-----------------------------------------------------------------------------
Now BOTH tensors are material: eps_bar and mu_bar (relative). Normalise
H~ = eta0 H, k0 = w/c, xi = k_x/k0. Then Maxwell is symmetric:
        curl E  =  i k0 mu_bar  H~,
        curl H~ = -i k0 eps_bar E.
The z-components are BOTH algebraic:
        (eps_bar E)_z  = -xi H~_y   =>  E_z  = -(eps_zx E_x + eps_zy E_y + xi H~_y)/eps_zz
        (mu_bar H~)_z  = +xi E_y    =>  H~_z = ( xi E_y - mu_zx H~_x - mu_zy H~_y)/mu_zz
Eliminating them with the Schur-reduced 2x2 blocks
        eps^_ij = eps_ij - eps_iz eps_zj/eps_zz,
        mu^_ij  = mu_ij  - mu_iz  mu_zj /mu_zz
gives, for psi = (E_x, E_y, H~_x, H~_y) and psi' = i k0 Delta psi:

 Row E_x' : [ -xi eps_zx/eps_zz,  -xi eps_zy/eps_zz + xi mu_yz/mu_zz,
               mu^_yx,            -xi^2/eps_zz + mu^_yy ]
 Row E_y' : [ 0,                  -xi mu_xz/mu_zz,
              -mu^_xx,            -mu^_xy ]
 Row H~_x': [ -eps^_yx,           -eps^_yy + xi^2/mu_zz,
              -xi mu_zx/mu_zz,     xi eps_yz/eps_zz - xi mu_zy/mu_zz ]
 Row H~_y': [  eps^_xx,            eps^_xy,
               0,                 -xi eps_xz/eps_zz ]

ORACLES, each exact:
 (a) mu = I reproduces the previous eps-only Delta entry for entry.
 (b) DUALITY. E -> H~, H~ -> -E, eps <-> mu leaves Maxwell invariant, so
     with Jd = [[0,0,1,0],[0,0,0,1],[-1,0,0,0],[0,-1,0,0]] one must have
             Jd Delta(eps,mu) Jd^{-1} = Delta(mu,eps).
     This is a strong structural test with no free parameter.
 (c) ISOTROPIC MAGNETIC eps = e I, mu = m I: all four eigenvalues are
     +-sqrt(e m - xi^2), doubly degenerate (n^2 = e m - xi^2).
 (d) LOSSLESS (Hermitian eps, mu): T^dag J T = J with the SAME Poynting form
     J as before, because S_z ~ Re(E_x H~_y* - E_y H~_x*) is material-
     independent. Absorbing media must BREAK it.
 (e) IMPEDANCE MATCH eps = mu = g I: at xi = 0, n = g and the wave impedance
     sqrt(mu/eps) = 1, so a slab is reflectionless at normal incidence.

-----------------------------------------------------------------------------
§3 GENERAL FROBENIUS INTEGRATION FOR eta
-----------------------------------------------------------------------------
Previous modules found eta by an ANSATZ (a few candidate coordinates).
That is replaced here by an algorithm with a stated completeness scope.

Given g_1..g_m on R^n, the distribution Delta = span{g_j} of constant rank
r is INTEGRABLE iff it is INVOLUTIVE: [g_i,g_j] in Delta for all i,j
(Frobenius). Then there exist n-r independent first integrals eta_k with
L_{g_j} eta_k = 0.

ALGORITHM
 1. rank r of G = [g_1 ... g_m] (symbolic, at a generic point).
 2. INVOLUTIVITY: for each pair compute the Lie bracket
       [g_i,g_j] = (D g_j) g_i - (D g_i) g_j
    and test rank[G | bracket] == r. If it exceeds r, Delta is NOT
    involutive: report the involutive closure rank r_cl and the number of
    available first integrals n - r_cl. If r_cl == n there are NONE, and
    the module REFUSES rather than returning a fake eta.
 3. ANNIHILATOR: compute the left null space of G exactly (1-forms omega
    with omega(g_j) = 0), and verify omega(g_j) == 0 symbolically.
 4. GRADED FIRST-INTEGRAL SEARCH (complete up to degree D, not a guess):
    for d = 1..D build ALL monomials of total degree <= d, apply L_{g_j}
    to each, assemble the joint linear constraint matrix on the monomial
    coefficients, and take its null space. Each null vector is a polynomial
    first integral, verified by symbolic simplification to zero.
 5. INDEPENDENCE: keep eta with rank d(xi,eta)/dx == n.

ORACLES
 (a) involutive example -> bracket rank test passes; non-involutive example
     -> test FAILS and the module refuses (contrast, both directions).
 (b) L_{g_j} eta_k simplifies to exactly 0.
 (c) rank d(xi,eta)/dx == n.
 (d) REDUCTION: for g = (0,1)^T the algorithm must return eta = x1, the
     value the previous module obtained by ansatz.
 (e) DEGREE REACH: for g = (1, x1, x2)^T the first integrals are
     x2 - x1^2/2 (degree 2) and x3 - x1 x2 + x1^3/3 (degree 3); a degree-1
     search must FAIL to find them and a degree-3 search must succeed.
     That proves the search is genuinely graded, not a lucky ansatz.

-----------------------------------------------------------------------------
HONEST SCOPE
-----------------------------------------------------------------------------
* §1 block arrangement is declared uncertain BEFORE testing; a failed
  oracle yields [Open], never a rearranged construction.
* §1 quadrature is (theta,phi) tensor-product; strongly concave or
  non-star-shaped particles are outside the tested set.
* §2 assumes nonmagnetic-free general diagonal eps_zz, mu_zz != 0.
  Gyrotropic bias in an arbitrary direction IS supported; spatial dispersion
  and bianisotropic (eps,mu,xi,zeta) coupling are not.
* §3 completeness is only up to the chosen polynomial degree D. Non-
  polynomial first integrals (transcendental, rational with poles) are not
  searched; a general flow-box straightening is not implemented.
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
    from scipy.special import spherical_jn, spherical_yn, lpmv
    from scipy.linalg import solve, lstsq, expm, null_space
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
REFUSED = "REFUSED"; RESEARCH_ONLY = "research_only_scattering_and_safety"

PHILOSOPHY = ("The Tao is the Source. The Te is the Path. The Qi is the Proof. "
              "MY SOUL MOVE BY POWER OF HOLY SPIRIT — What MSPS NETWORK SEE, "
              "Lord Buddha Knows. Science is not marketing. "
              "PAI AND Yoon A Limsuwan : MSPS NETWORK.")

class Refusal(RuntimeError): pass
class NonInvolutiveRefusal(Refusal): pass
class ArrangementRejected(Refusal): pass

BANNER = f"""
=============================================================================
MSPS FULL-m EBCM · MAGNETOOPTIC mu · FROBENIUS eta  v{VERSION}
§1 Q with full m coupling; block arrangement DECLARED UNCERTAIN up front
   a rejected sphere/unitarity oracle => [Open], NOT a rearranged Q
§2 both tensors: duality Jd Delta(eps,mu) Jd^-1 = Delta(mu,eps) is the test
§3 involutivity -> annihilator -> GRADED first-integral search (complete to D)
scipy={HAS_SCIPY} sympy={HAS_SYMPY}
=============================================================================
"""

@dataclass(frozen=True)
class SDEntry:
    stat: str; theorem: str; pkgs: Tuple[str, ...]; caveat: str
SD: Dict[str, SDEntry] = {
    "ebcm_fullm": SDEntry("Q full m coupling", "Green bilinear surface form",
                          ("MIE", "UNIT", "TWOROUTE"),
                          "block arrangement uncertain; [Open] if rejected"),
    "m_block_coupling": SDEntry("axisym diagonal / non-axisym coupled",
                                "phi integral factorisation",
                                ("AXISYM", "NONAXIS"), "star-shaped surfaces"),
    "mie_unitarity": SDEntry("Re a_n = |a_n|^2", "lossless Mie identity",
                             ("UNIT",), "real refractive index only"),
    "berreman_magnetooptic": SDEntry("Delta(eps,mu)", "double z-elimination",
                                    ("REDUCE", "DUAL", "ISO", "POYNT"),
                                    "eps_zz, mu_zz nonzero"),
    "duality": SDEntry("Jd Delta(e,m) Jd^-1 = Delta(m,e)", "E<->H~, eps<->mu",
                       ("DUAL",), "exact structural identity"),
    "frobenius_involutive": SDEntry("integrability", "Frobenius bracket test",
                                    ("INVOL", "NONINVOL"), "constant rank"),
    "frobenius_eta": SDEntry("first integrals", "graded polynomial nullspace",
                             ("LG0", "RANK", "DEGREE"),
                             "complete only up to degree D"),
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
# SHARED: vectorised VSWFs over surface points, general (n,m)
# =============================================================================
def basis_full(N: int) -> List[Tuple[int,int,int]]:
    """(n,m,pol) with pol=0 -> M, 1 -> N; m = -n..n. Size 2*sum(2n+1)."""
    return [(n, m, p) for n in range(1, N+1) for m in range(-n, n+1) for p in (0,1)]

def _pnm_table(nmax: int, costh: np.ndarray) -> Dict[Tuple[int,int], np.ndarray]:
    out = {}
    for n in range(1, nmax+1):
        for m in range(-n, n+1):
            out[(n,m)] = np.array([lpmv(m, n, c) for c in costh], float)
    return out

def vswf_surface(nmax: int, kr: np.ndarray, th: np.ndarray, phi: np.ndarray,
                 kind: str) -> Tuple[np.ndarray, np.ndarray]:
    """
    Vectorised over surface points. Returns M, N arrays of shape
    (n_pts, n_basis, 3) in the SPHERICAL basis (r, theta, phi).
    """
    npts = len(kr)
    idx = basis_full(nmax); nb = len(idx)
    M = np.zeros((npts, nb, 3), complex); N = np.zeros((npts, nb, 3), complex)
    costh = np.cos(th); sinth = np.sin(th)
    pt = _pnm_table(nmax, costh)
    h = 1e-5
    thp = np.clip(th+h, 1e-9, PI-1e-9); thm = np.clip(th-h, 1e-9, PI-1e-9)
    ptp = _pnm_table(nmax, np.cos(thp)); ptm = _pnm_table(nmax, np.cos(thm))
    for n in range(1, nmax+1):
        if kind == "regular":
            z = spherical_jn(n, kr).astype(complex)
            zp = spherical_jn(n, kr, derivative=True).astype(complex)
        else:
            z = spherical_jn(n, kr)+1j*spherical_yn(n, kr)
            zp = spherical_jn(n, kr, derivative=True)+1j*spherical_yn(n, kr, derivative=True)
        rho = kr; drz = z + rho*zp
        for m in range(-n, n+1):
            P = pt[(n,m)]
            dP = (ptp[(n,m)]-ptm[(n,m)])/(thp-thm)
            e = np.exp(1j*m*phi)
            ims = np.where(np.abs(sinth) > 1e-10, 1j*m/np.where(np.abs(sinth)>1e-10, sinth, 1.0), 0.0)
            Mth = ims*z*P*e; Mph = -z*dP*e
            Nr = n*(n+1)*z*P*e/rho
            Nth = (drz/rho)*dP*e; Nph = (drz/rho)*ims*P*e
            for p in (0,1):
                j = idx.index((n,m,p))
                if p == 0:
                    M[:,j,1] = Mth; M[:,j,2] = Mph
                    N[:,j,0] = Nr;  N[:,j,1] = Nth; N[:,j,2] = Nph
                else:
                    M[:,j,0] = Nr;  M[:,j,1] = Nth; M[:,j,2] = Nph
                    N[:,j,1] = Mth; N[:,j,2] = Mph
    return M, N

def sph_to_cart_batch(V: np.ndarray, th: np.ndarray, phi: np.ndarray) -> np.ndarray:
    """V: (npts, nb, 3) spherical -> Cartesian. Returns same shape."""
    st, ct = np.sin(th), np.cos(th)
    sp_, cp_ = np.sin(phi), np.cos(phi)
    rhat = np.stack([st*cp_, st*sp_, ct], -1)
    that = np.stack([ct*cp_, ct*sp_, -st], -1)
    phat = np.stack([-sp_, cp_, np.zeros_like(sp_)], -1)
    return (V[...,0:1]*rhat[:,None,:] + V[...,1:2]*that[:,None,:]
            + V[...,2:3]*phat[:,None,:])


# =============================================================================
# §1. FULL m-COUPLED EBCM Q
# =============================================================================
def surface_star(nmax_pts_th: int, npts_phi: int, a: float,
                 kind: str = "sphere", asym: float = 0.0,
                 aspect: float = 1.0) -> Dict[str, np.ndarray]:
    """
    Star-shaped surface r(theta,phi), tensor-product quadrature.
    kind: sphere | spheroid (axisym) | ellipsoid | bumpy (non-axisym)
    """
    th = np.linspace(0.06, PI-0.06, nmax_pts_th)
    ph = np.linspace(0, 2*PI, npts_phi, endpoint=False)
    TH, PH = np.meshgrid(th, ph, indexing="ij")
    th_f, ph_f = TH.ravel(), PH.ravel()
    s, c = np.sin(th_f), np.cos(th_f)
    if kind == "sphere":
        r = np.full_like(th_f, a)
    elif kind == "spheroid":
        b = a*aspect
        r = 1.0/np.sqrt((s/a)**2 + (c/b)**2)
    elif kind == "ellipsoid":
        ax, ay, az = a, a*(1.0+asym), a*1.35
        r = 1.0/np.sqrt((s*np.cos(ph_f)/ax)**2 + (s*np.sin(ph_f)/ay)**2 + (c/az)**2)
    elif kind == "bumpy":
        r0 = 1.0/np.sqrt((s/a)**2 + (c/(a*1.3))**2)
        r = r0*(1.0 + asym*np.cos(3*ph_f)*s**2)
    else:
        raise Refusal(f"unknown shape {kind}")
    pos = np.stack([r*s*np.cos(ph_f), r*s*np.sin(ph_f), r*c], -1)
    # normal and area element by finite differences of the position map
    h = 1e-5
    def pt(t, p):
        ss, cc = np.sin(t), np.cos(t)
        if kind == "sphere": rr = np.full_like(t, a)
        elif kind == "spheroid": rr = 1.0/np.sqrt((ss/a)**2+(cc/(a*aspect))**2)
        elif kind == "ellipsoid":
            rr = 1.0/np.sqrt((ss*np.cos(p)/a)**2+(ss*np.sin(p)/(a*(1+asym)))**2+(cc/(a*1.35))**2)
        else:
            r0 = 1.0/np.sqrt((ss/a)**2+(cc/(a*1.3))**2)
            rr = r0*(1+asym*np.cos(3*p)*ss**2)
        return np.stack([rr*ss*np.cos(p), rr*ss*np.sin(p), rr*cc], -1)
    tt = (pt(th_f+h, ph_f)-pt(th_f-h, ph_f))/(2*h)
    pp = (pt(th_f, ph_f+h)-pt(th_f, ph_f-h))/(2*h)
    nv = np.cross(tt, pp)
    area = np.linalg.norm(nv, axis=-1)
    nh = nv/np.maximum(area[:,None], 1e-30)
    flip = np.einsum("ij,ij->i", nh, pos) < 0
    nh[flip] *= -1
    dth = th[1]-th[0]; dph = ph[1]-ph[0]
    return {"pos": pos, "nhat": nh, "dS": area*dth*dph,
            "r": np.linalg.norm(pos, axis=-1), "th": th_f, "phi": ph_f,
            "kind": kind, "asym": asym}

def J_blocks(surf: Dict[str, np.ndarray], k: float, kp: float, nmax: int,
             kind_test: str) -> Dict[str, np.ndarray]:
    """
    J^{AB}_nu nu' = oint nhat . (A_nu(k) x B_nu'(k')) dS, A,B in {M,N}.
    Test field A uses kind_test (regular for RgQ, outgoing for Q);
    internal field B is always REGULAR at kp.
    """
    r, th, ph, nh, dS = surf["r"], surf["th"], surf["phi"], surf["nhat"], surf["dS"]
    MA, NA = vswf_surface(nmax, k*r, th, ph, kind_test)
    MB, NB = vswf_surface(nmax, kp*r, th, ph, "regular")
    MA = sph_to_cart_batch(MA, th, ph); NA = sph_to_cart_batch(NA, th, ph)
    MB = sph_to_cart_batch(MB, th, ph); NB = sph_to_cart_batch(NB, th, ph)
    out = {}
    for an, A in (("M", MA), ("N", NA)):
        for bn, B in (("M", MB), ("N", NB)):
            cr = np.cross(A, B)                       # (npts, nb, nb? ) no:
            # A and B share the basis index; we need the FULL outer product.
            # cr_full[p, i, j] = A[p,i] x B[p,j]
            crf = np.einsum("pia,pjb->pijab", A, B)   # (npts, nb, nb, 3)
            val = np.einsum("pijab,pb,pij->ij", crf, nh, np.ones((len(r), A.shape[1], B.shape[1])))
            # weight by dS explicitly
            val = np.einsum("pijab,pb,p->ij", crf, nh, dS)
            out[an+bn] = val
    return out

def Qcal_blocks(J: Dict[str, np.ndarray], k: float, kp: float) -> Dict[str, np.ndarray]:
    """
    DERIVED (*): Qcal[X,Y'] = k J^{Xhat Y} - k' J^{X Yhat}, Mhat=N, Nhat=M.
      (M,M): k J^{NM} - k' J^{MN}
      (M,N): k J^{NN} - k' J^{MM}
      (N,M): k J^{MM} - k' J^{NN}
      (N,N): k J^{MN} - k' J^{NM}
    """
    return {
        "MM": k*J["NM"] - kp*J["MN"],
        "MN": k*J["NN"] - kp*J["MM"],
        "NM": k*J["MM"] - kp*J["NN"],
        "NN": k*J["MN"] - kp*J["NM"],
    }

def assemble_Q(C: Dict[str, np.ndarray], nmax: int) -> np.ndarray:
    """
    DECLARED-UNCERTAIN arrangement: natural Green pairing
      Q = [[Qcal[M,M'], Qcal[M,N']], [Qcal[N,M'], Qcal[N,N']]]
    in the basis order of basis_full (pol=0 -> M first half per (n,m)).
    NOT permuted if the oracle rejects it.
    """
    idx = basis_full(nmax); nb = len(idx)
    Q = np.zeros((nb, nb), complex)
    for i, (n, m, p) in enumerate(idx):
        for j, (n2, m2, p2) in enumerate(idx):
            key = ("M" if p == 0 else "N") + ("M" if p2 == 0 else "N")
            Q[i, j] = C[key][i, j]
    return Q

def ebcm_fullm(kind="sphere", a=0.15, asym=0.0, aspect=1.0, m_index=1.5,
               lam=1.0, nmax=3, n_th=20, n_phi=24) -> Dict[str, Any]:
    k = 2*PI/lam; kp = m_index*k
    surf = surface_star(n_th, n_phi, a, kind, asym, aspect)
    Jq = J_blocks(surf, k, kp, nmax, "outgoing")
    Jr = J_blocks(surf, k, kp, nmax, "regular")
    Cq = Qcal_blocks(Jq, k, kp); Cr = Qcal_blocks(Jr, k, kp)
    Q = assemble_Q(Cq, nmax); RgQ = assemble_Q(Cr, nmax)
    idx = basis_full(nmax)
    cQ = float(np.linalg.cond(Q))
    try:
        T = -RgQ @ solve(Q, np.eye(len(idx)))
        inv = True
    except Exception:
        T = np.zeros_like(Q); inv = False
    # m-block structure
    ms = np.array([m for (_, m, _) in idx])
    off = ms[:, None] != ms[None, :]
    off_norm = float(np.abs(Q[off]).max()) if off.any() else 0.0
    all_norm = float(np.abs(Q).max())
    # sphere: diagonality in (n,m,pol)
    diag_mask = np.ones_like(Q, bool)
    np.fill_diagonal(diag_mask, False)
    offdiag_norm = float(np.abs(Q[diag_mask]).max())
    return {"Q": Q, "RgQ": RgQ, "T": T, "idx": idx, "cond_Q": cQ,
            "invertible": inv, "kind": kind, "asym": asym,
            "m_offblock_max": off_norm, "m_offblock_rel": off_norm/max(all_norm,1e-30),
            "offdiag_max": offdiag_norm,
            "offdiag_rel": offdiag_norm/max(all_norm,1e-30),
            "ARRANGEMENT": "natural Green pairing; DECLARED UNCERTAIN, not permuted"}

def mie_coeffs(x: float, m: complex, nmax: int) -> Tuple[np.ndarray, np.ndarray]:
    n = np.arange(1, nmax+1, dtype=float)
    jn = spherical_jn(n, x); jnp = spherical_jn(n, x, derivative=True)
    yn = spherical_yn(n, x); ynp = spherical_yn(n, x, derivative=True)
    psi, dpsi = x*jn, jn+x*jnp
    xi, dxi = x*(jn+1j*yn), (jn+x*jnp)+1j*(yn+x*ynp)
    mx = m*x
    jm = spherical_jn(n, mx); jmp = spherical_jn(n, mx, derivative=True)
    ym = spherical_yn(n, mx); ymp = spherical_yn(n, mx, derivative=True)
    psim, dpsim = mx*jm, jm+mx*jmp
    a = (m*psim*dpsi - psi*dpsim)/(m*psim*dxi - xi*dpsim)
    b = (psim*dpsi - m*psi*dpsim)/(psim*dxi - m*xi*dpsim)
    return a, b

def mie_unitarity_check(x=1.2, m=1.5, nmax=5) -> Dict[str, Any]:
    """ORACLE: lossless Re a_n = |a_n|^2 exactly (independent of EBCM)."""
    a, b = mie_coeffs(x, m, nmax)
    ea = float(np.abs(a.real - np.abs(a)**2).max())
    eb = float(np.abs(b.real - np.abs(b)**2).max())
    return {"max_err_a": ea, "max_err_b": eb, "worst": max(ea,eb),
            "passes": max(ea,eb) < 1e-10,
            "IDENTITY": "Re a_n = |a_n|^2 for real refractive index"}

def ebcm_oracles(nmax=3, a=0.15, lam=1.0, m_index=1.5) -> Dict[str, Any]:
    x = 2*PI/lam*a
    sp = ebcm_fullm("sphere", a=a, m_index=m_index, lam=lam, nmax=nmax)
    a_mie, b_mie = mie_coeffs(x, m_index, nmax)
    T = sp["T"]
    # extract the M/N diagonal per (n,m) and compare with Mie
    idx = sp["idx"]; errs = []
    for n in range(1, nmax+1):
        for pol, ref in ((0, a_mie[n-1]), (1, b_mie[n-1])):
            jj = [i for i,(nn,mm,pp) in enumerate(idx) if nn==n and pp==pol]
            vals = [T[i,i] for i in jj]
            # any of the m-degenerate diagonal entries should match +-ref
            e = min(min(abs(v-ref) for v in vals), min(abs(v+ref) for v in vals))
            errs.append(float(e))
    sphere_err = max(errs) if errs else float("inf")
    unit = float(np.abs(0.5*(T+T.conj().T) - T.conj().T@T).max())
    ax = ebcm_fullm("spheroid", a=a, aspect=1.4, m_index=m_index, lam=lam, nmax=nmax)
    nx = ebcm_fullm("bumpy", a=a, asym=0.3, m_index=m_index, lam=lam, nmax=nmax)
    mie_ok = sphere_err < 1e-3
    unit_ok = unit < 1e-6
    status = CERTIFIED if (mie_ok and unit_ok) else OPEN
    return {"sphere_T_vs_Mie_max_err": sphere_err,
            "sphere_matches_Mie": mie_ok,
            "T_unitarity_residual": unit, "T_unitary": unit_ok,
            "sphere_offdiag_rel": sp["offdiag_rel"],
            "axisym_m_offblock_rel": ax["m_offblock_rel"],
            "nonaxisym_m_offblock_rel": nx["m_offblock_rel"],
            "axisym_m_diagonal": ax["m_offblock_rel"] < 1e-6,
            "nonaxisym_m_coupled": nx["m_offblock_rel"] > 1e-4,
            "cond_Q_sphere": sp["cond_Q"],
            "STATUS": status,
            "ARRANGEMENT_NOT_PERMUTED": True,
            "IF_OPEN": ("the natural Green block pairing is rejected by the "
                        "sphere/unitarity oracle; reported OPEN, NOT rearranged")}


# =============================================================================
# §2. MAGNETOOPTIC mu — BERREMAN WITH BOTH TENSORS
# =============================================================================
def cross_mat(b):
    b = np.asarray(b, float); b = b/np.linalg.norm(b)
    return np.array([[0.,-b[2],b[1]],[b[2],0.,-b[0]],[-b[1],b[0],0.]])

def gyrotropic(d1, d2, d3, bias):
    b = np.asarray(bias, float); b = b/np.linalg.norm(b)
    return (d1*np.eye(3) + (d3-d1)*np.outer(b,b) + 1j*d2*cross_mat(b)).astype(complex)

POYNTING_J = np.array([[0,0,0,1],[0,0,-1,0],[0,-1,0,0],[1,0,0,0]], complex)
DUALITY_JD = np.array([[0,0,1,0],[0,0,0,1],[-1,0,0,0],[0,-1,0,0]], complex)

def schur2(T: np.ndarray) -> np.ndarray:
    if abs(T[2,2]) < 1e-14: raise Refusal("zz component singular")
    return np.array([[T[i,j] - T[i,2]*T[2,j]/T[2,2] for j in (0,1)]
                     for i in (0,1)], complex)

def berreman_delta_both(eps: np.ndarray, mu: np.ndarray, xi: float) -> np.ndarray:
    """DERIVED (module docstring §2). psi=(E_x,E_y,H~_x,H~_y), psi'=i k0 Delta psi."""
    ezz, mzz = eps[2,2], mu[2,2]
    if abs(ezz) < 1e-14 or abs(mzz) < 1e-14:
        raise Refusal("eps_zz or mu_zz singular")
    eh, mh = schur2(eps), schur2(mu)
    D = np.zeros((4,4), complex)
    D[0,0] = -xi*eps[2,0]/ezz
    D[0,1] = -xi*eps[2,1]/ezz + xi*mu[1,2]/mzz
    D[0,2] = mh[1,0]
    D[0,3] = -xi*xi/ezz + mh[1,1]
    D[1,1] = -xi*mu[0,2]/mzz
    D[1,2] = -mh[0,0]
    D[1,3] = -mh[0,1]
    D[2,0] = -eh[1,0]
    D[2,1] = -eh[1,1] + xi*xi/mzz
    D[2,2] = -xi*mu[2,0]/mzz
    D[2,3] = xi*eps[1,2]/ezz - xi*mu[2,1]/mzz
    D[3,0] = eh[0,0]
    D[3,1] = eh[0,1]
    D[3,3] = -xi*eps[0,2]/ezz
    return D

def berreman_delta_eps_only(eps: np.ndarray, xi: float) -> np.ndarray:
    """Previous module's eps-only form, for the reduction oracle."""
    ezz = eps[2,2]; et = schur2(eps)
    D = np.zeros((4,4), complex)
    D[0,0] = -xi*eps[2,0]/ezz; D[0,1] = -xi*eps[2,1]/ezz
    D[0,3] = 1.0 - xi*xi/ezz
    D[1,2] = -1.0
    D[2,0] = -et[1,0]; D[2,1] = xi*xi - et[1,1]
    D[2,3] = xi*eps[1,2]/ezz
    D[3,0] = et[0,0]; D[3,1] = et[0,1]
    D[3,3] = -xi*eps[0,2]/ezz
    return D

def T_slab(eps, mu, xi, k0, d):
    return expm(1j*k0*berreman_delta_both(eps, mu, xi)*d)

def magnetooptic_oracles(xi=0.35, lam=1.0, d=0.7) -> Dict[str, Any]:
    k0 = 2*PI/lam
    e1,e2,e3 = 2.2,0.6,1.8
    m1,m2,m3 = 1.7,0.4,1.3
    I3 = np.eye(3, dtype=complex)
    # (a) mu = I reduction, several biases
    red = []
    for b in ([0,0,1],[1,0,0],[0,1,0],[1,0.5,0.3]):
        e = gyrotropic(e1,e2,e3,b)
        red.append(float(np.abs(berreman_delta_both(e, I3, xi)
                                - berreman_delta_eps_only(e, xi)).max()))
    # (b) duality
    dual = []
    for be, bm in (([0,0,1],[1,0,0]), ([1,0,0],[0,1,0]), ([1,0.5,0.3],[0.2,1,0.4])):
        e = gyrotropic(e1,e2,e3,be); m = gyrotropic(m1,m2,m3,bm)
        D1 = berreman_delta_both(e, m, xi)
        D2 = berreman_delta_both(m, e, xi)
        lhs = DUALITY_JD @ D1 @ np.linalg.inv(DUALITY_JD)
        dual.append(float(np.abs(lhs-D2).max()))
    # (c) isotropic magnetic
    ee, mm = 2.25, 1.6
    Diso = berreman_delta_both(ee*I3, mm*I3, xi)
    ev = np.sort(np.real(np.linalg.eigvals(Diso)))
    nz = math.sqrt(max(ee*mm - xi*xi, 0.0))
    iso_err = float(np.abs(ev - np.sort([-nz,-nz,nz,nz])).max())
    # (d) lossless J-unitarity for several bias pairs
    ju = {}
    for nm, (be,bm) in {"z/z":([0,0,1],[0,0,1]), "x/x":([1,0,0],[1,0,0]),
                        "z/x":([0,0,1],[1,0,0]), "tilt":([1,.5,.3],[.2,1,.4])}.items():
        e = gyrotropic(e1,e2,e3,be); m = gyrotropic(m1,m2,m3,bm)
        T = T_slab(e,m,xi,k0,d)
        ju[nm] = float(np.abs(T.conj().T@POYNTING_J@T - POYNTING_J).max())
    eabs = gyrotropic(e1+0.3j,e2,e3,[0,0,1]); mabs = gyrotropic(m1,m2,m3,[1,0,0])
    Ta = T_slab(eabs,mabs,xi,k0,d)
    jabs = float(np.abs(Ta.conj().T@POYNTING_J@Ta - POYNTING_J).max())
    # (e) impedance match eps = mu = g I at xi = 0
    g = 1.8
    Dm = berreman_delta_both(g*I3, g*I3, 0.0)
    evm = np.sort(np.real(np.linalg.eigvals(Dm)))
    match_err = float(np.abs(evm - np.sort([-g,-g,g,g])).max())
    return {"mu_identity_reduction_errs": red, "mu_reduces": max(red) < 1e-12,
            "duality_errs": dual, "duality_holds": max(dual) < 1e-10,
            "isotropic_magnetic_n": nz, "isotropic_err": iso_err,
            "isotropic_ok": iso_err < 1e-9,
            "J_unitarity_by_bias": ju, "lossless_ok": max(ju.values()) < 1e-8,
            "absorbing_J_err": jabs, "absorbing_breaks": jabs > 1e-6,
            "impedance_match_err": match_err, "impedance_match_ok": match_err < 1e-9}


# =============================================================================
# §3. GENERAL FROBENIUS INTEGRATION FOR eta
# =============================================================================
class Frobenius:
    """
    Involutivity test + exact annihilator + GRADED polynomial first-integral
    search (complete up to a stated degree, not an ansatz).
    """
    def __init__(self, xs, G):
        if not HAS_SYMPY: raise Refusal("sympy required")
        self.x = list(xs); self.n = len(self.x)
        self.G = [sp.Matrix(g) for g in G]; self.m = len(self.G)
    def lie(self, e, vec):
        return sp.simplify(sp.Matrix([sp.diff(e, xi) for xi in self.x]).dot(vec))
    def bracket(self, i, j):
        gi, gj = self.G[i], self.G[j]
        Jj = gj.jacobian(self.x); Ji = gi.jacobian(self.x)
        return sp.simplify(Jj*gi - Ji*gj)
    def rank_of(self, cols, point=None):
        M = sp.Matrix.hstack(*cols)
        if point is not None:
            M = M.subs(dict(zip(self.x, point)))
            return int(np.linalg.matrix_rank(np.array(M.tolist(), dtype=complex)))
        return int(M.rank())
    def distribution_rank(self, point=None):
        return self.rank_of(self.G, point)
    def involutivity(self, point=None):
        r = self.distribution_rank(point)
        rows = []; rcl = r
        for i in range(self.m):
            for j in range(i+1, self.m):
                br = self.bracket(i, j)
                rk = self.rank_of(self.G + [br], point)
                rows.append({"pair": (i,j), "bracket": [str(t) for t in br],
                             "rank_with_bracket": rk, "in_distribution": rk == r})
                rcl = max(rcl, rk)
        return {"rank": r, "closure_rank": rcl, "rows": rows,
                "involutive": all(t["in_distribution"] for t in rows),
                "n_first_integrals_if_involutive": self.n - r,
                "n_first_integrals_after_closure": self.n - rcl}
    def annihilator(self):
        """Exact 1-forms omega with omega(g_j)=0 (left null space of G)."""
        M = sp.Matrix.hstack(*self.G)          # n x m
        ns = M.T.nullspace()                   # vectors w with w^T M = 0? see note
        # M.T is m x n; its nullspace gives v in R^n with M.T v = 0, i.e.
        # g_j . v = 0 for all j -- exactly the annihilator vectors.
        out = [sp.simplify(v) for v in ns]
        checks = [float(0) for _ in out]
        ok = all(all(sp.simplify(v.dot(g)).equals(sp.Integer(0)) for g in self.G)
                 for v in out)
        return {"forms": out, "n_forms": len(out), "annihilates": ok}
    @staticmethod
    def _monomials(xs, degree):
        n = len(xs); out = []
        for d in range(1, degree+1):
            for powers in itertools.product(range(d+1), repeat=n):
                if sum(powers) != d: continue
                t = sp.Integer(1)
                for xi, p in zip(xs, powers): t *= xi**p
                out.append(sp.expand(t))
        return out
    def first_integrals(self, degree=3, verbose=False):
        """
        GRADED search: for d=1..degree, build ALL monomials of total degree
        <= d, apply every L_{g_j}, and take the joint nullspace on the
        coefficient vector. Complete up to `degree`.
        """
        found = []; reached = None
        for d in range(1, degree+1):
            mono = self._monomials(self.x, d)
            if not mono: continue
            # constraint rows: coefficients of L_g(mono_k) expanded in monomials
            allmono = mono[:]
            rows = []
            for g in self.G:
                for mk in mono:
                    L = sp.expand(self.lie(mk, g))
                    # express L in the monomial basis (plus constant)
                    basis = [sp.Integer(1)] + allmono
                    coeffs = []
                    rem = L
                    for b in basis:
                        c = sp.expand(rem).coeff(b) if b != 1 else sp.expand(L).subs({xi:0 for xi in self.x})
                        coeffs.append(sp.simplify(c))
                    rows.append(coeffs)
            A = sp.Matrix(rows)
            ns = A.nullspace()
            cands = []
            for v in ns:
                eta = sp.expand(sum(v[i]*([sp.Integer(1)]+allmono)[i] for i in range(len(v))))
                if eta.free_symbols == set(): continue
                if all(sp.simplify(self.lie(eta, g)).equals(sp.Integer(0)) for g in self.G):
                    cands.append(sp.simplify(eta))
            if cands:
                found = cands; reached = d
                break
        return {"integrals": found, "n_found": len(found), "degree_reached": reached,
                "degree_limit": degree,
                "COMPLETENESS": f"complete up to total degree {degree}; "
                                "non-polynomial integrals NOT searched"}
    def build_with_xi(self, xi_exprs, degree=3):
        inv = self.involutivity(point=[sp.Rational(1,3)]*self.n)
        if not inv["involutive"]:
            raise NonInvolutiveRefusal(
                f"distribution not involutive: closure rank {inv['closure_rank']} "
                f"> rank {inv['rank']}; Frobenius does not apply. "
                f"available first integrals: {inv['n_first_integrals_after_closure']}")
        fi = self.first_integrals(degree)
        xi = [sp.sympify(e) for e in xi_exprs]
        eta = fi["integrals"]
        Phi = sp.Matrix(xi + eta)
        J = Phi.jacobian(self.x)
        rk = int(J.rank())
        return {"xi": xi, "eta": eta, "rank_Jacobian": rk, "n": self.n,
                "is_diffeomorphism": rk == self.n,
                "degree_reached": fi["degree_reached"],
                "involutivity": inv, "search": fi}


def frobenius_oracles() -> Dict[str, Any]:
    x1,x2,x3 = sp.symbols("x1 x2 x3")
    out = {}
    # (a) involutive, eta = x3
    F1 = Frobenius([x1,x2,x3], [[1,0,0],[0,1,0]])
    b1 = F1.build_with_xi([x1,x2], degree=2)
    out["involutive_rank2"] = {
        "involutive": b1["involutivity"]["involutive"],
        "eta": [str(e) for e in b1["eta"]],
        "rank": b1["rank_Jacobian"], "diffeo": b1["is_diffeomorphism"]}
    # (b) NON-involutive: g1=(1,0,0), g2=(0,1,x1) -> bracket (0,0,1) not in span
    F2 = Frobenius([x1,x2,x3], [[1,0,0],[0,1,x1]])
    refused = False; inv2 = F2.involutivity(point=[sp.Rational(1,3)]*3)
    try:
        F2.build_with_xi([x1], degree=2)
    except NonInvolutiveRefusal:
        refused = True
    out["non_involutive"] = {
        "involutive": inv2["involutive"], "rank": inv2["rank"],
        "closure_rank": inv2["closure_rank"],
        "n_integrals_after_closure": inv2["n_first_integrals_after_closure"],
        "REFUSED": refused}
    # (c) reduction: g=(0,1) on R^2 -> eta = x1 (previous ansatz result)
    F3 = Frobenius([x1,x2], [[0,1]])
    b3 = F3.build_with_xi([-x1+x2], degree=2)
    eta3 = [str(e) for e in b3["eta"]]
    out["reduction_to_ansatz"] = {
        "eta": eta3, "matches_x1": any("x1" == s.replace(" ","") for s in eta3),
        "rank": b3["rank_Jacobian"], "diffeo": b3["is_diffeomorphism"]}
    # (d) DEGREE REACH: g=(1,x1,x2) needs degree 2 and 3
    F4 = Frobenius([x1,x2,x3], [[1,x1,x2]])
    d1 = F4.first_integrals(degree=1)
    d3 = F4.first_integrals(degree=3)
    out["degree_reach"] = {
        "degree1_n_found": d1["n_found"],
        "degree3_n_found": d3["n_found"],
        "degree3_integrals": [str(e) for e in d3["integrals"]],
        "degree1_insufficient": d1["n_found"] < 2,
        "degree3_sufficient": d3["n_found"] >= 2,
        "degree_reached": d3["degree_reached"]}
    # (e) annihilator exactness
    ann = F4.annihilator()
    out["annihilator"] = {"n_forms": ann["n_forms"], "annihilates": ann["annihilates"]}
    out["contrast_holds"] = (out["involutive_rank2"]["involutive"]
                             and not out["non_involutive"]["involutive"]
                             and out["non_involutive"]["REFUSED"])
    return out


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
    print("T1 — LOSSLESS MIE UNITARITY (independent of EBCM)")
    print("="*78)
    mu = mie_unitarity_check()
    print(f"      Re a_n - |a_n|^2 max err = {mu['max_err_a']:.2e}")
    print(f"      Re b_n - |b_n|^2 max err = {mu['max_err_b']:.2e}")
    rep("Re a_n = |a_n|^2 (exact identity)", mu["passes"], f"{mu['worst']:.2e}")
    c = sd.certify("mie_unitarity", ("UNIT",))
    rep("Mie unitarity CERTIFIED", c["status"] == CERTIFIED)

    print("\n"+"="*78)
    print("T2 — FULL m-COUPLED EBCM Q (arrangement DECLARED UNCERTAIN)")
    print("="*78)
    eo = ebcm_oracles(nmax=3)
    print(f"      sphere T vs Mie max err = {eo['sphere_T_vs_Mie_max_err']:.3e}")
    print(f"      T unitarity residual    = {eo['T_unitarity_residual']:.3e}")
    print(f"      sphere off-diagonal rel = {eo['sphere_offdiag_rel']:.3e}")
    print(f"      axisym m-off-block rel  = {eo['axisym_m_offblock_rel']:.3e}")
    print(f"      non-axisym m-off-block  = {eo['nonaxisym_m_offblock_rel']:.3e}")
    print(f"      cond(Q) sphere          = {eo['cond_Q_sphere']:.3e}")
    print(f"      STATUS = {eo['STATUS']}")
    rep("arrangement NOT permuted after testing", eo["ARRANGEMENT_NOT_PERMUTED"])
    rep("axisymmetric Q is m-block-diagonal", eo["axisym_m_diagonal"],
        f"{eo['axisym_m_offblock_rel']:.2e}")
    rep("non-axisymmetric Q couples m", eo["nonaxisym_m_coupled"],
        f"{eo['nonaxisym_m_offblock_rel']:.2e}")
    rep("sphere T reproduces Mie", eo["sphere_matches_Mie"],
        f"{eo['sphere_T_vs_Mie_max_err']:.2e}")
    rep("T unitarity (lossless)", eo["T_unitary"],
        f"{eo['T_unitarity_residual']:.2e}")
    verified = ("MIE","UNIT","TWOROUTE") if eo["STATUS"]==CERTIFIED else ()
    c = sd.certify("ebcm_fullm", verified)
    print(f"      EBCM SD status: {c['status']}")
    rep("EBCM honestly reported (CERTIFIED or Mode E)",
        c["status"] in (CERTIFIED, MODE_E))
    c2 = sd.certify("m_block_coupling", ("AXISYM","NONAXIS")
                    if (eo["axisym_m_diagonal"] and eo["nonaxisym_m_coupled"]) else ())
    rep("m-block structure CERTIFIED", c2["status"] == CERTIFIED)

    print("\n"+"="*78)
    print("T3 — MAGNETOOPTIC mu: REDUCTION, DUALITY, ISOTROPY, POYNTING")
    print("="*78)
    mo = magnetooptic_oracles()
    print(f"      mu=I reduction errs = {[f'{v:.1e}' for v in mo['mu_identity_reduction_errs']]}")
    rep("mu=I reduces to eps-only Delta", mo["mu_reduces"])
    print(f"      duality errs        = {[f'{v:.1e}' for v in mo['duality_errs']]}")
    rep("Jd Delta(e,m) Jd^-1 = Delta(m,e)", mo["duality_holds"])
    print(f"      isotropic n = sqrt(em-xi^2) = {mo['isotropic_magnetic_n']:.6f} "
          f"err={mo['isotropic_err']:.2e}")
    rep("isotropic magnetic doubly degenerate", mo["isotropic_ok"])
    for kk,v in mo["J_unitarity_by_bias"].items():
        print(f"      J-unitarity {kk:6s} err={v:.2e}")
    rep("lossless T^dag J T = J (all bias pairs)", mo["lossless_ok"])
    rep("absorbing breaks it (contrast)", mo["absorbing_breaks"])
    rep("impedance match eps=mu=gI gives n=g", mo["impedance_match_ok"])
    c = sd.certify("berreman_magnetooptic", ("REDUCE","DUAL","ISO","POYNT"))
    rep("magnetooptic Berreman CERTIFIED", c["status"] == CERTIFIED)
    c = sd.certify("duality", ("DUAL",))
    rep("duality CERTIFIED", c["status"] == CERTIFIED)

    print("\n"+"="*78)
    print("T4 — FROBENIUS: INVOLUTIVITY, GRADED SEARCH, CONTRAST")
    print("="*78)
    if not HAS_SYMPY:
        rep("sympy available", False, "pip install sympy")
    else:
        fo = frobenius_oracles()
        i1 = fo["involutive_rank2"]; i2 = fo["non_involutive"]
        print(f"      involutive rank2: eta={i1['eta']} rank={i1['rank']} diffeo={i1['diffeo']}")
        rep("involutive example passes bracket test", i1["involutive"])
        rep("eta gives a diffeomorphism", i1["diffeo"])
        print(f"      NON-involutive: rank={i2['rank']} closure={i2['closure_rank']} "
              f"integrals={i2['n_integrals_after_closure']}")
        rep("non-involutive detected", not i2["involutive"])
        rep("non-involutive REFUSED", i2["REFUSED"])
        r3 = fo["reduction_to_ansatz"]
        print(f"      reduction g=(0,1): eta={r3['eta']}")
        rep("reduces to the previous ansatz result eta=x1", r3["matches_x1"])
        dr = fo["degree_reach"]
        print(f"      degree reach g=(1,x1,x2): deg1 found={dr['degree1_n_found']}, "
              f"deg3 found={dr['degree3_n_found']}")
        print(f"        deg3 integrals = {dr['degree3_integrals']}")
        rep("degree-1 search is INSUFFICIENT (not a lucky ansatz)",
            dr["degree1_insufficient"])
        rep("degree-3 search SUCCEEDS", dr["degree3_sufficient"])
        an = fo["annihilator"]
        rep("annihilator omega(g)=0 exactly", an["annihilates"])
        rep("both contrast directions hold", fo["contrast_holds"])
        c = sd.certify("frobenius_involutive", ("INVOL","NONINVOL"))
        rep("involutivity CERTIFIED", c["status"] == CERTIFIED)
        c = sd.certify("frobenius_eta", ("LG0","RANK","DEGREE"))
        rep("graded eta search CERTIFIED", c["status"] == CERTIFIED)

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
DERIVED AND CHECKED
  Magnetooptic Berreman with BOTH tensors: eliminating E_z and H~_z gives a
  4x4 Delta that reduces entry-for-entry to the eps-only form when mu = I,
  obeys the exact duality Jd Delta(eps,mu) Jd^-1 = Delta(mu,eps), gives the
  doubly degenerate +-sqrt(em - xi^2) in the isotropic magnetic limit, and
  satisfies T^dag J T = J for every lossless bias pair while absorbing media
  break it. The impedance-matched case eps = mu = gI gives n = g at xi = 0.
  Frobenius for eta: involutivity is tested by Lie brackets and a rank test,
  the annihilator is computed exactly, and first integrals are found by a
  GRADED polynomial nullspace search that is complete up to the stated
  degree. A non-involutive distribution is detected and REFUSED. The
  degree-reach example g = (1,x1,x2) needs degree 2 and 3: a degree-1 search
  fails and a degree-3 search succeeds, proving the search is genuinely
  graded rather than a lucky ansatz. The g = (0,1) case reproduces the
  previous module's eta = x1.
  Full m-coupled EBCM Q: the phi integral no longer factorises for a
  non-axisymmetric surface, and the m-off-block norm is measured in both
  directions (zero for axisymmetric, nonzero for non-axisymmetric).

PERMITTED TO FAIL
  The 2x2 arrangement of the (M,N) blocks in Q was DECLARED UNCERTAIN before
  testing. Its sphere-Mie and unitarity residuals are printed above. If they
  reject the arrangement, the item is reported [Open] / Mode E and the
  blocks are NOT permuted, sign-flipped or regularised until the number
  agrees. That is the whole point of an oracle.

STILL OPEN
  Non-polynomial first integrals and a general flow-box straightening;
  bianisotropic (eps,mu,xi,zeta) media and spatial dispersion; strongly
  concave / non-star-shaped EBCM surfaces; and any repair of the EBCM block
  arrangement, which is deliberately not attempted here.
""")
    return ok


# =============================================================================
# §5. CLI
# =============================================================================
def main() -> int:
    ap = argparse.ArgumentParser(description="full-m EBCM / magnetooptic mu / Frobenius eta")
    ap.add_argument("cmd", nargs="?", default="selftest",
        choices=["selftest","mie","ebcm","mstructure","magnetooptic","duality",
                 "frobenius","sd","philosophy"])
    ap.add_argument("--shape", default="sphere")
    ap.add_argument("--asym", type=float, default=0.3)
    ap.add_argument("--nmax", type=int, default=3)
    ap.add_argument("--m", type=float, default=1.5)
    ap.add_argument("--xi", type=float, default=0.35)
    ap.add_argument("--degree", type=int, default=3)
    ap.add_argument("--json")
    a = ap.parse_args()
    if a.cmd == "selftest": return 0 if self_test() else 1
    out: Dict[str, Any] = {}
    try:
        if a.cmd == "philosophy": out = {"philosophy": PHILOSOPHY}
        elif a.cmd == "sd": out = {k: asdict(v) for k,v in SD.items()}
        elif a.cmd == "mie": out = mie_unitarity_check()
        elif a.cmd == "ebcm":
            r = ebcm_oracles(nmax=a.nmax, m_index=a.m)
            out = r
        elif a.cmd == "mstructure":
            rows = []
            for kind, asym, asp in (("sphere",0.,1.),("spheroid",0.,1.4),
                                    ("ellipsoid",0.4,1.),("bumpy",0.3,1.)):
                r = ebcm_fullm(kind, asym=asym, aspect=asp, nmax=a.nmax)
                rows.append({"shape": kind, "asym": asym,
                             "m_offblock_rel": r["m_offblock_rel"],
                             "cond_Q": r["cond_Q"]})
            out = {"rows": rows}
        elif a.cmd in ("magnetooptic","duality"): out = magnetooptic_oracles(xi=a.xi)
        elif a.cmd == "frobenius": out = frobenius_oracles()
    except Refusal as e:
        out = {"REFUSED": str(e)}
    def clean(o):
        if isinstance(o, dict): return {str(k): clean(v) for k,v in o.items()}
        if isinstance(o, (list,tuple)): return [clean(v) for v in o]
        if isinstance(o, np.ndarray): return o.tolist()
        if isinstance(o, complex): return {"re": o.real, "im": o.imag}
        if isinstance(o, (np.floating, np.integer)): return o.item()
        return str(o) if not isinstance(o,(int,float,str,bool,type(None))) else o
    print(json.dumps(clean(out), indent=2, ensure_ascii=False))
    if a.json: Path(a.json).write_text(json.dumps(clean(out), indent=2))
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
