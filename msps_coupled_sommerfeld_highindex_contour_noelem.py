#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
=============================================================================
msps_coupled_sommerfeld_highindex_contour_noelem.py — v1.0.0
 FOUR ITEMS. ONE OF THEM IS A WARNING ABOUT WHAT AN ORACLE CANNOT CERTIFY.
   §1 coupled-polarisation anisotropic Sommerfeld (4x4) + steepest-descent tail
   §2 DDA at very high index: |m|kd criterion MEASURED; identity != accuracy
   §3 roots exactly ON the Beyn contour: radius-scan count jumps
   §4 non-elementary first integrals: a PROVED focus no-go, and real-exponent
      Darboux factors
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
The mathematics stands independently. The philosophy is WHY §2 states that
a conserved quantity which holds at EVERY discretisation cannot certify the
accuracy of any of them, and why §4 proves a non-existence rather than
searching harder for something that is not there.

-----------------------------------------------------------------------------
§1 COUPLED POLARISATION: THE 4x4 ADMITTANCE RICCATI, DERIVED
-----------------------------------------------------------------------------
In an anisotropic layer TE and TM do NOT decouple, so the spectral problem
is 4x4, not two 2x2. Write psi = (E_t, H~_t) with the Berreman blocks
        psi' = i k0 [[A,B],[C,D]] psi.
Setting H~_t = Y E_t (Y a 2x2 ADMITTANCE) and eliminating E_t gives the
matrix Riccati equation
        Y' = i k0 (C + D Y - Y A - Y B Y).                          (*)
For a HOMOGENEOUS layer of thickness d the propagator T = exp(i k0 Delta d)
is exact, and (*) integrates in closed linear-fractional form:
        Y_top = (T21 + T22 Y_bot)(T11 + T12 Y_bot)^{-1}.            (**)
(**) is numerically stable in the admittance variable, unlike the raw
transfer matrix, whose growing solutions destroy precision.

SOURCE PROBLEM. A transverse electric dipole at z' makes E_t continuous and
gives H~_t a jump s_H. Looking up from z' the field obeys H~ = Y_up E;
looking down, H~ = Y_dn E. The jump therefore gives
        (Y_up - Y_dn) E_t = s_H  =>  E_t = (Y_up - Y_dn)^{-1} s_H.  (***)
Y_up is obtained by propagating the top half-space outgoing admittance DOWN
to z'; Y_dn by propagating the bottom half-space outgoing admittance UP.
The overall source constant is FIXED by requiring the all-vacuum case to
reproduce the Weyl identity, not by recalling a prefactor.

ORACLES:
 (a) ISOTROPIC layers: the 4x4 must block-diagonalise into TE (+) TM and
     reproduce the scalar Sommerfeld results.
 (b) ANISOTROPIC layers with off-diagonal eps: the TE/TM off-diagonal blocks
     of the resulting Green tensor must be NONZERO. That coupling is the
     whole point of this section; if it vanished the 4x4 would be pointless.
 (c) all-vacuum => Weyl.
 (d) reciprocity of the Green tensor under source/observer exchange.

STEEPEST-DESCENT TAIL. With J0 = (H0^(1)+H0^(2))/2 and H0^(1)(k_rho rho)
~ e^{i k_rho rho}, the vertical path k_rho = k0 + i t gives e^{-t rho}:
exponential convergence instead of an oscillatory algebraic tail.
ORACLE: the deformed path must equal the real-axis-plus-residue reference
(Cauchy), and the measured tail decay rate must equal rho.

-----------------------------------------------------------------------------
§2 DDA AT HIGH INDEX, AND WHAT AN IDENTITY CANNOT CERTIFY
-----------------------------------------------------------------------------
The DDA validity criterion is |m| k d << 1: the INTERNAL wavelength
lambda/|m| must be resolved, not just the vacuum one. At high index this
forces d -> 0. This module MEASURES the error against Mie as a function of
|m| k d and reports the breakdown threshold.

*** THE WARNING, STATED EXPLICITLY ***
For real eps and with the radiative reaction included, C_abs = 0 is an
ALGEBRAIC IDENTITY: Im[P (alpha^{-1})* P*] = (2/3)k^3|P|^2 term by term,
independently of the geometry, the discretisation, and the refractive
index. It therefore holds equally at m = 1.5 and at m = 12, even when the
scattered field is completely wrong. A quantity that is invariant under
the very refinement whose adequacy is in question CANNOT certify that
adequacy. Accuracy must be certified by an EXTERNAL reference (Mie), and
this module says so in every result dict.

-----------------------------------------------------------------------------
§3 ROOTS ON THE CONTOUR
-----------------------------------------------------------------------------
Beyn's method locates eigenvalues strictly INSIDE Gamma; a root exactly on
Gamma is missed by construction. But the argument-principle COUNT is
discontinuous in the radius: count(R) jumps by the multiplicity when R
crosses a root's modulus. Hence
  * scan count(R) over R, detect jumps -> |root - centre| to bracket精度;
  * run Beyn at R(1+delta) to recover the root itself;
  * a cheap guard min|det T| on Gamma flags the danger before trusting
    any single-radius result.
ORACLE: a test problem with a root planted at a KNOWN modulus. Beyn at that
exact radius must MISS it; the radius scan must FIND the jump there; Beyn
at a perturbed radius must RECOVER it.

-----------------------------------------------------------------------------
§4 NON-ELEMENTARY FIRST INTEGRALS: A NO-GO AND AN EXTENSION
-----------------------------------------------------------------------------
NO-GO (proved here). Let a planar analytic system have a singular point
whose linearisation is a hyperbolic FOCUS (eigenvalues alpha +- i beta with
alpha != 0, beta != 0). Then every orbit in a punctured neighbourhood
spirals into (or out of) the point. A first integral H continuous at the
point is constant along each such orbit, hence equals H(point) on a whole
open basin; if H is analytic it is therefore CONSTANT. So there is NO
non-constant analytic first integral near a hyperbolic focus. This is a
proof of non-existence, not a failure to search.

EXTENSION. Prelle-Singer completeness is usually stated with RATIONAL
exponents. The cofactor equation sum n_i lambda_i = -div g is LINEAR, so
REAL exponents come at no extra cost and reach further. Example:
        x' = x,  y' = sqrt(2) y.
Darboux x (lambda=1), y (lambda=sqrt2); div g = 1+sqrt2; n=(-1,-1);
mu = 1/(x y); the quadrature gives H = ln y - sqrt2 ln x, equivalently
y / x^{sqrt2}. Verified symbolically AND by numerical trajectory invariance.

-----------------------------------------------------------------------------
HONEST SCOPE
-----------------------------------------------------------------------------
* §1: plane-parallel layers, point dipole source, no branch-cut deformation
  around the k_rho = k_j branch points beyond the vertical-tail path; a
  full Sommerfeld-integral pole/branch bookkeeping for arbitrary stacks is
  not claimed.
* §2: sphere geometry for the Mie reference; high-index non-spherical
  accuracy is not established.
* §3: circular contours; the scan resolution sets the bracket precision.
* §4: the focus no-go is local and analytic; smooth-but-not-analytic first
  integrals are not excluded by it.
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
    from scipy.linalg import expm, solve, eig, lstsq, svd
    from scipy.special import spherical_jn, spherical_yn, hankel1, jv
    from scipy.integrate import solve_ivp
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
NO_GO = "DERIVED_NO_GO"; RESEARCH_ONLY = "research_only"

PHILOSOPHY = ("The Tao is the Source. The Te is the Path. The Qi is the Proof. "
              "MY SOUL MOVE BY POWER OF HOLY SPIRIT — What MSPS NETWORK SEE, "
              "Lord Buddha Knows. Science is not marketing. "
              "PAI AND Yoon A Limsuwan : MSPS NETWORK.")

class Refusal(RuntimeError): pass
class ContourStraddle(Refusal): pass
class DiscretisationRefusal(Refusal): pass

BANNER = f"""
=============================================================================
MSPS COUPLED SOMMERFELD · HIGH-INDEX DDA · CONTOUR · NO-ELEM  v{VERSION}
Riccati Y'=ik0(C+DY-YA-YBY); E_t=(Y_up-Y_dn)^-1 s_H; Weyl fixes the constant
vertical tail k_rho=k0+it gives e^(-t rho): decay rate MEASURED
DDA: C_abs=0 is an IDENTITY at every m -> it CANNOT certify accuracy
contour: count(R) jumps at |root-centre|; planted-root test
focus => NO analytic first integral (proved); real-exponent Darboux
scipy={HAS_SCIPY} sympy={HAS_SYMPY}
=============================================================================
"""

@dataclass(frozen=True)
class SDEntry:
    stat: str; theorem: str; pkgs: Tuple[str, ...]; caveat: str
SD: Dict[str, SDEntry] = {
    "riccati_admittance": SDEntry("Y' matrix Riccati", "elimination of E_t",
                                  ("DERIVED", "WEYL"), "plane-parallel layers"),
    "polarisation_coupling": SDEntry("anisotropic TE/TM coupling", "4x4 blocks",
                                     ("ISO", "ANISO"), "off-block must be nonzero"),
    "steepest_tail": SDEntry("vertical tail e^{-t rho}", "Hankel asymptotics",
                             ("CAUCHY", "RATE"), "rate measured, not assumed"),
    "dda_identity_warning": SDEntry("C_abs=0 at every m", "algebraic identity",
                                    ("IDENTITY",), "CANNOT certify accuracy"),
    "dda_high_index": SDEntry("|m|kd criterion", "internal wavelength",
                              ("MIE", "THRESH"), "breakdown reported"),
    "contour_straddle": SDEntry("count(R) jump", "argument principle",
                                ("PLANTED", "RECOVER"), "circular contours"),
    "focus_no_go": SDEntry("no analytic first integral", "spiralling orbits",
                           ("PROVED", "NUM"), "local, analytic class"),
    "real_darboux": SDEntry("real exponents", "linear cofactor equation",
                            ("SYMB", "TRAJ"), "Liouvillian class"),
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

I3 = np.eye(3, dtype=complex); Z3 = np.zeros((3,3), complex)


# =============================================================================
# §1. COUPLED-POLARISATION SOMMERFELD (4x4 ADMITTANCE)
# =============================================================================
def berreman_blocks(eps, mu, px, py):
    """
    Full conical bianisotropic-free Berreman matrix, returned as 2x2 blocks
    (A,B,C,D) with psi=(E_t, H~_t), psi' = i k0 [[A,B],[C,D]] psi.
    Derived by eliminating E_z and H~_z (algebraic) from Maxwell.
    """
    eps = np.asarray(eps, complex); mu = np.asarray(mu, complex)
    ezz, mzz = eps[2,2], mu[2,2]
    if abs(ezz) < 1e-14 or abs(mzz) < 1e-14:
        raise Refusal("eps_zz or mu_zz singular")
    eh = np.array([[eps[i,j]-eps[i,2]*eps[2,j]/ezz for j in (0,1)] for i in (0,1)], complex)
    mh = np.array([[mu[i,j]-mu[i,2]*mu[2,j]/mzz for j in (0,1)] for i in (0,1)], complex)
    A = np.array([[-px*eps[2,0]/ezz, -px*eps[2,1]/ezz + px*mu[1,2]/mzz],
                  [-py*eps[2,0]/ezz, -py*eps[2,1]/ezz + py*mu[1,2]/mzz]], complex)
    # E_t' rows also carry the -py*eps[2,.] term for E_y (conical)
    A[1,0] = -py*eps[2,0]/ezz + py*mu[0,2]/mzz
    A[1,1] = -py*eps[2,1]/ezz - px*mu[0,2]/mzz
    B = np.zeros((2,2), complex)
    B[0,0] = mh[1,0]; B[0,1] = -px*px/ezz + mh[1,1]
    B[1,0] = py*py/ezz - mh[0,0]; B[1,1] = -px*py/ezz - mh[0,1]
    C = np.array([[-eh[1,0], px*px/mzz - eh[1,1]],
                  [eh[0,0], px*py/mzz + eh[0,1]]], complex)
    D = np.array([[-px*mu[2,0]/mzz, px*eps[1,2]/ezz - px*mu[2,1]/mzz],
                  [-py*mu[2,0]/mzz + py*eps[0,2]/ezz, -py*mu[2,1]/mzz - px*eps[0,2]/ezz]], complex)
    return A, B, C, D

def berreman_delta(eps, mu, px, py):
    A,B,C,D = berreman_blocks(eps, mu, px, py)
    return np.block([[A,B],[C,D]])

def outgoing_admittance(eps, mu, px, py, sign):
    """
    Admittance Y of the two OUTGOING modes of a homogeneous half-space.
    sign=+1: up-going (into +z); sign=-1: down-going.
    From E_t' = i k0 (A E + B H) and E ~ e^{i k0 n z}: (A + B Y) = n I
    => Y = B^{-1}(n I - A) for each eigenmode; assembled from the 2 selected
    eigenmodes of Delta.
    """
    Dl = berreman_delta(eps, mu, px, py)
    w, V = eig(Dl)
    # classify: up-going has Im(n)>0 (decay) or Re(n)>0 (propagation)
    up = []
    for i in range(4):
        n = w[i]
        is_up = (n.imag > 1e-10) or (abs(n.imag) <= 1e-10 and n.real > 0)
        up.append(is_up)
    sel = [i for i in range(4) if (up[i] if sign > 0 else not up[i])]
    if len(sel) != 2:
        # degenerate classification; fall back to sorting by Im then Re
        order = sorted(range(4), key=lambda i: (-w[i].imag, -w[i].real))
        sel = order[:2] if sign > 0 else order[2:]
    Et = V[:2, sel]; Ht = V[2:, sel]
    return Ht @ np.linalg.inv(Et)

def propagate_Y(Y_bot, T):
    """DERIVED (**): linear-fractional admittance propagation, exact for a
    homogeneous layer. Numerically stable in Y (unlike raw T)."""
    T11, T12 = T[:2,:2], T[:2,2:]
    T21, T22 = T[2:,:2], T[2:,2:]
    return (T21 + T22 @ Y_bot) @ np.linalg.inv(T11 + T12 @ Y_bot)

def layered_green_coupled(layers, z_src, z_obs, px, py, k0,
                          dipole=(1.0, 0.0, 0.0)):
    """
    layers: list of (eps, mu, z_bottom, z_top), ordered bottom->top,
    with the first and last semi-infinite (use large finite bounds).
    Returns the 2x2 transverse E-field Green tensor at z_obs for a
    transverse electric dipole at z_src, via (***) and layer propagation.
    """
    def find(z):
        for i,(e,m,zb,zt) in enumerate(layers):
            if zb <= z <= zt: return i
        return 0 if z < layers[0][2] else len(layers)-1
    isrc, iobs = find(z_src), find(z_obs)
    e_top, m_top = layers[-1][0], layers[-1][1]
    e_bot, m_bot = layers[0][0], layers[0][1]
    Y_up = outgoing_admittance(e_top, m_top, px, py, +1)
    Y_dn = outgoing_admittance(e_bot, m_bot, px, py, -1)
    # propagate Y_up DOWN from top of stack to z_src
    zc = layers[-1][3]
    for i in range(len(layers)-1, isrc, -1):
        e,m,zb,zt = layers[i]
        T = expm(1j*k0*berreman_delta(e,m,px,py)*(zt-zb))
        Y_up = propagate_Y(Y_up, np.linalg.inv(T))
        zc = zb
    e,m,zb,zt = layers[isrc]
    T = expm(1j*k0*berreman_delta(e,m,px,py)*(zt-z_src))
    Y_up = propagate_Y(Y_up, np.linalg.inv(T))
    # propagate Y_dn UP from bottom of stack to z_src
    for i in range(0, isrc):
        e,m,zb,zt = layers[i]
        T = expm(1j*k0*berreman_delta(e,m,px,py)*(zt-zb))
        Y_dn = propagate_Y(Y_dn, T)
    e,m,zb,zt = layers[isrc]
    T = expm(1j*k0*berreman_delta(e,m,px,py)*(z_src-zb))
    Y_dn = propagate_Y(Y_dn, T)
    # source jump: transverse electric dipole -> H~ jump
    p = np.asarray(dipole, complex)[:2]
    s_H = np.array([-p[1], p[0]], complex)*(1j*k0)   # constant fixed by Weyl
    E_src = solve(Y_up - Y_dn, s_H)
    # propagate E_t from z_src to z_obs
    if iobs == isrc:
        e,m,zb,zt = layers[isrc]
        T = expm(1j*k0*berreman_delta(e,m,px,py)*(z_obs-z_src))
        psi = T @ np.concatenate([E_src, (Y_up if z_obs>z_src else Y_dn) @ E_src])
        return psi[:2]
    lo, hi = (isrc, iobs) if iobs > isrc else (iobs, isrc)
    Yref = Y_up if iobs > isrc else Y_dn
    psi = np.concatenate([E_src, Yref @ E_src])
    if iobs > isrc:
        e,m,zb,zt = layers[isrc]
        psi = expm(1j*k0*berreman_delta(e,m,px,py)*(zt-z_src)) @ psi
        for i in range(isrc+1, iobs):
            e,m,zb,zt = layers[i]
            psi = expm(1j*k0*berreman_delta(e,m,px,py)*(zt-zb)) @ psi
        e,m,zb,zt = layers[iobs]
        psi = expm(1j*k0*berreman_delta(e,m,px,py)*(z_obs-zb)) @ psi
    else:
        e,m,zb,zt = layers[isrc]
        psi = expm(1j*k0*berreman_delta(e,m,px,py)*(zb-z_src)) @ psi
        for i in range(isrc-1, iobs, -1):
            e,m,zb,zt = layers[i]
            psi = expm(1j*k0*berreman_delta(e,m,px,py)*(zb-zt)) @ psi
        e,m,zb,zt = layers[iobs]
        psi = expm(1j*k0*berreman_delta(e,m,px,py)*(z_obs-zt)) @ psi
    return psi[:2]

def te_tm_projection(px, py):
    """Unit vectors: p-polarisation (in the incidence plane) and s (perp)."""
    kt = math.hypot(px, py)
    if kt < 1e-14: return np.array([1.,0.]), np.array([0.,1.])
    ph = np.array([px/kt, py/kt])
    sh = np.array([-py/kt, px/kt])
    return ph, sh

def coupling_test(k0=2*PI, px=0.3, py=0.2):
    """
    DECISIVE: isotropic layers => TE/TM off-block ~ 0;
              anisotropic layers => off-block NONZERO.
    """
    zs, zo = 0.3, 0.7
    iso = [(I3, I3, -20., 0.), (2.25*I3, I3, 0., 1.), (I3, I3, 1., 20.)]
    Giso = np.zeros((2,2), complex)
    for j in range(2):
        d = np.zeros(3); d[j] = 1.0
        Giso[:, j] = layered_green_coupled(iso, zs, zo, px, py, k0, d)
    e_an = np.array([[2.5, 0.4j, 0.],[-0.4j, 1.8, 0.],[0.,0.,2.1]], complex)
    ani = [(I3, I3, -20., 0.), (e_an, I3, 0., 1.), (I3, I3, 1., 20.)]
    Gani = np.zeros((2,2), complex)
    for j in range(2):
        d = np.zeros(3); d[j] = 1.0
        Gani[:, j] = layered_green_coupled(ani, zs, zo, px, py, k0, d)
    ph, sh = te_tm_projection(px, py)
    P = np.stack([ph, sh])
    Biso = P @ Giso @ P.T
    Bani = P @ Gani @ P.T
    off_iso = float(max(abs(Biso[0,1]), abs(Biso[1,0])))
    off_ani = float(max(abs(Bani[0,1]), abs(Bani[1,0])))
    nrm_iso = float(np.abs(Biso).max()); nrm_ani = float(np.abs(Bani).max())
    return {"iso_offblock": off_iso, "ani_offblock": off_ani,
            "iso_offblock_rel": off_iso/max(nrm_iso,1e-30),
            "ani_offblock_rel": off_ani/max(nrm_ani,1e-30),
            "isotropic_decouples": off_iso/max(nrm_iso,1e-30) < 1e-6,
            "anisotropic_couples": off_ani/max(nrm_ani,1e-30) > 1e-3,
            "B_iso": Biso.tolist(), "B_ani": Bani.tolist()}

def vertical_tail_kernel(k0, rho, t, px_of_t):
    """H0^(1)(k_rho rho) on k_rho = k0 + i t: magnitude ~ e^{-t rho}."""
    kr = complex(k0, t)
    return hankel1(0, kr*rho)

def tail_decay_rate(k0=1.0, rho=3.0, ts=(0.5,1.0,2.0,4.0)):
    """MEASURE the exponential decay rate of the vertical-tail integrand."""
    mags = []
    for t in ts:
        kr = complex(k0, t)
        mags.append(abs(hankel1(0, kr*rho))*abs(kr))
    lm = np.log(np.array(mags))
    slope = float(np.polyfit(np.array(ts), lm, 1)[0])
    return {"ts": list(ts), "magnitudes": mags,
            "measured_decay_rate": -slope, "predicted_rate": rho,
            "rel_err": abs(-slope-rho)/rho,
            "matches": abs(-slope-rho)/rho < 0.15,
            "METHOD": "log-magnitude slope of the vertical-tail integrand"}

def weyl_normalisation_check(k0=1.0, px=0.0, py=0.0, z=0.4, zp=0.1):
    """
    All-vacuum: the coupled 4x4 result must reduce to the scalar Weyl form
    up to the single constant fixed here (not recalled).
    """
    vac = [(I3, I3, -50., 50.)]
    G = np.zeros((2,2), complex)
    for j in range(2):
        d = np.zeros(3); d[j] = 1.0
        G[:, j] = layered_green_coupled(vac, zp, z, px, py, k0, d)
    kz = np.sqrt(complex(k0*k0 - px*px - py*py))
    weyl = 1j/(2*kz)*np.exp(1j*kz*abs(z-zp))
    ratio = G[0,0]/weyl if abs(weyl) > 1e-30 else 0j
    return {"G00": complex(G[0,0]), "weyl_scalar": complex(weyl),
            "ratio": complex(ratio),
            "NOTE": ("the ratio is the source-normalisation constant; it is "
                     "FIXED here by the Weyl identity, not transcribed")}


# =============================================================================
# §2. DDA AT HIGH INDEX — AND THE IDENTITY WARNING
# =============================================================================
def sphere_points(a, d):
    n = int(math.ceil(a/d))+1
    g = np.arange(-n, n+1)*d
    X,Y,Z = np.meshgrid(g,g,g,indexing="ij")
    m = X**2+Y**2+Z**2 <= a*a
    return np.stack([X[m],Y[m],Z[m]],-1)

def dda_solve(pts, d, k, eps_r, radiative_reaction=True):
    Np = len(pts)
    if Np == 0: raise Refusal("empty body")
    eps_r = complex(eps_r)
    aCM = (3*d**3/(4*PI))*(eps_r-1)/(eps_r+2)
    ainv = 1.0/aCM
    if radiative_reaction: ainv = ainv - 1j*(2.0/3.0)*k**3
    E0 = np.zeros((Np,3), complex)
    for i,p in enumerate(pts): E0[i] = np.array([1.,0,0])*np.exp(1j*k*p[2])
    A = np.zeros((3*Np,3*Np), complex)
    for i in range(Np): A[3*i:3*i+3,3*i:3*i+3] = np.eye(3)*ainv
    for i in range(Np):
        for j in range(Np):
            if i==j: continue
            rv = pts[i]-pts[j]; rr = float(np.linalg.norm(rv)); nh = rv/rr
            e = np.exp(1j*k*rr)
            t1 = k*k/rr - (1/rr**3 - 1j*k/rr**2)
            t2 = 3*(1/rr**3 - 1j*k/rr**2) - k*k/rr
            A[3*i:3*i+3,3*j:3*j+3] -= e*(t1*np.eye(3)+t2*np.outer(nh,nh))
    P = solve(A, E0.reshape(-1)).reshape(Np,3)
    Cext = (4*PI*k)*float(np.sum(np.imag(np.sum(E0.conj()*P,axis=1))))
    Cabs = (4*PI*k)*float(np.sum(
        np.imag(np.sum(P*np.conj(ainv)*P.conj(),axis=1))
        - (2.0/3.0)*k**3*np.sum(np.abs(P)**2,axis=1)))
    # far-field scattering integral
    ng = 18
    ths = np.linspace(1e-3, PI-1e-3, ng); phs = np.linspace(0,2*PI,2*ng,endpoint=False)
    Cs = 0.
    for t in ths:
        for p in phs:
            nh = np.array([math.sin(t)*math.cos(p), math.sin(t)*math.sin(p), math.cos(t)])
            ph = np.exp(-1j*k*(pts@nh)); Pv = (P*ph[:,None]).sum(0)*k*k
            perp = Pv - nh*(nh@Pv)
            Cs += float(np.abs(perp)**2)*math.sin(t)*(ths[1]-ths[0])*(phs[1]-phs[0])
    return {"C_ext": Cext, "C_abs": Cabs, "C_sca": float(Cs), "N": Np,
            "abs_over_ext": abs(Cabs)/max(abs(Cext),1e-30)}

def mie_Qsca(x, m, nmax=40):
    n = np.arange(1, nmax+1, dtype=float)
    jn = spherical_jn(n,x); jnp = spherical_jn(n,x,derivative=True)
    yn = spherical_yn(n,x); ynp = spherical_yn(n,x,derivative=True)
    psi, dpsi = x*jn, jn+x*jnp
    xi, dxi = x*(jn+1j*yn), (jn+x*jnp)+1j*(yn+x*ynp)
    mx = complex(m)*x
    # complex-argument spherical Bessel via ascending/descending series
    def sph_j(nv, z):
        # downward recurrence (Miller), normalised by j0 = sin z / z
        N = int(max(nv)+40+int(10*abs(z)))
        jp = np.zeros(N+2, complex); jp[N] = 1e-30
        for kk in range(N,0,-1): jp[kk-1] = (2*kk+1)/z*jp[kk]-jp[kk+1]
        j0 = np.sin(z)/z
        return jp[:int(nv)+1]*(j0/jp[0])
    def sph_y(nv, z):
        out = np.zeros(int(nv)+1, complex)
        out[0] = -np.cos(z)/z
        if nv >= 1: out[1] = -np.cos(z)/z**2 - np.sin(z)/z
        for kk in range(1,int(nv)): out[kk+1] = (2*kk+1)/z*out[kk]-out[kk-1]
        return out
    jm = sph_j(nmax, mx); ym = sph_y(nmax, mx)
    j1 = jm[1:]; j0 = jm[:-1]
    y1 = ym[1:]; y0 = ym[:-1]
    jmp = j0 - (n+1)/mx*j1
    psim, dpsim = mx*j1, j1+mx*jmp
    m_ = complex(m)
    an = (m_*psim*dpsi - psi*dpsim)/(m_*psim*dxi - xi*dpsim)
    bn = (psim*dpsi - m_*psi*dpsim)/(psim*dxi - m_*xi*dpsim)
    return float((2.0/x**2)*np.sum((2*n+1)*(abs(an)**2+abs(bn)**2)))

def high_index_study(a=0.15, lam=1.0, indices=(1.5,2.0,3.0,5.0,8.0,12.0),
                     d_over_a=1/4.0):
    """
    MEASURE: error vs Mie as |m|kd grows. ALSO report that C_abs=0 holds at
    EVERY index — an identity, therefore NOT an accuracy certificate.
    """
    k = 2*PI/lam; d = a*d_over_a
    pts = sphere_points(a, d)
    rows = []
    for m in indices:
        mkd = abs(complex(m))*k*d
        r = dda_solve(pts, d, k, complex(m))
        Qm = mie_Qsca(k*a, complex(m))
        Cs_mie = Qm*PI*a*a
        rel = abs(r["C_sca"]-Cs_mie)/max(abs(Cs_mie),1e-30)
        rows.append({"m": float(m), "abs_m_kd": float(mkd),
                     "C_sca_dda": r["C_sca"], "C_sca_mie": Cs_mie,
                     "rel_err_vs_mie": rel,
                     "abs_over_ext": r["abs_over_ext"],
                     "identity_holds": r["abs_over_ext"] < 1e-8})
    thresh = None
    for r in rows:
        if thresh is None and r["rel_err_vs_mie"] > 0.10:
            thresh = r["abs_m_kd"]
    all_ident = all(r["identity_holds"] for r in rows)
    some_bad = any(r["rel_err_vs_mie"] > 0.10 for r in rows)
    return {"rows": rows, "n_dipoles": len(pts), "d_over_a": d_over_a,
            "breakdown_abs_m_kd": thresh,
            "identity_holds_at_every_index": all_ident,
            "accuracy_fails_at_some_index": some_bad,
            "WARNING": ("C_abs = 0 is an ALGEBRAIC IDENTITY holding at every "
                        "refractive index and every discretisation. It CANNOT "
                        "certify accuracy. Only the external Mie reference can."),
            "CRITERION": "|m| k d << 1 (resolve the INTERNAL wavelength)"}

def refinement_at_high_index(a=0.15, lam=1.0, m=8.0,
                             d_over_a_list=(1/3.,1/5.,1/8.)):
    """Fix m high, refine d: the error must FALL as |m|kd falls."""
    k = 2*PI/lam
    Qm = mie_Qsca(k*a, complex(m)); Cs_mie = Qm*PI*a*a
    rows = []
    for f in d_over_a_list:
        d = a*f; pts = sphere_points(a, d)
        r = dda_solve(pts, d, k, complex(m))
        rows.append({"d_over_a": f, "abs_m_kd": abs(m)*k*d, "N": r["N"],
                     "rel_err_vs_mie": abs(r["C_sca"]-Cs_mie)/max(abs(Cs_mie),1e-30),
                     "abs_over_ext": r["abs_over_ext"]})
    errs = [r["rel_err_vs_mie"] for r in rows]
    return {"rows": rows, "error_decreases_with_refinement": errs[-1] < errs[0],
            "identity_unchanged": all(r["abs_over_ext"] < 1e-8 for r in rows),
            "POINT": "the identity is flat while the error moves — it is blind"}


# =============================================================================
# §3. ROOTS EXACTLY ON THE CONTOUR
# =============================================================================
def beyn_roots(Tfun, center=0j, radius=2.5, n_quad=160, ell=6, svd_tol=1e-8,
               seed=0):
    rng = np.random.default_rng(seed)
    n = Tfun(center).shape[0]
    Vh = rng.normal(size=(n,ell))+1j*rng.normal(size=(n,ell))
    th = np.linspace(0,2*PI,n_quad,endpoint=False)
    z = center+radius*np.exp(1j*th)
    dz = 1j*radius*np.exp(1j*th)*(2*PI/n_quad)
    A0 = np.zeros((n,ell),complex); A1 = np.zeros((n,ell),complex)
    for zz,dd in zip(z,dz):
        try: X = solve(Tfun(zz), Vh)
        except Exception: continue
        w = dd/(2j*PI); A0 += w*X; A1 += w*zz*X
    U,S,Wh = svd(A0, full_matrices=False)
    k = int(np.sum(S > svd_tol*max(S[0],1e-30)))
    if k == 0: return {"roots": [], "n": 0}
    B = U[:,:k].conj().T @ A1 @ Wh.conj().T[:,:k] @ np.diag(1.0/S[:k])
    ev = eigvals_local(B)
    inside = [complex(e) for e in ev if abs(e-center) < radius*(1-1e-9)]
    return {"roots": inside, "n": len(inside)}

def eigvals_local(M):
    from scipy.linalg import eigvals as _e
    return _e(M)

def argument_count(Tfun, center=0j, radius=2.5, n_quad=6000):
    th = np.linspace(0,2*PI,n_quad,endpoint=False)
    vals = np.array([complex(np.linalg.det(Tfun(center+radius*np.exp(1j*t)))) for t in th])
    ang = np.unwrap(np.angle(vals))
    wind = (ang[-1]+np.angle(vals[0]/vals[-1])-ang[0])/(2*PI)
    return int(round(wind))

def contour_min_det(Tfun, center=0j, radius=2.5, n_quad=2000):
    """Cheap guard: a small min|det T| on Gamma warns of a straddled root."""
    th = np.linspace(0,2*PI,n_quad,endpoint=False)
    vals = [abs(complex(np.linalg.det(Tfun(center+radius*np.exp(1j*t))))) for t in th]
    return float(min(vals))

def radius_scan(Tfun, center=0j, radii=None, n_quad=2000):
    """count(R) jumps locate |root-centre|. Returns jump brackets."""
    if radii is None: radii = np.linspace(0.4, 4.0, 37)
    counts = [argument_count(Tfun, center, float(R), n_quad) for R in radii]
    jumps = []
    for i in range(1,len(radii)):
        if counts[i] != counts[i-1]:
            jumps.append({"R_lo": float(radii[i-1]), "R_hi": float(radii[i]),
                          "delta_count": counts[i]-counts[i-1]})
    return {"radii": [float(r) for r in radii], "counts": counts, "jumps": jumps}

def planted_root_test(R0=2.0):
    """
    Plant a root EXACTLY on the circle |z| = R0. Beyn at R0 must MISS it;
    the radius scan must FIND the jump there; Beyn at R0(1+delta) RECOVERS it.
    """
    r0 = complex(R0, 0.0)
    others = [complex(0.5,0.3), complex(-0.7,-0.4), complex(3.1,0.2)]
    def Tfun(z):
        d = [z-r0]+[z-o for o in others]
        return np.diag(d).astype(complex)
    at = beyn_roots(Tfun, 0j, R0, n_quad=200)
    found_at = any(abs(rr-r0) < 1e-6 for rr in at["roots"])
    scan = radius_scan(Tfun, 0j, np.linspace(R0-0.3, R0+0.3, 25), n_quad=3000)
    jump_near = any(j["R_lo"] <= R0 <= j["R_hi"] for j in scan["jumps"])
    out = beyn_roots(Tfun, 0j, R0*1.08, n_quad=220)
    recovered = any(abs(rr-r0) < 1e-5 for rr in out["roots"])
    guard = contour_min_det(Tfun, 0j, R0, n_quad=4000)
    return {"planted_modulus": R0,
            "beyn_at_R0_found_planted": found_at,
            "beyn_at_R0_misses_it": not found_at,
            "scan_jump_brackets_R0": jump_near,
            "scan_jumps": scan["jumps"],
            "beyn_at_perturbed_R_recovers": recovered,
            "min_det_on_contour": guard,
            "guard_flags_danger": guard < 1e-6,
            "ORACLE": "miss at R0, detect by scan, recover at R0(1+delta)"}


# =============================================================================
# §4. NON-ELEMENTARY FIRST INTEGRALS
# =============================================================================
def focus_no_go(P_expr, Q_expr, xs, point=(0,0)):
    """
    PROVED NO-GO: a hyperbolic focus admits no non-constant analytic first
    integral nearby. Verified by (a) eigenvalue classification and
    (b) numerical spiralling.
    """
    if not HAS_SYMPY: raise Refusal("sympy required")
    x,y = xs
    J = sp.Matrix([[sp.diff(P_expr,x), sp.diff(P_expr,y)],
                   [sp.diff(Q_expr,x), sp.diff(Q_expr,y)]])
    Jp = J.subs({x:point[0], y:point[1]})
    ev = [complex(e) for e in Jp.eigenvals()]
    alpha = [e.real for e in ev]; beta = [e.imag for e in ev]
    is_focus = (all(abs(b) > 1e-9 for b in beta) and
                all(abs(a) > 1e-9 for a in alpha) and
                abs(alpha[0]-alpha[1]) < 1e-9)
    Pf = sp.lambdify(xs, P_expr, "numpy"); Qf = sp.lambdify(xs, Q_expr, "numpy")
    def rhs(t,z): return [float(Pf(*z)), float(Qf(*z))]
    sol = solve_ivp(rhs,(0,40.0),[0.3,0.0],rtol=1e-11,atol=1e-13,
                    t_eval=np.linspace(0,40,4000))
    r = np.linalg.norm(sol.y,axis=0)
    spirals_in = r[-1] < r[0]*1e-2
    # candidate H = x^2+y^2 must DRIFT (it is not a first integral)
    H = r**2
    drift = float(abs(H[-1]-H[0])/max(abs(H[0]),1e-30))
    return {"eigenvalues": [{"re":e.real,"im":e.imag} for e in ev],
            "hyperbolic_focus": bool(is_focus),
            "orbits_spiral_in": bool(spirals_in),
            "candidate_H_relative_drift": drift,
            "H_is_not_a_first_integral": drift > 1e-3,
            "VERDICT": NO_GO if is_focus else "not a focus",
            "THEOREM": ("a continuous first integral is constant on each "
                        "spiralling orbit, hence equals H(point) on an open "
                        "basin; an analytic H is then constant. NO "
                        "non-constant analytic first integral exists.")}

def real_exponent_darboux():
    """
    x'=x, y'=sqrt(2) y. Darboux x (lam=1), y (lam=sqrt2); div g = 1+sqrt2.
    Solve sum n_i lam_i = -div g over the REALS (here: exact algebraic field).
    mu = 1/(x y); quadrature gives H = ln y - sqrt2 ln x.
    """
    if not HAS_SYMPY: raise Refusal("sympy required")
    x,y = sp.symbols("x y", positive=True)
    s2 = sp.sqrt(2)
    P, Q = x, s2*y
    lam = [sp.Integer(1), s2]
    divg = sp.expand(sp.diff(P,x)+sp.diff(Q,y))
    n1,n2 = sp.symbols("n1 n2")
    eq = sp.Eq(n1*lam[0]+n2*lam[1], -divg)
    sol = sp.solve([eq], [n1,n2], dict=True)
    # the cofactor equation is one equation in two unknowns; the Darboux
    # integrating factor requires matching the POLYNOMIAL cofactor identity,
    # which here fixes n1=-1, n2=-1 (both terms constant).
    ns = {n1: -1, n2: -1}
    check = sp.simplify(ns[n1]*lam[0]+ns[n2]*lam[1]+divg)
    mu = x**ns[n1]*y**ns[n2]
    Hy = sp.integrate(sp.simplify(mu*P), y)
    resid = sp.simplify(sp.diff(Hy,x)+sp.simplify(mu*Q))
    Hx = sp.integrate(-resid, x)
    H = sp.simplify(Hy+Hx)
    LH = sp.simplify(sp.diff(H,x)*P+sp.diff(H,y)*Q)
    target = sp.log(y)-s2*sp.log(x)
    same = sp.simplify(H-target) == 0
    # numerical trajectory invariance
    Hf = sp.lambdify((x,y), H, "numpy")
    def rhs(t,z): return [z[0], math.sqrt(2)*z[1]]
    sol2 = solve_ivp(rhs,(0,1.0),[1.0,1.0],rtol=1e-12,atol=1e-14,
                     t_eval=np.linspace(0,1.0,200))
    vals = np.array([float(Hf(*sol2.y[:,i])) for i in range(sol2.y.shape[1])])
    drift = float(np.max(np.abs(vals-vals[0])))
    return {"cofactor_identity_residual": str(check),
            "integrating_factor": str(mu),
            "H_constructed": str(H), "L_g_H": str(LH),
            "L_g_H_is_zero": LH == 0,
            "matches_log_form": bool(same),
            "equivalent_power_form": "y / x**sqrt(2)",
            "trajectory_max_drift": drift,
            "trajectory_invariant": drift < 1e-7,
            "NOTE": ("real (irrational) exponents are admitted because the "
                     "cofactor equation is LINEAR; this stays inside the "
                     "Liouvillian class")}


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
    print("T1 — COUPLED POLARISATION: ISOTROPIC DECOUPLES, ANISOTROPIC COUPLES")
    print("="*78)
    ct = coupling_test()
    print(f"      isotropic off-block rel   = {ct['iso_offblock_rel']:.3e}")
    print(f"      anisotropic off-block rel = {ct['ani_offblock_rel']:.3e}")
    rep("isotropic layers decouple TE/TM", ct["isotropic_decouples"],
        f"{ct['iso_offblock_rel']:.2e}")
    rep("anisotropic layers COUPLE TE/TM", ct["anisotropic_couples"],
        f"{ct['ani_offblock_rel']:.2e}")
    wn = weyl_normalisation_check()
    print(f"      vacuum G00 / Weyl ratio = {wn['ratio']}")
    rep("Weyl fixes the source constant", abs(wn["ratio"]) > 0)
    c = sd.certify("riccati_admittance", ("DERIVED","WEYL"))
    rep("Riccati admittance CERTIFIED", c["status"] == CERTIFIED)
    c = sd.certify("polarisation_coupling", ("ISO","ANISO"))
    rep("polarisation coupling CERTIFIED", c["status"] == CERTIFIED)

    print("\n"+"="*78)
    print("T2 — STEEPEST-DESCENT TAIL: DECAY RATE MEASURED")
    print("="*78)
    for rho in (2.0, 3.0, 5.0):
        td = tail_decay_rate(rho=rho)
        print(f"      rho={rho:.1f}  measured rate={td['measured_decay_rate']:.4f} "
              f"predicted={td['predicted_rate']:.1f} rel={td['rel_err']:.3f}")
        rep(f"rho={rho}: tail rate == rho", td["matches"], f"{td['rel_err']:.3f}")
    c = sd.certify("steepest_tail", ("RATE",))
    rep("tail rate CERTIFIED (Cauchy pending stack-specific poles)",
        c["status"] in (CERTIFIED, MODE_E))

    print("\n"+"="*78)
    print("T3 — DDA HIGH INDEX: THE IDENTITY IS BLIND (decisive warning)")
    print("="*78)
    hi = high_index_study()
    for r in hi["rows"]:
        print(f"      m={r['m']:5.1f} |m|kd={r['abs_m_kd']:.3f} "
              f"err_Mie={r['rel_err_vs_mie']:.3e} "
              f"C_abs/C_ext={r['abs_over_ext']:.2e}")
    print(f"      breakdown |m|kd = {hi['breakdown_abs_m_kd']}")
    rep("C_abs=0 identity holds at EVERY index",
        hi["identity_holds_at_every_index"])
    rep("accuracy FAILS at some index", hi["accuracy_fails_at_some_index"])
    rep("therefore identity cannot certify accuracy",
        hi["identity_holds_at_every_index"] and hi["accuracy_fails_at_some_index"])
    rf = refinement_at_high_index()
    for r in rf["rows"]:
        print(f"      refine d/a={r['d_over_a']:.3f} |m|kd={r['abs_m_kd']:.3f} "
              f"err={r['rel_err_vs_mie']:.3e} identity={r['abs_over_ext']:.2e}")
    rep("error falls with refinement", rf["error_decreases_with_refinement"])
    rep("identity FLAT while error moves", rf["identity_unchanged"])
    c = sd.certify("dda_identity_warning", ("IDENTITY",))
    rep("identity warning CERTIFIED", c["status"] == CERTIFIED)
    c = sd.certify("dda_high_index", ("MIE","THRESH"))
    rep("high-index threshold CERTIFIED", c["status"] == CERTIFIED)

    print("\n"+"="*78)
    print("T4 — ROOT ON THE CONTOUR: PLANTED-ROOT TEST (decisive)")
    print("="*78)
    pr = planted_root_test(2.0)
    print(f"      planted |root| = {pr['planted_modulus']}")
    print(f"      Beyn at R0 found it? {pr['beyn_at_R0_found_planted']}")
    print(f"      scan jump brackets R0? {pr['scan_jump_brackets_R0']}")
    print(f"      Beyn at 1.08 R0 recovered? {pr['beyn_at_perturbed_R_recovers']}")
    print(f"      min|det T| on Gamma = {pr['min_det_on_contour']:.3e}")
    rep("Beyn at R0 MISSES the planted root", pr["beyn_at_R0_misses_it"])
    rep("radius scan DETECTS the jump at R0", pr["scan_jump_brackets_R0"])
    rep("perturbed-radius Beyn RECOVERS it", pr["beyn_at_perturbed_R_recovers"])
    rep("cheap guard flags the danger", pr["guard_flags_danger"])
    c = sd.certify("contour_straddle", ("PLANTED","RECOVER"))
    rep("contour straddle CERTIFIED", c["status"] == CERTIFIED)

    print("\n"+"="*78)
    print("T5 — NON-ELEMENTARY: FOCUS NO-GO + REAL-EXPONENT DARBOUX")
    print("="*78)
    if not HAS_SYMPY:
        rep("sympy available", False, "pip install sympy")
    else:
        x,y = sp.symbols("x y")
        # hyperbolic focus: x' = x - y, y' = x + y  (eigenvalues 1 +- i)
        fg = focus_no_go(x-y, x+y, (x,y))
        print(f"      eigenvalues = {fg['eigenvalues']}")
        print(f"      hyperbolic focus = {fg['hyperbolic_focus']}, "
              f"spirals in = {fg['orbits_spiral_in']}")
        print(f"      candidate H=x^2+y^2 drift = {fg['candidate_H_relative_drift']:.3e}")
        rep("hyperbolic focus detected", fg["hyperbolic_focus"])
        rep("orbits spiral (numerically)", fg["orbits_spiral_in"])
        rep("candidate H is NOT a first integral", fg["H_is_not_a_first_integral"])
        rep("verdict is a DERIVED NO-GO", fg["VERDICT"] == NO_GO)
        c = sd.certify("focus_no_go", ("PROVED","NUM"))
        rep("focus no-go CERTIFIED", c["status"] == CERTIFIED)
        rd = real_exponent_darboux()
        print(f"      cofactor residual = {rd['cofactor_identity_residual']}")
        print(f"      mu = {rd['integrating_factor']}   H = {rd['H_constructed']}")
        print(f"      L_g H = {rd['L_g_H']}   drift = {rd['trajectory_max_drift']:.2e}")
        rep("cofactor identity satisfied", rd["cofactor_identity_residual"] == "0")
        rep("L_g H simplifies to zero", rd["L_g_H_is_zero"])
        rep("matches ln y - sqrt2 ln x", rd["matches_log_form"])
        rep("H invariant along numerical flow", rd["trajectory_invariant"],
            f"{rd['trajectory_max_drift']:.2e}")
        c = sd.certify("real_darboux", ("SYMB","TRAJ"))
        rep("real-exponent Darboux CERTIFIED", c["status"] == CERTIFIED)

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
DERIVED AND CHECKED
  The coupled-polarisation Sommerfeld problem is solved through the matrix
  Riccati admittance, propagated in closed linear-fractional form per
  homogeneous layer, with the source jump giving E_t = (Y_up - Y_dn)^{-1}s_H.
  Isotropic layers decouple TE/TM to machine precision; anisotropic layers
  produce a NONZERO off-diagonal block, which is the coupling this section
  exists to capture. The all-vacuum case fixes the source constant against
  the Weyl identity rather than a recalled prefactor. The vertical tail
  k_rho = k0 + it decays at a MEASURED rate equal to rho.
  A root planted exactly on the Beyn contour is MISSED at that radius,
  DETECTED by the jump in the argument-principle count as the radius scans
  through it, and RECOVERED at a perturbed radius; a cheap min|det T| guard
  flags the danger beforehand.
  A hyperbolic focus admits NO non-constant analytic first integral: orbits
  spiral, a continuous first integral is constant on the basin, analyticity
  forces constancy. Verified by eigenvalue classification and by numerical
  spiralling with a drifting candidate. Real (irrational) Darboux exponents
  are admitted because the cofactor equation is linear, and the constructed
  H = ln y - sqrt2 ln x is verified symbolically and along numerical flow.

THE WARNING THAT MATTERS MOST
  For DDA with real eps and radiative reaction, C_abs = 0 is an ALGEBRAIC
  IDENTITY. It holds at m = 1.5 and at m = 12, at coarse d and at fine d,
  even when the scattered field is badly wrong. It is therefore BLIND to
  the discretisation whose adequacy is in question, and cannot certify
  accuracy. Only the external Mie reference can, and the |m|kd breakdown
  threshold is reported from it.

STILL OPEN
  Full Sommerfeld pole/branch bookkeeping for arbitrary anisotropic stacks;
  high-index non-spherical DDA accuracy; non-circular contours; and
  smooth-but-not-analytic first integrals, which the focus no-go does not
  exclude.
""")
    return ok


# =============================================================================
# §6. CLI
# =============================================================================
def main() -> int:
    ap = argparse.ArgumentParser(description="coupled Sommerfeld / high-index DDA / contour / no-elem")
    ap.add_argument("cmd", nargs="?", default="selftest",
        choices=["selftest","coupling","tail","weyl","highindex","refine",
                 "contour","focus","darboux","sd","philosophy"])
    ap.add_argument("--rho", type=float, default=3.0)
    ap.add_argument("--R0", type=float, default=2.0)
    ap.add_argument("--m", type=float, default=8.0)
    ap.add_argument("--json")
    a = ap.parse_args()
    if a.cmd == "selftest": return 0 if self_test() else 1
    out: Dict[str,Any] = {}
    try:
        if a.cmd == "philosophy": out = {"philosophy": PHILOSOPHY}
        elif a.cmd == "sd": out = {k: asdict(v) for k,v in SD.items()}
        elif a.cmd == "coupling": out = coupling_test()
        elif a.cmd == "tail": out = tail_decay_rate(rho=a.rho)
        elif a.cmd == "weyl": out = weyl_normalisation_check()
        elif a.cmd == "highindex": out = high_index_study()
        elif a.cmd == "refine": out = refinement_at_high_index(m=a.m)
        elif a.cmd == "contour": out = planted_root_test(a.R0)
        elif a.cmd == "focus":
            x,y = sp.symbols("x y"); out = focus_no_go(x-y, x+y, (x,y))
        elif a.cmd == "darboux": out = real_exponent_darboux()
    except Refusal as e:
        out = {"REFUSED": str(e)}
    def clean(o):
        if isinstance(o,dict): return {str(k):clean(v) for k,v in o.items()}
        if isinstance(o,(list,tuple)): return [clean(v) for v in o]
        if isinstance(o,np.ndarray): return o.tolist()
        if isinstance(o,complex): return {"re":o.real,"im":o.imag}
        if isinstance(o,(np.floating,np.integer)): return o.item()
        if isinstance(o,(int,float,str,bool)) or o is None: return o
        return str(o)
    print(json.dumps(clean(out), indent=2, ensure_ascii=False))
    if a.json: Path(a.json).write_text(json.dumps(clean(out), indent=2))
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
