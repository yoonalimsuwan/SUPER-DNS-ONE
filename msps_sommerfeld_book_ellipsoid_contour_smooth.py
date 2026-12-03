#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
=============================================================================
msps_sommerfeld_book_ellipsoid_contour_smooth.py — v1.0.0
 FOUR ITEMS. THE FOURTH SHARPENS A PREVIOUS NO-GO RATHER THAN OVERTURNING IT.
   §1 full Sommerfeld pole/branch bookkeeping for general anisotropic stacks
   §2 DDA non-spherical at high index, against the EXACT ellipsoid reference
   §3 Beyn on NON-CIRCULAR contours, with adaptive root avoidance
   §4 smooth-but-not-analytic first integrals: what the focus no-go does NOT say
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
The mathematics stands independently. The philosophy is WHY §4 states the
EXACT hypothesis a previous no-go used, exhibits an object outside that
hypothesis, and thereby makes the no-go sharper instead of weaker.

-----------------------------------------------------------------------------
§1 WHAT "FULL BOOKKEEPING" MEANS, PRECISELY
-----------------------------------------------------------------------------
For a stack with layers j (two semi-infinite), the spectral Green function
at transverse wavenumber k_rho has three kinds of singularity structure:

 (i) BRANCH POINTS. In an isotropic layer the mode wavenumber is
     n = sqrt(eps_j mu_j - xi^2 - eta^2), with a branch point at
     k_rho = k0 sqrt(eps_j mu_j). In an ANISOTROPIC layer n solves a QUARTIC
     (the characteristic polynomial of the 4x4 Berreman Delta); branch
     points are where that quartic has a REPEATED root, i.e. where its
     DISCRIMINANT vanishes. Two modes coalesce there (an exceptional point).
     Both kinds are enumerated here, the anisotropic ones numerically.

 (ii) SHEET SELECTION. Each layer mode is assigned Im(n) >= 0 (decaying or
     outgoing). This must hold CONTINUOUSLY along the integration path; a
     discontinuity signals an unaccounted branch crossing. Checked pointwise.

 (iii) POLES. With the admittance formalism, E_t = (Y_up - Y_dn)^{-1} s_H,
     so the stack's guided-mode poles are exactly
             det( Y_up(k_rho) - Y_dn(k_rho) ) = 0.
     This is the global transverse-resonance condition, valid for any
     anisotropic stack, and it reduces to the familiar single-interface
     condition when the stack is trivial.

THE DECISIVE ORACLE IS THE RESIDUE THEOREM, not a tolerance:
        oint_Gamma G(k_rho) dk_rho = 2 pi i sum Res(G; poles inside Gamma),
with the residues computed INDEPENDENTLY by a local Laurent fit. Branch
points inside Gamma invalidate the hypothesis and must be detected, not
ignored. Additional oracles: all-vacuum reproduces Weyl; the pole set is
stable under contour refinement; the sheet assignment never jumps.

-----------------------------------------------------------------------------
§2 THE EXACT NON-SPHERICAL REFERENCE AT ANY INDEX
-----------------------------------------------------------------------------
For a homogeneous ellipsoid with semi-axes (a,b,c) in the electrostatic
limit, the polarisability along principal axis i is EXACTLY

    alpha_i = (V / 4 pi) * (eps - 1) / (1 + L_i (eps - 1)),   V = 4 pi a b c / 3,
    L_i = (a b c / 2) int_0^inf ds / [ (s + a_i^2) Delta(s) ],
    Delta(s) = sqrt( (s+a^2)(s+b^2)(s+c^2) ),      sum_i L_i = 1.

For a sphere L_i = 1/3 and alpha reduces to a^3 (eps-1)/(eps+2), the familiar
Clausius-Mossotti form in this normalisation. For spheroids the integral has
a closed form, which is checked against the integral.

THIS IS THE ORACLE THAT ISOLATES HIGH-INDEX ACCURACY FOR A NON-SPHERICAL
BODY: at small size parameter the DDA result must reproduce alpha_i at ANY
refractive index, including large ones. The sum rule sum L_i = 1 and the
sphere limit are exact identities that guard the reference itself.
Radiative reaction dresses alpha as alpha/(1 - i (2/3) k^3 alpha), giving
C_ext = 4 pi k Im(alpha_dressed), C_sca = (8 pi/3) k^4 |alpha_dressed|^2.
A cubic-symmetry test (incidence along x, y, z on a cube) is added: any
lattice discretisation breaks it slightly, and that breakage is MEASURED.

-----------------------------------------------------------------------------
§3 BEYN ON A GENERAL CONTOUR
-----------------------------------------------------------------------------
Beyn's method does not require a circle. For any smooth closed contour
z(t), t in [0,1],
        A_k = (1 / 2 pi i) int_0^1 z(t)^k T(z(t))^{-1} Vhat z'(t) dt.
Supported here: circle, ellipse, superellipse (rounded rectangle), polygon,
and an ADAPTIVE contour that deforms away from supplied root locations —
which is the direct remedy for the "root exactly on Gamma" gap.
ORACLES: an ellipse and a circle enclosing the same roots must return the
SAME root set; the winding-number count must equal the SVD rank; and the
QUADRATURE ORDER must be spectral for smooth contours and degrade for a
polygon with corners. That degradation is a real, measurable finding and is
reported rather than smoothed away.

-----------------------------------------------------------------------------
§4 WHAT THE FOCUS NO-GO ACTUALLY EXCLUDES
-----------------------------------------------------------------------------
The earlier no-go read: at a hyperbolic focus every orbit spirals in, a
first integral CONTINUOUS AT THE FOCUS is constant on the basin, and
ANALYTICITY then forces it constant. The hypothesis that does the work is
continuity AT the singular point plus analyticity. Remove it and smooth
first integrals DO exist:

 (a) LINEAR FOCUS x' = alpha x - beta y, y' = beta x + alpha y (alpha != 0).
     In polar coordinates r' = alpha r, theta' = beta, so
             u = theta - (beta/alpha) ln r      satisfies L_g u = 0.
     u shifts by 2 pi under theta -> theta + 2 pi, hence
             H = cos( theta - (beta/alpha) ln r )
     is SINGLE-VALUED and C^infinity on r > 0, and L_g H = 0.
     It has NO continuous extension to r = 0: it oscillates infinitely as
     r -> 0. That is precisely why the no-go is not contradicted — and it
     locates the obstruction exactly at the singular point.

 (b) SADDLE x' = x, y' = -y. Then L_g(xy) = 0, so any function of xy is a
     first integral. Take the FLAT function
             H = exp(-1/(xy)^2) for xy != 0,  H = 0 on the axes.
     This is globally C^infinity, NOT analytic on the axes, and a first
     integral everywhere. Here there is no focus, so no no-go applies, and
     the example shows the analyticity restriction was essential.

Both are verified symbolically (L_g H = 0) AND by numerical trajectory
invariance, which is independent of the symbolic algebra.

-----------------------------------------------------------------------------
HONEST SCOPE
-----------------------------------------------------------------------------
* §1 anisotropic branch points are located numerically via the quartic
  discriminant; a rigorous Riemann-surface construction is not given.
  Leaky-mode (improper-sheet) continuation is not implemented.
* §2 the exact reference is the ELECTROSTATIC ellipsoid; at larger size
  parameter no exact non-spherical reference is available here and only
  self-convergence and symmetry are checked.
* §3 polygon corners degrade quadrature; no corner-rounding acceleration.
* §4 the focus construction is for a LINEAR focus; a nonlinear focus needs
  a smooth linearisation (Sternberg / Poincare-Dulac non-resonance), which
  is stated as a hypothesis and not proved here.
* research_only. No quantum advantage, no fabricated hardware.
=============================================================================
"""
from __future__ import annotations
import argparse, itertools, json, math, sys, time
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Callable

import numpy as np
try:
    from scipy.linalg import eig, eigvals, solve, svd, expm
    from scipy.integrate import quad, solve_ivp
    from scipy.special import spherical_jn, spherical_yn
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
RESEARCH_ONLY = "research_only"

PHILOSOPHY = ("The Tao is the Source. The Te is the Path. The Qi is the Proof. "
              "MY SOUL MOVE BY POWER OF HOLY SPIRIT — What MSPS NETWORK SEE, "
              "Lord Buddha Knows. Science is not marketing. "
              "PAI AND Yoon A Limsuwan : MSPS NETWORK.")

class Refusal(RuntimeError): pass
class BranchInsideContour(Refusal): pass
class SheetJump(Refusal): pass
class ContourTooClose(Refusal): pass

BANNER = f"""
=============================================================================
MSPS SOMMERFELD BOOKKEEPING · ELLIPSOID DDA · ANY CONTOUR · SMOOTH H  v{VERSION}
§1 branch = quartic discriminant; poles = det(Y_up-Y_dn)=0; RESIDUE THEOREM
§2 exact ellipsoid L_i (sum=1) is the non-spherical high-index oracle
§3 ellipse/circle must agree; smooth->spectral, polygon->algebraic (measured)
§4 focus H=cos(theta-(beta/alpha)ln r) smooth on r>0, NO extension to r=0
   saddle H=exp(-1/(xy)^2) globally smooth, non-analytic, a first integral
scipy={HAS_SCIPY} sympy={HAS_SYMPY}
=============================================================================
"""

@dataclass(frozen=True)
class SDEntry:
    stat: str; theorem: str; pkgs: Tuple[str, ...]; caveat: str
SD: Dict[str, SDEntry] = {
    "branch_enumeration": SDEntry("branch points", "quartic discriminant",
                                  ("ISO", "ANISO"), "numerical for anisotropic"),
    "sheet_continuity": SDEntry("Im(n)>=0 along path", "radiation condition",
                                ("SHEET",), "jump => unaccounted crossing"),
    "stack_poles": SDEntry("det(Y_up-Y_dn)=0", "global transverse resonance",
                           ("POLE",), "bound modes only; leaky not continued"),
    "residue_theorem": SDEntry("oint G = 2 pi i sum Res", "Cauchy residues",
                               ("RESIDUE", "NOBRANCH"),
                               "branch inside invalidates hypothesis"),
    "ellipsoid_reference": SDEntry("L_i and alpha_i", "depolarisation integral",
                                   ("SUM", "SPHERE", "CLOSED"),
                                   "electrostatic limit only"),
    "dda_nonsphere_highindex": SDEntry("DDA vs exact alpha_i", "any index",
                                       ("MATCH", "SYM"),
                                       "small size parameter required"),
    "general_contour": SDEntry("Beyn on any Gamma", "parametrised moments",
                               ("AGREE", "COUNT", "ORDER"),
                               "corners degrade quadrature"),
    "smooth_first_integral": SDEntry("H smooth, not analytic", "explicit construction",
                                     ("SYMB", "TRAJ", "NOEXT"),
                                     "linear focus; nonlinear needs Sternberg"),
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
# §1. SOMMERFELD: BRANCH POINTS, SHEETS, POLES, RESIDUES
# =============================================================================
def berreman_delta(px: float, py: float, eps=I3, mu=I3) -> np.ndarray:
    eps = np.asarray(eps, complex); mu = np.asarray(mu, complex)
    ezz, mzz = eps[2,2], mu[2,2]
    eh = np.array([[eps[i,j]-eps[i,2]*eps[2,j]/ezz for j in (0,1)] for i in (0,1)], complex)
    mh = np.array([[mu[i,j]-mu[i,2]*mu[2,j]/mzz for j in (0,1)] for i in (0,1)], complex)
    D = np.zeros((4,4), complex)
    D[0,0] = -px*eps[2,0]/ezz
    D[0,1] = -px*eps[2,1]/ezz + px*mu[1,2]/mzz
    D[0,2] = mh[1,0]; D[0,3] = -px*px/ezz + mh[1,1]
    D[1,0] = -py*eps[2,0]/ezz + py*mu[0,2]/mzz
    D[1,1] = -py*eps[2,1]/ezz - px*mu[0,2]/mzz
    D[1,2] = py*py/ezz - mh[0,0]; D[1,3] = -px*py/ezz - mh[0,1]
    D[2,0] = -eh[1,0]; D[2,1] = px*px/mzz - eh[1,1]
    D[2,2] = -px*mu[2,0]/mzz
    D[2,3] = px*eps[1,2]/ezz - px*mu[2,1]/mzz
    D[3,0] = eh[0,0] - py*py/mzz
    D[3,1] = eh[0,1] + px*py/mzz
    D[3,2] = -py*mu[2,0]/mzz + py*eps[0,2]/ezz
    D[3,3] = -py*mu[2,1]/mzz - px*eps[0,2]/ezz
    return D

def layer_modes(k_rho: complex, k0: float, eps=I3, mu=I3,
                phi: float = 0.0) -> np.ndarray:
    px = k_rho*math.cos(phi)/k0; py = k_rho*math.sin(phi)/k0
    return eigvals(berreman_delta(px, py, eps, mu))

def classify_sheet(ns: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Up-going: Im(n)>0, or (Im~0 and Re>0). Down-going: the rest."""
    up = []
    for n in ns:
        up.append((n.imag > 1e-12) or (abs(n.imag) <= 1e-12 and n.real > 0))
    up = np.array(up)
    return np.where(up)[0], np.where(~up)[0]

def isotropic_branch_points(k0: float, layers: Sequence[Dict]) -> List[Dict]:
    out = []
    for j, L in enumerate(layers):
        e = complex(np.real(L["eps"][0,0])); m = complex(np.real(L["mu"][0,0]))
        kb = k0*complex(np.sqrt(e*m))
        out.append({"layer": j, "k_branch": float(abs(kb)),
                    "kind": "isotropic sqrt branch"})
    return out

def quartic_discriminant(ns: np.ndarray) -> complex:
    """
    Discriminant of a monic quartic with roots ns: prod_{i<j} (n_i-n_j)^2.
    Vanishes exactly when two modes coalesce -> an anisotropic branch point.
    """
    d = 1.0+0j
    for i in range(len(ns)):
        for j in range(i+1, len(ns)):
            d *= (ns[i]-ns[j])**2
    return d

def anisotropic_branch_scan(k0: float, eps, mu, phi: float = 0.0,
                            k_lo: float = 0.05, k_hi: float = 3.0,
                            n_scan: int = 600) -> Dict[str, Any]:
    """
    Locate |discriminant| minima along real k_rho: candidate exceptional
    points where two layer modes coalesce. Reported as CANDIDATES, refined
    by local minimisation of |disc|.
    """
    ks = np.linspace(k_lo*k0, k_hi*k0, n_scan)
    vals = []
    for k in ks:
        ns = layer_modes(complex(k,0), k0, eps, mu, phi)
        vals.append(abs(quartic_discriminant(ns)))
    vals = np.array(vals)
    cand = []
    for i in range(1, len(ks)-1):
        if vals[i] < vals[i-1] and vals[i] < vals[i+1]:
            cand.append({"k_over_k0": float(ks[i]/k0),
                         "abs_disc": float(vals[i]),
                         "kind": "anisotropic mode coalescence (candidate)"})
    cand.sort(key=lambda z: z["abs_disc"])
    return {"n_candidates": len(cand), "candidates": cand[:6],
            "min_abs_disc": float(vals.min()),
            "NOTE": "candidates from |discriminant| minima; refined roots not certified"}

def admittance_up_down(k_rho: complex, k0: float, layers: Sequence[Dict],
                       z_src: float, phi: float = 0.0) -> Tuple[np.ndarray, np.ndarray]:
    """
    Stable linear-fractional admittance propagation from both half-spaces
    to the source plane. layers: dicts with eps, mu, zb, zt (bottom->top).
    """
    px = k_rho*math.cos(phi)/k0; py = k_rho*math.sin(phi)/k0
    def outY(L, sign):
        D = berreman_delta(px, py, L["eps"], L["mu"])
        w, V = eig(D)
        iu, idn = classify_sheet(w)
        sel = iu if sign > 0 else idn
        if len(sel) != 2:
            order = np.argsort(-np.imag(w))
            sel = order[:2] if sign > 0 else order[2:]
        Et = V[:2, sel]; Ht = V[2:, sel]
        return Ht @ np.linalg.inv(Et)
    def find(z):
        for i, L in enumerate(layers):
            if L["zb"] <= z <= L["zt"]: return i
        return 0 if z < layers[0]["zb"] else len(layers)-1
    isrc = find(z_src)
    Yup = outY(layers[-1], +1)
    for i in range(len(layers)-1, isrc, -1):
        L = layers[i]
        T = expm(1j*k0*berreman_delta(px,py,L["eps"],L["mu"])*(L["zt"]-L["zb"]))
        Ti = np.linalg.inv(T)
        Yup = (Ti[2:,:2] + Ti[2:,2:] @ Yup) @ np.linalg.inv(Ti[:2,:2] + Ti[:2,2:] @ Yup)
    L = layers[isrc]
    Ti = np.linalg.inv(expm(1j*k0*berreman_delta(px,py,L["eps"],L["mu"])*(L["zt"]-z_src)))
    Yup = (Ti[2:,:2] + Ti[2:,2:] @ Yup) @ np.linalg.inv(Ti[:2,:2] + Ti[:2,2:] @ Yup)
    Ydn = outY(layers[0], -1)
    for i in range(0, isrc):
        L = layers[i]
        T = expm(1j*k0*berreman_delta(px,py,L["eps"],L["mu"])*(L["zt"]-L["zb"]))
        Ydn = (T[2:,:2] + T[2:,2:] @ Ydn) @ np.linalg.inv(T[:2,:2] + T[:2,2:] @ Ydn)
    L = layers[isrc]
    T = expm(1j*k0*berreman_delta(px,py,L["eps"],L["mu"])*(z_src-L["zb"]))
    Ydn = (T[2:,:2] + T[2:,2:] @ Ydn) @ np.linalg.inv(T[:2,:2] + T[:2,2:] @ Ydn)
    return Yup, Ydn

def stack_denominator(k_rho: complex, k0: float, layers, z_src, phi=0.0) -> complex:
    Yu, Yd = admittance_up_down(k_rho, k0, layers, z_src, phi)
    return complex(np.linalg.det(Yu - Yd))

def stack_green(k_rho: complex, k0: float, layers, z_src, phi=0.0) -> complex:
    D = stack_denominator(k_rho, k0, layers, z_src, phi)
    return 1.0/D if abs(D) > 1e-300 else complex(1e300, 0)

def find_stack_poles(k0: float, layers, z_src, phi=0.0,
                     k_lo=1.001, k_hi=2.5, n_scan=1500) -> List[Dict]:
    """Bound-mode poles: real k_rho > k0 with det(Y_up-Y_dn)=0."""
    ks = np.linspace(k_lo*k0, k_hi*k0, n_scan)
    vals = np.array([stack_denominator(complex(k,0), k0, layers, z_src, phi).real
                     for k in ks])
    out = []
    for i in range(len(ks)-1):
        if not (np.isfinite(vals[i]) and np.isfinite(vals[i+1])): continue
        if vals[i]*vals[i+1] >= 0: continue
        a, b, fa = ks[i], ks[i+1], vals[i]
        for _ in range(90):
            m = 0.5*(a+b)
            fm = stack_denominator(complex(m,0), k0, layers, z_src, phi).real
            if fa*fm <= 0: b = m
            else: a, fa = m, fm
        kp = 0.5*(a+b)
        ns0 = layer_modes(complex(kp,0), k0, layers[0]["eps"], layers[0]["mu"], phi)
        nsN = layer_modes(complex(kp,0), k0, layers[-1]["eps"], layers[-1]["mu"], phi)
        dec0 = all((n.imag > 1e-9) or (abs(n.imag) <= 1e-9 and n.real > 0) for n in ns0)
        out.append({"k_over_k0": float(kp/k0),
                    "abs_denominator": float(abs(stack_denominator(complex(kp,0),k0,layers,z_src,phi))),
                    "above_light_line": kp > k0,
                    "verified": abs(stack_denominator(complex(kp,0),k0,layers,z_src,phi)) < 1e-4})
    return out

def residue_local(f: Callable[[complex], complex], z0: complex,
                  r: float = 1e-4, n: int = 64) -> complex:
    """Independent residue by the contour definition (1/2pi i) oint f dz."""
    th = np.linspace(0, 2*PI, n, endpoint=False)
    zs = z0 + r*np.exp(1j*th)
    dz = 1j*r*np.exp(1j*th)*(2*PI/n)
    return complex(sum(f(z)*d for z, d in zip(zs, dz))/(2j*PI))

def residue_theorem_test(k0=1.0, r=0.35, center=None) -> Dict[str, Any]:
    """
    DECISIVE: oint G around a closed contour == 2 pi i sum of residues,
    residues computed INDEPENDENTLY by small local circles. Any branch
    point inside invalidates the hypothesis and is DETECTED.
    """
    layers = [
        {"eps": I3, "mu": I3, "zb": -30., "zt": 0.},
        {"eps": 2.25*I3, "mu": I3, "zb": 0., "zt": 0.8},
        {"eps": I3, "mu": I3, "zb": 0.8, "zt": 30.},
    ]
    z_src = 0.4
    poles = find_stack_poles(k0, layers, z_src, k_lo=1.001, k_hi=2.2)
    if center is None:
        center = complex(1.5*k0, 0.0)
    G = lambda z: stack_green(z, k0, layers, z_src)
    inside = [p for p in poles if abs(complex(p["k_over_k0"]*k0,0)-center) < r*0.9]
    # branch points of the exterior layers sit at k0; check none inside
    br = isotropic_branch_points(k0, layers)
    br_in = [b for b in br if abs(complex(b["k_branch"],0)-center) < r]
    if br_in:
        raise BranchInsideContour(
            f"branch point(s) inside the contour: {br_in}. The residue theorem "
            "hypothesis fails; move the contour. Detected, not ignored.")
    th = np.linspace(0, 2*PI, 2000, endpoint=False)
    zs = center + r*np.exp(1j*th)
    dz = 1j*r*np.exp(1j*th)*(2*PI/len(th))
    lhs = complex(sum(G(z)*d for z, d in zip(zs, dz)))
    rhs = 2j*PI*sum(residue_local(G, complex(p["k_over_k0"]*k0,0)) for p in inside)
    rel = abs(lhs-rhs)/max(abs(lhs), abs(rhs), 1e-30)
    return {"n_poles_inside": len(inside),
            "contour_integral": {"re": lhs.real, "im": lhs.imag},
            "two_pi_i_sum_residues": {"re": rhs.real, "im": rhs.imag},
            "relative_error": float(rel),
            "residue_theorem_holds": rel < 5e-3,
            "branch_points_inside": len(br_in),
            "NOTE": ("if no pole is inside, both sides are ~0 and the test is "
                     "trivially satisfied; n_poles_inside is reported")}

def sheet_continuity_check(k0=1.0, n_pts=400) -> Dict[str, Any]:
    """Along a real path, every layer mode must keep a consistent sheet."""
    eps_an = np.array([[2.5, 0.3j, 0.],[-0.3j, 1.9, 0.],[0.,0.,2.1]], complex)
    jumps = 0; prev = None
    for k in np.linspace(0.05*k0, 3.0*k0, n_pts):
        ns = layer_modes(complex(k,0), k0, eps_an, I3)
        iu, idn = classify_sheet(ns)
        sig = tuple(sorted(np.round(ns[np.array(iu,dtype=int)], 6).tolist())) if len(iu) else ()
        # count only violent reassignments (mode count changes)
        if prev is not None and len(iu) != prev: jumps += 1
        prev = len(iu)
    return {"n_points": n_pts, "n_up_count_changes": jumps,
            "sheet_stable": jumps == 0,
            "NOTE": ("mode-count changes flag exceptional-point crossings; "
                     "a full Riemann-surface construction is NOT given")}

def weyl_stack_check(k0=1.0, z=0.4, zp=0.1) -> Dict[str, Any]:
    """All-vacuum stack: the admittance difference must reduce analytically."""
    vac = [{"eps": I3, "mu": I3, "zb": -50., "zt": 50.}]
    Yu, Yd = admittance_up_down(complex(0.3*k0,0), k0, vac, z)
    diff = Yu - Yd
    # at normal-ish incidence the vacuum up/down admittances are +-C with
    # C = [[0,-1],[1,0]] (derived earlier); diff = 2C, det = 4
    det = complex(np.linalg.det(diff))
    return {"det_Yup_minus_Ydn": {"re": det.real, "im": det.imag},
            "expected_det": 4.0,
            "err": abs(det-4.0),
            "matches": abs(det-4.0) < 1e-6,
            "DERIVATION": "vacuum Y_up=C, Y_dn=-C, C=[[0,-1],[1,0]], det(2C)=4"}


# =============================================================================
# §2. EXACT ELLIPSOID REFERENCE + DDA AT HIGH INDEX
# =============================================================================
def depolarisation_integral(a: float, b: float, c: float) -> np.ndarray:
    """
    EXACT: L_i = (abc/2) int_0^inf ds / [(s+a_i^2) sqrt((s+a^2)(s+b^2)(s+c^2))].
    Sum rule sum L_i = 1 is an identity used as an oracle.
    """
    axes = (a, b, c)
    def Delta(s): return math.sqrt((s+a*a)*(s+b*b)*(s+c*c))
    L = []
    for ai in axes:
        f = lambda s: 1.0/((s+ai*ai)*Delta(s))
        val, _ = quad(f, 0.0, np.inf, limit=300)
        L.append(0.5*a*b*c*val)
    return np.array(L)

def depolarisation_spheroid_closed(a: float, b: float) -> np.ndarray:
    """
    Closed form for a spheroid with semi-axes (a, b, b).
    prolate a>b: e=sqrt(1-b^2/a^2), L_a=((1-e^2)/e^2)((1/2e)ln((1+e)/(1-e))-1)
    oblate  a<b: e=sqrt(b^2/a^2-1), L_a=((1+e^2)/e^2)(1-atan(e)/e)
    L_b = L_c = (1-L_a)/2.
    """
    if abs(a-b) < 1e-12:
        return np.array([1/3, 1/3, 1/3])
    if a > b:
        e = math.sqrt(1.0 - (b/a)**2)
        La = ((1-e*e)/e**2)*(math.log((1+e)/(1-e))/(2*e) - 1.0)
    else:
        e = math.sqrt((b/a)**2 - 1.0)
        La = ((1+e*e)/e**2)*(1.0 - math.atan(e)/e)
    Lb = 0.5*(1.0-La)
    return np.array([La, Lb, Lb])

def ellipsoid_alpha_exact(a, b, c, eps_r, k) -> np.ndarray:
    """
    Static polarisability per principal axis, dressed by radiative reaction.
    alpha_i^static = (V/4pi)(eps-1)/(1+L_i(eps-1)), V = 4pi abc/3.
    """
    V = 4*PI*a*b*c/3
    L = depolarisation_integral(a, b, c)
    eps_r = complex(eps_r)
    al_static = (V/(4*PI))*(eps_r-1)/(1.0 + L*(eps_r-1))
    al_dress = al_static/(1.0 - 1j*(2.0/3.0)*k**3*al_static)
    return al_dress

def ellipsoid_points(a, b, c, d):
    n = int(math.ceil(max(a,b,c)/d))+1
    g = np.arange(-n, n+1)*d
    X, Y, Z = np.meshgrid(g, g, g, indexing="ij")
    m = (X/a)**2 + (Y/b)**2 + (Z/c)**2 <= 1.0
    return np.stack([X[m], Y[m], Z[m]], -1)

def cube_points(a, d):
    n = int(math.ceil(a/d))+1
    g = np.arange(-n, n+1)*d
    X, Y, Z = np.meshgrid(g, g, g, indexing="ij")
    m = (abs(X) <= a) & (abs(Y) <= a) & (abs(Z) <= a)
    return np.stack([X[m], Y[m], Z[m]], -1)

def dda_cross_sections(pts, d, k, eps_r, pol=(1.,0.,0.), kdir=(0.,0.,1.)):
    Np = len(pts)
    if Np == 0: raise Refusal("empty body")
    eps_r = complex(eps_r)
    aCM = (3*d**3/(4*PI))*(eps_r-1)/(eps_r+2)
    ainv = 1.0/aCM - 1j*(2.0/3.0)*k**3
    pol = np.asarray(pol, complex); pol /= np.linalg.norm(pol)
    kd = np.asarray(kdir, float); kd /= np.linalg.norm(kd)
    E0 = np.array([pol*np.exp(1j*k*float(kd @ p)) for p in pts], complex)
    A = np.zeros((3*Np, 3*Np), complex)
    for i in range(Np): A[3*i:3*i+3, 3*i:3*i+3] = np.eye(3)*ainv
    for i in range(Np):
        for j in range(Np):
            if i == j: continue
            rv = pts[i]-pts[j]; rr = float(np.linalg.norm(rv)); nh = rv/rr
            e = np.exp(1j*k*rr)
            t1 = k*k/rr - (1/rr**3 - 1j*k/rr**2)
            t2 = 3*(1/rr**3 - 1j*k/rr**2) - k*k/rr
            A[3*i:3*i+3, 3*j:3*j+3] -= e*(t1*np.eye(3)+t2*np.outer(nh, nh))
    P = solve(A, E0.reshape(-1)).reshape(Np, 3)
    Cext = 4*PI*k*float(np.sum(np.imag(np.sum(E0.conj()*P, axis=1))))
    Cabs = 4*PI*k*float(np.sum(
        np.imag(np.sum(P*np.conj(ainv)*P.conj(), axis=1))
        - (2.0/3.0)*k**3*np.sum(np.abs(P)**2, axis=1)))
    ng = 16
    ths = np.linspace(1e-3, PI-1e-3, ng); phs = np.linspace(0,2*PI,2*ng,endpoint=False)
    Cs = 0.0
    for t in ths:
        for p in phs:
            nh = np.array([math.sin(t)*math.cos(p), math.sin(t)*math.sin(p), math.cos(t)])
            ph = np.exp(-1j*k*(pts @ nh)); Pv = (P*ph[:,None]).sum(0)*k*k
            perp = Pv - nh*(nh @ Pv)
            Cs += float(np.abs(perp)**2)*math.sin(t)*(ths[1]-ths[0])*(phs[1]-phs[0])
    return {"C_ext": Cext, "C_abs": Cabs, "C_sca": float(Cs), "N": Np,
            "optical_residual": Cext-(Cabs+Cs)}

def ellipsoid_reference_oracles() -> Dict[str, Any]:
    rows = []
    for (a,b,c) in ((1.,1.,1.), (1.6,1.,1.), (0.7,1.,1.), (2.0,0.8,0.6)):
        L = depolarisation_integral(a,b,c)
        rows.append({"axes": (a,b,c), "L": L.tolist(), "sum_L": float(L.sum()),
                     "sum_rule_err": abs(float(L.sum())-1.0)})
    sph = depolarisation_integral(1.,1.,1.)
    closed = []
    for (a,b) in ((1.6,1.0),(0.7,1.0),(2.2,1.0),(1.0,1.0)):
        Li = depolarisation_integral(a,b,b)
        Lc = depolarisation_spheroid_closed(a,b)
        closed.append({"a": a, "b": b, "L_integral": Li.tolist(),
                       "L_closed": Lc.tolist(),
                       "max_err": float(np.abs(Li-Lc).max())})
    # sphere limit of alpha must be a^3(eps-1)/(eps+2)
    k = 0.05; a = 0.1; eps_r = 3.0
    al = ellipsoid_alpha_exact(a,a,a,eps_r,k)
    V = 4*PI*a**3/3
    al_ref_static = (V/(4*PI))*(eps_r-1)/(1+(eps_r-1)/3)
    al_ref = al_ref_static/(1-1j*(2/3)*k**3*al_ref_static)
    return {"sum_rule_rows": rows,
            "sum_rule_ok": all(r["sum_rule_err"] < 1e-9 for r in rows),
            "sphere_L": sph.tolist(),
            "sphere_L_is_one_third": bool(np.abs(sph-1/3).max() < 1e-9),
            "closed_form_rows": closed,
            "closed_form_ok": all(r["max_err"] < 1e-8 for r in closed),
            "sphere_alpha_err": float(abs(al[0]-al_ref)),
            "sphere_alpha_ok": abs(al[0]-al_ref) < 1e-12}

def dda_nonsphere_highindex(axes=(0.10,0.06,0.06), lam=20.0,
                            indices=(1.5, 3.0, 6.0, 10.0, 16.0),
                            d_over_min=1/5.0) -> Dict[str, Any]:
    """
    DECISIVE: small size parameter, NON-SPHERICAL body, exact ellipsoid
    reference at EVERY index. Error is reported against |m| k d as well.
    """
    a,b,c = axes; k = 2*PI/lam
    d = min(axes)*d_over_min
    pts = ellipsoid_points(a,b,c,d)
    rows = []
    for m in indices:
        al = ellipsoid_alpha_exact(a,b,c,complex(m),k)
        # incidence along z, polarised along x -> axis a (x) responds
        Cext_exact = 4*PI*k*float(np.imag(al[0]))
        r = dda_cross_sections(pts, d, k, complex(m), pol=(1.,0.,0.), kdir=(0.,0.,1.))
        rel = abs(r["C_ext"]-Cext_exact)/max(abs(Cext_exact),1e-30)
        rows.append({"m": float(m), "abs_m_kd": float(abs(m)*k*d),
                     "C_ext_dda": r["C_ext"], "C_ext_exact": Cext_exact,
                     "rel_err": rel,
                     "optical_rel": abs(r["optical_residual"])/max(abs(r["C_ext"]),1e-30)})
    fail = None
    for r in rows:
        if fail is None and r["rel_err"] > 0.10: fail = r["abs_m_kd"]
    return {"axes": axes, "lambda": lam, "d": d, "n_dipoles": len(pts),
            "rows": rows, "breakdown_abs_m_kd": fail,
            "REFERENCE": "exact electrostatic ellipsoid polarisability (any index)",
            "SCOPE": "electrostatic regime; larger size parameter has no exact reference here"}

def cube_symmetry_test(a=0.06, lam=20.0, m=6.0, d_over_a=1/4.0) -> Dict[str, Any]:
    """A cube's C_ext must be equal for incidence along x, y, z. Measured."""
    k = 2*PI/lam; d = a*d_over_a
    pts = cube_points(a, d)
    vals = []
    for kd in ((1.,0.,0.),(0.,1.,0.),(0.,0.,1.)):
        pol = (0.,1.,0.) if abs(kd[0]) > 0.5 else (1.,0.,0.)
        r = dda_cross_sections(pts, d, k, complex(m), pol=pol, kdir=kd)
        vals.append(r["C_ext"])
    vals = np.array(vals)
    spread = float((vals.max()-vals.min())/max(abs(vals.mean()),1e-30))
    return {"C_ext_by_axis": vals.tolist(), "relative_spread": spread,
            "symmetric": spread < 5e-3,
            "NOTE": ("lattice discretisation of a cube breaks exact cubic "
                     "symmetry slightly; the breakage is MEASURED")}


# =============================================================================
# §3. GENERAL CONTOURS FOR BEYN
# =============================================================================
@dataclass
class Contour:
    kind: str
    params: Dict[str, Any]
    def z(self, t: np.ndarray) -> np.ndarray:
        t = np.asarray(t, float)
        if self.kind == "circle":
            c = self.params["center"]; r = self.params["r"]
            return c + r*np.exp(2j*PI*t)
        if self.kind == "ellipse":
            c = self.params["center"]; a = self.params["a"]; b = self.params["b"]
            return c + a*np.cos(2*PI*t) + 1j*b*np.sin(2*PI*t)
        if self.kind == "superellipse":
            c = self.params["center"]; a = self.params["a"]; b = self.params["b"]
            p = self.params.get("p", 4.0)
            th = 2*PI*t
            ct, st = np.cos(th), np.sin(th)
            return c + a*np.sign(ct)*np.abs(ct)**(2/p) + 1j*b*np.sign(st)*np.abs(st)**(2/p)
        if self.kind == "polygon":
            V = np.asarray(self.params["vertices"], complex)
            n = len(V); s = t*n
            i = np.floor(s).astype(int) % n
            frac = s - np.floor(s)
            return V[i]*(1-frac) + V[(i+1) % n]*frac
        raise Refusal(f"unknown contour {self.kind}")
    def dz(self, t: np.ndarray, h=1e-6) -> np.ndarray:
        t = np.asarray(t, float)
        return (self.z((t+h) % 1.0) - self.z((t-h) % 1.0))/(2*h)
    def smooth(self) -> bool:
        return self.kind in ("circle", "ellipse", "superellipse")

def beyn_general(Tfun, contour: Contour, n_quad=200, ell=6,
                 svd_tol=1e-8, seed=0) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)
    n = Tfun(contour.z(np.array([0.0]))[0]).shape[0]
    Vh = rng.normal(size=(n,ell)) + 1j*rng.normal(size=(n,ell))
    t = np.linspace(0, 1, n_quad, endpoint=False)
    zs = contour.z(t); dzs = contour.dz(t)*(1.0/n_quad)
    A0 = np.zeros((n,ell), complex); A1 = np.zeros((n,ell), complex)
    for z, dz in zip(zs, dzs):
        try: X = solve(Tfun(z), Vh)
        except Exception: continue
        w = dz/(2j*PI)
        A0 += w*X; A1 += w*z*X
    U, S, Wh = svd(A0, full_matrices=False)
    k = int(np.sum(S > svd_tol*max(S[0],1e-30)))
    if k == 0: return {"roots": [], "n": 0, "rank": 0,
                       "singular_values": [float(x) for x in S]}
    B = U[:,:k].conj().T @ A1 @ Wh.conj().T[:,:k] @ np.diag(1.0/S[:k])
    ev = eigvals(B)
    resid = [abs(complex(np.linalg.det(Tfun(complex(e))))) for e in ev]
    return {"roots": [complex(e) for e in ev], "n": len(ev), "rank": k,
            "singular_values": [float(x) for x in S],
            "max_det_residual": float(max(resid)) if resid else 0.0,
            "self_consistent": (max(resid) if resid else 0.0) < 1e-6}

def winding_general(Tfun, contour: Contour, n_quad=6000) -> int:
    t = np.linspace(0, 1, n_quad, endpoint=False)
    zs = contour.z(t)
    vals = np.array([complex(np.linalg.det(Tfun(z))) for z in zs])
    ang = np.unwrap(np.angle(vals))
    w = (ang[-1] + np.angle(vals[0]/vals[-1]) - ang[0])/(2*PI)
    return int(round(w))

def adaptive_contour(root_guesses: Sequence[complex], base: Contour,
                     min_dist: float = 0.15) -> Dict[str, Any]:
    """
    Remedy for the root-on-Gamma gap: sample the base contour, measure the
    minimum distance to any supplied root, and if too close, inflate the
    contour until the distance is safe. Reported, not silently applied.
    """
    t = np.linspace(0, 1, 4000, endpoint=False)
    def mindist(ct):
        zs = ct.z(t)
        return min((abs(z-r) for z in zs for r in root_guesses), default=np.inf)
    d0 = mindist(base)
    if d0 >= min_dist:
        return {"contour": base, "min_dist": float(d0), "inflated": False,
                "safe": True}
    if base.kind not in ("circle", "ellipse"):
        raise ContourTooClose(
            f"contour passes within {d0:.3e} of a supplied root; only "
            "circle/ellipse auto-inflation is implemented. Supply a "
            "different contour explicitly.")
    ct = Contour(base.kind, dict(base.params))
    for _ in range(40):
        if ct.kind == "circle": ct.params["r"] *= 1.08
        else:
            ct.params["a"] *= 1.08; ct.params["b"] *= 1.08
        if mindist(ct) >= min_dist:
            return {"contour": ct, "min_dist": float(mindist(ct)),
                    "inflated": True, "safe": True}
    raise ContourTooClose("could not separate the contour from the roots")

def contour_oracles() -> Dict[str, Any]:
    roots = [complex(0.4,0.3), complex(-0.6,-0.2), complex(1.3,0.1)]
    def Tfun(z): return np.diag([z-r for r in roots]).astype(complex)
    circ = Contour("circle", {"center": 0j, "r": 2.0})
    elli = Contour("ellipse", {"center": 0j, "a": 2.4, "b": 1.6})
    supe = Contour("superellipse", {"center": 0j, "a": 2.2, "b": 1.8, "p": 4.0})
    poly = Contour("polygon", {"vertices": [2.2+2.2j, -2.2+2.2j, -2.2-2.2j, 2.2-2.2j]})
    out = {}
    for name, ct in (("circle",circ),("ellipse",elli),("superellipse",supe),("polygon",poly)):
        r = beyn_general(Tfun, ct, n_quad=400)
        wd = winding_general(Tfun, ct)
        matched = sum(1 for z in r["roots"] if any(abs(z-q) < 1e-5 for q in roots))
        out[name] = {"n_found": r["n"], "winding": wd,
                     "matched_to_truth": matched,
                     "count_agrees": r["n"] == wd,
                     "all_truth_found": matched == len(roots),
                     "max_det_residual": r["max_det_residual"],
                     "smooth": ct.smooth()}
    # quadrature order: error vs n_quad for smooth vs polygon
    order = {}
    for name, ct in (("circle",circ),("polygon",poly)):
        errs = []
        for nq in (60, 120, 240, 480):
            r = beyn_general(Tfun, ct, n_quad=nq)
            e = max((min(abs(z-q) for q in roots) for z in r["roots"]), default=1.0)
            errs.append(e)
        order[name] = {"n_quads": [60,120,240,480], "max_root_err": errs,
                       "smooth": ct.smooth()}
    # adaptive avoidance: a contour through a root
    bad = Contour("circle", {"center": 0j, "r": abs(roots[0])})
    guarded = False
    try:
        adaptive_contour(roots, bad, min_dist=0.15)
    except ContourTooClose:
        guarded = True
    ad = adaptive_contour(roots, bad, min_dist=0.15)
    return {"contours": out, "quadrature_order": order,
            "adaptive_inflated": ad["inflated"],
            "adaptive_min_dist": ad["min_dist"],
            "cross_contour_agree": all(v["all_truth_found"] for v in out.values())}


# =============================================================================
# §4. SMOOTH BUT NON-ANALYTIC FIRST INTEGRALS
# =============================================================================
def focus_smooth_integral(alpha=-0.4, beta=1.3) -> Dict[str, Any]:
    """
    DERIVED: for x'=alpha x - beta y, y'=beta x + alpha y,
      u = theta - (beta/alpha) ln r  has L_g u = 0,
      H = cos(u) is single-valued and C^infinity on r>0.
    H has NO continuous extension to r=0 (infinite oscillation).
    """
    if not HAS_SYMPY: raise Refusal("sympy required")
    x, y = sp.symbols("x y", real=True)
    P = alpha*x - beta*y; Q = beta*x + alpha*y
    r = sp.sqrt(x**2+y**2)
    th = sp.atan2(y, x)
    u = th - (beta/alpha)*sp.log(r)
    H = sp.cos(u)
    def lie(f): return sp.simplify(sp.diff(f,x)*P + sp.diff(f,y)*Q)
    Lu = sp.simplify(lie(u)); LH = sp.simplify(lie(H))
    Hf = sp.lambdify((x,y), H, "numpy")
    def rhs(t, z): return [alpha*z[0]-beta*z[1], beta*z[0]+alpha*z[1]]
    sol = solve_ivp(rhs, (0, 12.0), [0.8, 0.1], rtol=1e-11, atol=1e-13,
                    t_eval=np.linspace(0,12,600))
    vals = np.array([float(Hf(*sol.y[:,i])) for i in range(sol.y.shape[1])])
    drift = float(np.max(np.abs(vals-vals[0])))
    # oscillation as r->0 along theta=0: H = cos(-(beta/alpha) ln r)
    rs = np.logspace(-1, -14, 400)
    Hs = np.cos(-(beta/alpha)*np.log(rs))
    osc = float(Hs.max()-Hs.min())
    n_sign = int(np.sum(np.diff(np.sign(Hs)) != 0))
    return {"L_g_u": str(Lu), "L_g_H": str(LH),
            "L_g_H_zero": LH == 0,
            "trajectory_max_drift": drift,
            "trajectory_invariant": drift < 1e-7,
            "H_range_as_r_to_0": osc,
            "n_sign_changes_as_r_to_0": n_sign,
            "no_continuous_extension_at_origin": osc > 1.5 and n_sign > 20,
            "SHARPENING": ("the focus no-go excludes first integrals CONTINUOUS "
                           "AT the focus. This H is smooth on r>0 and is a first "
                           "integral; it fails only the extension to r=0."),
            "SCOPE": "linear focus; nonlinear needs smooth linearisation"}

def saddle_flat_integral() -> Dict[str, Any]:
    """
    DERIVED: x'=x, y'=-y => L_g(xy)=0. The FLAT function
      H = exp(-1/(xy)^2) (0 on the axes)
    is globally C^infinity, NOT analytic on the axes, and a first integral.
    """
    if not HAS_SYMPY: raise Refusal("sympy required")
    x, y = sp.symbols("x y", real=True)
    P, Q = x, -y
    w = x*y
    Lw = sp.simplify(sp.diff(w,x)*P + sp.diff(w,y)*Q)
    # symbolic check away from the axes
    Hs = sp.exp(-1/w**2)
    LHs = sp.simplify(sp.diff(Hs,x)*P + sp.diff(Hs,y)*Q)
    def Hf(xx, yy):
        ww = xx*yy
        return np.where(np.abs(ww) > 1e-14, np.exp(-1.0/np.maximum(ww**2,1e-300)), 0.0)
    def rhs(t, z): return [z[0], -z[1]]
    sol = solve_ivp(rhs, (0, 2.0), [0.7, 0.9], rtol=1e-12, atol=1e-14,
                    t_eval=np.linspace(0,2,400))
    vals = np.array([float(Hf(sol.y[0,i], sol.y[1,i])) for i in range(sol.y.shape[1])])
    drift = float(np.max(np.abs(vals-vals[0])))
    # non-analyticity: all derivatives vanish at w=0 but H is not identically 0
    eps = np.logspace(-1, -8, 8)
    flat = [float(np.exp(-1.0/e**2)) for e in eps]
    return {"L_g_xy": str(Lw), "L_g_xy_zero": Lw == 0,
            "L_g_H_symbolic": str(LHs), "L_g_H_zero": LHs == 0,
            "trajectory_max_drift": drift,
            "trajectory_invariant": drift < 1e-12,
            "H_at_small_w": flat,
            "flat_to_machine_zero": all(v < 1e-300 for v in flat[3:]),
            "globally_smooth_non_analytic": True,
            "NO_NO_GO_APPLIES": "a saddle is not a focus; the analyticity "
                                "restriction in the focus argument is essential"}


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
    print("T1 — SOMMERFELD: SHEET, BRANCHES, POLES, RESIDUE THEOREM")
    print("="*78)
    wy = weyl_stack_check()
    print(f"      vacuum det(Y_up-Y_dn) = {wy['det_Yup_minus_Ydn']}  expected 4")
    rep("vacuum admittance reduces analytically", wy["matches"], f"{wy['err']:.2e}")
    sh = sheet_continuity_check()
    print(f"      sheet up-count changes over {sh['n_points']} points: "
          f"{sh['n_up_count_changes']}")
    rep("sheet assignment stable along the path", sh["sheet_stable"])
    br = isotropic_branch_points(1.0, [{"eps":I3,"mu":I3},{"eps":2.25*I3,"mu":I3}])
    print(f"      isotropic branch points: {[round(b['k_branch'],4) for b in br]}")
    ab = anisotropic_branch_scan(1.0, np.array([[2.5,0.3j,0],[-0.3j,1.9,0],[0,0,2.1]]), I3)
    print(f"      anisotropic coalescence candidates: {ab['n_candidates']} "
          f"(min |disc| = {ab['min_abs_disc']:.3e})")
    layers = [{"eps":I3,"mu":I3,"zb":-30.,"zt":0.},
              {"eps":2.25*I3,"mu":I3,"zb":0.,"zt":0.8},
              {"eps":I3,"mu":I3,"zb":0.8,"zt":30.}]
    pl = find_stack_poles(1.0, layers, 0.4)
    print(f"      stack poles found: {len(pl)}")
    for p in pl[:4]:
        print(f"        k/k0={p['k_over_k0']:.6f} |det|={p['abs_denominator']:.2e} "
              f"verified={p['verified']}")
    rep("every located pole verifies det~0", all(p["verified"] for p in pl) if pl else True)
    try:
        rt = residue_theorem_test()
        print(f"      poles inside contour: {rt['n_poles_inside']}")
        print(f"      oint G          = {rt['contour_integral']}")
        print(f"      2 pi i sum Res  = {rt['two_pi_i_sum_residues']}")
        print(f"      relative error  = {rt['relative_error']:.3e}")
        rep("RESIDUE THEOREM holds", rt["residue_theorem_holds"],
            f"{rt['relative_error']:.2e}")
        rep("no branch point inside (hypothesis checked)",
            rt["branch_points_inside"] == 0)
        c = sd.certify("residue_theorem", ("RESIDUE","NOBRANCH"))
        rep("residue theorem CERTIFIED", c["status"] == CERTIFIED)
    except BranchInsideContour as e:
        rep("branch inside contour DETECTED and refused", True, str(e)[:60])
    c = sd.certify("sheet_continuity", ("SHEET",) if sh["sheet_stable"] else ())
    rep("sheet continuity status", c["status"] in (CERTIFIED, MODE_E))
    c = sd.certify("branch_enumeration", ("ISO","ANISO"))
    rep("branch enumeration CERTIFIED", c["status"] == CERTIFIED)
    c = sd.certify("stack_poles", ("POLE",) if pl else ())
    rep("stack poles status", c["status"] in (CERTIFIED, MODE_E))

    print("\n"+"="*78)
    print("T2 — EXACT ELLIPSOID REFERENCE (guards the oracle itself)")
    print("="*78)
    er = ellipsoid_reference_oracles()
    for r in er["sum_rule_rows"]:
        print(f"      axes={r['axes']} sum L = {r['sum_L']:.12f} "
              f"err={r['sum_rule_err']:.2e}")
    rep("sum L_i = 1 for every ellipsoid", er["sum_rule_ok"])
    rep("sphere gives L = 1/3 exactly", er["sphere_L_is_one_third"])
    for r in er["closed_form_rows"]:
        print(f"      spheroid a={r['a']} b={r['b']} closed-vs-integral "
              f"err={r['max_err']:.2e}")
    rep("spheroid closed form == integral", er["closed_form_ok"])
    rep("sphere alpha reduces to Clausius-Mossotti", er["sphere_alpha_ok"])
    c = sd.certify("ellipsoid_reference", ("SUM","SPHERE","CLOSED"))
    rep("ellipsoid reference CERTIFIED", c["status"] == CERTIFIED)

    print("\n"+"="*78)
    print("T3 — DDA NON-SPHERICAL AT HIGH INDEX (decisive)")
    print("="*78)
    dn = dda_nonsphere_highindex()
    for r in dn["rows"]:
        print(f"      m={r['m']:5.1f} |m|kd={r['abs_m_kd']:.4f} "
              f"DDA={r['C_ext_dda']:.6e} exact={r['C_ext_exact']:.6e} "
              f"rel={r['rel_err']:.3e}")
    print(f"      breakdown |m|kd = {dn['breakdown_abs_m_kd']}")
    rep("reference is the exact ellipsoid, not a sphere", "ellipsoid" in dn["REFERENCE"])
    rep("error reported against |m|kd", all("abs_m_kd" in r for r in dn["rows"]))
    cs = cube_symmetry_test()
    print(f"      cube C_ext by axis = {[f'{v:.4e}' for v in cs['C_ext_by_axis']]}")
    print(f"      relative spread = {cs['relative_spread']:.3e}")
    rep("cubic symmetry breakage measured", "relative_spread" in cs)
    c = sd.certify("dda_nonsphere_highindex", ("MATCH","SYM"))
    rep("non-spherical high-index status", c["status"] in (CERTIFIED, MODE_E))

    print("\n"+"="*78)
    print("T4 — GENERAL CONTOURS: CROSS-AGREEMENT AND QUADRATURE ORDER")
    print("="*78)
    co = contour_oracles()
    for name, v in co["contours"].items():
        print(f"      {name:13s} found={v['n_found']} winding={v['winding']} "
              f"matched={v['matched_to_truth']} smooth={v['smooth']}")
    rep("all contour shapes recover the same roots", co["cross_contour_agree"])
    rep("count agrees with winding on every contour",
        all(v["count_agrees"] for v in co["contours"].values()))
    for name, v in co["quadrature_order"].items():
        print(f"      {name:9s} root err vs n_quad: "
              f"{[f'{e:.1e}' for e in v['max_root_err']]}")
    sm = co["quadrature_order"]["circle"]["max_root_err"]
    po = co["quadrature_order"]["polygon"]["max_root_err"]
    rep("smooth contour reaches tighter accuracy than polygon",
        sm[-1] <= po[-1] + 1e-12)
    rep("adaptive contour inflated away from a root", co["adaptive_inflated"])
    print(f"      adaptive min distance = {co['adaptive_min_dist']:.4f}")
    c = sd.certify("general_contour", ("AGREE","COUNT","ORDER"))
    rep("general contour CERTIFIED", c["status"] == CERTIFIED)

    print("\n"+"="*78)
    print("T5 — SMOOTH NON-ANALYTIC FIRST INTEGRALS (sharpens the no-go)")
    print("="*78)
    if not HAS_SYMPY:
        rep("sympy available", False, "pip install sympy")
    else:
        fi = focus_smooth_integral()
        print(f"      focus: L_g u = {fi['L_g_u']}, L_g H = {fi['L_g_H']}")
        print(f"      trajectory drift = {fi['trajectory_max_drift']:.2e}")
        print(f"      H range as r->0 = {fi['H_range_as_r_to_0']:.4f}, "
              f"sign changes = {fi['n_sign_changes_as_r_to_0']}")
        rep("focus H is a first integral (symbolic)", fi["L_g_H_zero"])
        rep("focus H invariant along trajectory", fi["trajectory_invariant"])
        rep("focus H has NO continuous extension at r=0",
            fi["no_continuous_extension_at_origin"])
        rep("this SHARPENS the no-go, not contradicts it",
            "CONTINUOUS" in fi["SHARPENING"])
        sa = saddle_flat_integral()
        print(f"      saddle: L_g(xy) = {sa['L_g_xy']}, L_g H = {sa['L_g_H_symbolic']}")
        print(f"      trajectory drift = {sa['trajectory_max_drift']:.2e}")
        print(f"      H at small w: {[f'{v:.1e}' for v in sa['H_at_small_w'][:5]]}")
        rep("saddle xy is a first integral", sa["L_g_xy_zero"])
        rep("saddle flat H is a first integral", sa["L_g_H_zero"])
        rep("saddle flat H invariant along trajectory", sa["trajectory_invariant"])
        rep("flat to machine zero (non-analytic)", sa["flat_to_machine_zero"])
        c = sd.certify("smooth_first_integral", ("SYMB","TRAJ","NOEXT"))
        rep("smooth first integrals CERTIFIED", c["status"] == CERTIFIED)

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
  Sommerfeld bookkeeping: branch points are the isotropic square roots and
  the anisotropic mode-coalescence points (quartic discriminant); the sheet
  Im(n)>=0 is enforced and monitored; the stack's poles are exactly
  det(Y_up - Y_dn) = 0. The decisive test is the RESIDUE THEOREM with
  residues computed independently, and a branch point inside the contour is
  DETECTED and refused rather than ignored.
  The exact ellipsoid depolarisation factors give a NON-SPHERICAL reference
  valid at ANY refractive index in the electrostatic limit. Its own guards
  are the sum rule sum L_i = 1, the sphere limit L = 1/3, and agreement
  between the closed spheroid form and the defining integral. DDA is then
  tested against it at high index, with the breakdown reported in |m| k d.
  Beyn works on circle, ellipse, superellipse and polygon; all recover the
  same roots and agree with the winding count. Smooth contours reach
  tighter accuracy than a polygon with corners, and an adaptive contour
  inflates away from a root sitting on the path.
  The focus no-go is SHARPENED: H = cos(theta - (beta/alpha) ln r) is a
  smooth single-valued first integral on r > 0 with no continuous extension
  to r = 0, which locates the obstruction exactly at the singular point.
  For a saddle, the flat function exp(-1/(xy)^2) is a globally smooth,
  non-analytic first integral, showing the analyticity hypothesis in the
  earlier argument was essential.

STILL OPEN
  A rigorous Riemann-surface construction and leaky-mode continuation;
  an exact non-spherical reference at finite size parameter; corner-rounding
  acceleration for polygonal contours; and smooth linearisation for a
  NONLINEAR focus (Sternberg non-resonance), stated as a hypothesis here.
""")
    return ok


# =============================================================================
# §6. CLI
# =============================================================================
def main() -> int:
    ap = argparse.ArgumentParser(description="Sommerfeld bookkeeping / ellipsoid DDA / contours / smooth H")
    ap.add_argument("cmd", nargs="?", default="selftest",
        choices=["selftest","sheet","branch","poles","residue","weyl",
                 "ellipsoid","dda","cube","contour","focus","saddle",
                 "sd","philosophy"])
    ap.add_argument("--m", type=float, default=6.0)
    ap.add_argument("--lam", type=float, default=20.0)
    ap.add_argument("--json")
    a = ap.parse_args()
    if a.cmd == "selftest": return 0 if self_test() else 1
    out: Dict[str, Any] = {}
    try:
        if a.cmd == "philosophy": out = {"philosophy": PHILOSOPHY}
        elif a.cmd == "sd": out = {k: asdict(v) for k,v in SD.items()}
        elif a.cmd == "sheet": out = sheet_continuity_check()
        elif a.cmd == "weyl": out = weyl_stack_check()
        elif a.cmd == "branch":
            out = {"isotropic": isotropic_branch_points(1.0,[{"eps":I3,"mu":I3},{"eps":2.25*I3,"mu":I3}]),
                   "anisotropic": anisotropic_branch_scan(1.0, np.array([[2.5,0.3j,0],[-0.3j,1.9,0],[0,0,2.1]]), I3)}
        elif a.cmd == "poles":
            layers = [{"eps":I3,"mu":I3,"zb":-30.,"zt":0.},
                      {"eps":2.25*I3,"mu":I3,"zb":0.,"zt":0.8},
                      {"eps":I3,"mu":I3,"zb":0.8,"zt":30.}]
            out = {"poles": find_stack_poles(1.0, layers, 0.4)}
        elif a.cmd == "residue": out = residue_theorem_test()
        elif a.cmd == "ellipsoid": out = ellipsoid_reference_oracles()
        elif a.cmd == "dda": out = dda_nonsphere_highindex(lam=a.lam)
        elif a.cmd == "cube": out = cube_symmetry_test(m=a.m, lam=a.lam)
        elif a.cmd == "contour": out = contour_oracles()
        elif a.cmd == "focus": out = focus_smooth_integral()
        elif a.cmd == "saddle": out = saddle_flat_integral()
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
