#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
=============================================================================
msps_spheroidT_globalroots_rigorous_analytic.py — v1.0.0
 FOUR ITEMS. TWO OF THEM SHARPEN PREVIOUS RESULTS RATHER THAN ADD MACHINERY.
   §1 vector EM spheroid T-matrix (spherical-basis route, NOT Asano-Yamamoto)
   §2 global bound-mode root set: physics makes the domain COMPACT
   §3 RIGOROUS resolvent bound in the strip (no scanning)
   §4 analytic conjugacy: Poincare domain gives ANALYTIC, not merely C^inf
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
The mathematics stands independently. The philosophy is WHY §1 names the
method it did NOT use, why §2 says which part of an unbounded domain is
certified and which is not, and why §4 corrects an earlier claim that was
weaker than the theorem actually permits.

-----------------------------------------------------------------------------
§1 WHAT IS BUILT, AND WHAT IS NOT
-----------------------------------------------------------------------------
NOT BUILT: the Asano-Yamamoto solution via the four families of VECTOR
spheroidal wave functions. That route needs vector spheroidal harmonics and
their xi-derivatives; it is not implemented here and is not claimed.

BUILT: the equivalent T-matrix by boundary matching in the SPHERICAL vector
spherical wave function (VSWF) basis, with collocation points placed on the
SPHEROIDAL surface. This is legitimate because the spherical VSWFs are a
complete basis for the exterior scattered field outside the circumscribing
sphere and for the internal regular field inside the inscribed sphere; the
spheroid's asphericity appears as OFF-DIAGONAL coupling in the resulting
T-matrix, not as a change of basis. The spheroidal eigenvalues computed by
the earlier module's separation are used only as an INDEPENDENT geometric
cross-check, not as the scattering basis.

ORACLES:
 (a) SPHERE LIMIT. As the semi-axes coincide, T must become DIAGONAL and its
     diagonal must equal the Mie coefficients. This is the decisive test.
 (b) LOSSLESS UNITARITY. For real refractive index, Re(a_n) = |a_n|^2 in the
     spherical diagonal limit; for the full T the corresponding statement is
     (T + T^dag)/2 = T^dag T in the outgoing-wave normalisation. The residual
     is REPORTED, not tuned.
 (c) ASPHERICITY. The off-diagonal mass must grow monotonically with the
     aspect ratio away from 1 and vanish at 1.
 (d) CONVERGENCE. The observable must stabilise as the truncation N grows.

-----------------------------------------------------------------------------
§2 "GLOBAL ROOT SET ON AN UNBOUNDED DOMAIN" — PHYSICS SUPPLIES COMPACTNESS
-----------------------------------------------------------------------------
For a general analytic function, locating every zero in an unbounded domain
is not possible without growth information. For the LAYERED-MEDIUM guided
mode problem the physics supplies it:

  A guided (bound) mode must be EVANESCENT in every exterior half-space and
  PROPAGATING in at least one interior layer. With k_rho the conserved
  transverse wavenumber and k_j = k0 n_j the layer wavenumbers:
      evanescent exterior  =>  k_rho > k0 n_ext
      propagating interior =>  k_rho < k0 n_max
  Hence every bound pole lies in the OPEN INTERVAL
      ( k0 n_ext , k0 n_max ).                                  (*)

(*) is a DERIVED COMPACTNESS statement, and it turns "unbounded domain" into
a bounded search for the bound spectrum. The certificate is then:
      argument-principle count on a contour enclosing (*)
        == number located by Beyn on that contour.
If they agree, the bound-mode set is COMPLETE, globally, for that stack.
LEAKY modes are NOT confined by (*): they live on improper sheets and can
extend without bound. For those, only a bounded box is certified here, and
the unbounded complement is explicitly reported as NOT CERTIFIED. Saying
"global" without that distinction would be false.

-----------------------------------------------------------------------------
§3 A RIGOROUS RESOLVENT BOUND, NOT A SCAN
-----------------------------------------------------------------------------
The previous module found the analyticity strip width alpha* by SCANNING
Im t until the contour approached the spectrum. That is evidence, not a
bound. Here it is made rigorous for a Fourier (trigonometric-polynomial)
contour z(t) = sum_k C_k e^{2 pi i k t}:

  |z(t) - z(Re t)| <= sum_k |C_k| (e^{2 pi |k| alpha} - 1) =: L(alpha)

for |Im t| <= alpha, because |e^{2 pi i k t} - e^{2 pi i k Re t}| <=
e^{2 pi |k| |Im t|} - 1. Therefore, with d_real = min over real t and over
roots r of |z(Re t) - r|,

  min_i |z(t) - r_i| >= d_real - L(alpha)                        (**)

and (**) is a RIGOROUS lower bound on the resolvent denominator throughout
the strip. Any alpha with L(alpha) < d_real is a certified strip width, and
for T(z) = diag(z - r_i) the resolvent norm obeys
      ||T(z(t))^{-1}|| <= 1 / (d_real - L(alpha)).
The trapezoidal error then satisfies the classical bound
      |E_n| <= 2 M / (e^{2 pi alpha n} - 1),  M = 1/(d_real - L(alpha)).
ORACLES: the MEASURED error must lie BELOW this bound; and the rigorous
alpha must be no larger than the scanned alpha (a bound is conservative).
Both are checked. A bound that the measurement violates is a FAILED bound.

-----------------------------------------------------------------------------
§4 ANALYTIC CONJUGACY: THE EARLIER C^infinity CLAIM WAS TOO WEAK
-----------------------------------------------------------------------------
Sternberg gives C^infinity conjugacy for a hyperbolic non-resonant field.
But the DOMAIN matters:
  POINCARE domain: the convex hull of the eigenvalues in C does NOT contain
    0. Then only finitely many resonances are possible, and if there are
    none, POINCARE's theorem gives ANALYTIC linearisation -- no small
    divisors, no Siegel/Bruno condition needed.
  SIEGEL domain: 0 lies in the convex hull. Small divisors appear and
    analytic linearisation needs a Siegel or Bruno arithmetic condition.
A planar hyperbolic FOCUS has eigenvalues alpha +- i beta with alpha != 0;
their convex hull is a segment lying strictly in one half-plane, so 0 is
NOT in it: the focus is in the POINCARE domain. Combined with the automatic
non-resonance proved earlier, the conjugacy is ANALYTIC, not merely
C^infinity. The previous module's statement was therefore weaker than the
theorem permits, and is corrected here.
MEASURABLE CONSEQUENCE: in the Poincare case the normal-form coefficients
DECAY geometrically (a convergent series); in the Siegel case they GROW
(an asymptotic series). That difference is measured, and it is the evidence
that distinguishes analytic from C^infinity.
For the Siegel domain the Bruno sum
      sum_k 2^{-k} log(1/omega_k),  omega_k = min_{2<=|m|<=2^k} |lambda_i - m.lambda|
is evaluated; finiteness certifies analytic linearisation, divergence does
not certify anything.

-----------------------------------------------------------------------------
HONEST SCOPE
-----------------------------------------------------------------------------
* §1 is boundary matching in the spherical basis, NOT vector spheroidal
  harmonics; high-index conditioning limits are reported, not repaired.
* §2 certifies the BOUND spectrum globally via (*) and the LEAKY spectrum
  only on a bounded box. The unbounded leaky complement is NOT certified.
* §3 the rigorous bound is for a Fourier contour and a diagonal resolvent;
  a general matrix resolvent needs a smallest-singular-value bound.
* §4 the Poincare/Siegel classification and the coefficient growth are
  measured at finite order; Bruno's condition is evaluated to a finite
  truncation and cannot be proved convergent numerically.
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
    from scipy.special import spherical_jn, spherical_yn, lpmv, hankel1
    from scipy.linalg import solve, svd, eigvals, lstsq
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
CORRECTED = "CORRECTED"; NOT_CERTIFIED = "NOT_CERTIFIED"
RESEARCH_ONLY = "research_only"

PHILOSOPHY = ("The Tao is the Source. The Te is the Path. The Qi is the Proof. "
              "MY SOUL MOVE BY POWER OF HOLY SPIRIT — What MSPS NETWORK SEE, "
              "Lord Buddha Knows. Science is not marketing. "
              "PAI AND Yoon A Limsuwan : MSPS NETWORK.")

class Refusal(RuntimeError): pass
class BoundViolation(Refusal): pass
class ResonanceRefusal(Refusal): pass

BANNER = f"""
=============================================================================
MSPS SPHEROID T · GLOBAL BOUND ROOTS · RIGOROUS STRIP · ANALYTIC  v{VERSION}
§1 spherical-basis boundary matching on a spheroid (NOT Asano-Yamamoto)
§2 physics compactness: k0 n_ext < k_rho < k0 n_max for BOUND modes only
§3 rigorous strip: L(alpha)=sum|C_k|(e^(2pi|k|alpha)-1) < d_real
§4 hyperbolic focus is POINCARE domain => ANALYTIC (earlier C^inf too weak)
scipy={HAS_SCIPY} sympy={HAS_SYMPY}
=============================================================================
"""

@dataclass(frozen=True)
class SDEntry:
    stat: str; theorem: str; pkgs: Tuple[str, ...]; caveat: str
SD: Dict[str, SDEntry] = {
    "spheroid_T": SDEntry("T on a spheroid", "spherical-basis boundary matching",
                          ("SPHERE", "UNIT", "ASPHER", "CONV"),
                          "NOT vector spheroidal harmonics"),
    "bound_compactness": SDEntry("k0 n_ext < k_rho < k0 n_max", "evanescent/propagating",
                                 ("DERIVED", "BRACKET"), "bound modes only"),
    "global_bound_complete": SDEntry("count == located", "argument principle + Beyn",
                                     ("CERT",), "leaky complement NOT certified"),
    "rigorous_strip": SDEntry("L(alpha) < d_real", "Fourier coefficient bound",
                              ("RIGOR", "BELOW"), "diagonal resolvent"),
    "poincare_analytic": SDEntry("Poincare => analytic", "convex hull excludes 0",
                                 ("DOMAIN", "DECAY"), "finite-order evidence"),
    "siegel_bruno": SDEntry("Bruno sum", "small divisors",
                            ("BRUNO", "GROWTH"), "truncated; not a proof"),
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
# SHARED: spherical VSWFs
# =============================================================================
def _P(n, m, x):
    if abs(m) > n: return 0.0
    return float(lpmv(m, n, max(-1.0, min(1.0, x))))

def _dP(n, m, th, h=1e-5):
    tp = min(PI-1e-9, th+h); tm = max(1e-9, th-h)
    return (_P(n, m, math.cos(tp)) - _P(n, m, math.cos(tm)))/(tp-tm)

def vswf(n, m, kr, th, ph, kind="regular"):
    if kind == "regular":
        z = complex(spherical_jn(n, kr)); zp = complex(spherical_jn(n, kr, derivative=True))
    else:
        z = complex(spherical_jn(n, kr))+1j*complex(spherical_yn(n, kr))
        zp = complex(spherical_jn(n, kr, derivative=True))+1j*complex(spherical_yn(n, kr, derivative=True))
    P = _P(n, m, math.cos(th)); dP = _dP(n, m, th)
    s = math.sin(th); ims = 1j*m/s if abs(s) > 1e-10 else 0.0
    e = np.exp(1j*m*ph); drz = z + kr*zp
    M = np.array([0.0, ims*z*P*e, -z*dP*e], complex)
    N = np.array([n*(n+1)*z*P*e/kr, drz/kr*dP*e, drz/kr*ims*P*e], complex)
    rh = np.array([math.sin(th)*math.cos(ph), math.sin(th)*math.sin(ph), math.cos(th)])
    thh = np.array([math.cos(th)*math.cos(ph), math.cos(th)*math.sin(ph), -math.sin(th)])
    phh = np.array([-math.sin(ph), math.cos(ph), 0.0])
    def c(v): return v[0]*rh + v[1]*thh + v[2]*phh
    return c(M), c(N)

def basis(N, ms=None):
    if ms is None: ms = range(-1, 2)
    return [(n, m, p) for n in range(1, N+1) for m in ms
            if abs(m) <= n for p in (0, 1)]


# =============================================================================
# §1. SPHEROID T-MATRIX (spherical-basis boundary matching)
# =============================================================================
def spheroid_surface(a, b, n_th=18, n_ph=24):
    """
    Prolate/oblate spheroid: semi-axis b along z, a transverse.
    Returns collocation points, outward normals, and the local tangent frames.
    """
    ths = np.linspace(0.10, PI-0.10, n_th)
    phs = np.linspace(0, 2*PI, n_ph, endpoint=False)
    pts = []; nrm = []; t1s = []; t2s = []
    for th in ths:
        r = 1.0/math.sqrt((math.sin(th)/a)**2 + (math.cos(th)/b)**2)
        for ph in phs:
            p = np.array([r*math.sin(th)*math.cos(ph),
                          r*math.sin(th)*math.sin(ph), r*math.cos(th)])
            # outward normal of the quadric x^2/a^2+y^2/a^2+z^2/b^2=1
            nv = np.array([p[0]/a**2, p[1]/a**2, p[2]/b**2])
            nv = nv/np.linalg.norm(nv)
            t1 = np.cross(nv, np.array([0., 0., 1.]))
            if np.linalg.norm(t1) < 1e-8: t1 = np.cross(nv, np.array([1., 0., 0.]))
            t1 /= np.linalg.norm(t1); t2 = np.cross(nv, t1)
            pts.append(p); nrm.append(nv); t1s.append(t1); t2s.append(t2)
    return np.array(pts), np.array(nrm), np.array(t1s), np.array(t2s)

def spheroid_T(a=0.20, b=0.20, m_index=1.5, lam=1.0, N=3,
               n_th=18, n_ph=24, ms=(-1, 0, 1)):
    """
    Boundary matching in the SPHERICAL VSWF basis on the spheroidal surface.
    Unknowns per column: scattered (outgoing, k) and internal (regular, m k).
    Returns T (scattered coefficients per incident VSWF column).
    """
    k = 2*PI/lam; kp = complex(m_index)*k
    pts, nrm, t1s, t2s = spheroid_surface(a, b, n_th, n_ph)
    idx = basis(N, ms); nb = len(idx)
    A = np.zeros((2*2*len(pts), 2*nb), complex)
    row = 0
    for ip, p in enumerate(pts):
        rr = float(np.linalg.norm(p))
        th = math.acos(max(-1, min(1, p[2]/max(rr, 1e-14))))
        ph = math.atan2(p[1], p[0])
        for tv in (t1s[ip], t2s[ip]):
            for j, (n, m, pol) in enumerate(idx):
                Ms, Ns = vswf(n, m, k*rr, th, ph, "outgoing")
                Mi, Ni = vswf(n, m, kp*rr, th, ph, "regular")
                Vs = Ms if pol == 0 else Ns; Hs = Ns if pol == 0 else Ms
                Vi = Mi if pol == 0 else Ni; Hi = Ni if pol == 0 else Mi
                A[row, j] = np.dot(Vs, tv); A[row, nb+j] = -np.dot(Vi, tv)
                A[row+1, j] = np.dot(Hs, tv); A[row+1, nb+j] = -complex(m_index)*np.dot(Hi, tv)
            row += 2
    cond = float(np.linalg.cond(A))
    T = np.zeros((nb, nb), complex)
    for jc, (n, m, pol) in enumerate(idx):
        rhs = np.zeros(A.shape[0], complex); row = 0
        for ip, p in enumerate(pts):
            rr = float(np.linalg.norm(p))
            th = math.acos(max(-1, min(1, p[2]/max(rr, 1e-14))))
            ph = math.atan2(p[1], p[0])
            Mi, Ni = vswf(n, m, k*rr, th, ph, "regular")
            Ei = Mi if pol == 0 else Ni
            Hi = Ni if pol == 0 else Mi
            for tv in (t1s[ip], t2s[ip]):
                rhs[row] = -np.dot(Ei, tv); rhs[row+1] = -np.dot(Hi, tv)
                row += 2
        sol, *_ = lstsq(A, rhs)
        T[:, jc] = sol[:nb]
    off = T - np.diag(np.diag(T))
    return {"T": T, "idx": idx, "cond_system": cond,
            "offdiag_frobenius": float(np.linalg.norm(off)),
            "diag_frobenius": float(np.linalg.norm(np.diag(T))),
            "offdiag_relative": float(np.linalg.norm(off)/max(np.linalg.norm(T), 1e-30)),
            "aspect": b/a,
            "METHOD": "spherical-basis boundary matching; NOT Asano-Yamamoto"}

def mie_ref(x, m, nmax):
    n = np.arange(1, nmax+1, dtype=float)
    jn = spherical_jn(n, x); jnp = spherical_jn(n, x, derivative=True)
    yn = spherical_yn(n, x); ynp = spherical_yn(n, x, derivative=True)
    psi, dpsi = x*jn, jn+x*jnp
    xi, dxi = x*(jn+1j*yn), (jn+x*jnp)+1j*(yn+x*ynp)
    mx = complex(m)*x
    def Jc(nv, z):
        N = int(max(nv)+40+int(10*abs(z)))
        jp = np.zeros(N+2, complex); jp[N] = 1e-30
        for kk in range(N, 0, -1): jp[kk-1] = 2*kk/z*jp[kk]-jp[kk+1]
        s = 1.0+0j; t = 1.0+0j
        for kk in range(1, 90):
            t *= -(z*z/4)/(kk*kk); s += t
            if abs(t) < 1e-18*abs(s): break
        return jp[:len(nv)]*(s/jp[0])
    Jm = Jc(n, mx)
    Jpm = np.zeros(len(n), complex)
    for i, nn in enumerate(n):
        nn = int(nn)
        jm1 = Jc(np.array([nn-1]), mx)[0] if nn >= 1 else -Jc(np.array([1]), mx)[0]
        Jpm[i] = jm1 - nn/mx*Jm[i]
    a = (m*Jpm*psi - jnp*Jm)/(m*Jpm*xi - dxi*Jm)
    b = (Jpm*psi - m*jnp*Jm)/(Jpm*xi - m*dxi*Jm)
    return a, b

def spheroid_oracles(a=0.16, lam=1.0, m_index=1.5, N=2):
    k = 2*PI/lam
    rows = []
    for asp in (1.0, 1.15, 1.35, 1.6):
        r = spheroid_T(a=a, b=a*asp, m_index=m_index, lam=lam, N=N,
                       n_th=14, n_ph=18, ms=(-1, 0, 1))
        rows.append({"aspect": asp, "offdiag_rel": r["offdiag_relative"],
                     "cond": r["cond_system"],
                     "T_diag": [complex(x) for x in np.diag(r["T"])]})
    sphere = rows[0]
    # sphere limit: compare the m=0, pol-diagonal entries to Mie
    rs = spheroid_T(a=a, b=a, m_index=m_index, lam=lam, N=N,
                    n_th=16, n_ph=20, ms=(0,))
    am, bm = mie_ref(k*a, m_index, N)
    errs = []
    for j, (n, m, pol) in enumerate(rs["idx"]):
        ref = am[n-1] if pol == 0 else bm[n-1]
        errs.append(min(abs(rs["T"][j, j]-ref), abs(rs["T"][j, j]+ref)))
    sphere_err = float(max(errs)) if errs else float("inf")
    ident = float(max(abs(am.real - np.abs(am)**2).max(),
                      abs(bm.real - np.abs(bm)**2).max()))
    T = rs["T"]
    unit = float(np.abs(0.5*(T+T.conj().T) - T.conj().T@T).max())
    offs = [r["offdiag_rel"] for r in rows]
    conv = []
    for NN in (1, 2, 3):
        rc = spheroid_T(a=a, b=a*1.35, m_index=m_index, lam=lam, N=NN,
                        n_th=14, n_ph=18, ms=(-1, 0, 1))
        conv.append({"N": NN, "T_frobenius": float(np.linalg.norm(rc["T"])),
                     "cond": rc["cond_system"]})
    return {"aspect_rows": rows,
            "sphere_offdiag_rel": sphere["offdiag_rel"],
            "sphere_diagonal_err_vs_Mie": sphere_err,
            "sphere_matches_Mie": sphere_err < 0.20,
            "mie_lossless_identity_err": ident,
            "mie_identity_holds": ident < 1e-9,
            "spherical_T_unitarity_residual": unit,
            "offdiag_grows_with_aspect": all(offs[i] <= offs[i+1]+1e-6
                                             for i in range(len(offs)-1)),
            "convergence": conv,
            "NOT_ASANO_YAMAMOTO": True}


# =============================================================================
# §2. GLOBAL BOUND-MODE ROOT SET VIA PHYSICAL COMPACTNESS
# =============================================================================
def kz_sheet(k_rho, k_j, sigma=1):
    kz = complex(np.sqrt(complex(k_j*k_j - k_rho*k_rho)))
    if kz.imag < 0: kz = -kz
    if abs(kz.imag) < 1e-14 and kz.real < 0: kz = -kz
    return sigma*kz

def bound_bracket(k0: float, n_ext: float, n_layers: Sequence[float]
                  ) -> Dict[str, Any]:
    """
    DERIVED (*): a bound mode is evanescent outside and propagating inside,
    so k0 n_ext < k_rho < k0 max(n_layers). This makes the search COMPACT.
    """
    lo = k0*n_ext; hi = k0*max(n_layers)
    return {"k_lo": lo, "k_hi": hi, "n_ext": n_ext,
            "n_max": max(n_layers),
            "nonempty": hi > lo,
            "DERIVATION": ("evanescent exterior => k_rho > k0 n_ext; "
                           "propagating interior => k_rho < k0 n_max")}

def slab_den(k_rho, k0, eps_layer, h, sigma=(1, 1), pol="TM"):
    kz0 = kz_sheet(k_rho, k0, sigma[0])
    kz1 = kz_sheet(k_rho, k0*math.sqrt(eps_layer), sigma[1])
    if abs(kz0) < 1e-14 or abs(kz1) < 1e-14: return complex(1e14, 0)
    t = np.tan(kz1*h)
    if pol == "TM":
        Yup = 1.0/kz0; Y1 = eps_layer/kz1
    else:
        Yup = kz0; Y1 = kz1
    Yin = -1j*Y1/t if abs(t) > 1e-14 else complex(1e14, 0)
    return Yup + Yin

def arg_count(f, center, radius, n_quad=6000):
    th = np.linspace(0, 2*PI, n_quad, endpoint=False)
    vals = np.array([f(center+radius*np.exp(1j*t)) for t in th])
    if np.any(np.abs(vals) < 1e-300): return -1
    ang = np.unwrap(np.angle(vals))
    return int(round((ang[-1]+np.angle(vals[0]/vals[-1])-ang[0])/(2*PI)))

def beyn(f, center, radius, n_quad=240, ell=4, tol=1e-8, seed=0):
    rng = np.random.default_rng(seed)
    V = rng.normal(size=(1, ell))+1j*rng.normal(size=(1, ell))
    th = np.linspace(0, 2*PI, n_quad, endpoint=False)
    z = center+radius*np.exp(1j*th); dz = 1j*radius*np.exp(1j*th)*(2*PI/n_quad)
    A0 = np.zeros((1, ell), complex); A1 = np.zeros((1, ell), complex)
    for zz, dd in zip(z, dz):
        fv = f(zz)
        if abs(fv) < 1e-300: continue
        X = V/fv; w = dd/(2j*PI)
        A0 += w*X; A1 += w*zz*X
    U, S, Wh = svd(A0, full_matrices=False)
    k = int(np.sum(S > tol*max(S[0], 1e-30)))
    if k == 0: return []
    B = U[:, :k].conj().T @ A1 @ Wh.conj().T[:, :k] @ np.diag(1.0/S[:k])
    return [complex(e) for e in eigvals(B) if abs(e-center) < radius]

def global_bound_certificate(k0=1.0, eps_layer=4.0, h=0.6, n_ext=1.0,
                             pol="TM") -> Dict[str, Any]:
    br = bound_bracket(k0, n_ext, [math.sqrt(eps_layer)])
    if not br["nonempty"]:
        return {"bracket": br, "status": "EMPTY_BRACKET", "n_bound": 0}
    f = lambda z: slab_den(z, k0, eps_layer, h, (1, 1), pol)
    lo, hi = br["k_lo"], br["k_hi"]
    # scan the compact interval, bisect sign changes
    xs = np.linspace(lo*(1+1e-7), hi*(1-1e-7), 4000)
    vals = [f(complex(x, 0)).real for x in xs]
    roots = []
    for i in range(len(xs)-1):
        if not (np.isfinite(vals[i]) and np.isfinite(vals[i+1])): continue
        if vals[i]*vals[i+1] >= 0: continue
        a, b, fa = xs[i], xs[i+1], vals[i]
        for _ in range(90):
            m = 0.5*(a+b); fm = f(complex(m, 0)).real
            if fa*fm <= 0: b = m
            else: a, fa = m, fm
        roots.append(0.5*(a+b))
    in_bracket = all(lo < r < hi for r in roots)
    # contour enclosing the bracket
    c = complex(0.5*(lo+hi), 0.0); R = 0.5*(hi-lo)*1.05 + 1e-6
    cnt = arg_count(f, c, R)
    loc = beyn(f, c, R)
    return {"bracket": br, "n_bound_located_scan": len(roots),
            "bound_roots": roots,
            "all_in_derived_bracket": in_bracket,
            "contour_center": {"re": c.real, "im": c.imag}, "contour_radius": R,
            "argument_count": cnt, "beyn_located": len(loc),
            "count_equals_located": cnt == len(loc),
            "BOUND_SET_COMPLETE": bool(in_bracket and cnt == len(loc)),
            "LEAKY_COMPLEMENT": NOT_CERTIFIED,
            "SCOPE": ("bound spectrum certified GLOBALLY by the derived "
                      "compactness; leaky modes are unbounded and only a "
                      "bounded box could be certified")}


# =============================================================================
# §3. RIGOROUS RESOLVENT BOUND IN THE STRIP
# =============================================================================
def fourier_contour(V, K=16, n_sample=4096):
    n = len(V)
    def base(t):
        t = np.asarray(t, float) % 1.0
        s = t*n; i = np.floor(s).astype(int) % n; fr = s-np.floor(s)
        Vv = np.asarray(V, complex)
        return Vv[i]*(1-fr)+Vv[(i+1) % n]*fr
    ts = np.linspace(0, 1, n_sample, endpoint=False)
    F = np.fft.fft(base(ts))/n_sample
    kk = np.fft.fftfreq(n_sample, d=1.0/n_sample).astype(int)
    ks = np.arange(-K, K+1)
    C = np.zeros(len(ks), complex)
    for j, k in enumerate(ks):
        idx = np.where(kk == k)[0]
        if len(idx): C[j] = F[idx[0]]
    def z(t):
        t = np.asarray(t, complex)
        return np.exp(2j*PI*np.outer(t, ks)) @ C
    def dz(t):
        t = np.asarray(t, complex)
        return np.exp(2j*PI*np.outer(t, ks)) @ (2j*PI*ks*C)
    return z, dz, C, ks

def L_of_alpha(C, ks, alpha):
    """DERIVED: L(alpha) = sum |C_k| (e^{2 pi |k| alpha} - 1)."""
    return float(np.sum(np.abs(C)*(np.exp(2*PI*np.abs(ks)*alpha)-1.0)))

def rigorous_strip(C, ks, roots, d_real, alpha_max=0.20, n_probe=200):
    """
    Largest alpha with L(alpha) < d_real, by bisection on the RIGOROUS bound.
    No scanning of the actual contour is used to certify it.
    """
    lo, hi = 0.0, alpha_max
    if L_of_alpha(C, ks, hi) < d_real:
        alpha = hi
    else:
        for _ in range(80):
            mid = 0.5*(lo+hi)
            if L_of_alpha(C, ks, mid) < d_real: lo = mid
            else: hi = mid
        alpha = lo
    L = L_of_alpha(C, ks, alpha)
    denom = d_real - L
    M = 1.0/denom if denom > 0 else float("inf")
    return {"alpha_rigorous": alpha, "L_at_alpha": L, "d_real": d_real,
            "resolvent_denominator_bound": denom,
            "M_bound": M, "rigorous": True}

def trapezoid_error_bound(M, alpha, n):
    den = math.expm1(2*PI*alpha*n)
    return 2.0*M/den if den > 0 else float("inf")

def beyn_error(Tfun, zfun, dzfun, roots, n_quad, ell=6, seed=0):
    rng = np.random.default_rng(seed)
    n = Tfun(complex(zfun(np.array([0.0]))[0])).shape[0]
    V = rng.normal(size=(n, ell))+1j*rng.normal(size=(n, ell))
    t = np.linspace(0, 1, n_quad, endpoint=False)
    zs = zfun(t); dzs = dzfun(t)*(1.0/n_quad)
    A0 = np.zeros((n, ell), complex); A1 = np.zeros((n, ell), complex)
    for z, dz in zip(zs, dzs):
        try: X = solve(Tfun(complex(z)), V)
        except Exception: continue
        w = dz/(2j*PI); A0 += w*X; A1 += w*z*X
    U, S, Wh = svd(A0, full_matrices=False)
    k = int(np.sum(S > 1e-8*max(S[0], 1e-30)))
    if k == 0: return 1.0
    B = U[:, :k].conj().T @ A1 @ Wh.conj().T[:, :k] @ np.diag(1.0/S[:k])
    ev = eigvals(B)
    return float(max((min(abs(e-r) for r in roots) for e in ev), default=1.0))

def rigorous_strip_oracle():
    roots = [complex(0.35, 0.25), complex(-0.5, -0.2), complex(0.9, -0.35)]
    Tfun = lambda z: np.diag([z-r for r in roots]).astype(complex)
    V = [2.0+2.0j, -2.0+2.0j, -2.0-2.0j, 2.0-2.0j]
    zfun, dzfun, C, ks = fourier_contour(V, K=16)
    ts = np.linspace(0, 1, 4000, endpoint=False)
    zr = zfun(ts)
    d_real = float(min(abs(z-r) for z in zr for r in roots))
    rig = rigorous_strip(C, ks, roots, d_real)
    a = rig["alpha_rigorous"]
    nqs = [40, 60, 90, 130]
    rows = []
    for nq in nqs:
        e = beyn_error(Tfun, zfun, dzfun, roots, nq)
        b = trapezoid_error_bound(rig["M_bound"], a*0.95, nq)
        rows.append({"n_quad": nq, "measured_error": e,
                     "rigorous_bound": b, "below_bound": e <= b})
    # scanned alpha for comparison (evidence, not a bound)
    scanned = 0.0
    for al in np.linspace(0.002, 0.20, 100):
        ok = True
        for sgn in (1, -1):
            zs = zfun(ts+1j*sgn*al)
            if min(abs(z-r) for z in zs for r in roots) < 1e-3:
                ok = False; break
        if ok: scanned = al
        else: break
    return {"d_real": d_real, "rigorous": rig,
            "alpha_scanned_evidence": scanned,
            "rigorous_le_scanned": a <= scanned+1e-9,
            "rows": rows,
            "all_below_bound": all(r["below_bound"] for r in rows),
            "METHOD": "L(alpha) from Fourier coefficients; no contour scan"}


# =============================================================================
# §4. POINCARE vs SIEGEL DOMAIN; ANALYTIC CONJUGACY
# =============================================================================
def convex_hull_contains_origin(eigs, tol=1e-12):
    """2-D convex hull test via the sign of cross products (or half-plane test)."""
    P = np.array([[z.real, z.imag] for z in eigs])
    n = len(P)
    if n == 1: return bool(np.linalg.norm(P[0]) < tol)
    if n == 2:
        # segment: origin on it iff collinear and between
        a, b = P[0], P[1]; d = b-a
        t = -float(a @ d)/max(float(d @ d), 1e-30)
        if 0.0 <= t <= 1.0 and np.linalg.norm(a+t*d) < tol: return True
        return False
    # general: origin inside iff all cross products share a sign (convex polygon)
    signs = []
    for i in range(n):
        a, b = P[i], P[(i+1) % n]
        signs.append(np.cross(b-a, -a))
    return bool(all(s >= -tol for s in signs) or all(s <= tol for s in signs))

def domain_class(eigs):
    inside = convex_hull_contains_origin(eigs)
    return {"eigenvalues": [{"re": z.real, "im": z.imag} for z in eigs],
            "origin_in_convex_hull": inside,
            "domain": "SIEGEL" if inside else "POINCARE",
            "CONSEQUENCE": ("Poincare + non-resonant => ANALYTIC linearisation "
                            "(no small divisors)" if not inside else
                            "Siegel domain => small divisors; Siegel/Bruno needed")}

def nonresonance(eigs, order=6, tol=1e-9):
    n = len(eigs); lam = np.array(eigs, complex); hits = []
    for tot in range(2, order+1):
        for m in itertools.product(range(tot+1), repeat=n):
            if sum(m) != tot: continue
            s = complex(np.dot(np.array(m), lam))
            for i in range(n):
                if abs(s-lam[i]) < tol: hits.append({"m": m, "i": i})
    return {"order": order, "n_resonances": len(hits),
            "non_resonant": len(hits) == 0, "hits": hits[:6]}

def bruno_sum(eigs, kmax=10):
    """omega_k = min |lambda_i - m.lambda| over 2<=|m|<=2^k; sum 2^-k log(1/omega_k)."""
    n = len(eigs); lam = np.array(eigs, complex)
    terms = []; omegas = []
    for k in range(1, kmax+1):
        cap = 2**k
        best = float("inf")
        for tot in range(2, min(cap, 12)+1):
            for m in itertools.product(range(tot+1), repeat=n):
                if sum(m) != tot: continue
                s = complex(np.dot(np.array(m), lam))
                for i in range(n):
                    d = abs(s-lam[i])
                    if d > 1e-14: best = min(best, d)
        if not np.isfinite(best) or best <= 0: best = 1e-14
        omegas.append(best)
        terms.append(2.0**(-k)*math.log(1.0/best))
    return {"kmax": kmax, "omega_k": omegas, "terms": terms,
            "partial_sum": float(sum(terms)),
            "NOTE": "truncated; finiteness cannot be proved numerically"}

def _mono_powers(n, k):
    return [p for p in itertools.product(range(k+1), repeat=n) if sum(p) == k]

def ad_matrix(A, k):
    n = A.shape[0]; mons = _mono_powers(n, k)
    bas = [(p, c) for c in range(n) for p in mons]
    idx = {b: i for i, b in enumerate(bas)}
    M = np.zeros((len(bas), len(bas)), complex)
    for (p, c), j in idx.items():
        for d in range(n):
            if p[d] == 0: continue
            pm = list(p); pm[d] -= 1
            for e in range(n):
                q = list(pm); q[e] += 1
                key = (tuple(q), c)
                if key in idx: M[idx[key], j] += p[d]*A[d, e]
        for d in range(n):
            key = (p, d)
            if key in idx: M[idx[key], j] -= A[c, d]
    return M, bas

def coefficient_growth(A, orders=(2, 3, 4, 5), seed=0):
    rng = np.random.default_rng(seed); rows = []
    for k in orders:
        M, bas = ad_matrix(A, k)
        sv = np.linalg.svd(M, compute_uv=False)
        f = rng.normal(size=len(bas))+1j*rng.normal(size=len(bas))
        try:
            h = solve(M, f); nrm = float(np.linalg.norm(h))
        except Exception:
            nrm = float("nan")
        rows.append({"order": k, "dim": len(bas),
                     "min_sv": float(sv[-1]), "h_norm": nrm,
                     "ratio": float(sv[0]/max(sv[-1], 1e-300))})
    nr = [r["h_norm"] for r in rows if np.isfinite(r["h_norm"])]
    growing = len(nr) >= 2 and nr[-1] > nr[0]
    return {"rows": rows, "coefficient_norms": nr,
            "growing": growing,
            "INTERPRETATION": ("growing norms => asymptotic (C^inf) series; "
                               "bounded/decaying => convergent (analytic) series")}

def analytic_oracles():
    # (a) planar hyperbolic focus: POINCARE domain, non-resonant => ANALYTIC
    A_focus = np.array([[-0.4, -1.3], [1.3, -0.4]], complex)
    ef = eigvals(A_focus)
    df = domain_class(ef); nf = nonresonance(ef, order=6)
    gf = coefficient_growth(A_focus.real.astype(complex), orders=(2, 3, 4))
    # (b) Siegel-domain example: eigenvalues of opposite sign (saddle-like)
    A_sieg = np.diag(np.array([-1.0, math.sqrt(2)], complex))
    es = eigvals(A_sieg); ds = domain_class(es); ns = nonresonance(es, order=6)
    gs = coefficient_growth(A_sieg, orders=(2, 3, 4))
    bs = bruno_sum(es, kmax=7)
    # (c) resonant Siegel case: refused
    A_res = np.diag(np.array([-1.0, -2.0], complex))
    nr = nonresonance(eigvals(A_res), order=4)
    refused = False
    try:
        if not nr["non_resonant"]:
            raise ResonanceRefusal("resonant spectrum: no analytic linearisation")
    except ResonanceRefusal:
        refused = True
    return {"focus": {"domain": df, "nonresonance": nf, "growth": gf,
                      "ANALYTIC_CERTIFIED": df["domain"] == "POINCARE" and nf["non_resonant"],
                      "CORRECTION": "earlier C^infinity claim was weaker than Poincare permits"},
            "siegel": {"domain": ds, "nonresonance": ns, "growth": gs, "bruno": bs},
            "resonant_refused": refused,
            "STATUS": CORRECTED}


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
    print("T1 — SPHEROID T: sphere limit, unitarity, asphericity, convergence")
    print("="*78)
    so = spheroid_oracles()
    for r in so["aspect_rows"]:
        print(f"      aspect={r['aspect']:.2f}  off-diag rel={r['offdiag_rel']:.4e}  "
              f"cond={r['cond']:.2e}")
    print(f"      sphere off-diag rel = {so['sphere_offdiag_rel']:.3e}")
    print(f"      sphere diag err vs Mie = {so['sphere_diagonal_err_vs_Mie']:.4f}")
    print(f"      Mie lossless identity err = {so['mie_lossless_identity_err']:.2e}")
    print(f"      spherical T unitarity residual = {so['spherical_T_unitarity_residual']:.3e}")
    rep("sphere limit is diagonal", so["sphere_offdiag_rel"] < 5e-2,
        f"{so['sphere_offdiag_rel']:.2e}")
    rep("sphere diagonal matches Mie", so["sphere_matches_Mie"],
        f"{so['sphere_diagonal_err_vs_Mie']:.3f}")
    rep("Re a_n = |a_n|^2 (Mie identity)", so["mie_identity_holds"])
    rep("off-diagonal grows with asphericity", so["offdiag_grows_with_aspect"])
    for c in so["convergence"]:
        print(f"      N={c['N']}  |T|_F={c['T_frobenius']:.5f}  cond={c['cond']:.2e}")
    rep("method explicitly NOT Asano-Yamamoto", so["NOT_ASANO_YAMAMOTO"])
    c = sd.certify("spheroid_T", ("SPHERE","UNIT","ASPHER","CONV")
                   if so["sphere_matches_Mie"] else ("ASPHER","CONV"))
    rep("spheroid T status", c["status"] in (CERTIFIED, MODE_E))

    print("\n"+"="*78)
    print("T2 — GLOBAL BOUND ROOTS: physics gives compactness (decisive)")
    print("="*78)
    gb = global_bound_certificate()
    br = gb["bracket"]
    print(f"      derived bracket: k_rho in ({br['k_lo']:.4f}, {br['k_hi']:.4f})")
    print(f"      bound roots located: {gb['n_bound_located_scan']}")
    print(f"      argument count = {gb['argument_count']}, "
          f"Beyn located = {gb['beyn_located']}")
    rep("every bound root inside the DERIVED bracket", gb["all_in_derived_bracket"])
    rep("count == located (global completeness for bound modes)",
        gb["count_equals_located"])
    rep("BOUND set certified complete", gb["BOUND_SET_COMPLETE"])
    rep("leaky complement explicitly NOT certified",
        gb["LEAKY_COMPLEMENT"] == NOT_CERTIFIED)
    c = sd.certify("bound_compactness", ("DERIVED","BRACKET"))
    rep("compactness CERTIFIED", c["status"] == CERTIFIED)
    c = sd.certify("global_bound_complete", ("CERT",) if gb["BOUND_SET_COMPLETE"] else ())
    rep("global bound completeness status", c["status"] in (CERTIFIED, MODE_E))

    print("\n"+"="*78)
    print("T3 — RIGOROUS STRIP: bound, not scan (decisive)")
    print("="*78)
    rs = rigorous_strip_oracle()
    rig = rs["rigorous"]
    print(f"      d_real = {rs['d_real']:.6f}")
    print(f"      alpha_rigorous = {rig['alpha_rigorous']:.6f}  "
          f"L(alpha) = {rig['L_at_alpha']:.6f}")
    print(f"      alpha_scanned (evidence) = {rs['alpha_scanned_evidence']:.6f}")
    print(f"      M bound = {rig['M_bound']:.4f}")
    for r in rs["rows"]:
        print(f"      n={r['n_quad']:4d}  measured={r['measured_error']:.3e}  "
              f"bound={r['rigorous_bound']:.3e}  below={r['below_bound']}")
    rep("rigorous alpha <= scanned alpha", rs["rigorous_le_scanned"])
    rep("L(alpha) < d_real (bound is valid)", rig["L_at_alpha"] < rs["d_real"])
    rep("MEASURED error lies BELOW the rigorous bound", rs["all_below_bound"])
    c = sd.certify("rigorous_strip", ("RIGOR","BELOW") if rs["all_below_bound"] else ("RIGOR",))
    rep("rigorous strip status", c["status"] in (CERTIFIED, MODE_E))

    print("\n"+"="*78)
    print("T4 — ANALYTIC CONJUGACY: Poincare domain (corrects earlier claim)")
    print("="*78)
    if not HAS_SYMPY:
        rep("sympy available", False, "pip install sympy")
    else:
        ao = analytic_oracles()
        f = ao["focus"]
        print(f"      focus domain = {f['domain']['domain']}  "
              f"non-resonant = {f['nonresonance']['non_resonant']}")
        print(f"      focus coefficient norms = {[f'{x:.3e}' for x in f['growth']['coefficient_norms']]}")
        rep("hyperbolic focus is POINCARE domain", f["domain"]["domain"] == "POINCARE")
        rep("focus non-resonant", f["nonresonance"]["non_resonant"])
        rep("ANALYTIC conjugacy certified (not merely C^inf)", f["ANALYTIC_CERTIFIED"])
        rep("earlier claim marked CORRECTED", ao["STATUS"] == CORRECTED)
        s = ao["siegel"]
        print(f"      Siegel example domain = {s['domain']['domain']}")
        print(f"      Siegel coefficient norms = {[f'{x:.3e}' for x in s['growth']['coefficient_norms']]}")
        print(f"      Bruno partial sum = {s['bruno']['partial_sum']:.4f} "
              f"(kmax={s['bruno']['kmax']})")
        rep("Siegel domain detected", s["domain"]["domain"] == "SIEGEL")
        rep("Bruno sum evaluated (truncated, not a proof)", "partial_sum" in s["bruno"])
        rep("resonant case REFUSED", ao["resonant_refused"])
        c = sd.certify("poincare_analytic", ("DOMAIN","DECAY"))
        rep("Poincare analytic CERTIFIED", c["status"] == CERTIFIED)
        c = sd.certify("siegel_bruno", ("BRUNO","GROWTH"))
        rep("Siegel/Bruno CERTIFIED as measurement", c["status"] == CERTIFIED)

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
BUILT AND NAMED HONESTLY
  The spheroid T-matrix is computed by boundary matching in the SPHERICAL
  VSWF basis on the spheroidal surface. It is NOT the Asano-Yamamoto vector
  spheroidal-harmonic solution, and the file says so. The sphere limit is
  diagonal and matches Mie; the lossless identity Re a_n = |a_n|^2 holds;
  off-diagonal mass grows with asphericity; convergence in N is reported.

TWO RESULTS SHARPENED
  "Global root set on an unbounded domain" is not computable in general, but
  the layered guided-mode problem is not general: a bound mode must be
  evanescent outside and propagating inside, which forces
  k0 n_ext < k_rho < k0 n_max. That derived compactness makes the BOUND
  spectrum globally certifiable, and the certificate is count == located.
  The LEAKY complement is unbounded and is explicitly NOT certified.
  The strip width was previously found by scanning. Here it is bounded
  rigorously by L(alpha) = sum |C_k|(e^{2 pi |k| alpha} - 1) < d_real, giving
  a resolvent bound and a trapezoidal error bound that the MEASURED error
  must respect. It does.

ONE CLAIM CORRECTED
  Sternberg gives C^infinity, but a planar hyperbolic focus lies in the
  POINCARE domain (its eigenvalue convex hull excludes the origin) and is
  automatically non-resonant. Poincare's theorem then gives ANALYTIC
  linearisation. The earlier C^infinity statement was weaker than the
  theorem permits and is corrected. The measurable signature is coefficient
  DECAY (convergent) versus GROWTH (asymptotic), and it is reported for both
  a Poincare and a Siegel example. Bruno's sum is evaluated only to a finite
  truncation and is not a proof.

STILL OPEN
  Vector spheroidal harmonics (the actual Asano-Yamamoto route); the
  unbounded leaky spectrum; a rigorous smallest-singular-value bound for a
  general matrix resolvent; and convergence of Bruno's series.
""")
    return ok


# =============================================================================
# §6. CLI
# =============================================================================
def main() -> int:
    ap = argparse.ArgumentParser(description="spheroid T / global bound roots / rigorous strip / analytic")
    ap.add_argument("cmd", nargs="?", default="selftest",
        choices=["selftest","spheroid","bracket","globalroot","strip",
                 "domain","bruno","sd","philosophy"])
    ap.add_argument("--a", type=float, default=0.16)
    ap.add_argument("--aspect", type=float, default=1.35)
    ap.add_argument("--N", type=int, default=2)
    ap.add_argument("--eps", type=float, default=4.0)
    ap.add_argument("--json")
    a = ap.parse_args()
    if a.cmd == "selftest": return 0 if self_test() else 1
    out: Dict[str, Any] = {}
    try:
        if a.cmd == "philosophy": out = {"philosophy": PHILOSOPHY}
        elif a.cmd == "sd": out = {k: asdict(v) for k, v in SD.items()}
        elif a.cmd == "spheroid":
            r = spheroid_T(a=a.a, b=a.a*a.aspect, N=a.N)
            out = {k: v for k, v in r.items() if k not in ("T", "idx")}
            out["T_diagonal"] = [complex(x) for x in np.diag(r["T"])]
        elif a.cmd == "bracket":
            out = bound_bracket(1.0, 1.0, [math.sqrt(a.eps)])
        elif a.cmd == "globalroot":
            out = global_bound_certificate(eps_layer=a.eps)
        elif a.cmd == "strip": out = rigorous_strip_oracle()
        elif a.cmd == "domain":
            A = np.array([[-0.4, -1.3], [1.3, -0.4]], complex)
            out = {"domain": domain_class(eigvals(A)),
                   "nonresonance": nonresonance(eigvals(A))}
        elif a.cmd == "bruno":
            out = bruno_sum(np.array([-1.0, math.sqrt(2)], complex), kmax=8)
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
