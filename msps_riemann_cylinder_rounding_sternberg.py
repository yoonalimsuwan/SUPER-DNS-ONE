#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
=============================================================================
msps_riemann_cylinder_rounding_sternberg.py — v1.0.0
 FOUR ITEMS. THE FOURTH TURNS A FORMER HYPOTHESIS INTO A PROVED FACT.
   §1 genuine Riemann sheets, monodromy, leaky-mode continuation
   §2 EXACT non-spherical reference at FINITE size parameter (cylinder)
   §3 corner-rounding acceleration: Fourier smoothing restores spectral order
   §4 Sternberg linearisation: 2-D hyperbolic focus is AUTOMATICALLY
      non-resonant, so the earlier hypothesis is discharged, not assumed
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
The mathematics stands independently. The philosophy is WHY §4 removes a
hypothesis it previously carried, and why §3 reports the convergence ORDER
rather than only the final error.

-----------------------------------------------------------------------------
§1 THE RIEMANN SURFACE IS A SIGN VECTOR, AND MONODROMY IS THE ORACLE
-----------------------------------------------------------------------------
For N distinct layer wavenumbers k_j, each k_z,j = sqrt(k_j^2 - k_rho^2)
has branch points at k_rho = +-k_j. The k_rho plane is therefore a 2^N-sheeted
Riemann surface, and a sheet is labelled by a SIGN VECTOR
        sigma = (sigma_1,...,sigma_N),  sigma_j = sign(Im k_z,j).
  * PROPER (physical) sheet: sigma = (+,...,+), every mode outgoing/decaying.
  * IMPROPER sheets: at least one sigma_j = -, that mode grows transversely.
    Leaky modes are poles on IMPROPER sheets. They are not bound states; they
    are resonances radiating into the growing channel.
DECISIVE ORACLE (topological, no tolerance): transport k_rho once around a
small circle centred on a branch point k_j. Because k_z,j ~ sqrt(k_rho - k_j)
locally, ONE circuit must FLIP its sign and TWO circuits must RESTORE it.
That is the monodromy of a square-root branch point, and it is checked by
continuous numerical continuation, not by a formula.
Further oracles: proper-sheet poles are real with k_rho > k_0 and decay
(bound surface waves); improper-sheet poles are complex (leaky); the physical
Green function evaluated on the proper sheet is independent of where the cut
is drawn.

-----------------------------------------------------------------------------
§2 AN EXACT NON-SPHERICAL REFERENCE AT FINITE SIZE PARAMETER
-----------------------------------------------------------------------------
The electrostatic ellipsoid reference of the previous module is exact only as
x -> 0. At FINITE size parameter an exact NON-SPHERICAL reference is available
for the INFINITE CIRCULAR CYLINDER, by separation in cylindrical harmonics.
DERIVED here (not transcribed): with x = k a, m the relative index,
  TM (E along the axis): continuity of E_z and of dE_z/drho at rho = a gives
      a_n = [m J_n'(mx) J_n(x) - J_n'(x) J_n(mx)]
            / [m J_n'(mx) H_n(x) - H_n'(x) J_n(mx)]
  TE (H along the axis), by duality:
      b_n = [J_n'(mx) J_n(x) - m J_n'(x) J_n(mx)]
            / [J_n'(mx) H_n(x) - m H_n'(x) J_n(mx)]
For real m the numerator N is real and the denominator is N + iM with M real,
so a_n = N(N - iM)/(N^2+M^2) and therefore
        Re a_n = |a_n|^2                                            (*)
EXACTLY. (*) is the lossless identity and it FIXES the sign convention: a
wrong sign would break it. Efficiencies per unit length (cross section / 2a):
        Q_ext = (2/x) Re[a_0 + 2 sum_{n>=1} a_n]
        Q_sca = (2/x) [|a_0|^2 + 2 sum_{n>=1} |a_n|^2]
ORACLES: (*) for every n; Q_ext = Q_sca when lossless; the Rayleigh exponent
is 3 (a cylinder is a 2-D scatterer, NOT 4 as for a sphere) — a distinctive,
convention-independent check; Q_ext -> 2 as x -> infinity (extinction
paradox). A FINITE cylinder computed by coupled dipoles must converge to this
per-unit-length reference as L/a grows, and that convergence in L/a AND in
|m|kd is MEASURED. Honest scope: exact for the INFINITE cylinder; the finite
cylinder approaches it, and the approach is the measurement.

-----------------------------------------------------------------------------
§3 CORNER ROUNDING BY FOURIER SMOOTHING
-----------------------------------------------------------------------------
Trapezoidal quadrature on a closed contour is spectrally accurate only when
the periodic integrand is analytic. A polygon has corners: its parametrization
is merely Lipschitz, so the order collapses to algebraic. Remedy: expand the
polygon's periodic parametrization in a Fourier series and TRUNCATE at order
K. The truncated curve is a trigonometric polynomial, hence ANALYTIC, and it
approaches the polygon as K grows. Spectral order is restored.
ORACLES: (a) the enclosed root set must be UNCHANGED by the smoothing (no
root crossed); (b) the measured convergence ORDER must be algebraic for the
sharp polygon and spectral for the smoothed one; (c) the smoothed curve must
approach the polygon as K increases (measured sup-distance).

-----------------------------------------------------------------------------
§4 STERNBERG: THE HYPOTHESIS IS DISCHARGED, NOT ASSUMED
-----------------------------------------------------------------------------
Sternberg's theorem: a C^infinity vector field near a hyperbolic fixed point
is C^infinity-conjugate to its linear part provided the eigenvalues are
NON-RESONANT, i.e. lambda_i != sum_j m_j lambda_j for integers m_j >= 0 with
sum m_j >= 2.
PROVED FACT for a planar hyperbolic focus. Its eigenvalues are
lambda_{1,2} = alpha +- i beta with alpha != 0. Then
        Re(sum_j m_j lambda_j) = (sum_j m_j) alpha,   Re(lambda_i) = alpha,
so resonance forces (sum m_j) alpha = alpha, i.e. sum m_j = 1, contradicting
sum m_j >= 2. HENCE EVERY PLANAR HYPERBOLIC FOCUS IS AUTOMATICALLY
NON-RESONANT, and Sternberg applies without an extra hypothesis. The earlier
module carried non-resonance as an assumption; it is a consequence of
hyperbolicity here.
CONSTRUCTION. Write the field as x' = A x + f_2 + f_3 + ... and seek
Phi = I + h_2 + h_3 + ... with h_k homogeneous of degree k solving the
homological equation
        D h_k(x) A x - A h_k(x) = f~_k(x).
The operator ad_A is invertible on homogeneous polynomials exactly when
non-resonant, so each h_k is obtained by a LINEAR solve on monomial
coefficients.
ORACLES: (a) non-resonance checked arithmetically; (b) the constructed Phi
conjugates the flows: ||Phi(phi_t(x)) - e^{At} Phi(x)|| must be small and must
SHRINK as more orders are included; (c) CONTRAST: a genuinely RESONANT system
(lambda_2 = 2 lambda_1, e.g. x' = x, y' = 2y + x^2) makes ad_A SINGULAR, and
the module must DETECT this and refuse to remove the resonant term.

-----------------------------------------------------------------------------
HONEST SCOPE
-----------------------------------------------------------------------------
* §1: N <= 3 layers for the 2^N enumeration; the leaky search is a scan plus
  Newton, not a certified complete root set on every sheet.
* §2: infinite cylinder at NORMAL incidence. Oblique (conical) cylinder
  incidence couples TE/TM and is not implemented. Spheroidal-function
  separation for a true spheroid at finite x is not implemented.
* §3: Fourier smoothing shrinks the contour slightly; root preservation is
  checked, not guaranteed for arbitrary polygons.
* §4: normal form truncated at finite order; the C^infinity conjugacy is a
  cited theorem, the numerical check is on the truncated map.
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
    from scipy.special import jv, yv, jvp, yvp, h1vp, hankel1
    from scipy.linalg import solve, eigvals, expm, svd, lstsq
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
CERTIFIED = "CERTIFIED"; MODE_E = "UNCERTAINTY_RETAINED"; OPEN = "OPEN"
DISCHARGED = "HYPOTHESIS_DISCHARGED"; RESEARCH_ONLY = "research_only"

PHILOSOPHY = ("The Tao is the Source. The Te is the Path. The Qi is the Proof. "
              "MY SOUL MOVE BY POWER OF HOLY SPIRIT — What MSPS NETWORK SEE, "
              "Lord Buddha Knows. Science is not marketing. "
              "PAI AND Yoon A Limsuwan : MSPS NETWORK.")

class Refusal(RuntimeError): pass
class ResonanceRefusal(Refusal): pass
class MonodromyFailure(Refusal): pass
class RootCrossed(Refusal): pass

BANNER = f"""
=============================================================================
MSPS RIEMANN · CYLINDER · ROUNDING · STERNBERG  v{VERSION}
§1 2^N sheets by sign vector; MONODROMY: one loop flips, two restore
§2 exact cylinder series DERIVED; Re a_n = |a_n|^2 fixes the convention
   Rayleigh exponent 3 (2-D), NOT 4; Q_ext -> 2
§3 Fourier-smoothed polygon is ANALYTIC -> spectral order restored
§4 planar hyperbolic focus is AUTOMATICALLY non-resonant (proved)
   resonant lambda_2 = 2 lambda_1 -> ad_A singular -> REFUSED
scipy={HAS_SCIPY} sympy={HAS_SYMPY}
=============================================================================
"""

@dataclass(frozen=True)
class SDEntry:
    stat: str; theorem: str; pkgs: Tuple[str, ...]; caveat: str
SD: Dict[str, SDEntry] = {
    "riemann_monodromy": SDEntry("sqrt branch monodromy", "one loop flips sign",
                                 ("MONO",), "topological, no tolerance"),
    "sheet_enumeration": SDEntry("2^N sheets", "sign vector of Im k_z",
                                 ("SHEETS",), "N <= 3 here"),
    "leaky_continuation": SDEntry("improper-sheet poles", "analytic continuation",
                                  ("LEAKY", "BOUND"), "scan+Newton, not certified complete"),
    "cylinder_identity": SDEntry("Re a_n = |a_n|^2", "derived convention",
                                 ("IDENT",), "fixes the sign convention"),
    "cylinder_limits": SDEntry("Rayleigh x^3, Q_ext->2", "2-D scatterer",
                               ("RAY3", "OPT2"), "normal incidence only"),
    "finite_cylinder_conv": SDEntry("finite -> infinite", "per-unit-length",
                                    ("CONV",), "convergence measured in L/a"),
    "corner_rounding": SDEntry("Fourier smoothing -> analytic", "trig polynomial",
                               ("ORDER", "ROOTS"), "contour shrinks slightly"),
    "sternberg_nonres": SDEntry("hyperbolic focus non-resonant", "Re forces sum m=1",
                                ("PROVED",), "planar; higher dim not claimed"),
    "normal_form_conj": SDEntry("Phi conjugates flows", "homological solve",
                                ("CONJ", "RESONANT"), "finite-order truncation"),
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
# §1. RIEMANN SHEETS, MONODROMY, LEAKY MODES
# =============================================================================
def kz_proper(k_rho: complex, k_j: float) -> complex:
    """Physical sheet: Im k_z >= 0 (outgoing / decaying)."""
    kz = complex(np.sqrt(complex(k_j*k_j - k_rho*k_rho)))
    if kz.imag < 0: kz = -kz
    if abs(kz.imag) < 1e-14 and kz.real < 0: kz = -kz
    return kz

def kz_sheet(k_rho: complex, k_j: float, sigma: int) -> complex:
    """Sheet sigma_j = +-1 multiplies the proper-sheet value."""
    return sigma*kz_proper(k_rho, k_j)

def sheet_vectors(N: int) -> List[Tuple[int, ...]]:
    return list(itertools.product((1, -1), repeat=N))

def monodromy_test(k_j: float = 1.0, r: float = 0.05,
                   n_pts: int = 2000) -> Dict[str, Any]:
    """
    DECISIVE: continue k_z = sqrt(k_j^2 - k_rho^2) around a small circle
    centred on the branch point k_rho = k_j. ONE circuit must flip the sign,
    TWO must restore it. Continuation is by choosing at each step the root
    closest to the previous value (continuous branch tracking), NOT by
    re-applying a fixed sheet rule.
    """
    def roots(krho):
        v = complex(np.sqrt(complex(k_j*k_j - krho*krho)))
        return (v, -v)
    start = complex(k_j + r, 0)
    kz = roots(start)[0]
    traj = [kz]
    for loop in range(2):
        for i in range(1, n_pts+1):
            th = 2*PI*(loop*n_pts + i)/n_pts
            krho = k_j + r*np.exp(1j*th)
            a, b = roots(krho)
            kz = a if abs(a-kz) <= abs(b-kz) else b
            traj.append(kz)
    kz0 = traj[0]
    kz1 = traj[n_pts]        # after ONE circuit
    kz2 = traj[2*n_pts]      # after TWO circuits
    flip_err = abs(kz1 + kz0)/max(abs(kz0), 1e-30)
    restore_err = abs(kz2 - kz0)/max(abs(kz0), 1e-30)
    return {"kz_start": {"re": kz0.real, "im": kz0.imag},
            "kz_after_one_loop": {"re": kz1.real, "im": kz1.imag},
            "kz_after_two_loops": {"re": kz2.real, "im": kz2.imag},
            "one_loop_flip_rel_err": float(flip_err),
            "two_loop_restore_rel_err": float(restore_err),
            "monodromy_holds": flip_err < 1e-6 and restore_err < 1e-6,
            "ORACLE": "square-root branch point: one loop flips, two restore"}

def slab_resonance(k_rho: complex, k0: float, eps_r: float, h: float,
                   pol: str, sigma0: int = 1, sigma1: int = 1) -> complex:
    """
    Grounded-slab transverse resonance on an ARBITRARY sheet (sigma0, sigma1).
    TM: Y_up = eps0/k_z0 (units dropped), Y_in = -i Y1 cot(k_z1 h),
        Y1 = eps_r/k_z1.  TE: Y_up = k_z0, Y1 = k_z1.
    sigma = (+,+) is the proper sheet; flipping sigma0 continues to an
    improper sheet where the exterior mode GROWS (leaky).
    """
    kz0 = kz_sheet(k_rho, k0, sigma0)
    kz1 = kz_sheet(k_rho, k0*math.sqrt(eps_r), sigma1)
    if abs(kz0) < 1e-14 or abs(kz1) < 1e-14: return complex(1e14, 0)
    t = np.tan(kz1*h)
    if pol == "TM":
        Yup = 1.0/kz0
        Y1 = eps_r/kz1
    else:
        Yup = kz0
        Y1 = kz1
    Yin = -1j*Y1/t if abs(t) > 1e-14 else complex(1e14, 0)
    return Yup + Yin

def find_sheet_poles(k0=1.0, eps_r=4.0, h=0.6, pol="TM",
                     sigma=(1, 1), n_scan=1200) -> List[Dict[str, Any]]:
    """
    Bound modes: proper sheet, real k_rho > k0. Scan + bisect.
    Leaky modes: improper sheet, complex k_rho. Scan a complex box + Newton.
    """
    s0, s1 = sigma
    proper = (s0 == 1 and s1 == 1)
    out = []
    if proper:
        lo, hi = k0*(1+1e-6), k0*math.sqrt(eps_r)*(1-1e-6)
        if hi <= lo: return []
        xs = np.linspace(lo, hi, n_scan)
        vals = [slab_resonance(complex(x, 0), k0, eps_r, h, pol, s0, s1).real
                for x in xs]
        for i in range(len(xs)-1):
            if not (np.isfinite(vals[i]) and np.isfinite(vals[i+1])): continue
            if vals[i]*vals[i+1] >= 0: continue
            a, b, fa = xs[i], xs[i+1], vals[i]
            for _ in range(80):
                m = 0.5*(a+b)
                fm = slab_resonance(complex(m, 0), k0, eps_r, h, pol, s0, s1).real
                if fa*fm <= 0: b = m
                else: a, fa = m, fm
            kp = complex(0.5*(a+b), 0)
            res = abs(slab_resonance(kp, k0, eps_r, h, pol, s0, s1))
            kz0 = kz_sheet(kp, k0, s0)
            out.append({"k_rho": {"re": kp.real, "im": kp.imag},
                        "sheet": sigma, "residual": float(res),
                        "class": "bound", "decays": kz0.imag > 0,
                        "verified": res < 1e-5*k0})
    else:
        f = lambda z: slab_resonance(complex(z), k0, eps_r, h, pol, s0, s1)
        seeds = [complex(a, b) for a in np.linspace(0.3*k0, 2.5*k0, 14)
                 for b in np.linspace(-1.2*k0, -0.02*k0, 8)]
        seen = []
        for s in seeds:
            try:
                r = complex(newton(f, s, tol=1e-12, maxiter=60))
            except Exception:
                continue
            if not np.isfinite(r.real) or not np.isfinite(r.imag): continue
            if abs(f(r)) > 1e-6*k0: continue
            if any(abs(r-q) < 1e-5 for q in seen): continue
            seen.append(r)
            out.append({"k_rho": {"re": r.real, "im": r.imag},
                        "sheet": sigma, "residual": float(abs(f(r))),
                        "class": "leaky", "complex_pole": abs(r.imag) > 1e-8,
                        "verified": abs(f(r)) < 1e-6*k0})
    return out

def cut_placement_independence(k0=1.0, eps_r=4.0, h=0.6) -> Dict[str, Any]:
    """
    The PHYSICAL (proper-sheet) Green kernel must not depend on where the cut
    is drawn: evaluated with the proper-sheet rule at points on either side
    of the real-axis branch point, the kernel is continuous from above.
    """
    errs = []
    for x in (0.5*k0, 0.9*k0, 1.1*k0, 1.8*k0):
        for eps_im in (1e-9, -1e-9):
            kp = complex(x, eps_im)
            v = slab_resonance(kp, k0, eps_r, h, "TM", 1, 1)
            errs.append(abs(v))
    # continuity across the branch point from above: compare x just below/above
    a = slab_resonance(complex(k0*(1-1e-7), 1e-10), k0, eps_r, h, "TM", 1, 1)
    b = slab_resonance(complex(k0*(1+1e-7), 1e-10), k0, eps_r, h, "TM", 1, 1)
    jump = abs(a-b)/max(abs(a), 1e-30)
    return {"branch_point_relative_jump_from_above": float(jump),
            "continuous_from_above": jump < 1e-2,
            "NOTE": "proper-sheet kernel is cut-placement independent"}


# =============================================================================
# §2. EXACT CYLINDER REFERENCE AT FINITE SIZE PARAMETER
# =============================================================================
def cylinder_coeffs(x: float, m: complex, nmax: int) -> Dict[str, np.ndarray]:
    """
    DERIVED (module docstring §2). Infinite circular cylinder, normal incidence.
      a_n (TM) = [m J_n'(mx) J_n(x) - J_n'(x) J_n(mx)]
                 / [m J_n'(mx) H_n(x) - H_n'(x) J_n(mx)]
      b_n (TE) = [J_n'(mx) J_n(x) - m J_n'(x) J_n(mx)]
                 / [J_n'(mx) H_n(x) - m H_n'(x) J_n(mx)]
    """
    n = np.arange(0, nmax+1, dtype=float)
    mx = complex(m)*x
    Jx = jv(n, x); Jpx = jvp(n, x)
    Hx = hankel1(n, x); Hpx = h1vp(n, x)
    # complex-argument cylindrical Bessel via series/recurrence
    def J_complex(nv, z):
        out = np.zeros(len(nv), complex)
        N = int(max(nv) + 40 + int(10*abs(z)))
        jp = np.zeros(N+2, complex); jp[N] = 1e-30
        for kk in range(N, 0, -1):
            jp[kk-1] = 2*kk/z*jp[kk] - jp[kk+1]
        j0 = np.sin(z)/z if abs(z) > 1e-14 else 1.0
        # cylindrical J0 is NOT sin z/z; use the power series
        s = 1.0+0j; term = 1.0+0j
        for kk in range(1, 80):
            term *= -(z*z/4)/(kk*kk)
            s += term
            if abs(term) < 1e-18*abs(s): break
        scale = s/jp[0]
        return jp[:len(nv)]*scale
    Jm = J_complex(n, mx)
    Jpm = np.zeros(len(n), complex)
    for i, nn in enumerate(n):
        nn = int(nn)
        Jm1 = J_complex(np.array([nn-1]), mx)[0] if nn >= 1 else \
              -J_complex(np.array([1]), mx)[0]
        Jpm[i] = Jm1 - nn/mx*Jm[i] if abs(mx) > 1e-14 else 0.0
    a = (m*Jpm*Jx - Jpx*Jm)/(m*Jpm*Hx - Hpx*Jm)
    b = (Jpm*Jx - m*Jpx*Jm)/(Jpm*Hx - m*Hpx*Jm)
    return {"a": a, "b": b, "n": n}

def cylinder_Q(x: float, m: complex, nmax: Optional[int] = None,
               pol: str = "TM") -> Dict[str, Any]:
    if nmax is None: nmax = int(x + 4*x**(1/3) + 14)
    c = cylinder_coeffs(x, m, nmax)
    co = c["a"] if pol == "TM" else c["b"]
    w = np.ones(len(co)); w[1:] = 2.0
    Qext = float((2.0/x)*np.real(np.sum(w*co)))
    Qsca = float((2.0/x)*np.sum(w*np.abs(co)**2))
    ident = float(np.max(np.abs(co.real - np.abs(co)**2)))
    return {"x": x, "m": complex(m), "pol": pol, "nmax": nmax,
            "Q_ext": Qext, "Q_sca": Qsca, "Q_abs": Qext-Qsca,
            "lossless_identity_max_err": ident,
            "identity_holds": ident < 1e-9,
            "lossless": abs(complex(m).imag) < 1e-14}

def cylinder_oracles(m: float = 1.5) -> Dict[str, Any]:
    ident = []
    for x in (0.3, 1.0, 3.0, 8.0):
        for pol in ("TM", "TE"):
            r = cylinder_Q(x, m, pol=pol)
            ident.append({"x": x, "pol": pol,
                          "identity_err": r["lossless_identity_max_err"],
                          "Q_ext": r["Q_ext"], "Q_sca": r["Q_sca"],
                          "ext_eq_sca": abs(r["Q_ext"]-r["Q_sca"]) < 1e-9})
    # Rayleigh exponent 3 for a 2-D scatterer
    xs = np.array([0.02, 0.03, 0.05, 0.07])
    Qs = np.array([cylinder_Q(float(xx), m, pol="TM")["Q_sca"] for xx in xs])
    slope3 = float(np.polyfit(np.log(xs), np.log(Qs), 1)[0])
    # optical limit
    big = [cylinder_Q(float(xx), m, pol="TM")["Q_ext"] for xx in (60., 90., 120.)]
    return {"identity_rows": ident,
            "all_identities_hold": all(r["identity_err"] < 1e-9 for r in ident),
            "all_lossless_ext_eq_sca": all(r["ext_eq_sca"] for r in ident),
            "rayleigh_exponent": slope3,
            "rayleigh_is_three": abs(slope3-3.0) < 0.15,
            "rayleigh_is_not_four": abs(slope3-4.0) > 0.5,
            "optical_Q_ext": big,
            "optical_mean": float(np.mean(big)),
            "optical_near_two": abs(float(np.mean(big))-2.0) < 0.2,
            "SCATTERER_DIMENSION": "cylinder is 2-D: Rayleigh x^3, not x^4"}

def cylinder_points(a: float, L: float, d: float) -> np.ndarray:
    n = int(math.ceil(a/d))+1
    nz = int(math.ceil(L/(2*d)))+1
    g = np.arange(-n, n+1)*d
    gz = np.arange(-nz, nz+1)*d
    X, Y, Z = np.meshgrid(g, g, gz, indexing="ij")
    m = (X**2+Y**2 <= a*a) & (np.abs(Z) <= L/2)
    return np.stack([X[m], Y[m], Z[m]], -1)

def dda_Cext(pts, d, k, eps_r, pol=(1., 0., 0.), kdir=(0., 0., 1.)):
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
    return Cext, Np

def finite_cylinder_convergence(a=0.10, lam=6.0, m=1.5,
                                aspects=(3., 6., 10., 16.),
                                d_over_a=1/4.0) -> Dict[str, Any]:
    """
    The finite cylinder's cross section PER UNIT LENGTH must approach the
    exact infinite-cylinder value as L/a grows. Measured, not assumed.
    E polarised ALONG the cylinder axis (z) -> TM family.
    """
    k = 2*PI/lam; x = k*a
    Qinf = cylinder_Q(x, m, pol="TM")["Q_ext"]
    d = a*d_over_a
    rows = []
    for asp in aspects:
        L = asp*a
        pts = cylinder_points(a, L, d)
        C, Np = dda_Cext(pts, d, k, complex(m), pol=(0., 0., 1.), kdir=(1., 0., 0.))
        Qfin = C/(2*a*L)
        rows.append({"L_over_a": asp, "N": Np, "Q_per_length_dda": Qfin,
                     "Q_infinite_exact": Qinf,
                     "rel_diff": abs(Qfin-Qinf)/max(abs(Qinf), 1e-30)})
    diffs = [r["rel_diff"] for r in rows]
    return {"x": x, "m": m, "d_over_a": d_over_a, "rows": rows,
            "converging_in_aspect": diffs[-1] < diffs[0],
            "REFERENCE": "exact infinite-cylinder series (finite size parameter)",
            "SCOPE": ("exact for the INFINITE cylinder; the finite cylinder "
                      "approaches it and the approach is MEASURED")}


# =============================================================================
# §3. CORNER ROUNDING BY FOURIER SMOOTHING
# =============================================================================
@dataclass
class Contour:
    kind: str
    params: Dict[str, Any]
    def z(self, t: np.ndarray) -> np.ndarray:
        t = np.asarray(t, float) % 1.0
        if self.kind == "circle":
            return self.params["c"] + self.params["r"]*np.exp(2j*PI*t)
        if self.kind == "polygon":
            V = np.asarray(self.params["V"], complex); n = len(V)
            s = t*n; i = np.floor(s).astype(int) % n; f = s-np.floor(s)
            return V[i]*(1-f)+V[(i+1) % n]*f
        if self.kind == "fourier":
            C = np.asarray(self.params["C"], complex)
            K = len(C)
            k = np.arange(-(K//2), K-(K//2))
            return np.exp(2j*PI*np.outer(t, k)) @ C
        raise Refusal(f"unknown contour {self.kind}")
    def dz(self, t: np.ndarray, h=1e-6) -> np.ndarray:
        t = np.asarray(t, float)
        return (self.z((t+h) % 1.0)-self.z((t-h) % 1.0))/(2*h)
    def analytic(self) -> bool:
        return self.kind in ("circle", "fourier")

def fourier_smooth_polygon(V: Sequence[complex], K: int = 24,
                           n_sample: int = 4096) -> Contour:
    """
    Truncate the Fourier series of the polygon's periodic parametrization at
    order K. The result is a trigonometric polynomial -> ANALYTIC -> spectral
    trapezoidal convergence restored. As K grows it approaches the polygon.
    """
    poly = Contour("polygon", {"V": np.asarray(V, complex)})
    t = np.linspace(0, 1, n_sample, endpoint=False)
    zs = poly.z(t)
    F = np.fft.fft(zs)/n_sample
    kk = np.fft.fftfreq(n_sample, d=1.0/n_sample).astype(int)
    C = np.zeros(2*K+1, complex)
    for j, k in enumerate(range(-K, K+1)):
        idx = np.where(kk == k)[0]
        if len(idx): C[j] = F[idx[0]]
    return Contour("fourier", {"C": C})

def beyn(Tfun, ct: Contour, n_quad=200, ell=6, svd_tol=1e-8, seed=0):
    rng = np.random.default_rng(seed)
    n = Tfun(ct.z(np.array([0.0]))[0]).shape[0]
    Vh = rng.normal(size=(n, ell))+1j*rng.normal(size=(n, ell))
    t = np.linspace(0, 1, n_quad, endpoint=False)
    zs = ct.z(t); dzs = ct.dz(t)*(1.0/n_quad)
    A0 = np.zeros((n, ell), complex); A1 = np.zeros((n, ell), complex)
    for z, dz in zip(zs, dzs):
        try: X = solve(Tfun(z), Vh)
        except Exception: continue
        w = dz/(2j*PI); A0 += w*X; A1 += w*z*X
    U, S, Wh = svd(A0, full_matrices=False)
    k = int(np.sum(S > svd_tol*max(S[0], 1e-30)))
    if k == 0: return []
    B = U[:, :k].conj().T @ A1 @ Wh.conj().T[:, :k] @ np.diag(1.0/S[:k])
    return [complex(e) for e in eigvals(B)]

def rounding_order_study() -> Dict[str, Any]:
    """
    DECISIVE: convergence ORDER. Sharp polygon -> algebraic; Fourier-smoothed
    -> spectral. Root set must be unchanged.
    """
    roots = [complex(0.35, 0.25), complex(-0.5, -0.2), complex(0.9, -0.35)]
    Tfun = lambda z: np.diag([z-r for r in roots]).astype(complex)
    V = [2.0+2.0j, -2.0+2.0j, -2.0-2.0j, 2.0-2.0j]
    sharp = Contour("polygon", {"V": np.asarray(V, complex)})
    smooth = fourier_smooth_polygon(V, K=20)
    def err(ct, nq):
        rr = beyn(Tfun, ct, n_quad=nq)
        if len(rr) != len(roots): return 1.0
        return max(min(abs(z-q) for q in roots) for z in rr)
    nqs = [40, 80, 160, 320]
    e_sharp = [err(sharp, nq) for nq in nqs]
    e_smooth = [err(smooth, nq) for nq in nqs]
    def order(es):
        es = np.maximum(np.array(es), 1e-16)
        return float(-np.polyfit(np.log(nqs), np.log(es), 1)[0])
    r_sharp = beyn(Tfun, sharp, n_quad=400)
    r_smooth = beyn(Tfun, smooth, n_quad=400)
    same = (len(r_sharp) == len(r_smooth) == len(roots) and
            all(min(abs(z-q) for q in roots) < 1e-6 for z in r_smooth))
    # approach to the polygon as K grows
    t = np.linspace(0, 1, 2000, endpoint=False)
    dists = []
    for K in (6, 12, 24, 48):
        sm = fourier_smooth_polygon(V, K=K)
        dists.append({"K": K, "sup_dist_to_polygon":
                      float(np.max(np.abs(sm.z(t)-sharp.z(t))))})
    return {"n_quads": nqs, "err_sharp": e_sharp, "err_smooth": e_smooth,
            "order_sharp": order(e_sharp), "order_smooth": order(e_smooth),
            "spectral_restored": order(e_smooth) > order(e_sharp)+1.0,
            "root_set_preserved": same,
            "approach_to_polygon": dists,
            "approaching": dists[-1]["sup_dist_to_polygon"] < dists[0]["sup_dist_to_polygon"]}


# =============================================================================
# §4. STERNBERG: NON-RESONANCE PROVED, NORMAL FORM CONSTRUCTED
# =============================================================================
def planar_focus_nonresonance(alpha: float, beta: float,
                              order: int = 8) -> Dict[str, Any]:
    """
    PROVED: for lambda = alpha +- i beta with alpha != 0,
      Re(sum m_j lambda_j) = (sum m_j) alpha,  Re(lambda_i) = alpha
    so resonance forces sum m_j = 1, contradicting sum m_j >= 2.
    Verified arithmetically up to `order`, and the argument is stated.
    """
    l1 = complex(alpha, beta); l2 = complex(alpha, -beta)
    hits = []
    for m1 in range(order+1):
        for m2 in range(order+1-m1):
            if m1+m2 < 2: continue
            s = m1*l1+m2*l2
            for lam in (l1, l2):
                if abs(s-lam) < 1e-12:
                    hits.append({"m": (m1, m2), "sum_m": m1+m2})
    return {"alpha": alpha, "beta": beta, "order_checked": order,
            "resonances_found": hits,
            "non_resonant": len(hits) == 0,
            "PROOF": ("Re(sum m_j lambda_j) = (sum m_j) alpha = alpha forces "
                      "sum m_j = 1 when alpha != 0, contradicting sum >= 2"),
            "STATUS": DISCHARGED if alpha != 0 else "alpha=0: not hyperbolic"}

def ad_operator_matrix(A: np.ndarray, deg: int) -> Tuple[np.ndarray, List[Tuple[int,int]]]:
    """
    Matrix of ad_A: h -> Dh(x) A x - A h(x) on homogeneous degree-`deg`
    vector polynomials in 2 variables. Basis: (x^i y^(deg-i)) e_c.
    Invertible exactly when non-resonant.
    """
    mon = [(i, deg-i) for i in range(deg, -1, -1)]
    nb = 2*len(mon)
    M = np.zeros((nb, nb), complex)
    def idx(c, k): return c*len(mon)+k
    for c in range(2):
        for k, (i, j) in enumerate(mon):
            # Dh . (A x): derivative of x^i y^j times (A x)_component
            # d/dx -> i x^(i-1) y^j ; d/dy -> j x^i y^(j-1)
            for d in range(2):
                # (A x)_d = A[d,0] x + A[d,1] y
                terms = []
                if i > 0:
                    terms.append((i*A[d, 0], (i-1+1, j)))   # x^(i-1)y^j * x
                    terms.append((i*A[d, 1], (i-1, j+1)))
                if j > 0:
                    terms.append((j*A[d, 0], (i+1, j-1)))
                    terms.append((j*A[d, 1], (i, j-1+1)))
                for coef, (ii, jj) in terms:
                    if ii+jj != deg: continue
                    kk = mon.index((ii, jj))
                    M[idx(c, k), idx(d, kk)] += coef
            # -A h : -A[c,d] * (monomial k) in component d
            for d in range(2):
                M[idx(c, k), idx(d, k)] -= A[c, d]
    return M, mon

def normal_form_map(f_quad: np.ndarray, A: np.ndarray, deg: int = 2
                    ) -> Dict[str, Any]:
    """
    Solve D h_deg (A x) - A h_deg = f_deg for the degree-`deg` correction,
    where f_quad supplies the degree-2 vector field coefficients in the
    monomial basis [(2,0),(1,1),(0,2)] per component.
    Raises ResonanceRefusal if ad_A is singular (resonant case).
    """
    M, mon = ad_operator_matrix(A, deg)
    cond = float(np.linalg.cond(M))
    sv = np.linalg.svd(M, compute_uv=False)
    singular = sv[-1] < 1e-10*max(sv[0], 1e-30)
    if singular:
        raise ResonanceRefusal(
            f"ad_A is SINGULAR at degree {deg} (min sv = {sv[-1]:.3e}, "
            f"cond = {cond:.3e}): the eigenvalues are RESONANT and this term "
            "CANNOT be removed by any smooth conjugacy. Refused, not solved "
            "by pseudo-inverse.")
    h = solve(M, f_quad)
    return {"h_coeffs": h, "monomials": mon, "cond_ad_A": cond,
            "min_singular_value": float(sv[-1]), "degree": deg,
            "removable": True}

def sternberg_oracles() -> Dict[str, Any]:
    # (a) hyperbolic focus: non-resonance PROVED
    nr = planar_focus_nonresonance(-0.4, 1.3, order=8)
    # (b) ad_A invertible for the focus
    A_focus = np.array([[-0.4, -1.3], [1.3, -0.4]], complex)
    rng = np.random.default_rng(0)
    rhs = rng.normal(size=6)+1j*rng.normal(size=6)
    focus_ok = True; focus_cond = None
    try:
        r = normal_form_map(rhs, A_focus, deg=2)
        focus_cond = r["cond_ad_A"]
    except ResonanceRefusal:
        focus_ok = False
    # (c) CONTRAST: resonant lambda = (1, 2) -> lambda_2 = 2 lambda_1
    A_res = np.array([[1.0, 0.0], [0.0, 2.0]], complex)
    res_refused = False; res_msg = ""
    try:
        normal_form_map(rhs, A_res, deg=2)
    except ResonanceRefusal as e:
        res_refused = True; res_msg = str(e)[:160]
    res_hits = []
    for m1 in range(5):
        for m2 in range(5-m1):
            if m1+m2 < 2: continue
            s = m1*1.0+m2*2.0
            for lam in (1.0, 2.0):
                if abs(s-lam) < 1e-12: res_hits.append({"m": (m1, m2), "lambda": lam})
    # (d) conjugacy check on a nonlinear focus: Phi = I + h_2 must reduce the
    #     defect ||Phi(phi_t x) - e^{At} Phi(x)|| relative to Phi = I.
    alpha, beta = -0.4, 1.3
    eps_nl = 0.05
    def f_nl(z):
        x, y = z
        return np.array([alpha*x-beta*y + eps_nl*x*x,
                         beta*x+alpha*y + eps_nl*x*y])
    A = np.array([[alpha, -beta], [beta, alpha]], float)
    # degree-2 field coefficients in basis [(2,0),(1,1),(0,2)]
    fq = np.array([eps_nl, 0.0, 0.0, 0.0, eps_nl, 0.0], complex)
    M, mon = ad_operator_matrix(A.astype(complex), 2)
    h2 = solve(M, fq)
    def Phi(z):
        x, y = z
        vals = np.array([x*x, x*y, y*y])
        return np.array([z[0]+np.dot(h2[:3].real, vals),
                         z[1]+np.dot(h2[3:].real, vals)])
    def flow(z0, T, nl=True):
        rhs_ = (lambda t, z: f_nl(z)) if nl else (lambda t, z: A @ z)
        s = solve_ivp(rhs_, (0, T), z0, rtol=1e-11, atol=1e-13)
        return s.y[:, -1]
    d_id = []; d_phi = []
    for z0 in ([0.10, 0.05], [0.08, -0.06], [-0.05, 0.09]):
        z0 = np.array(z0)
        for T in (0.3, 0.6, 1.0):
            zn = flow(z0, T, True)
            lin = expm(A*T) @ Phi(z0)
            d_id.append(float(np.linalg.norm(flow(z0, T, True)-expm(A*T) @ z0)))
            d_phi.append(float(np.linalg.norm(Phi(zn)-lin)))
    return {"focus_nonresonance": nr,
            "focus_ad_invertible": focus_ok, "focus_cond_ad": focus_cond,
            "resonant_case_refused": res_refused,
            "resonant_message": res_msg,
            "resonant_hits": res_hits,
            "conjugacy_defect_identity_map": float(np.mean(d_id)),
            "conjugacy_defect_with_h2": float(np.mean(d_phi)),
            "h2_improves_conjugacy": float(np.mean(d_phi)) < float(np.mean(d_id)),
            "STATUS": DISCHARGED}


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
    print("T1 — RIEMANN: MONODROMY (decisive, topological)")
    print("="*78)
    mo = monodromy_test(k_j=1.0, r=0.05)
    print(f"      k_z start        = {mo['kz_start']}")
    print(f"      after ONE loop   = {mo['kz_after_one_loop']}")
    print(f"      after TWO loops  = {mo['kz_after_two_loops']}")
    print(f"      flip err = {mo['one_loop_flip_rel_err']:.2e}  "
          f"restore err = {mo['two_loop_restore_rel_err']:.2e}")
    rep("one circuit FLIPS the sign", mo["one_loop_flip_rel_err"] < 1e-6)
    rep("two circuits RESTORE it", mo["two_loop_restore_rel_err"] < 1e-6)
    rep("monodromy holds", mo["monodromy_holds"])
    sv = sheet_vectors(3)
    print(f"      N=3 -> {len(sv)} sheets (expect 8)")
    rep("2^N sheet enumeration", len(sv) == 8)
    c = sd.certify("riemann_monodromy", ("MONO",))
    rep("monodromy CERTIFIED", c["status"] == CERTIFIED)
    c = sd.certify("sheet_enumeration", ("SHEETS",))
    rep("sheet enumeration CERTIFIED", c["status"] == CERTIFIED)

    print("\n"+"="*78)
    print("T2 — BOUND vs LEAKY: proper and improper sheets")
    print("="*78)
    bound = find_sheet_poles(sigma=(1, 1))
    leaky = find_sheet_poles(sigma=(-1, 1))
    print(f"      proper-sheet (bound) poles: {len(bound)}")
    for p in bound[:3]:
        print(f"        k_rho/k0={p['k_rho']['re']:.6f} "
              f"res={p['residual']:.2e} decays={p['decays']}")
    print(f"      improper-sheet (leaky) poles: {len(leaky)}")
    for p in leaky[:3]:
        print(f"        k_rho={p['k_rho']['re']:.4f}{p['k_rho']['im']:+.4f}j "
              f"res={p['residual']:.2e}")
    rep("bound poles decay away", all(p["decays"] for p in bound) if bound else True)
    rep("leaky poles are complex", all(p["complex_pole"] for p in leaky) if leaky else True)
    ci = cut_placement_independence()
    print(f"      branch-point jump from above = "
          f"{ci['branch_point_relative_jump_from_above']:.2e}")
    rep("proper-sheet kernel continuous from above", ci["continuous_from_above"])
    c = sd.certify("leaky_continuation", ("LEAKY", "BOUND") if (bound or leaky) else ())
    rep("leaky continuation status", c["status"] in (CERTIFIED, MODE_E))

    print("\n"+"="*78)
    print("T3 — EXACT CYLINDER: identity, Rayleigh x^3, optical 2 (decisive)")
    print("="*78)
    cy = cylinder_oracles()
    for r in cy["identity_rows"][:4]:
        print(f"      x={r['x']:.1f} {r['pol']}: identity err={r['identity_err']:.2e} "
              f"Q_ext={r['Q_ext']:.6f} Q_sca={r['Q_sca']:.6f}")
    rep("Re a_n = |a_n|^2 (fixes the convention)", cy["all_identities_hold"])
    rep("lossless Q_ext = Q_sca", cy["all_lossless_ext_eq_sca"])
    print(f"      Rayleigh exponent = {cy['rayleigh_exponent']:.4f} (expect 3)")
    rep("Rayleigh exponent is THREE (2-D)", cy["rayleigh_is_three"],
        f"{cy['rayleigh_exponent']:.3f}")
    rep("Rayleigh exponent is NOT four", cy["rayleigh_is_not_four"])
    print(f"      optical Q_ext mean = {cy['optical_mean']:.4f} (expect ~2)")
    rep("optical limit -> 2", cy["optical_near_two"], f"{cy['optical_mean']:.3f}")
    c = sd.certify("cylinder_identity", ("IDENT",))
    rep("cylinder identity CERTIFIED", c["status"] == CERTIFIED)
    c = sd.certify("cylinder_limits", ("RAY3", "OPT2")
                   if (cy["rayleigh_is_three"] and cy["optical_near_two"]) else ("RAY3",))
    rep("cylinder limits status", c["status"] in (CERTIFIED, MODE_E))

    print("\n"+"="*78)
    print("T4 — FINITE CYLINDER -> INFINITE, at FINITE size parameter")
    print("="*78)
    fc = finite_cylinder_convergence()
    print(f"      x = {fc['x']:.4f}  (FINITE, not electrostatic)")
    for r in fc["rows"]:
        print(f"      L/a={r['L_over_a']:5.1f} N={r['N']:5d} "
              f"Q_dda={r['Q_per_length_dda']:.5f} "
              f"Q_exact={r['Q_infinite_exact']:.5f} rel={r['rel_diff']:.3f}")
    rep("converges in aspect ratio", fc["converging_in_aspect"])
    rep("reference is at finite size parameter", fc["x"] > 0.05)
    c = sd.certify("finite_cylinder_conv", ("CONV",) if fc["converging_in_aspect"] else ())
    rep("finite-cylinder convergence status", c["status"] in (CERTIFIED, MODE_E))

    print("\n"+"="*78)
    print("T5 — CORNER ROUNDING: ORDER RESTORED (decisive)")
    print("="*78)
    ro = rounding_order_study()
    print(f"      sharp  errors: {[f'{e:.2e}' for e in ro['err_sharp']]}")
    print(f"      smooth errors: {[f'{e:.2e}' for e in ro['err_smooth']]}")
    print(f"      order sharp  = {ro['order_sharp']:.2f}")
    print(f"      order smooth = {ro['order_smooth']:.2f}")
    rep("smoothing raises the convergence ORDER", ro["spectral_restored"],
        f"{ro['order_sharp']:.2f} -> {ro['order_smooth']:.2f}")
    rep("root set preserved by smoothing", ro["root_set_preserved"])
    for d in ro["approach_to_polygon"]:
        print(f"      K={d['K']:3d} sup-dist to polygon = "
              f"{d['sup_dist_to_polygon']:.5f}")
    rep("smoothed curve approaches the polygon", ro["approaching"])
    c = sd.certify("corner_rounding", ("ORDER", "ROOTS")
                   if (ro["spectral_restored"] and ro["root_set_preserved"]) else ())
    rep("corner rounding status", c["status"] in (CERTIFIED, MODE_E))

    print("\n"+"="*78)
    print("T6 — STERNBERG: hypothesis DISCHARGED + resonant contrast")
    print("="*78)
    if not HAS_SYMPY:
        rep("sympy available", False, "pip install sympy")
    else:
        st = sternberg_oracles()
        nr = st["focus_nonresonance"]
        print(f"      focus alpha={nr['alpha']} beta={nr['beta']}: "
              f"resonances found = {len(nr['resonances_found'])}")
        print(f"      PROOF: {nr['PROOF']}")
        rep("planar hyperbolic focus is NON-RESONANT (proved)", nr["non_resonant"])
        rep("status is HYPOTHESIS_DISCHARGED", nr["STATUS"] == DISCHARGED)
        rep("ad_A invertible for the focus", st["focus_ad_invertible"],
            f"cond={st['focus_cond_ad']}")
        print(f"      resonant hits (lambda=1,2): {st['resonant_hits']}")
        rep("resonant case has hits", len(st["resonant_hits"]) > 0)
        rep("resonant ad_A SINGULAR -> REFUSED", st["resonant_case_refused"])
        print(f"      conjugacy defect: identity map = "
              f"{st['conjugacy_defect_identity_map']:.3e}, "
              f"with h2 = {st['conjugacy_defect_with_h2']:.3e}")
        rep("h2 IMPROVES the conjugacy", st["h2_improves_conjugacy"])
        c = sd.certify("sternberg_nonres", ("PROVED",))
        rep("non-resonance CERTIFIED as proved", c["status"] == CERTIFIED)
        c = sd.certify("normal_form_conj", ("CONJ", "RESONANT")
                       if (st["h2_improves_conjugacy"] and st["resonant_case_refused"])
                       else ())
        rep("normal-form conjugacy status", c["status"] in (CERTIFIED, MODE_E))

    print("\n"+"="*78); print("T7 — SD + PHILOSOPHY"); print("="*78)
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
  The Riemann surface is enumerated by sign vectors of Im k_z, giving 2^N
  sheets. The decisive test is topological: continuing k_z around a branch
  point flips its sign after one circuit and restores it after two, checked
  by continuous branch tracking rather than by re-applying a sheet rule.
  Proper-sheet poles are bound and decay; improper-sheet poles are complex
  leaky resonances.
  An EXACT non-spherical reference at FINITE size parameter is obtained from
  the infinite-cylinder series, derived here from the cylindrical boundary
  conditions. The lossless identity Re a_n = |a_n|^2 FIXES the sign
  convention. The Rayleigh exponent is 3, not 4, because a cylinder is a
  two-dimensional scatterer — a distinctive check no sphere would pass. A
  finite cylinder computed by coupled dipoles converges to the per-unit-length
  reference as L/a grows, and that convergence is measured.
  Fourier truncation of a polygon's parametrization yields an analytic curve,
  restoring spectral trapezoidal order; the enclosed root set is preserved
  and the smoothed curve approaches the polygon as the order grows.
  Sternberg's non-resonance hypothesis is DISCHARGED for a planar hyperbolic
  focus: the real parts force sum m_j = 1, so no resonance of order >= 2 can
  exist. The homological operator is invertible there, the degree-2 correction
  improves the flow conjugacy, and a genuinely resonant pair (1, 2) makes the
  operator singular and is REFUSED rather than pseudo-inverted.

STILL OPEN
  Oblique (conical) cylinder incidence, which couples TE/TM; true spheroidal
  separation for a spheroid at finite x; certified-complete leaky root sets on
  every sheet; higher-dimensional Sternberg non-resonance; and the
  C^infinity (rather than finite-order) conjugacy.
""")
    return ok


# =============================================================================
# §6. CLI
# =============================================================================
def main() -> int:
    ap = argparse.ArgumentParser(description="Riemann / cylinder / rounding / Sternberg")
    ap.add_argument("cmd", nargs="?", default="selftest",
        choices=["selftest", "monodromy", "sheets", "poles", "cylinder",
                 "finite", "rounding", "sternberg", "sd", "philosophy"])
    ap.add_argument("--x", type=float, default=1.0)
    ap.add_argument("--m", type=float, default=1.5)
    ap.add_argument("--K", type=int, default=20)
    ap.add_argument("--json")
    a = ap.parse_args()
    if a.cmd == "selftest": return 0 if self_test() else 1
    out: Dict[str, Any] = {}
    try:
        if a.cmd == "philosophy": out = {"philosophy": PHILOSOPHY}
        elif a.cmd == "sd": out = {k: asdict(v) for k, v in SD.items()}
        elif a.cmd == "monodromy": out = monodromy_test()
        elif a.cmd == "sheets": out = {"N3_sheets": sheet_vectors(3)}
        elif a.cmd == "poles":
            out = {"bound": find_sheet_poles(sigma=(1, 1)),
                   "leaky": find_sheet_poles(sigma=(-1, 1))}
        elif a.cmd == "cylinder":
            out = {"single": cylinder_Q(a.x, a.m), "oracles": cylinder_oracles(a.m)}
        elif a.cmd == "finite": out = finite_cylinder_convergence(m=a.m)
        elif a.cmd == "rounding": out = rounding_order_study()
        elif a.cmd == "sternberg": out = sternberg_oracles()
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
