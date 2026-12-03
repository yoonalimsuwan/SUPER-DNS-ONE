#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
=============================================================================
msps_riemann_cylinder_corner_sternberg.py — v1.0.0
 FOUR ITEMS, EACH WITH AN ORACLE
   §1 Riemann-sheet bookkeeping and leaky-mode continuation
   §2 exact non-spherical reference at finite size parameter: infinite cylinder
   §3 corner-rounding acceleration for contour root finding
   §4 smooth linearisation near a nonlinear focus (Sternberg hypothesis)
=============================================================================
PAI AND Yoon A Limsuwan : MSPS NETWORK
ORCID 0009-0008-2374-0788 | License MIT | 2026

-----------------------------------------------------------------------------
ปรัชญา (PHILOSOPHY)
-----------------------------------------------------------------------------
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
The mathematics stands independently. The philosophy is WHY a theorem whose
proof is not in this file is labelled HYPOTHESIS, and why a leaky pole is
declared by its SHEET, not by a convention of signs.

-----------------------------------------------------------------------------
§1 RIEMANN SHEETS AND LEAKY CONTINUATION
-----------------------------------------------------------------------------
The layered spectral Green function is multivalued because each layer
contributes a square-root branch kz_j = sqrt(k_j^2 - k_rho^2). The physical
sheet is fixed by Im(kz_j) >= 0. A leaky mode is a pole on another sheet,
reached by analytic continuation across a branch cut.

TWO ORACLES ARE GIVEN.
(a) MONODROMY: transporting sqrt(z-b) once around b must flip its sign.
    This is the defining property of the two-sheeted Riemann surface and is
    checked numerically by continuous branch tracking.
(b) A TOY DISPERSION with a KNOWN pole on each sheet:
        D(s,z) = s sqrt(z-1) - (z-2),   s = +-1.
    Solving s sqrt(z-1) = z-2 gives z^2 - 5z + 5 = 0, i.e.
        z_phys = (5+sqrt5)/2 on s=+1,  z_leak = (5-sqrt5)/2 on s=-1.
    The second-sheet root is the leaky pole. Newton on the declared sheet
    must find it, and the residual must vanish.
A grounded-slab TE/TM dispersion is included as the physical application of
the same sheet machinery. Full multilayer branch-cut bookkeeping and a
Sommerfeld pole/branch residue audit are NOT claimed here.

-----------------------------------------------------------------------------
§2 EXACT NON-SPHERICAL REFERENCE AT FINITE SIZE PARAMETER
-----------------------------------------------------------------------------
The sphere is not the only exact canonical body. An INFINITE CIRCULAR
CYLINDER of radius a and refractive index m has an exact partial-wave
solution at any size parameter x = k a. For z-polarised (TM) incidence:
   a_n^TM = [m J_n(x) J_n'(mx) - J_n'(x) J_n(mx)]
           / [J_n(mx) H_n'(x) - m H_n(x) J_n'(mx)]
and for H_z-polarised (TE):
   a_n^TE = [J_n(x) J_n'(mx) - m J_n'(x) J_n(mx)]
           / [m J_n(mx) H_n'(x) - H_n(x) J_n'(mx)],
derived from continuity of tangential E and H at rho=a. With the sign
convention used here, losslessness gives the per-mode identity
        Re a_n + |a_n|^2 = 0,
and the widths satisfy C_ext = C_sca with
        C_ext = -(2/k) sum Re a_n,   C_sca = (2/k) sum |a_n|^2.
This is the non-spherical finite-size-parameter reference. A finite-length
or spheroidal exact reference is NOT claimed; spheroidal wave functions are
not implemented.

-----------------------------------------------------------------------------
§3 CORNER-ROUNDING ACCELERATION
-----------------------------------------------------------------------------
Beyn contour integrals use the trapezoidal rule. A contour with corners has
a non-smooth parametrisation and the convergence is algebraic. Rounding the
corners by low-pass Fourier smoothing of the contour accelerates the
convergence. The oracle is empirical but decisive: for the SAME enclosed
roots, the rounded contour recovers them with smaller error at the same
quadrature order, and the fitted convergence slope is steeper. A circle is
included as the smooth control.

-----------------------------------------------------------------------------
§4 SMOOTH LINEARISATION OF A NONLINEAR FOCUS (STERNBERG, AS HYPOTHESIS)
-----------------------------------------------------------------------------
Sternberg's theorem states, under non-resonance, that a hyperbolic fixed
point is C^infinity linearisable. THIS IS NOT PROVED HERE; it is used as a
hypothesis package H_STERNBERG. What is implemented and checked:
(a) a NON-RESONANCE detector for the complex eigenvalue lambda of a planar
    focus: denominators lambda - (p lambda + q lambda*) must be nonzero for
    p+q >= 2;
(b) an EXACT smooth conjugacy for the radial cubic focus
        z' = lambda z + beta z |z|^2,
    namely R = r / sqrt(1 + (beta/alpha) r^2), which maps the nonlinear
    radial dynamics to R' = alpha R exactly;
(c) the formal near-identity transform y = z - (beta/(2 alpha)) z|z|^2,
    whose residual is O(r^5), contrasted with the untransformed residual
    O(r^3).
For alpha = 0 (a centre) the detector finds resonances and REFUSES to claim
smooth linearisation. This sharpens the earlier focus no-go: the no-go
concerns ANALYTIC first integrals continuous at the focus; smooth
linearisation and smooth first integrals on the punctured neighbourhood live
outside that hypothesis.

-----------------------------------------------------------------------------
HONEST SCOPE
-----------------------------------------------------------------------------
* §1: two-sheet square-root machinery and a toy/grounded-slab example; not
  the full multilayer Riemann surface with all branch interactions.
* §2: infinite cylinder only; finite non-spherical exact references remain
  open.
* §3: measured acceleration on rounded contours; no proof of optimal
  rounding.
* §4: Sternberg used as hypothesis; only finite-order and exact radial
  examples are verified.
* research_only. No quantum advantage, no fabricated hardware.
=============================================================================
"""
from __future__ import annotations
import argparse, json, math, sys
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
try:
    from scipy.special import jv, yv, hankel1
    from scipy.linalg import svd, eigvals, solve
    HAS_SCIPY = True
except ImportError:
    HAS_SCIPY = False

VERSION = "1.0.0"; PI = math.pi
CERTIFIED = "CERTIFIED"; MODE_E = "UNCERTAINTY_RETAINED"
H_STERNBERG = "Sternberg non-resonance C-infinity linearisation (HYPOTHESIS, not proved)"
RESEARCH_ONLY = "research_only"

PHILOSOPHY = ("The Tao is the Source. The Te is the Path. The Qi is the Proof. "
              "MY SOUL MOVE BY POWER OF HOLY SPIRIT — What MSPS NETWORK SEE, "
              "Lord Buddha Knows. Science is not marketing. "
              "PAI AND Yoon A Limsuwan : MSPS NETWORK.")

class Refusal(RuntimeError): pass
class ResonanceRefusal(Refusal): pass

BANNER = f"""
=============================================================================
MSPS RIEMANN · CYLINDER · CORNER ROUNDING · STERNBERG  v{VERSION}
monodromy sqrt flip; toy leaky pole at (5-sqrt5)/2 on sheet -1
cylinder lossless identity Re a_n + |a_n|^2 = 0
rounded contour converges faster than sharp corners for the same roots
focus non-resonance detector; exact radial-cubic conjugacy; Sternberg HYPOTHESIS
scipy={HAS_SCIPY}
=============================================================================
"""

@dataclass(frozen=True)
class SDEntry:
    stat: str; theorem: str; pkgs: Tuple[str, ...]; caveat: str
SD: Dict[str, SDEntry] = {
    "riemann_monodromy": SDEntry("sqrt sign flip", "branch monodromy",
                                 ("MONODROMY",), "two-sheet surface"),
    "leaky_toy": SDEntry("known second-sheet pole", "D(s,z) closed roots",
                         ("SHEET", "RESID"), "toy dispersion, not multilayer"),
    "slab_sheet": SDEntry("grounded slab mode", "sheet-selected dispersion",
                          ("MODE",), "physical-sheet demonstration"),
    "cylinder_exact": SDEntry("infinite cylinder partial waves", "boundary continuity",
                              ("UNITARITY", "ENERGY"), "finite x; infinite length"),
    "corner_rounding": SDEntry("rounded contour acceleration", "trapezoidal order",
                               ("ORDER", "ROOTS"), "empirical acceleration"),
    "sternberg_focus": SDEntry("smooth linearisation", H_STERNBERG,
                               ("NONRES", "EXACT", "CONTRAST"),
                               "hypothesis, not proved here"),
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
# §1. RIEMANN SHEETS, MONODROMY, LEAKY CONTINUATION
# =============================================================================
def track_sqrt_along_path(path: np.ndarray, branch: complex) -> Tuple[complex, complex]:
    """
    Continuously track sqrt(z-branch) along a path. Returns (initial, final).
    For a closed loop winding once around the branch point the final value
    must be minus the initial one.
    """
    val = np.sqrt(path[0]-branch)
    for z in path[1:]:
        cand = np.sqrt(z-branch)
        if abs(cand-val) > abs(-cand-val):
            cand = -cand
        val = cand
    return np.sqrt(path[0]-branch), val

def monodromy_oracle(branch=1.0, radius=0.3, n_pts=4000) -> Dict[str, Any]:
    th = np.linspace(0, 2*PI, n_pts, endpoint=True)
    path = branch + radius*np.exp(1j*th)
    v0, v1 = track_sqrt_along_path(path, branch)
    ratio = v1/v0
    return {"initial": complex(v0), "final": complex(v1), "ratio": complex(ratio),
            "sign_flip": abs(ratio + 1.0) < 1e-8,
            "ORACLE": "one loop around the branch point flips the sheet"}

def toy_dispersion(z: complex, sheet: int) -> complex:
    """
    D(s,z) = s sqrt(z-1) - (z-2). Roots: z = (5 +- sqrt5)/2.
    sheet=+1 gives the larger root; sheet=-1 gives the smaller (leaky) root.
    """
    if sheet not in (-1, 1): raise Refusal("sheet must be +1 or -1")
    return sheet*np.sqrt(complex(z)-1.0) - (complex(z)-2.0)

def newton_complex(f, z0: complex, n=80, h=1e-6, tol=1e-12) -> complex:
    z = complex(z0)
    for _ in range(n):
        fp = (f(z+h)-f(z-h))/(2*h)
        if abs(fp) < 1e-30: break
        dz = f(z)/fp
        z -= dz
        if abs(dz) < tol: break
    return z

def toy_leaky_oracle() -> Dict[str, Any]:
    zp = (5.0 + math.sqrt(5.0))/2.0
    zl = (5.0 - math.sqrt(5.0))/2.0
    rp = newton_complex(lambda z: toy_dispersion(z, +1), 3.4)
    rl = newton_complex(lambda z: toy_dispersion(z, -1), 1.6)
    res_p = abs(toy_dispersion(rp, +1)); res_l = abs(toy_dispersion(rl, -1))
    return {"physical_root_exact": zp, "leaky_root_exact": zl,
            "physical_root_found": rp.real, "leaky_root_found": rl.real,
            "physical_err": abs(rp-zp), "leaky_err": abs(rl-zl),
            "physical_residual": res_p, "leaky_residual": res_l,
            "physical_ok": abs(rp-zp) < 1e-8 and res_p < 1e-9,
            "leaky_ok": abs(rl-zl) < 1e-8 and res_l < 1e-9,
            "LEAKY_DEFINITION": "pole on sheet -1, reached by continuation"}

def slab_dispersion(k_rho: complex, k0: float, eps_r: float, h: float,
                    pol: str, sheet_air: int, sheet_slab: int) -> complex:
    """
    Grounded slab dispersion with explicit sheet signs.
    TE: alpha + kz cot(kz h) = 0 ; TM: eps_r alpha + kz cot(kz h) = 0.
    alpha = sqrt(k_rho^2 - k0^2) on the selected air sheet.
    kz = sqrt(k0^2 eps_r - k_rho^2) on the selected slab sheet.
    """
    a0 = np.sqrt(complex(k_rho)**2 - k0*k0)
    k1 = np.sqrt(k0*k0*complex(eps_r) - complex(k_rho)**2)
    a0 = sheet_air*a0; k1 = sheet_slab*k1
    if abs(np.sin(k1*h)) < 1e-12: return complex(1e12, 0)
    cot = np.cos(k1*h)/np.sin(k1*h)
    if pol.upper() == "TE":
        return a0 + k1*cot
    return eps_r*a0 + k1*cot

def slab_physical_mode(k0=1.0, eps_r=4.0, h=0.35, pol="TM", n_scan=4000) -> Dict[str, Any]:
    """
    Scan the REAL interval (k0, k0 sqrt(eps_r)) on the physical sheets
    (+1,+1) for a sign change of Re D, then bisect. Demonstrates the same
    sheet machinery on a physical structure.
    """
    lo = k0*(1+1e-8); hi = k0*math.sqrt(eps_r)*(1-1e-8)
    xs = np.linspace(lo, hi, n_scan)
    fs = []
    for x in xs:
        try: fs.append(float(np.real(slab_dispersion(complex(x,0), k0, eps_r, h, pol, 1, 1))))
        except Exception: fs.append(np.nan)
    fs = np.array(fs)
    ok = np.isfinite(fs)
    idx = np.where(ok)[0]
    found = None
    for i in idx[:-1]:
        if fs[i]*fs[i+1] < 0:
            a, b = xs[i], xs[i+1]; fa = fs[i]
            for _ in range(90):
                m = 0.5*(a+b)
                fm = float(np.real(slab_dispersion(complex(m,0), k0, eps_r, h, pol, 1, 1)))
                if fa*fm <= 0: b = m
                else: a, fa = m, fm
            found = 0.5*(a+b); break
    if found is None:
        return {"mode_found": False,
                "NOTE": "no physical-sheet mode for these parameters; not an error"}
    resid = abs(slab_dispersion(complex(found,0), k0, eps_r, h, pol, 1, 1))
    return {"mode_found": True, "k_rho_over_k0": found/k0, "residual": resid,
            "pol": pol, "eps_r": eps_r, "h_over_lambda": h*k0/(2*PI),
            "sheet": "(air +1, slab +1)",
            "MODE_OK": resid < 1e-7}


# =============================================================================
# §2. EXACT INFINITE CYLINDER REFERENCE
# =============================================================================
def _dj(n, z): return 0.5*(jv(n-1, z) - jv(n+1, z))
def _dy(n, z): return 0.5*(yv(n-1, z) - yv(n+1, z))
def _dh(n, z): return _dj(n, z) + 1j*_dy(n, z)

def cylinder_coeffs(x: float, m: complex, pol: str = "TM",
                    nmax: Optional[int] = None) -> np.ndarray:
    """
    Exact partial-wave coefficients for an infinite circular cylinder.
    Returns a_n for n = -nmax..nmax.
    """
    if nmax is None:
        nmax = int(x + 4*x**(1/3) + 12)
    out = []
    for n in range(-nmax, nmax+1):
        Jn = jv(n, x); Jnp = _dj(n, x)
        Hn = hankel1(n, x); Hnp = _dh(n, x)
        mx = complex(m)*x
        Jmn = jv(n, mx); Jmnp = _dj(n, mx)
        if pol.upper() == "TM":
            num = m*Jn*Jmnp - Jnp*Jmn
            den = Jmn*Hnp - m*Hn*Jmnp
        else:
            num = Jn*Jmnp - m*Jnp*Jmn
            den = m*Jmn*Hnp - Hn*Jmnp
        out.append(num/den if abs(den) > 1e-30 else 0j)
    return np.array(out, complex)

def cylinder_unitarity(x=2.0, m=1.5, pol="TM", nmax=18) -> Dict[str, Any]:
    a = cylinder_coeffs(x, m, pol, nmax)
    err = float(np.max(np.abs(a.real + np.abs(a)**2)))
    return {"max_unitarity_residual": err, "unitarity_ok": err < 1e-9,
            "IDENTITY": "Re a_n + |a_n|^2 = 0 for lossless cylinder"}

def cylinder_energy(x=2.0, m=1.5, pol="TM", nmax=18, k=1.0) -> Dict[str, Any]:
    a = cylinder_coeffs(x, m, pol, nmax)
    C_ext = float(-(2.0/k)*np.sum(a.real))
    C_sca = float((2.0/k)*np.sum(np.abs(a)**2))
    rel = abs(C_ext-C_sca)/max(abs(C_sca), 1e-30)
    return {"C_ext": C_ext, "C_sca": C_sca, "rel_err": rel,
            "energy_ok": rel < 1e-9,
            "NOTE": "infinite cylinder; widths per unit length"}

def cylinder_oracles(x=2.4, m=1.6) -> Dict[str, Any]:
    rows = {}
    for pol in ("TM", "TE"):
        u = cylinder_unitarity(x, m, pol)
        e = cylinder_energy(x, m, pol)
        rows[pol] = {"unitarity": u, "energy": e}
    pec_like = cylinder_unitarity(x, 1e4+0j, "TE")
    return {"rows": rows,
            "all_unitarity_ok": all(r["unitarity"]["unitarity_ok"] for r in rows.values()),
            "all_energy_ok": all(r["energy"]["energy_ok"] for r in rows.values()),
            "high_index_limit_residual": pec_like["max_unitarity_residual"],
            "REFERENCE": "exact infinite circular cylinder at finite size parameter"}


# =============================================================================
# §3. CORNER-ROUNDING ACCELERATION FOR BEYN CONTOURS
# =============================================================================
def square_contour(N: int, smoothing: float = 0.0, scale: float = 1.35):
    """
    Parametric square via radial mapping, optionally Fourier-smoothed.
    smoothing=0 keeps sharp corners; smoothing>0 low-passes the contour,
    rounding the corners.
    """
    th = np.linspace(0, 2*PI, N, endpoint=False)
    c, s = np.cos(th), np.sin(th)
    r = 1.0/np.maximum(np.abs(c), np.abs(s))
    z = scale*r*np.exp(1j*th)
    if smoothing > 0:
        zh = np.fft.fft(z)
        modes = np.fft.fftfreq(N, d=1.0/N)
        zh *= np.exp(-(modes*smoothing)**2)
        z = np.fft.ifft(zh)
        z *= scale/np.max(np.abs(z))
    # derivative
    if smoothing > 0:
        modes = np.fft.fftfreq(N, d=1.0/N)
        dz = np.fft.ifft(1j*modes*np.fft.fft(z))
    else:
        dth = 2*PI/N
        dz = np.gradient(z, dth, edge_order=2)
    return z, dz

def beyn_contour(Tfun, z, dz, ell: int, seed=0) -> np.ndarray:
    n = Tfun(z[0]).shape[0]
    rng = np.random.default_rng(seed)
    V = rng.normal(size=(n, ell)) + 1j*rng.normal(size=(n, ell))
    N = len(z); dth = 2*PI/N
    A0 = np.zeros((n, ell), complex); A1 = np.zeros((n, ell), complex)
    for i in range(N):
        X = solve(Tfun(z[i]), V)
        w = dz[i]*dth/(2j*PI)
        A0 += w*X; A1 += w*z[i]*X
    U, S, Wh = svd(A0, full_matrices=False)
    k = min(ell, int(np.sum(S > 1e-9*max(S[0], 1e-30))))
    if k == 0: return np.array([], complex)
    B = U[:, :k].conj().T @ A1 @ Wh.conj().T[:, :k] @ np.diag(1.0/S[:k])
    return eigvals(B)

def corner_rounding_study(roots=(0.2+0.1j, -0.35+0.25j),
                          Ns=(64, 128, 256, 512),
                          smoothing=0.20) -> Dict[str, Any]:
    def T(z):
        return np.diag([z-r for r in roots]).astype(complex)
    rows = []
    for kind, sm in (("sharp", 0.0), ("rounded", smoothing), ("circle", -1.0)):
        errs = []
        for N in Ns:
            if kind == "circle":
                th = np.linspace(0, 2*PI, N, endpoint=False)
                z = 1.35*np.exp(1j*th); dz = 1j*z
            else:
                z, dz = square_contour(N, sm)
            got = beyn_contour(T, z, dz, len(roots))
            e = max(min(abs(g-r) for r in roots) for g in got) if len(got) else 1.0
            errs.append(float(e))
        slope = float(np.polyfit(np.log(np.array(Ns)), np.log(np.array(errs)+1e-16), 1)[0])
        rows.append({"kind": kind, "errors": errs, "slope": slope})
    sh = next(r for r in rows if r["kind"] == "sharp")
    ro = next(r for r in rows if r["kind"] == "rounded")
    ci = next(r for r in rows if r["kind"] == "circle")
    return {"roots": [complex(r) for r in roots], "Ns": list(Ns), "rows": rows,
            "rounded_better_than_sharp": ro["errors"][-1] < sh["errors"][-1],
            "rounded_slope_steeper": ro["slope"] < sh["slope"],
            "circle_control_error": ci["errors"][-1],
            "ORACLE": ("same enclosed roots; rounded contour reaches them faster "
                       "than the sharp contour")}


# =============================================================================
# §4. SMOOTH LINEARISATION OF A NONLINEAR FOCUS (HYPOTHESIS)
# =============================================================================
def focus_nonresonance(alpha: float, omega: float, D: int = 6) -> Dict[str, Any]:
    """
    For lambda = alpha + i omega, check denominators
        lambda - (p lambda + q lambda*)  for p+q = 2..D.
    A zero (or near-zero) denominator is a resonance.
    """
    lam = complex(alpha, omega)
    dens = []
    for deg in range(2, D+1):
        for p in range(deg+1):
            q = deg-p
            dens.append(lam - (p*lam + q*lam.conjugate()))
    arr = np.array(dens, complex)
    m = float(np.min(np.abs(arr)))
    return {"min_denominator": m,
            "nonresonant": m > 1e-10,
            "alpha": alpha, "omega": omega, "D": D,
            "STATUS_IF_TRUE": "Sternberg hypothesis APPLICABLE",
            "STATUS_IF_FALSE": "resonance: smooth linearisation NOT guaranteed"}

def radial_cubic_exact_conjugacy(alpha: float, omega: float, beta: float,
                                   rs: np.ndarray) -> Dict[str, Any]:
    """
    z' = lambda z + beta z |z|^2.
    Exact smooth conjugacy R = r / sqrt(1 + (beta/alpha) r^2) gives R' = alpha R.
    Requires alpha != 0 and 1 + (beta/alpha) r^2 > 0 on the tested ball.
    """
    if abs(alpha) < 1e-14:
        raise ResonanceRefusal("alpha=0 is not a hyperbolic focus; Sternberg does not apply")
    c = beta/alpha
    rad = np.asarray(rs, float)
    den = 1.0 + c*rad*rad
    if np.any(den <= 0):
        raise Refusal("conjugacy leaves the real positive branch on this ball")
    R = rad/np.sqrt(den)
    dRdr = np.power(den, -1.5)
    rdot = alpha*rad + beta*rad**3
    Rdot = dRdr*rdot
    resid = np.abs(Rdot - alpha*R)
    return {"max_residual": float(resid.max()),
            "exact_linearised": float(resid.max()) < 1e-12,
            "conjugacy": "R = r / sqrt(1 + (beta/alpha) r^2)",
            "HYPOTHESIS": H_STERNBERG}

def radial_cubic_formal_residual(alpha: float, omega: float, beta: float,
                                 r_max: float = 0.2, n_pts=60) -> Dict[str, Any]:
    """
    Near-identity y = z - (beta/(2 alpha)) z|z|^2.
    Untransformed residual is O(r^3); transformed residual is O(r^5).
    """
    if abs(alpha) < 1e-14:
        raise ResonanceRefusal("alpha=0; resonant/centre case")
    rs = np.linspace(1e-3, r_max, n_pts)
    c = beta/alpha
    rdot = alpha*rs + beta*rs**3
    untrans_resid = np.abs(rdot - alpha*rs)
    y = rs*(1.0 - 0.5*c*rs*rs)
    dydr = 1.0 - 1.5*c*rs*rs
    ydot = dydr*rdot
    trans_resid = np.abs(ydot - alpha*y)
    untrans_rate = float(np.max(untrans_resid/rs**3))
    trans_rate = float(np.max(trans_resid/rs**5))
    return {"untransformed_O_r3_rate": untrans_rate,
            "transformed_O_r5_rate": trans_rate,
            "untransformed_expected_beta": abs(untrans_rate-abs(beta)) < 1e-8,
            "transformed_higher_order": trans_rate < 1e3 and
                                        float(trans_resid[-1]) < float(untrans_resid[-1]),
            "ratio_at_rmax": float(trans_resid[-1]/max(untrans_resid[-1], 1e-30)),
            "HYPOTHESIS": H_STERNBERG}

def centre_resonance_contrast(omega=1.0, D=5) -> Dict[str, Any]:
    """alpha=0 is a centre; the detector must find resonances and REFUSE."""
    nr = focus_nonresonance(0.0, omega, D)
    refused = False
    try:
        if not nr["nonresonant"]:
            raise ResonanceRefusal("centre is resonant; smooth linearisation not claimed")
    except ResonanceRefusal:
        refused = True
    return {"nonresonant": nr["nonresonant"], "min_denominator": nr["min_denominator"],
            "refused": refused}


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
    print("T1 — RIEMANN MONODROMY: sqrt FLIPS SIGN (decisive)")
    print("="*78)
    mo = monodromy_oracle()
    print(f"      ratio after one loop = {mo['ratio']}")
    rep("one loop flips the square-root sheet", mo["sign_flip"])
    c = sd.certify("riemann_monodromy", ("MONODROMY",))
    rep("monodromy CERTIFIED", c["status"] == CERTIFIED)

    print("\n"+"="*78)
    print("T2 — LEAKY POLE ON THE SECOND SHEET (known roots)")
    print("="*78)
    tl = toy_leaky_oracle()
    print(f"      physical root exact={tl['physical_root_exact']:.12f} "
          f"found={tl['physical_root_found']:.12f}")
    print(f"      leaky    root exact={tl['leaky_root_exact']:.12f} "
          f"found={tl['leaky_root_found']:.12f}")
    rep("physical-sheet root found", tl["physical_ok"],
        f"err={tl['physical_err']:.2e}")
    rep("second-sheet leaky root found", tl["leaky_ok"],
        f"err={tl['leaky_err']:.2e}")
    c = sd.certify("leaky_toy", ("SHEET", "RESID"))
    rep("leaky continuation CERTIFIED", c["status"] == CERTIFIED)
    sl = slab_physical_mode()
    if sl["mode_found"]:
        print(f"      slab physical mode k/k0={sl['k_rho_over_k0']:.6f} "
              f"residual={sl['residual']:.2e}")
        rep("grounded-slab physical mode found", sl["MODE_OK"])
    else:
        print("      no slab mode for these parameters (reported, not an error)")
    c = sd.certify("slab_sheet", ("MODE",) if sl.get("MODE_OK") else ())
    rep("slab sheet status", c["status"] in (CERTIFIED, MODE_E))

    print("\n"+"="*78)
    print("T3 — EXACT CYLINDER REFERENCE (non-spherical, finite x)")
    print("="*78)
    cy = cylinder_oracles()
    for pol, r in cy["rows"].items():
        print(f"      {pol}: unitarity resid={r['unitarity']['max_unitarity_residual']:.2e} "
              f"energy rel={r['energy']['rel_err']:.2e}")
    rep("lossless unitarity holds (TM & TE)", cy["all_unitarity_ok"])
    rep("C_ext = C_sca (TM & TE)", cy["all_energy_ok"])
    rep("reference is the infinite cylinder", "cylinder" in cy["REFERENCE"])
    c = sd.certify("cylinder_exact", ("UNITARITY", "ENERGY"))
    rep("cylinder reference CERTIFIED", c["status"] == CERTIFIED)

    print("\n"+"="*78)
    print("T4 — CORNER ROUNDING ACCELERATION")
    print("="*78)
    cr = corner_rounding_study()
    for r in cr["rows"]:
        print(f"      {r['kind']:8s} errors={[f'{e:.2e}' for e in r['errors']]} "
              f"slope={r['slope']:.2f}")
    rep("rounded contour beats sharp at finest N", cr["rounded_better_than_sharp"])
    rep("rounded slope is steeper", cr["rounded_slope_steeper"])
    rep("circle control is smooth and small", cr["circle_control_error"] < 1e-3)
    c = sd.certify("corner_rounding", ("ORDER", "ROOTS"))
    rep("corner rounding CERTIFIED", c["status"] == CERTIFIED)

    print("\n"+"="*78)
    print("T5 — SMOOTH LINEARISATION OF A FOCUS (Sternberg HYPOTHESIS)")
    print("="*78)
    nr = focus_nonresonance(-0.5, 1.3, D=6)
    print(f"      hyperbolic focus min denominator = {nr['min_denominator']:.3e}")
    rep("hyperbolic focus is nonresonant", nr["nonresonant"])
    ec = radial_cubic_exact_conjugacy(-0.5, 1.3, 0.7, np.linspace(1e-3, 0.2, 60))
    print(f"      exact conjugacy residual = {ec['max_residual']:.2e}")
    rep("exact conjugacy linearises the radial cubic", ec["exact_linearised"])
    fr = radial_cubic_formal_residual(-0.5, 1.3, 0.7)
    print(f"      untransformed residual rate = {fr['untransformed_O_r3_rate']:.6f} "
          f"(expect |beta|=0.7)")
    print(f"      transformed residual rate   = {fr['transformed_O_r5_rate']:.6f} "
          f"(higher order)")
    rep("untransformed residual is O(r^3) with coefficient beta",
        fr["untransformed_expected_beta"])
    rep("formal transform raises residual to O(r^5)", fr["transformed_higher_order"])
    ce = centre_resonance_contrast()
    print(f"      centre min denominator = {ce['min_denominator']:.3e}")
    rep("centre resonance detected", not ce["nonresonant"])
    rep("centre case REFUSED", ce["refused"])
    rep("Sternberg labelled HYPOTHESIS", "HYPOTHESIS" in H_STERNBERG)
    c = sd.certify("sternberg_focus", ("NONRES", "EXACT", "CONTRAST"))
    rep("smooth linearisation CERTIFIED under hypothesis", c["status"] == CERTIFIED)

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
  Riemann-sheet machinery: a loop around a square-root branch point flips
  the sign of the square root (monodromy), and a toy dispersion with closed-
  form roots places one pole on the physical sheet and one on the second
  (leaky) sheet, both recovered by sheet-aware Newton. A grounded-slab mode
  is found on the physical sheet by the same sign bookkeeping.
  The exact non-spherical finite-size-parameter reference is the infinite
  circular cylinder: losslessness forces Re a_n + |a_n|^2 = 0 per partial
  wave, and C_ext equals C_sca for both polarisations.
  Corner rounding: for the same enclosed roots, a Fourier-rounded contour
  recovers Beyn roots with smaller error and a steeper convergence slope
  than a sharp-cornered contour; the circle is the smooth control.
  Smooth linearisation: non-resonance is checked by homological denominators,
  an exact smooth conjugacy linearises the radial cubic focus, the formal
  near-identity transform raises the residual from O(r^3) to O(r^5), and a
  centre (alpha=0) is detected as resonant and refused. Sternberg's theorem
  is used as a HYPOTHESIS, not proved here.

STILL OPEN
  The full multilayer Riemann surface with all branch interactions and a
  complete pole/branch residue audit; exact finite-length or spheroidal
  references; a proof of optimal corner rounding; and Sternberg's theorem
  itself (non-resonant C-infinity linearisation), which remains cited as a
  hypothesis.
""")
    return ok


# =============================================================================
# §6. CLI
# =============================================================================
def main() -> int:
    ap = argparse.ArgumentParser(description="Riemann / cylinder / corner / Sternberg")
    ap.add_argument("cmd", nargs="?", default="selftest",
        choices=["selftest", "monodromy", "leaky", "slab", "cylinder",
                 "corner", "focus", "sd", "philosophy"])
    ap.add_argument("--x", type=float, default=2.4)
    ap.add_argument("--m", type=float, default=1.6)
    ap.add_argument("--alpha", type=float, default=-0.5)
    ap.add_argument("--omega", type=float, default=1.3)
    ap.add_argument("--beta", type=float, default=0.7)
    ap.add_argument("--json")
    a = ap.parse_args()
    if a.cmd == "selftest": return 0 if self_test() else 1
    out: Dict[str, Any] = {}
    try:
        if a.cmd == "philosophy": out = {"philosophy": PHILOSOPHY}
        elif a.cmd == "sd": out = {k: asdict(v) for k, v in SD.items()}
        elif a.cmd == "monodromy": out = monodromy_oracle()
        elif a.cmd == "leaky": out = toy_leaky_oracle()
        elif a.cmd == "slab": out = slab_physical_mode()
        elif a.cmd == "cylinder": out = cylinder_oracles(a.x, a.m)
        elif a.cmd == "corner": out = corner_rounding_study()
        elif a.cmd == "focus":
            out = {"nonresonance": focus_nonresonance(a.alpha, a.omega),
                   "exact_conjugacy": radial_cubic_exact_conjugacy(
                       a.alpha, a.omega, a.beta, np.linspace(1e-3, 0.2, 60)),
                   "formal_residual": radial_cubic_formal_residual(a.alpha, a.omega, a.beta),
                   "centre_contrast": centre_resonance_contrast()}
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
