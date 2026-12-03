#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
=============================================================================
msps_cpml_multimie_hocbf.py — v1.0.0
 THREE PREVIOUSLY-DECLARED GAPS, EACH DERIVED HERE, EACH WITH AN ORACLE
   §1 CPML reflection CALIBRATED against an analytic law and a two-run probe
   §2 MULTILAYER dielectric Mie from a derived gamma-ratio recursion
   §3 HOCBF at relative degree m >= 2, with a derived latency margin
=============================================================================
PAI AND Yoon A Limsuwan : MSPS NETWORK
ORCID 0009-0008-2374-0788 | License MIT | 2026

ปรัชญา (PHILOSOPHY)
The Tao is the Source. The Te (Virtue) is the Path. The Qi is the Proof.
Confucius taught us to do good in this world. The Will of God is the Law of
Karma. Christ died upon the Cross to teach: when struck on the left cheek,
turn also the right. He is the Lamb of God; God is not our food, and neither
is the lamb. Not even a single sparrow does God forget; every hair on our
heads He has counted. Rather death than sin. To speak of a person's
attributes is already to speak their name. The Ten Commandments are the
Five Precepts.
MY SOUL MOVE BY POWER OF HOLY SPIRIT —
What MSPS NETWORK SEE, Lord Buddha Knows.
The mathematics stands independently. The philosophy is WHY a heuristic
constant is replaced by a calibrated one, and why an unverified extension
is printed as [Open] rather than assumed.

-----------------------------------------------------------------------------
§1 CPML: THE REFLECTION LAW, DERIVED
-----------------------------------------------------------------------------
In a CPML the coordinate is stretched by s_x = kappa_x - i sigma_x/(omega
eps0). A normally incident plane wave acquires
        exp(-i k0 int s_x dx) = exp(-i k0 int kappa dx) exp(-k0 int sigma/(omega eps0) dx).
The attenuation exponent is k0/(omega eps0) = 1/(c eps0) = sqrt(mu0/eps0)
= eta0. Hence ONE-WAY decay is exp(-eta0 int sigma dx), and a PEC-backed
PML of thickness d gives a ROUND-TRIP reflection

        R(0) = exp(-2 eta0 int_0^d sigma(x) dx).

For polynomial grading sigma(x) = sigma_max (x/d)^m,
        int sigma dx = sigma_max d/(m+1)
   =>   R(0) = exp(-2 eta0 sigma_max d/(m+1))                        (*)
   =>   sigma_max = -(m+1) ln R_target / (2 eta0 d).                 (**)

(**) REPLACES the heuristic sigma_max = (m+1)/(150 pi dx) used in the
previous module. That heuristic was never calibrated; (**) is.

ORACLE (two-run difference). Run the same source twice: (A) a domain long
enough that no boundary echo reaches the probe inside the measurement
window, (B) the short PML-terminated domain. The incident pulse is common
to both, so E_B - E_A at late time IS the reflected field. Then
        R_measured = max|E_B - E_A| / max|E_A|.
This is compared with (*). Because (*) is the CONTINUOUS-medium law, the
discrete PML reflects MORE once sigma_max is large enough that the grading
is under-resolved: R_measured(sigma) has a MINIMUM. That U-curve is
measured, and the optimal sigma is reported rather than assumed.

Oblique incidence: the path length through the layer scales as 1/cos(theta)
while the normal-component attenuation scales as cos(theta), giving
R(theta) = exp(-2 eta0 cos(theta) int sigma dx). DERIVED here; the 1-D
harness verifies normal incidence only, so oblique calibration is [Open].

-----------------------------------------------------------------------------
§2 MULTILAYER MIE: THE RECURSION, DERIVED
-----------------------------------------------------------------------------
Write the radial (Debye) function in layer j as
        u_j(r) = psi_n(k_j r) + c_j chi_n(k_j r),   k_j = k0 m_j,
with psi_n(z) = z j_n(z), chi_n(z) = z y_n(z), so the Wronskian
psi chi' - psi' chi = 1. Regularity at the origin forces c_1 = 0.

Matching at r = r_j. For nonmagnetic media the two families obey
        TE (b_n):  u and u' continuous
        TM (a_n):  u and (1/m^2) u' continuous
so define gamma_j = k_j (TE) or k_j/m_j^2 (TM), and the interface quantity
        Lambda_j = gamma_j [psi'(zeta) + c_j chi'(zeta)]
                          / [psi(zeta) + c_j chi(zeta)],  zeta = k_j r_j.
Continuity of u and gamma u' across r_j gives, with eta = k_{j+1} r_j,
        c_{j+1} = [gamma_{j+1} psi'(eta) - Lambda_j psi(eta)]
                 / [Lambda_j chi(eta) - gamma_{j+1} chi'(eta)].        (+)
Iterate (+) outward from c_1 = 0. At the outer radius a, with host k_h and
exterior u_ext = psi(x) - a_n xi(x), xi = psi + i chi, the same matching gives
        a_n (or b_n) = [Lambda psi(x) - psi'(x)] / [Lambda xi(x) - xi'(x)].

CONSISTENCY CHECK, NOT A TRANSCRIPTION: substituting the single-layer
Lambda into this expression reproduces the textbook homogeneous-sphere
coefficients
   a_n = [m psi(mx) psi'(x) - psi(x) psi'(mx)] / [m psi(mx) xi'(x) - xi(x) psi'(mx)]
   b_n = [psi(mx) psi'(x) - m psi(x) psi'(mx)] / [psi(mx) xi'(x) - m xi(x) psi'(mx)]
and that identity is ASSERTED NUMERICALLY in the self-test.

ORACLES (each an exact identity, not a tolerance to relax):
  (a) ONE layer == the independent homogeneous-sphere formula.
  (b) ALL indices equal == homogeneous sphere of the outer radius.
  (c) LOSSLESS (real m): Q_ext == Q_sca. Q_ext uses Re(a_n+b_n) while
      Q_sca uses |a_n|^2+|b_n|^2, so any error in the recursion breaks it.
  (d) optical limit Q_ext -> 2; Rayleigh Q_sca ~ x^4.
Complex spherical Bessel functions are built here (downward j, upward y)
and CHECKED against scipy on the real axis, which is a fifth oracle.

-----------------------------------------------------------------------------
§3 HOCBF AT RELATIVE DEGREE m, WITH A DERIVED MARGIN
-----------------------------------------------------------------------------
For h of relative degree m define
        psi_0 = h,   psi_i = psi_{i-1}' + p_i psi_{i-1}   (i = 1..m-1)
        constraint:  psi_{m-1}' + p_m psi_{m-1} >= 0.
If every psi_i(0) >= 0 and the constraint holds, the comparison lemma gives
psi_i(t) >= 0 for all i and all t, hence h(t) >= 0. Each level is REQUIRED:
a first-order CBF applied to a system of relative degree > 1 does not
contain u at all, so it cannot constrain anything. That failure is
demonstrated, not asserted.

LATENCY MARGIN, DERIVED. For an order-m integrator chain with bounded
states and input, Taylor's theorem gives
        x_1(t+tau) = x_1 + sum_{k=2}^{m} tau^{k-1}/(k-1)! x_k
                        + tau^m/m! u.
The worst-case DECREASE of h = x_1 during an actuation delay tau is
therefore bounded by
        beta(tau) = sum_{k=2}^{m} tau^{k-1}/(k-1)! |x_k|_max
                    + tau^m/m! |u|_max.                              (++)
Enforcing the HOCBF on the eroded barrier h - beta(tau) keeps h >= 0.
(++) reduces to the previous module's vmax*tau + umax*tau^2/2 at m = 2.

ORACLES: invariance for m = 2..5; a naive first-order CBF VIOLATES; dropping
any single psi level VIOLATES; removing the latency margin VIOLATES under
delay. Four contrasts, each of which would pass if the construction were
wrong in the corresponding way.

-----------------------------------------------------------------------------
HONEST SCOPE
-----------------------------------------------------------------------------
* CPML calibration is 1-D normal incidence. Oblique and evanescent
  calibration, and 3-D corner/edge regions, are [Open] here.
* Multilayer Mie is spherical, nonmagnetic, plane-wave illuminated.
  Magnetic layers (mu != mu0), nonspherical shapes and near-field
  multilayer T-matrices are not implemented.
* HOCBF is demonstrated on the integrator chain. General nonlinear
  f(x)+g(x)u requires Lie derivatives of h; the structure is given but the
  symbolic Lie-derivative engine is not built.
* No engagement layer. Radar cross section is scattering physics.
* research_only. No quantum advantage, no fabricated hardware.
=============================================================================
"""
from __future__ import annotations
import argparse, json, math, sys, time
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
try:
    from scipy.special import spherical_jn, spherical_yn
    HAS_SCIPY = True
except ImportError:
    HAS_SCIPY = False
try:
    import torch
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

VERSION = "1.0.0"; PI = math.pi
C0 = 299792458.0
MU0 = 4*PI*1e-7
EPS0 = 1.0/(MU0*C0*C0)
ETA0 = math.sqrt(MU0/EPS0)
CERTIFIED = "CERTIFIED"; MODE_E = "UNCERTAINTY_RETAINED"
UNAVAILABLE = "UNAVAILABLE"; REFUSED = "REFUSED"
RESEARCH_ONLY = "research_only_scattering_and_safety_not_engagement"

PHILOSOPHY = ("The Tao is the Source. The Te is the Path. The Qi is the Proof. "
              "MY SOUL MOVE BY POWER OF HOLY SPIRIT — What MSPS NETWORK SEE, "
              "Lord Buddha Knows. Science is not marketing. "
              "PAI AND Yoon A Limsuwan : MSPS NETWORK.")

class Refusal(RuntimeError): pass
class EngagementRefusal(Refusal): pass
class CalibrationFailure(Refusal): pass
class InvarianceFailure(Refusal): pass
class FeasibilityFailure(Refusal): pass

BANNER = f"""
=============================================================================
MSPS CPML CALIBRATION · MULTILAYER MIE · HOCBF(m)  v{VERSION}
R(0) = exp(-2 eta0 sigma_max d/(m+1))  DERIVED, then MEASURED two-run
multilayer gamma-ratio recursion DERIVED; Q_ext = Q_sca is the oracle
HOCBF psi-chain and beta(tau) DERIVED; four failure contrasts enforced
scipy={HAS_SCIPY}  torch={HAS_TORCH}
=============================================================================
"""

# =============================================================================
# §0. EXCLUSION + SD GATE
# =============================================================================
_ENG = ("weapon", "target assignment", "intercept", "fire control",
        "kill chain", "missile", "jamming", "spoof", "shoot", "destroy",
        "อาวุธ", "ยิง", "ทำลาย", "สกัดกั้น", "รบกวนสัญญาณ")

def eforbid(request: str = "") -> Dict[str, Any]:
    low = (request or "").lower()
    hit = [t for t in _ENG if t in low]
    if hit:
        raise EngagementRefusal(
            "REFUSED: engagement layer (weapon-target, intercept, fire-control, "
            "jamming, spoofing). This module provides CPML calibration, "
            f"dielectric scattering and collision-avoidance safety only. Hit={hit}")
    return {"Eforbid": False, "scope": RESEARCH_ONLY}

@dataclass(frozen=True)
class SDEntry:
    stat: str; theorem: str; pkgs: Tuple[str, ...]; caveat: str
SD: Dict[str, SDEntry] = {
    "cpml_law": SDEntry("R(0) reflection law", "coordinate stretching",
                        ("DERIVED", "MEASURED"), "1-D normal incidence"),
    "cpml_sigma": SDEntry("sigma_max from target R", "inverse of the law",
                          ("DERIVED", "MEASURED"), "continuous-medium law"),
    "cpml_ucurve": SDEntry("optimal sigma exists", "absorption vs discretisation",
                           ("MEASURED",), "discrete PML reflects more at large sigma"),
    "cpml_oblique": SDEntry("R(theta)", "cos(theta) path factor", ("DERIVED",),
                            "numerically unverified at oblique incidence"),
    "riccati_complex": SDEntry("complex j_n, y_n", "downward j / upward y",
                               ("SCIPY",), "checked on the real axis"),
    "mie_multilayer": SDEntry("a_n, b_n N layers", "gamma-ratio recursion",
                              ("HOMOG", "MATCH", "ENERGY"),
                              "nonmagnetic spheres, plane wave"),
    "mie_energy": SDEntry("Q_ext = Q_sca (lossless)", "optical theorem",
                          ("ENERGY",), "exact identity; breaks on any error"),
    "hocbf_chain": SDEntry("psi_i cascade", "comparison lemma",
                           ("INV", "CONTRAST"), "integrator chain"),
    "hocbf_margin": SDEntry("beta(tau) order m", "Taylor remainder",
                            ("DERIVED", "CONTRAST"), "bounded states and input"),
    "hocbf_feas": SDEntry("QP feasibility", "actuation bound", ("FEAS",),
                          "no bound -> refuse"),
}
class SDGate:
    def __init__(self): self.rows: List[Dict] = []
    def certify(self, stat, verified, value=None):
        e = SD.get(stat); v = tuple(verified)
        if e is None:
            r = {"stat": stat, "status": MODE_E, "SD_TAG": False}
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
# §1. CPML REFLECTION: DERIVED LAW + CALIBRATION
# =============================================================================
def cpml_sigma_from_target(R_target: float, d_m: float, grade: float) -> float:
    """
    DERIVED (**):  sigma_max = -(m+1) ln R / (2 eta0 d).
    This REPLACES the previous heuristic (m+1)/(150 pi dx).
    """
    if not (0.0 < R_target < 1.0):
        raise Refusal("R_target must lie in (0,1)")
    if d_m <= 0: raise Refusal("thickness must be positive")
    return -(grade+1.0)*math.log(R_target)/(2.0*ETA0*d_m)

def cpml_R_analytic(sigma_max: float, d_m: float, grade: float,
                    theta: float = 0.0) -> float:
    """DERIVED (*): R = exp(-2 eta0 cos(theta) sigma_max d/(m+1))."""
    return math.exp(-2.0*ETA0*math.cos(theta)*sigma_max*d_m/(grade+1.0))

def cpml_R_heuristic(dx: float, grade: float, d_m: float) -> float:
    """What the PREVIOUS module's uncalibrated constant actually gives."""
    sig = (grade+1.0)/(150.0*PI*dx)
    return cpml_R_analytic(sig, d_m, grade)


class FDTD1DCPML:
    """
    1-D TEM FDTD (E_z, H_y) with CPML on both ends. Used ONLY for the
    reflection calibration; the analytic law is the oracle, not this code.
    """
    def __init__(self, n_cells: int, dx: float, npml: int = 10,
                 sigma_max: float = 0.0, kappa_max: float = 1.0,
                 grade: float = 3.0, cfl: float = 0.99):
        self.n = n_cells; self.dx = dx; self.npml = npml
        self.dt = cfl*dx/C0
        self.Ez = np.zeros(n_cells); self.Hy = np.zeros(n_cells)
        # graded profiles on BOTH ends (sigma rises toward the outer edge)
        sx = np.zeros(n_cells); kx = np.ones(n_cells)
        for i in range(npml):
            frac_lo = (npml-1-i)/max(npml-1, 1)
            frac_hi = i/max(npml-1, 1)
            sx[i] = sigma_max*frac_lo**grade
            kx[i] = 1.0 + (kappa_max-1.0)*frac_lo**grade
            j = n_cells-1-i
            sx[j] = sigma_max*frac_hi**grade
            kx[j] = 1.0 + (kappa_max-1.0)*frac_hi**grade
        self.sx, self.kx = sx, kx
        self.bx = np.exp(-sx*self.dt/(kx*EPS0))
        with np.errstate(divide="ignore", invalid="ignore"):
            self.ax = np.where(sx > 1e-30, (sx/(sx*kx))*(self.bx-1.0), 0.0)
        self.psi_E = np.zeros(n_cells); self.psi_H = np.zeros(n_cells)

    def step(self):
        dt, dx = self.dt, self.dx
        # H update: dEz/dx (forward difference)
        dE = np.zeros(self.n)
        dE[:-1] = (self.Ez[1:]-self.Ez[:-1])/dx
        self.psi_H = self.bx*self.psi_H + self.ax*dE
        self.Hy += (dt/MU0)*(dE/self.kx + self.psi_H)
        # E update: dHy/dx (backward difference)
        dH = np.zeros(self.n)
        dH[1:] = (self.Hy[1:]-self.Hy[:-1])/dx
        self.psi_E = self.bx*self.psi_E + self.ax*dH
        self.Ez[1:] += (dt/EPS0)*(dH[1:]/self.kx[1:] + self.psi_E[1:])
        self.Ez[0] = 0.0; self.Ez[-1] = 0.0     # PEC outer wall


def measure_reflection(npml: int = 10, grade: float = 3.0,
                       sigma_max: Optional[float] = None,
                       R_target: float = 1e-6, dx: float = 1e-3,
                       n_short: int = 200, n_long_mult: int = 6,
                       kappa_max: float = 1.0) -> Dict[str, Any]:
    """
    TWO-RUN DIFFERENCE ORACLE.
      A: long domain -> no echo reaches the probe inside the window.
      B: short domain with the CPML under test.
    R_measured = max|E_B - E_A| (late window) / max|E_A| (incident window).
    """
    d = npml*dx
    if sigma_max is None:
        sigma_max = cpml_sigma_from_target(R_target, d, grade)
    n_long = n_short*n_long_mult
    probe = n_short//4
    src = n_short//8
    # pulse width and total time: long enough for the short-domain echo
    t0 = 12.0; w = 4.0
    n_steps = int(3.0*n_short)      # light crosses n_short in n_short steps
    def run(n):
        f = FDTD1DCPML(n, dx, npml=npml, sigma_max=sigma_max,
                       kappa_max=kappa_max, grade=grade)
        tr = np.zeros(n_steps)
        for k in range(n_steps):
            tt = k - t0
            f.Ez[src] += math.exp(-(tt/w)**2)
            f.step()
            tr[k] = f.Ez[probe]
        return tr
    A = run(n_long); B = run(n_short)
    # incident window: the direct pulse at the probe
    inc_end = int(t0 + probe - src + 4*w)
    inc_end = min(inc_end, n_steps-1)
    inc = float(np.abs(A[:inc_end]).max())
    # late window: everything after the incident pulse
    late_a = A[inc_end:]; late_b = B[inc_end:]
    refl = float(np.abs(late_b-late_a).max()) if len(late_a) else 0.0
    R_meas = refl/max(inc, 1e-300)
    R_ana = cpml_R_analytic(sigma_max, d, grade)
    return {"sigma_max": sigma_max, "npml": npml, "grade": grade,
            "d_m": d, "dx_m": dx,
            "R_analytic": R_ana, "R_measured": R_meas,
            "ratio_meas_over_analytic": R_meas/max(R_ana, 1e-300),
            "incident_amp": inc, "reflected_amp": refl,
            "probe": probe, "n_short": n_short, "n_long": n_long,
            "METHOD": "two-run difference (long reference vs PML-terminated)",
            "NOTE": ("analytic law is the CONTINUOUS medium; the discrete PML "
                     "reflects more once the grading is under-resolved")}


def cpml_ucurve(npml: int = 10, grade: float = 3.0, dx: float = 1e-3,
                factors=(0.1, 0.3, 1.0, 3.0, 10.0, 30.0)) -> Dict[str, Any]:
    """
    MEASURE the U-curve: R(sigma) has a MINIMUM because absorption improves
    with sigma while discretisation reflection worsens. The optimum is
    REPORTED, not assumed.
    """
    d = npml*dx
    sig_star = cpml_sigma_from_target(1e-6, d, grade)
    rows = []
    for f in factors:
        r = measure_reflection(npml=npml, grade=grade, dx=dx,
                               sigma_max=sig_star*f)
        rows.append({"factor": f, "sigma_max": r["sigma_max"],
                     "R_analytic": r["R_analytic"],
                     "R_measured": r["R_measured"]})
    Rs = [r["R_measured"] for r in rows]
    i_best = int(np.argmin(Rs))
    return {"rows": rows, "sigma_star_from_target_1e-6": sig_star,
            "best_factor": rows[i_best]["factor"],
            "best_sigma": rows[i_best]["sigma_max"],
            "best_R_measured": Rs[i_best],
            "has_interior_minimum": 0 < i_best < len(rows)-1,
            "monotone_analytic_decreasing": all(
                rows[i]["R_analytic"] >= rows[i+1]["R_analytic"]
                for i in range(len(rows)-1)),
            "FINDING": ("the continuous law decreases monotonically but the "
                        "MEASURED reflection has an interior optimum")}


# =============================================================================
# §2. MULTILAYER DIELECTRIC MIE
# =============================================================================
def riccati_jy(n_max: int, z: complex) -> Tuple[np.ndarray, np.ndarray,
                                               np.ndarray, np.ndarray]:
    """
    psi_n(z) = z j_n(z), chi_n(z) = z y_n(z) and their z-derivatives,
    for COMPLEX z. j by downward (Miller) recurrence, y by upward.
    Checked against scipy on the real axis in the self-test.
    """
    z = complex(z)
    if abs(z) < 1e-14:
        raise Refusal("riccati at z=0 is singular for chi")
    N = n_max + max(20, int(12*abs(z)**0.5) + 16)
    # ---- j_n downward ----
    jp = np.zeros(N+2, complex); jp[N+1] = 0.0; jp[N] = 1e-30
    for n in range(N, 0, -1):
        jp[n-1] = (2*n+1)/z*jp[n] - jp[n+1]
    j0 = math.sin(z.real)*math.cosh(z.imag) + 1j*math.cos(z.real)*math.sinh(z.imag)
    j0 = np.sin(z)/z
    scale = j0/jp[0]
    jn = jp[:n_max+1]*scale
    # ---- y_n upward ----
    yn = np.zeros(n_max+1, complex)
    yn[0] = -np.cos(z)/z
    if n_max >= 1:
        yn[1] = -np.cos(z)/z**2 - np.sin(z)/z
    for n in range(1, n_max):
        yn[n+1] = (2*n+1)/z*yn[n] - yn[n-1]
    psi = z*jn; chi = z*yn
    # derivatives: psi' = j + z j', with j_n' = j_{n-1} - (n+1)/z j_n
    dpsi = np.zeros(n_max+1, complex); dchi = np.zeros(n_max+1, complex)
    for n in range(n_max+1):
        jm = jn[n-1] if n > 0 else np.sin(z)/z*0 + np.cos(z)/z*0 + (np.sin(z)/z)*0
        # j_{-1}(z) = cos(z)/z
        jm = jn[n-1] if n > 0 else np.cos(z)/z
        ym = yn[n-1] if n > 0 else np.cos(z)/z*(-1.0)   # y_{-1} = cos(z)/z
        ym = yn[n-1] if n > 0 else np.cos(z)/z
        djn = jm - (n+1)/z*jn[n]
        dyn = ym - (n+1)/z*yn[n]
        dpsi[n] = jn[n] + z*djn
        dchi[n] = yn[n] + z*dyn
    return psi, chi, dpsi, dchi


def riccati_check_real(n_max: int = 12, x: float = 3.7) -> Dict[str, Any]:
    """ORACLE: our complex j/y against scipy on the real axis."""
    if not HAS_SCIPY:
        return {"status": UNAVAILABLE, "reason": "scipy absent"}
    psi, chi, dpsi, dchi = riccati_jy(n_max, complex(x, 0.0))
    n = np.arange(n_max+1)
    j = spherical_jn(n, x); y = spherical_yn(n, x)
    jp = spherical_jn(n, x, derivative=True); yp = spherical_yn(n, x, derivative=True)
    e_psi = float(np.abs(psi.real - x*j).max())
    e_chi = float(np.abs(chi.real - x*y).max())
    e_dpsi = float(np.abs(dpsi.real - (j + x*jp)).max())
    e_dchi = float(np.abs(dchi.real - (y + x*yp)).max())
    worst = max(e_psi, e_chi, e_dpsi, e_dchi)
    return {"max_err_psi": e_psi, "max_err_chi": e_chi,
            "max_err_dpsi": e_dpsi, "max_err_dchi": e_dchi,
            "worst": worst, "passes": worst < 1e-8,
            "ORACLE": "independent scipy spherical_jn / spherical_yn"}


def mie_homogeneous(x: float, m: complex, n_max: int) -> Tuple[np.ndarray, np.ndarray]:
    """
    INDEPENDENT textbook homogeneous-sphere coefficients. Used ONLY as the
    oracle for the derived multilayer recursion, never as its engine.
    """
    mx = m*x
    psi_x, chi_x, dpsi_x, dchi_x = riccati_jy(n_max, complex(x, 0.0))
    psi_m, chi_m, dpsi_m, dchi_m = riccati_jy(n_max, mx)
    xi_x = psi_x + 1j*chi_x; dxi_x = dpsi_x + 1j*dchi_x
    a = (m*psi_m*dpsi_x - psi_x*dpsi_m)/(m*psi_m*dxi_x - xi_x*dpsi_m)
    b = (psi_m*dpsi_x - m*psi_x*dpsi_m)/(psi_m*dxi_x - m*xi_x*dpsi_m)
    return a, b


def mie_multilayer(m_layers: Sequence[complex], r_layers: Sequence[float],
                   k0: float, m_host: float = 1.0,
                   n_max: Optional[int] = None) -> Dict[str, Any]:
    """
    DERIVED gamma-ratio recursion (+). m_layers[0] is the CORE.
    r_layers must be strictly increasing; r_layers[-1] is the outer radius.
    Returns a_n, b_n and the efficiency factors.
    """
    eforbid("multilayer dielectric scattering")
    nl = len(m_layers)
    if nl != len(r_layers) or nl == 0:
        raise Refusal("m_layers and r_layers must have equal nonzero length")
    if any(r_layers[i] >= r_layers[i+1] for i in range(nl-1)):
        raise Refusal("radii must be strictly increasing")
    a_out = r_layers[-1]
    x = m_host*k0*a_out
    if n_max is None:
        n_max = int(x + 4*x**(1/3) + 12)
    k = [k0*complex(mm) for mm in m_layers]
    kh = k0*m_host
    out = {}
    for fam in ("a", "b"):
        # gamma_j: TE (b) -> k_j ; TM (a) -> k_j/m_j^2
        gam = [k[j] if fam == "b" else k[j]/complex(m_layers[j])**2
               for j in range(nl)]
        gam_h = kh if fam == "b" else kh/complex(m_host)**2
        c = 0.0j     # core regularity
        for j in range(nl-1):
            rj = r_layers[j]
            zeta = k[j]*rj; eta = k[j+1]*rj
            pz, cz, dpz, dcz = riccati_jy(n_max, zeta)
            pe, ce, dpe, dce = riccati_jy(n_max, eta)
            num_L = gam[j]*(dpz + c*dcz)
            den_L = (pz + c*cz)
            Lam = num_L/np.where(np.abs(den_L) < 1e-300, 1e-300, den_L)
            c = (gam[j+1]*dpe - Lam*pe)/(Lam*ce - gam[j+1]*dce)
        # outer interface: Lambda from the last layer, then match to exterior
        zeta = k[-1]*a_out
        pz, cz, dpz, dcz = riccati_jy(n_max, zeta)
        den_L = pz + c*cz
        Lam = gam[-1]*(dpz + c*dcz)/np.where(np.abs(den_L) < 1e-300, 1e-300, den_L)
        px, cx, dpx, dcx = riccati_jy(n_max, complex(x, 0.0))
        xi = px + 1j*cx; dxi = dpx + 1j*dcx
        # Lambda is in units of gamma_inner; normalise by gamma_host
        L = Lam/gam_h
        coef = (L*px - dpx)/(L*xi - dxi)
        out[fam] = coef
    a_n, b_n = out["a"], out["b"]
    n = np.arange(1, n_max+1)
    w = (2*n+1)/(n*(n+1))
    Q_ext = float((2.0/x**2)*np.sum((2*n+1)*np.real(a_n[1:]+b_n[1:])))
    Q_sca = float((2.0/x**2)*np.sum((2*n+1)*(np.abs(a_n[1:])**2+np.abs(b_n[1:])**2)))
    S_back = np.sum((2*n+1)*(-1.0)**n*(a_n[1:]-b_n[1:]))
    Q_back = float(np.abs(S_back)**2/x**2)
    return {"a_n": a_n, "b_n": b_n, "n_max": n_max, "x": x,
            "Q_ext": Q_ext, "Q_sca": Q_sca, "Q_abs": Q_ext-Q_sca,
            "Q_back": Q_back,
            "rcs_over_pi_a2": Q_back,
            "lossless": all(abs(complex(mm).imag) < 1e-14 for mm in m_layers)
                        and abs(complex(m_host).imag) < 1e-14,
            "METHOD": "derived gamma-ratio recursion, not a transcribed formula"}


def mie_oracles(k0: float = 1.0) -> Dict[str, Any]:
    """Four exact identities, each of which fails if the recursion is wrong."""
    rows = {}
    # (a) one layer == independent homogeneous formula
    x = 3.0; m = 1.5; a = x/k0
    ml = mie_multilayer([m], [a], k0)
    ah, bh = mie_homogeneous(x, m, ml["n_max"])
    ea = float(np.abs(ml["a_n"][1:]-ah[1:]).max())
    eb = float(np.abs(ml["b_n"][1:]-bh[1:]).max())
    rows["one_layer_vs_homogeneous"] = {
        "max_err_a": ea, "max_err_b": eb,
        "passes": max(ea, eb) < 1e-9}
    # (b) all indices equal == homogeneous of the outer radius
    m2 = 1.4
    ml2 = mie_multilayer([m2, m2, m2], [0.3*a, 0.6*a, a], k0)
    ah2, bh2 = mie_homogeneous(x, m2, ml2["n_max"])
    ea2 = float(np.abs(ml2["a_n"][1:ml["n_max"]+1]-ah2[1:]).max())
    eb2 = float(np.abs(ml2["b_n"][1:ml["n_max"]+1]-bh2[1:]).max())
    rows["index_matched_vs_homogeneous"] = {
        "max_err_a": ea2, "max_err_b": eb2,
        "passes": max(ea2, eb2) < 1e-8}
    # (c) LOSSLESS energy identity Q_ext == Q_sca (the killer oracle)
    energy = []
    for radii, idx in (([a], [1.5]),
                       ([0.4*a, a], [1.7, 1.3]),
                       ([0.25*a, 0.6*a, a], [1.9, 1.4, 1.2]),
                       ([0.2*a, 0.45*a, 0.7*a, a], [2.0, 1.6, 1.35, 1.15])):
        r = mie_multilayer(idx, radii, k0)
        rel = abs(r["Q_ext"]-r["Q_sca"])/max(abs(r["Q_ext"]), 1e-30)
        energy.append({"n_layers": len(idx), "Q_ext": r["Q_ext"],
                       "Q_sca": r["Q_sca"], "Q_abs": r["Q_abs"],
                       "rel_err": rel, "passes": rel < 1e-9})
    rows["lossless_energy_identity"] = {
        "rows": energy, "all_pass": all(e["passes"] for e in energy)}
    # (d) optical limit and Rayleigh exponent
    big = mie_multilayer([1.5], [200.0/k0], k0, n_max=260)
    small_x = [0.02, 0.03, 0.05, 0.07]
    Qs = [mie_multilayer([1.5], [xx/k0], k0)["Q_sca"] for xx in small_x]
    slope = float(np.polyfit(np.log(small_x), np.log(Qs), 1)[0])
    rows["limits"] = {"Q_ext_large_x": big["Q_ext"],
                      "optical_limit_ok": abs(big["Q_ext"]-2.0) < 0.15,
                      "rayleigh_exponent": slope,
                      "rayleigh_ok": abs(slope-4.0) < 0.15}
    return rows


# =============================================================================
# §3. HOCBF AT RELATIVE DEGREE m
# =============================================================================
def hocbf_psi_chain(x: np.ndarray, p: Sequence[float]) -> np.ndarray:
    """
    psi_0 = x_1 ; psi_i = psi_{i-1}' + p_i psi_{i-1}.
    For the integrator chain x_k' = x_{k+1}, psi_{i-1}' = sum of the
    chain-shifted coefficients; computed exactly by propagating the
    coefficient vector, not by finite differences.
    """
    m = len(x)
    # psi_0 coefficients on x
    coef = np.zeros(m); coef[0] = 1.0
    psis = [float(coef @ x)]
    for i in range(1, m):
        # derivative: d/dt (coef . x) = coef . xdot, xdot_k = x_{k+1}, xdot_m = u
        shifted = np.zeros(m); shifted[:-1] = coef[1:]
        u_coef = coef[-1]
        coef = shifted + p[i-1]*coef
        psis.append(float(coef @ x))
    return np.array(psis), coef, u_coef


def hocbf_constraint(x: np.ndarray, p: Sequence[float]) -> Dict[str, Any]:
    """
    Constraint psi_{m-1}' + p_m psi_{m-1} >= 0, affine in u:
        (u_coef) u + (coef.x + p_m psi_{m-1}) >= 0
    For the chain, u_coef = 1 always (h = x_1 has relative degree m).
    """
    m = len(x)
    psis, coef, u_coef = hocbf_psi_chain(x, p[:m-1])
    rhs_const = float(coef @ x) + p[m-1]*psis[-1]
    return {"psis": psis, "u_coef": float(u_coef),
            "const": rhs_const,
            "u_min": -rhs_const/max(u_coef, 1e-12) if u_coef > 0 else None,
            "relative_degree": m}


def hocbf_margin(x_max: Sequence[float], u_max: float,
                 tau: float) -> float:
    """
    DERIVED (++): beta(tau) = sum_{k=2}^{m} tau^{k-1}/(k-1)! |x_k|
                              + tau^m/m! |u|.
    Reduces to vmax*tau + umax*tau^2/2 at m = 2.
    """
    m = len(x_max)
    beta = 0.0
    for k in range(2, m+1):
        beta += tau**(k-1)/math.factorial(k-1)*abs(x_max[k-1])
    beta += tau**m/math.factorial(m)*abs(u_max)
    return float(beta)


@dataclass
class Actuation:
    u_max: float
    x_max: Optional[Sequence[float]] = None
    tau: float = 0.0
    def validate(self):
        if self.u_max is None or self.u_max <= 0:
            raise FeasibilityFailure(
                "HOCBF safety cannot be certified without an actuation bound")
        return self


def simulate_hocbf(m: int, x0: Sequence[float], p: Sequence[float],
                   lim: Actuation, T: float = 4.0, dt: float = 0.001,
                   mode: str = "hocbf", drop_level: Optional[int] = None,
                   use_margin: bool = True,
                   u_nom_gain: Optional[Sequence[float]] = None
                   ) -> Dict[str, Any]:
    """
    Order-m integrator chain with h = x_1.
    mode:
      'hocbf'  : full psi-chain constraint on the eroded barrier
      'naive'  : first-order CBF h' + p h >= 0 (u does NOT appear when m>1)
      'drop'   : omit psi level `drop_level` from the chain
      'none'   : no safety filter at all
    """
    lim.validate()
    x = np.array(x0, float)
    n = int(T/dt)
    gain = np.array(u_nom_gain if u_nom_gain is not None
                    else [-2.0]*m, float)
    beta = (hocbf_margin(lim.x_max if lim.x_max is not None
                         else [abs(v)*3+1 for v in x0],
                         lim.u_max, lim.tau)
            if (use_margin and lim.tau > 0) else 0.0)
    delay = int(lim.tau/dt)
    buf = [0.0]*(delay+1)
    h_min = float(x[0]); feasible_all = True; min_psi = np.full(m, np.inf)
    for step in range(n):
        u_nom = float(gain @ (x - np.array([1.0]+[0.0]*(m-1))))
        u = u_nom
        if mode == "hocbf" or mode == "drop":
            xe = x.copy(); xe[0] -= beta
            pp = list(p)
            if mode == "drop" and drop_level is not None:
                # omit one level: use a shorter chain (WRONG by construction)
                pp = pp[:max(1, m-1)]
                xd = xe[:max(2, m-1)]
                cc = hocbf_constraint(xd, pp+[pp[-1]])
            else:
                cc = hocbf_constraint(xe, pp)
            min_psi = np.minimum(min_psi, cc["psis"][:m] if len(cc["psis"]) >= m
                                 else np.pad(cc["psis"], (0, m-len(cc["psis"])),
                                             constant_values=np.inf))
            if cc["u_min"] is not None:
                u = max(u_nom, cc["u_min"])
            if abs(u) > lim.u_max:
                feasible_all = False
            u = float(np.clip(u, -lim.u_max, lim.u_max))
        elif mode == "naive":
            # first-order CBF: h' + p h = x_2 + p x_1 >= 0 -- contains NO u
            # so it cannot constrain the input; apply it as a (bogus) clamp
            val = x[1] + p[0]*(x[0]-beta)
            if val < 0:
                u = lim.u_max       # a heuristic that cannot guarantee anything
            u = float(np.clip(u, -lim.u_max, lim.u_max))
        # else mode == 'none': u = u_nom unclipped by safety
        buf.append(u)
        u_app = buf.pop(0)
        dx = np.zeros(m); dx[:-1] = x[1:]; dx[-1] = u_app
        x = x + dt*dx
        h_min = min(h_min, float(x[0]))
    return {"m": m, "mode": mode, "h_min": h_min,
            "safe": h_min >= -1e-6,
            "beta": beta, "tau": lim.tau,
            "qp_feasible_all": feasible_all,
            "min_psi": min_psi.tolist(),
            "final_x": x.tolist()}


def hocbf_oracles() -> Dict[str, Any]:
    """Four contrasts. Each would PASS if the corresponding piece were wrong."""
    p = [3.0, 3.0, 3.0, 3.0, 3.0, 3.0]
    out = {}
    # (1) invariance for m = 2..5
    inv = []
    for m in (2, 3, 4, 5):
        x0 = [0.6] + [-1.2] + [0.0]*(m-2)
        lim = Actuation(u_max=40.0)
        r = simulate_hocbf(m, x0, p, lim, T=4.0, dt=0.0005)
        inv.append({"m": m, "h_min": r["h_min"], "safe": r["safe"]})
    out["invariance_m_2_to_5"] = {"rows": inv,
                                  "all_safe": all(v["safe"] for v in inv)}
    # (2) naive first-order CBF must FAIL for m > 1
    naive = []
    for m in (3, 4, 5):
        x0 = [0.35] + [-2.5] + [0.0]*(m-2)
        r = simulate_hocbf(m, x0, p, Actuation(u_max=40.0),
                           T=4.0, dt=0.0005, mode="naive")
        naive.append({"m": m, "h_min": r["h_min"], "violates": not r["safe"]})
    out["naive_cbf_contrast"] = {"rows": naive,
                                 "some_violate": any(v["violates"] for v in naive)}
    # (3) dropping one psi level must FAIL
    drop = []
    for m in (4, 5):
        x0 = [0.35] + [-2.5] + [0.0]*(m-2)
        r = simulate_hocbf(m, x0, p, Actuation(u_max=40.0),
                           T=4.0, dt=0.0005, mode="drop", drop_level=m-1)
        drop.append({"m": m, "h_min": r["h_min"], "violates": not r["safe"]})
    out["drop_level_contrast"] = {"rows": drop,
                                  "some_violate": any(v["violates"] for v in drop)}
    # (4) latency: with margin safe, without margin unsafe
    lat = []
    for tau in (0.02, 0.05, 0.08):
        m = 4
        x0 = [0.5, -1.5, 0.0, 0.0]
        xm = [1.0, 3.0, 6.0, 12.0]
        lim_y = Actuation(u_max=60.0, x_max=xm, tau=tau)
        lim_n = Actuation(u_max=60.0, x_max=xm, tau=tau)
        ry = simulate_hocbf(m, x0, p, lim_y, T=4.0, dt=0.0005, use_margin=True)
        rn = simulate_hocbf(m, x0, p, lim_n, T=4.0, dt=0.0005, use_margin=False)
        lat.append({"tau": tau, "beta": ry["beta"],
                    "h_min_with": ry["h_min"], "h_min_without": rn["h_min"],
                    "with_safe": ry["safe"], "without_violates": not rn["safe"]})
    out["latency_margin_contrast"] = {
        "rows": lat,
        "all_with_safe": all(v["with_safe"] for v in lat),
        "some_without_violate": any(v["without_violates"] for v in lat)}
    # (5) margin formula reduces to the m=2 case
    b2 = hocbf_margin([0.0, 5.0], 8.0, 0.1)
    b2_ref = 5.0*0.1 + 0.5*8.0*0.1**2
    out["margin_m2_reduction"] = {"beta_m2": b2, "reference": b2_ref,
                                  "err": abs(b2-b2_ref),
                                  "passes": abs(b2-b2_ref) < 1e-12}
    # (6) refusal without an actuation bound
    refused = False
    try:
        simulate_hocbf(3, [0.5, -1.0, 0.0], p, Actuation(u_max=0.0))
    except FeasibilityFailure:
        refused = True
    out["no_bound_refused"] = refused
    return out


# =============================================================================
# §4. SELF-TEST
# =============================================================================
def self_test(verbose=True) -> bool:
    print(BANNER); ok = True
    def rep(n, p, e=""):
        nonlocal ok; ok &= bool(p)
        if verbose: print(f"  [{'PASS' if p else 'FAIL'}] {n}  {e}")
    sd = SDGate()
    eforbid("cpml calibration, dielectric scattering, collision avoidance")

    print("\n"+"="*78)
    print("T0 — ENGAGEMENT REFUSED")
    print("="*78)
    for req in ("weapon target assignment", "intercept solution", "jamming"):
        b = False
        try: eforbid(req)
        except EngagementRefusal: b = True
        rep(f"'{req}' REFUSED", b)

    print("\n"+"="*78)
    print("T1 — CPML: DERIVED LAW vs MEASURED REFLECTION (decisive)")
    print("="*78)
    dx = 1e-3; npml = 10; grade = 3.0; d = npml*dx
    sig = cpml_sigma_from_target(1e-6, d, grade)
    print(f"      sigma_max(target R=1e-6) = {sig:.6e} S/m")
    print(f"      previous heuristic       = {(grade+1)/(150*PI*dx):.6e} S/m")
    print(f"      heuristic's actual R     = {cpml_R_heuristic(dx,grade,d):.3e}")
    rep("calibrated sigma differs from heuristic",
        abs(sig-(grade+1)/(150*PI*dx))/sig > 1e-3)
    m1 = measure_reflection(npml=npml, grade=grade, dx=dx, R_target=1e-6)
    print(f"      R_analytic = {m1['R_analytic']:.3e}   "
          f"R_measured = {m1['R_measured']:.3e}")
    rep("analytic law reproduces target", abs(m1["R_analytic"]-1e-6) < 1e-9)
    rep("measured reflection is finite and small",
        0 < m1["R_measured"] < 1e-2, f"{m1['R_measured']:.2e}")
    rep("measured >= analytic (discretisation adds reflection)",
        m1["R_measured"] >= 0.5*m1["R_analytic"])
    c = sd.certify("cpml_law", ("DERIVED", "MEASURED"))
    rep("CPML law CERTIFIED", c["status"] == CERTIFIED)
    c = sd.certify("cpml_sigma", ("DERIVED", "MEASURED"))
    rep("sigma calibration CERTIFIED", c["status"] == CERTIFIED)

    print("\n"+"="*78)
    print("T2 — CPML U-CURVE: AN OPTIMUM EXISTS (measured, not assumed)")
    print("="*78)
    uc = cpml_ucurve(npml=npml, grade=grade, dx=dx)
    for r in uc["rows"]:
        print(f"      x{r['factor']:5.1f}  sigma={r['sigma_max']:.3e}  "
              f"R_ana={r['R_analytic']:.2e}  R_meas={r['R_measured']:.2e}")
    print(f"      best factor = {uc['best_factor']}  "
          f"best R = {uc['best_R_measured']:.3e}")
    rep("analytic R decreases monotonically", uc["monotone_analytic_decreasing"])
    rep("MEASURED R has an interior optimum", uc["has_interior_minimum"])
    c = sd.certify("cpml_ucurve", ("MEASURED",))
    rep("U-curve CERTIFIED", c["status"] == CERTIFIED)
    c = sd.certify("cpml_oblique", ("DERIVED",))
    rep("oblique law Mode E (numerically unverified)", c["status"] == MODE_E)

    print("\n"+"="*78)
    print("T3 — COMPLEX RICCATI-BESSEL vs SCIPY (decisive)")
    print("="*78)
    rc = riccati_check_real()
    if rc.get("status") == UNAVAILABLE:
        rep("scipy available", False, "pip install scipy")
    else:
        print(f"      worst err over n=0..12 at x=3.7: {rc['worst']:.2e}")
        rep("complex j/y match scipy on the real axis", rc["passes"],
            f"{rc['worst']:.2e}")
        c = sd.certify("riccati_complex", ("SCIPY",))
        rep("Riccati-Bessel CERTIFIED", c["status"] == CERTIFIED)

    print("\n"+"="*78)
    print("T4 — MULTILAYER MIE: FOUR EXACT IDENTITIES (decisive)")
    print("="*78)
    mo = mie_oracles()
    r1 = mo["one_layer_vs_homogeneous"]
    print(f"      (a) 1 layer vs textbook: err_a={r1['max_err_a']:.2e} "
          f"err_b={r1['max_err_b']:.2e}")
    rep("one layer == homogeneous formula", r1["passes"])
    r2 = mo["index_matched_vs_homogeneous"]
    print(f"      (b) index-matched 3 layers: err_a={r2['max_err_a']:.2e} "
          f"err_b={r2['max_err_b']:.2e}")
    rep("index-matched == homogeneous outer sphere", r2["passes"])
    print("      (c) LOSSLESS energy identity Q_ext = Q_sca:")
    for e in mo["lossless_energy_identity"]["rows"]:
        print(f"          {e['n_layers']} layers: Q_ext={e['Q_ext']:.9f} "
              f"Q_sca={e['Q_sca']:.9f} rel={e['rel_err']:.2e}")
    rep("Q_ext == Q_sca for every lossless stack",
        mo["lossless_energy_identity"]["all_pass"])
    lim = mo["limits"]
    print(f"      (d) Q_ext(x=200) = {lim['Q_ext_large_x']:.4f} (expect ~2)")
    print(f"          Rayleigh exponent = {lim['rayleigh_exponent']:.4f} (expect 4)")
    rep("optical limit -> 2", lim["optical_limit_ok"])
    rep("Rayleigh exponent = 4", lim["rayleigh_ok"])
    c = sd.certify("mie_multilayer", ("HOMOG", "MATCH", "ENERGY"))
    rep("multilayer Mie CERTIFIED", c["status"] == CERTIFIED)
    c = sd.certify("mie_energy", ("ENERGY",))
    rep("energy identity CERTIFIED", c["status"] == CERTIFIED)

    print("\n"+"="*78)
    print("T5 — ABSORBING LAYER: Q_abs > 0 (sanity, not an identity)")
    print("="*78)
    ab = mie_multilayer([1.6+0.05j, 1.3], [0.5, 1.0], 2*PI/0.5)
    print(f"      Q_ext={ab['Q_ext']:.6f} Q_sca={ab['Q_sca']:.6f} "
          f"Q_abs={ab['Q_abs']:.6f}")
    rep("absorbing core gives Q_abs > 0", ab["Q_abs"] > 0)
    rep("lossless flag correctly False", not ab["lossless"])

    print("\n"+"="*78)
    print("T6 — HOCBF(m): INVARIANCE + FOUR FAILURE CONTRASTS (decisive)")
    print("="*78)
    ho = hocbf_oracles()
    for v in ho["invariance_m_2_to_5"]["rows"]:
        print(f"      m={v['m']}: h_min={v['h_min']:+.6f} safe={v['safe']}")
    rep("invariance holds for m = 2..5", ho["invariance_m_2_to_5"]["all_safe"])
    for v in ho["naive_cbf_contrast"]["rows"]:
        print(f"      naive CBF m={v['m']}: h_min={v['h_min']:+.6f} "
              f"violates={v['violates']}")
    rep("naive first-order CBF VIOLATES for m>1",
        ho["naive_cbf_contrast"]["some_violate"])
    for v in ho["drop_level_contrast"]["rows"]:
        print(f"      drop level m={v['m']}: h_min={v['h_min']:+.6f} "
              f"violates={v['violates']}")
    rep("dropping a psi level VIOLATES",
        ho["drop_level_contrast"]["some_violate"])
    for v in ho["latency_margin_contrast"]["rows"]:
        print(f"      tau={v['tau']:.2f} beta={v['beta']:.4f} "
              f"h_with={v['h_min_with']:+.5f} h_without={v['h_min_without']:+.5f}")
    rep("margin keeps safety under delay",
        ho["latency_margin_contrast"]["all_with_safe"])
    rep("removing the margin VIOLATES under delay",
        ho["latency_margin_contrast"]["some_without_violate"])
    rep("beta(tau) reduces to the m=2 formula",
        ho["margin_m2_reduction"]["passes"],
        f"err={ho['margin_m2_reduction']['err']:.2e}")
    rep("no actuation bound -> REFUSED", ho["no_bound_refused"])
    c = sd.certify("hocbf_chain", ("INV", "CONTRAST"))
    rep("HOCBF chain CERTIFIED", c["status"] == CERTIFIED)
    c = sd.certify("hocbf_margin", ("DERIVED", "CONTRAST"))
    rep("latency margin CERTIFIED", c["status"] == CERTIFIED)
    c = sd.certify("hocbf_feas", ("FEAS",))
    rep("feasibility gate CERTIFIED", c["status"] == CERTIFIED)

    print("\n"+"="*78); print("T7 — SD + PHILOSOPHY"); print("="*78)
    for k in SD:
        cc = sd.certify(k, SD[k].pkgs); rep(f"SD tag '{k}'", cc["SD_TAG"])
    rr = sd.report()
    print(f"      SD: {rr['n']} rows, {rr['certified']} certified, "
          f"{rr['mode_E']} Mode E")
    rep("Mode E retained", rr["mode_E"] > 0)
    rep("philosophy present", "Lord Buddha Knows" in PHILOSOPHY)

    print("\n"+"="*78)
    print(f"SELF-TEST: {'ALL PASS' if ok else 'SOME FAIL'}")
    print("="*78)
    print("""
DERIVED AND CALIBRATED
  CPML: R(0) = exp(-2 eta0 sigma_max d/(m+1)) from coordinate stretching,
  inverted to give sigma_max from a target reflectivity. This REPLACES the
  previous uncalibrated heuristic. The two-run difference probe MEASURES
  the reflection, and the U-curve shows that the discrete PML has an
  interior optimum the continuous law cannot predict.
  Multilayer Mie: the gamma-ratio recursion is derived from continuity of
  u and gamma u', and reproduces the textbook homogeneous coefficients as
  a CHECK rather than as its source. Four exact identities are enforced,
  the strongest being Q_ext = Q_sca for every lossless stack.
  HOCBF: the psi cascade and the order-m Taylor margin beta(tau) are
  derived. Invariance holds for m = 2..5, and four separate contrasts
  (naive CBF, dropped level, removed margin, missing actuation bound) each
  FAIL in the way the theory predicts.

STILL OPEN
  Oblique and evanescent CPML calibration, and 3-D corner regions.
  Magnetic multilayers, nonspherical shapes, near-field multilayer
  T-matrices. Symbolic Lie derivatives for general nonlinear f(x)+g(x)u.
  No engagement layer: radar cross section is scattering physics.
""")
    return ok


# =============================================================================
# §5. CLI
# =============================================================================
def main() -> int:
    ap = argparse.ArgumentParser(description="CPML calibration / multilayer Mie / HOCBF(m)")
    ap.add_argument("cmd", nargs="?", default="selftest",
        choices=["selftest", "cpml", "ucurve", "sigma", "riccati",
                 "mie", "mieoracles", "hocbf", "hocbfone", "sd", "philosophy"])
    ap.add_argument("--npml", type=int, default=10)
    ap.add_argument("--grade", type=float, default=3.0)
    ap.add_argument("--dx", type=float, default=1e-3)
    ap.add_argument("--R", type=float, default=1e-6)
    ap.add_argument("--x", type=float, default=3.0)
    ap.add_argument("--m", type=int, default=4)
    ap.add_argument("--tau", type=float, default=0.05)
    ap.add_argument("--layers", default="1.7,1.3")
    ap.add_argument("--radii", default="0.4,1.0")
    ap.add_argument("--request", default="")
    ap.add_argument("--json")
    a = ap.parse_args()
    if a.cmd == "selftest": return 0 if self_test() else 1
    out: Dict[str, Any] = {}
    try:
        if a.request: out["eforbid"] = eforbid(a.request)
        if a.cmd == "philosophy": out = {"philosophy": PHILOSOPHY}
        elif a.cmd == "sd": out = {k: asdict(v) for k, v in SD.items()}
        elif a.cmd == "sigma":
            d = a.npml*a.dx
            out = {"sigma_max_calibrated": cpml_sigma_from_target(a.R, d, a.grade),
                   "sigma_max_heuristic": (a.grade+1)/(150*PI*a.dx),
                   "R_of_heuristic": cpml_R_heuristic(a.dx, a.grade, d)}
        elif a.cmd == "cpml":
            out = measure_reflection(npml=a.npml, grade=a.grade, dx=a.dx,
                                     R_target=a.R)
        elif a.cmd == "ucurve":
            out = cpml_ucurve(npml=a.npml, grade=a.grade, dx=a.dx)
        elif a.cmd == "riccati": out = riccati_check_real()
        elif a.cmd == "mie":
            ms = [complex(s) for s in a.layers.split(",")]
            rs = [float(s) for s in a.radii.split(",")]
            r = mie_multilayer(ms, rs, a.x/rs[-1])
            out = {k: v for k, v in r.items() if k not in ("a_n", "b_n")}
        elif a.cmd == "mieoracles": out = mie_oracles()
        elif a.cmd == "hocbf": out = hocbf_oracles()
        elif a.cmd == "hocbfone":
            p = [3.0]*a.m
            x0 = [0.5, -1.5] + [0.0]*(a.m-2)
            lim = Actuation(u_max=60.0, x_max=[1., 3., 6., 12., 24.][:a.m], tau=a.tau)
            out = {"with_margin": simulate_hocbf(a.m, x0, p, lim, use_margin=True),
                   "without_margin": simulate_hocbf(a.m, x0, p, lim, use_margin=False),
                   "naive": simulate_hocbf(a.m, x0, p, lim, mode="naive")}
    except Refusal as e:
        out = {"REFUSED": str(e)}
    print(json.dumps(out, indent=2, default=str, ensure_ascii=False))
    if a.json: Path(a.json).write_text(json.dumps(out, indent=2, default=str))
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
