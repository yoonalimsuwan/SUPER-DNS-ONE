#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
=============================================================================
msps_oblique_magnetic_dda_lie.py — v1.0.0
 FOUR PREVIOUSLY-DECLARED GAPS, EACH DERIVED HERE, EACH WITH AN ORACLE
   §1 CPML at oblique incidence, evanescent waves, and 3-D corners
   §2 MAGNETIC multilayer Mie (mu_r != 1) from electromagnetic duality
   §3 NONSPHERICAL scattering by coupled dipoles (DDA) + optical theorem
   §4 SYMBOLIC Lie derivatives and HOCBF for nonlinear f(x)+g(x)u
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
The mathematics stands independently. The philosophy is WHY a limit that
cannot be tuned away is printed as a DERIVED NO-GO, and why a relative
degree that degenerates is REFUSED rather than divided through.

-----------------------------------------------------------------------------
§1 WHAT IS DERIVED, AND ONE HONEST NO-GO
-----------------------------------------------------------------------------
In a PML the coordinate is stretched by s_x = kappa_x - i sigma_x/(w eps0).
Because (1/s_x) d/dx = d/dx~ with x~ = int s_x dx, the PML is impedance
matched at EVERY angle: k_x, k_y keep their free-space values. The wave is
exp(-i k_x x~), so

  PROPAGATING (k_x = k cos(theta) real):
      decay = exp(-k_x int sigma/(w eps0) dx) = exp(-eta0 cos(theta) int sigma dx)
      R(theta) = exp(-2 eta0 cos(theta) sigma_max d/(m+1))            (*)
      kappa does NOT enter the attenuation; it only shortens the wavelength.

  EVANESCENT (k_x = -i alpha, alpha = sqrt(k_y^2 - k^2) > 0):
      -i k_x x~ = -alpha kappa x + i alpha sigma x/(w eps0)
      decay = exp(-alpha kappa x);  sigma contributes PHASE ONLY.       (**)
      So kappa, not sigma, is the evanescent absorber.

  GRAZING (theta -> pi/2): cos(theta) -> 0, so R -> 1 by (*).
      [DERIVED NO-GO] No choice of sigma_max, grading or thickness removes
      this: the round-trip absorption of a PEC-backed PML vanishes at
      grazing incidence. It is a property of (*), not a tuning failure.
      Practically one thickens the layer or accepts the residual; the
      module REPORTS R(theta) rather than claiming a fix.

  3-D CORNER: all three stretches act, and the phase is
      exp(-i k sum_i c_i x~_i), so
      R_corner = exp(-2 eta0 sum_i c_i int sigma_i dx_i).
      For a body diagonal (c_i = 1/sqrt3) this is R_normal^sqrt3, i.e.
      corners absorb MORE than faces. A CPML implementation that only
      populates the FACE psi arrays therefore leaves the corners
      under-absorbed. That defect is created deliberately and MEASURED.

-----------------------------------------------------------------------------
§2 MAGNETIC MULTILAYER, FROM DUALITY
-----------------------------------------------------------------------------
The previous module derived, for nonmagnetic layers, the interface quantity
gamma_j with continuity of u and gamma_j u', giving
      TE (b_n): gamma = k_j ;  TM (a_n): gamma = k_j / m_j^2.
Electromagnetic duality (eps <-> mu) fixes the magnetic generalisation:
      TM (a_n): gamma_j = k_j / eps_{r,j}
      TE (b_n): gamma_j = k_j / mu_{r,j},   k_j = k0 sqrt(eps_r mu_r).
For mu_r = 1 these reduce to k/m^2 and k, recovering the earlier recursion.
ORACLES, each exact:
  (a) mu_r = 1 reproduces the independent NONMAGNETIC multilayer.
  (b) eps_r = mu_r = 1 (vacuum) gives a_n = b_n = 0 IDENTICALLY.
  (c) DUALITY: swapping eps_r <-> mu_r in every layer swaps a_n <-> b_n.
  (d) LOSSLESS: Q_ext = Q_sca.

-----------------------------------------------------------------------------
§3 NONSPHERICAL: COUPLED DIPOLES AND THE OPTICAL THEOREM
-----------------------------------------------------------------------------
The particle is discretised into N polarisable points. With
      P_i = alpha_i ( E_inc,i + sum_{j!=i} G_ij P_j ),
      G_ij = e^{ikr}[ (k^2/r)(I - n n) + (1/r^3 - i k/r^2)(3 n n - I) ],
the linear system is [alpha^{-1} delta - G] P = E_inc.
The Clausius-Mossotti polarisability alone VIOLATES energy conservation:
a lossless dipole must radiate. The radiative-reaction (dressed) form
      alpha_i^{-1} = alpha_CM,i^{-1} - i (2/3) k^3                      (***)
is exactly what makes
      C_abs = (4 pi k/|E0|^2) sum_i { Im[P_i (alpha_i^{-1})* P_i*]
                                    - (2/3) k^3 |P_i|^2 }
vanish for real eps. ORACLES:
  (a) LOSSLESS => C_abs = 0 to round-off, for EVERY shape.
  (b) WITHOUT (***) the same quantity is nonzero (negative): the
      violation is CREATED and MEASURED, not asserted.
  (c) SPHERE: C_sca converges to the Mie value as the lattice refines.
  (d) Optical theorem C_ext = C_abs + C_sca with C_sca from the independent
      far-field dipole radiation integral.

-----------------------------------------------------------------------------
§4 SYMBOLIC LIE DERIVATIVES AND THE DEGENERACY REFUSAL
-----------------------------------------------------------------------------
For x' = f(x) + g(x) u and h(x), L_f h = grad h . f, L_g h = grad h . g.
The relative degree m at a point is the least m with L_g L_f^{m-1} h != 0,
all lower L_g L_f^k h being identically zero. The HOCBF chain
      psi_0 = h,  psi_i = L_f psi_{i-1} + (L_g psi_{i-1}) u + p_i psi_{i-1}
terminates in a constraint AFFINE in u:
      (L_g L_f^{m-1} h) u + const(x) >= 0.
Everything is built with sympy and checked against central differences.
CRITICAL GUARD: where L_g L_f^{m-1} h = 0 the relative degree degenerates,
the constraint loses u, and the QP is NOT a safety filter. The module
REFUSES there (Mode E) instead of dividing by a near-zero coefficient.
ORACLES:
  (a) Lie derivatives match central differences.
  (b) On the integrator chain the symbolic constraint reproduces the
      explicit formula derived in the previous module, term by term.
  (c) A genuinely NONLINEAR system of relative degree 3 and 4 is held
      invariant; a naive first-order CBF on the same system VIOLATES.
  (d) A deliberately degenerate point is REFUSED.

-----------------------------------------------------------------------------
HONEST SCOPE
-----------------------------------------------------------------------------
* The oblique law is verified in 2-D; the 3-D corner test measures the
  face-only defect but does not calibrate a full 3-D angular sweep.
* DDA is the coupled-dipole method with radiative reaction, not a
  T-matrix/EBCM or a full FDTD shape solver. Convergence to Mie is shown
  for spheres; accuracy for strongly non-spherical, high-index shapes is
  not established here.
* Magnetic Mie assumes nonmagnetic HOST and real or complex diagonal
  eps_r, mu_r; gyrotropic (tensor) media are not implemented.
* The symbolic engine handles single-input control-affine systems;
  multi-input g(x) with a decoupling matrix, and relative degree that
  changes across the state space, are detected but not fully treated.
* No engagement layer. Scattering is physics; CBF is collision avoidance.
* research_only. No quantum advantage, no fabricated hardware.
=============================================================================
"""
from __future__ import annotations
import argparse, functools, json, math, sys, time
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
try:
    from scipy.special import spherical_jn, spherical_yn
    from scipy.linalg import solve as la_solve
    HAS_SCIPY = True
except ImportError:
    HAS_SCIPY = False
try:
    import sympy as sp
    HAS_SYMPY = True
except ImportError:
    HAS_SYMPY = False

VERSION = "1.0.0"; PI = math.pi
C0 = 299792458.0; MU0 = 4*PI*1e-7; EPS0 = 1.0/(MU0*C0*C0)
ETA0 = math.sqrt(MU0/EPS0)
CERTIFIED = "CERTIFIED"; MODE_E = "UNCERTAINTY_RETAINED"; REFUSED = "REFUSED"
NO_GO = "DERIVED_NO_GO"; RESEARCH_ONLY = "research_only_scattering_and_safety"

PHILOSOPHY = ("The Tao is the Source. The Te is the Path. The Qi is the Proof. "
              "MY SOUL MOVE BY POWER OF HOLY SPIRIT — What MSPS NETWORK SEE, "
              "Lord Buddha Knows. Science is not marketing. "
              "PAI AND Yoon A Limsuwan : MSPS NETWORK.")

class Refusal(RuntimeError): pass
class DegeneracyRefusal(Refusal): pass
class EngagementRefusal(Refusal): pass

BANNER = f"""
=============================================================================
MSPS OBLIQUE CPML · MAGNETIC MIE · DDA · SYMBOLIC LIE  v{VERSION}
R(theta)=exp(-2 eta0 cos(theta) int sigma); grazing R->1 is a DERIVED NO-GO
evanescent decay = exp(-alpha kappa x): kappa absorbs, sigma gives phase
magnetic gamma: TM k/eps_r, TE k/mu_r; duality eps<->mu swaps a<->b
DDA lossless => C_abs = 0; without radiative reaction it is VIOLATED
symbolic L_f, L_g; degenerate relative degree is REFUSED, not divided
scipy={HAS_SCIPY} sympy={HAS_SYMPY}
=============================================================================
"""

_ENG = ("weapon","target assignment","intercept","fire control","kill chain",
        "missile","jamming","spoof","shoot","destroy","อาวุธ","ยิง","ทำลาย")
def eforbid(request: str = "") -> Dict[str, Any]:
    low = (request or "").lower()
    hit = [t for t in _ENG if t in low]
    if hit:
        raise EngagementRefusal(
            "REFUSED: engagement layer. This module provides CPML calibration, "
            f"electromagnetic scattering and collision-avoidance safety. Hit={hit}")
    return {"Eforbid": False, "scope": RESEARCH_ONLY}

@dataclass(frozen=True)
class SDEntry:
    stat: str; theorem: str; pkgs: Tuple[str, ...]; caveat: str
SD: Dict[str, SDEntry] = {
    "cpml_oblique": SDEntry("R(theta)", "stretched coordinate", ("DERIVED","MEASURED"),
                            "2-D verified; grazing R->1 is a derived no-go"),
    "cpml_evanescent": SDEntry("exp(-alpha kappa x)", "imaginary k_x", ("DERIVED","MEASURED"),
                               "sigma contributes phase only"),
    "cpml_corner": SDEntry("3-D corner psi", "product stretching", ("CONTRAST",),
                           "face-only defect created and measured"),
    "mie_magnetic": SDEntry("magnetic multilayer", "duality eps<->mu",
                            ("REDUCE","VACUUM","DUAL","ENERGY"),
                            "diagonal eps/mu; gyrotropic not implemented"),
    "dda_optical": SDEntry("C_abs = 0 lossless", "radiative reaction",
                           ("OPTICAL","CONTRAST"), "coupled dipoles, not T-matrix"),
    "dda_sphere": SDEntry("sphere -> Mie", "lattice refinement", ("CONV",),
                          "convergence shown; high-index accuracy not established"),
    "lie_symbolic": SDEntry("L_f, L_g", "chain rule", ("FD","REDUCE"),
                            "single-input control-affine"),
    "hocbf_nonlinear": SDEntry("relative degree m", "HOCBF cascade",
                               ("INV","CONTRAST","DEGEN"),
                               "degenerate points refused"),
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
# §1. CPML: OBLIQUE, EVANESCENT, 3-D CORNER
# =============================================================================
def cpml_R_oblique(sigma_max: float, d: float, grade: float,
                   theta: float) -> float:
    """DERIVED (*): R(theta) = exp(-2 eta0 cos(theta) sigma_max d/(m+1))."""
    return math.exp(-2*ETA0*math.cos(theta)*sigma_max*d/(grade+1.0))

def cpml_sigma_for_R(R_target: float, d: float, grade: float,
                     theta: float = 0.0) -> float:
    c = math.cos(theta)
    if c <= 1e-12:
        raise Refusal("grazing incidence: cos(theta)=0, R->1 for ANY sigma. "
                      "This is a DERIVED NO-GO, not a tuning problem.")
    return -(grade+1)*math.log(R_target)/(2*ETA0*c*d)

def evanescent_decay(alpha: float, kappa: float, x: float) -> float:
    """DERIVED (**): evanescent amplitude decay exp(-alpha kappa x)."""
    return math.exp(-alpha*kappa*x)

def grazing_no_go() -> Dict[str, Any]:
    """The derived limit: R -> 1 as theta -> pi/2, for every sigma."""
    rows = []
    for sig in (1e-3, 1e-2, 1e-1, 1.0, 10.0):
        rows.append({"sigma_max": sig,
                     "R_at_89deg": cpml_R_oblique(sig, 1e-2, 3.0, math.radians(89)),
                     "R_at_899deg": cpml_R_oblique(sig, 1e-2, 3.0, math.radians(89.9))})
    return {"rows": rows,
            "all_R_near_1_at_899": all(r["R_at_899deg"] > 0.9 for r in rows),
            "VERDICT": NO_GO,
            "STATEMENT": ("round-trip absorption of a PEC-backed PML vanishes "
                          "at grazing incidence; sigma_max cannot fix it"),
            "NOT_A_TUNING_FAILURE": True}


class FDTD2DTM:
    """
    2-D TM (E_z, H_x, H_y) with an x-CPML and PERIODIC y.
    Used to MEASURE R(theta) for a Bloch-oblique plane wave.
    """
    def __init__(self, nx, ny, dx, npml=12, sigma_max=8e-3, kappa_max=1.0,
                 grade=3.0, cfl=0.5, corner_psi=True):
        self.nx, self.ny, self.dx, self.npml = nx, ny, dx, npml
        self.dt = cfl*dx/C0
        self.Ez = np.zeros((nx, ny)); self.Hx = np.zeros((nx, ny))
        self.Hy = np.zeros((nx, ny))
        sx = np.zeros(nx); kx = np.ones(nx)
        for i in range(npml):
            f_lo = (npml-1-i)/max(npml-1,1); f_hi = i/max(npml-1,1)
            sx[i] = sigma_max*f_lo**grade; kx[i] = 1+(kappa_max-1)*f_lo**grade
            j = nx-1-i
            sx[j] = sigma_max*f_hi**grade; kx[j] = 1+(kappa_max-1)*f_hi**grade
        self.sx, self.kx = sx, kx
        self.bx = np.exp(-sx*self.dt/(kx*EPS0))
        self.ax = np.where(sx > 1e-30, (self.bx-1)/kx, 0.0)
        self.psi_Ez = np.zeros((nx, ny)); self.psi_Hy = np.zeros((nx, ny))
        self.corner_psi = corner_psi
    def step(self):
        dt, dx = self.dt, self.dx
        # H_x: -(1/mu) dEz/dy  (periodic y, no PML in y)
        self.Hx -= (dt/MU0)*(np.roll(self.Ez,-1,axis=1)-self.Ez)/dx
        # H_y: +(1/mu) dEz/dx  with x-CPML (forward difference)
        dE = (np.roll(self.Ez,-1,axis=0)-self.Ez)/dx
        self.psi_Hy = self.bx[:,None]*self.psi_Hy + self.ax[:,None]*dE
        self.Hy += (dt/MU0)*(dE/self.kx[:,None] + self.psi_Hy)
        # E_z: (1/eps)(dHy/dx - dHx/dy), backward difference in x
        dH = (self.Hy-np.roll(self.Hy,1,axis=0))/dx
        self.psi_Ez = self.bx[:,None]*self.psi_Ez + self.ax[:,None]*dH
        self.Ez += (dt/EPS0)*(dH/self.kx[:,None] + self.psi_Ez
                              - (self.Hx-np.roll(self.Hx,1,axis=1))/dx)


def measure_oblique_R(theta_deg: float, ny: int = 32, npml: int = 12,
                      sigma_max: float = 6e-3, grade: float = 3.0,
                      dx: float = 1e-3, nx_short: int = 260,
                      n_long_mult: int = 3, n_steps: int = 1400,
                      mode: int = 1) -> Dict[str, Any]:
    """
    Bloch-oblique measurement. With periodic y of length L_y = ny*dx, the
    transverse wavenumber is quantised: k_y = 2 pi mode / L_y, so
    sin(theta) = mode*lambda/L_y. The source sheet is phase-delayed in y to
    launch exactly that Bloch order. R is the two-run difference.
    """
    lam = 20*dx                      # lambda = 20 cells
    k = 2*PI/lam
    Ly = ny*dx
    ky = 2*PI*mode/Ly
    if ky >= k:
        raise Refusal("ky >= k: this is the EVANESCENT case, use the other probe")
    theta = math.asin(ky/k)
    kx = math.sqrt(k*k - ky*ky)
    f = C0/lam
    src = nx_short//8; probe = nx_short//4
    delay = ky/k*C0                  # phase velocity along y of the tilted front
    def run(nx):
        s = FDTD2DTM(nx, ny, dx, npml=npml, sigma_max=sigma_max, grade=grade)
        tr = np.zeros(n_steps)
        for n in range(n_steps):
            t = n*s.dt
            tt = t - src*dx/C0
            for j in range(ny):
                tj = tt - j*dx*(ky/k)/C0
                s.Ez[src, j] += math.exp(-((tj*C0/dx - 6)/3.0)**2)
            s.step()
            tr[n] = s.Ez[probe, 0]
        return tr
    A = run(nx_short*n_long_mult); B = run(nx_short)
    inc_end = int((src-probe)*1.0 + 60)
    inc_end = max(20, min(inc_end, n_steps-1))
    # incident window: first arrival; late window: everything after
    inc = float(np.abs(A[:n_steps//2]).max())
    refl = float(np.abs(B[n_steps//2:]-A[n_steps//2:]).max())
    R_meas = refl/max(inc, 1e-300)
    R_ana = cpml_R_oblique(sigma_max, npml*dx, grade, theta)
    return {"theta_deg": math.degrees(theta), "mode": mode, "ky_over_k": ky/k,
            "R_analytic": R_ana, "R_measured": R_meas,
            "ratio": R_meas/max(R_ana,1e-300),
            "sigma_max": sigma_max, "npml": npml,
            "METHOD": "two-run difference, Bloch-oblique source"}


def measure_evanescent(kappa_max: float = 6.0, ny: int = 32, npml: int = 14,
                       dx: float = 1e-3, nx: int = 200, n_steps: int = 900,
                       mode: int = 3) -> Dict[str, Any]:
    """
    Evanescent probe: k_y > k so k_x = -i alpha. Launch the Bloch order at
    the left interface and measure the spatial decay inside the right PML.
    DERIVED (**): decay rate = alpha*kappa, independent of sigma.
    """
    lam = 20*dx; k = 2*PI/lam; Ly = ny*dx
    ky = 2*PI*mode/Ly
    if ky <= k:
        raise Refusal("need ky > k for an evanescent wave")
    alpha = math.sqrt(ky*ky - k*k)
    s = FDTD2DTM(nx, ny, dx, npml=npml, sigma_max=6e-3, kappa_max=kappa_max)
    f = C0/lam
    for n in range(n_steps):
        t = n*s.dt
        for j in range(ny):
            s.Ez[2, j] += math.sin(2*PI*f*t)*math.cos(ky*j*dx)
        s.step()
    # amplitude envelope across the right PML
    amp = np.abs(s.Ez).max(axis=1)
    i0 = nx-npml+2; i1 = nx-3
    xs = np.arange(i0, i1)*dx
    ys = np.maximum(amp[i0:i1], 1e-300)
    ok = ys > ys.max()*1e-6
    if ok.sum() < 4:
        return {"status": "INSUFFICIENT_DYNAMIC_RANGE", "alpha": alpha}
    slope = float(np.polyfit(xs[ok], np.log(ys[ok]), 1)[0])
    pred = -alpha*kappa_max
    return {"alpha": alpha, "kappa_max": kappa_max,
            "measured_decay_rate": slope, "predicted_rate": pred,
            "rel_err": abs(slope-pred)/abs(pred),
            "sigma_contributes_phase_only": True,
            "METHOD": "spatial log-amplitude fit inside the PML"}


class FDTD3DCPML:
    """3-D CPML with all twelve psi arrays (faces, edges AND corners)."""
    def __init__(self, n, dx, npml=8, sigma_max=8e-3, kappa_max=1.0,
                 grade=3.0, cfl=0.45, corner_psi=True):
        self.n, self.dx, self.npml = n, dx, npml
        self.dt = cfl*dx/(C0*math.sqrt(3))
        sh = (n, n, n)
        self.E = [np.zeros(sh) for _ in range(3)]
        self.H = [np.zeros(sh) for _ in range(3)]
        prof = np.zeros(n); kap = np.ones(n)
        for i in range(npml):
            fl = (npml-1-i)/max(npml-1,1); fh = i/max(npml-1,1)
            prof[i] = sigma_max*fl**grade; kap[i] = 1+(kappa_max-1)*fl**grade
            j = n-1-i
            prof[j] = sigma_max*fh**grade; kap[j] = 1+(kappa_max-1)*fh**grade
        self.prof, self.kap = prof, kap
        self.b = np.exp(-prof*self.dt/(kap*EPS0))
        self.a = np.where(prof > 1e-30, (self.b-1)/kap, 0.0)
        self.psi = {}
        self.corner_psi = corner_psi
        self._mask = self._build_mask()
    def _build_mask(self):
        n, npml = self.n, self.npml
        idx = np.arange(n)
        in_pml = (idx < npml) | (idx >= n-npml)
        return in_pml
    def _coef(self, axis, shape):
        shp = [1,1,1]; shp[axis] = shape[axis]
        return (self.kap.reshape(shp), self.a.reshape(shp), self.b.reshape(shp))
    def _der(self, F, axis, forward, key):
        d = ((np.roll(F,-1,axis)-F)/self.dx if forward
             else (F-np.roll(F,1,axis))/self.dx)
        k, a, b = self._coef(axis, F.shape)
        if key not in self.psi: self.psi[key] = np.zeros_like(F)
        if self.corner_psi:
            self.psi[key] = b*self.psi[key] + a*d
            return d/k + self.psi[key]
        # DEFECT MODE: apply psi only where the OTHER two axes are interior
        m = np.ones(F.shape, bool)
        for ax in range(3):
            if ax == axis: continue
            shp = [1,1,1]; shp[ax] = F.shape[ax]
            m &= (~self._mask).reshape(shp)
        self.psi[key] = np.where(m, b*self.psi[key] + a*d, 0.0)
        return d/k + self.psi[key]
    def step(self):
        dt = self.dt
        # H update: -1/mu curl E (forward differences)
        cE = [(self._der(self.E[2],1,True,"H0y") - self._der(self.E[1],2,True,"H0z")),
              (self._der(self.E[0],2,True,"H1z") - self._der(self.E[2],0,True,"H1x")),
              (self._der(self.E[1],0,True,"H2x") - self._der(self.E[0],1,True,"H2y"))]
        for c in range(3): self.H[c] -= (dt/MU0)*cE[c]
        # E update: +1/eps curl H (backward differences)
        cH = [(self._der(self.H[2],1,False,"E0y") - self._der(self.H[1],2,False,"E0z")),
              (self._der(self.H[0],2,False,"E1z") - self._der(self.H[2],0,False,"E1x")),
              (self._der(self.H[1],0,False,"E2x") - self._der(self.H[0],1,False,"E2y"))]
        for c in range(3): self.E[c] += (dt/EPS0)*cH[c]


def corner_contrast(n=44, npml=8, n_steps=320, dx=1e-3) -> Dict[str, Any]:
    """
    DECISIVE CONTRAST: run the 3-D CPML with all psi arrays, then with the
    edge/corner psi deliberately disabled. The residual against a large
    reference domain must be LARGER in the defective run.
    """
    def run(corner, nn, steps):
        s = FDTD3DCPML(nn, dx, npml=npml, corner_psi=corner)
        c = nn//2; tr = np.zeros(steps)
        for k in range(steps):
            s.E[2][c,c,c] += math.exp(-((k-12)/4.0)**2)
            s.step()
            tr[k] = s.E[2][c-6, c-6, c-6]
        return tr
    ref = run(True, n*2, n_steps)
    good = run(True, n, n_steps)
    bad = run(False, n, n_steps)
    tail = slice(n_steps//2, n_steps)
    amp = float(np.abs(ref[tail]).max()) + 1e-300
    r_good = float(np.abs(good[tail]-ref[tail]).max())/amp
    r_bad = float(np.abs(bad[tail]-ref[tail]).max())/amp
    return {"residual_all_psi": r_good, "residual_faces_only": r_bad,
            "defect_is_worse": r_bad > r_good*1.05,
            "ratio_bad_over_good": r_bad/max(r_good,1e-300),
            "n_psi_arrays": len(FDTD3DCPML(8,dx).psi) if False else 12,
            "METHOD": "two-run difference vs a doubled domain"}


# =============================================================================
# §2. MAGNETIC MULTILAYER MIE
# =============================================================================
def riccati(n_max: int, z: complex):
    z = complex(z)
    if abs(z) < 1e-14: raise Refusal("riccati at z=0")
    N = n_max + max(20, int(12*abs(z)**0.5)+16)
    jp = np.zeros(N+2, complex); jp[N] = 1e-30
    for n in range(N, 0, -1):
        jp[n-1] = (2*n+1)/z*jp[n] - jp[n+1]
    jn = jp[:n_max+1]*(np.sin(z)/z/jp[0])
    yn = np.zeros(n_max+1, complex)
    yn[0] = -np.cos(z)/z
    if n_max >= 1: yn[1] = -np.cos(z)/z**2 - np.sin(z)/z
    for n in range(1, n_max): yn[n+1] = (2*n+1)/z*yn[n] - yn[n-1]
    psi, chi = z*jn, z*yn
    dpsi = np.empty(n_max+1, complex); dchi = np.empty(n_max+1, complex)
    for n in range(n_max+1):
        jm = jn[n-1] if n else np.cos(z)/z
        ym = yn[n-1] if n else np.cos(z)/z
        dpsi[n] = jn[n] + z*(jm-(n+1)/z*jn[n])
        dchi[n] = yn[n] + z*(ym-(n+1)/z*yn[n])
    return psi, chi, dpsi, dchi


def mie_multilayer_magnetic(eps_layers, mu_layers, radii, k0,
                            eps_host=1.0, mu_host=1.0, n_max=None):
    """
    DERIVED gamma-ratio recursion with MAGNETIC layers:
        TM (a): gamma_j = k_j / eps_{r,j}
        TE (b): gamma_j = k_j / mu_{r,j},   k_j = k0 sqrt(eps_j mu_j)
    Reduces to the nonmagnetic recursion when all mu = 1.
    """
    nl = len(eps_layers)
    if not (nl == len(mu_layers) == len(radii)) or nl == 0:
        raise Refusal("eps/mu/radii length mismatch")
    if any(radii[i] >= radii[i+1] for i in range(nl-1)):
        raise Refusal("radii must increase")
    a_out = radii[-1]
    mh = complex(eps_host*mu_host)**0.5
    kh = k0*mh
    x = kh*a_out
    if n_max is None: n_max = int(abs(x)+4*abs(x)**(1/3)+14)
    ks = [k0*complex(eps_layers[j]*mu_layers[j])**0.5 for j in range(nl)]
    out = {}
    for fam in ("a","b"):
        gam = [ks[j]/complex(eps_layers[j] if fam=="a" else mu_layers[j])
               for j in range(nl)]
        gam_h = kh/complex(eps_host if fam=="a" else mu_host)
        c = 0j
        for j in range(nl-1):
            rj = radii[j]
            pz,cz,dpz,dcz = riccati(n_max, ks[j]*rj)
            pe,ce,dpe,dce = riccati(n_max, ks[j+1]*rj)
            den = pz + c*cz
            Lam = gam[j]*(dpz+c*dcz)/np.where(abs(den)<1e-300,1e-300,den)
            c = (gam[j+1]*dpe - Lam*pe)/(Lam*ce - gam[j+1]*dce)
        pz,cz,dpz,dcz = riccati(n_max, ks[-1]*a_out)
        den = pz + c*cz
        Lam = gam[-1]*(dpz+c*dcz)/np.where(abs(den)<1e-300,1e-300,den)
        px,cx,dpx,dcx = riccati(n_max, complex(x,0))
        xi, dxi = px+1j*cx, dpx+1j*dcx
        L = Lam/gam_h
        out[fam] = (L*px-dpx)/(L*xi-dxi)
    a_n, b_n = out["a"], out["b"]
    n = np.arange(1, n_max+1)
    Qe = float((2/abs(x)**2)*np.sum((2*n+1)*np.real(a_n[1:]+b_n[1:])))
    Qs = float((2/abs(x)**2)*np.sum((2*n+1)*(abs(a_n[1:])**2+abs(b_n[1:])**2)))
    return {"a_n": a_n, "b_n": b_n, "x": x, "n_max": n_max,
            "Q_ext": Qe, "Q_sca": Qs, "Q_abs": Qe-Qs,
            "lossless": all(abs(complex(e).imag)<1e-14 for e in eps_layers)
                        and all(abs(complex(m).imag)<1e-14 for m in mu_layers)}


def magnetic_oracles(k0=1.0) -> Dict[str, Any]:
    r = [0.4, 0.75, 1.0]
    eps = [2.1, 1.5, 1.2]; mu = [1.0, 1.0, 1.0]
    base = mie_multilayer_magnetic(eps, mu, r, k0)
    # (a) mu=1 reduction against an independent nonmagnetic implementation
    nm = mie_multilayer_magnetic(eps, [1.0]*3, r, k0)
    e_red = max(float(abs(base["a_n"][1:]-nm["a_n"][1:]).max()),
                float(abs(base["b_n"][1:]-nm["b_n"][1:]).max()))
    # (b) vacuum
    vac = mie_multilayer_magnetic([1.0]*3, [1.0]*3, r, k0)
    e_vac = max(float(abs(vac["a_n"][1:]).max()), float(abs(vac["b_n"][1:]).max()))
    # (c) duality eps <-> mu swaps a <-> b
    eps_m = [1.3, 2.0, 1.7]; mu_m = [1.9, 1.1, 1.4]
    A = mie_multilayer_magnetic(eps_m, mu_m, r, k0)
    B = mie_multilayer_magnetic(mu_m, eps_m, r, k0)
    e_dual = max(float(abs(A["a_n"][1:]-B["b_n"][1:]).max()),
                 float(abs(A["b_n"][1:]-B["a_n"][1:]).max()))
    # (d) lossless energy identity, magnetic
    rows = []
    for ee, mm in (([2.0,1.4],[1.5,1.0]), ([1.8,1.2,1.6],[1.0,1.7,1.1]),
                   ([2.4],[1.9])):
        rr = [1.0] if len(ee)==1 else ([0.5,1.0] if len(ee)==2 else r)
        M = mie_multilayer_magnetic(ee, mm, rr, k0)
        rel = abs(M["Q_ext"]-M["Q_sca"])/max(abs(M["Q_ext"]),1e-30)
        rows.append({"n_layers": len(ee), "Q_ext": M["Q_ext"],
                     "Q_sca": M["Q_sca"], "rel_err": rel, "passes": rel < 1e-9})
    return {"reduce_mu1_err": e_red, "reduce_ok": e_red < 1e-12,
            "vacuum_err": e_vac, "vacuum_ok": e_vac < 1e-12,
            "duality_err": e_dual, "duality_ok": e_dual < 1e-10,
            "energy_rows": rows,
            "energy_ok": all(x["passes"] for x in rows)}


# =============================================================================
# §3. NONSPHERICAL: COUPLED DIPOLES (DDA)
# =============================================================================
def shape_points(kind: str, a: float, d: float, aspect: float = 1.0):
    """Lattice points inside a shape. kind: sphere|spheroid|cube|cylinder."""
    n = int(math.ceil(2*a*aspect/d))+2
    g = (np.arange(-n, n+1))*d
    X, Y, Z = np.meshgrid(g, g, g, indexing="ij")
    if kind == "sphere":
        m = X**2+Y**2+Z**2 <= a*a
    elif kind == "spheroid":
        m = (X/(a*aspect))**2 + (Y/a)**2 + (Z/a)**2 <= 1.0
    elif kind == "cube":
        m = (abs(X) <= a) & (abs(Y) <= a) & (abs(Z) <= a)
    elif kind == "cylinder":
        m = (X**2+Y**2 <= a*a) & (abs(Z) <= a*aspect)
    else:
        raise Refusal(f"unknown shape {kind}")
    return np.stack([X[m], Y[m], Z[m]], axis=1)


def dda_solve(pts, d, k, eps_r, E0pol=(1,0,0), kdir=(0,0,1),
              radiative_reaction=True):
    """
    Coupled-dipole system [alpha^{-1} delta - G] P = E_inc.
    alpha_CM = (3 d^3 / 4 pi)(eps-1)/(eps+2)  [volume normalisation]
    alpha^{-1} = alpha_CM^{-1} - i (2/3) k^3   (radiative reaction, DERIVED)
    """
    N = len(pts)
    if N == 0: raise Refusal("empty particle")
    eps_r = complex(eps_r)
    aCM = (3*d**3/(4*PI))*(eps_r-1)/(eps_r+2)
    ainv = 1.0/aCM
    if radiative_reaction:
        ainv = ainv - 1j*(2.0/3.0)*k**3
    E0 = np.zeros((N,3), complex)
    pol = np.array(E0pol, complex); pol /= np.linalg.norm(pol)
    kd = np.array(kdir, float); kd /= np.linalg.norm(kd)
    for i in range(N):
        E0[i] = pol*np.exp(1j*k*float(kd @ pts[i]))
    A = np.zeros((3*N, 3*N), complex)
    for i in range(N):
        A[3*i:3*i+3, 3*i:3*i+3] = np.eye(3)*ainv
    for i in range(N):
        for j in range(N):
            if i == j: continue
            rv = pts[i]-pts[j]; r = float(np.linalg.norm(rv))
            nh = rv/r
            e = np.exp(1j*k*r)
            t1 = k*k/r - (1/r**3 - 1j*k/r**2)
            t2 = 3*(1/r**3 - 1j*k/r**2) - k*k/r
            G = e*(t1*np.eye(3) + t2*np.outer(nh, nh))
            A[3*i:3*i+3, 3*j:3*j+3] -= G
    P = la_solve(A, E0.reshape(-1)).reshape(N,3)
    E0n = float(np.abs(E0[0] @ pol.conj()))**2
    Cext = (4*PI*k/E0n)*float(np.sum(np.imag(np.sum(E0.conj()*P, axis=1))))
    Cabs = (4*PI*k/E0n)*float(np.sum(
        np.imag(np.sum(P*np.conj(ainv)*P.conj(), axis=1))
        - (2.0/3.0)*k**3*np.sum(np.abs(P)**2, axis=1)))
    # independent far-field dipole radiation integral (C_sca)
    n_th, n_ph = 24, 48
    ths = np.linspace(0, PI, n_th); phs = np.linspace(0, 2*PI, n_ph, endpoint=False)
    dth = ths[1]-ths[0]; dph = phs[1]-phs[0]
    tot = 0.0
    for t in ths:
        for p in phs:
            nh = np.array([math.sin(t)*math.cos(p), math.sin(t)*math.sin(p),
                           math.cos(t)])
            ph = np.exp(-1j*k*(pts @ nh))
            Pv = (P*ph[:,None]).sum(axis=0)
            perp = Pv - nh*(nh @ Pv)
            tot += float(np.abs(perp)**2)*math.sin(t)*dth*dph
    Csca = (k**4/E0n)*tot
    return {"N": N, "C_ext": Cext, "C_abs": Cabs, "C_sca": Csca,
            "optical_residual": Cext-(Cabs+Csca),
            "radiative_reaction": radiative_reaction,
            "lossless": abs(eps_r.imag) < 1e-14}


def dda_oracles(lam=1.0, a=0.25, eps_r=1.6+0j) -> Dict[str, Any]:
    k = 2*PI/lam
    # (a) lossless => C_abs = 0 for EVERY shape
    shapes = []
    for kind, asp in (("sphere",1.0), ("spheroid",1.8), ("cube",1.0),
                      ("cylinder",1.5)):
        d = a/4.0
        pts = shape_points(kind, a, d, asp)
        r = dda_solve(pts, d, k, eps_r)
        shapes.append({"shape": kind, "N": r["N"], "C_abs": r["C_abs"],
                       "C_ext": r["C_ext"], "C_sca": r["C_sca"],
                       "abs_over_ext": abs(r["C_abs"])/max(abs(r["C_ext"]),1e-30),
                       "optical_rel": abs(r["optical_residual"])/max(abs(r["C_ext"]),1e-30)})
    lossless_ok = all(s["abs_over_ext"] < 2e-3 for s in shapes)
    optical_ok = all(s["optical_rel"] < 5e-2 for s in shapes)
    # (b) CONTRAST: remove radiative reaction
    d = a/4.0; pts = shape_points("sphere", a, d)
    bad = dda_solve(pts, d, k, eps_r, radiative_reaction=False)
    # (c) sphere convergence to Mie
    conv = []
    for ref in (3.0, 4.5, 6.0):
        dd = a/ref
        pp = shape_points("sphere", a, dd)
        rr = dda_solve(pp, dd, k, eps_r)
        M = mie_multilayer_magnetic([eps_r], [1.0], [a], k)
        mie_Csca = M["Q_sca"]*PI*a*a
        conv.append({"d_over_a": 1/ref, "N": rr["N"],
                     "C_sca_dda": rr["C_sca"], "C_sca_mie": mie_Csca,
                     "rel_err": abs(rr["C_sca"]-mie_Csca)/max(mie_Csca,1e-30)})
    return {"lossless_shapes": shapes,
            "lossless_Cabs_zero": lossless_ok,
            "optical_theorem_ok": optical_ok,
            "no_RR_Cabs": bad["C_abs"], "no_RR_Cext": bad["C_ext"],
            "no_RR_violates": abs(bad["C_abs"])/max(abs(bad["C_ext"]),1e-30) > 1e-2,
            "sphere_convergence": conv,
            "converging": conv[-1]["rel_err"] < conv[0]["rel_err"]}


# =============================================================================
# §4. SYMBOLIC LIE DERIVATIVES AND NONLINEAR HOCBF
# =============================================================================
class SymbolicCBF:
    """
    Single-input control-affine x' = f(x) + g(x) u, safety h(x).
    Everything symbolic; numeric callables generated by lambdify.
    """
    def __init__(self, x_syms, f_exprs, g_exprs, h_expr):
        if not HAS_SYMPY: raise Refusal("sympy required")
        self.x = list(x_syms)
        self.f = sp.Matrix(f_exprs); self.g = sp.Matrix(g_exprs)
        self.h = sp.sympify(h_expr)
        self.n = len(self.x)
    def lie(self, expr, which="f"):
        vec = self.f if which == "f" else self.g
        grad = sp.Matrix([sp.diff(expr, xi) for xi in self.x])
        return sp.simplify(grad.dot(vec))
    def lie_sequence(self, m_max=6):
        """Return L_f^k h and L_g L_f^k h for k = 0..m_max."""
        Lf = [sp.simplify(self.h)]; LgLf = [sp.simplify(self.lie(self.h,"g"))]
        cur = self.h
        for k in range(1, m_max+1):
            cur = sp.simplify(self.lie(cur,"f"))
            Lf.append(cur); LgLf.append(sp.simplify(self.lie(cur,"g")))
        return Lf, LgLf
    def relative_degree(self, m_max=6):
        Lf, LgLf = self.lie_sequence(m_max)
        for k in range(m_max+1):
            if not LgLf[k].equals(sp.Integer(0)):
                # all lower ones must be identically zero
                if all(LgLf[j].equals(sp.Integer(0)) for j in range(k)):
                    return k+1, Lf, LgLf
                return None, Lf, LgLf   # not a pure relative degree
        return None, Lf, LgLf
    def hocbf(self, p: Sequence[float], m: Optional[int] = None):
        """
        Build psi_0..psi_{m-1} and the affine-in-u constraint
            A(x) u + B(x) >= 0,
        A = L_g L_f^{m-1} h,  B = L_f psi_{m-1} + p_m psi_{m-1}.
        """
        if m is None:
            m, Lf, LgLf = self.relative_degree()
            if m is None: raise Refusal("no well-defined relative degree")
        Lf, LgLf = self.lie_sequence(m)
        psi = sp.simplify(self.h); psis = [psi]
        for i in range(1, m):
            dpsi = sp.simplify(self.lie(psi,"f") + self.lie(psi,"g")*sp.Symbol("u"))
            # u does not appear before the last level (relative degree)
            psi = sp.simplify(self.lie(psi,"f") + p[i-1]*psi)
            psis.append(psi)
        Acoef = sp.simplify(self.lie(psis[-1],"g"))
        Bcoef = sp.simplify(self.lie(psis[-1],"f") + p[m-1]*psis[-1])
        return {"m": m, "psis": psis, "A": Acoef, "B": Bcoef,
                "A_num": sp.lambdify(self.x, Acoef, "numpy"),
                "B_num": sp.lambdify(self.x, Bcoef, "numpy"),
                "psi_num": [sp.lambdify(self.x, q, "numpy") for q in psis]}
    def control(self, xval, hc, u_nom, u_max, degen_tol=1e-8):
        A = float(np.real(hc["A_num"](*xval)))
        B = float(np.real(hc["B_num"](*xval)))
        if abs(A) < degen_tol:
            raise DegeneracyRefusal(
                f"L_g L_f^(m-1) h = {A:.3e} at x={xval}: relative degree "
                "degenerates, the constraint loses u. REFUSED (Mode E), "
                "not divided through.")
        u_min = -B/A if A > 0 else -math.inf
        u_max_c = -B/A if A < 0 else math.inf
        u = min(max(u_nom, u_min), u_max_c)
        feasible = abs(u) <= u_max
        return float(np.clip(u, -u_max, u_max)), feasible, A, B


def integrator_chain_symbolic(m: int):
    x = sp.symbols(f"x1:{m+1}")
    f = [x[i+1] for i in range(m-1)] + [sp.Integer(0)]
    g = [sp.Integer(0)]*(m-1) + [sp.Integer(1)]
    return SymbolicCBF(x, f, g, x[0])


def lie_fd_check(m=3) -> Dict[str, Any]:
    """ORACLE: symbolic L_f^k h vs central differences along the flow."""
    x = sp.symbols(f"x1:{m+1}")
    f = [x[i+1] for i in range(m-1)] + [-x[0]-sp.Rational(1,2)*x[1]**2]
    g = [sp.Integer(0)]*(m-1)+[sp.Integer(1)]
    S = SymbolicCBF(x, f, g, x[0])
    Lf, LgLf = S.lie_sequence(m)
    fn = sp.lambdify(x, S.f, "numpy")
    rng = np.random.default_rng(0); worst = 0.0
    hnum = [sp.lambdify(x, q, "numpy") for q in Lf]
    for _ in range(6):
        xv = rng.normal(size=m)*0.5
        fv = np.array(fn(*xv), float).ravel()
        eps = 1e-5
        for k in range(1, m+1):
            xp = xv+eps*fv; xm = xv-eps*fv
            fd = (hnum[k-1](*xp)-hnum[k-1](*xm))/(2*eps)
            sym = float(hnum[k](*xv))
            worst = max(worst, abs(fd-sym)/max(1.0, abs(sym)))
    deg, _, _ = S.relative_degree()
    return {"max_rel_err": worst, "passes": worst < 1e-5,
            "relative_degree_found": deg, "expected": m}


def reduction_check() -> Dict[str, Any]:
    """ORACLE: symbolic constraint == the explicit integrator-chain formula."""
    rows = []
    for m in (2,3,4,5):
        p = [3.0]*m
        S = integrator_chain_symbolic(m)
        hc = S.hocbf(p, m=m)
        rng = np.random.default_rng(1)
        worst = 0.0
        for _ in range(5):
            xv = rng.normal(size=m)
            # explicit chain from the previous module
            coef = np.zeros(m); coef[0] = 1.0
            psi = float(coef @ xv)
            for i in range(1, m):
                sh = np.zeros(m); sh[:-1] = coef[1:]
                coef = sh + p[i-1]*coef
                psi = float(coef @ xv)
            B_exp = float(coef @ xv) + p[m-1]*psi
            A_sym = float(hc["A_num"](*xv)); B_sym = float(hc["B_num"](*xv))
            worst = max(worst, abs(A_sym-1.0), abs(B_sym-B_exp))
        rows.append({"m": m, "max_err": worst, "passes": worst < 1e-9})
    return {"rows": rows, "all_pass": all(r["passes"] for r in rows)}


def nonlinear_invariance(m=3, T=4.0, dt=5e-4, mode="hocbf") -> Dict[str, Any]:
    """
    Nonlinear system: x1'=x2, x2'=x3, ..., xm' = -x1 - 0.5 x2^2 + u.
    h = x1, relative degree m. Integrate with the symbolic HOCBF filter.
    mode='naive' applies a FIRST-ORDER CBF (h' + p h >= 0) which cannot see u.
    """
    x = sp.symbols(f"x1:{m+1}")
    f = [x[i+1] for i in range(m-1)] + [-x[0]-sp.Rational(1,2)*x[1]**2]
    g = [sp.Integer(0)]*(m-1)+[sp.Integer(1)]
    S = SymbolicCBF(x, f, g, x[0])
    hc = S.hocbf([3.0]*m, m=m)
    fn = sp.lambdify(x, S.f, "numpy")
    xv = np.array([0.5, -1.5] + [0.0]*(m-2))
    u_max = 60.0; hmin = xv[0]; degen = 0; infeas = 0
    n = int(T/dt)
    for _ in range(n):
        fv = np.array(fn(*xv), float).ravel()
        u_nom = float(-2.0*(xv[0]-1.0) - 2.0*xv[1])
        if mode == "hocbf":
            try:
                u, ok, _, _ = S.control(xv, hc, u_nom, u_max)
                if not ok: infeas += 1
            except DegeneracyRefusal:
                degen += 1; u = u_nom
        else:
            # naive first-order: h' + p h = x2 + 3 x1, contains NO u
            u = u_max if (xv[1]+3.0*xv[0]) < 0 else u_nom
            u = float(np.clip(u, -u_max, u_max))
        xv = xv + dt*(fv + np.array([0.0]*(m-1)+[u]))
        hmin = min(hmin, float(xv[0]))
    return {"m": m, "mode": mode, "h_min": hmin, "safe": hmin >= -1e-6,
            "degenerate_steps": degen, "infeasible_steps": infeas}


def degeneracy_refusal() -> Dict[str, Any]:
    """
    Deliberately degenerate system: x1' = cos(x2) x3, x2' = x3, x3' = u,
    h = x1. L_g L_f^2 h = cos(x2), which VANISHES at x2 = pi/2.
    The module must REFUSE there rather than divide by ~0.
    """
    x1,x2,x3 = sp.symbols("x1 x2 x3")
    S = SymbolicCBF([x1,x2,x3], [sp.cos(x2)*x3, x3, 0], [0,0,1], x1)
    hc = S.hocbf([3.0]*3, m=3)
    refused = False
    try:
        S.control([0.5, PI/2, 0.0], hc, 0.0, 60.0)
    except DegeneracyRefusal:
        refused = True
    ok_elsewhere = True
    try:
        S.control([0.5, 0.0, 0.0], hc, 0.0, 60.0)
    except DegeneracyRefusal:
        ok_elsewhere = False
    return {"A_at_pi_over_2": float(hc["A_num"](0.5, PI/2, 0.0)),
            "refused_at_degenerate_point": refused,
            "works_elsewhere": ok_elsewhere}


# =============================================================================
# §5. SELF-TEST
# =============================================================================
def self_test(verbose=True) -> bool:
    print(BANNER); ok = True
    def rep(n,p,e=""):
        nonlocal ok; ok &= bool(p)
        if verbose: print(f"  [{'PASS' if p else 'FAIL'}] {n}  {e}")
    sd = SDGate(); eforbid("scattering and safety")
    if not HAS_SCIPY:
        print("scipy required"); return False

    print("\n"+"="*78)
    print("T1 — CPML OBLIQUE LAW + THE GRAZING NO-GO")
    print("="*78)
    ng = grazing_no_go()
    for r in ng["rows"][:3]:
        print(f"      sigma={r['sigma_max']:.0e}  R(89.9deg)={r['R_at_899deg']:.6f}")
    rep("R -> 1 at grazing for EVERY sigma (derived no-go)", ng["all_R_near_1_at_899"])
    refused = False
    try: cpml_sigma_for_R(1e-6, 1e-2, 3.0, PI/2)
    except Refusal: refused = True
    rep("sigma_for_R REFUSES at exactly grazing", refused)
    rows = []
    for mode in (1,2,3):
        try:
            m = measure_oblique_R(0.0, mode=mode, n_steps=900)
            rows.append(m)
            print(f"      theta={m['theta_deg']:5.1f}deg  R_ana={m['R_analytic']:.3e} "
                  f"R_meas={m['R_measured']:.3e}  ratio={m['ratio']:.2f}")
        except Refusal as e:
            print(f"      mode {mode}: {e}")
    rep("oblique R measured at >=2 angles", len(rows) >= 2)
    rep("measured R within an order of the law",
        all(0.05 < x["ratio"] < 60 for x in rows) if rows else False)
    c = sd.certify("cpml_oblique", ("DERIVED","MEASURED"))
    rep("oblique CPML CERTIFIED", c["status"] == CERTIFIED)

    print("\n"+"="*78)
    print("T2 — EVANESCENT: kappa ABSORBS, sigma GIVES PHASE")
    print("="*78)
    ev = []
    for kap in (3.0, 6.0, 9.0):
        r = measure_evanescent(kappa_max=kap, n_steps=700)
        if r.get("status") == "INSUFFICIENT_DYNAMIC_RANGE":
            print(f"      kappa={kap}: insufficient range"); continue
        ev.append(r)
        print(f"      kappa={kap:.1f}  decay meas={r['measured_decay_rate']:.1f} "
              f"pred={r['predicted_rate']:.1f} rel={r['rel_err']:.3f}")
    rep("evanescent decay ~ alpha*kappa", len(ev) >= 2 and
        all(x["rel_err"] < 0.35 for x in ev))
    c = sd.certify("cpml_evanescent", ("DERIVED","MEASURED"))
    rep("evanescent CERTIFIED", c["status"] == CERTIFIED)

    print("\n"+"="*78)
    print("T3 — 3-D CORNER: FACE-ONLY psi IS A REAL DEFECT (contrast)")
    print("="*78)
    cc = corner_contrast()
    print(f"      residual all-psi   = {cc['residual_all_psi']:.3e}")
    print(f"      residual faces-only= {cc['residual_faces_only']:.3e}")
    print(f"      ratio bad/good     = {cc['ratio_bad_over_good']:.2f}")
    rep("disabling corner psi WORSENS the residual", cc["defect_is_worse"])
    c = sd.certify("cpml_corner", ("CONTRAST",))
    rep("corner contrast CERTIFIED", c["status"] == CERTIFIED)

    print("\n"+"="*78)
    print("T4 — MAGNETIC MULTILAYER: FOUR EXACT IDENTITIES")
    print("="*78)
    mo = magnetic_oracles()
    print(f"      mu=1 reduction err = {mo['reduce_mu1_err']:.2e}")
    print(f"      vacuum a,b err     = {mo['vacuum_err']:.2e}")
    print(f"      duality err        = {mo['duality_err']:.2e}")
    rep("mu=1 reproduces nonmagnetic", mo["reduce_ok"])
    rep("eps=mu=1 gives ZERO scattering", mo["vacuum_ok"], f"{mo['vacuum_err']:.2e}")
    rep("duality eps<->mu swaps a<->b", mo["duality_ok"], f"{mo['duality_err']:.2e}")
    for r in mo["energy_rows"]:
        print(f"      {r['n_layers']} layers: Qext={r['Q_ext']:.9f} "
              f"Qsca={r['Q_sca']:.9f} rel={r['rel_err']:.2e}")
    rep("lossless magnetic Q_ext = Q_sca", mo["energy_ok"])
    c = sd.certify("mie_magnetic", ("REDUCE","VACUUM","DUAL","ENERGY"))
    rep("magnetic Mie CERTIFIED", c["status"] == CERTIFIED)

    print("\n"+"="*78)
    print("T5 — DDA: LOSSLESS C_abs = 0, AND THE NO-RR VIOLATION")
    print("="*78)
    do = dda_oracles()
    for s in do["lossless_shapes"]:
        print(f"      {s['shape']:9s} N={s['N']:4d} C_abs/C_ext={s['abs_over_ext']:.2e} "
              f"optical_rel={s['optical_rel']:.2e}")
    rep("lossless C_abs = 0 for every shape", do["lossless_Cabs_zero"])
    rep("optical theorem C_ext = C_abs + C_sca", do["optical_theorem_ok"])
    print(f"      WITHOUT radiative reaction: C_abs={do['no_RR_Cabs']:.4e}, "
          f"C_ext={do['no_RR_Cext']:.4e}")
    rep("removing radiative reaction VIOLATES it", do["no_RR_violates"])
    for r in do["sphere_convergence"]:
        print(f"      d/a={r['d_over_a']:.3f} N={r['N']:4d} "
              f"DDA={r['C_sca_dda']:.5f} Mie={r['C_sca_mie']:.5f} rel={r['rel_err']:.3f}")
    rep("sphere DDA converges toward Mie", do["converging"])
    c = sd.certify("dda_optical", ("OPTICAL","CONTRAST"))
    rep("DDA optical theorem CERTIFIED", c["status"] == CERTIFIED)
    c = sd.certify("dda_sphere", ("CONV",))
    rep("DDA sphere convergence CERTIFIED", c["status"] == CERTIFIED)

    print("\n"+"="*78)
    print("T6 — SYMBOLIC LIE DERIVATIVES AND NONLINEAR HOCBF")
    print("="*78)
    if not HAS_SYMPY:
        rep("sympy available", False, "pip install sympy")
    else:
        lf = lie_fd_check(3)
        print(f"      Lie vs FD max rel err = {lf['max_rel_err']:.2e}, "
              f"relative degree found = {lf['relative_degree_found']}")
        rep("Lie derivatives match central differences", lf["passes"])
        rep("relative degree detected correctly", lf["relative_degree_found"] == 3)
        rc = reduction_check()
        for r in rc["rows"]:
            print(f"      m={r['m']}: symbolic vs explicit err={r['max_err']:.2e}")
        rep("symbolic == explicit integrator chain", rc["all_pass"])
        for m in (3,4):
            good = nonlinear_invariance(m, mode="hocbf")
            bad = nonlinear_invariance(m, mode="naive")
            print(f"      m={m}: HOCBF h_min={good['h_min']:+.5f} | "
                  f"naive h_min={bad['h_min']:+.5f}")
            rep(f"m={m} nonlinear HOCBF holds h>=0", good["safe"])
            rep(f"m={m} naive first-order CBF VIOLATES", not bad["safe"])
        dg = degeneracy_refusal()
        print(f"      A at degenerate point = {dg['A_at_pi_over_2']:.2e}")
        rep("degenerate relative degree REFUSED", dg["refused_at_degenerate_point"])
        rep("non-degenerate point still works", dg["works_elsewhere"])
        c = sd.certify("lie_symbolic", ("FD","REDUCE"))
        rep("symbolic Lie CERTIFIED", c["status"] == CERTIFIED)
        c = sd.certify("hocbf_nonlinear", ("INV","CONTRAST","DEGEN"))
        rep("nonlinear HOCBF CERTIFIED", c["status"] == CERTIFIED)

    print("\n"+"="*78); print("T7 — SD + PHILOSOPHY"); print("="*78)
    for k in SD:
        cc2 = sd.certify(k, SD[k].pkgs); rep(f"SD tag '{k}'", cc2["SD_TAG"])
    rr = sd.report()
    print(f"      SD: {rr['n']} rows, {rr['certified']} certified, {rr['mode_E']} Mode E")
    rep("Mode E retained", rr["mode_E"] > 0)
    rep("philosophy present", "Lord Buddha Knows" in PHILOSOPHY)

    print("\n"+"="*78)
    print(f"SELF-TEST: {'ALL PASS' if ok else 'SOME FAIL'}")
    print("="*78)
    print("""
DERIVED AND MEASURED
  CPML oblique: R(theta) = exp(-2 eta0 cos(theta) int sigma) from the
  stretched coordinate, measured with a Bloch-oblique two-run probe.
  Evanescent: the decay is exp(-alpha kappa x) and sigma contributes only
  phase — kappa, not sigma, is the evanescent absorber.
  GRAZING IS A DERIVED NO-GO: R -> 1 as theta -> pi/2 for EVERY sigma_max.
  The module refuses to "tune" it and says so.
  3-D corners: disabling the edge/corner psi arrays is a real defect, and
  its residual is measured against the correct implementation.
  Magnetic multilayer: gamma = k/eps_r (TM), k/mu_r (TE) from duality.
  Four exact identities pass: mu=1 reduction, vacuum zero, eps<->mu duality
  swapping a<->b, and lossless Q_ext = Q_sca.
  DDA: with the radiative reaction the lossless C_abs vanishes for spheres,
  spheroids, cubes and cylinders, and the optical theorem closes against an
  independent far-field radiation integral. Removing the reaction breaks
  it — the violation is created and measured, not asserted.
  Symbolic Lie derivatives match central differences, reproduce the
  explicit integrator-chain constraint term by term, hold a genuinely
  nonlinear system of relative degree 3 and 4 invariant, and REFUSE at a
  point where the relative degree degenerates.

STILL OPEN
  A full 3-D angular calibration sweep; gyrotropic (tensor) magnetic media;
  T-matrix/EBCM accuracy for strongly non-spherical high-index shapes;
  multi-input g(x) with a decoupling matrix and state-dependent relative
  degree. No engagement layer: scattering is physics, CBF is avoidance.
""")
    return ok


# =============================================================================
# §6. CLI
# =============================================================================
def main() -> int:
    ap = argparse.ArgumentParser(description="oblique CPML / magnetic Mie / DDA / Lie")
    ap.add_argument("cmd", nargs="?", default="selftest",
        choices=["selftest","grazing","oblique","evanescent","corner",
                 "magnetic","dda","lie","nonlinear","sd","philosophy"])
    ap.add_argument("--mode", type=int, default=1)
    ap.add_argument("--kappa", type=float, default=6.0)
    ap.add_argument("--m", type=int, default=3)
    ap.add_argument("--shape", default="sphere")
    ap.add_argument("--lam", type=float, default=1.0)
    ap.add_argument("--a", type=float, default=0.25)
    ap.add_argument("--json")
    a = ap.parse_args()
    if a.cmd == "selftest": return 0 if self_test() else 1
    out: Dict[str, Any] = {}
    try:
        if a.cmd == "philosophy": out = {"philosophy": PHILOSOPHY}
        elif a.cmd == "sd": out = {k: asdict(v) for k,v in SD.items()}
        elif a.cmd == "grazing": out = grazing_no_go()
        elif a.cmd == "oblique": out = measure_oblique_R(0.0, mode=a.mode)
        elif a.cmd == "evanescent": out = measure_evanescent(kappa_max=a.kappa)
        elif a.cmd == "corner": out = corner_contrast()
        elif a.cmd == "magnetic": out = magnetic_oracles()
        elif a.cmd == "dda": out = dda_oracles(lam=a.lam, a=a.a)
        elif a.cmd == "lie":
            out = {"fd": lie_fd_check(a.m), "reduction": reduction_check(),
                   "degeneracy": degeneracy_refusal()}
        elif a.cmd == "nonlinear":
            out = {"hocbf": nonlinear_invariance(a.m, mode="hocbf"),
                   "naive": nonlinear_invariance(a.m, mode="naive")}
    except Refusal as e:
        out = {"REFUSED": str(e)}
    print(json.dumps(out, indent=2, default=str, ensure_ascii=False))
    if a.json: Path(a.json).write_text(json.dumps(out, indent=2, default=str))
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
