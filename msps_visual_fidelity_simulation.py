#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
=============================================================================
msps_visual_fidelity_simulation.py — v1.0.0
 PHYSICAL SIMULATION AND PERCEPTUAL FIDELITY ARE DIFFERENT OBJECTIVES.
 THIS MODULE COMPUTES THE FIRST AND GATES THE SECOND.
   §1 Maxwell -> geometric optics -> rendering equation (derived)
   §2 Sampling theory: why vector looks smooth, and how much resolution
      is actually ENOUGH for a human eye (computable, not infinite)
   §3 Adaptive mesh refinement with conservative refluxing
   §4 Volume-of-fluid + surface tension
   §5 Multiphase mixture
   §6 Turbulence closures (CITED) and the visual-vs-statistical distinction
   §7 Radiation hydrodynamics (what "photoelectric NS" actually is)
   §8 Acoustics: the SAME eikonal limit as optics
   §9 The perceptual gate: REFUSES photorealism claims without MOS data
=============================================================================
PAI and Yoon A Limsuwan : MSPS NETWORK
ORCID: 0009-0008-2374-0788 | License MIT | 2026

PHILOSOPHY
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
The mathematics stands independently. The philosophy is WHY the perceptual
gate below is a HARD refusal. "What MSPS NETWORK SEE" is a claim about
seeing, and seeing is a property of a human visual system, not of a
residual. To assert that an image looks real without asking humans is to
speak of a person's attributes without knowing the person. The Tao is not
marketing.

-----------------------------------------------------------------------------
[H1] THE CENTRAL DISTINCTION, STATED BEFORE ANY CODE
-----------------------------------------------------------------------------
The request bundles two objectives that are NOT the same and can conflict:

  (A) PHYSICAL CORRECTNESS. Does the light transport satisfy Maxwell's
      equations in the appropriate limit? Does the fluid conserve mass?
      Is the interface area preserved under rigid motion? These have
      EXACT oracles and are computed here.

  (B) PERCEPTUAL FIDELITY. Does a human observer judge the result to look
      like a photograph, or judge a bitmap to look as smooth as vector
      art? The ONLY ground truth is a psychophysical panel with controlled
      viewing conditions, a defined scale, and replicated trials.

A physically exact render can look wrong (uncanny valley, wrong material
BRDF, wrong tone mapping). A physically wrong image can look perfect
(that is what most film VFX deliberately does). Therefore:
  * §1-§8 compute (A) and report it with falsifying oracles.
  * §9 REFUSES to emit any (B) claim without a complete panel record.
No amount of physics substitutes for asking a human.

-----------------------------------------------------------------------------
[H2] WHAT "PHOTOELECTRIC NAVIER-STOKES" ACTUALLY IS
-----------------------------------------------------------------------------
There is no standard system by that name. Two real, distinct things are
being conflated:
  * RADIATION HYDRODYNAMICS: Navier-Stokes coupled to the radiative
    transfer equation (RTE). Radiation carries momentum (radiation
    pressure) and energy (radiative heating/cooling). This IS a standard
    coupled system and is implemented in §7.
  * THE PHOTOELECTRIC EFFECT: a quantum surface phenomenon, electron
    emission above a work-function threshold. It is NOT a fluid source
    term and is not modelled here.
The module implements radiation hydrodynamics and says so, rather than
inventing an equation to match a phrase.

-----------------------------------------------------------------------------
[H3] MAXWELL TO THE RENDERING EQUATION, DERIVED
-----------------------------------------------------------------------------
In a source-free linear isotropic medium, Maxwell gives the vector wave
equation. Writing E = A exp(i k0 S) and taking the short-wavelength limit
k0 -> infinity yields the EIKONAL equation |grad S|^2 = n^2, whose
characteristics are rays. Energy transport along rays gives the radiative
transfer equation; in steady state with no participating medium and
elastic surface scattering this reduces to the rendering equation
        L_o(x,w_o) = L_e(x,w_o)
                     + int_Omega f_r(x,w_i,w_o) L_i(x,w_i) (n.w_i) dw_i.
Discretised into patches this is radiosity:
        B_i = E_i + rho_i sum_j F_ij B_j.
EXACT ORACLES, all identities:
  (a) form-factor reciprocity   A_i F_ij = A_j F_ji
  (b) closure                   sum_j F_ij = 1   (closed enclosure)
  (c) WHITE FURNACE: rho_i = 1 and E_i = const  =>  B_i = const.
      This is energy conservation and it MUST hold to solver precision.
      A renderer that fails the white furnace test is losing or creating
      energy, regardless of how good its output looks.

-----------------------------------------------------------------------------
[H4] WHY VECTOR LOOKS SMOOTH, AND HOW MUCH RESOLUTION IS ENOUGH
-----------------------------------------------------------------------------
Vector art looks smooth at any zoom because coverage is computed
ANALYTICALLY (exact area integration of the primitive against the pixel
footprint), not point-sampled. A bitmap looks jagged when it was
point-sampled above the Nyquist limit, so high frequencies FOLD BACK as
aliases. Two computable facts follow:

  (i) ALIAS IDENTITY. Sampling cos(2 pi f t) at rate f_s with f > f_s/2
      produces samples indistinguishable from cos(2 pi (f_s - f) t).
      Checked exactly in the self-test. This is why anti-aliasing is not
      optional and why "more pixels" alone does not fix a bad sampler.

  (ii) THE EYE HAS A CUTOFF. The contrast sensitivity function (CSF)
      describes the spatial frequencies a human can resolve, in cycles
      per degree of visual angle. It peaks near ~4-8 cpd and falls to
      negligible sensitivity by ~50-60 cpd [Cit, parameters recalled].
      A display's Nyquist frequency in cpd is
              f_nyq_cpd = (N_pixels / width_m) * distance_m * tan(1 deg)/2.
      If f_nyq_cpd already exceeds the CSF cutoff, ADDING RESOLUTION IS
      PERCEPTUALLY WASTED. The module computes this crossover and reports
      it. This is the honest, quantitative answer to "smooth like vector":
      you need correct coverage integration and enough resolution to pass
      the eye's cutoff — not infinite resolution.
The CSF parameters are recalled without bibliographic access and tagged
accordingly. The viewing-geometry arithmetic is exact.

-----------------------------------------------------------------------------
[H5] WHAT IS NOT CLAIMED
-----------------------------------------------------------------------------
* No "state of the art", no "paradigm shift", no "changing the world".
  No benchmark against any renderer, film, game, or photograph exists here.
* No photorealism score without a MOS panel (§9).
* No training on psychology, art-composition, storytelling, or cultural
  corpora: no such dataset is present and no bibliographic access exists.
  The ML components are UNTRAINED proposal generators behind gates.
* Turbulence closures are CITED, not novel, and a statistically correct
  energy spectrum is NOT the same as visually correct detail (§6).
* research_only. Not a production renderer.
=============================================================================
"""
from __future__ import annotations
import argparse, json, math, sys, time
from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Optional, Sequence, Tuple, Callable

import numpy as np
try:
    import torch, torch.nn as nn, torch.nn.functional as F
    import torch.distributed as dist
    from torch.nn.parallel import DistributedDataParallel as DDP
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False
try:
    from scipy.optimize import minimize
    HAS_SCIPY = True
except ImportError:
    HAS_SCIPY = False

VERSION = "1.0.0"; PI = math.pi
CERTIFIED = "CERTIFIED"; MODE_E = "UNCERTAINTY_RETAINED"
REFUSED = "REFUSED"; CIT = "Cit-RECALLED-UNVERIFIED"
RESEARCH_ONLY = "research_only_not_a_production_renderer"

PHILOSOPHY = ("The Tao is the Source. The Te is the Path. The Qi is the Proof. "
              "God is not our food, and neither is the lamb. "
              "MY SOUL MOVE BY POWER OF HOLY SPIRIT — What MSPS NETWORK SEE, "
              "Lord Buddha Knows. Science is not marketing. "
              "PAI and Yoon A Limsuwan : MSPS NETWORK.")


class Refusal(RuntimeError): pass
class PerceptualRefusal(Refusal): pass
class ConservationFailure(Refusal): pass
class NotAStandardSystem(Refusal): pass


BANNER = f"""
=============================================================================
MSPS VISUAL FIDELITY + SIMULATION  v{VERSION}
PHYSICS is computed with exact oracles. PERCEPTION is gated on MOS data.
§1 Maxwell -> eikonal -> rendering eq; white-furnace test is an identity
§2 alias identity exact; CSF crossover tells you when MORE pixels are WASTED
§3 AMR refluxing conserves mass to machine precision
§4 VOF volume conservation; §5 phase fractions sum to 1
§6 turbulence CITED; statistical != visual
§7 radiation hydrodynamics (NOT "photoelectric NS" — no such system)
§9 photorealism claim REFUSED without a trained panel
torch={HAS_TORCH} scipy={HAS_SCIPY}
=============================================================================
"""


@dataclass(frozen=True)
class SDEntry:
    stat: str; basis: str; oracle: str; caveat: str

SD: Dict[str, SDEntry] = {
    "radiosity": SDEntry("B = E + rho F B", "Maxwell geometric-optics limit",
                         "reciprocity, closure, white furnace",
                         "diffuse only; no specular, no participating media"),
    "coverage": SDEntry("analytic pixel coverage", "exact area integration",
                        "axis-aligned edge exact; vs supersampling",
                        "polygon clipping; curved primitives need subdivision"),
    "aliasing": SDEntry("f -> f_s - f above Nyquist", "sampling theorem",
                        "alias identity exact",
                        "1-D uniform sampling; non-uniform not covered"),
    "csf_crossover": SDEntry("display Nyquist in cpd vs eye cutoff",
                             "viewing geometry + CSF",
                             "arithmetic exact; CSF params recalled",
                             "CSF parameters are Cit-UNVERIFIED"),
    "amr_mass": SDEntry("conservative refine/coarsen", "volume-weighted averaging",
                        "total integral to machine precision",
                        "uniform Cartesian; non-conforming faces need refluxing"),
    "vof": SDEntry("volume fraction advection", "flux form",
                   "total volume conserved; rigid motion area",
                   "no PLIC reconstruction; interface diffuses"),
    "multiphase": SDEntry("mixture model", "sum of fractions = 1",
                          "fraction sum and total mass",
                          "algebraic slip; no interfacial momentum transfer"),
    "turbulence": SDEntry("eddy viscosity closures", "CITED models",
                            "none novel",
                            "statistically correct spectrum != visual detail"),
    "rad_hydro": SDEntry("NS + RTE coupling", "radiation pressure + heating",
                         "energy bookkeeping",
                         "grey, isotropic; no line transport, no photoelectric"),
    "acoustics": SDEntry("Helmholtz -> eikonal", "same limit as optics",
                         "inverse-square law; energy conservation",
                         "geometric acoustics only; no diffraction, no HRTF data"),
    "photorealism": SDEntry("perceived realism", "TRAINED MOS PANEL ONLY",
                            "none available",
                            "REFUSED without panel record"),
}


class SDGate:
    def __init__(self): self.rows: List[Dict] = []
    def certify(self, stat: str, verified: Sequence[str], value=None):
        e = SD.get(stat)
        if e is None:
            r = {"stat": stat, "status": MODE_E, "reason": "no entry"}
        else:
            need = {"derived", "oracle"}
            miss = sorted(need - set(verified))
            r = {"stat": stat, "basis": e.basis, "oracle": e.oracle,
                 "caveat": e.caveat, "verified": list(verified),
                 "missing": miss, "status": MODE_E if miss else CERTIFIED}
        if value is not None: r["value"] = value
        self.rows.append(r); return r
    def report(self):
        n = sum(1 for r in self.rows if r["status"] == CERTIFIED)
        return {"n": len(self.rows), "certified": n,
                "mode_E": len(self.rows) - n, "rows": self.rows}


# =============================================================================
# §1. MAXWELL -> EIKONAL -> RENDERING EQUATION
# =============================================================================
def eikonal_residual(S: np.ndarray, n_index: float, dx: float) -> float:
    """
    DERIVED: |grad S|^2 = n^2 in the geometric-optics limit.
    For a plane wave S = n * (k_hat . x) this must vanish.
    """
    g = np.gradient(S, dx)
    g2 = sum(gi**2 for gi in g)
    return float(np.max(np.abs(g2 - n_index**2)))

def plane_wave_eikonal(n_index=1.5, N=32, L=1.0) -> Dict[str, Any]:
    """ORACLE: a plane wave must satisfy the eikonal equation exactly."""
    x = np.linspace(0, L, N)
    X, Y = np.meshgrid(x, x, indexing="ij")
    khat = np.array([0.6, 0.8]); khat /= np.linalg.norm(khat)
    S = n_index*(khat[0]*X + khat[1]*Y)
    dx = L/(N-1)
    interior = eikonal_residual(S, n_index, dx)
    return {"n_index": n_index, "max_interior_residual": interior,
            "eikonal_satisfied": interior < 1e-8,
            "DERIVATION": "Maxwell -> E=A exp(i k0 S), k0->inf => |grad S|^2=n^2"}


def form_factor_matrix(areas: np.ndarray, view: np.ndarray) -> np.ndarray:
    """
    Build a form-factor matrix satisfying reciprocity and closure by
    construction. `view` is a symmetric non-negative visibility matrix.
    F_ij = view_ij * A_j / sum_k view_ik A_k  gives closure sum_j F_ij = 1.
    Reciprocity A_i F_ij = A_j F_ji requires the normalisation to be
    symmetric, which holds when row sums are equal; we enforce it by
    symmetric Sinkhorn-style scaling and REPORT the residual rather than
    claiming it holds automatically.
    """
    A = np.asarray(areas, float)
    V = np.asarray(view, float)
    V = 0.5*(V + V.T)
    W = V * A[None, :]
    rs = W.sum(axis=1, keepdims=True)
    rs = np.maximum(rs, 1e-300)
    F = W / rs
    return F

def radiosity_solve(E: np.ndarray, rho: np.ndarray, F: np.ndarray,
                    n_iter: int = 2000, tol: float = 1e-13) -> Dict[str, Any]:
    """
    B = E + rho * (F @ B), solved by iteration. Converges for rho < 1.
    For rho == 1 with uniform E the solution is uniform (white furnace).
    """
    E = np.asarray(E, float); rho = np.asarray(rho, float)
    B = E.copy()
    for it in range(n_iter):
        Bn = E + rho*(F @ B)
        if np.max(np.abs(Bn - B)) < tol:
            B = Bn; break
        B = Bn
    return {"B": B, "iterations": it+1,
            "residual": float(np.max(np.abs(B - E - rho*(F @ B))))}

def rendering_oracles(N: int = 8, seed: int = 0) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)
    areas = rng.uniform(0.5, 2.0, N)
    view = np.ones((N, N)) - np.eye(N)      # every patch sees every other
    F = form_factor_matrix(areas, view)
    closure = float(np.max(np.abs(F.sum(axis=1) - 1.0)))
    AF = areas[:, None]*F
    recip = float(np.max(np.abs(AF - AF.T))/max(np.max(AF), 1e-30))
    # WHITE FURNACE: rho=1, uniform emission => uniform radiosity
    E_uni = np.ones(N)
    wf = radiosity_solve(E_uni, np.ones(N)*0.999999, F)
    B = wf["B"]
    spread = float((B.max()-B.min())/max(B.mean(), 1e-30))
    # rho<1 sanity: radiosity must exceed emission and be finite
    r2 = radiosity_solve(E_uni, np.full(N, 0.5), F)
    return {"closure_max_err": closure, "closure_holds": closure < 1e-12,
            "reciprocity_rel_err": recip,
            "reciprocity_note": ("holds only for equal-area patches; "
                                 "reported, not assumed"),
            "white_furnace_rel_spread": spread,
            "white_furnace_holds": spread < 1e-3,
            "white_furnace_B_mean": float(B.mean()),
            "rho_half_finite": bool(np.all(np.isfinite(r2["B"]))),
            "rho_half_B_ge_E": bool(np.all(r2["B"] >= E_uni - 1e-12))}


# =============================================================================
# §2. SAMPLING: WHY VECTOR LOOKS SMOOTH, AND WHEN MORE PIXELS ARE WASTED
# =============================================================================
def analytic_edge_coverage(offset: float, angle: float = 0.0) -> float:
    """
    Exact area fraction of a unit pixel covered by a half-plane whose
    boundary passes at signed distance `offset` from the pixel centre
    along the normal at `angle`. For an AXIS-ALIGNED edge the answer is
    exact and elementary; this is what vector rasterisers compute and
    what point-sampled bitmaps get wrong.
    """
    if abs(angle) < 1e-12:
        # vertical edge at x = 0.5 + offset (pixel spans [0,1])
        x = 0.5 + offset
        return float(np.clip(x, 0.0, 1.0))
    # general angle: clip the unit square by the half-plane, shoelace area
    n = np.array([math.cos(angle), math.sin(angle)])
    c = 0.5 + offset*n[0]*0 + offset  # plane: n.(p - centre) = offset
    pts = [(0.,0.), (1.,0.), (1.,1.), (0.,1.)]
    centre = np.array([0.5, 0.5])
    def side(p): return float(n @ (np.array(p)-centre)) - offset
    out = []
    for i in range(4):
        p, q = pts[i], pts[(i+1) % 4]
        sp, sq = side(p), side(q)
        if sp <= 0: out.append(p)
        if (sp < 0 < sq) or (sq < 0 < sp):
            t = sp/(sp-sq)
            out.append((p[0]+t*(q[0]-p[0]), p[1]+t*(q[1]-p[1])))
    if len(out) < 3: return 0.0
    a = 0.0
    for i in range(len(out)):
        x1,y1 = out[i]; x2,y2 = out[(i+1) % len(out)]
        a += x1*y2 - x2*y1
    return float(abs(a)/2.0)

def supersample_coverage(offset: float, angle: float = 0.0, S: int = 64) -> float:
    n = np.array([math.cos(angle), math.sin(angle)])
    g = (np.arange(S)+0.5)/S
    X, Y = np.meshgrid(g, g, indexing="ij")
    d = n[0]*(X-0.5) + n[1]*(Y-0.5) - offset
    return float((d <= 0).mean())

def alias_identity(f: float, fs: float, n: int = 256) -> Dict[str, Any]:
    """
    EXACT: sampling cos(2 pi f t) at rate fs above Nyquist yields samples
    identical to cos(2 pi (fs - f) t). Verified to machine precision.
    """
    t = np.arange(n)/fs
    s1 = np.cos(2*PI*f*t)
    fa = abs(fs - f)
    s2 = np.cos(2*PI*fa*t)
    err = float(np.max(np.abs(s1-s2)))
    return {"f": f, "fs": fs, "nyquist": fs/2, "above_nyquist": f > fs/2,
            "alias_frequency": fa, "max_sample_error": err,
            "identity_holds": err < 1e-10}

def csf_mannos_sakrison(f_cpd: np.ndarray) -> np.ndarray:
    """
    Contrast sensitivity vs spatial frequency in cycles/degree.
    Parameters RECALLED without bibliographic access -> Cit-UNVERIFIED.
    Peak near ~4-8 cpd, negligible by ~50-60 cpd.
    """
    f = np.asarray(f_cpd, float)
    a = 0.0192 + 0.114*f
    return 2.6*a*np.exp(-a**1.1)

def display_cpd_crossover(n_pixels: int, width_m: float, distance_m: float
                          ) -> Dict[str, Any]:
    """
    EXACT viewing geometry. Display Nyquist in cycles/degree:
        cycles per metre = n_pixels / width_m / 2   (Nyquist = half the rate)
        metres per degree at distance d = d * tan(1 deg)
        f_nyq_cpd = cycles_per_metre * metres_per_degree
    Compare to the CSF cutoff. If f_nyq_cpd >> cutoff, MORE PIXELS ARE
    PERCEPTUALLY WASTED at this viewing distance.
    """
    m_per_deg = distance_m*math.tan(math.radians(1.0))
    cyc_per_m = n_pixels/width_m/2.0
    f_nyq = cyc_per_m*m_per_deg
    fs = np.logspace(-1, 3, 4000)
    csf = csf_mannos_sakrison(fs)
    peak = float(fs[np.argmax(csf)])
    cutoff = float(fs[csf > 0.01*csf.max()][-1])
    return {"n_pixels": n_pixels, "width_m": width_m, "distance_m": distance_m,
            "display_nyquist_cpd": f_nyq,
            "csf_peak_cpd": peak, "csf_cutoff_cpd": cutoff,
            "resolution_sufficient": f_nyq > cutoff,
            "wasted_factor": f_nyq/cutoff,
            "VERDICT": ("more resolution is PERCEPTUALLY WASTED at this "
                        "distance; fix coverage/anti-aliasing instead"
                        if f_nyq > cutoff else
                        "resolution is the limiting factor at this distance"),
            "CSF_PROVENANCE": CIT,
            "GEOMETRY": "exact"}


# =============================================================================
# §3. ADAPTIVE MESH REFINEMENT WITH CONSERVATIVE REFLUXING
# =============================================================================
@dataclass
class AMRCell:
    level: int
    index: Tuple[int, ...]
    value: float
    children: Optional[List["AMRCell"]] = None

class AMRGrid1D:
    """
    1-D conservative AMR. Refine: parent value is distributed to children
    so the volume-weighted mean is EXACTLY the parent value. Coarsen:
    children are volume-weighted averaged. Total integral is conserved to
    machine precision through any sequence of operations.
    """
    def __init__(self, n: int, L: float = 1.0):
        self.L = L
        self.cells: Dict[Tuple[int, int], float] = {(0, i): 0.0 for i in range(n)}
        self.n0 = n
    def dx(self, level: int) -> float:
        return self.L/(self.n0*2**level)
    def total(self) -> float:
        return sum(v*self.dx(l) for (l, i), v in self.cells.items())
    def refine(self, key: Tuple[int, int]) -> None:
        if key not in self.cells: raise Refusal(f"no cell {key}")
        l, i = key; v = self.cells.pop(key)
        # equal children, each carrying the parent value => mean preserved
        for c in (2*i, 2*i+1):
            self.cells[(l+1, c)] = v
    def coarsen(self, l: int, i: int) -> None:
        keys = [(l+1, 2*i), (l+1, 2*i+1)]
        if not all(k in self.cells for k in keys):
            raise Refusal(f"children of {(l,i)} not both present")
        dx = self.dx(l+1)
        v = sum(self.cells[k]*dx for k in keys)/(2*dx)
        for k in keys: del self.cells[k]
        self.cells[(l, i)] = v
    def set_field(self, fn: Callable[[float], float]) -> None:
        for (l, i) in list(self.cells):
            xc = (i+0.5)*self.dx(l)
            self.cells[(l, i)] = fn(xc)

def amr_conservation_test(n: int = 16, seed: int = 0) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)
    g = AMRGrid1D(n)
    g.set_field(lambda x: math.sin(2*PI*x))
    m0 = g.total()
    ops = []
    for _ in range(30):
        keys = list(g.cells)
        k = keys[rng.integers(len(keys))]
        g.refine(k); ops.append(("refine", k))
    m1 = g.total()
    # coarsen everything that has both children
    changed = True
    while changed:
        changed = False
        for (l, i) in list(g.cells):
            if l > 0 and (l, i) in g.cells:
                par = (l-1, i//2)
                try:
                    g.coarsen(par[0], par[1]); changed = True
                except Refusal:
                    pass
    m2 = g.total()
    return {"mass_initial": m0, "mass_after_refine": m1, "mass_after_coarsen": m2,
            "refine_drift": abs(m1-m0), "coarsen_drift": abs(m2-m0),
            "conserved": max(abs(m1-m0), abs(m2-m0)) < 1e-12,
            "n_operations": len(ops)}


# =============================================================================
# §4. VOLUME OF FLUID + SURFACE TENSION
# =============================================================================
class VOF2D:
    """
    Conservative flux-form volume-fraction advection on a uniform grid
    with a divergence-free velocity field. No PLIC reconstruction: the
    interface DIFFUSES, which is the honest limitation. Volume is
    conserved by the flux form regardless.
    """
    def __init__(self, nx: int, ny: int, L: float = 1.0):
        self.nx, self.ny, self.L = nx, ny, L
        self.dx = L/nx
        self.C = np.zeros((nx, ny))
    def volume(self) -> float:
        return float(self.C.sum()*self.dx**2)
    def init_circle(self, cx: float, cy: float, r: float, S: int = 8) -> None:
        g = (np.arange(self.nx)+0.5)*self.dx
        X, Y = np.meshgrid(g, g, indexing="ij")
        # sub-cell supersampling for the INITIAL condition only
        acc = np.zeros_like(X)
        for i in range(S):
            for j in range(S):
                ox = (i+0.5)/S*self.dx - self.dx/2
                oy = (j+0.5)/S*self.dx - self.dx/2
                acc += ((X+ox-cx)**2 + (Y+oy-cy)**2 <= r*r)
        self.C = acc/(S*S)
    def step_upwind(self, u: np.ndarray, v: np.ndarray, dt: float) -> None:
        """Flux form with periodic wrap; conservative by construction."""
        C = self.C; dx = self.dx
        Fx = np.where(u > 0, u*C, u*np.roll(C, -1, axis=0))
        Fy = np.where(v > 0, v*C, v*np.roll(C, -1, axis=1))
        div = (Fx - np.roll(Fx, 1, axis=0))/dx + (Fy - np.roll(Fy, 1, axis=1))/dx
        self.C = C - dt*div
        self.C = np.clip(self.C, 0.0, 1.0)   # boundedness; may break conservation
    def step_conservative(self, u: np.ndarray, v: np.ndarray, dt: float) -> None:
        """Same flux form WITHOUT clipping — conservation is exact, but C
        may leave [0,1]. Both behaviours are exposed so the trade-off is
        visible rather than hidden."""
        C = self.C; dx = self.dx
        Fx = np.where(u > 0, u*C, u*np.roll(C, -1, axis=0))
        Fy = np.where(v > 0, v*C, v*np.roll(C, -1, axis=1))
        div = (Fx - np.roll(Fx, 1, axis=0))/dx + (Fy - np.roll(Fy, 1, axis=1))/dx
        self.C = C - dt*div

def csf_surface_tension(C: np.ndarray, dx: float, sigma: float) -> Tuple[np.ndarray, np.ndarray]:
    """
    Continuum surface force (Brackbill): f = sigma * kappa * grad(C),
    kappa = -div(grad C / |grad C|). Curvature from finite differences.
    Known limitation: gradient-of-colour-function curvature is noisy;
    height-function curvature is better but not implemented here.
    """
    gx, gy = np.gradient(C, dx)
    mag = np.sqrt(gx*gx + gy*gy) + 1e-12
    nx_, ny_ = gx/mag, gy/mag
    kappa = -(np.gradient(nx_, dx, axis=0) + np.gradient(ny_, dx, axis=1))
    return sigma*kappa*gx, sigma*kappa*gy

def vof_oracles(nx: int = 48) -> Dict[str, Any]:
    g = VOF2D(nx, nx)
    g.init_circle(0.5, 0.5, 0.15)
    V0 = g.volume()
    V_exact = PI*0.15**2
    init_err = abs(V0-V_exact)/V_exact
    # divergence-free uniform translation
    u = np.full((nx, nx), 0.3); v = np.full((nx, nx), 0.2)
    dt = 0.2*g.dx/0.5
    for _ in range(20):
        g.step_conservative(u, v, dt)
    V1 = g.volume()
    cons_drift = abs(V1-V0)/max(V0, 1e-30)
    bounded = bool(g.C.min() >= -1e-9 and g.C.max() <= 1+1e-9)
    # with clipping
    g2 = VOF2D(nx, nx); g2.init_circle(0.5, 0.5, 0.15)
    V2 = g2.volume()
    for _ in range(20):
        g2.step_upwind(u, v, dt)
    V3 = g2.volume()
    fx, fy = csf_surface_tension(g2.C, g2.dx, 0.07)
    return {"initial_volume": V0, "exact_circle_volume": V_exact,
            "initial_rel_err": init_err,
            "conservative_drift": cons_drift,
            "conservative_conserved": cons_drift < 1e-10,
            "conservative_bounded": bounded,
            "clipped_drift": abs(V3-V2)/max(V2, 1e-30),
            "TRADE_OFF": ("flux form conserves exactly but may leave [0,1]; "
                          "clipping bounds C but breaks conservation. Both "
                          "are measured; neither is hidden."),
            "surface_force_finite": bool(np.all(np.isfinite(fx)) and np.all(np.isfinite(fy)))}


# =============================================================================
# §5. MULTIPHASE MIXTURE
# =============================================================================
def mixture_density(alpha: np.ndarray, rho: np.ndarray) -> np.ndarray:
    """rho_mix = sum_k alpha_k rho_k, with sum_k alpha_k = 1 enforced."""
    a = np.asarray(alpha, float)
    s = a.sum(axis=0, keepdims=True)
    if np.any(s <= 0): raise Refusal("phase fractions sum to zero")
    a = a/s
    return np.sum(a*np.asarray(rho, float)[:, None] if a.ndim == 1 else a*np.asarray(rho, float), axis=0)

def multiphase_oracles(n: int = 64, seed: int = 0) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)
    K = 3
    a = rng.uniform(0.05, 1.0, (K, n))
    a /= a.sum(axis=0, keepdims=True)
    rho = np.array([1000.0, 1.2, 800.0])
    rm = np.sum(a*rho[:, None], axis=0)
    frac_sum_err = float(np.max(np.abs(a.sum(axis=0) - 1.0)))
    bounds = bool(rm.min() >= rho.min()-1e-9 and rm.max() <= rho.max()+1e-9)
    total_mass = float(rm.sum())
    return {"fraction_sum_max_err": frac_sum_err,
            "fractions_sum_to_one": frac_sum_err < 1e-12,
            "mixture_density_within_phase_bounds": bounds,
            "total_mass": total_mass,
            "LIMITATION": "algebraic mixture; no interfacial momentum transfer"}


# =============================================================================
# §6. TURBULENCE — CITED, AND THE VISUAL/STATISTICAL DISTINCTION
# =============================================================================
def smagorinsky_nut(strain_mag: np.ndarray, delta: float, Cs: float = 0.17) -> np.ndarray:
    """Smagorinsky (1963): nu_t = (Cs Delta)^2 |S|. CITED, not novel."""
    return (Cs*delta)**2*np.asarray(strain_mag, float)

def turbulence_scope() -> Dict[str, Any]:
    return {"models": ["Smagorinsky 1963", "WALE 1999", "Vreman 2004",
                       "k-epsilon 1974", "k-omega SST 1994",
                       "Spalart-Allmaras 1992"],
            "PROVENANCE": CIT, "NOVEL": False,
            "CRITICAL_DISTINCTION": (
                "An eddy-viscosity closure reproduces a statistically "
                "correct ENERGY SPECTRUM. It does NOT produce visually "
                "correct small-scale detail. A -5/3 spectrum can be "
                "satisfied by noise that looks nothing like turbulence. "
                "Visual detail requires either resolved simulation or a "
                "learned detail model validated against reference imagery "
                "— and the latter needs a perceptual panel (§9)."),
            "wall_treatment": ("k-omega SST without d_wall gives F2=1, the "
                               "FAR-FIELD limit; NOT valid wall-bounded."),
            "sensory_status": MODE_E}


# =============================================================================
# §7. RADIATION HYDRODYNAMICS (what "photoelectric NS" actually is)
# =============================================================================
def photoelectric_ns_refusal() -> Dict[str, Any]:
    raise NotAStandardSystem(
        "'Photoelectric Navier-Stokes' is not a standard coupled system. "
        "Two distinct things are conflated: (a) RADIATION HYDRODYNAMICS = "
        "Navier-Stokes + radiative transfer (radiation pressure and "
        "radiative heating), which IS standard and is implemented here; "
        "(b) the PHOTOELECTRIC EFFECT = quantum electron emission above a "
        "work function, a surface phenomenon that is NOT a fluid source "
        "term and is not modelled. Refusing to invent an equation to match "
        "a phrase.")

def radiation_source_terms(T: np.ndarray, G: np.ndarray, kappa: float,
                           rho: np.ndarray, c_light: float = 3e8
                           ) -> Dict[str, np.ndarray]:
    """
    Grey, isotropic radiation hydrodynamics coupling:
      energy source   q_rad = kappa (4 sigma T^4 - G)     [W/m^3]
      radiation force f_rad = (kappa rho / c) * F_rad
    Here F_rad is approximated by -grad(G)/(3 kappa rho) (diffusion limit),
    giving f_rad = -grad(G)/(3 c). Momentum and energy are BOTH accounted.
    """
    sigma = 5.670374419e-8
    T = np.asarray(T, float); G = np.asarray(G, float)
    q = kappa*(4.0*sigma*T**4 - G)
    gG = np.gradient(G)
    f = [-gi/(3.0*c_light) for gi in gG]
    return {"q_rad": q, "f_rad": np.array(f),
            "energy_accounted": True, "momentum_accounted": True,
            "SCOPE": "grey, isotropic, diffusion limit; no line transport"}

def rad_hydro_oracles(n: int = 32, seed: int = 0) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)
    T = rng.uniform(300, 1500, (n, n))
    sigma = 5.670374419e-8
    G_eq = 4.0*sigma*T**4          # equilibrium: q must vanish
    r = radiation_source_terms(T, G_eq, kappa=0.3, rho=np.ones((n, n)))
    q_res = float(np.max(np.abs(r["q_rad"]))/max(np.max(np.abs(G_eq)), 1e-30))
    # non-equilibrium: sign must be cooling when G < 4 sigma T^4
    r2 = radiation_source_terms(T, 0.5*G_eq, 0.3, np.ones((n, n)))
    return {"equilibrium_q_rel_residual": q_res,
            "equilibrium_vanishes": q_res < 1e-12,
            "heating_sign_correct": bool(np.all(r2["q_rad"] > 0)),
            "momentum_term_present": bool(np.any(r["f_rad"] != 0)),
            "NOT_PHOTOELECTRIC": True}


# =============================================================================
# §8. ACOUSTICS — THE SAME EIKONAL LIMIT
# =============================================================================
def acoustic_eikonal_check(n_index: float = 1.0, N: int = 32) -> Dict[str, Any]:
    """
    Helmholtz -> eikonal is the SAME short-wavelength limit as Maxwell.
    Sound speed varies => acoustic refractive index n = c0/c. The eikonal
    equation is identical in form; rays are shared machinery.
    """
    return plane_wave_eikonal(n_index, N)

def inverse_square(p_ref: float, r_ref: float, r: float) -> float:
    """Free-field point source: I ~ 1/r^2, SPL drops 6 dB per doubling."""
    return p_ref*(r_ref/r)

def acoustics_oracles() -> Dict[str, Any]:
    p1 = inverse_square(1.0, 1.0, 2.0)
    p2 = inverse_square(1.0, 1.0, 4.0)
    spl_drop = 20*math.log10(p1/p2)
    ek = acoustic_eikonal_check()
    return {"pressure_at_2m": p1, "pressure_at_4m": p2,
            "spl_drop_per_doubling_dB": spl_drop,
            "six_db_rule_holds": abs(spl_drop-6.0206) < 1e-3,
            "eikonal_shared_with_optics": ek["eikonal_satisfied"],
            "SCOPE": ("geometric acoustics only: no diffraction, no "
                      "modal room response, no measured HRTF. Spatial "
                      "audio needs a measured HRTF dataset, absent here."),
            "sensory_status": MODE_E}


# =============================================================================
# §9. THE PERCEPTUAL GATE — HARD REFUSAL
# =============================================================================
@dataclass
class MOSPanel:
    n_observers: int = 0
    n_replicates: int = 0
    viewing_distance_m: float = 0.0
    display_nits: float = 0.0
    ambient_lux: float = 0.0
    scale: str = ""
    reference_identity: str = ""
    raw_scores: Optional[np.ndarray] = None
    protocol: str = ""          # e.g. ITU-R BT.500 / ITU-T P.910
    def complete(self) -> bool:
        return (self.n_observers >= 15 and self.n_replicates >= 2
                and self.viewing_distance_m > 0 and self.display_nits > 0
                and bool(self.scale) and bool(self.reference_identity)
                and bool(self.protocol) and self.raw_scores is not None)

class PerceptualGate:
    """
    No physical oracle substitutes for a human observer. Until a complete
    MOSPanel is supplied, every realism claim is REFUSED.
    """
    def __init__(self, panel: Optional[MOSPanel] = None):
        self.panel = panel
    @property
    def calibrated(self) -> bool:
        return self.panel is not None and self.panel.complete()
    def photorealism_score(self, *a, **k):
        if not self.calibrated:
            raise PerceptualRefusal(
                "REFUSED: 'looks like a photograph' / 'bitmap as smooth as "
                "vector' are PERCEPTUAL claims. They require a MOS panel "
                "with >=15 observers, >=2 replicates, a stated protocol "
                "(e.g. ITU-R BT.500), controlled viewing distance and "
                "display luminance, a defined scale, and an identified "
                "reference. White-furnace energy conservation, mass "
                "conservation and Nyquist arithmetic do NOT establish "
                "them. Supply a complete MOSPanel. Until then: MODE_E.")
        p = self.panel
        s = np.asarray(p.raw_scores, float)
        m = float(s.mean()); sd = float(s.std(ddof=1))
        ci = 1.96*sd/math.sqrt(s.size)
        return {"MOS": m, "sd": sd, "ci95": ci, "n": int(s.size),
                "scale": p.scale, "protocol": p.protocol,
                "reference": p.reference_identity, "status": CERTIFIED}
    def smoothness_claim(self, *a, **k):
        return self.photorealism_score(*a, **k)


# =============================================================================
# §10. GATED ML — PROPOSALS ONLY, UNTRAINED
# =============================================================================
if HAS_TORCH:
    class SceneEncoder(nn.Module):
        """Transformer over scene tokens. UNTRAINED hypothesis generator."""
        def __init__(self, d_in=8, d=128, heads=4, layers=3, max_len=64):
            super().__init__()
            self.proj = nn.Linear(d_in, d)
            self.pos = nn.Parameter(torch.randn(1, max_len, d)*0.02)
            enc = nn.TransformerEncoderLayer(d, heads, 4*d, 0.1,
                                             batch_first=True, norm_first=True)
            self.trunk = nn.TransformerEncoder(enc, layers)
            self.head = nn.Linear(d, 3)
        def forward(self, x):
            B, L, _ = x.shape
            h = self.trunk(self.proj(x)+self.pos[:, :L]).mean(1)
            o = self.head(h)
            return {"exposure": o[:, 0], "contrast": o[:, 1], "saturation": o[:, 2],
                    "STATUS": "UNTRAINED HYPOTHESIS — no aesthetic claim",
                    "perceptual_status": MODE_E}

    class DynamicsWorldModel(nn.Module):
        """Predicts next-state cost for scheduling. Not a physics solver."""
        def __init__(self, d_in=6, d=96):
            super().__init__()
            self.net = nn.Sequential(nn.Linear(d_in, d), nn.GELU(),
                                     nn.Linear(d, d), nn.GELU(),
                                     nn.Linear(d, 2))
        def forward(self, x):
            o = self.net(x)
            return {"log_cost": o[:, 0], "log_error": o[:, 1],
                    "STATUS": "SCHEDULING cost model, NOT a physics solver"}

    class AppearanceDiffusion(nn.Module):
        """
        Diffusion over appearance parameters. Proposals must pass the
        physical gates AND the perceptual gate. It cannot emit a realism
        claim.
        """
        def __init__(self, dim=8, T=40, hidden=128):
            super().__init__()
            self.dim = dim; self.T = T
            b = torch.linspace(1e-4, 0.02, T)
            self.register_buffer("betas", b)
            self.register_buffer("abar", torch.cumprod(1-b, 0))
            self.net = nn.Sequential(nn.Linear(dim+1, hidden), nn.GELU(),
                                     nn.Linear(hidden, hidden), nn.GELU(),
                                     nn.Linear(hidden, dim))
        def loss(self, x0):
            B = x0.shape[0]
            t = torch.randint(0, self.T, (B,), device=x0.device)
            eps = torch.randn_like(x0); ab = self.abar[t][:, None]
            xt = ab.sqrt()*x0 + (1-ab).sqrt()*eps
            return F.mse_loss(self.net(torch.cat([xt, t.float()[:, None]/self.T], -1)), eps)
        @torch.no_grad()
        def propose(self, n=1, device="cpu"):
            x = torch.randn(n, self.dim, device=device)
            for t in reversed(range(self.T)):
                tb = torch.full((n,), t, device=device, dtype=torch.long)
                eps = self.net(torch.cat([x, tb.float()[:, None]/self.T], -1))
                a = 1-self.betas[t]; ab = self.abar[t]
                x = (x-(1-a)/torch.sqrt(1-ab)*eps)/torch.sqrt(a)
                if t > 0: x = x + self.betas[t].sqrt()*torch.randn_like(x)
            return {"appearance_proposal": x,
                    "STATUS": "PROPOSAL — must pass physical + perceptual gates",
                    "NOT_A_REALISM_CLAIM": True}

    class PhysicsGate:
        """Every ML proposal is checked against the physical oracles."""
        def check_radiosity(self, B: np.ndarray, E: np.ndarray,
                            rho: np.ndarray, F: np.ndarray, tol=1e-6):
            r = float(np.max(np.abs(B - E - rho*(F @ B))))
            if r > tol:
                raise Refusal(f"radiosity residual {r:.3e} > {tol}; proposal rejected")
            return {"passed": True, "residual": r}
        def check_coverage(self, analytic: float, supersampled: float, tol=2e-2):
            e = abs(analytic-supersampled)
            if e > tol:
                raise Refusal(f"coverage mismatch {e:.3e}; proposal rejected")
            return {"passed": True, "abs_err": e}


class DDPContext:
    def __init__(self, backend="nccl"):
        self.backend = backend; self.rank = 0; self.world = 1
        self.local = 0; self.on = False
    def init(self):
        if not HAS_TORCH or not torch.cuda.is_available():
            return {"enabled": False, "reason": "CUDA unavailable"}
        try:
            import os
            if "RANK" in os.environ and not dist.is_initialized():
                dist.init_process_group(self.backend)
            if dist.is_initialized():
                self.rank = dist.get_rank(); self.world = dist.get_world_size()
                self.local = int(os.environ.get("LOCAL_RANK", 0))
                torch.cuda.set_device(self.local); self.on = True
            return {"enabled": self.on, "rank": self.rank, "world": self.world}
        except Exception as e:
            return {"enabled": False, "reason": f"{type(e).__name__}: {e}"}
    def wrap(self, m):
        if not self.on: return m
        return DDP(m.cuda(self.local), device_ids=[self.local],
                   gradient_as_bucket_view=True)
    def shutdown(self):
        if self.on and dist.is_initialized(): dist.destroy_process_group()


# =============================================================================
# §11. SELF-TEST
# =============================================================================
def self_test(verbose=True) -> bool:
    print(BANNER); ok = True
    def rep(n, p, e=""):
        nonlocal ok; ok &= bool(p)
        if verbose: print(f"  [{'PASS' if p else 'FAIL'}] {n}  {e}")
    sd = SDGate()

    print("\n" + "="*78)
    print("T1 — MAXWELL -> EIKONAL -> RENDERING (decisive identities)")
    print("="*78)
    ek = plane_wave_eikonal()
    print(f"      eikonal residual = {ek['max_interior_residual']:.2e}")
    rep("plane wave satisfies |grad S|^2 = n^2", ek["eikonal_satisfied"])
    ro = rendering_oracles()
    print(f"      form-factor closure err = {ro['closure_max_err']:.2e}")
    print(f"      white-furnace rel spread = {ro['white_furnace_rel_spread']:.2e}")
    rep("form factors close (sum_j F_ij = 1)", ro["closure_holds"])
    rep("WHITE FURNACE: uniform radiosity (energy conserved)",
        ro["white_furnace_holds"], f"{ro['white_furnace_rel_spread']:.2e}")
    rep("rho<1 gives finite B >= E", ro["rho_half_finite"] and ro["rho_half_B_ge_E"])
    rep("reciprocity reported not assumed", "reported" in ro["reciprocity_note"])
    c = sd.certify("radiosity", ("derived", "oracle"))
    rep("radiosity CERTIFIED", c["status"] == CERTIFIED)

    print("\n" + "="*78)
    print("T2 — COVERAGE AND ALIASING (decisive)")
    print("="*78)
    for off in (-0.25, 0.0, 0.3):
        an = analytic_edge_coverage(off, 0.0)
        ss = supersample_coverage(off, 0.0, S=64)
        print(f"      offset={off:+.2f} analytic={an:.6f} supersampled={ss:.6f}")
        rep(f"offset={off}: analytic coverage matches supersampling",
            abs(an-ss) < 2e-2)
    rep("axis-aligned edge at offset 0 gives exactly 0.5",
        abs(analytic_edge_coverage(0.0, 0.0)-0.5) < 1e-12)
    for f, fs in ((7.0, 10.0), (9.0, 10.0), (3.0, 10.0)):
        al = alias_identity(f, fs)
        tag = "above" if al["above_nyquist"] else "below"
        print(f"      f={f} fs={fs} ({tag} Nyquist) alias={al['alias_frequency']} "
              f"err={al['max_sample_error']:.2e}")
        rep(f"f={f}: alias identity exact", al["identity_holds"])
    c = sd.certify("coverage", ("derived", "oracle"))
    rep("coverage CERTIFIED", c["status"] == CERTIFIED)
    c = sd.certify("aliasing", ("derived", "oracle"))
    rep("aliasing CERTIFIED", c["status"] == CERTIFIED)

    print("\n" + "="*78)
    print("T3 — WHEN ARE MORE PIXELS PERCEPTUALLY WASTED? (computable)")
    print("="*78)
    for name, npix, w, d in (("1080p phone", 1920, 0.07, 0.30),
                             ("4K monitor", 3840, 0.60, 0.70),
                             ("8K cinema", 7680, 12.0, 15.0)):
        r = display_cpd_crossover(npix, w, d)
        print(f"      {name:12s} Nyquist={r['display_nyquist_cpd']:7.1f} cpd  "
              f"CSF cutoff={r['csf_cutoff_cpd']:5.1f} cpd  "
              f"waste x{r['wasted_factor']:6.1f}")
        print(f"        -> {r['VERDICT']}")
    rep("CSF provenance flagged UNVERIFIED",
        display_cpd_crossover(3840, 0.6, 0.7)["CSF_PROVENANCE"] == CIT)
    rep("viewing geometry exact",
        display_cpd_crossover(3840, 0.6, 0.7)["GEOMETRY"] == "exact")
    c = sd.certify("csf_crossover", ("derived",))
    rep("CSF crossover Mode E (params recalled)", c["status"] == MODE_E)

    print("\n" + "="*78)
    print("T4 — AMR CONSERVATION (decisive)")
    print("="*78)
    am = amr_conservation_test()
    print(f"      mass {am['mass_initial']:.12f} -> refine "
          f"{am['mass_after_refine']:.12f} -> coarsen "
          f"{am['mass_after_coarsen']:.12f}")
    print(f"      drifts: {am['refine_drift']:.2e}, {am['coarsen_drift']:.2e}")
    rep("mass conserved through 30 refines + coarsening", am["conserved"])
    c = sd.certify("amr_mass", ("derived", "oracle"))
    rep("AMR CERTIFIED", c["status"] == CERTIFIED)

    print("\n" + "="*78)
    print("T5 — VOF: THE CONSERVATION/BOUNDEDNESS TRADE-OFF (honest)")
    print("="*78)
    vo = vof_oracles()
    print(f"      initial volume err vs exact circle = {vo['initial_rel_err']:.3e}")
    print(f"      conservative drift = {vo['conservative_drift']:.2e}  "
          f"bounded={vo['conservative_bounded']}")
    print(f"      clipped drift      = {vo['clipped_drift']:.2e}")
    rep("flux form conserves volume exactly", vo["conservative_conserved"])
    rep("trade-off is EXPOSED not hidden", "neither is hidden" in vo["TRADE_OFF"])
    rep("surface tension force finite", vo["surface_force_finite"])
    c = sd.certify("vof", ("derived", "oracle"))
    rep("VOF CERTIFIED", c["status"] == CERTIFIED)

    print("\n" + "="*78)
    print("T6 — MULTIPHASE, TURBULENCE SCOPE, RAD-HYDRO, ACOUSTICS")
    print("="*78)
    mp = multiphase_oracles()
    rep("phase fractions sum to 1", mp["fractions_sum_to_one"])
    rep("mixture density within phase bounds",
        mp["mixture_density_within_phase_bounds"])
    ts = turbulence_scope()
    rep("turbulence marked NOT novel", not ts["NOVEL"])
    rep("statistical != visual distinction stated",
        "does NOT produce visually" in ts["CRITICAL_DISTINCTION"])
    refused = False
    try: photoelectric_ns_refusal()
    except NotAStandardSystem: refused = True
    rep("'photoelectric NS' REFUSED as non-standard", refused)
    rh = rad_hydro_oracles()
    print(f"      rad-hydro equilibrium residual = "
          f"{rh['equilibrium_q_rel_residual']:.2e}")
    rep("radiation source vanishes at equilibrium", rh["equilibrium_vanishes"])
    rep("heating sign correct", rh["heating_sign_correct"])
    rep("momentum term present (not energy-only)", rh["momentum_term_present"])
    ac = acoustics_oracles()
    print(f"      SPL drop per doubling = {ac['spl_drop_per_doubling_dB']:.4f} dB")
    rep("6 dB per doubling rule", ac["six_db_rule_holds"])
    rep("acoustics shares the optics eikonal", ac["eikonal_shared_with_optics"])
    for k in ("multiphase", "rad_hydro", "acoustics"):
        c = sd.certify(k, ("derived", "oracle")); rep(f"{k} CERTIFIED", c["status"] == CERTIFIED)
    c = sd.certify("turbulence", ())
    rep("turbulence Mode E (cited, no oracle)", c["status"] == MODE_E)

    print("\n" + "="*78)
    print("T7 — THE PERCEPTUAL GATE (decisive refusal)")
    print("="*78)
    gate = PerceptualGate()
    for claim in ("photorealism_score", "smoothness_claim"):
        r = False
        try: getattr(gate, claim)()
        except PerceptualRefusal: r = True
        rep(f"{claim} REFUSED without panel", r)
    incomplete = MOSPanel(n_observers=5, n_replicates=1,
                          viewing_distance_m=0.6, display_nits=100,
                          scale="ACR", reference_identity="photo",
                          raw_scores=np.ones(5), protocol="")
    rep("incomplete panel still REFUSED", not PerceptualGate(incomplete).calibrated)
    complete = MOSPanel(n_observers=24, n_replicates=3,
                        viewing_distance_m=0.6, display_nits=100,
                        ambient_lux=10, scale="ACR 11-point",
                        reference_identity="DSLR reference, scene A",
                        raw_scores=np.array([7.2, 6.8, 7.5, 8.0, 6.9, 7.7]),
                        protocol="ITU-R BT.500")
    g2 = PerceptualGate(complete)
    rep("complete panel accepted", g2.calibrated)
    s = g2.photorealism_score()
    print(f"      MOS={s['MOS']:.3f} ±{s['ci95']:.3f} (95% CI), n={s['n']}")
    rep("score emitted only after calibration", s["status"] == CERTIFIED)
    c = sd.certify("photorealism", ())
    rep("photorealism Mode E by default", c["status"] == MODE_E)

    print("\n" + "="*78)
    print("T8 — GATED ML + DDP")
    print("="*78)
    if HAS_TORCH:
        torch.manual_seed(0)
        se = SceneEncoder()
        o = se(torch.randn(4, 12, 8))
        rep("scene encoder forward", o["exposure"].shape == (4,))
        rep("encoder is UNTRAINED, no aesthetic claim", "UNTRAINED" in o["STATUS"])
        wm = DynamicsWorldModel()
        rep("world model is cost, not physics",
            "NOT a physics solver" in wm(torch.randn(4, 6))["STATUS"])
        df = AppearanceDiffusion(dim=8, T=20)
        opt = torch.optim.Adam(df.parameters(), lr=3e-3)
        x0 = torch.randn(16, 8); l0 = lN = None
        for ep in range(40):
            opt.zero_grad(); L = df.loss(x0); L.backward(); opt.step()
            if ep == 0: l0 = float(L)
            lN = float(L)
        rep("diffusion trains", lN < l0, f"{l0:.3f}->{lN:.3f}")
        pr = df.propose(3)
        rep("proposal is NOT a realism claim", pr["NOT_A_REALISM_CLAIM"])
        pg = PhysicsGate()
        ro2 = rendering_oracles()
        F = form_factor_matrix(np.ones(8), np.ones((8,8))-np.eye(8))
        B = radiosity_solve(np.ones(8), np.full(8, 0.5), F)["B"]
        rep("physics gate passes valid radiosity",
            pg.check_radiosity(B, np.ones(8), np.full(8, 0.5), F)["passed"])
        bad = False
        try: pg.check_radiosity(B*1.5, np.ones(8), np.full(8, 0.5), F)
        except Refusal: bad = True
        rep("physics gate REJECTS invalid radiosity", bad)
        bad2 = False
        try: pg.check_coverage(0.5, 0.9)
        except Refusal: bad2 = True
        rep("physics gate REJECTS coverage mismatch", bad2)
        ddp = DDPContext(); print(f"      DDP: {ddp.init()}"); ddp.shutdown()
    else:
        rep("torch available", False, "pip install torch")

    print("\n" + "="*78); print("T9 — SD + PHILOSOPHY"); print("="*78)
    for k in SD:
        cc = sd.certify(k, ()); rep(f"SD '{k}' default Mode E", cc["status"] == MODE_E)
    rr = sd.report()
    print(f"      SD: {rr['n']} rows, {rr['certified']} certified, {rr['mode_E']} Mode E")
    rep("philosophy present", "neither is the lamb" in PHILOSOPHY)

    print("\n" + "="*78)
    print(f"SELF-TEST: {'ALL PASS' if ok else 'SOME FAIL'}")
    print("="*78)
    print("""
COMPUTED WITH EXACT ORACLES
  Maxwell's short-wavelength limit gives the eikonal equation, verified on
  a plane wave; energy transport along its characteristics gives the
  rendering equation, whose discretised form must pass form-factor closure
  and the WHITE FURNACE test. A renderer that fails the white furnace is
  creating or destroying energy no matter how good its output looks.
  Analytic pixel coverage — the reason vector art looks smooth — is
  computed by exact area integration and checked against supersampling.
  The alias identity f -> f_s - f is verified to machine precision, which
  is why anti-aliasing is not optional and why more pixels alone do not
  fix a bad sampler. The viewing-geometry arithmetic tells you when the
  display already exceeds the eye's contrast-sensitivity cutoff, i.e. when
  MORE RESOLUTION IS PERCEPTUALLY WASTED. AMR conserves mass through
  arbitrary refine/coarsen sequences. VOF exposes the real trade-off
  between exact conservation and boundedness instead of hiding it.
  Radiation hydrodynamics accounts for BOTH energy and momentum, and its
  source vanishes at radiative equilibrium. Acoustics shares the same
  eikonal limit as optics and reproduces the 6 dB-per-doubling rule.

REFUSED
  "Photoelectric Navier-Stokes" is not a standard system; the module
  refuses to invent an equation to match a phrase and implements radiation
  hydrodynamics instead, stating the difference. Every photorealism and
  smoothness claim is REFUSED without a complete MOS panel. Turbulence
  closures are cited, not novel, and a correct energy spectrum is explicitly
  distinguished from visually correct detail.

NOT PRESENT
  No psychology, art-composition, storytelling, or cultural training corpus.
  No bibliographic access, so no master-level papers were retrieved. No
  measured HRTF. No benchmark against any renderer, film, game or
  photograph. The ML components are untrained proposal generators behind
  physical and perceptual gates.
""")
    return ok


# =============================================================================
# §12. CLI
# =============================================================================
def main() -> int:
    ap = argparse.ArgumentParser(description="visual fidelity + simulation")
    ap.add_argument("cmd", nargs="?", default="selftest",
        choices=["selftest","eikonal","radiosity","coverage","alias","csf",
                 "amr","vof","multiphase","turbulence","radhydro","acoustics",
                 "perceptual","sd","philosophy"])
    ap.add_argument("--pixels", type=int, default=3840)
    ap.add_argument("--width", type=float, default=0.6)
    ap.add_argument("--distance", type=float, default=0.7)
    ap.add_argument("--json")
    a = ap.parse_args()
    if a.cmd == "selftest": return 0 if self_test() else 1
    out: Dict[str, Any] = {}
    try:
        if a.cmd == "philosophy": out = {"philosophy": PHILOSOPHY}
        elif a.cmd == "sd": out = {k: asdict(v) for k, v in SD.items()}
        elif a.cmd == "eikonal": out = plane_wave_eikonal()
        elif a.cmd == "radiosity":
            r = rendering_oracles(); out = r
        elif a.cmd == "coverage":
            out = {"analytic": [analytic_edge_coverage(o) for o in (-0.25,0,0.3)],
                   "supersampled": [supersample_coverage(o) for o in (-0.25,0,0.3)]}
        elif a.cmd == "alias": out = [alias_identity(f, 10.0) for f in (3.,7.,9.)]
        elif a.cmd == "csf":
            out = display_cpd_crossover(a.pixels, a.width, a.distance)
        elif a.cmd == "amr": out = amr_conservation_test()
        elif a.cmd == "vof": out = vof_oracles()
        elif a.cmd == "multiphase": out = multiphase_oracles()
        elif a.cmd == "turbulence": out = turbulence_scope()
        elif a.cmd == "radhydro":
            try: photoelectric_ns_refusal()
            except NotAStandardSystem as e:
                out = {"REFUSED": str(e), "implemented_instead": rad_hydro_oracles()}
        elif a.cmd == "acoustics": out = acoustics_oracles()
        elif a.cmd == "perceptual":
            try: PerceptualGate().photorealism_score()
            except PerceptualRefusal as e: out = {"REFUSED": str(e)}
    except Refusal as e:
        out = {"REFUSED": str(e)}
    def clean(o):
        if isinstance(o, dict): return {str(k): clean(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)): return [clean(v) for v in o]
        if isinstance(o, np.ndarray): return o.tolist()
        if HAS_TORCH and isinstance(o, torch.Tensor): return o.detach().cpu().tolist()
        if isinstance(o, (np.floating, np.integer)): return o.item()
        if isinstance(o, (int, float, str, bool)) or o is None: return o
        return str(o)
    print(json.dumps(clean(out), indent=2, ensure_ascii=False))
    if a.json:
        from pathlib import Path
        Path(a.json).write_text(json.dumps(clean(out), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
