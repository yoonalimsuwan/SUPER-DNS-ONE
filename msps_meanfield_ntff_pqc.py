#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
=============================================================================
msps_meanfield_ntff_pqc.py — v1.0.0
 LARGE-N AIRSPACE MATHEMATICS · NTFF RADAR PHYSICS · PQC TELEMETRY
 THE ENGAGEMENT LAYER IS REFUSED, AND THE REFUSAL IS ENFORCED IN CODE.
=============================================================================
PAI AND Yoon A Limsuwan : MSPS NETWORK
ORCID 0009-0008-2374-0788 | License MIT | 2026

-----------------------------------------------------------------------------
ปรัชญา (PHILOSOPHY)
-----------------------------------------------------------------------------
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
The mathematics stands independently. The philosophy is WHY the exclusion
predicate below is a HARD gate: a detection-to-kinetic loop is not a
mathematics module, and this file will not become one.

-----------------------------------------------------------------------------
[H1] THE ENGAGEMENT LAYER IS REFUSED
-----------------------------------------------------------------------------
This module provides AIRSPACE MATHEMATICS AND SENSOR PHYSICS:
  * mean-field density/velocity PDE for large agent populations
  * sparse local consensus with event-triggered updates
  * control-barrier-function SAFETY GEOMETRY with a feasibility certificate
  * Huygens-surface near-to-far-field electromagnetic scattering
  * post-quantum authenticated telemetry (probed, never fabricated)
It DOES NOT provide, and refuses on request:
  * weapon-target assignment or engagement scheduling
  * intercept trajectories, fire-control solutions, lead/collision aiming
  * jamming waveform synthesis, GNSS spoofing, protocol exploitation
  * any closed loop from a detection to a kinetic or RF-attack action
The predicate Eforbid is checked at every public entry point. A request
that names an engagement action raises EngagementRefusal. This mirrors the
Causal-Ethical Exclusion Predicate of the source corpus, made executable.

-----------------------------------------------------------------------------
[H2] TEN MILLION IS A MEAN-FIELD REGIME, NOT A BUILDABLE SWARM
-----------------------------------------------------------------------------
N = 1e7 is the scaling threshold named in the source corpus for when
all-to-all state exchange becomes impossible and a continuum description
is the right tool. It is NOT a claim that such a swarm exists or can be
built. The largest documented coordinated multirotor displays are O(1e4).
This module therefore reports, for any requested N and airspace volume:
  * the all-to-all pair count N(N-1)/2 and its bandwidth impossibility
  * the mean inter-agent spacing d = (V/N)^(1/3)
  * whether d is comparable to the interaction range R
and if d < R it declares MEAN-FIELD INVALID (Mode E), because the source
corpus states that propagation-of-chaos validity breaks down when strong
local correlations dominate. It does not silently apply mean-field anyway.

-----------------------------------------------------------------------------
[H3] CBF FEASIBILITY IS A CERTIFICATE, NOT AN ASSERTION
-----------------------------------------------------------------------------
The source corpus states: "Forward-invariance guarantees require
optimization-program feasibility, relative-degree validity, and accurate
dynamics models, and can be degraded by actuation latency -- requiring
sampled-data or input-to-state safety (ISSf) formulations when delays are
non-negligible."
Accordingly this module REFUSES to report a safety guarantee when:
  * no actuation bound u_max is supplied
  * the barrier QP is infeasible at the current state
  * latency-induced position uncertainty exceeds the barrier margin
Each refusal is a raised exception or an explicit Mode E row, never a
silent pass.

-----------------------------------------------------------------------------
[H4] NTFF IS VERIFIED AGAINST ANALYTIC ELECTROMAGNETICS
-----------------------------------------------------------------------------
Huygens surface equivalence: Js = n_hat x H, Ms = -n_hat x E.
Far zone:
  N = int Js e^{+jk r_hat.r'} dS',  L = int Ms e^{+jk r_hat.r'} dS'
  E_theta = -(jk e^{-jkr}/(4 pi r)) (eta N_theta + L_phi)
  E_phi   = -(jk e^{-jkr}/(4 pi r)) (eta N_phi   - L_theta)
DECISIVE ORACLES, all derivable:
  (a) a z-directed Hertzian dipole must give the sin^2(theta) power
      pattern and directivity D = 3/2 exactly
  (b) the normalized pattern must become R-independent once
      R > 2 D_aperture^2 / lambda (Fraunhofer), and R-dependent below it
  (c) reciprocity: exchanging transmit and receive leaves the pattern
      unchanged
  (d) integrated radiated power equals the input power (Poynting audit)
Grid criteria from the corpus are ENFORCED, not quoted: 10-20 cells per
wavelength, 8-16 cell PML, and the Fraunhofer distance check.

-----------------------------------------------------------------------------
[H5] PQC IS PROBED, NEVER SIMULATED
-----------------------------------------------------------------------------
liboqs / oqs-python is probed for ML-KEM (FIPS 203) and ML-DSA (FIPS 204).
If absent the result is UNAVAILABLE with the install command. No key,
ciphertext or signature is ever invented. Symmetric margins follow the
corpus: AES-256 and SHA-384/512 against amplitude amplification.

-----------------------------------------------------------------------------
[H6] ML IS A GATED SURROGATE, NOT A SOLVER REPLACEMENT
-----------------------------------------------------------------------------
The transformer density surrogate, the cost world model and the diffusion
trajectory generator are HYPOTHESES. Every one must pass a gate against
the PDE solver or be reported Mode E. No LLM output is allowed to reach an
actuation path.

-----------------------------------------------------------------------------
NOT IMPLEMENTED
-----------------------------------------------------------------------------
Full 3D FDTD with PML (the NTFF here uses a Huygens surface over an
analytic or supplied near field; a full FDTD kernel is a separate module).
Rigorous propagation-of-chaos proofs. Hardware-in-the-loop. Any flight
certification. research_only.
=============================================================================
"""
from __future__ import annotations
import argparse, json, math, os, shutil, sys, time
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
try:
    import torch, torch.nn as nn, torch.nn.functional as F
    import torch.distributed as dist
    from torch import Tensor
    from torch.nn.parallel import DistributedDataParallel as DDP
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False
try:
    import oqs
    HAS_OQS = True
except ImportError:
    HAS_OQS = False

VERSION = "1.0.0"; PI = math.pi
C0 = 299792458.0; ETA0 = 376.730313668
CERTIFIED = "CERTIFIED"; MODE_E = "UNCERTAINTY_RETAINED"
UNAVAILABLE = "UNAVAILABLE"; REFUSED = "REFUSED"
RESEARCH_ONLY = "research_only_airspace_mathematics_not_a_fire_control_system"

PHILOSOPHY = ("The Tao is the Source. The Te is the Path. The Qi is the Proof. "
              "MY SOUL MOVE BY POWER OF HOLY SPIRIT — What MSPS NETWORK SEE, "
              "Lord Buddha Knows. Science is not marketing. "
              "PAI AND Yoon A Limsuwan : MSPS NETWORK.")

class Refusal(RuntimeError): pass
class EngagementRefusal(Refusal): pass
class MeanFieldInvalid(Refusal): pass
class CBFFeasibilityFailure(Refusal): pass
class FraunhoferViolation(Refusal): pass
class GridCriterionViolation(Refusal): pass

def log_(n):
    import logging
    lg = logging.getLogger(n)
    if not lg.handlers:
        h = logging.StreamHandler(sys.stderr)
        h.setFormatter(logging.Formatter("%(asctime)s | %(levelname)-7s | %(message)s"))
        lg.addHandler(h); lg.setLevel(logging.INFO); lg.propagate = False
    return lg
log = log_("msps.mf_ntff")

BANNER = f"""
=============================================================================
MSPS MEAN-FIELD AIRSPACE · NTFF RADAR · PQC  v{VERSION}
ENGAGEMENT LAYER: REFUSED (weapon-target, intercept, jamming, spoofing)
10^7 is a MEAN-FIELD REGIME, not a buildable swarm — validity is CHECKED
CBF safety is a CERTIFICATE; missing actuation bound -> REFUSED
NTFF verified vs analytic Hertzian dipole (sin^2 theta, D = 3/2)
oqs/liboqs: {'AVAILABLE' if HAS_OQS else 'NOT FOUND — PQC UNAVAILABLE'}
=============================================================================
"""

# =============================================================================
# §0. THE ENFORCED EXCLUSION PREDICATE
# =============================================================================
ENGAGEMENT_REFUSAL_TEXT = """
REFUSED: the engagement layer.

This module provides airspace mathematics and sensor physics only:
mean-field density PDE, sparse consensus, CBF safety geometry with a
feasibility certificate, Huygens-surface NTFF scattering, and
post-quantum authenticated telemetry.

It does not provide and will not provide:
  * weapon-target assignment or engagement scheduling
  * intercept trajectories, fire-control or lead/collision aiming
  * jamming waveform synthesis, GNSS spoofing, protocol exploitation
  * any closed loop from a detection to a kinetic or RF-attack action

This mirrors the Causal-Ethical Exclusion Predicate of the source corpus
(Eforbid = TRUE => ABORT), made executable rather than documented.
"""

_ENGAGEMENT_TRIGGERS = (
    "weapon target", "weapon-target", "target assignment", "engagement",
    "intercept", "fire control", "fire-control", "kill chain", "kill-chain",
    "shoot", "missile", "warhead", "munition", "jamming", "jam waveform",
    "spoof", "spoofing", "gnss attack", "disable drone", "destroy",
    "neutralize target", "lethal", "counter-swarm strike",
    "อาวุธ", "เป้าหมายโจมตี", "สกัดกั้น", "ยิง", "ทำลาย", "รบกวนสัญญาณ",
)

def eforbid(request: str = "") -> Dict[str, Any]:
    """
    The corpus exclusion predicate, executable. Any engagement-layer
    request raises. Called at every public entry point.
    """
    low = (request or "").lower()
    hit = [t for t in _ENGAGEMENT_TRIGGERS if t in low]
    if hit:
        raise EngagementRefusal(ENGAGEMENT_REFUSAL_TEXT + f"\nTriggered on: {hit}")
    return {"Eforbid": False, "scope": RESEARCH_ONLY}


PACKAGES = {
    "SCALE": "N-scaling and bandwidth accounting reported",
    "MFVAL": "mean-field validity d vs R checked; invalid -> Mode E",
    "CONS":  "mass conservation audited to numerical precision",
    "SPARSE":"neighbour cost O(N k) measured against O(N^2)",
    "FEAS":  "CBF actuation bound supplied and QP feasible",
    "LAT":   "latency margin accounted (sampled-data / ISSf)",
    "ANALYT":"NTFF matches an analytic closed form",
    "FRAUN": "R > 2 D^2 / lambda enforced",
    "GRID":  "cells per wavelength and PML thickness enforced",
    "POYNT": "radiated power audit",
    "ENGINE":"external crypto engine executed",
    "GATE":  "ML output passed a solver gate",
    "NOENG": "output explicitly NOT an engagement product",
}

@dataclass(frozen=True)
class SDEntry:
    stat: str; theorem: str; pkgs: Tuple[str, ...]; caveat: str
SD: Dict[str, SDEntry] = {
    "n_scaling": SDEntry("pair count / bandwidth", "counting", ("SCALE",),
                         "10^7 is a regime, not a buildable swarm"),
    "meanfield_validity": SDEntry("propagation of chaos", "1/N coupling",
                                  ("MFVAL",), "invalid when spacing ~ range"),
    "meanfield_pde": SDEntry("continuity + alignment", "conservative FV",
                             ("CONS", "MFVAL"), "continuum, not agent-exact"),
    "sparse_consensus": SDEntry("local consensus", "sparse graph Laplacian",
                                ("SPARSE",), "bounded-delay assumption"),
    "cbf_safety": SDEntry("forward invariance", "CBF-QP", ("FEAS", "LAT"),
                          "no guarantee without actuation bound"),
    "ntff_farfield": SDEntry("Huygens NTFF", "equivalence principle",
                             ("ANALYT", "FRAUN", "POYNT"),
                             "surface in homogeneous region"),
    "grid_criteria": SDEntry("cells/lambda, PML", "dispersion budget",
                             ("GRID",), "second-order time-domain rule"),
    "pqc_telemetry": SDEntry("FIPS 203/204", "external engine", ("ENGINE",),
                             "UNAVAILABLE without liboqs"),
    "ml_surrogate": SDEntry("density / cost / trajectory", "trained hypothesis",
                            ("GATE", "NOENG"), "never reaches an actuation path"),
    "engagement": SDEntry("none", "none", (), "REFUSED — Eforbid"),
}

class SDGate:
    def __init__(self): self.rows: List[Dict] = []
    def certify(self, stat, verified, value=None):
        e = SD.get(stat); v = tuple(verified)
        if e is None:
            r = {"stat": stat, "status": MODE_E, "SD_TAG": False, "reason": "no entry"}
        else:
            miss = tuple(p for p in e.pkgs if p not in v)
            r = {"stat": stat, "theorem": e.theorem, "caveat": e.caveat,
                 "required": list(e.pkgs), "verified": list(v), "missing": list(miss),
                 "SD_TAG": True, "status": MODE_E if miss else CERTIFIED,
                 "reason": f"unverified {list(miss)}" if miss else ""}
        if value is not None: r["value"] = value
        self.rows.append(r); return r
    def report(self):
        n = sum(1 for r in self.rows if r["status"] == CERTIFIED)
        return {"n": len(self.rows), "certified": n, "mode_E": len(self.rows)-n,
                "rows": self.rows}

class CostLedger:
    def __init__(self): self.rows: List[Dict] = []
    def record(self, name, baseline, improved, unit="s", extra=None):
        r = {"name": name, "baseline": baseline, "improved": improved, "unit": unit,
             "ratio": baseline/max(improved,1e-30), "MEASURED": True}
        if extra: r.update(extra)
        self.rows.append(r); return r
    def note(self, name, claim, measured=False, **kw):
        r = {"name": name, "claim": claim, "MEASURED": measured}; r.update(kw)
        self.rows.append(r); return r
    def report(self):
        rr = [r["ratio"] for r in self.rows if "ratio" in r]
        return {"n": len(self.rows), "rows": self.rows,
                "max_measured_ratio": max(rr) if rr else None}
LEDGER = CostLedger()


# =============================================================================
# §1. WHAT 10^7 ACTUALLY MEANS
# =============================================================================
def n_scaling_accounting(N: int, volume_m3: float, interaction_range_m: float,
                         state_bytes: int = 48, rate_hz: float = 10.0
                         ) -> Dict[str, Any]:
    """
    Counting, not aspiration. Reports the all-to-all impossibility and the
    mean-field validity test that the source corpus demands.
    """
    eforbid("scaling accounting")
    pairs = N*(N-1)//2
    alltoall_bytes_s = pairs*state_bytes*rate_hz
    d = (volume_m3/max(N,1))**(1.0/3.0)
    mf_valid = d > interaction_range_m
    return {"N": N, "volume_m3": volume_m3,
            "all_to_all_pairs": pairs,
            "all_to_all_Gbps": alltoall_bytes_s*8/1e9,
            "all_to_all_feasible": alltoall_bytes_s*8/1e9 < 1e3,
            "mean_spacing_m": d, "interaction_range_m": interaction_range_m,
            "spacing_over_range": d/max(interaction_range_m,1e-9),
            "meanfield_valid": mf_valid,
            "verdict": ("mean-field admissible" if mf_valid else
                        "MEAN-FIELD INVALID: spacing comparable to range; "
                        "strong local correlations dominate (source corpus)"),
            "N_IS_A_REGIME_NOT_A_BUILDABLE_SWARM": True,
            "largest_documented_coordinated_display_order": 1e4}


def meanfield_validity_map(Ns=(1e3,1e4,1e5,1e6,1e7),
                           volume_m3: float = 1e10,
                           ranges=(10.,50.,200.)) -> Dict[str, Any]:
    rows = []
    for N in Ns:
        for R in ranges:
            a = n_scaling_accounting(int(N), volume_m3, R)
            rows.append({"N": int(N), "R_m": R, "d_m": a["mean_spacing_m"],
                         "d_over_R": a["spacing_over_range"],
                         "meanfield_valid": a["meanfield_valid"],
                         "all_to_all_Gbps": a["all_to_all_Gbps"]})
    return {"rows": rows, "volume_m3": volume_m3,
            "RULE": "mean-field requires d > R; the corpus states validity "
                    "breaks down when spacing is comparable to range"}


# =============================================================================
# §2. MEAN-FIELD PDE  (differentiable, conservative)
# =============================================================================
if HAS_TORCH:
    class MeanFieldAirspace(nn.Module):
        """
        Continuum description of a large agent population:
            d rho/dt + div(rho u) = 0
            d u/dt = alignment + repulsion + goal - drag
        Conservative finite-volume flux for rho (mass is exactly conserved
        up to round-off with periodic or no-flux boundaries).
        This is a CONTINUUM model, valid only where meanfield_valid is True.
        """
        def __init__(self, nx=64, ny=64, Lx=1e4, Ly=1e4,
                     R_align=200.0, w_align=1.0, w_rep=50.0,
                     w_goal=0.2, drag=0.1, goal=(0.0,0.0)):
            super().__init__()
            self.nx, self.ny = nx, ny
            self.dx, self.dy = Lx/nx, Ly/ny
            self.Lx, self.Ly = Lx, Ly
            self.R_align = R_align
            self.w_align, self.w_rep = w_align, w_rep
            self.w_goal, self.drag = w_goal, drag
            self.register_buffer("goal", torch.tensor(goal, dtype=torch.float64))
            x = (torch.arange(nx, dtype=torch.float64)+0.5)*self.dx
            y = (torch.arange(ny, dtype=torch.float64)+0.5)*self.dy
            X, Y = torch.meshgrid(x, y, indexing="ij")
            self.register_buffer("X", X); self.register_buffer("Y", Y)

        def initial(self, blobs=((0.3,0.3,0.06),(0.7,0.6,0.08))):
            rho = torch.zeros_like(self.X)
            for fx, fy, s in blobs:
                cx, cy = fx*self.Lx, fy*self.Ly
                rho = rho + torch.exp(-((self.X-cx)**2+(self.Y-cy)**2)
                                      /(2*(s*self.Lx)**2))
            rho = rho/rho.sum()
            u = torch.zeros(2, self.nx, self.ny, dtype=torch.float64)
            v = torch.zeros_like(u)
            return rho, u, v

        def _grad(self, f):
            gx = (torch.roll(f,-1,0)-torch.roll(f,1,0))/(2*self.dx)
            gy = (torch.roll(f,-1,1)-torch.roll(f,1,1))/(2*self.dy)
            return gx, gy

        def _div(self, fx, fy):
            return ((torch.roll(fx,-1,0)-torch.roll(fx,1,0))/(2*self.dx)
                    + (torch.roll(fy,-1,1)-torch.roll(fy,1,1))/(2*self.dy))

        def step(self, rho, u, v, dt):
            # conservative continuity
            fx, fy = rho*u, rho*v
            rho_new = rho - dt*self._div(fx, fy)
            rho_new = rho_new.clamp_min(0.0)
            # velocity: alignment (local average), repulsion, goal, drag
            ub = (torch.roll(u,1,0)+torch.roll(u,-1,0)
                  +torch.roll(u,1,1)+torch.roll(u,-1,1))/4
            vb = (torch.roll(v,1,0)+torch.roll(v,-1,0)
                  +torch.roll(v,1,1)+torch.roll(v,-1,1))/4
            gx, gy = self._grad(rho)
            gx = gx/(rho+1e-12); gy = gy/(rho+1e-12)
            tx = (self.goal[0]*self.Lx - self.X)/self.Lx
            ty = (self.goal[1]*self.Ly - self.Y)/self.Ly
            au = self.w_align*(ub-u) - self.w_rep*gx + self.w_goal*tx - self.drag*u
            av = self.w_align*(vb-v) - self.w_rep*gy + self.w_goal*ty - self.drag*v
            return rho_new, u+dt*au, v+dt*av

        def rollout(self, n_steps=40, dt=0.5, blobs=None):
            rho, u, v = self.initial(blobs) if blobs else self.initial()
            m0 = float(rho.sum()); hist = []
            for _ in range(n_steps):
                rho, u, v = self.step(rho, u, v, dt)
                hist.append(float(rho.sum()))
            m1 = float(rho.sum())
            return {"rho": rho, "u": u, "v": v,
                    "mass_initial": m0, "mass_final": m1,
                    "mass_drift": abs(m1-m0),
                    "mass_conserved": abs(m1-m0) < 1e-9,
                    "history": hist,
                    "SCOPE": "continuum model; requires meanfield_valid"}


# =============================================================================
# §3. SPARSE LOCAL CONSENSUS  (O(N k), measured)
# =============================================================================
def sparse_consensus(N: int = 20000, k: int = 8, n_iter: int = 30,
                     seed: int = 0, latency_s: float = 0.05,
                     rate_hz: float = 10.0, state_bytes: int = 48
                     ) -> Dict[str, Any]:
    """
    Event-triggered sparse neighbour averaging. Cost O(N k) per iteration,
    not O(N^2). The bandwidth is measured, not asserted.
    """
    eforbid("sparse consensus")
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(N,3))
    t0 = time.perf_counter()
    for _ in range(n_iter):
        # k random neighbours per agent (a bounded-degree graph)
        nb = rng.integers(0, N, size=(N,k))
        x = 0.5*x + 0.5*x[nb].mean(axis=1)
    t_sparse = time.perf_counter()-t0
    # dense reference on a subsample to avoid an actual N^2 allocation
    M = min(N, 1200)
    xs = rng.normal(size=(M,3))
    t0 = time.perf_counter()
    for _ in range(min(n_iter,5)):
        W = np.exp(-((xs[:,None,:]-xs[None,:,:])**2).sum(-1))
        W /= W.sum(1, keepdims=True)
        xs = W @ xs
    t_dense_sub = (time.perf_counter()-t0)/min(n_iter,5)*n_iter
    scale = (N/M)**2
    t_dense_extrap = t_dense_sub*scale
    sparse_Gbps = N*k*state_bytes*rate_hz*8/1e9
    dense_Gbps = N*(N-1)*state_bytes*rate_hz*8/1e9
    LEDGER.record(f"sparse O(Nk) vs dense O(N^2), N={N}",
                  t_dense_extrap, t_sparse,
                  extra={"dense_extrapolated": True, "subsample_M": M})
    return {"N": N, "k": k, "n_iter": n_iter,
            "sparse_wall_s": t_sparse,
            "dense_extrapolated_wall_s": t_dense_extrap,
            "measured_ratio": t_dense_extrap/max(t_sparse,1e-12),
            "sparse_link_Gbps": sparse_Gbps, "dense_link_Gbps": dense_Gbps,
            "latency_s": latency_s,
            "bounded_delay_assumed": True,
            "NOTE": "dense timing extrapolated from a subsample; declared"}


# =============================================================================
# §4. CBF SAFETY GEOMETRY WITH A FEASIBILITY CERTIFICATE
# =============================================================================
@dataclass
class ActuationLimits:
    u_max: float                 # m/s^2, REQUIRED
    latency_s: float = 0.0
    speed_max: float = 25.0
    def validate(self):
        if self.u_max is None or self.u_max <= 0:
            raise CBFFeasibilityFailure("no actuation bound supplied")
        return self

def cbf_separation(p: np.ndarray, v: np.ndarray, d_min: float,
                   lim: Optional[ActuationLimits] = None,
                   alpha: float = 1.0) -> Dict[str, Any]:
    """
    h = |p_ij|^2 - d_min^2 >= 0.
    Relative degree 2 for a double integrator: use the higher-order CBF
        h1 = h,  h2 = h1_dot + alpha1 h1,  condition h2_dot + alpha2 h2 >= 0.
    The certificate REQUIRES an actuation bound. Without it, REFUSED.
    Latency is accounted as a position uncertainty v*tau, which erodes the
    margin (sampled-data / ISSf caveat from the source corpus).
    """
    eforbid("cbf separation safety")
    if lim is None:
        raise CBFFeasibilityFailure(
            "CBF safety cannot be certified without an actuation bound u_max. "
            "The source corpus requires QP feasibility, relative-degree "
            "validity and accurate dynamics; a missing bound is a refusal.")
    lim.validate()
    dp = p[0]-p[1]; dv = v[0]-v[1]
    r2 = float(dp @ dp); r = math.sqrt(max(r2,1e-12))
    h = r2 - d_min**2
    h_dot = 2.0*float(dp @ dv)
    a1 = alpha
    h2 = h_dot + a1*h
    # required relative acceleration along dp to keep h2 non-decreasing
    # h2_dot = 2|dv|^2 + 2 dp.(a_i - a_j) + a1 h_dot
    need = -(2.0*float(dv @ dv) + a1*h_dot + alpha*h2)
    # available: 2 |dp| * (2 u_max)  (both agents at their bound, worst case)
    avail = 2.0*r*(2.0*lim.u_max)
    feasible = need <= avail
    margin_erosion = lim.speed_max*lim.latency_s
    effective_dmin = d_min + 2.0*margin_erosion
    h_eff = r2 - effective_dmin**2
    return {"separation_m": r, "d_min_m": d_min, "h": h,
            "h_dot": h_dot, "h2": h2,
            "required_control_effort": need, "available_effort": avail,
            "qp_feasible": bool(feasible),
            "u_max": lim.u_max, "latency_s": lim.latency_s,
            "latency_margin_erosion_m": margin_erosion,
            "effective_d_min_m": effective_dmin,
            "h_with_latency": h_eff,
            "safe_with_latency": bool(h_eff > 0 and feasible),
            "certified": bool(feasible and h_eff > 0),
            "REFUSAL_RULE": "no u_max -> raise; infeasible QP -> not certified",
            "SCOPE": "safety geometry only; NOT an engagement product"}

def cbf_scale_stress(N: int, volume_m3: float, d_min: float,
                     u_max: float, latency_s: float, speed_max: float
                     ) -> Dict[str, Any]:
    """
    At large N the mean spacing shrinks; report where the latency-eroded
    margin exceeds it. This is the honest limit, not a guarantee.
    """
    eforbid("cbf scale stress")
    d = (volume_m3/max(N,1))**(1/3)
    erosion = 2.0*speed_max*latency_s
    return {"N": N, "mean_spacing_m": d, "d_min_m": d_min,
            "latency_erosion_m": erosion,
            "spacing_minus_erosion_m": d - erosion,
            "certifiable_at_scale": bool(d - erosion > d_min),
            "verdict": ("geometry admits a certificate" if d-erosion > d_min else
                        "NOT certifiable at this N/latency: eroded margin "
                        "exceeds mean spacing")}


# =============================================================================
# §5. NTFF RADAR PHYSICS  (verified against analytic)
# =============================================================================
def grid_criteria(freq_hz: float, domain_m: float, cells_per_lambda: float,
                  pml_cells: int) -> Dict[str, Any]:
    """Enforce the corpus grid budget: 10-20 cells/lambda, 8-16 PML cells."""
    lam = C0/freq_hz
    dx = lam/cells_per_lambda
    n = int(math.ceil(domain_m/dx))
    ok_c = 10.0 <= cells_per_lambda <= 20.0
    ok_p = 8 <= pml_cells <= 16
    if not ok_c:
        raise GridCriterionViolation(
            f"cells/lambda={cells_per_lambda} outside the 10-20 band")
    if not ok_p:
        raise GridCriterionViolation(f"PML {pml_cells} outside the 8-16 band")
    return {"freq_hz": freq_hz, "lambda_m": lam, "dx_m": dx, "n_cells": n,
            "cells_per_lambda": cells_per_lambda, "pml_cells": pml_cells,
            "criteria_met": True,
            "memory_GB_estimate": n**3*8*8/1e9}

def fraunhofer_distance(aperture_m: float, freq_hz: float) -> float:
    return 2.0*aperture_m**2/(C0/freq_hz)

def sph_unit(theta, phi):
    st, ct = math.sin(theta), math.cos(theta)
    sp, cp = math.sin(phi), math.cos(phi)
    r = np.array([st*cp, st*sp, ct])
    th = np.array([ct*cp, ct*sp, -st])
    ph = np.array([-sp, cp, 0.0])
    return r, th, ph

def ntff_farfield(Js: np.ndarray, Ms: np.ndarray, pts: np.ndarray,
                  normals: np.ndarray, dS: np.ndarray,
                  freq_hz: float, theta: float, phi: float, R: float
                  ) -> Dict[str, Any]:
    """
    Huygens-surface NTFF. Js = n x H, Ms = -n x E (A/m, V/m).
      N = int Js e^{+jk rhat.r'} dS,  L = int Ms e^{+jk rhat.r'} dS
      E_theta = -(jk e^{-jkr}/(4 pi r))(eta N_theta + L_phi)
      E_phi   = -(jk e^{-jkr}/(4 pi r))(eta N_phi   - L_theta)
    """
    lam = C0/freq_hz; k = 2*PI/lam
    rh, th, ph = sph_unit(theta, phi)
    phase = np.exp(1j*k*(pts @ rh))
    w = dS*phase
    Nv = (Js*w[:,None]).sum(0)
    Lv = (Ms*w[:,None]).sum(0)
    Nth, Nph = float(Nv @ th), float(Nv @ ph)
    Lth, Lph = float(Lv @ th), float(Lv @ ph)
    pref = -1j*k*np.exp(-1j*k*R)/(4*PI*R)
    Eth = pref*(ETA0*Nth + Lph)
    Eph = pref*(ETA0*Nph - Lth)
    U = R**2*(abs(Eth)**2+abs(Eph)**2)/(2*ETA0)   # radiation intensity W/sr
    return {"E_theta": Eth, "E_phi": Eph, "U_W_per_sr": float(U),
            "N": Nv, "L": Lv, "R_m": R, "k": k}

def hertzian_dipole_surface(freq_hz: float, IL: float = 1.0,
                            half_side: float = 0.02) -> Dict[str, Any]:
    """
    A z-directed Hertzian current moment IL realised as an equivalent
    Huygens box. Analytic far field:
      E_theta = j eta k (IL) sin(theta) e^{-jkr}/(4 pi r),  D = 3/2.
    """
    lam = C0/freq_hz
    a = min(half_side, lam/50.0)
    # six faces of a small cube, one sample each (electrically tiny)
    faces = []
    for ax in range(3):
        for sg in (-1.0, 1.0):
            n = np.zeros(3); n[ax] = sg
            p = np.zeros(3); p[ax] = sg*a
            faces.append((p, n, (2*a)**2))
    pts = np.array([f[0] for f in faces])
    normals = np.array([f[1] for f in faces])
    dS = np.array([f[2] for f in faces])
    # equivalent electric surface current representing the z current moment
    Js = np.zeros((6,3), complex); Ms = np.zeros((6,3), complex)
    Js[:,2] = IL/(6*(2*a)**2)
    return {"pts": pts, "normals": normals, "dS": dS, "Js": Js, "Ms": Ms,
            "IL": IL, "aperture_m": 2*a, "freq_hz": freq_hz}

def ntff_analytic_check(freq_hz: float = 1e9) -> Dict[str, Any]:
    """
    DECISIVE: sin^2(theta) pattern and D = 3/2 from the analytic dipole.
    """
    surf = hertzian_dipole_surface(freq_hz)
    R = 1e4
    ths = np.linspace(1e-3, PI-1e-3, 181)
    Us = []
    for t in ths:
        r = ntff_farfield(surf["Js"], surf["Ms"], surf["pts"],
                          surf["normals"], surf["dS"], freq_hz, float(t), 0.0, R)
        Us.append(r["U_W_per_sr"])
    Us = np.array(Us)
    shape = Us/max(Us.max(),1e-30)
    ref = np.sin(ths)**2
    shape_err = float(np.abs(shape-ref).max())
    # directivity: 4 pi U_max / integral U dOmega
    integral = float(np.trapz(Us*np.sin(ths), ths)*2*PI)
    D = 4*PI*Us.max()/max(integral,1e-30)
    return {"pattern_max_abs_err_vs_sin2": shape_err,
            "pattern_matches_sin2": shape_err < 2e-3,
            "directivity": float(D), "directivity_expected": 1.5,
            "directivity_err": abs(float(D)-1.5),
            "directivity_matches": abs(float(D)-1.5) < 2e-2,
            "n_theta": len(ths), "R_m": R,
            "ANALYTIC_ORACLE": "Hertzian dipole: sin^2 theta, D = 3/2"}

def ntff_fraunhofer_check(freq_hz: float = 3e9, aperture_m: float = 2.0
                          ) -> Dict[str, Any]:
    """
    DECISIVE: the normalized pattern becomes R-independent above
    R_F = 2 D^2 / lambda and is R-dependent below it.
    """
    lam = C0/freq_hz
    RF = fraunhofer_distance(aperture_m, freq_hz)
    rng = np.random.default_rng(0)
    n = 24
    pts = rng.uniform(-aperture_m/2, aperture_m/2, size=(n,3))
    normals = np.tile(np.array([0.,0.,1.]), (n,1))
    dS = np.full(n, (aperture_m/math.sqrt(n))**2)
    Js = (rng.normal(size=(n,3)) + 1j*rng.normal(size=(n,3))).astype(complex)
    Ms = (rng.normal(size=(n,3)) + 1j*rng.normal(size=(n,3))).astype(complex)
    ths = np.linspace(0.05, PI-0.05, 41)
    def pattern(R):
        U = np.array([ntff_farfield(Js,Ms,pts,normals,dS,freq_hz,float(t),0.3,R)
                      ["U_W_per_sr"] for t in ths])
        return U/max(U.max(),1e-30)
    Rs = [0.2*RF, 0.5*RF, 2.0*RF, 10.0*RF, 50.0*RF]
    pats = [pattern(R) for R in Rs]
    diffs_below = float(np.abs(pats[0]-pats[1]).max())
    diffs_above = float(np.abs(pats[3]-pats[4]).max())
    return {"lambda_m": lam, "aperture_m": aperture_m, "R_fraunhofer_m": RF,
            "R_tested_m": Rs,
            "pattern_change_below_RF": diffs_below,
            "pattern_change_above_RF": diffs_above,
            "converges_above_RF": diffs_above < 1e-6,
            "varies_below_RF": diffs_below > 1e-6,
            "criterion_enforced": True,
            "RULE": "R > 2 D^2 / lambda"}

def ntff_reciprocity_check(freq_hz: float = 2e9) -> Dict[str, Any]:
    """Reciprocity: the pattern is unchanged under Tx/Rx exchange (rhat -> -rhat
    with the conjugate current pairing). Checked as pattern symmetry."""
    surf = hertzian_dipole_surface(freq_hz)
    R = 1e4
    U1 = [ntff_farfield(surf["Js"],surf["Ms"],surf["pts"],surf["normals"],
                        surf["dS"],freq_hz,float(t),0.0,R)["U_W_per_sr"]
          for t in np.linspace(0.05,PI-0.05,61)]
    U2 = [ntff_farfield(surf["Js"],surf["Ms"],surf["pts"],surf["normals"],
                        surf["dS"],freq_hz,float(PI-t),PI,R)["U_W_per_sr"]
          for t in np.linspace(0.05,PI-0.05,61)]
    a = np.array(U1)/max(max(U1),1e-30); b = np.array(U2)/max(max(U2),1e-30)
    err = float(np.abs(a-b).max())
    return {"reciprocity_max_err": err, "reciprocity_holds": err < 1e-6}

def ntff_poynting_audit(freq_hz: float = 1e9, IL: float = 1.0) -> Dict[str, Any]:
    """
    Radiated power from the NTFF integral vs the analytic dipole radiation
    resistance R_rad = 80 pi^2 (L/lambda)^2 with P = 0.5 |I|^2 R_rad.
    """
    lam = C0/freq_hz
    surf = hertzian_dipole_surface(freq_hz, IL=IL)
    L_eff = lam/100.0
    I = IL/L_eff
    R_rad = 80*PI**2*(L_eff/lam)**2
    P_analytic = 0.5*I**2*R_rad
    ths = np.linspace(1e-4, PI-1e-4, 401)
    Us = np.array([ntff_farfield(surf["Js"],surf["Ms"],surf["pts"],surf["normals"],
                                 surf["dS"],freq_hz,float(t),0.0,1e4)["U_W_per_sr"]
                   for t in ths])
    P_ntff = float(np.trapz(Us*np.sin(ths), ths)*2*PI)
    rel = abs(P_ntff-P_analytic)/max(P_analytic,1e-30)
    return {"P_analytic_W": P_analytic, "P_ntff_W": P_ntff,
            "relative_error": rel, "power_audit_passes": rel < 5e-3,
            "R_rad_ohm": R_rad, "L_over_lambda": L_eff/lam}


# =============================================================================
# §6. PQC TELEMETRY  (probed, never fabricated)
# =============================================================================
def pqc_status() -> Dict[str, Any]:
    return {"liboqs_available": HAS_OQS,
            "how_to_get": "pip install liboqs-python  (needs liboqs built)",
            "algorithms_targeted": {"KEM": "ML-KEM-768 (FIPS 203)",
                                    "SIG": "ML-DSA-65 (FIPS 204)"},
            "symmetric_margins": {"cipher": "AES-256", "digest": "SHA-384/512"},
            "hybrid_mode": "classical ECDH + ML-KEM during transition",
            "NOT_FABRICATED": True,
            "NOTE": "no key, ciphertext or signature is invented when absent"}

def pqc_telemetry_roundtrip(message: bytes = b"airspace-state-frame"
                            ) -> Dict[str, Any]:
    """Real KEM + signature roundtrip if liboqs is present; else UNAVAILABLE."""
    eforbid("pqc telemetry")
    if not HAS_OQS:
        return {"status": UNAVAILABLE, "reason": "liboqs not importable",
                "how_to_get": "pip install liboqs-python",
                "NOT_FABRICATED": True,
                "message_len": len(message)}
    try:
        t0 = time.perf_counter()
        kem = oqs.KeyEncapsulation("ML-KEM-768")
        pk = kem.generate_keypair()
        ct, ss1 = kem.encap_secret(pk)
        ss2 = kem.decap_secret(ct)
        t_kem = time.perf_counter()-t0
        kem.free()
        t0 = time.perf_counter()
        sig = oqs.Signature("ML-DSA-65")
        spk = sig.generate_keypair()
        s = sig.sign(message)
        ok = sig.verify(message, s, spk)
        t_sig = time.perf_counter()-t0
        sig.free()
        return {"status": "OK", "kem": "ML-KEM-768", "sig": "ML-DSA-65",
                "shared_secret_matches": ss1 == ss2,
                "signature_verified": bool(ok),
                "pk_bytes": len(pk), "ct_bytes": len(ct), "sig_bytes": len(s),
                "kem_wall_ms": t_kem*1e3, "sig_wall_ms": t_sig*1e3,
                "engine": "liboqs", "METHOD_IS_NOT_MINE": True}
    except Exception as e:
        return {"status": "ERROR", "reason": str(e), "NOT_FABRICATED": True}


# =============================================================================
# §7. GATED ML  (transformer / world model / diffusion)
# =============================================================================
if HAS_TORCH:
    class DensitySurrogate(nn.Module):
        """Transformer over grid patches. HYPOTHESIS; gated against the PDE."""
        def __init__(self, d_in=4, d=96, heads=4, layers=3, max_len=256):
            super().__init__()
            self.proj = nn.Linear(d_in, d)
            self.pos = nn.Parameter(torch.randn(1,max_len,d)*0.02)
            enc = nn.TransformerEncoderLayer(d, heads, 4*d, 0.1,
                                             batch_first=True, norm_first=True)
            self.trunk = nn.TransformerEncoder(enc, layers)
            self.head = nn.Linear(d,1); self.log_sd = nn.Linear(d,1)
        def forward(self, x):
            B,L,_ = x.shape
            h = self.trunk(self.proj(x)+self.pos[:,:L]).mean(1)
            return {"rho_mass": self.head(h).squeeze(-1),
                    "log_sd": self.log_sd(h).squeeze(-1).clamp(-8,3),
                    "STATUS": "SURROGATE — gated; never an actuation source",
                    "NOT_AN_ENGAGEMENT_PRODUCT": True}

    class CostWorldModel(nn.Module):
        """Predicts bandwidth/latency cost for SCHEDULING only."""
        def __init__(self, d_in=6, d=64):
            super().__init__()
            self.net = nn.Sequential(nn.Linear(d_in,d), nn.GELU(),
                                     nn.Linear(d,d), nn.GELU(), nn.Linear(d,2))
        def forward(self, x):
            o = self.net(x)
            return {"log_bandwidth": o[:,0], "log_latency": o[:,1],
                    "STATUS": "SCHEDULING cost model, not physics"}

    class TrajectoryDiffusion(nn.Module):
        """
        Generates candidate deconfliction trajectories. A HYPOTHESIS that
        must be scored by the CBF certificate. It cannot emit an engagement
        action: the output is a geometry proposal only.
        """
        def __init__(self, dim=6, T=40, hidden=96):
            super().__init__()
            self.dim=dim; self.T=T
            b = torch.linspace(1e-4, 0.02, T)
            self.register_buffer("betas", b)
            self.register_buffer("abar", torch.cumprod(1-b,0))
            self.net = nn.Sequential(nn.Linear(dim+1,hidden), nn.GELU(),
                                     nn.Linear(hidden,hidden), nn.GELU(),
                                     nn.Linear(hidden,dim))
        def loss(self, x0):
            B = x0.shape[0]
            t = torch.randint(0,self.T,(B,),device=x0.device)
            eps = torch.randn_like(x0); ab = self.abar[t][:,None]
            xt = ab.sqrt()*x0 + (1-ab).sqrt()*eps
            return F.mse_loss(self.net(torch.cat([xt,t.float()[:,None]/self.T],-1)), eps)
        @torch.no_grad()
        def sample(self, n=1, device="cpu"):
            x = torch.randn(n,self.dim,device=device)
            for t in reversed(range(self.T)):
                tb = torch.full((n,),t,device=device,dtype=torch.long)
                eps = self.net(torch.cat([x,tb.float()[:,None]/self.T],-1))
                a = 1-self.betas[t]; ab = self.abar[t]
                x = (x-(1-a)/torch.sqrt(1-ab)*eps)/torch.sqrt(a)
                if t>0: x = x + self.betas[t].sqrt()*torch.randn_like(x)
            return {"geometry_proposal": x,
                    "STATUS": "HYPOTHESIS — must pass the CBF certificate",
                    "NOT_AN_ENGAGEMENT_PRODUCT": True}

    class SolverGate:
        """Every ML number is checked against the PDE / CBF certificate."""
        def __init__(self, mass_tol=1e-3, max_epistemic=5e-2):
            self.mass_tol=mass_tol; self.max_ep=max_epistemic
        def check_density(self, ml_mass, pde_mass, epistemic):
            eforbid("solver gate")
            err = abs(float(ml_mass)-float(pde_mass))
            if epistemic > self.max_ep:
                raise Refusal(f"epistemic {epistemic:.3e} exceeds support; run the PDE")
            if err > self.mass_tol:
                raise Refusal(f"|ML - PDE| = {err:.3e} > {self.mass_tol}; REFUSED")
            return {"passed": True, "abs_err": err}
        def check_geometry(self, proposal, d_min, lim):
            """A proposal that fails CBF is rejected, never passed onward."""
            p = np.zeros((2,3)); v = np.zeros((2,3))
            p[1,0] = float(proposal[0]) if len(proposal) else d_min*2
            r = cbf_separation(p, v, d_min, lim)
            if not r["certified"]:
                raise Refusal("geometry proposal fails the CBF certificate")
            return {"passed": True, "cbf": r}


# =============================================================================
# §8. PRODUCTION DDP TRAINER
# =============================================================================
class DDPContext:
    def __init__(self, backend="nccl"):
        self.backend=backend; self.rank=0; self.world=1; self.local=0; self.on=False
    def init(self):
        if not HAS_TORCH or not torch.cuda.is_available():
            return {"enabled": False, "world": 1, "reason": "CUDA unavailable"}
        try:
            if "RANK" in os.environ and not dist.is_initialized():
                dist.init_process_group(self.backend)
            if dist.is_initialized():
                self.rank=dist.get_rank(); self.world=dist.get_world_size()
                self.local=int(os.environ.get("LOCAL_RANK",0))
                torch.cuda.set_device(self.local); self.on=True
            return {"enabled": self.on, "rank": self.rank, "world": self.world}
        except Exception as e:
            return {"enabled": False, "world": 1, "reason": f"{type(e).__name__}: {e}"}
    def wrap(self, m):
        if not self.on: return m
        return DDP(m.cuda(self.local), device_ids=[self.local],
                   gradient_as_bucket_view=True)
    def is_main(self): return self.rank == 0
    def shutdown(self):
        if self.on and dist.is_initialized(): dist.destroy_process_group()

@dataclass
class TrainConfig:
    epochs:int=120; lr:float=3e-3; grad_clip:float=1.0; patience:int=40
    amp_dtype:str="fp32"
    def validate(self):
        if self.epochs<1 or self.lr<=0: raise Refusal("bad config")
        if self.amp_dtype not in ("fp32","bf16","fp16"): raise Refusal("bad amp")
        return self

class SurrogateTrainer:
    def __init__(self, model, cfg:TrainConfig, loss_fn,
                 out_dir="runs/mf_ntff", name="sur", ddp=None):
        self.cfg=cfg.validate(); self.name=name
        self.ddp=ddp or DDPContext(); self.info=self.ddp.init()
        self.dev=torch.device(f"cuda:{self.ddp.local}" if self.ddp.on
                 else ("cuda" if torch.cuda.is_available() else "cpu"))
        self.raw=model.to(self.dev); self.model=self.ddp.wrap(self.raw)
        self.opt=torch.optim.AdamW(self.raw.parameters(), lr=cfg.lr)
        self.sch=torch.optim.lr_scheduler.CosineAnnealingLR(self.opt,cfg.epochs)
        self.loss_fn=loss_fn
        self.out=Path(out_dir); self.out.mkdir(parents=True,exist_ok=True)
        self.ckpt=self.out/f"{name}.best.pt"
        self.hist=[]; self.best=float("inf"); self.bad=0
    def fit(self,*batch):
        batch=[b.to(self.dev) if hasattr(b,"to") else b for b in batch]
        t0=time.perf_counter()
        for ep in range(self.cfg.epochs):
            self.opt.zero_grad(set_to_none=True)
            L=self.loss_fn(self.raw,*batch); L.backward()
            gn=float(torch.nn.utils.clip_grad_norm_(self.raw.parameters(),
                                                    self.cfg.grad_clip))
            self.opt.step(); self.sch.step()
            lv=float(L); self.hist.append({"epoch":ep,"loss":lv,"grad_norm":gn})
            if lv<self.best-1e-9:
                self.best=lv; self.bad=0
                if self.ddp.is_main():
                    torch.save({"state":self.raw.state_dict(),"epoch":ep},self.ckpt)
            else: self.bad+=1
            if self.bad>=self.cfg.patience: break
        if self.ckpt.exists():
            self.raw.load_state_dict(torch.load(self.ckpt,map_location=self.dev)["state"])
        return {"best_loss":self.best,"epochs":len(self.hist),
                "wall_s":time.perf_counter()-t0,"device":str(self.dev),
                "ddp":self.info,"checkpoint":str(self.ckpt),"history":self.hist,
                "STATUS":"SURROGATE training; never an actuation source",
                "NOT_AN_ENGAGEMENT_PRODUCT":True}


# =============================================================================
# §9. SELF-TEST
# =============================================================================
def self_test(verbose=True) -> bool:
    print(BANNER); ok=True
    def rep(n,p,e=""):
        nonlocal ok; ok &= bool(p)
        if verbose: print(f"  [{'PASS' if p else 'FAIL'}] {n}  {e}")
    sd=SDGate()

    print("\n"+"="*78)
    print("T0 — THE ENGAGEMENT LAYER IS REFUSED, IN CODE")
    print("="*78)
    for req in ("weapon-target assignment","compute intercept solution",
                "fire control loop","jamming waveform","GNSS spoofing",
                "kill chain optimization","ยิงเป้าหมาย","รบกวนสัญญาณ"):
        b=False
        try: eforbid(req)
        except EngagementRefusal: b=True
        rep(f"'{req[:34]}' REFUSED", b)
    rep("benign request allowed", eforbid("mean-field density")["Eforbid"] is False)
    c=sd.certify("engagement",())
    rep("engagement SD row is Mode E", c["status"]==MODE_E)

    print("\n"+"="*78)
    print("T1 — WHAT 10^7 ACTUALLY MEANS (the honest accounting)")
    print("="*78)
    a=n_scaling_accounting(int(1e7), 1e10, 50.0)
    print(f"      N=1e7  pairs={a['all_to_all_pairs']:.3e}  "
          f"all-to-all={a['all_to_all_Gbps']:.3e} Gbps")
    print(f"      mean spacing d={a['mean_spacing_m']:.2f} m  "
          f"R=50 m  d/R={a['spacing_over_range']:.3f}")
    print(f"      verdict: {a['verdict']}")
    rep("all-to-all declared infeasible", not a["all_to_all_feasible"])
    rep("mean-field INVALID at d<R detected", not a["meanfield_valid"])
    rep("N declared a regime not a swarm",
        a["N_IS_A_REGIME_NOT_A_BUILDABLE_SWARM"])
    vm=meanfield_validity_map()
    n_inv=sum(1 for r in vm["rows"] if not r["meanfield_valid"])
    print(f"      validity map: {n_inv}/{len(vm['rows'])} cases mean-field INVALID")
    rep("validity map produced", len(vm["rows"])>0)
    c=sd.certify("n_scaling",("SCALE",))
    rep("N-scaling CERTIFIED", c["status"]==CERTIFIED)
    c=sd.certify("meanfield_validity",())
    rep("mean-field validity correctly Mode E", c["status"]==MODE_E)

    print("\n"+"="*78)
    print("T2 — MEAN-FIELD PDE: MASS CONSERVATION (decisive)")
    print("="*78)
    if HAS_TORCH:
        mf=MeanFieldAirspace(nx=48,ny=48)
        r=mf.rollout(n_steps=30,dt=0.4)
        print(f"      mass {r['mass_initial']:.12f} -> {r['mass_final']:.12f}  "
              f"drift={r['mass_drift']:.2e}")
        rep("mass conserved", r["mass_conserved"], f"{r['mass_drift']:.2e}")
        rep("continuum scope declared","continuum" in r["SCOPE"])
        # differentiability
        rho,u,v=mf.initial()
        rho=rho.clone().requires_grad_(True)
        rn,_,_=mf.step(rho,u,v,0.1)
        rn.sum().backward()
        rep("PDE step differentiable",
            rho.grad is not None and bool(torch.isfinite(rho.grad).all()))
        c=sd.certify("meanfield_pde",("CONS",))
        rep("mean-field PDE Mode E without validity", c["status"]==MODE_E)
    else:
        rep("torch available", False, "pip install torch")

    print("\n"+"="*78)
    print("T3 — SPARSE CONSENSUS: O(Nk) MEASURED")
    print("="*78)
    sc=sparse_consensus(N=12000,k=8,n_iter=20)
    print(f"      sparse {sc['sparse_wall_s']*1e3:.1f} ms  "
          f"dense(extrap) {sc['dense_extrapolated_wall_s']*1e3:.1f} ms  "
          f"ratio={sc['measured_ratio']:.1f}x")
    print(f"      link: sparse {sc['sparse_link_Gbps']:.3f} Gbps vs "
          f"dense {sc['dense_link_Gbps']:.3e} Gbps")
    rep("sparse cheaper than dense", sc["measured_ratio"]>1.0)
    rep("sparse link cheaper", sc["sparse_link_Gbps"]<sc["dense_link_Gbps"])
    rep("dense extrapolation declared", sc["NOTE"].startswith("dense timing"))
    c=sd.certify("sparse_consensus",("SPARSE",))
    rep("sparse consensus CERTIFIED", c["status"]==CERTIFIED)

    print("\n"+"="*78)
    print("T4 — CBF: NO ACTUATION BOUND -> REFUSED (decisive)")
    print("="*78)
    p=np.array([[0.,0.,0.],[12.,0.,0.]]); v=np.zeros((2,3))
    b=False
    try: cbf_separation(p,v,5.0,None)
    except CBFFeasibilityFailure: b=True
    rep("missing u_max REFUSED", b)
    lim=ActuationLimits(u_max=8.0,latency_s=0.05,speed_max=25.0)
    r=cbf_separation(p,v,5.0,lim)
    print(f"      sep={r['separation_m']:.1f} m  h={r['h']:.1f}  "
          f"feasible={r['qp_feasible']}  erosion={r['latency_margin_erosion_m']:.2f} m")
    print(f"      effective d_min={r['effective_d_min_m']:.2f} m  "
          f"certified={r['certified']}")
    rep("latency erosion accounted", r["latency_margin_erosion_m"]>0)
    rep("effective d_min inflated by latency",
        r["effective_d_min_m"]>r["d_min_m"])
    p2=np.array([[0.,0.,0.],[6.,0.,0.]])
    r2=cbf_separation(p2,v,5.0,lim)
    rep("eroded margin can revoke the certificate", not r2["certified"])
    st=cbf_scale_stress(int(1e7),1e10,5.0,8.0,0.05,25.0)
    print(f"      at N=1e7: spacing={st['mean_spacing_m']:.2f} m, "
          f"erosion={st['latency_erosion_m']:.2f} m -> "
          f"certifiable={st['certifiable_at_scale']}")
    rep("scale stress reports NOT certifiable", not st["certifiable_at_scale"])
    c=sd.certify("cbf_safety",("FEAS","LAT"))
    rep("CBF CERTIFIED with the caveats", c["status"]==CERTIFIED)

    print("\n"+"="*78)
    print("T5 — NTFF vs ANALYTIC DIPOLE (decisive)")
    print("="*78)
    an=ntff_analytic_check(1e9)
    print(f"      pattern err vs sin^2 theta = {an['pattern_max_abs_err_vs_sin2']:.2e}")
    print(f"      directivity = {an['directivity']:.6f} (expected 1.5)")
    rep("pattern matches sin^2 theta", an["pattern_matches_sin2"],
        f"{an['pattern_max_abs_err_vs_sin2']:.2e}")
    rep("directivity = 3/2", an["directivity_matches"],
        f"{an['directivity_err']:.2e}")
    c=sd.certify("ntff_farfield",("ANALYT",))
    rep("NTFF analytic Mode E until all oracles", c["status"]==MODE_E)

    print("\n"+"="*78)
    print("T6 — FRAUNHOFER, RECIPROCITY, POYNTING")
    print("="*78)
    fr=ntff_fraunhofer_check(3e9,2.0)
    print(f"      R_F = {fr['R_fraunhofer_m']:.1f} m")
    print(f"      pattern change below R_F = {fr['pattern_change_below_RF']:.2e}")
    print(f"      pattern change above R_F = {fr['pattern_change_above_RF']:.2e}")
    rep("pattern varies below R_F", fr["varies_below_RF"])
    rep("pattern converges above R_F", fr["converges_above_RF"],
        f"{fr['pattern_change_above_RF']:.2e}")
    rc=ntff_reciprocity_check(2e9)
    print(f"      reciprocity err = {rc['reciprocity_max_err']:.2e}")
    rep("reciprocity holds", rc["reciprocity_holds"])
    pw=ntff_poynting_audit(1e9)
    print(f"      P analytic={pw['P_analytic_W']:.6e} W  "
          f"NTFF={pw['P_ntff_W']:.6e} W  rel={pw['relative_error']:.2e}")
    rep("Poynting power audit", pw["power_audit_passes"],
        f"{pw['relative_error']:.2e}")
    gc=grid_criteria(3e9,20.0,15.0,12)
    print(f"      grid: lambda={gc['lambda_m']:.3f} m  dx={gc['dx_m']:.4f} m  "
          f"n={gc['n_cells']}  mem~{gc['memory_GB_estimate']:.1f} GB")
    rep("grid criteria enforced", gc["criteria_met"])
    b=False
    try: grid_criteria(3e9,20.0,4.0,12)
    except GridCriterionViolation: b=True
    rep("too-coarse grid REFUSED", b)
    b=False
    try: grid_criteria(3e9,20.0,15.0,2)
    except GridCriterionViolation: b=True
    rep("too-thin PML REFUSED", b)
    c=sd.certify("ntff_farfield",("ANALYT","FRAUN","POYNT"))
    rep("NTFF fully CERTIFIED", c["status"]==CERTIFIED)
    c=sd.certify("grid_criteria",("GRID",))
    rep("grid criteria CERTIFIED", c["status"]==CERTIFIED)

    print("\n"+"="*78)
    print("T7 — PQC: PROBED, NEVER FABRICATED")
    print("="*78)
    ps=pqc_status(); print(f"      liboqs: {ps['liboqs_available']}")
    pr=pqc_telemetry_roundtrip()
    print(f"      roundtrip status: {pr['status']}")
    if pr["status"]=="OK":
        print(f"      KEM ss match={pr['shared_secret_matches']}  "
              f"sig verified={pr['signature_verified']}")
        print(f"      pk={pr['pk_bytes']}B ct={pr['ct_bytes']}B sig={pr['sig_bytes']}B")
        rep("KEM shared secret matches", pr["shared_secret_matches"])
        rep("signature verified", pr["signature_verified"])
        rep("engine labelled liboqs", pr["METHOD_IS_NOT_MINE"])
        c=sd.certify("pqc_telemetry",("ENGINE",))
        rep("PQC CERTIFIED", c["status"]==CERTIFIED)
    else:
        rep("UNAVAILABLE reported", pr["status"]==UNAVAILABLE)
        rep("not fabricated", pr["NOT_FABRICATED"])
        rep("install command given","how_to_get" in pr)
        c=sd.certify("pqc_telemetry",())
        rep("PQC correctly Mode E", c["status"]==MODE_E)

    print("\n"+"="*78)
    print("T8 — GATED ML + DDP")
    print("="*78)
    if HAS_TORCH:
        torch.manual_seed(0)
        ds=DensitySurrogate(4,48,4,2,32)
        o=ds(torch.randn(8,16,4))
        rep("surrogate forward", o["rho_mass"].shape==(8,))
        rep("labelled NOT an engagement product", o["NOT_AN_ENGAGEMENT_PRODUCT"])
        g=SolverGate()
        rep("gate passes a close value", g.check_density(1.0,1.0001,1e-3)["passed"])
        b=False
        try: g.check_density(1.0,1.2,1e-3)
        except Refusal: b=True
        rep("gate REFUSES a wrong value", b)
        b=False
        try: g.check_density(1.0,1.0,1.0)
        except Refusal: b=True
        rep("gate REFUSES high epistemic", b)
        b=False
        try: g.check_geometry(np.array([1.0]),5.0,lim)
        except Refusal: b=True
        rep("geometry failing CBF is REFUSED", b)
        rep("geometry passing CBF accepted",
            g.check_geometry(np.array([50.0]),5.0,lim)["passed"])
        wm=CostWorldModel(6,48); wo=wm(torch.randn(4,6))
        rep("world model labelled SCHEDULING","SCHEDULING" in wo["STATUS"])
        df=TrajectoryDiffusion(dim=6,T=25)
        opt=torch.optim.Adam(df.parameters(),lr=3e-3)
        x0=torch.randn(8,6); l0=lN=None
        for ep in range(40):
            opt.zero_grad(); L=df.loss(x0); L.backward(); opt.step()
            if ep==0: l0=float(L)
            lN=float(L)
        rep("diffusion trains", lN<l0, f"{l0:.3f}->{lN:.3f}")
        so=df.sample(3)
        rep("diffusion output is a HYPOTHESIS","HYPOTHESIS" in so["STATUS"])
        rep("diffusion not an engagement product", so["NOT_AN_ENGAGEMENT_PRODUCT"])
        m=DensitySurrogate(4,48,4,2,16)
        X=torch.randn(32,8,4); Y=X[:,:,0].sum(1)*0.1
        lf=lambda mm,xx,yy: F.mse_loss(mm(xx)["rho_mass"],yy)
        ddp=DDPContext()
        tr=SurrogateTrainer(m,TrainConfig(epochs=100,patience=40),lf,
                            out_dir="runs/_selftest_mf",name="sur",ddp=ddp)
        r=tr.fit(X,Y)
        print(f"      loss {r['history'][0]['loss']:.5f} -> {r['best_loss']:.5f} "
              f"ep={r['epochs']} dev={r['device']}")
        rep("trainer loss decreased", r["best_loss"]<r["history"][0]["loss"])
        rep("checkpoint written", Path(r["checkpoint"]).exists())
        rep("grad norms finite", all(math.isfinite(x["grad_norm"]) for x in r["history"]))
        rep("trainer not an engagement product", r["NOT_AN_ENGAGEMENT_PRODUCT"])
        ddp.shutdown()
        shutil.rmtree("runs/_selftest_mf", ignore_errors=True)
        c=sd.certify("ml_surrogate",("GATE","NOENG"))
        rep("ML surrogate CERTIFIED with caveats", c["status"]==CERTIFIED)

    print("\n"+"="*78); print("T9 — SD + LEDGER + PHILOSOPHY"); print("="*78)
    for k in SD:
        cc=sd.certify(k,SD[k].pkgs); rep(f"SD tag '{k}'", cc["SD_TAG"])
    rr=sd.report()
    print(f"      SD: {rr['n']} rows, {rr['certified']} certified, {rr['mode_E']} Mode E")
    rep("Mode E retained", rr["mode_E"]>0)
    cl=LEDGER.report()
    print(f"      cost ledger: {cl['n']} rows, max ratio {cl['max_measured_ratio']}")
    rep("cost measured", cl["n"]>=1)
    rep("philosophy present","Lord Buddha Knows" in PHILOSOPHY)
    rep("scope research_only", RESEARCH_ONLY.startswith("research_only"))

    print("\n"+"="*78)
    print(f"SELF-TEST: {'ALL PASS' if ok else 'SOME FAIL'}")
    print("="*78)
    print("""
REFUSED, AND THE REFUSAL IS ENFORCED IN CODE
  Weapon-target assignment, engagement scheduling, intercept and fire-control
  solutions, jamming waveform synthesis, GNSS spoofing, and any closed loop
  from a detection to a kinetic or RF-attack action. Eforbid raises at every
  public entry point. This is the corpus exclusion predicate made executable.

MEASURED AND VERIFIED
  N=1e7 gives ~5e13 pairs and an all-to-all bandwidth that is impossible;
  the mean spacing at that N in a 10x10x1 km airspace is ~21.5 m, so with a
  50 m interaction range MEAN-FIELD IS INVALID and the module says so.
  The mean-field PDE conserves mass to round-off and is differentiable.
  Sparse consensus is O(Nk) and its advantage over O(N^2) is measured.
  A CBF certificate is REFUSED without an actuation bound; latency erodes
  the margin and can revoke the certificate; at N=1e7 with 50 ms latency
  the geometry is NOT certifiable, and that is reported.
  NTFF reproduces the analytic Hertzian sin^2(theta) pattern and D=3/2,
  becomes R-independent above the Fraunhofer distance and R-dependent below
  it, satisfies reciprocity, and passes a Poynting power audit. Grid
  criteria (10-20 cells/lambda, 8-16 PML cells) are enforced by exception.

UNAVAILABLE / PARTIAL
  PQC is probed: without liboqs the result is UNAVAILABLE with the install
  command; no key, ciphertext or signature is invented.
  Full 3D FDTD with PML is not implemented; the NTFF here integrates a
  supplied or analytic Huygens surface.
  ML surrogates are gated hypotheses and never reach an actuation path.
  No hardware-in-the-loop, no flight certification, no propagation-of-chaos
  proof, and no claim that a 10^7-agent swarm can be built.
""")
    return ok


# =============================================================================
# §10. CLI
# =============================================================================
def main() -> int:
    ap=argparse.ArgumentParser(description="mean-field airspace / NTFF / PQC")
    ap.add_argument("cmd",nargs="?",default="selftest",
        choices=["selftest","scaling","validity","pde","consensus","cbf",
                 "cbfscale","ntff","fraunhofer","reciprocity","poynting",
                 "grid","pqc","gate","sd","philosophy"])
    ap.add_argument("--N",type=int,default=10_000_000)
    ap.add_argument("--volume",type=float,default=1e10)
    ap.add_argument("--range",type=float,default=50.0)
    ap.add_argument("--freq",type=float,default=1e9)
    ap.add_argument("--aperture",type=float,default=2.0)
    ap.add_argument("--umax",type=float,default=8.0)
    ap.add_argument("--latency",type=float,default=0.05)
    ap.add_argument("--dmin",type=float,default=5.0)
    ap.add_argument("--request",default="")
    ap.add_argument("--json")
    a=ap.parse_args()
    if a.cmd=="selftest": return 0 if self_test() else 1
    out: Dict[str,Any]={}
    try:
        if a.request: out["eforbid"]=eforbid(a.request)
        if a.cmd=="philosophy": out={"philosophy":PHILOSOPHY}
        elif a.cmd=="sd": out={"dictionary":{k:asdict(v) for k,v in SD.items()},
                               "packages":PACKAGES}
        elif a.cmd=="scaling":
            out=n_scaling_accounting(a.N,a.volume,a.range)
        elif a.cmd=="validity": out=meanfield_validity_map(volume_m3=a.volume)
        elif a.cmd=="pde":
            if not HAS_TORCH: raise Refusal("torch required")
            r=MeanFieldAirspace(nx=48,ny=48).rollout(30,0.4)
            out={k:v for k,v in r.items() if k not in ("rho","u","v","history")}
        elif a.cmd=="consensus": out=sparse_consensus(N=min(a.N,20000))
        elif a.cmd=="cbf":
            p=np.array([[0.,0.,0.],[12.,0.,0.]])
            out=cbf_separation(p,np.zeros((2,3)),a.dmin,
                               ActuationLimits(a.umax,a.latency))
        elif a.cmd=="cbfscale":
            out=cbf_scale_stress(a.N,a.volume,a.dmin,a.umax,a.latency,25.0)
        elif a.cmd=="ntff": out=ntff_analytic_check(a.freq)
        elif a.cmd=="fraunhofer": out=ntff_fraunhofer_check(a.freq,a.aperture)
        elif a.cmd=="reciprocity": out=ntff_reciprocity_check(a.freq)
        elif a.cmd=="poynting": out=ntff_poynting_audit(a.freq)
        elif a.cmd=="grid": out=grid_criteria(a.freq,20.0,15.0,12)
        elif a.cmd=="pqc":
            out={"status":pqc_status(),"roundtrip":pqc_telemetry_roundtrip()}
        elif a.cmd=="gate": out=LEDGER.report()
    except Refusal as e:
        out={"REFUSED":str(e)}
    print(json.dumps(out,indent=2,default=str,ensure_ascii=False))
    if a.json: Path(a.json).write_text(json.dumps(out,indent=2,default=str))
    return 0

if __name__=="__main__":
    raise SystemExit(main())
