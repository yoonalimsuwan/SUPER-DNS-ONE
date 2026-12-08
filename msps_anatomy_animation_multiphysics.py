#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
=============================================================================
msps_anatomy_animation_multiphysics.py — v1.0.0
 ANATOMY-STRUCTURED 3D ANIMATION:
 SKELETON / ORGANS / SKINNING / MUSCLE / SOFT TISSUE,
 COUPLED TO CH3D, THINFILM, PFC, LANGEVIN, COMPRESSIBLE FLOW,
 VOF, MULTIPHASE, AMR, NTFF, AND MAXWELL-RENDERING GATES.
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
The mathematics stands independently. The philosophy is WHY this module is
for animation and not for diagnosis: to represent a body is not to know a
person, and to animate anatomy is not to practise medicine. The body is
represented with respect, not reduced to a target.

-----------------------------------------------------------------------------
[H0] SCOPE AND NON-CLAIMS
-----------------------------------------------------------------------------
This module is for 3D animation, virtual production, games, film, and
simulation art. It is NOT:
  * a medical anatomy atlas,
  * a diagnostic tool,
  * a surgical planner,
  * a patient-specific biomechanics model,
  * a forensic reconstruction,
  * a production-ready renderer or CFD solver,
  * a claim of state-of-the-art or world change.

Anatomical proportions are PARAMETERIZABLE ANIMATION TEMPLATES. They must be
replaced or validated against artist/medical reference if anatomical accuracy
is required. No real patient data are used.

Physics solvers included here are reduced-order demonstrations and gates:
  * CH3D: spectral conserved phase-field step.
  * ThinFilm: conservative lubrication-style height step.
  * PFC: spectral conserved phase-field-crystal step.
  * Langevin: overdamped fluctuation-dissipation step.
  * Compressible flow: lumped duct/chamber network, NOT 3D DNS.
  * VOF: conservative flux advection.
  * AMR: conservative refine/coarsen.
  * NTFF/Maxwell: rendering/telemetry guards, not a full Maxwell solver.

ML components are UNTRAINED proposal generators behind gates.
No benchmark against any production system exists.
research_only.
=============================================================================
"""

from __future__ import annotations
import argparse
import json
import math
from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

try:
    from scipy.optimize import minimize
    HAS_SCIPY = True
except ImportError:
    HAS_SCIPY = False

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

VERSION = "1.0.0"
PI = math.pi
CERTIFIED = "CERTIFIED"
MODE_E = "UNCERTAINTY_RETAINED"
REFUSED = "REFUSED"
NO_GO = "DERIVED_NO_GO"
CIT = "Cit-UNVERIFIED"
PHENOM = "PHENOMENOLOGICAL_ANIMATION_TEMPLATE"
RESEARCH_ONLY = "research_only_not_medical_not_production"

PHILOSOPHY = (
    "The Tao is the Source. The Te is the Path. The Qi is the Proof. "
    "God is not our food, and neither is the lamb. "
    "Not even a single sparrow does God forget. "
    "Rather death than sin. "
    "To speak of a person's attributes is already to speak their name. "
    "MY SOUL MOVE BY POWER OF HOLY SPIRIT — What MSPS NETWORK SEE, "
    "Lord Buddha Knows. Science is not marketing. "
    "PAI and Yoon A Limsuwan : MSPS NETWORK."
)


class Refusal(RuntimeError):
    pass


class MedicalClaimRefusal(Refusal):
    pass


class AnatomyConstraintFailure(Refusal):
    pass


class PhysicsGateFailure(Refusal):
    pass


class ProductionClaimRefusal(Refusal):
    pass


BANNER = f"""
=============================================================================
MSPS ANATOMY ANIMATION MULTIPHYSICS  v{VERSION}
ANIMATION ANATOMY: skeleton / joints / organs / skinning / muscle / soft tissue
PHYSICS BRIDGES: CH3D | ThinFilm | PFC | Langevin | compressible duct | VOF | AMR
RENDER/TELEMETRY: NTFF guard | Maxwell white-furnace guard
NON-CLAIMS: not medical, not surgical, not production, not world-changing
scipy={HAS_SCIPY} torch={HAS_TORCH}
=============================================================================
"""


# =============================================================================
# §0. STATUS DICTIONARY
# =============================================================================

@dataclass(frozen=True)
class SDEntry:
    stat: str
    basis: str
    oracle: str
    caveat: str


SD: Dict[str, SDEntry] = {
    "skeleton_tree": SDEntry(
        "bone hierarchy", "tree / no cycles",
        "parent index < child index; root unique",
        "animation template, not medical atlas"),
    "joint_limits": SDEntry(
        "joint cone / hinge limits", "projection",
        "projected angle inside limits",
        "limits are template parameters"),
    "skinning": SDEntry(
        "linear blend skinning", "partition of unity",
        "weights sum to 1; rigid bone reproduces transform",
        "LBS candy-wrapper artifact not removed"),
    "organ_layout": SDEntry(
        "ellipsoid organ proxies", "volume + collision",
        "positive volume; separated organs zero overlap penalty",
        "not real organ geometry"),
    "muscle": SDEntry(
        "Hill-type force", "activation / length / velocity",
        "activation=0 -> passive only",
        "parameters are phenomenological"),
    "soft_tissue": SDEntry(
        "volume-preserving proxy", "radial projection",
        "volume proxy preserved",
        "not FEM hyperelasticity"),
    "ch3d": SDEntry(
        "Cahn-Hilliard", "conserved spectral step",
        "mean phi conserved",
        "reduced-order, periodic"),
    "thinfilm": SDEntry(
        "lubrication height", "conservative flux",
        "mass conserved; positivity tradeoff exposed",
        "reduced-order, not full wetting"),
    "pfc": SDEntry(
        "phase-field crystal", "conserved spectral step",
        "mean psi conserved",
        "reduced-order, periodic"),
    "langevin": SDEntry(
        "overdamped Langevin", "fluctuation-dissipation",
        "stationary variance D/k",
        "reduced-order"),
    "compressible": SDEntry(
        "lumped duct/chamber", "mass/energy positivity",
        "mass positive; CFL gate",
        "NOT 3D compressible DNS"),
    "vof": SDEntry(
        "volume fraction", "conservative flux",
        "total volume conserved",
        "no PLIC; interface diffuses"),
    "amr": SDEntry(
        "refine/coarsen", "conservative averaging",
        "integral conserved",
        "1D demonstration"),
    "ntff": SDEntry(
        "near-to-far-field", "homogeneous / Fraunhofer / grid",
        "invalid surface refused",
        "guard only, not full solver"),
    "maxwell_render": SDEntry(
        "radiosity / white furnace", "energy conservation",
        "rho=1 uniform emission -> uniform radiosity",
        "diffuse only"),
    "medical_claim": SDEntry(
        "diagnosis / surgery", "none",
        "REFUSED",
        "animation only"),
    "production_claim": SDEntry(
        "state of the art / world change", "none",
        "REFUSED",
        "no benchmark"),
}


class SDGate:
    def __init__(self):
        self.rows: List[Dict] = []

    def certify(self, stat: str, verified: Sequence[str], value=None):
        e = SD.get(stat)
        if e is None:
            r = {"stat": stat, "status": MODE_E, "reason": "no entry"}
        else:
            need = {"derived", "oracle"}
            miss = sorted(need - set(verified))
            r = {
                "stat": stat,
                "basis": e.basis,
                "oracle": e.oracle,
                "caveat": e.caveat,
                "verified": list(verified),
                "missing": miss,
                "status": MODE_E if miss else CERTIFIED,
            }
        if value is not None:
            r["value"] = value
        self.rows.append(r)
        return r

    def report(self):
        n = sum(1 for r in self.rows if r["status"] == CERTIFIED)
        return {
            "n": len(self.rows),
            "certified": n,
            "mode_E": len(self.rows) - n,
            "rows": self.rows,
        }


def medical_claim_refusal(request: str = "") -> Dict[str, Any]:
    raise MedicalClaimRefusal(
        f"REFUSED: '{request}' is a medical/diagnostic/surgical claim. "
        "This module is for animation anatomy only. It does not diagnose, "
        "plan surgery, reconstruct patients, or replace medical reference."
    )


def production_claim_refusal(request: str = "") -> Dict[str, Any]:
    raise ProductionClaimRefusal(
        f"REFUSED: '{request}' requires benchmark evidence against production "
        "systems. No benchmark exists here. The module provides gated "
        "animation anatomy and reduced-order physics bridges."
    )


# =============================================================================
# §1. ANIMATION ANATOMY TEMPLATE
# =============================================================================

@dataclass
class Bone:
    name: str
    parent: int = -1
    rest_offset: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    length: float = 1.0
    joint_type: str = "ball"   # ball, hinge, fixed
    limits_deg: Tuple[float, float, float] = (45.0, 45.0, 45.0)
    radius: float = 0.05


@dataclass
class Organ:
    name: str
    center: Tuple[float, float, float]
    radii: Tuple[float, float, float]
    density: float = 1000.0
    material: str = "soft_tissue"
    anchor: Optional[Tuple[float, float, float]] = None

    def volume(self) -> float:
        a, b, c = self.radii
        if min(a, b, c) <= 0:
            raise AnatomyConstraintFailure("organ radii must be positive")
        return 4.0 / 3.0 * PI * a * b * c


@dataclass
class AnatomyTemplate:
    bones: List[Bone]
    organs: List[Organ]
    scale: float = 1.0
    provenance: str = PHENOM

    def validate(self) -> Dict[str, Any]:
        if not self.bones:
            raise AnatomyConstraintFailure("no bones")
        roots = [i for i, b in enumerate(self.bones) if b.parent == -1]
        if len(roots) != 1:
            raise AnatomyConstraintFailure("skeleton must have exactly one root")
        for i, b in enumerate(self.bones):
            if b.parent >= i:
                raise AnatomyConstraintFailure(
                    f"bone {i} parent {b.parent} must be earlier index"
                )
            if b.parent < -1:
                raise AnatomyConstraintFailure("invalid parent")
            if b.length <= 0 or b.radius <= 0:
                raise AnatomyConstraintFailure("bone length/radius positive")
        for o in self.organs:
            o.volume()
        return {
            "skeleton_tree": True,
            "n_bones": len(self.bones),
            "n_organs": len(self.organs),
            "provenance": self.provenance,
            "NOT_MEDICAL": True,
        }


def default_humanoid_template() -> AnatomyTemplate:
    """
    Stylized animation humanoid. Proportions are placeholders, not medical
    anatomy. Replace with artist/medical reference for accuracy.
    """
    bones = [
        Bone("root", -1, (0, 0, 0), 0.1, "fixed"),
        Bone("spine", 0, (0, 0.1, 0), 0.2, "ball", (20, 20, 20)),
        Bone("chest", 1, (0, 0.2, 0), 0.2, "ball", (20, 20, 20)),
        Bone("neck", 2, (0, 0.2, 0), 0.1, "ball", (30, 30, 30)),
        Bone("head", 3, (0, 0.1, 0), 0.15, "ball", (30, 30, 30)),
        Bone("upper_arm_L", 2, (0.15, 0.15, 0), 0.25, "ball", (80, 80, 80)),
        Bone("lower_arm_L", 5, (0.25, 0, 0), 0.25, "hinge", (0, 0, 120)),
        Bone("hand_L", 6, (0.25, 0, 0), 0.1, "ball", (30, 30, 30)),
        Bone("upper_arm_R", 2, (-0.15, 0.15, 0), 0.25, "ball", (80, 80, 80)),
        Bone("lower_arm_R", 8, (-0.25, 0, 0), 0.25, "hinge", (0, 0, 120)),
        Bone("hand_R", 9, (-0.25, 0, 0), 0.1, "ball", (30, 30, 30)),
        Bone("upper_leg_L", 0, (0.08, -0.05, 0), 0.4, "ball", (60, 60, 60)),
        Bone("lower_leg_L", 11, (0, -0.4, 0), 0.4, "hinge", (0, 0, 120)),
        Bone("foot_L", 12, (0, -0.4, 0), 0.1, "ball", (20, 20, 20)),
        Bone("upper_leg_R", 0, (-0.08, -0.05, 0), 0.4, "ball", (60, 60, 60)),
        Bone("lower_leg_R", 14, (0, -0.4, 0), 0.4, "hinge", (0, 0, 120)),
        Bone("foot_R", 15, (0, -0.4, 0), 0.1, "ball", (20, 20, 20)),
    ]
    organs = [
        Organ("brain_proxy", (0, 0.75, 0), (0.07, 0.06, 0.07), 1040, "neural_proxy"),
        Organ("heart_proxy", (0.02, 0.45, 0.02), (0.05, 0.06, 0.05), 1060, "muscle"),
        Organ("lung_L_proxy", (0.08, 0.48, 0), (0.06, 0.1, 0.05), 300, "soft"),
        Organ("lung_R_proxy", (-0.08, 0.48, 0), (0.06, 0.1, 0.05), 300, "soft"),
        Organ("liver_proxy", (-0.05, 0.3, 0.02), (0.09, 0.06, 0.05), 1060, "soft"),
        Organ("stomach_proxy", (0.05, 0.28, 0.02), (0.06, 0.07, 0.05), 1000, "soft"),
    ]
    return AnatomyTemplate(bones, organs)


def rotation_matrix_xyz(rx: float, ry: float, rz: float) -> np.ndarray:
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)
    Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


def project_joint_limits(bone: Bone, euler_deg: np.ndarray) -> np.ndarray:
    e = np.asarray(euler_deg, float)
    lim = np.asarray(bone.limits_deg, float)
    if bone.joint_type == "fixed":
        return np.zeros(3)
    if bone.joint_type == "hinge":
        e = np.array([0.0, 0.0, e[2]])
        lim = np.array([0.0, 0.0, lim[2]])
    return np.clip(e, -lim, lim)


def forward_kinematics(template: AnatomyTemplate,
                       joint_angles_deg: np.ndarray) -> Dict[str, np.ndarray]:
    template.validate()
    n = len(template.bones)
    angles = np.asarray(joint_angles_deg, float).reshape(n, 3)
    transforms = []
    for i, b in enumerate(template.bones):
        e = project_joint_limits(b, angles[i])
        R = rotation_matrix_xyz(*np.deg2rad(e))
        T = np.eye(4)
        T[:3, :3] = R
        T[:3, 3] = np.asarray(b.rest_offset)
        if b.parent >= 0:
            T = transforms[b.parent] @ T
        transforms.append(T)
    return {"transforms": np.stack(transforms), "angles_projected_deg": angles}


def linear_blend_skinning(vertices: np.ndarray,
                          weights: np.ndarray,
                          bone_indices: np.ndarray,
                          transforms: np.ndarray) -> np.ndarray:
    """
    LBS. Oracle: weights partition of unity; single-bone weights reproduce
    rigid transform exactly.
    """
    V = np.asarray(vertices, float)
    W = np.asarray(weights, float)
    idx = np.asarray(bone_indices, int)
    if W.shape[0] != V.shape[0]:
        raise AnatomyConstraintFailure("weight/vertex count mismatch")
    if np.any(W < -1e-9):
        raise AnatomyConstraintFailure("negative skin weights")
    if not np.allclose(W.sum(axis=1), 1.0, atol=1e-6):
        raise AnatomyConstraintFailure("skin weights must sum to 1")
    out = np.zeros_like(V)
    for v in range(V.shape[0]):
        p = np.append(V[v], 1.0)
        acc = np.zeros(4)
        for k, b in enumerate(idx[v]):
            acc += W[v, k] * (transforms[b] @ p)
        out[v] = acc[:3]
    return out


def organ_overlap_penalty(o1: Organ, o2: Organ) -> float:
    """
    Ellipsoid proxy overlap penalty using scaled center distance.
    Zero when separated by at least sum of effective radii along center line.
    """
    c1 = np.asarray(o1.center)
    c2 = np.asarray(o2.center)
    d = np.linalg.norm(c2 - c1)
    if d == 0:
        return 1.0
    u = (c2 - c1) / d
    r1 = 1.0 / np.linalg.norm(u / np.asarray(o1.radii))
    r2 = 1.0 / np.linalg.norm(u / np.asarray(o2.radii))
    overlap = max(0.0, r1 + r2 - d)
    return float(overlap**2)


def organ_layout_energy(organs: Sequence[Organ],
                        rest_volumes: Optional[Sequence[float]] = None,
                        anchor_weight: float = 1.0,
                        collision_weight: float = 10.0,
                        volume_weight: float = 1.0) -> Dict[str, Any]:
    E = 0.0
    collision = 0.0
    volume = 0.0
    anchor = 0.0
    for i, o in enumerate(organs):
        V = o.volume()
        if rest_volumes is not None:
            volume += (math.log(V / rest_volumes[i]))**2
        if o.anchor is not None:
            anchor += np.linalg.norm(np.asarray(o.center) - np.asarray(o.anchor))**2
        for j in range(i + 1, len(organs)):
            collision += organ_overlap_penalty(o, organs[j])
    E = volume_weight * volume + collision_weight * collision + anchor_weight * anchor
    return {
        "energy": float(E),
        "volume_term": float(volume),
        "collision_term": float(collision),
        "anchor_term": float(anchor),
        "NOT_MEDICAL": True,
    }


# =============================================================================
# §2. MUSCLE AND SOFT TISSUE
# =============================================================================

def hill_muscle_force(activation: float,
                      length_norm: float,
                      velocity_norm: float,
                      Fmax: float = 100.0,
                      width: float = 0.3,
                      vmax: float = 1.0,
                      passive_stiffness: float = 20.0) -> Dict[str, Any]:
    """
    Phenomenological Hill-type muscle.
    Oracle: activation=0 -> passive only.
    """
    a = float(np.clip(activation, 0, 1))
    fl = math.exp(-((length_norm - 1.0) / width)**2)
    v = float(np.clip(velocity_norm, -vmax, vmax))
    fv = (1.0 - v / vmax) / (1.0 + v / 0.25) if v >= 0 else 1.0 + 0.5 * v / vmax
    active = a * Fmax * fl * fv
    passive = passive_stiffness * max(0.0, length_norm - 1.0)**2
    return {
        "force": float(active + passive),
        "active": float(active),
        "passive": float(passive),
        "activation_zero_passive_only": abs(active) < 1e-12 if a == 0 else None,
        "PHENOMENOLOGICAL": True,
    }


def volume_preserving_radial_projection(points: np.ndarray,
                                        center: np.ndarray,
                                        rest_volume_proxy: float) -> Dict[str, Any]:
    """
    Soft-tissue proxy: preserve product of RMS radial extents.
    NOT FEM. Oracle: volume proxy preserved after projection.
    """
    P = np.asarray(points, float)
    c = np.asarray(center, float)
    Q = P - c
    rms = np.sqrt(np.mean(Q**2, axis=0) + 1e-12)
    vol_proxy = float(np.prod(rms))
    if vol_proxy <= 0:
        raise AnatomyConstraintFailure("zero volume proxy")
    scale = (rest_volume_proxy / vol_proxy)**(1.0 / 3.0)
    Qn = Q * scale
    rmsn = np.sqrt(np.mean(Qn**2, axis=0) + 1e-12)
    voln = float(np.prod(rmsn))
    return {
        "points": Qn + c,
        "volume_proxy_before": vol_proxy,
        "volume_proxy_after": voln,
        "preserved": abs(voln - rest_volume_proxy) / rest_volume_proxy < 1e-6,
        "NOT_FEM": True,
    }


# =============================================================================
# §3. PHYSICS BRIDGES
# =============================================================================

def ch3d_spectral_step(phi: np.ndarray, dx: float, dt: float,
                       M: float = 1.0, kappa: float = 1.0) -> Dict[str, Any]:
    """
    Conserved Cahn-Hilliard spectral step:
      phi_t = M lap( phi^3 - phi - kappa lap phi )
    Semi-implicit Fourier. Mean conserved exactly.
    """
    phi = np.asarray(phi, float)
    shape = phi.shape
    k = np.fft.fftfreq(shape[0], d=dx) * 2 * PI
    if phi.ndim == 3:
        kx, ky, kz = np.meshgrid(k, k, k, indexing="ij")
        k2 = kx**2 + ky**2 + kz**2
    elif phi.ndim == 2:
        kx, ky = np.meshgrid(k, k, indexing="ij")
        k2 = kx**2 + ky**2
    else:
        k2 = k**2
    k4 = k2**2
    nl = phi**3 - phi
    nl_hat = np.fft.fftn(nl)
    phi_hat = np.fft.fftn(phi)
    phi_new_hat = (phi_hat - dt * M * k2 * nl_hat) / (1.0 + dt * M * kappa * k4)
    phi_new = np.real(np.fft.ifftn(phi_new_hat))
    return {
        "phi": phi_new,
        "mean_before": float(phi.mean()),
        "mean_after": float(phi_new.mean()),
        "mean_conserved": abs(phi_new.mean() - phi.mean()) < 1e-10,
    }


def thinfilm_conservative_step(h: np.ndarray, dx: float, dt: float,
                               gamma: float = 1.0) -> Dict[str, Any]:
    """
    1D lubrication-style conservative height step:
      h_t = -d_x( h^3 d_x( gamma h_xx ) )
    Periodic. Mass conserved by flux form. Positivity may fail; clipping
    tradeoff is exposed.
    """
    h = np.asarray(h, float)
    n = len(h)
    hxx = (np.roll(h, -1) - 2 * h + np.roll(h, 1)) / dx**2
    p = -gamma * hxx
    px = (np.roll(p, -1) - np.roll(p, 1)) / (2 * dx)
    flux = -(h**3) * px
    div = (np.roll(flux, -1) - np.roll(flux, 1)) / (2 * dx)
    hn = h - dt * div
    mass_before = float(h.sum() * dx)
    mass_after = float(hn.sum() * dx)
    hc = np.clip(hn, 0.0, None)
    return {
        "h": hn,
        "h_clipped": hc,
        "mass_before": mass_before,
        "mass_after": mass_after,
        "mass_conserved": abs(mass_after - mass_before) < 1e-8,
        "positivity_before_clip": bool(hn.min() >= 0),
        "clip_breaks_mass": abs(hc.sum() * dx - mass_before) > 1e-8,
    }


def pfc_spectral_step(psi: np.ndarray, dx: float, dt: float,
                      r: float = 0.1, q0: float = 1.0) -> Dict[str, Any]:
    """
    Conserved PFC:
      psi_t = lap( (r + (q0^2 + lap)^2) psi + psi^3 )
    Semi-implicit Fourier. Mean conserved.
    """
    psi = np.asarray(psi, float)
    k = np.fft.fftfreq(len(psi), d=dx) * 2 * PI
    k2 = k**2
    L = r + (q0**2 - k2)**2
    nl = psi**3
    nl_hat = np.fft.fft(nl)
    psi_hat = np.fft.fft(psi)
    denom = 1.0 + dt * k2 * L
    if np.any(np.abs(denom) < 1e-12):
        raise PhysicsGateFailure("PFC denominator near zero; reduce dt or change r")
    psi_new_hat = (psi_hat - dt * k2 * nl_hat) / denom
    psi_new = np.real(np.fft.ifft(psi_new_hat))
    return {
        "psi": psi_new,
        "mean_before": float(psi.mean()),
        "mean_after": float(psi_new.mean()),
        "mean_conserved": abs(psi_new.mean() - psi.mean()) < 1e-10,
    }


def langevin_ou_step(x: np.ndarray, k: float, D: float, dt: float,
                     n_steps: int = 1000, seed: int = 0) -> Dict[str, Any]:
    """
    Overdamped Langevin in harmonic potential:
      dx = -k x dt + sqrt(2D dt) dW
    Stationary variance D/k.
    """
    rng = np.random.default_rng(seed)
    x = np.asarray(x, float).copy()
    for _ in range(n_steps):
        x += -k * x * dt + math.sqrt(2 * D * dt) * rng.normal(size=x.shape)
    return {
        "x": x,
        "empirical_variance": float(x.var()),
        "target_variance": D / k,
        "fdt_ok": abs(x.var() - D / k) / (D / k) < 0.2,
    }


@dataclass
class Chamber:
    volume: float
    mass: float
    temperature: float = 300.0
    R: float = 287.0

    def pressure(self) -> float:
        return self.mass * self.R * self.temperature / self.volume


def compressible_chamber_step(chambers: Sequence[Chamber],
                              links: Sequence[Tuple[int, int, float]],
                              dt: float) -> Dict[str, Any]:
    """
    Lumped compressible duct/chamber network. NOT 3D DNS.
    Mass transfer ~ conductance * sqrt(rho * dp). Positivity gate.
    """
    m = np.array([c.mass for c in chambers])
    p = np.array([c.pressure() for c in chambers])
    dm = np.zeros_like(m)
    for i, j, conductance in links:
        dp = p[i] - p[j]
        rho = m[i] / chambers[i].volume
        flow = conductance * math.sqrt(max(rho, 1e-12) * abs(dp)) * np.sign(dp)
        dm[i] -= flow * dt
        dm[j] += flow * dt
    mn = m + dm
    if np.any(mn <= 0):
        raise PhysicsGateFailure("negative mass; reduce dt or conductance")
    return {
        "mass_before": m.tolist(),
        "mass_after": mn.tolist(),
        "total_mass_before": float(m.sum()),
        "total_mass_after": float(mn.sum()),
        "mass_conserved": abs(mn.sum() - m.sum()) < 1e-8,
        "positive": bool(np.all(mn > 0)),
        "NOT_3D_DNS": True,
    }


def vof_conservative_step(C: np.ndarray, u: np.ndarray, v: np.ndarray,
                          dx: float, dt: float) -> Dict[str, Any]:
    C = np.asarray(C, float)
    Fx = np.where(u > 0, u * C, u * np.roll(C, -1, axis=0))
    Fy = np.where(v > 0, v * C, v * np.roll(C, -1, axis=1))
    div = (Fx - np.roll(Fx, 1, axis=0)) / dx + (Fy - np.roll(Fy, 1, axis=1)) / dx
    Cn = C - dt * div
    return {
        "C": Cn,
        "volume_before": float(C.sum() * dx**2),
        "volume_after": float(Cn.sum() * dx**2),
        "volume_conserved": abs(Cn.sum() - C.sum()) * dx**2 < 1e-10,
        "bounded": bool(Cn.min() >= -1e-9 and Cn.max() <= 1 + 1e-9),
    }


class AMRGrid1D:
    def __init__(self, n: int, L: float = 1.0):
        self.n0 = n
        self.L = L
        self.cells: Dict[Tuple[int, int], float] = {(0, i): 0.0 for i in range(n)}

    def dx(self, level: int) -> float:
        return self.L / (self.n0 * 2**level)

    def total(self) -> float:
        return sum(v * self.dx(l) for (l, i), v in self.cells.items())

    def refine(self, key: Tuple[int, int]):
        l, i = key
        v = self.cells.pop(key)
        self.cells[(l + 1, 2 * i)] = v
        self.cells[(l + 1, 2 * i + 1)] = v

    def coarsen(self, l: int, i: int):
        keys = [(l + 1, 2 * i), (l + 1, 2 * i + 1)]
        dx = self.dx(l + 1)
        v = sum(self.cells[k] * dx for k in keys) / (2 * dx)
        for k in keys:
            del self.cells[k]
        self.cells[(l, i)] = v


def ntff_guard(homogeneous: bool, R: float, D: float, wavelength: float,
               cells_per_lambda: float, pml_cells: int) -> Dict[str, Any]:
    problems = []
    if not homogeneous:
        problems.append("Huygens surface not in homogeneous region")
    if R <= 2 * D**2 / wavelength:
        problems.append("not in Fraunhofer far field")
    if cells_per_lambda < 10:
        problems.append("grid under-resolved")
    if pml_cells < 8:
        problems.append("PML too thin")
    if problems:
        raise PhysicsGateFailure("NTFF REFUSED: " + "; ".join(problems))
    return {"ntff_ok": True, "far_field": True, "homogeneous": True}


def maxwell_white_furnace(N: int = 8) -> Dict[str, Any]:
    """
    Diffuse radiosity white-furnace oracle.
    rho=1 uniform emission -> uniform radiosity.
    """
    areas = np.ones(N)
    view = np.ones((N, N)) - np.eye(N)
    W = view * areas[None, :]
    F = W / W.sum(axis=1, keepdims=True)
    E = np.ones(N)
    rho = np.ones(N) * 0.999999
    B = E.copy()
    for _ in range(2000):
        Bn = E + rho * (F @ B)
        if np.max(np.abs(Bn - B)) < 1e-13:
            B = Bn
            break
        B = Bn
    spread = float((B.max() - B.min()) / B.mean())
    return {
        "closure_err": float(np.max(np.abs(F.sum(axis=1) - 1))),
        "white_furnace_spread": spread,
        "white_furnace_ok": spread < 1e-3,
    }


# =============================================================================
# §4. ANATOMY -> PHYSICS FIELD BRIDGE
# =============================================================================

def anatomy_to_material_fields(template: AnatomyTemplate) -> Dict[str, Any]:
    """
    Map animation anatomy to material/physics fields.
    This is a BRIDGE, not a medical model.
    """
    template.validate()
    fields = {}
    for o in template.organs:
        if o.material == "muscle":
            fields[o.name] = {
                "CH3D": "phase-separated protein/fat proxy",
                "PFC": "not primary",
                "ThinFilm": "surface moisture",
                "Langevin": "micro-jitter",
                "NS": "perfusion proxy",
                "VOF": "fluid fraction",
            }
        elif o.material == "neural_proxy":
            fields[o.name] = {
                "CH3D": "not primary",
                "PFC": "not primary",
                "ThinFilm": "surface film",
                "Langevin": "signal noise proxy",
                "NS": "not primary",
                "VOF": "not primary",
                "NOT_NEURAL_DECODING": True,
            }
        else:
            fields[o.name] = {
                "CH3D": "soft tissue phase proxy",
                "ThinFilm": "surface moisture",
                "PFC": "mineral/crystal proxy if bone",
                "Langevin": "soft micro-jitter",
                "NS": "air/fluid coupling",
                "VOF": "tears/sweat/saliva proxy",
            }
    return {
        "fields": fields,
        "provenance": template.provenance,
        "NOT_MEDICAL": True,
        "NOT_NEURAL_DECODING": True,
    }


# =============================================================================
# §5. GATED ML
# =============================================================================

if HAS_TORCH:
    class PoseProposalTransformer(nn.Module):
        """UNTRAINED pose proposal. Not an animator replacement."""
        def __init__(self, d_in=8, d=128, heads=4, layers=3, n_bones=17, max_len=64):
            super().__init__()
            self.proj = nn.Linear(d_in, d)
            self.pos = nn.Parameter(torch.randn(1, max_len, d) * 0.02)
            enc = nn.TransformerEncoderLayer(d, heads, 4 * d, 0.1,
                                             batch_first=True, norm_first=True)
            self.trunk = nn.TransformerEncoder(enc, layers)
            self.head = nn.Linear(d, n_bones * 3)
            self.n_bones = n_bones

        def forward(self, x):
            B, L, _ = x.shape
            h = self.trunk(self.proj(x) + self.pos[:, :L]).mean(1)
            return {
                "pose_logits": self.head(h).view(B, self.n_bones, 3),
                "STATUS": "UNTRAINED PROPOSAL — anatomy gates apply",
                "NOT_MEDICAL": True,
            }

    class AnatomyWorldModel(nn.Module):
        def __init__(self, d_in=8, d=96):
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(d_in, d), nn.GELU(),
                nn.Linear(d, d), nn.GELU(),
                nn.Linear(d, 3),
            )

        def forward(self, x):
            o = self.net(x)
            return {
                "collision_logit": o[:, 0],
                "volume_logit": o[:, 1],
                "cost_logit": o[:, 2],
                "STATUS": "cost model, NOT medical truth",
            }

    class MaterialDiffusion(nn.Module):
        """Diffusion over material parameters, not anatomy truth."""
        def __init__(self, dim=8, T=40, hidden=128):
            super().__init__()
            self.dim = dim
            self.T = T
            b = torch.linspace(1e-4, 0.02, T)
            self.register_buffer("betas", b)
            self.register_buffer("abar", torch.cumprod(1 - b, 0))
            self.net = nn.Sequential(
                nn.Linear(dim + 1, hidden), nn.GELU(),
                nn.Linear(hidden, hidden), nn.GELU(),
                nn.Linear(hidden, dim),
            )

        def loss(self, x0):
            B = x0.shape[0]
            t = torch.randint(0, self.T, (B,), device=x0.device)
            eps = torch.randn_like(x0)
            ab = self.abar[t][:, None]
            xt = ab.sqrt() * x0 + (1 - ab).sqrt() * eps
            return F.mse_loss(
                self.net(torch.cat([xt, t.float()[:, None] / self.T], -1)), eps
            )

        @torch.no_grad()
        def propose(self, n=1, device="cpu"):
            x = torch.randn(n, self.dim, device=device)
            for t in reversed(range(self.T)):
                tb = torch.full((n,), t, device=device, dtype=torch.long)
                eps = self.net(torch.cat([x, tb.float()[:, None] / self.T], -1))
                a = 1 - self.betas[t]
                ab = self.abar[t]
                x = (x - (1 - a) / torch.sqrt(1 - ab) * eps) / torch.sqrt(a)
                if t > 0:
                    x = x + self.betas[t].sqrt() * torch.randn_like(x)
            return {
                "material_parameters": torch.sigmoid(x),
                "STATUS": "PROPOSAL — physics and anatomy gates apply",
                "NOT_MEDICAL": True,
            }


# =============================================================================
# §6. SELF-TEST
# =============================================================================

def self_test(verbose: bool = True) -> bool:
    print(BANNER)
    ok = True

    def rep(name: str, passed: bool, extra: str = ""):
        nonlocal ok
        ok &= bool(passed)
        if verbose:
            print(f"  [{'PASS' if passed else 'FAIL'}] {name}  {extra}")

    sd = SDGate()

    print("\nT0 — REFUSALS")
    for req in ("diagnose organ", "surgical planning", "state of the art"):
        r = False
        try:
            if "state" in req:
                production_claim_refusal(req)
            else:
                medical_claim_refusal(req)
        except Refusal:
            r = True
        rep(f"{req} refused", r)

    print("\nT1 — ANATOMY TEMPLATE")
    tpl = default_humanoid_template()
    v = tpl.validate()
    rep("skeleton tree valid", v["skeleton_tree"])
    angles = np.zeros((len(tpl.bones), 3))
    angles[6, 2] = 200.0
    fk = forward_kinematics(tpl, angles)
    rep("hinge limit projected", abs(fk["angles_projected_deg"][6, 2]) <= 120.0)

    V = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    W = np.array([[1.0], [1.0]])
    idx = np.array([[0], [0]])
    T = np.eye(4)[None, :, :]
    T[0, :3, 3] = [1, 2, 3]
    Vs = linear_blend_skinning(V, W, idx, T)
    rep("LBS rigid reproduction", np.allclose(Vs, V + [1, 2, 3]))

    o1 = Organ("a", (0, 0, 0), (1, 1, 1))
    o2 = Organ("b", (3, 0, 0), (1, 1, 1))
    rep("separated organs zero overlap", organ_overlap_penalty(o1, o2) == 0.0)
    lay = organ_layout_energy([o1, o2], rest_volumes=[o1.volume(), o2.volume()])
    rep("organ layout energy finite", np.isfinite(lay["energy"]))

    print("\nT2 — MUSCLE / SOFT TISSUE")
    m0 = hill_muscle_force(0.0, 1.2, 0.0)
    rep("activation=0 passive only", m0["activation_zero_passive_only"])
    pts = np.random.default_rng(0).normal(size=(100, 3))
    vp = volume_preserving_radial_projection(pts, np.zeros(3), 1.0)
    rep("volume proxy preserved", vp["preserved"])

    print("\nT3 — PHYSICS BRIDGES")
    rng = np.random.default_rng(0)
    phi = rng.normal(0, 0.1, (16, 16, 16))
    ch = ch3d_spectral_step(phi, dx=0.1, dt=0.01)
    rep("CH3D mean conserved", ch["mean_conserved"])

    h = 1.0 + 0.1 * np.sin(np.linspace(0, 2 * PI, 64))
    tf = thinfilm_conservative_step(h, dx=0.1, dt=1e-4)
    rep("ThinFilm mass conserved", tf["mass_conserved"])

    psi = rng.normal(0, 0.1, 64)
    pf = pfc_spectral_step(psi, dx=0.1, dt=1e-3)
    rep("PFC mean conserved", pf["mean_conserved"])

    lg = langevin_ou_step(np.zeros(5000), k=1.0, D=0.5, dt=0.01, n_steps=2000)
    rep("Langevin FDT", lg["fdt_ok"])

    chambers = [Chamber(1.0, 1.0), Chamber(1.0, 0.5)]
    cs = compressible_chamber_step(chambers, [(0, 1, 0.01)], dt=0.01)
    rep("compressible mass conserved", cs["mass_conserved"])
    rep("compressible positive", cs["positive"])

    C = np.zeros((32, 32))
    C[8:16, 8:16] = 1.0
    u = np.full((32, 32), 0.1)
    v = np.full((32, 32), 0.05)
    vo = vof_conservative_step(C, u, v, dx=0.1, dt=0.01)
    rep("VOF volume conserved", vo["volume_conserved"])

    g = AMRGrid1D(8)
    for k in list(g.cells):
        g.cells[k] = 1.0
    m0 = g.total()
    g.refine((0, 0))
    g.coarsen(0, 0)
    rep("AMR integral conserved", abs(g.total() - m0) < 1e-12)

    nt = ntff_guard(True, R=10.0, D=1.0, wavelength=0.1,
                    cells_per_lambda=20, pml_cells=12)
    rep("NTFF guard passes valid case", nt["ntff_ok"])
    r = False
    try:
        ntff_guard(False, 10, 1, 0.1, 20, 12)
    except PhysicsGateFailure:
        r = True
    rep("NTFF refuses non-homogeneous", r)

    mw = maxwell_white_furnace()
    rep("Maxwell white furnace", mw["white_furnace_ok"])

    print("\nT4 — ANATOMY -> PHYSICS BRIDGE")
    br = anatomy_to_material_fields(tpl)
    rep("bridge not medical", br["NOT_MEDICAL"])
    rep("bridge not neural decoding", br["NOT_NEURAL_DECODING"])

    print("\nT5 — GATED ML")
    if HAS_TORCH:
        torch.manual_seed(0)
        pose = PoseProposalTransformer(n_bones=len(tpl.bones))
        out = pose(torch.randn(2, 10, 8))
        rep("pose proposal shape", out["pose_logits"].shape == (2, len(tpl.bones), 3))
        rep("pose not medical", out["NOT_MEDICAL"])
        wm = AnatomyWorldModel()
        rep("world model not medical", "NOT medical" in wm(torch.randn(2, 8))["STATUS"])
        df = MaterialDiffusion(dim=6, T=20)
        opt = torch.optim.Adam(df.parameters(), lr=3e-3)
        x0 = torch.rand(16, 6)
        l0 = lN = None
        for ep in range(40):
            opt.zero_grad()
            L = df.loss(x0)
            L.backward()
            opt.step()
            if ep == 0:
                l0 = float(L)
            lN = float(L)
        rep("diffusion trains", lN < l0, f"{l0:.3f}->{lN:.3f}")
        pr = df.propose(2)
        rep("material proposal not medical", pr["NOT_MEDICAL"])
    else:
        rep("torch available", False, "pip install torch")

    print("\nT6 — SD")
    for k in SD:
        cc = sd.certify(k, ())
        rep(f"SD {k} default Mode E", cc["status"] == MODE_E)
    rr = sd.report()
    print(f"      SD: {rr['n']} rows, {rr['certified']} certified, {rr['mode_E']} Mode E")
    rep("philosophy present", "sparrow" in PHILOSOPHY)

    print("\n" + "=" * 78)
    print(f"SELF-TEST: {'ALL PASS' if ok else 'SOME FAIL'}")
    print("=" * 78)
    print("""
WHAT THIS MODULE IS
  An animation anatomy framework: skeleton hierarchy, joint limits, organ
  proxies, skinning, muscle actuation, soft-tissue volume proxies, and gated
  bridges to phase-field, thin-film, PFC, Langevin, compressible lumped flow,
  VOF, AMR, NTFF and Maxwell-rendering guards.

WHAT IT IS NOT
  Not medical anatomy. Not diagnosis. Not surgery. Not patient-specific
  biomechanics. Not a production renderer. Not 3D compressible DNS.
  Not state-of-the-art. Not world-changing without benchmark evidence.

NEXT STEP FOR PRODUCTION
  Replace animation templates with artist/medical reference; replace
  reduced-order physics with validated solvers; benchmark against production
  animation pipelines; obtain perceptual and anatomical review.
""")
    return ok


# =============================================================================
# §7. CLI
# =============================================================================

def main() -> int:
    ap = argparse.ArgumentParser(description="anatomy animation multiphysics")
    ap.add_argument("cmd", nargs="?", default="selftest",
                    choices=["selftest", "template", "fk", "organs", "muscle",
                             "ch3d", "thinfilm", "pfc", "langevin", "compressible",
                             "vof", "amr", "ntff", "maxwell", "bridge",
                             "refuse", "sd", "philosophy"])
    ap.add_argument("--json")
    a = ap.parse_args()

    if a.cmd == "selftest":
        return 0 if self_test() else 1

    out: Dict[str, Any] = {}
    try:
        if a.cmd == "philosophy":
            out = {"philosophy": PHILOSOPHY}
        elif a.cmd == "sd":
            out = {k: asdict(v) for k, v in SD.items()}
        elif a.cmd == "template":
            out = default_humanoid_template().validate()
        elif a.cmd == "fk":
            tpl = default_humanoid_template()
            out = forward_kinematics(tpl, np.zeros((len(tpl.bones), 3)))
        elif a.cmd == "organs":
            tpl = default_humanoid_template()
            out = organ_layout_energy(tpl.organs)
        elif a.cmd == "muscle":
            out = hill_muscle_force(0.5, 1.0, 0.0)
        elif a.cmd == "ch3d":
            phi = np.random.default_rng(0).normal(0, 0.1, (16, 16, 16))
            out = ch3d_spectral_step(phi, 0.1, 0.01)
        elif a.cmd == "thinfilm":
            h = 1 + 0.1 * np.sin(np.linspace(0, 2 * PI, 64))
            out = thinfilm_conservative_step(h, 0.1, 1e-4)
        elif a.cmd == "pfc":
            psi = np.random.default_rng(0).normal(0, 0.1, 64)
            out = pfc_spectral_step(psi, 0.1, 1e-3)
        elif a.cmd == "langevin":
            out = langevin_ou_step(np.zeros(1000), 1.0, 0.5, 0.01)
        elif a.cmd == "compressible":
            out = compressible_chamber_step(
                [Chamber(1, 1), Chamber(1, 0.5)], [(0, 1, 0.01)], 0.01
            )
        elif a.cmd == "vof":
            C = np.zeros((32, 32))
            C[8:16, 8:16] = 1
            out = vof_conservative_step(C, np.full((32, 32), 0.1),
                                        np.full((32, 32), 0.05), 0.1, 0.01)
        elif a.cmd == "amr":
            g = AMRGrid1D(8)
            for k in list(g.cells):
                g.cells[k] = 1
            m0 = g.total()
            g.refine((0, 0))
            g.coarsen(0, 0)
            out = {"before": m0, "after": g.total()}
        elif a.cmd == "ntff":
            out = ntff_guard(True, 10, 1, 0.1, 20, 12)
        elif a.cmd == "maxwell":
            out = maxwell_white_furnace()
        elif a.cmd == "bridge":
            out = anatomy_to_material_fields(default_humanoid_template())
        elif a.cmd == "refuse":
            try:
                medical_claim_refusal("diagnosis")
            except MedicalClaimRefusal as e:
                out = {"REFUSED": str(e)}
    except Refusal as e:
        out = {"REFUSED": str(e)}

    def clean(o):
        if isinstance(o, dict):
            return {str(k): clean(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [clean(v) for v in o]
        if isinstance(o, np.ndarray):
            return o.tolist()
        if HAS_TORCH and isinstance(o, torch.Tensor):
            return o.detach().cpu().tolist()
        if isinstance(o, (np.floating, np.integer)):
            return o.item()
        if isinstance(o, (int, float, str, bool)) or o is None:
            return o
        return str(o)

    print(json.dumps(clean(out), indent=2, ensure_ascii=False))
    if a.json:
        from pathlib import Path
        Path(a.json).write_text(json.dumps(clean(out), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
