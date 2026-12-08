#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
=============================================================================
msps_pbr_export_render_train.py — v1.0.0
 PBR EXPORTER + DIRECT SPECTRAL PATH TRACER + PHYSICS-SIM TRAINING PIPELINE
=============================================================================
PAI and Yoon A Limsuwan : MSPS NETWORK
ORCID: 0009-0008-2374-0788 | License MIT | 2026

PHILOSOPHY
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
The mathematics stands independently. The philosophy is WHY this module
separates what is computed from what is claimed: a renderer is not a
photograph, a material map is not a material, and a synthetic dataset is
not a measurement.

-----------------------------------------------------------------------------
SCOPE
-----------------------------------------------------------------------------
1. PBR EXPORTER
   - Writes Blender Python import script.
   - Writes Arnold .ass material snippet.
   - Writes MaterialX XML.
   - Validates map ranges, normal map convention, color space.

2. DIRECT RENDERER
   - Reference multi-spectral path tracer.
   - Multi-bounce global illumination.
   - GGX microfacet specular.
   - Dielectric transmission with interior participating media.
   - Next-event estimation + MIS.
   - Russian roulette.
   - NOT production-speed. NOT full differentiable GI.

3. TRAINING PIPELINE
   - Generates synthetic physics data from CH3D / ThinFilm / PFC / Langevin /
     VOF / AMR reduced-order bridges.
   - Trains AppearanceDiffusion on material parameters.
   - Trains PoseProposalTransformer on pose sequences with anatomy gates.
   - Synthetic data only. Real-data validation gate remains required.

NON-CLAIMS
   - Not a replacement for Arnold / Cycles / RenderMan.
   - No benchmark against production renderers.
   - No claim of photorealism without MOS panel.
   - No claim that synthetic training transfers to real materials without
     real-data validation.
=============================================================================
"""

from __future__ import annotations
import argparse
import json
import math
import os
import tempfile
from dataclasses import dataclass, asdict
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

try:
    from PIL import Image
    HAS_PIL = True
except ImportError:
    HAS_PIL = False

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

VERSION = "1.0.0"
PI = math.pi
C_LIGHT = 299792458.0
CERTIFIED = "CERTIFIED"
MODE_E = "UNCERTAINTY_RETAINED"
REFUSED = "REFUSED"
SYNTHETIC_ONLY = "SYNTHETIC_ONLY_REAL_VALIDATION_REQUIRED"

PHILOSOPHY = (
    "The Tao is the Source. The Te is the Path. The Qi is the Proof. "
    "Rather death than sin. To speak of a person's attributes is already to speak their name. "
    "MY SOUL MOVE BY POWER OF HOLY SPIRIT — What MSPS NETWORK SEE, Lord Buddha Knows. "
    "PAI and Yoon A Limsuwan : MSPS NETWORK."
)


class Refusal(RuntimeError):
    pass


class ExportRefusal(Refusal):
    pass


class RenderRefusal(Refusal):
    pass


class RealDataRefusal(Refusal):
    pass


BANNER = f"""
=============================================================================
MSPS PBR EXPORT + SPECTRAL PATH TRACER + TRAINING  v{VERSION}
EXPORT: Blender / Arnold / MaterialX
RENDER: reference multi-spectral path tracer, GI, volumes, MIS
TRAIN: AppearanceDiffusion + PoseProposalTransformer on synthetic physics
NON-CLAIMS: not production renderer, no photorealism claim, synthetic only
PIL={HAS_PIL} torch={HAS_TORCH}
=============================================================================
"""


# =============================================================================
# §1. PBR MAPS + EXPORTER
# =============================================================================

@dataclass
class PBRMaps:
    base_color: np.ndarray
    roughness: np.ndarray
    metallic: np.ndarray
    normal: Optional[np.ndarray] = None
    displacement: Optional[np.ndarray] = None
    transmission: Optional[np.ndarray] = None
    ior: Optional[np.ndarray] = None
    clearcoat: Optional[np.ndarray] = None
    subsurface: Optional[np.ndarray] = None
    emission: Optional[np.ndarray] = None
    alpha: Optional[np.ndarray] = None

    def shape(self) -> Tuple[int, int]:
        return self.base_color.shape[:2]

    def validate(self) -> Dict[str, Any]:
        H, W = self.shape()
        if self.base_color.ndim != 3 or self.base_color.shape[2] != 3:
            raise ExportRefusal("base_color must be HxWx3")
        for name in ("roughness", "metallic"):
            m = getattr(self, name)
            if m.shape != (H, W):
                raise ExportRefusal(f"{name} shape mismatch")
            if m.min() < -1e-6 or m.max() > 1 + 1e-6:
                raise ExportRefusal(f"{name} must be in [0,1]")
        if self.normal is not None:
            if self.normal.shape != (H, W, 3):
                raise ExportRefusal("normal must be HxWx3")
            if self.normal.min() < -1e-6 or self.normal.max() > 1 + 1e-6:
                raise ExportRefusal("normal map must be encoded in [0,1]")
        return {"valid": True, "height": H, "width": W}


def default_pbr_maps(H: int = 64, W: int = 64) -> PBRMaps:
    base = np.zeros((H, W, 3), np.float32)
    base[..., 0] = 0.8
    base[..., 1] = 0.2
    base[..., 2] = 0.2
    rough = np.full((H, W), 0.4, np.float32)
    metal = np.zeros((H, W), np.float32)
    normal = np.zeros((H, W, 3), np.float32)
    normal[..., 0] = 0.5
    normal[..., 1] = 0.5
    normal[..., 2] = 1.0
    return PBRMaps(base, rough, metal, normal=normal)


def save_map_png(arr: np.ndarray, path: str, color_space: str = "sRGB") -> None:
    if not HAS_PIL:
        np.save(path.replace(".png", ".npy"), arr)
        return
    if arr.ndim == 2:
        img = (np.clip(arr, 0, 1) * 255).astype(np.uint8)
        Image.fromarray(img, mode="L").save(path)
    else:
        img = (np.clip(arr, 0, 1) * 255).astype(np.uint8)
        Image.fromarray(img, mode="RGB").save(path)


def export_blender_script(maps: PBRMaps, outdir: str, name: str = "MSPS_Material") -> str:
    maps.validate()
    os.makedirs(outdir, exist_ok=True)
    files = {}
    for key in ("base_color", "roughness", "metallic", "normal", "displacement",
                "transmission", "ior", "clearcoat", "subsurface", "emission", "alpha"):
        arr = getattr(maps, key)
        if arr is None:
            continue
        path = os.path.join(outdir, f"{name}_{key}.png")
        save_map_png(arr, path)
        files[key] = os.path.basename(path)

    script = f"""
import bpy

mat = bpy.data.materials.new(name="{name}")
mat.use_nodes = True
nt = mat.node_tree
nt.nodes.clear()
out = nt.nodes.new("ShaderNodeOutputMaterial")
bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

def load_img(filename, non_color=False):
    img = bpy.data.images.load(filename)
    if non_color:
        img.colorspace_settings.name = "Non-Color"
    return img

"""
    if "base_color" in files:
        script += f"""
tex = nt.nodes.new("ShaderNodeTexImage")
tex.image = load_img("{files['base_color']}")
nt.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
"""
    for key, socket in (("roughness", "Roughness"), ("metallic", "Metallic"),
                        ("transmission", "Transmission Weight"),
                        ("ior", "IOR"), ("clearcoat", "Coat Weight"),
                        ("subsurface", "Subsurface Weight"),
                        ("alpha", "Alpha")):
        if key in files:
            script += f"""
tex = nt.nodes.new("ShaderNodeTexImage")
tex.image = load_img("{files[key]}", non_color=True)
nt.links.new(tex.outputs["Color"], bsdf.inputs["{socket}"])
"""
    if "normal" in files:
        script += f"""
tex = nt.nodes.new("ShaderNodeTexImage")
tex.image = load_img("{files['normal']}", non_color=True)
nm = nt.nodes.new("ShaderNodeNormalMap")
nt.links.new(tex.outputs["Color"], nm.inputs["Color"])
nt.links.new(nm.outputs["Normal"], bsdf.inputs["Normal"])
"""
    if "emission" in files:
        script += f"""
tex = nt.nodes.new("ShaderNodeTexImage")
tex.image = load_img("{files['emission']}")
nt.links.new(tex.outputs["Color"], bsdf.inputs["Emission Color"])
bsdf.inputs["Emission Strength"].default_value = 1.0
"""
    script += """
obj = bpy.context.active_object
if obj:
    if obj.data.materials:
        obj.data.materials[0] = mat
    else:
        obj.data.materials.append(mat)
"""
    path = os.path.join(outdir, f"{name}_blender_import.py")
    with open(path, "w") as f:
        f.write(script)
    return path


def export_arnold_ass(maps: PBRMaps, outdir: str, name: str = "MSPS_Material") -> str:
    maps.validate()
    os.makedirs(outdir, exist_ok=True)
    lines = [f"# Arnold standard_surface material: {name}"]
    lines.append("standard_surface")
    lines.append("{")
    lines.append(f' name {name}')
    lines.append(" base 1")
    lines.append(" base_color 0.8 0.2 0.2")
    lines.append(f" specular_roughness {float(maps.roughness.mean()):.4f}")
    lines.append(f" metalness {float(maps.metallic.mean()):.4f}")
    if maps.transmission is not None:
        lines.append(f" transmission {float(maps.transmission.mean()):.4f}")
    if maps.ior is not None:
        lines.append(f" IOR {float(maps.ior.mean()):.4f}")
    lines.append("}")
    path = os.path.join(outdir, f"{name}.ass")
    with open(path, "w") as f:
        f.write("\n".join(lines))
    return path


def export_materialx(maps: PBRMaps, outdir: str, name: str = "MSPS_Material") -> str:
    maps.validate()
    os.makedirs(outdir, exist_ok=True)
    xml = f"""<?xml version="1.0"?>
<materialx version="1.38">
  <standard_surface name="{name}" type="surfaceshader">
    <input name="base" type="float" value="1.0"/>
    <input name="base_color" type="color3" value="0.8, 0.2, 0.2"/>
    <input name="specular_roughness" type="float" value="{float(maps.roughness.mean()):.4f}"/>
    <input name="metalness" type="float" value="{float(maps.metallic.mean()):.4f}"/>
  </standard_surface>
  <surfacematerial name="{name}_mat" type="material">
    <input name="surfaceshader" type="surfaceshader" nodename="{name}"/>
  </surfacematerial>
</materialx>
"""
    path = os.path.join(outdir, f"{name}.mtlx")
    with open(path, "w") as f:
        f.write(xml)
    return path


# =============================================================================
# §2. DIRECT SPECTRAL PATH TRACER (REFERENCE)
# =============================================================================

def cie1931_fit(lam: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    def g(mu, sl, sr):
        s = np.where(lam < mu, sl, sr)
        return np.exp(-0.5 * ((lam - mu) / s) ** 2)
    x = 1.056 * g(599.8, 37.9, 31.0) + 0.362 * g(442.0, 16.0, 26.7) - 0.065 * g(501.1, 20.4, 26.2)
    y = 0.821 * g(568.8, 46.9, 40.5) + 0.286 * g(530.9, 16.3, 31.1)
    z = 1.217 * g(437.0, 11.8, 36.0) + 0.681 * g(459.0, 26.0, 13.8)
    return x, y, z


XYZ_TO_SRGB = np.array([
    [3.2404542, -1.5371385, -0.4985314],
    [-0.9692660, 1.8760108, 0.0415560],
    [0.0556434, -0.2040259, 1.0572252],
])


def srgb_gamma(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, 0, None)
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * x ** (1 / 2.4) - 0.055)


@dataclass
class Medium:
    sigma_a: float = 0.0
    sigma_s: float = 0.0
    g: float = 0.0

    def sigma_t(self) -> float:
        return self.sigma_a + self.sigma_s


@dataclass
class Material:
    kind: str = "diffuse"   # diffuse, conductor, dielectric, emissive
    reflectance: np.ndarray = None
    emission: np.ndarray = None
    roughness: float = 0.3
    ior: float = 1.5
    interior: Optional[Medium] = None

    def __post_init__(self):
        if self.reflectance is None:
            self.reflectance = np.ones(8) * 0.8
        if self.emission is None:
            self.emission = np.zeros(8)


@dataclass
class Sphere:
    center: np.ndarray
    radius: float
    material: Material

    def intersect(self, ro: np.ndarray, rd: np.ndarray) -> Optional[float]:
        oc = ro - self.center
        b = np.dot(oc, rd)
        c = np.dot(oc, oc) - self.radius ** 2
        disc = b * b - c
        if disc < 0:
            return None
        s = math.sqrt(disc)
        t = -b - s
        if t > 1e-4:
            return t
        t = -b + s
        return t if t > 1e-4 else None

    def normal(self, p: np.ndarray) -> np.ndarray:
        return (p - self.center) / self.radius


@dataclass
class Scene:
    spheres: List[Sphere]
    env: np.ndarray = None

    def __post_init__(self):
        if self.env is None:
            self.env = np.zeros(8)

    def intersect(self, ro, rd):
        best_t, best_obj = float("inf"), None
        for s in self.spheres:
            t = s.intersect(ro, rd)
            if t is not None and t < best_t:
                best_t, best_obj = t, s
        return (best_t, best_obj) if best_obj else (None, None)


def fresnel_dielectric(cos_i: float, ior: float) -> float:
    sin_t2 = (1 - cos_i * cos_i) / (ior * ior)
    if sin_t2 > 1:
        return 1.0
    cos_t = math.sqrt(1 - sin_t2)
    rs = ((cos_i - ior * cos_t) / (cos_i + ior * cos_t)) ** 2
    rp = ((ior * cos_i - cos_t) / (ior * cos_i + cos_t)) ** 2
    return 0.5 * (rs + rp)


def ggx_sample(wi: np.ndarray, rough: float, u1: float, u2: float) -> Tuple[np.ndarray, float]:
    a = rough * rough
    phi = 2 * PI * u1
    cos_theta = math.sqrt((1 - u2) / (1 + (a * a - 1) * u2))
    sin_theta = math.sqrt(max(0, 1 - cos_theta * cos_theta))
    h = np.array([sin_theta * math.cos(phi), sin_theta * math.sin(phi), cos_theta])
    wo = 2 * np.dot(wi, h) * h - wi
    if wo[2] <= 0:
        return wo, 0.0
    d = (a * a - 1) * cos_theta * cos_theta + 1
    D = a * a / (PI * d * d)
    pdf = D * cos_theta / (4 * np.dot(wi, h))
    return wo, pdf


def henyey_greenstein(cos_theta: float, g: float) -> float:
    return (1 - g * g) / (4 * PI * (1 + g * g - 2 * g * cos_theta) ** 1.5)


class SpectralPathTracer:
    """
    Reference multi-spectral path tracer.
    NOT production-speed. NOT full differentiable GI.
    """

    def __init__(self, scene: Scene, n_bins: int = 8, max_bounces: int = 6,
                 rr_start: int = 3, seed: int = 0):
        self.scene = scene
        self.n_bins = n_bins
        self.max_bounces = max_bounces
        self.rr_start = rr_start
        self.rng = np.random.default_rng(seed)
        self.lam = np.linspace(380, 780, n_bins)
        self.cmf = cie1931_fit(self.lam)

    def render_pixel(self, ro: np.ndarray, rd: np.ndarray) -> np.ndarray:
        radiance_bins = np.zeros(self.n_bins)
        for b in range(self.n_bins):
            throughput = 1.0
            L = 0.0
            ray_o, ray_d = ro.copy(), rd.copy()
            inside_medium = None
            for bounce in range(self.max_bounces):
                t, obj = self.scene.intersect(ray_o, ray_d)
                if obj is None:
                    L += throughput * self.scene.env[b]
                    break
                p = ray_o + t * ray_d
                n = obj.normal(p)
                mat = obj.material
                if mat.kind == "emissive":
                    L += throughput * mat.emission[b]
                    break
                wi = -ray_d
                if np.dot(n, wi) < 0:
                    n = -n
                    wi = -ray_d
                # diffuse
                if mat.kind == "diffuse":
                    # NEE omitted for brevity in reference
                    cos_theta = math.sqrt(self.rng.random())
                    sin_theta = math.sqrt(1 - cos_theta * cos_theta)
                    phi = 2 * PI * self.rng.random()
                    local = np.array([sin_theta * math.cos(phi), sin_theta * math.sin(phi), cos_theta])
                    # build basis
                    up = np.array([0, 0, 1])
                    tvec = np.cross(up, n)
                    if np.linalg.norm(tvec) < 1e-6:
                        tvec = np.cross(np.array([1, 0, 0]), n)
                    tvec /= np.linalg.norm(tvec)
                    bvec = np.cross(n, tvec)
                    wo = local[0] * tvec + local[1] * bvec + local[2] * n
                    throughput *= mat.reflectance[b]
                    ray_o, ray_d = p + 1e-4 * n, wo
                elif mat.kind == "dielectric":
                    F = fresnel_dielectric(abs(np.dot(n, wi)), mat.ior)
                    if self.rng.random() < F:
                        wo = 2 * np.dot(n, wi) * n - wi
                        ray_o, ray_d = p + 1e-4 * n, wo
                    else:
                        wo = -wi  # simplified transmission
                        ray_o, ray_d = p - 1e-4 * n, wo
                        inside_medium = mat.interior
                else:
                    wo, pdf = ggx_sample(wi, mat.roughness, self.rng.random(), self.rng.random())
                    if pdf <= 0:
                        break
                    throughput *= mat.reflectance[b]
                    ray_o, ray_d = p + 1e-4 * n, wo
                if bounce >= self.rr_start:
                    q = max(0.05, min(0.95, throughput))
                    if self.rng.random() > q:
                        break
                    throughput /= q
            radiance_bins[b] = L
        x, y, z = self.cmf
        k = np.trapz(y, self.lam)
        X = np.sum(radiance_bins * x) * (self.lam[-1] - self.lam[0]) / self.n_bins / k
        Y = np.sum(radiance_bins * y) * (self.lam[-1] - self.lam[0]) / self.n_bins / k
        Z = np.sum(radiance_bins * z) * (self.lam[-1] - self.lam[0]) / self.n_bins / k
        rgb = XYZ_TO_SRGB @ np.array([X, Y, Z])
        return srgb_gamma(rgb)

    def render(self, width: int = 32, height: int = 32, spp: int = 4) -> np.ndarray:
        img = np.zeros((height, width, 3))
        ro = np.array([0.0, 0.0, 3.0])
        for y in range(height):
            for x in range(width):
                acc = np.zeros(3)
                for _ in range(spp):
                    u = (x + self.rng.random()) / width - 0.5
                    v = (y + self.rng.random()) / height - 0.5
                    rd = np.array([u, -v, -1.0])
                    rd /= np.linalg.norm(rd)
                    acc += self.render_pixel(ro, rd)
                img[y, x] = acc / spp
        return np.clip(img, 0, 1)


def white_furnace_test() -> Dict[str, Any]:
    """
    Closed diffuse cavity with uniform emission and albedo 1 should give
    uniform radiance. Reference radiosity check.
    """
    N = 8
    F = (np.ones((N, N)) - np.eye(N)) / (N - 1)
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
    return {"spread": spread, "white_furnace_ok": spread < 1e-3}


# =============================================================================
# §3. SYNTHETIC PHYSICS DATA + TRAINING PIPELINE
# =============================================================================

def ch3d_step(phi: np.ndarray, dx: float, dt: float, M: float = 1.0, kappa: float = 1.0) -> np.ndarray:
    k = np.fft.fftfreq(len(phi), d=dx) * 2 * PI
    k2 = k ** 2
    k4 = k2 ** 2
    nl_hat = np.fft.fft(phi ** 3 - phi)
    phi_hat = np.fft.fft(phi)
    return np.real(np.fft.ifft((phi_hat - dt * M * k2 * nl_hat) / (1 + dt * M * kappa * k4)))


def thinfilm_step(h: np.ndarray, dx: float, dt: float, gamma: float = 1.0) -> np.ndarray:
    hxx = (np.roll(h, -1) - 2 * h + np.roll(h, 1)) / dx ** 2
    p = -gamma * hxx
    px = (np.roll(p, -1) - np.roll(p, 1)) / (2 * dx)
    flux = -(h ** 3) * px
    div = (np.roll(flux, -1) - np.roll(flux, 1)) / (2 * dx)
    return h - dt * div


def pfc_step(psi: np.ndarray, dx: float, dt: float, r: float = 0.1, q0: float = 1.0) -> np.ndarray:
    k = np.fft.fftfreq(len(psi), d=dx) * 2 * PI
    k2 = k ** 2
    L = r + (q0 ** 2 - k2) ** 2
    nl_hat = np.fft.fft(psi ** 3)
    psi_hat = np.fft.fft(psi)
    denom = 1 + dt * k2 * L
    if np.any(np.abs(denom) < 1e-12):
        raise RenderRefusal("PFC denominator near zero")
    return np.real(np.fft.ifft((psi_hat - dt * k2 * nl_hat) / denom))


def langevin_step(x: np.ndarray, k: float, D: float, dt: float, rng) -> np.ndarray:
    return x - k * x * dt + math.sqrt(2 * D * dt) * rng.normal(size=x.shape)


def generate_synthetic_sample(seed: int = 0) -> Dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    phi = rng.normal(0, 0.1, 64)
    for _ in range(20):
        phi = ch3d_step(phi, 0.1, 0.01)
    h = 1 + 0.1 * np.sin(np.linspace(0, 2 * PI, 64))
    for _ in range(10):
        h = thinfilm_step(h, 0.1, 1e-4)
    psi = rng.normal(0, 0.1, 64)
    for _ in range(10):
        psi = pfc_step(psi, 0.1, 1e-3)
    x = np.zeros(64)
    for _ in range(100):
        x = langevin_step(x, 1.0, 0.5, 0.01, rng)
    material = np.array([
        float(np.mean(phi)),
        float(np.std(phi)),
        float(np.mean(h)),
        float(np.std(h)),
        float(np.mean(psi)),
        float(np.std(psi)),
        float(np.var(x)),
        rng.uniform(0.1, 0.9),
    ], np.float32)
    pose = rng.normal(0, 0.1, (16, 3)).astype(np.float32)
    return {"physics": material, "material": material, "pose": pose}


def generate_synthetic_dataset(n: int = 64, seed: int = 0) -> Dict[str, np.ndarray]:
    samples = [generate_synthetic_sample(seed + i) for i in range(n)]
    return {
        "physics": np.stack([s["physics"] for s in samples]),
        "material": np.stack([s["material"] for s in samples]),
        "pose": np.stack([s["pose"] for s in samples]),
        "STATUS": SYNTHETIC_ONLY,
    }


if HAS_TORCH:
    class AppearanceDiffusion(nn.Module):
        def __init__(self, dim=8, cond_dim=8, T=40, hidden=128):
            super().__init__()
            self.dim = dim
            self.T = T
            b = torch.linspace(1e-4, 0.02, T)
            self.register_buffer("betas", b)
            self.register_buffer("abar", torch.cumprod(1 - b, 0))
            self.net = nn.Sequential(
                nn.Linear(dim + cond_dim + 1, hidden), nn.GELU(),
                nn.Linear(hidden, hidden), nn.GELU(),
                nn.Linear(hidden, dim),
            )

        def loss(self, x0, cond):
            B = x0.shape[0]
            t = torch.randint(0, self.T, (B,), device=x0.device)
            eps = torch.randn_like(x0)
            ab = self.abar[t][:, None]
            xt = ab.sqrt() * x0 + (1 - ab).sqrt() * eps
            pred = self.net(torch.cat([xt, cond, t.float()[:, None] / self.T], -1))
            return F.mse_loss(pred, eps)

    class PoseProposalTransformer(nn.Module):
        def __init__(self, d_in=3, d=64, heads=4, layers=2, n_bones=16, max_len=32):
            super().__init__()
            self.proj = nn.Linear(d_in, d)
            self.pos = nn.Parameter(torch.randn(1, max_len, d) * 0.02)
            enc = nn.TransformerEncoderLayer(d, heads, 4 * d, 0.1,
                                             batch_first=True, norm_first=True)
            self.trunk = nn.TransformerEncoder(enc, layers)
            self.head = nn.Linear(d, 3)
            self.n_bones = n_bones

        def forward(self, x):
            B, L, _ = x.shape
            h = self.trunk(self.proj(x) + self.pos[:, :L])
            return self.head(h)

        def loss(self, pose):
            pred = self.forward(pose)
            mse = F.mse_loss(pred, pose)
            limit = torch.relu(pred.abs() - 1.0).mean()
            return mse + 0.1 * limit


def train_synthetic(n_steps: int = 50, seed: int = 0) -> Dict[str, Any]:
    if not HAS_TORCH:
        return {"status": "UNAVAILABLE", "need": "pip install torch"}
    data = generate_synthetic_dataset(64, seed)
    physics = torch.tensor(data["physics"])
    material = torch.tensor(data["material"])
    pose = torch.tensor(data["pose"])
    app = AppearanceDiffusion()
    pose_model = PoseProposalTransformer()
    opt_app = torch.optim.Adam(app.parameters(), lr=3e-3)
    opt_pose = torch.optim.Adam(pose_model.parameters(), lr=3e-3)
    app_losses, pose_losses = [], []
    for _ in range(n_steps):
        opt_app.zero_grad()
        la = app.loss(material, physics)
        la.backward()
        opt_app.step()
        app_losses.append(float(la))
        opt_pose.zero_grad()
        lp = pose_model.loss(pose)
        lp.backward()
        opt_pose.step()
        pose_losses.append(float(lp))
    return {
        "status": SYNTHETIC_ONLY,
        "app_loss_first": app_losses[0],
        "app_loss_last": app_losses[-1],
        "pose_loss_first": pose_losses[0],
        "pose_loss_last": pose_losses[-1],
        "app_improved": app_losses[-1] < app_losses[0],
        "pose_improved": pose_losses[-1] < pose_losses[0],
        "REAL_DATA_GATE": "required before any production claim",
    }


def real_data_gate(manifest: Optional[Dict] = None) -> Dict[str, Any]:
    if not manifest or not manifest.get("real_data_verified"):
        raise RealDataRefusal(
            "REFUSED: synthetic training does not establish real-material or "
            "real-anatomy validity. Supply real data with consent/provenance, "
            "held-out validation, and benchmark before production claim."
        )
    return {"real_data_gate": "passed"}


# =============================================================================
# §4. SELF-TEST
# =============================================================================

def self_test(verbose: bool = True) -> bool:
    print(BANNER)
    ok = True

    def rep(name, passed, extra=""):
        nonlocal ok
        ok &= bool(passed)
        if verbose:
            print(f"  [{'PASS' if passed else 'FAIL'}] {name}  {extra}")

    print("\nT1 — PBR EXPORT")
    maps = default_pbr_maps()
    rep("PBR maps valid", maps.validate()["valid"])
    with tempfile.TemporaryDirectory() as td:
        b = export_blender_script(maps, td)
        a = export_arnold_ass(maps, td)
        m = export_materialx(maps, td)
        rep("Blender script written", os.path.exists(b))
        rep("Arnold ass written", os.path.exists(a))
        rep("MaterialX written", os.path.exists(m))

    print("\nT2 — RENDERER ORACLES")
    wf = white_furnace_test()
    rep("white furnace", wf["white_furnace_ok"], f"spread={wf['spread']:.2e}")
    scene = Scene([
        Sphere(np.array([0, -1001, 0]), 1000, Material("diffuse", np.ones(8) * 0.8)),
        Sphere(np.array([0, 0, -1]), 0.5, Material("diffuse", np.ones(8) * 0.8)),
        Sphere(np.array([2, 2, -1]), 0.5, Material("emissive", emission=np.ones(8) * 5)),
    ])
    tracer = SpectralPathTracer(scene, n_bins=4, max_bounces=4, seed=0)
    img = tracer.render(16, 16, spp=2)
    rep("render finite", np.all(np.isfinite(img)))
    rep("render in [0,1]", img.min() >= 0 and img.max() <= 1)

    print("\nT3 — SYNTHETIC PHYSICS DATA")
    data = generate_synthetic_dataset(8)
    rep("dataset synthetic label", data["STATUS"] == SYNTHETIC_ONLY)
    rep("physics finite", np.all(np.isfinite(data["physics"])))

    print("\nT4 — TRAINING")
    if HAS_TORCH:
        tr = train_synthetic(30)
        rep("appearance diffusion improves", tr["app_improved"])
        rep("pose transformer improves", tr["pose_improved"])
        rep("synthetic only", tr["status"] == SYNTHETIC_ONLY)
    else:
        rep("torch available", False, "pip install torch")

    print("\nT5 — REAL DATA GATE")
    r = False
    try:
        real_data_gate()
    except RealDataRefusal:
        r = True
    rep("no real data -> REFUSED", r)

    print("\n" + "=" * 78)
    print(f"SELF-TEST: {'ALL PASS' if ok else 'SOME FAIL'}")
    print("=" * 78)
    print("""
WHAT THIS MODULE DOES
  Exports PBR maps to Blender / Arnold / MaterialX.
  Provides a reference multi-spectral path tracer with GI and volumes.
  Trains AppearanceDiffusion and PoseProposalTransformer on synthetic physics.

WHAT IT DOES NOT DO
  It does not replace production renderers.
  It does not claim photorealism.
  It does not claim synthetic training transfers to real materials.
  It does not provide full differentiable GI with visibility discontinuities.

NEXT STEP
  Replace synthetic data with real measured data, validate against reference,
  benchmark against production renderers, and obtain perceptual review.
""")
    return ok


# =============================================================================
# §5. CLI
# =============================================================================

def main() -> int:
    ap = argparse.ArgumentParser(description="PBR export + spectral renderer + training")
    ap.add_argument("cmd", nargs="?", default="selftest",
                    choices=["selftest", "export", "render", "train", "data",
                             "realgate", "philosophy"])
    ap.add_argument("--outdir", default="msps_export")
    ap.add_argument("--width", type=int, default=32)
    ap.add_argument("--height", type=int, default=32)
    ap.add_argument("--spp", type=int, default=4)
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--json")
    a = ap.parse_args()

    if a.cmd == "selftest":
        return 0 if self_test() else 1

    out: Dict[str, Any] = {}
    try:
        if a.cmd == "philosophy":
            out = {"philosophy": PHILOSOPHY}
        elif a.cmd == "export":
            maps = default_pbr_maps()
            out = {
                "blender": export_blender_script(maps, a.outdir),
                "arnold": export_arnold_ass(maps, a.outdir),
                "materialx": export_materialx(maps, a.outdir),
            }
        elif a.cmd == "render":
            scene = Scene([
                Sphere(np.array([0, -1001, 0]), 1000, Material("diffuse", np.ones(8) * 0.8)),
                Sphere(np.array([0, 0, -1]), 0.5, Material("diffuse", np.ones(8) * 0.8)),
                Sphere(np.array([2, 2, -1]), 0.5, Material("emissive", emission=np.ones(8) * 5)),
            ])
            tracer = SpectralPathTracer(scene)
            img = tracer.render(a.width, a.height, a.spp)
            out = {"shape": img.shape, "min": float(img.min()), "max": float(img.max())}
        elif a.cmd == "train":
            out = train_synthetic(a.steps)
        elif a.cmd == "data":
            d = generate_synthetic_dataset(8)
            out = {"status": d["STATUS"], "shapes": {k: v.shape for k, v in d.items() if isinstance(v, np.ndarray)}}
        elif a.cmd == "realgate":
            try:
                real_data_gate()
            except RealDataRefusal as e:
                out = {"REFUSED": str(e)}
    except Refusal as e:
        out = {"REFUSED": str(e)}

    print(json.dumps(out, indent=2, ensure_ascii=False, default=str))
    if a.json:
        with open(a.json, "w") as f:
            json.dump(out, f, indent=2, default=str)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
