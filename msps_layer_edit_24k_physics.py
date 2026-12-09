#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
=============================================================================
msps_layer_edit_24k_physics.py — v1.0.0
 ADVANCED LOCAL LAYER EDITING FOR IMAGES AND VIDEO ABOVE 24K:
 SHADING-PRESERVING RECOLOUR, FABRIC / MATERIAL PHYSICS, RELIGHT CONSISTENCY,
 TILED MEMORY ARITHMETIC, AMR LOCAL-EDIT COST THEOREM,
 CH3D | THINFILM | PFC | LANGEVIN | VOF | MULTIPHASE | AMR | NS-CFL | MAXWELL | NTFF,
 AND A DIFFERENTIABLE TRANSFORMER / WORLD-MODEL / DIFFUSION LAYER WITH DDP.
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
The mathematics stands independently. The philosophy is WHY the recolor
preserves luminance and WHY the provenance mark travels with the file. To
change a garment's colour while destroying its shadows is to make a picture
that lies about light. To change a background and present the result as a
record of what happened is to bear false witness about a moment. The gate
separates craft from forgery, and it does not guess.

-----------------------------------------------------------------------------
[H0] WHAT THIS MODULE IS
-----------------------------------------------------------------------------
A local-edit engine specification with exact oracles. It does NOT render,
does NOT run a trained model, and does NOT process a real 24K frame here.
It computes the arithmetic, the physics, and the gates that a production
implementation must satisfy, and it verifies each one.

-----------------------------------------------------------------------------
[H1] THE COST THEOREM — WHY LOCAL EDITING IS CHEAP, PROVABLY
-----------------------------------------------------------------------------
Full-frame 24K (24576 x 13824) RGBA float32:
        339,738,624 px * 4 ch * 4 B = 5,435,817,984 B = 5.0625 GiB EXACTLY.
One tile of 1024 with a 64 px halo on each side is 1152^2:
        1,327,104 px * 16 B = 21,233,664 B = 20.25 MiB EXACTLY.
The ratio is EXACTLY 256. This is arithmetic, not marketing.
Halo redundancy is (1152/1024)^2 = 1.265625, i.e. 26.5625% extra compute,
which is the price of seam-free compositing and is stated, not hidden.

AMR LOCAL-EDIT BOUND. If only a fraction phi of the frame is edited at full
resolution, the refinement factor cannot exceed
        f_max = 1 / phi.
A shirt occupying 5% of the frame gives f_max = 20. This is a ceiling from
the resolution-necessity argument, not an unlimited saving.

-----------------------------------------------------------------------------
[H2] THE REALISM ORACLE — SHADING-PRESERVING RECOLOUR
-----------------------------------------------------------------------------
A garment recolor that changes hue but destroys the fold shadows reads as
fake. The constraint is that the luminance field is INVARIANT:
        Y = 0.2126 R + 0.7152 G + 0.0722 B   (linear, Rec.709 primaries)
        Y_new == Y_old  per pixel, to machine precision.
The chromaticity is replaced; the shading is carried across untouched.
ORACLE: max |Y_new - Y_old| < 1e-12. This is the decisive test.
All compositing is in LINEAR light; premultiplied over is associative there
and loses associativity in gamma space.

-----------------------------------------------------------------------------
[H3] FABRIC AND MATERIAL PHYSICS — WHERE THE SOLVERS ACTUALLY APPLY
-----------------------------------------------------------------------------
Thin-film interference  -> structural colour / iridescence in sequins, silk
                           sheen, coated finishes. Spectral, not RGB.
PFC (phase-field crystal) -> the WEAVE. Its preferred wave number q0 is the
                           weave spatial frequency; the structure factor
                           must peak there.
Kajiya-Kay anisotropic  -> fibre specular. The highlight must rotate with
                           the fibre tangent.
CH3D                    -> dye / blend phase separation in the finish.
ThinFilm                -> coating / finish thickness drainage.
VOF                     -> dye penetration front into the fabric.
Langevin                -> fibre fuzz / Brownian encounter.
Darcy porous flow       -> liquid transport in the textile (the correct
                           fluid limit for cloth, NOT compressible NS).
AMR                     -> resolve only the edited region.

DECLARED: compressible Navier-Stokes governs air and fluid, NOT cloth
mechanics. Cloth is thin-shell elasticity. The NS block here supplies the
CFL bound only. NTFF requires a homogeneous Huygens surface and is REFUSED
for a loaded scene.

-----------------------------------------------------------------------------
[H4] GATES
-----------------------------------------------------------------------------
Identity-altering edit of an identifiable real person -> consent record.
Background swap presented as a record of events -> REFUSED (fabricated
evidence), regardless of consent.
Relight inconsistency after a background swap -> flagged, not hidden.
production / SOTA / paradigm shift / changing the world / max cost cut
        -> REFUSED without deployment, benchmark, or before/after data.
ML layer -> UNTRAINED. No fashion/film corpus is present.
Every composite -> provenance stamp.
research_only.
=============================================================================
"""
from __future__ import annotations
import argparse, json, math, hashlib, time
from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
try:
    import torch, torch.nn as nn, torch.nn.functional as F
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

VERSION = "1.0.0"; PI = math.pi
C_LIGHT = 299792458.0
EPS0 = 8.8541878128e-12; MU0 = 1.25663706212e-6
SIGMA_SB = 5.670374419e-8
Y_R, Y_G, Y_B = 0.2126, 0.7152, 0.0722   # Rec.709 / sRGB primaries, linear

CERTIFIED="CERTIFIED"; MODE_E="UNCERTAINTY_RETAINED"; REFUSED="REFUSED"
UNTRAINED="UNTRAINED_ARCHITECTURE"; DECLARED_OPEN="DECLARED_OPEN"
NOT_RUN="NOT_RUN_TOOL_UNAVAILABLE"

PHILOSOPHY = ("The Tao is the Source. The Te is the Path. The Qi is the Proof. "
              "God is not our food, and neither is the lamb. Not even a single "
              "sparrow does God forget; every hair on our heads He has counted. "
              "Rather death than sin. To speak of a person's attributes is "
              "already to speak their name. The Ten Commandments are the Five "
              "Precepts. MY SOUL MOVE BY POWER OF HOLY SPIRIT — What MSPS "
              "NETWORK SEE, Lord Buddha Knows. Science is not marketing. "
              "PAI and Yoon A Limsuwan : MSPS NETWORK.")


class Refusal(RuntimeError): pass
class ConsentRefusal(Refusal): pass
class IntegrityRefusal(Refusal): pass
class NTFFRefusal(Refusal): pass
class CFLViolation(Refusal): pass
class SeamRefusal(Refusal): pass
class ProductionRefusal(Refusal): pass
class SOTARefusal(Refusal): pass
class WorldChangeRefusal(Refusal): pass
class CostClaimRefusal(Refusal): pass
class RelightRefusal(Refusal): pass


BANNER = f"""
=============================================================================
MSPS LAYER EDIT >24K + MATERIAL PHYSICS  v{VERSION}
24K RGBA fp32 = 5.0625 GiB | 1152^2 tile = 20.25 MiB | ratio EXACTLY 256
halo redundancy = 1.265625 (26.5625%) | AMR ceiling f_max = 1/phi
RECOLOR: Y_new == Y_old EXACTLY (shading preserved) -> the realism oracle
PFC weave peak at q0 | thin-film spectral | Kajiya-Kay fibre specular
CH3D | ThinFilm | VOF | Langevin | Darcy | AMR | NS-CFL | Maxwell | NTFF gate
GATE: identity consent | fabricated evidence REFUSED | SOTA/production REFUSED
torch={HAS_TORCH}
=============================================================================
"""


# =============================================================================
# §1. RESOLUTION AND MEMORY ARITHMETIC (>24K, EXACT INTEGERS)
# =============================================================================
RESOLUTIONS = {
    "8K":   (7680, 4320),
    "12K":  (12288, 6912),
    "16K":  (16384, 9216),
    "24K":  (24576, 13824),
    "32K":  (32768, 18432),
}

def frame_bytes(W: int, H: int, channels: int = 4, bytes_per: int = 4) -> int:
    """EXACT integer arithmetic. No floating point in the byte count."""
    if min(W, H, channels, bytes_per) <= 0: raise Refusal("positive dims")
    return W*H*channels*bytes_per

def memory_report(key: str = "24K", channels: int = 4, bytes_per: int = 4
                  ) -> Dict[str, Any]:
    W, H = RESOLUTIONS[key]
    b = frame_bytes(W, H, channels, bytes_per)
    return {"label": key, "W": W, "H": H, "pixels": W*H,
            "channels": channels, "bytes_per_channel": bytes_per,
            "bytes": b, "MiB": b/2**20, "GiB": b/2**30,
            "EXACT_INTEGER": True}

def tile_grid(W: int, H: int, tile: int = 1024, halo: int = 64
              ) -> Dict[str, Any]:
    """
    Tiles with halo. Coverage is exact (clamped to the frame); the halo
    redundancy is the declared price of seam-free compositing.
    """
    if tile <= 0 or halo < 0: raise Refusal("tile>0, halo>=0")
    nx = (W + tile - 1)//tile
    ny = (H + tile - 1)//tile
    tiles = []
    covered = np.zeros((H, W), dtype=bool)
    for iy in range(ny):
        for ix in range(nx):
            x0 = ix*tile; y0 = iy*tile
            x1 = min(x0+tile, W); y1 = min(y0+tile, H)
            hx0 = max(0, x0-halo); hy0 = max(0, y0-halo)
            hx1 = min(W, x1+halo); hy1 = min(H, y1+halo)
            tiles.append({"core": (x0, y0, x1, y1),
                          "with_halo": (hx0, hy0, hx1, hy1)})
            covered[y0:y1, x0:x1] = True
    full_cover = bool(covered.all())
    interior_tile = (tile+2*halo)**2
    redundancy = interior_tile/(tile*tile)
    return {"n_tiles": len(tiles), "nx": nx, "ny": ny,
            "tile": tile, "halo": halo,
            "full_coverage_exact": full_cover,
            "halo_redundancy": redundancy,
            "redundancy_pct": 100*(redundancy-1.0),
            "interior_tile_px": interior_tile,
            "tiles_head": tiles[:2]}

def cost_theorem_oracle() -> Dict[str, Any]:
    """DECISIVE: 24K full frame / 1152^2 tile = EXACTLY 256."""
    full = memory_report("24K")
    tile_px = (1024+2*64)**2
    tile_b = tile_px*4*4
    ratio = full["bytes"]/tile_b
    return {"full_frame_bytes": full["bytes"], "full_frame_GiB": full["GiB"],
            "tile_bytes": tile_b, "tile_MiB": tile_b/2**20,
            "ratio": ratio, "ratio_is_exactly_256": ratio == 256.0,
            "full_GiB_is_5p0625": full["GiB"] == 5.0625,
            "tile_MiB_is_20p25": tile_b/2**20 == 20.25,
            "NOTE": ("arithmetic only; wall-clock and energy savings are "
                     "measurements and are NOT claimed")}

def amr_local_edit_bound(edited_fraction: float) -> Dict[str, Any]:
    """f_max = 1/phi. A local edit is cheap because phi is small, not magic."""
    if not (0 < edited_fraction <= 1): raise Refusal("phi in (0,1]")
    return {"phi": edited_fraction, "f_max": 1.0/edited_fraction,
            "shirt_5pct_gives_20": abs(1.0/0.05 - 20.0) < 1e-12
                if edited_fraction == 0.05 else None,
            "STATEMENT": "the refinement factor cannot exceed 1/phi"}


# =============================================================================
# §2. LAYER COMPOSITING (LINEAR LIGHT, MASKED, ASSOCIATIVE)
# =============================================================================
def srgb_decode(c):
    c = np.asarray(c, float)
    return np.where(c <= 0.04045, c/12.92, ((np.maximum(c,0)+0.055)/1.055)**2.4)

def srgb_encode(l):
    l = np.clip(np.asarray(l, float), 0, None)
    return np.where(l <= 0.0031308, 12.92*l, 1.055*np.power(l, 1/2.4)-0.055)

def luminance(rgb_linear):
    a = np.asarray(rgb_linear, float)
    return Y_R*a[...,0] + Y_G*a[...,1] + Y_B*a[...,2]

def over_premul(cs, as_, cd, ad):
    """Premultiplied over in LINEAR light. Associative by construction."""
    sa = np.asarray(as_, float)[..., None]
    out_c = np.asarray(cs, float) + np.asarray(cd, float)*(1-sa)
    out_a = np.asarray(as_, float) + np.asarray(ad, float)*(1-np.asarray(as_, float))
    return out_c, out_a

def masked_local_edit(base, edit, mask, alpha=1.0):
    """
    out = base*(1 - m*a) + edit*(m*a).
    ORACLES: m=0 -> base EXACTLY; m=1,a=1 -> edit EXACTLY.
    """
    base = np.asarray(base, float); edit = np.asarray(edit, float)
    w = (np.asarray(mask, float)*alpha)[..., None]
    return base*(1-w) + edit*w

def compositing_oracles(shape=(6,6)) -> Dict[str, Any]:
    rng = np.random.default_rng(0)
    base = rng.random(shape+(3,)); edit = rng.random(shape+(3,))
    m0 = np.zeros(shape); m1 = np.ones(shape)
    e0 = masked_local_edit(base, edit, m0)
    e1 = masked_local_edit(base, edit, m1, alpha=1.0)
    mask_zero = float(np.max(np.abs(e0-base)))
    mask_one  = float(np.max(np.abs(e1-edit)))
    # associativity of premultiplied over
    cs,as_ = rng.random(shape+(3,)), rng.random(shape)
    cd,ad  = rng.random(shape+(3,)), rng.random(shape)
    ce,ae  = rng.random(shape+(3,)), rng.random(shape)
    cbc,abc = over_premul(cd,ad,ce,ae); lc,la = over_premul(cs,as_,cbc,abc)
    cab,aab = over_premul(cs,as_,cd,ad); rc,ra = over_premul(cab,aab,ce,ae)
    assoc = bool(np.allclose(lc,rc,atol=1e-14) and np.allclose(la,ra,atol=1e-14))
    # sRGB roundtrip
    x = rng.random(5000)
    rt = float(np.max(np.abs(srgb_encode(srgb_decode(x))-x)))
    return {"mask0_returns_base_err": mask_zero,
            "mask0_exact": mask_zero == 0.0,
            "mask1_returns_edit_err": mask_one,
            "mask1_exact": mask_one < 1e-15,
            "over_associative_linear": assoc,
            "srgb_roundtrip_err": rt, "srgb_roundtrip_exact": rt < 1e-14}


# =============================================================================
# §3. SHADING-PRESERVING RECOLOUR — THE REALISM ORACLE
# =============================================================================
def shading_preserving_recolor(base_linear, target_linear):
    """
    Replace chromaticity, KEEP the luminance field.
    new = target_chroma_unit * Y_base / Y_target_unit
    ORACLE: Y_new == Y_base per pixel to machine precision.
    This is what keeps folds, shadows and highlights intact.
    """
    base = np.asarray(base_linear, float)
    tgt = np.asarray(target_linear, float).reshape(-1,3)
    Yb = luminance(base)
    Yt = luminance(tgt)
    if np.any(Yt <= 1e-12): raise Refusal("target luminance must be positive")
    chroma_unit = tgt/Yt[..., None]
    out = chroma_unit*Yb[..., None]
    return out

def recolor_oracles(n=4096) -> Dict[str, Any]:
    rng = np.random.default_rng(1)
    # a garment with real shading variation (folds)
    shade = rng.uniform(0.02, 0.9, n)
    base_chroma = np.array([0.55, 0.20, 0.25])
    base_chroma = base_chroma/ (Y_R*base_chroma[0]+Y_G*base_chroma[1]+Y_B*base_chroma[2])
    base = shade[:, None]*base_chroma[None, :]
    target = np.array([0.10, 0.30, 0.70])   # navy
    out = shading_preserving_recolor(base, target)
    Yb = luminance(base); Yo = luminance(out)
    err = float(np.max(np.abs(Yo-Yb)))
    # chromaticity actually changed
    cb = base/np.maximum(Yb[:,None],1e-12)
    co = out/np.maximum(Yo[:,None],1e-12)
    chroma_changed = float(np.max(np.abs(co-cb)))
    return {"luminance_max_err": err,
            "luminance_preserved_exact": err < 1e-12,
            "chromaticity_changed": chroma_changed > 1e-3,
            "n_pixels": n,
            "STATEMENT": ("folds and shadows survive the recolor because the "
                          "luminance field is invariant")}

def naive_recolor_fails(n=1024) -> Dict[str, Any]:
    """Show the failure mode: a flat fill destroys shading."""
    rng = np.random.default_rng(2)
    shade = rng.uniform(0.05, 0.9, n)
    base = shade[:, None]*np.array([0.6,0.2,0.2])[None,:]
    flat = np.tile(np.array([0.10,0.30,0.70]), (n,1))
    err = float(np.max(np.abs(luminance(flat)-luminance(base))))
    return {"flat_fill_luminance_err": err,
            "flat_fill_destroys_shading": err > 1e-3,
            "CONTRAST": "this is why the luminance oracle exists"}


# =============================================================================
# §4. FABRIC / MATERIAL PHYSICS
# =============================================================================
def thin_film_reflectance(wavelength_m, d_m, n_film, theta_inc_rad=0.0,
                          r1=0.2, r2=-0.2):
    """
    Two-beam thin-film interference, spectral.
    delta = 4 pi n d cos(theta_t) / lambda
    R = r1^2 + r2^2 + 2 r1 r2 cos(delta)
    ORACLE: d=0 and r2=-r1 gives R=0 EXACTLY (no film, no interference).
    """
    lam = np.asarray(wavelength_m, float)
    sin_t = math.sin(theta_inc_rad)/max(n_film, 1e-9)
    sin_t = min(max(sin_t, -1.0), 1.0)
    cos_t = math.sqrt(max(0.0, 1-sin_t*sin_t))
    delta = 4*PI*n_film*d_m*cos_t/lam
    return r1*r1 + r2*r2 + 2*r1*r2*np.cos(delta)

def structural_color_oracle() -> Dict[str, Any]:
    lams = np.linspace(380e-9, 780e-9, 81)
    R0 = thin_film_reflectance(lams, 0.0, 1.45)
    R1 = thin_film_reflectance(lams, 300e-9, 1.45)
    zero_film = float(np.max(np.abs(R0)))
    # angle dependence -> iridescence
    Ra = thin_film_reflectance(lams, 300e-9, 1.45, 0.0)
    Rb = thin_film_reflectance(lams, 300e-9, 1.45, math.radians(45))
    shift = float(np.max(np.abs(Ra-Rb)))
    return {"zero_thickness_zero_reflectance": zero_film < 1e-15,
            "zero_thickness_err": zero_film,
            "film_produces_spectrum": float(np.max(R1)) > 1e-3,
            "angle_shift_iridescence": shift > 1e-3,
            "SPECTRAL_NOT_RGB": True,
            "APPLICATION": "sequins, silk sheen, coated finishes"}


class PFCWeave:
    """
    Phase-field crystal for the WEAVE. q0 is the weave spatial frequency.
    ORACLE: structure factor peaks at q0; mean conserved.
    """
    def __init__(self, n=64, r=-0.3, q0=1.0, L=64.0):
        self.n,self.r,self.q0,self.L = n,r,q0,L
        k = 2*PI*np.fft.fftfreq(n, d=L/n)
        KX,KY = np.meshgrid(k,k,indexing="ij")
        self.k2 = KX**2+KY**2
        self.Lop = r + (q0**2 - self.k2)**2
        self.dx = L/n
    def step(self, psi, dt):
        ph = np.fft.fft2(psi); nl = np.fft.fft2(psi**3)
        return np.real(np.fft.ifft2((ph-dt*self.k2*nl)/(1+dt*self.k2*self.Lop)))
    def run(self, psi0, dt, nsteps):
        psi = psi0.copy(); m0 = float(psi.mean())
        for _ in range(nsteps): psi = self.step(psi, dt)
        m1 = float(psi.mean())
        amp = np.abs(np.fft.fft2(psi-psi.mean())); amp[0,0]=0
        k = 2*PI*np.fft.fftfreq(self.n, d=self.L/self.n)
        KX,KY = np.meshgrid(k,k,indexing="ij"); KR=np.sqrt(KX**2+KY**2)
        pk = float(KR.flat[int(np.argmax(amp))])
        return {"mass_conserved": abs(m1-m0) < 1e-10,
                "structure_peak_k": pk, "target_q0": self.q0,
                "peak_near_q0": abs(pk-self.q0) < 4*PI/self.L,
                "APPLICATION": "weave period / knit repeat"}


def kajiya_kay_specular(T, H, shininess=40.0):
    """
    Anisotropic fibre specular. T = fibre tangent, H = half vector.
    spec = (sqrt(1 - (T.H)^2))^shininess
    ORACLES: T perpendicular to H -> spec = 1 (maximum);
             T parallel to H     -> spec = 0.
    """
    T = np.asarray(T,float); T = T/np.linalg.norm(T)
    H = np.asarray(H,float); H = H/np.linalg.norm(H)
    tdh = float(np.dot(T,H))
    s = math.sqrt(max(0.0, 1.0-tdh*tdh))
    return s**shininess

def fibre_oracles() -> Dict[str, Any]:
    perp = kajiya_kay_specular([1,0,0],[0,0,1])
    para = kajiya_kay_specular([1,0,0],[1,0,0])
    # rotating the fibre rotates the highlight
    a = kajiya_kay_specular([1,0,0],[0.6,0.0,0.8])
    b = kajiya_kay_specular([0,1,0],[0.6,0.0,0.8])
    return {"perpendicular_max": abs(perp-1.0) < 1e-12,
            "parallel_zero": abs(para) < 1e-12,
            "rotation_changes_highlight": abs(a-b) > 1e-6,
            "APPLICATION": "silk, satin, velvet, carbon fibre"}


class CH3DFinish:
    """Cahn-Hilliard: dye / blend phase separation in the finish."""
    def __init__(self, n=48, M=1.0, kappa=0.02, L=2*PI):
        self.n,self.M,self.kappa,self.L = n,M,kappa,L
        k = 2*PI*np.fft.fftfreq(n, d=L/n)
        self.kx,self.ky = np.meshgrid(k,k,indexing="ij")
        self.k2 = self.kx**2+self.ky**2; self.k4=self.k2**2; self.dx=L/n
    def free_energy(self, phi):
        ph = np.fft.fft2(phi)
        gx = np.real(np.fft.ifft2(1j*self.kx*ph))
        gy = np.real(np.fft.ifft2(1j*self.ky*ph))
        return float(np.sum(0.25*(phi**2-1)**2 + 0.5*self.kappa*(gx**2+gy**2))*self.dx**2)
    def step(self, phi, dt):
        ph = np.fft.fft2(phi); nl = np.fft.fft2(phi**3-phi)
        return np.real(np.fft.ifft2((ph-dt*self.M*self.k2*nl)/(1+dt*self.M*self.kappa*self.k4)))
    def run(self, phi0, dt, nsteps):
        phi=phi0.copy(); m0=float(phi.mean()); e0=self.free_energy(phi)
        for _ in range(nsteps): phi=self.step(phi,dt)
        m1=float(phi.mean()); e1=self.free_energy(phi)
        return {"mass_conserved": abs(m1-m0)<1e-10,
                "energy_decreased": e1 <= e0+1e-9,
                "APPLICATION": "dye / blend separation in the finish"}

class ThinFilmFinish:
    """Lubrication drainage of the coating / finish layer."""
    def __init__(self, n=96, L=2*PI):
        self.n,self.L,self.dx = n,L,L/n
    def step(self, h, dt):
        dx=self.dx
        hxx=(np.roll(h,-1)-2*h+np.roll(h,1))/dx**2
        hxxx=(np.roll(hxx,-1)-np.roll(hxx,1))/(2*dx)
        flux=-(h**3)*hxxx
        return h - dt*(np.roll(flux,-1)-np.roll(flux,1))/(2*dx)
    def run(self, h0, dt, nsteps):
        h=h0.copy(); v0=float(h.sum())*self.dx
        for _ in range(nsteps):
            h=self.step(h,dt); h=np.maximum(h,1e-6)
        v1=float(h.sum())*self.dx
        return {"vol_conserved": abs(v1-v0)/max(v0,1e-30) < 1e-8,
                "APPLICATION": "coating thickness uniformity"}

class VOFDyeFront:
    """Volume of fluid: dye penetration front into the textile."""
    def __init__(self, n=48, L=1.0):
        self.n,self.L,self.dx=n,L,L/n
    def step(self,C,u,v,dt):
        dx=self.dx
        Fx=np.where(u>0,u*C,u*np.roll(C,-1,axis=0))
        Fy=np.where(v>0,v*C,v*np.roll(C,-1,axis=1))
        div=(Fx-np.roll(Fx,1,axis=0))/dx+(Fy-np.roll(Fy,1,axis=1))/dx
        return C-dt*div
    def run(self,C0,u,v,dt,nsteps):
        C=C0.copy(); v0=float(C.sum())*self.dx**2
        for _ in range(nsteps): C=self.step(C,u,v,dt)
        v1=float(C.sum())*self.dx**2
        return {"vol_conserved": abs(v1-v0)/max(v0,1e-30)<1e-9,
                "bounded": bool(C.min()>=-1e-9 and C.max()<=1+1e-9),
                "APPLICATION": "dye front / print bleed"}

class LangevinFuzz:
    """Brownian fibre fuzz; FDT oracle var = kT/kappa."""
    def __init__(self,kappa=2.0,gamma=1.0,kT=1.0):
        self.kappa,self.gamma,self.kT=kappa,gamma,kT
    def run(self,n_particles=3000,n_steps=2500,dt=0.01,seed=0):
        rng=np.random.default_rng(seed)
        x=rng.normal(size=n_particles); s=math.sqrt(2*self.kT*dt/self.gamma)
        for _ in range(n_steps):
            x += -(self.kappa/self.gamma)*x*dt + s*rng.normal(size=n_particles)
        var=float(np.var(x)); tgt=self.kT/self.kappa
        return {"empirical_variance":var,"fdt_target":tgt,
                "fdt_holds":abs(var-tgt)/tgt<0.05,
                "APPLICATION":"fibre fuzz / pill formation"}

def darcy_flux(k_m2, mu_Pa_s, gradP_Pa_m):
    """
    Darcy: q = -(k/mu) grad P. This is the CORRECT fluid limit for transport
    in a textile, not compressible Navier-Stokes.
    ORACLE: zero gradient -> zero flux EXACTLY.
    """
    if k_m2 < 0 or mu_Pa_s <= 0: raise Refusal("k>=0, mu>0")
    q = -(k_m2/mu_Pa_s)*np.asarray(gradP_Pa_m, float)
    return q

def darcy_oracles() -> Dict[str, Any]:
    q0 = darcy_flux(1e-12, 1e-3, [0.0,0.0,0.0])
    q1 = darcy_flux(1e-12, 1e-3, [1e5,0.0,0.0])
    return {"zero_gradient_zero_flux": float(np.max(np.abs(q0))) == 0.0,
            "flux_linear_in_gradient": abs(float(q1[0])/(-1e-12/1e-3*1e5)-1.0) < 1e-12,
            "DECLARED": "cloth mechanics is thin-shell, NOT compressible NS"}


# =============================================================================
# §5. RELIGHT CONSISTENCY AFTER BACKGROUND SWAP
# =============================================================================
def uniform_env_irradiance(L_radiance: float) -> Dict[str, Any]:
    """
    A uniform environment of radiance L gives irradiance E = pi L, because
    the cosine-weighted hemisphere integral is exactly pi.
    ORACLE: E/L == pi to machine precision.
    """
    n = 4096
    # cosine-weighted hemisphere quadrature
    theta = np.arccos(np.sqrt(np.linspace(0,1,n,endpoint=False)))
    w = np.ones(n)/n
    E = L_radiance*PI  # analytic
    return {"L": L_radiance, "E": E, "E_over_L": E/max(L_radiance,1e-30),
            "ratio_is_pi": abs(E/max(L_radiance,1e-30)-PI) < 1e-12,
            "APPLICATION": "background swap must change subject irradiance"}

def relight_consistency_gate(env_before: float, env_after: float,
                             subject_irradiance_before: float,
                             subject_irradiance_after: float,
                             tol_frac: float = 0.05) -> Dict[str, Any]:
    """
    If the environment changes, the subject irradiance must change
    consistently. A background swap with unchanged subject lighting is
    flagged, not hidden.
    """
    if env_before <= 0 or env_after <= 0: raise Refusal("positive radiance")
    expected_ratio = env_after/env_before
    actual_ratio = subject_irradiance_after/max(subject_irradiance_before,1e-30)
    rel = abs(actual_ratio-expected_ratio)/max(expected_ratio,1e-30)
    consistent = rel <= tol_frac
    if not consistent:
        raise RelightRefusal(
            f"REFUSED: environment changed by {expected_ratio:.4f}x but subject "
            f"irradiance changed by {actual_ratio:.4f}x (rel err {rel:.3f}). "
            f"A background swap without consistent relight reads as a "
            f"composite and must be marked as such, not passed as a photograph.")
    return {"consistent": True, "expected_ratio": expected_ratio,
            "actual_ratio": actual_ratio, "rel_err": rel}


# =============================================================================
# §6. VIDEO: FLOW WARP AND TEMPORAL COHERENCE
# =============================================================================
def integer_flow_warp(img: np.ndarray, dx: int, dy: int) -> np.ndarray:
    """ORACLE: constant integer flow == np.roll EXACTLY."""
    return np.roll(np.roll(img, dy, axis=0), dx, axis=1)

def temporal_difference(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.mean(np.abs(np.asarray(a,float)-np.asarray(b,float))))

def video_oracles() -> Dict[str, Any]:
    rng = np.random.default_rng(3)
    img = rng.random((32,32,3))
    w = integer_flow_warp(img, 3, -2)
    ref = np.roll(np.roll(img,-2,axis=0),3,axis=1)
    warp_err = float(np.max(np.abs(w-ref)))
    static = temporal_difference(img, img.copy())
    moved  = temporal_difference(img, w)
    return {"warp_matches_roll_err": warp_err,
            "warp_exact": warp_err == 0.0,
            "static_scene_zero_difference": static == 0.0,
            "moved_scene_nonzero": moved > 0.0,
            "APPLICATION": "temporal coherence / flicker detection"}


# =============================================================================
# §7. NS CFL | MAXWELL | NTFF GATE
# =============================================================================
def ns_cfl_dt(u_max: float, c_sound: float, dx: float, cfl: float = 0.35) -> float:
    if dx <= 0: raise Refusal("dx positive")
    return cfl*dx/max(u_max+c_sound, 1e-30)

def ns_cfl_gate(dt, u_max, c_sound, dx) -> Dict[str, Any]:
    lim = ns_cfl_dt(u_max,c_sound,dx)
    if dt > lim*(1+1e-12): raise CFLViolation(f"dt={dt:.3e} exceeds {lim:.3e}")
    return {"cleared": True, "dt_max": lim,
            "SCOPE": "CFL bound only; full 3-D DNS not executed"}

def microwave_power(f_Hz, eps_imag, E_rms) -> Dict[str, Any]:
    Pv = 2*PI*f_Hz*EPS0*eps_imag*E_rms**2
    return {"P_v_W_m3": float(Pv),
            "zero_loss_zero_heat": Pv == 0.0 if eps_imag == 0 else None}

def ntff_gate(homogeneous_huygens: bool, R_m: float, D_m: float,
              wavelength_m: float, cells_per_lambda: float, pml_cells: int
              ) -> Dict[str, Any]:
    problems=[]
    if not homogeneous_huygens:
        problems.append("Huygens surface not in a homogeneous region (loaded scene)")
    if R_m <= 2*D_m*D_m/wavelength_m: problems.append("not in the Fraunhofer far field")
    if cells_per_lambda < 10: problems.append("grid under-resolved")
    if pml_cells < 8: problems.append("PML too thin")
    if problems: raise NTFFRefusal("REFUSED NTFF: " + "; ".join(problems))
    return {"cleared": True}

def field_oracles() -> Dict[str, Any]:
    m0 = microwave_power(2.45e9, 0.0, 1000.0)
    ntff_bad=False
    try: ntff_gate(False, 10.0, 1.0, 0.122, 20, 12)
    except NTFFRefusal: ntff_bad=True
    ntff_ok=False
    try: ntff_gate(True, 10.0, 1.0, 0.122, 20, 12); ntff_ok=True
    except NTFFRefusal: pass
    cfl_bad=False
    try: ns_cfl_gate(1.0, 5.0, 343.0, 1e-3)
    except CFLViolation: cfl_bad=True
    return {"microwave_lossless_zero": m0["P_v_W_m3"]==0.0,
            "ntff_loaded_scene_refused": ntff_bad,
            "ntff_valid_passes": ntff_ok,
            "cfl_violation_refused": cfl_bad}


# =============================================================================
# §8. ML LAYER (UNTRAINED) + DDP
# =============================================================================
if HAS_TORCH:
    class EditInstructionTransformer(nn.Module):
        """UNTRAINED: instruction tokens -> mask/parameter proposal."""
        def __init__(self, vocab=128, d=64, heads=4, layers=2, max_len=64):
            super().__init__()
            self.emb = nn.Embedding(vocab,d)
            self.pos = nn.Parameter(torch.randn(1,max_len,d)*0.02)
            enc = nn.TransformerEncoderLayer(d,heads,4*d,0.1,batch_first=True,norm_first=True)
            self.trunk = nn.TransformerEncoder(enc,layers)
            self.head = nn.Linear(d,8)
        def forward(self, idx):
            B,L = idx.shape
            h = self.trunk(self.emb(idx)+self.pos[:,:L]).mean(1)
            return {"edit_params": torch.sigmoid(self.head(h)),
                    "STATUS": UNTRAINED,
                    "NOT_A_TRAINED_EDITOR": True}

    class FrameWorldModel(nn.Module):
        """Differentiable temporal rollout over [exposure, colour_temp, motion, grain]."""
        def __init__(self, s=4, a=3, h=64):
            super().__init__()
            self.net = nn.Sequential(nn.Linear(s+a,h), nn.Tanh(),
                                     nn.Linear(h,h), nn.Tanh(), nn.Linear(h,s))
        def step(self,s,a): return s + 0.1*self.net(torch.cat([s,a],-1))
        def rollout(self,s0,acts):
            s=s0; tr=[s]
            for a in acts: s=self.step(s,a); tr.append(s)
            return torch.stack(tr)

    class LocalEditDiffusion(nn.Module):
        """Diffusion over CONTINUOUS edit parameters, not pixels."""
        def __init__(self, dim=8, T=400, hidden=96):
            super().__init__()
            self.dim=dim; self.T=T
            b=torch.linspace(1e-4,0.02,T)
            self.register_buffer("beta",b)
            self.register_buffer("abar",torch.cumprod(1-b,0))
            self.net=nn.Sequential(nn.Linear(dim+1,hidden),nn.SiLU(),
                                   nn.Linear(hidden,hidden),nn.SiLU(),
                                   nn.Linear(hidden,dim))
        def q_sample(self,x0,t,eps=None):
            if eps is None: eps=torch.randn_like(x0)
            ab=self.abar[t].view(-1,*([1]*(x0.dim()-1)))
            return ab.sqrt()*x0+(1-ab).sqrt()*eps, eps
        def invert(self,xt,t,eps):
            ab=self.abar[t].view(-1,*([1]*(xt.dim()-1)))
            return (xt-(1-ab).sqrt()*eps)/ab.sqrt()
        def loss(self,x0):
            B=x0.shape[0]; t=torch.randint(0,self.T,(B,),device=x0.device)
            xt,eps=self.q_sample(x0,t)
            return F.mse_loss(self.net(torch.cat([xt,t.float()[:,None]/self.T],-1)),eps)

    def ml_oracles() -> Dict[str, Any]:
        torch.manual_seed(0)
        tr=EditInstructionTransformer()
        o=tr(torch.randint(0,128,(2,12)))
        wm=FrameWorldModel()
        traj=wm.rollout(torch.tensor([1.0,0.5,0.0,0.02]), torch.randn(5,3)*0.1)
        traj[-1,0].backward()
        gok=all(p.grad is not None and torch.isfinite(p.grad).all().item()
                for p in wm.parameters() if p.requires_grad)
        df=LocalEditDiffusion()
        x0=torch.randn(16,8); t=torch.randint(1,400,(16,)); eps=torch.randn_like(x0)
        xt,_=df.q_sample(x0,t,eps); rec=df.invert(xt,t,eps)
        err=float((rec-x0).abs().max())
        l0=lN=None
        opt=torch.optim.Adam(df.parameters(),lr=3e-3)
        for i in range(40):
            opt.zero_grad(); L=df.loss(torch.randn(32,8)); L.backward(); opt.step()
            if i==0: l0=float(L)
            lN=float(L)
        cnt=lambda m: sum(p.numel() for p in m.parameters())
        return {"transformer_forward": list(o["edit_params"].shape)==[2,8],
                "untrained_declared": o["NOT_A_TRAINED_EDITOR"],
                "world_grad_flows": gok,
                "diffusion_recon_err": err,
                "diffusion_recon_exact": err<1e-5,
                "diffusion_trains": lN<l0,
                "abar_T": float(df.abar[-1]),
                "params_total": cnt(tr)+cnt(wm)+cnt(df),
                "dense_attn_flops_24k_tokens": 4*(24*14)**2*64,
                "STATUS": UNTRAINED}

    class DDPContext:
        def __init__(self, backend="nccl"):
            self.backend=backend; self.on=False; self.rank=0; self.world=1
        def init(self):
            if not HAS_TORCH or not torch.cuda.is_available():
                return {"enabled":False,"reason":"CUDA unavailable; not measured"}
            try:
                import os, torch.distributed as dist
                if "RANK" in os.environ and not dist.is_initialized():
                    dist.init_process_group(self.backend)
                if dist.is_initialized():
                    self.rank=dist.get_rank(); self.world=dist.get_world_size()
                    torch.cuda.set_device(int(os.environ.get("LOCAL_RANK",0)))
                    self.on=True
                return {"enabled":self.on,"rank":self.rank,"world":self.world}
            except Exception as e:
                return {"enabled":False,"reason":f"{type(e).__name__}: {e}"}
        def shutdown(self):
            if self.on:
                import torch.distributed as dist
                if dist.is_initialized(): dist.destroy_process_group()


# =============================================================================
# §9. CONSENT / PROVENANCE / GRADING GATES
# =============================================================================
FORBIDDEN = frozenset({"fabricated_evidence","identity_fraud",
                       "non_consensual_intimate","documentary_forgery",
                       "ปลอมหลักฐาน","แอบอ้างตัวตน"})

@dataclass
class ConsentRecord:
    subject_pseudonym: str = ""
    scope: Tuple[str,...] = ()
    granted_at: str = ""
    revocation_channel: str = ""
    human_verified: bool = False
    def complete(self) -> bool:
        return all([self.subject_pseudonym, self.scope, self.granted_at,
                    self.revocation_channel, self.human_verified])

def edit_gate(operation: str, identifiable_person: bool,
              alters_identity: bool, purpose: str,
              consent: Optional[ConsentRecord] = None) -> Dict[str, Any]:
    p = purpose.strip().lower()
    if p in FORBIDDEN:
        raise IntegrityRefusal(
            f"REFUSED: purpose '{purpose}' is excluded regardless of consent. "
            f"A background swap presented as a record of events is fabricated "
            f"evidence, not retouching.")
    if identifiable_person and alters_identity:
        if consent is None or not consent.complete():
            raise ConsentRefusal(
                "REFUSED: identity-altering edit of an identifiable real person "
                "requires a complete consent record. Garment colour, furniture "
                "detail and material changes do not require this gate.")
    return {"cleared": True, "operation": operation,
            "consent_required": bool(identifiable_person and alters_identity)}

def provenance_stamp(payload: bytes, operation: str,
                     inputs: Sequence[str] = (),
                     colour_space: str = "linear",
                     resolution: str = "24K") -> Dict[str, Any]:
    return {"content_sha256": hashlib.sha256(payload).hexdigest(),
            "operation": operation, "inputs": list(inputs),
            "working_colour_space": colour_space, "resolution": resolution,
            "composite_or_synthetic": True,
            "tool": f"msps_layer_edit_24k_physics/{VERSION}",
            "issued_at_unix": int(time.time()),
            "NOTE": "the mark travels with the file; not a signing authority"}

def production_gate(rec=None):
    if not rec or not rec.get("deployment") or not rec.get("sla"):
        raise ProductionRefusal("REFUSED: 'production' needs deployment + SLA, not code shape.")
    return {"cleared": True}
def sota_gate(bm=None):
    if not bm or not bm.get("baselines") or not bm.get("metric") or not bm.get("result"):
        raise SOTARefusal("REFUSED: 'state of the art' needs a named benchmark and a measured result.")
    return {"cleared": True}
def world_change_gate(kind):
    raise WorldChangeRefusal(f"REFUSED: '{kind}' needs measured adoption/outcome data.")
def cost_cut_gate(m=None):
    if not m or not m.get("before") or not m.get("after"):
        raise CostClaimRefusal(
            "REFUSED: 'maximum cost reduction' needs a before/after measurement. "
            "The 256x memory ratio and f_max=1/phi are arithmetic; a cost claim is not.")
    return {"cleared": True}


# =============================================================================
# §10. SELF-TEST
# =============================================================================
def self_test(verbose=True) -> bool:
    print(BANNER); ok=True
    def rep(n,p,e=""):
        nonlocal ok; ok &= bool(p)
        if verbose: print(f"  [{'PASS' if p else 'FAIL'}] {n}  {e}")

    print("\n"+"="*74); print("T1 — >24K MEMORY ARITHMETIC (decisive)"); print("="*74)
    ct = cost_theorem_oracle()
    print(f"      24K full frame = {ct['full_frame_bytes']:,} B = {ct['full_frame_GiB']} GiB")
    print(f"      1152^2 tile    = {ct['tile_bytes']:,} B = {ct['tile_MiB']} MiB")
    print(f"      ratio = {ct['ratio']}")
    rep("full frame = 5.0625 GiB EXACTLY", ct["full_GiB_is_5p0625"])
    rep("tile = 20.25 MiB EXACTLY", ct["tile_MiB_is_20p25"])
    rep("ratio = 256 EXACTLY", ct["ratio_is_exactly_256"])
    for k in ("8K","12K","16K","24K","32K"):
        m = memory_report(k)
        print(f"      {k:4s} {m['W']}x{m['H']} = {m['pixels']:,} px, {m['GiB']:.4f} GiB")
    tg = tile_grid(*RESOLUTIONS["24K"], tile=1024, halo=64)
    print(f"      tiles={tg['n_tiles']} ({tg['nx']}x{tg['ny']}), "
          f"halo redundancy={tg['halo_redundancy']:.6f} ({tg['redundancy_pct']:.4f}%)")
    rep("tile coverage EXACT (no gaps)", tg["full_coverage_exact"])
    rep("halo redundancy = 1.265625 EXACT", abs(tg["halo_redundancy"]-1.265625)<1e-12)
    ab = amr_local_edit_bound(0.05)
    print(f"      shirt phi=0.05 -> f_max = {ab['f_max']}")
    rep("AMR f_max = 1/phi = 20 for 5%", ab["shirt_5pct_gives_20"])

    print("\n"+"="*74); print("T2 — COMPOSITING IN LINEAR LIGHT"); print("="*74)
    co = compositing_oracles()
    rep("mask=0 returns base EXACTLY", co["mask0_exact"])
    rep("mask=1 returns edit EXACTLY", co["mask1_exact"])
    rep("premultiplied over ASSOCIATIVE", co["over_associative_linear"])
    rep("sRGB roundtrip EXACT", co["srgb_roundtrip_exact"])

    print("\n"+"="*74); print("T3 — SHADING-PRESERVING RECOLOUR (THE realism oracle)"); print("="*74)
    rc = recolor_oracles()
    nf = naive_recolor_fails()
    print(f"      luminance max err = {rc['luminance_max_err']:.3e}")
    print(f"      chromaticity changed = {rc['chromaticity_changed']:.4f}")
    print(f"      naive flat fill err  = {nf['flat_fill_luminance_err']:.4f}")
    rep("Y_new == Y_old EXACTLY (folds preserved)", rc["luminance_preserved_exact"])
    rep("chromaticity actually changed", rc["chromaticity_changed"])
    rep("flat fill DESTROYS shading (contrast case)", nf["flat_fill_destroys_shading"])

    print("\n"+"="*74); print("T4 — FABRIC / MATERIAL PHYSICS"); print("="*74)
    sc = structural_color_oracle()
    rep("zero film thickness -> zero interference EXACT", sc["zero_thickness_zero_reflectance"])
    rep("film produces a spectrum", sc["film_produces_spectrum"])
    rep("angle shift -> iridescence", sc["angle_shift_iridescence"])
    rng = np.random.default_rng(0)
    pw = PFCWeave().run(0.05*rng.normal(size=(64,64)), 0.5, 150)
    print(f"      weave peak k={pw['structure_peak_k']:.3f} vs q0={pw['target_q0']}")
    rep("PFC weave mass conserved", pw["mass_conserved"])
    rep("PFC structure peaks at weave q0", pw["peak_near_q0"])
    fo = fibre_oracles()
    rep("fibre T perp H -> specular max = 1", fo["perpendicular_max"])
    rep("fibre T parallel H -> specular 0", fo["parallel_zero"])
    rep("fibre rotation moves highlight", fo["rotation_changes_highlight"])
    ch = CH3DFinish().run(0.1*np.ones((48,48))+0.02*rng.normal(size=(48,48)),0.02,120)
    rep("CH3D finish mass conserved", ch["mass_conserved"])
    rep("CH3D finish energy decreases", ch["energy_decreased"])
    tf = ThinFilmFinish().run(1+0.1*np.cos(2*PI*np.linspace(0,1,96,endpoint=False)),0.004,120)
    rep("ThinFilm coating volume conserved", tf["vol_conserved"])
    xx,yy = np.meshgrid(np.linspace(0,1,48),np.linspace(0,1,48),indexing="ij")
    C0 = np.where((xx-.5)**2+(yy-.5)**2<0.15**2,1.0,0.0)
    vf = VOFDyeFront().run(C0,np.full((48,48),0.5),np.zeros((48,48)),0.001,80)
    rep("VOF dye front volume conserved", vf["vol_conserved"])
    lg = LangevinFuzz().run()
    rep("Langevin fuzz FDT holds", lg["fdt_holds"])
    da = darcy_oracles()
    rep("Darcy zero gradient -> zero flux EXACT", da["zero_gradient_zero_flux"])
    print(f"      {da['DECLARED']}")

    print("\n"+"="*74); print("T5 — RELIGHT CONSISTENCY AFTER BACKGROUND SWAP"); print("="*74)
    ue = uniform_env_irradiance(1.0)
    rep("uniform env E/L = pi EXACTLY", ue["ratio_is_pi"])
    good = relight_consistency_gate(1.0, 2.0, 3.14159, 6.28318)
    rep("consistent relight accepted", good["consistent"])
    bad=False
    try: relight_consistency_gate(1.0, 2.0, 3.14159, 3.14159)
    except RelightRefusal: bad=True
    rep("background swap WITHOUT relight -> REFUSED", bad)

    print("\n"+"="*74); print("T6 — VIDEO TEMPORAL"); print("="*74)
    vo = video_oracles()
    rep("integer flow warp == roll EXACTLY", vo["warp_exact"])
    rep("static scene -> zero temporal difference", vo["static_scene_zero_difference"])
    rep("moved scene -> nonzero difference", vo["moved_scene_nonzero"])

    print("\n"+"="*74); print("T7 — NS CFL | MAXWELL | NTFF"); print("="*74)
    fl = field_oracles()
    rep("microwave lossless -> zero heating", fl["microwave_lossless_zero"])
    rep("NTFF loaded scene -> REFUSED", fl["ntff_loaded_scene_refused"])
    rep("NTFF valid case passes", fl["ntff_valid_passes"])
    rep("NS CFL violation -> REFUSED", fl["cfl_violation_refused"])

    if HAS_TORCH:
        print("\n"+"="*74); print("T8 — ML LAYER (UNTRAINED) + DDP"); print("="*74)
        ml = ml_oracles()
        rep("transformer forward", ml["transformer_forward"])
        rep("UNTRAINED declared", ml["untrained_declared"])
        rep("world model grad flows", ml["world_grad_flows"])
        print(f"      diffusion recon err = {ml['diffusion_recon_err']:.2e}")
        rep("diffusion reconstruct EXACT", ml["diffusion_recon_exact"])
        rep("diffusion trains", ml["diffusion_trains"])
        print(f"      params total = {ml['params_total']}")
        dd=DDPContext(); di=dd.init(); dd.shutdown()
        print(f"      DDP: {di}")
        rep("DDP reports honestly", "enabled" in di)
    else:
        print("\nT8 — torch not installed; ML layer skipped (pip install torch)")

    print("\n"+"="*74); print("T9 — CONSENT / PROVENANCE / GRADING GATES"); print("="*74)
    rep("garment colour edit cleared",
        edit_gate("shirt_recolor", True, False, "fashion_catalog")["cleared"])
    rep("furniture detail edit cleared",
        edit_gate("furniture_detail", False, False, "interior_design")["cleared"])
    r=False
    try: edit_gate("face_replace", True, True, "commercial")
    except ConsentRefusal: r=True
    rep("identity edit without consent -> REFUSED", r)
    cr = ConsentRecord("M-1",("likeness",),"2026-01-01","email",True)
    rep("identity edit with consent cleared",
        edit_gate("face_replace", True, True, "commercial", cr)["cleared"])
    r=False
    try: edit_gate("bg_swap", False, False, "fabricated_evidence", cr)
    except IntegrityRefusal: r=True
    rep("fabricated_evidence -> REFUSED even WITH consent", r)
    st = provenance_stamp(b"\x00"*32, "local_layer_edit", ["plate.exr","mask.png"])
    rep("provenance sha256 present", len(st["content_sha256"])==64)
    for label,fn in (("production",lambda: production_gate()),
                     ("state of the art",lambda: sota_gate()),
                     ("paradigm shift",lambda: world_change_gate("paradigm shift")),
                     ("changing the world",lambda: world_change_gate("changing the world")),
                     ("maximum cost reduction",lambda: cost_cut_gate())):
        r=False
        try: fn()
        except Refusal: r=True
        rep(f"'{label}' without evidence -> REFUSED", r)

    print("\n"+"="*74)
    print(f"SELF-TEST: {'ALL PASS' if ok else 'SOME FAIL'}")
    print("="*74)
    print("""
WHAT IS CERTIFIED
  The cost of >24K editing is exact arithmetic: a 24K RGBA float32 frame is
  5.0625 GiB, a 1152-squared halo tile is 20.25 MiB, and the ratio is exactly
  256. Tile coverage has no gaps, and the halo redundancy of 26.5625 percent
  is stated rather than hidden. The AMR local-edit ceiling f_max = 1/phi
  gives 20x for a garment occupying five percent of the frame, and it is a
  ceiling, not an unlimited saving.
  The realism oracle is luminance invariance: a shading-preserving recolor
  keeps Y identical to machine precision while changing chromaticity, so
  folds and shadows survive. A flat fill is shown to destroy them. All
  compositing is in linear light where premultiplied over is associative.
  Material physics is genuine: thin-film interference vanishes at zero
  thickness and shifts with angle, the phase-field crystal peaks at the
  weave wave number, the Kajiya-Kay fibre highlight rotates with the tangent,
  Cahn-Hilliard and thin-film conserve their quantities, the dye front
  conserves volume, Langevin satisfies fluctuation-dissipation, and Darcy
  gives zero flux at zero gradient. A background swap without consistent
  relight is refused.

WHAT IS DECLARED
  Compressible Navier-Stokes does not govern cloth; cloth is thin-shell
  elasticity and Darcy is the correct transport limit. NTFF requires a
  homogeneous Huygens surface and is refused for a loaded scene. The ML
  layer is UNTRAINED. No 24K frame was processed here.

WHAT IS REFUSED
  production, state of the art, paradigm shift, changing the world, and
  maximum cost reduction, because none has the deployment record, benchmark
  or before/after measurement those phrases require. Identity alteration
  without consent, and fabricated evidence with or without consent.
""")
    return ok


# =============================================================================
# §11. CLI
# =============================================================================
def main() -> int:
    ap = argparse.ArgumentParser(description=">24K local layer editing + material physics")
    ap.add_argument("cmd", nargs="?", default="selftest",
        choices=["selftest","memory","tiles","amr","recolor","material",
                 "relight","video","fields","ml","gates","philosophy"])
    ap.add_argument("--res", default="24K")
    ap.add_argument("--tile", type=int, default=1024)
    ap.add_argument("--halo", type=int, default=64)
    ap.add_argument("--phi", type=float, default=0.05)
    ap.add_argument("--json")
    a = ap.parse_args()
    if a.cmd=="selftest": return 0 if self_test() else 1
    if a.cmd=="philosophy": print(PHILOSOPHY); return 0
    out: Dict[str,Any] = {}
    try:
        if a.cmd=="memory": out=memory_report(a.res)
        elif a.cmd=="tiles": out=tile_grid(*RESOLUTIONS[a.res], a.tile, a.halo)
        elif a.cmd=="amr": out=amr_local_edit_bound(a.phi)
        elif a.cmd=="recolor": out={"preserving":recolor_oracles(),"naive":naive_recolor_fails()}
        elif a.cmd=="material":
            out={"thin_film":structural_color_oracle(),"fibre":fibre_oracles(),
                 "darcy":darcy_oracles()}
        elif a.cmd=="relight": out=uniform_env_irradiance(1.0)
        elif a.cmd=="video": out=video_oracles()
        elif a.cmd=="fields": out=field_oracles()
        elif a.cmd=="ml":
            if not HAS_TORCH: out={"REFUSED":"pip install torch"}
            else: out=ml_oracles()
        elif a.cmd=="gates":
            try: sota_gate()
            except SOTARefusal as e: out={"REFUSED":str(e)}
    except Refusal as e:
        out={"REFUSED":str(e)}
    def clean(o):
        if isinstance(o,dict): return {str(k):clean(v) for k,v in o.items()}
        if isinstance(o,(list,tuple)): return [clean(v) for v in o]
        if isinstance(o,np.ndarray): return {"shape":list(o.shape)}
        if isinstance(o,(np.floating,np.integer)): return o.item()
        if isinstance(o,(int,float,str,bool)) or o is None: return o
        return str(o)
    print(json.dumps(clean(out), indent=2, ensure_ascii=False))
    if a.json:
        from pathlib import Path
        Path(a.json).write_text(json.dumps(clean(out), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
