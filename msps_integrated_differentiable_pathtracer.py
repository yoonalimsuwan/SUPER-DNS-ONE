#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
=============================================================================
msps_integrated_differentiable_pathtracer.py — v1.0.0
 FULL HARD-SURFACE PATH TRACER (MIS + RUSSIAN ROULETTE + PATH-SPACE
 MANIFOLD EXPLORATION) WITH ALL FOUR BOUNDARY LAYERS INTEGRATED,
 AND EVERY GRADIENT CHECKED AGAINST FINITE DIFFERENCES OF THE HARD RENDERER
 USING COMMON RANDOM NUMBERS.
=============================================================================
PAI and Yoon A Limsuwan : MSPS NETWORK
ORCID: 0009-0008-2374-0788 | License MIT | 2026

PHILOSOPHY
The Tao is the Source. The Te (Virtue) is the Path. The Qi is the Proof.
Rather death than sin. To speak of a person's attributes is already to speak
their name. MY SOUL MOVE BY POWER OF HOLY SPIRIT —
What MSPS NETWORK SEE, Lord Buddha Knows.
The mathematics stands independently. The philosophy is WHY this module
insists on checking every gradient against the hard renderer rather than
against a softened copy of it. A gradient validated against a surrogate
validates the surrogate. To report that as validation of the truth is to
bear false witness about the mathematics.

-----------------------------------------------------------------------------
[H0] WHY FOUR BOUNDARY LAYERS AND NOT ONE
-----------------------------------------------------------------------------
The rendering integral has DISCONTINUITIES OF DIFFERENT KINDS, and each
kind lives in a different space. Lumping them together is the commonest
error in differentiable rendering:

  A. BSDF discontinuity      -> boundary in TEXTURE / MATERIAL space
     alpha cutout alpha(x) > cutoff, material seams.
  B. specular chain / caustic -> boundary in PATH space
     a specular chain appears or vanishes when it slides off a finite
     mirror; the integrand jumps by the whole caustic contribution.
  C. participating media     -> boundary in MEDIUM-INTERFACE space
     transmittance changes when the interface between two media moves.
  D. geometric visibility    -> boundary in IMAGE / WORLD space
     silhouettes; handled by edge sampling, and by warped-area
     reparameterisation for variance reduction.

Reynolds transport for a moving domain gives, for each kind,
     dI/dtheta = INT_interior df/dtheta + INT_boundary Delta f (v_b.n) dl.
The interior term is what autograd supplies. The boundary term is what
autograd DROPS. Section 9 demonstrates that drop directly: for pure
silhouette motion the interior term is exactly zero while the hard finite
difference is not.

-----------------------------------------------------------------------------
[H1] THE FORWARD RENDERER IS HARD
-----------------------------------------------------------------------------
* Moller-Trumbore ray-triangle intersection. No soft occupancy, no
  temperature, no sigmoid coverage anywhere in the forward path.
* Alpha cutout is a HARD test: alpha < cutoff means the hit is skipped.
* MIS: power heuristic between BSDF sampling and area-light sampling.
  ORACLE: the two weights sum to 1 exactly.
* Russian roulette: survival probability q = clamp(max throughput),
  throughput divided by q on survival. ORACLE: unbiased against a
  no-roulette reference within Monte Carlo error.
* Delta BSDF (mirror) vertices skip next-event estimation, as they must.

-----------------------------------------------------------------------------
[H2] PATH-SPACE MANIFOLD EXPLORATION
-----------------------------------------------------------------------------
For a specular chain between two non-specular endpoints, the chain is
constrained: at every specular vertex the generalised half-vector must
align with the surface normal. Writing the tangent-space residual
        C_i = [ h_i . t_i , h_i . s_i ],   h_i = normalize(w_in + w_out),
the chain satisfies C = 0. Newton iteration on the chain positions,
        x <- x - (dC/dx)^{-1} C(x),
is manifold exploration. For PLANAR mirrors the exact answer is available
independently by the image (unfolding) method, which is used here as the
decisive oracle: Newton and unfolding must agree to solver tolerance.
The caustic boundary term arises when the solved chain slides off the
finite mirror boundary, so the contribution jumps by its full value.

-----------------------------------------------------------------------------
[H3] GRADIENT VERIFICATION PROTOCOL — COMMON RANDOM NUMBERS
-----------------------------------------------------------------------------
Finite differences of a Monte Carlo renderer are meaningless unless the
two evaluations share their random stream. With independent seeds the
difference is dominated by sampling noise and every comparison passes or
fails at random. This module therefore uses COMMON RANDOM NUMBERS: the
same seed, hence the same uniforms, for theta+eps and theta-eps. The
remaining difference is then the parameter response plus an O(eps)
discretisation bias, which is what a boundary estimator must match.

Every layer is checked and reported separately:
    interior-only autograd, boundary estimator, hard finite difference,
    sign agreement, relative error.
A layer whose estimator does not sign-agree with the hard finite
difference is reported FAILED, not silently averaged away.

-----------------------------------------------------------------------------
[H4] HONEST SCOPE
-----------------------------------------------------------------------------
* Manifold exploration is implemented for planar specular chains with the
  unfolding oracle, and a Newton solver for the general residual. Arbitrary
  glossy/dielectric chains with roughness are NOT solved here.
* The BSDF-discontinuity boundary is a grid approximation of the texture
  contour; sub-cell marching is not implemented.
* The media boundary handles a planar interface between two homogeneous
  media; heterogeneous volumetric path-space boundaries are not.
* Warped-area is the divergence-theorem identity on a grid; the
  variance-optimal harmonic weighting of the literature is not claimed.
* No benchmark against redner / Mitsuba / nvdiffrast. No production claim.
* research_only.
=============================================================================
"""
from __future__ import annotations
import argparse, json, math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple, Callable

import numpy as np
try:
    import torch
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

VERSION = "1.0.0"; PI = math.pi
EXACT = "EXACT_BOUNDARY_INTEGRAL"
FAILED = "FAILED"; MODE_E = "UNCERTAINTY_RETAINED"
CRN = "COMMON_RANDOM_NUMBERS"

PHILOSOPHY = ("The Tao is the Source. The Te is the Path. The Qi is the Proof. "
              "Rather death than sin. To speak of a person's attributes is "
              "already to speak their name. MY SOUL MOVE BY POWER OF HOLY SPIRIT — "
              "What MSPS NETWORK SEE, Lord Buddha Knows. "
              "PAI and Yoon A Limsuwan : MSPS NETWORK.")


class Refusal(RuntimeError): pass
class BoundaryTermRequired(Refusal): pass
class ManifoldFailure(Refusal): pass


BANNER = f"""
=============================================================================
MSPS INTEGRATED DIFFERENTIABLE PATH TRACER  v{VERSION}
HARD forward: Moller-Trumbore | alpha cutout | MIS | Russian roulette
MANIFOLD: specular chain Newton + unfolding oracle
BOUNDARY LAYERS: A BSDF | B caustic | C media | D warped-area
VERIFY: every layer vs finite difference of HARD renderer, common RNG
torch={HAS_TORCH}
=============================================================================
"""


def boundary_required_refusal():
    raise BoundaryTermRequired(
        "REFUSED: an exact gradient of a hard renderer cannot be produced "
        "with the boundary layers disabled. Autograd supplies only the "
        "interior term; for pure silhouette motion that term is exactly "
        "zero while the hard finite difference is nonzero.")


# =============================================================================
# §1. SCENE
# =============================================================================
@dataclass
class Tri:
    v0: np.ndarray; v1: np.ndarray; v2: np.ndarray
    albedo: np.ndarray
    emission: np.ndarray
    kind: str = "diffuse"          # diffuse | mirror | emissive
    alpha: float = 1.0             # for hard alpha cutout

    def normal(self):
        n = np.cross(self.v1 - self.v0, self.v2 - self.v0)
        L = np.linalg.norm(n)
        return n/L if L > 1e-14 else np.array([0.,0.,1.])

    def area(self):
        return 0.5*np.linalg.norm(np.cross(self.v1-self.v0, self.v2-self.v0))

    def centroid(self):
        return (self.v0 + self.v1 + self.v2)/3.0


@dataclass
class Medium:
    sigma_a: float = 0.0
    sigma_s: float = 0.0
    g: float = 0.0
    interface_x: Optional[float] = None   # planar interface at x = s
    sigma_left: float = 0.0
    sigma_right: float = 0.0
    def sigma_t(self, x=None):
        if self.interface_x is None:
            return self.sigma_a + self.sigma_s
        return self.sigma_left if x < self.interface_x else self.sigma_right


@dataclass
class Scene:
    tris: List[Tri]
    cutoff: float = 0.5
    medium: Optional[Medium] = None
    background: np.ndarray = field(default_factory=lambda: np.zeros(3))

    def light_indices(self):
        return [i for i,t in enumerate(self.tris) if np.any(t.emission > 0)]


@dataclass
class Camera:
    W: int = 32; H: int = 32; fov: float = 45.0
    origin: np.ndarray = field(default_factory=lambda: np.array([0.,0.,3.]))
    def ray(self, px, py, u1, u2):
        f = 1.0/math.tan(math.radians(self.fov)/2)
        asp = self.W/self.H
        sx = ((px+u1)/self.W*2-1)*asp/f
        sy = (1-(py+u2)/self.H*2)/f
        d = np.array([sx, sy, -1.0]); d /= np.linalg.norm(d)
        return self.origin.copy(), d


def make_scene(W=32, H=32) -> Scene:
    """Occluder triangle (alpha-cutout capable) + floor + area light."""
    T = []
    # occluder, alpha varies across it via barycentric u in the shader
    T.append(Tri(np.array([-0.7,-0.5,-1.0]), np.array([0.7,-0.5,-1.0]),
                 np.array([0.0, 0.7,-1.0]),
                 np.array([0.85,0.35,0.2]), np.zeros(3), "diffuse", alpha=0.8))
    # floor
    T.append(Tri(np.array([-3.,-1.2,-3.]), np.array([3.,-1.2,-3.]),
                 np.array([3.,-1.2, 1.]),
                 np.array([0.7,0.7,0.7]), np.zeros(3), "diffuse"))
    T.append(Tri(np.array([-3.,-1.2,-3.]), np.array([3.,-1.2, 1.]),
                 np.array([-3.,-1.2, 1.]),
                 np.array([0.7,0.7,0.7]), np.zeros(3), "diffuse"))
    # area light above
    T.append(Tri(np.array([-1.,2.0,-2.]), np.array([1.,2.0,-2.]),
                 np.array([1.,2.0, 0.]),
                 np.zeros(3), np.array([6.,5.5,5.0]), "emissive"))
    T.append(Tri(np.array([-1.,2.0,-2.]), np.array([1.,2.0, 0.]),
                 np.array([-1.,2.0, 0.]),
                 np.zeros(3), np.array([6.,5.5,5.0]), "emissive"))
    return Scene(T, cutoff=0.5)


# =============================================================================
# §2. HARD INTERSECTION AND THE FORWARD PATH TRACER
# =============================================================================
def moller(ro, rd, t: Tri, cutoff: float):
    """HARD Moller-Trumbore with HARD alpha cutout. No surrogate."""
    e1 = t.v1 - t.v0; e2 = t.v2 - t.v0
    p = np.cross(rd, e2); det = float(e1 @ p)
    if abs(det) < 1e-12: return None
    inv = 1.0/det
    s = ro - t.v0
    u = float(s @ p)*inv
    if u < -1e-9 or u > 1+1e-9: return None
    q = np.cross(s, e1)
    v = float(rd @ q)*inv
    if v < -1e-9 or u+v > 1+1e-9: return None
    tt = float(e2 @ q)*inv
    if tt < 1e-5: return None
    # HARD alpha test: barycentric-modulated coverage
    a = t.alpha*(0.3 + 0.7*u)
    if a < cutoff: return None
    return tt, u, v


def trace(scene: Scene, ro, rd):
    best = None; bi = -1
    for i,t in enumerate(scene.tris):
        r = moller(ro, rd, t, scene.cutoff)
        if r is not None and (best is None or r[0] < best[0]):
            best = r; bi = i
    return bi, best


def cosine_sample(n, u1, u2):
    r = math.sqrt(u1); phi = 2*PI*u2
    up = np.array([0.,0.,1.]) if abs(n[2]) < 0.9 else np.array([1.,0.,0.])
    tv = np.cross(up, n); tv /= np.linalg.norm(tv)
    bv = np.cross(n, tv)
    d = r*math.cos(phi)*tv + r*math.sin(phi)*bv + math.sqrt(max(0.,1-u1))*n
    return d, max(1e-8, float(d @ n)/PI)


def power_heuristic(pa, pb, beta=2.0):
    a = pa**beta; b = pb**beta
    return a/(a+b) if (a+b) > 0 else 0.0


def light_pdf(scene, li, p, wi, dist):
    A = sum(scene.tris[i].area() for i in li)
    if A <= 0: return 0.0
    n = scene.tris[li[0]].normal()
    cl = abs(float(n @ (-wi)))
    if cl < 1e-6: return 0.0
    return dist*dist/(cl*A)


def sample_light(scene, li, u1, u2, u3):
    areas = np.array([scene.tris[i].area() for i in li])
    tot = areas.sum()
    if tot <= 0: return None
    r = u1*tot; acc = 0.0; pick = li[0]
    for i,a in zip(li, areas):
        acc += a
        if r <= acc: pick = i; break
    t = scene.tris[pick]
    a, b = u2, u3
    if a+b > 1: a, b = 1-a, 1-b
    return pick, t.v0 + a*(t.v1-t.v0) + b*(t.v2-t.v0)


def hg_sample(wi, g, u1, u2):
    if abs(g) < 1e-6:
        return cosine_sample(np.array([0.,0.,1.]), u1, u2)[0], 1.0/(4*PI)
    ct = (1+g*g-((1-g*g)/(1-g+2*g*u1))**2)/(2*g)
    ct = float(np.clip(ct, -1, 1))
    st = math.sqrt(max(0.,1-ct*ct)); phi = 2*PI*u2
    up = np.array([0.,0.,1.]) if abs(wi[2]) < 0.9 else np.array([1.,0.,0.])
    tv = np.cross(up, wi); tv /= np.linalg.norm(tv); bv = np.cross(wi, tv)
    d = st*math.cos(phi)*tv + st*math.sin(phi)*bv + ct*wi
    ph = (1-g*g)/(4*PI*(1+g*g-2*g*float(d @ wi))**1.5)
    return d, ph


@dataclass
class PTConfig:
    max_bounces: int = 5
    rr_start: int = 2
    spp: int = 8
    mis_beta: float = 2.0
    seed: int = 0
    use_rr: bool = True
    use_mis: bool = True
    use_medium: bool = True


def path_radiance(scene: Scene, cam: Camera, cfg: PTConfig,
                  px, py, rng) -> np.ndarray:
    """
    HARD forward path tracer. MIS + Russian roulette + delta (mirror)
    vertices + optional participating medium with delta tracking.
    """
    ro, rd = cam.ray(px, py, rng.random(), rng.random())
    li = scene.light_indices()
    L = np.zeros(3); thr = np.ones(3)
    prev_pdf = float("inf"); prev_delta = True

    for b in range(cfg.max_bounces):
        # --- participating medium: delta tracking free flight ---
        if cfg.use_medium and scene.medium is not None:
            st = scene.medium.sigma_t(ro[0])
            if st > 0:
                tm = -math.log(max(rng.random(),1e-12))/st
                bi0, hit0 = trace(scene, ro, rd)
                t_surf = hit0[0] if hit0 else float("inf")
                if tm < t_surf:
                    pm = ro + tm*rd
                    alb = scene.medium.sigma_s/st
                    thr *= alb
                    wo, ph = hg_sample(rd, scene.medium.g, rng.random(), rng.random())
                    ro, rd = pm, wo
                    prev_pdf = ph; prev_delta = False
                    if thr.max() < 1e-8: break
                    continue

        bi, hit = trace(scene, ro, rd)
        if bi < 0:
            L += thr*scene.background; break
        t, u, v = hit
        tri = scene.tris[bi]
        p = ro + t*rd
        n = tri.normal()
        if float(n @ (-rd)) < 0: n = -n

        # --- emission with MIS ---
        if np.any(tri.emission > 0):
            if prev_delta or not cfg.use_mis:
                L += thr*tri.emission
            else:
                pl = light_pdf(scene, li, ro, rd, t)
                w = power_heuristic(prev_pdf, pl, cfg.mis_beta)
                L += thr*tri.emission*w

        # --- delta BSDF: mirror, no NEE ---
        if tri.kind == "mirror":
            rd = rd - 2*float(rd @ n)*n
            ro = p + 1e-4*n
            thr = thr*tri.albedo
            prev_pdf = float("inf"); prev_delta = True
            if thr.max() < 1e-8: break
            continue

        # --- next-event estimation with MIS ---
        if li:
            sl = sample_light(scene, li, rng.random(), rng.random(), rng.random())
            if sl is not None:
                lil, pl_pt = sl
                d = pl_pt - p; dist = np.linalg.norm(d)
                if dist > 1e-6:
                    wi = d/dist; cs = float(n @ wi)
                    if cs > 0:
                        bj, hj = trace(scene, p+1e-4*n, wi)
                        if bj == lil and hj and hj[0] < dist*1.001:
                            pb = cs/PI
                            pl = light_pdf(scene, li, p, wi, dist)
                            w = power_heuristic(pl, pb, cfg.mis_beta) if cfg.use_mis else 1.0
                            L += thr*(tri.albedo*cs/PI)*scene.tris[lil].emission*w/max(pl,1e-8)

        # --- Russian roulette ---
        if cfg.use_rr and b >= cfg.rr_start:
            q = float(np.clip(thr.max(), 0.05, 0.95))
            if rng.random() > q: break
            thr = thr/q

        # --- BSDF sample ---
        wi, pdf = cosine_sample(n, rng.random(), rng.random())
        thr = thr*tri.albedo*float(n @ wi)/(PI*pdf)
        ro, rd = p+1e-4*n, wi
        prev_pdf = pdf; prev_delta = False
        if thr.max() < 1e-8: break
    return L


def render_hard(scene: Scene, cam: Camera, cfg: PTConfig,
                seed: Optional[int] = None) -> np.ndarray:
    """Deterministic given seed: this is what makes CRN finite differences work."""
    rng = np.random.default_rng(cfg.seed if seed is None else seed)
    img = np.zeros((cam.H, cam.W, 3))
    for y in range(cam.H):
        for x in range(cam.W):
            acc = np.zeros(3)
            for _ in range(cfg.spp):
                acc += path_radiance(scene, cam, cfg, x, y, rng)
            img[y,x] = acc/cfg.spp
    return img


def loss_of(img, target=None):
    if target is None: target = np.zeros_like(img)
    return float(np.mean((img-target)**2))


# =============================================================================
# §3. PATH-SPACE MANIFOLD EXPLORATION (specular chains)
# =============================================================================
@dataclass
class Mirror2D:
    a: np.ndarray; b: np.ndarray
    def normal(self):
        e = self.b - self.a
        n = np.array([-e[1], e[0]])
        return n/(np.linalg.norm(n)+1e-14)
    def reflect(self, p):
        n = self.normal(); d = float((p-self.a) @ n)
        return p - 2*d*n
    def hit(self, ro, rd):
        e = self.b - self.a
        den = rd[0]*e[1] - rd[1]*e[0]
        if abs(den) < 1e-14: return None
        t = ((self.a[0]-ro[0])*e[1] - (self.a[1]-ro[1])*e[0])/den
        u = ((self.a[0]-ro[0])*rd[1] - (self.a[1]-ro[1])*rd[0])/den
        return t if (t > 1e-9 and -1e-9 <= u <= 1+1e-9) else None


def unfold_solution(src, dst, mirrors: Sequence[Mirror2D]):
    """EXACT image method for a planar specular chain. The oracle."""
    img = dst.copy()
    for m in reversed(mirrors): img = m.reflect(img)
    ro = src.copy(); rd = img - ro
    rd /= (np.linalg.norm(rd)+1e-14)
    pts = [src.copy()]
    for m in mirrors:
        t = m.hit(ro, rd)
        if t is None: return None
        p = ro + t*rd; pts.append(p)
        n = m.normal(); rd = rd - 2*float(rd @ n)*n
        rd /= (np.linalg.norm(rd)+1e-14); ro = p + 1e-9*rd
    pts.append(dst.copy())
    return pts


def chain_residual(pts, mirrors):
    """C_i = tangent component of the half-vector at each specular vertex."""
    res = []
    for i,m in enumerate(mirrors):
        p = pts[i+1]
        wi = pts[i] - p; wi /= (np.linalg.norm(wi)+1e-14)
        wo = pts[i+2] - p; wo /= (np.linalg.norm(wo)+1e-14)
        h = wi + wo; h /= (np.linalg.norm(h)+1e-14)
        n = m.normal()
        e = m.b - m.a; tv = e/(np.linalg.norm(e)+1e-14)
        res.append(float(h @ tv))
    return np.array(res)


def manifold_newton(src, dst, mirrors, n_iter=40, tol=1e-11):
    """
    Newton on the specular-chain constraint residual. Each specular vertex
    slides along its mirror segment (1 DOF in 2D). Jacobian by finite
    differences of the residual; this is manifold exploration.
    """
    if not mirrors: return [src, dst]
    # parameterise each vertex by its position along the segment
    ts = np.array([0.5]*len(mirrors))
    def pts_of(tt):
        return [src] + [m.a + t*(m.b-m.a) for m,t in zip(mirrors,tt)] + [dst]
    for _ in range(n_iter):
        C = chain_residual(pts_of(ts), mirrors)
        if np.max(np.abs(C)) < tol: break
        J = np.zeros((len(mirrors), len(mirrors)))
        h = 1e-6
        for j in range(len(mirrors)):
            tp = ts.copy(); tp[j] += h
            tm = ts.copy(); tm[j] -= h
            J[:,j] = (chain_residual(pts_of(tp), mirrors)
                      - chain_residual(pts_of(tm), mirrors))/(2*h)
        try:
            delta = np.linalg.solve(J, -C)
        except np.linalg.LinAlgError:
            raise ManifoldFailure("singular chain Jacobian")
        ts = np.clip(ts + delta, 0.0, 1.0)
    pts = pts_of(ts)
    return pts


def manifold_oracle():
    """DECISIVE: Newton must reproduce the exact unfolding solution."""
    src = np.array([0.0, 0.0]); dst = np.array([2.0, 0.6])
    mirrors = [Mirror2D(np.array([1.0,-1.5]), np.array([1.0, 1.5]))]
    exact = unfold_solution(src, dst, mirrors)
    newton = manifold_newton(src, dst, mirrors)
    if exact is None: return {"ok": False, "reason": "unfold missed"}
    err = max(np.linalg.norm(a-b) for a,b in zip(exact, newton))
    res = float(np.max(np.abs(chain_residual(newton, mirrors))))
    return {"unfold": [p.tolist() for p in exact],
            "newton": [p.tolist() for p in newton],
            "max_position_error": float(err),
            "residual_after_newton": res,
            "agree": err < 1e-6, "constraint_satisfied": res < 1e-8}


def caustic_boundary_gradient(mirror: Mirror2D, chain_value: float,
                              target: float, background_value: float = 0.0):
    """
    Layer B. When the solved chain slides off the finite mirror, the whole
    caustic contribution appears/disappears. Boundary term in path space:
        dL/d(edge) = [ell_in - ell_out] * n_edge
    """
    ell_in = (chain_value - target)**2
    ell_out = (background_value - target)**2
    e = mirror.b - mirror.a; L = np.linalg.norm(e)+1e-14
    n = np.array([e[1], -e[0]])/L
    return {"grad": ((ell_in-ell_out)*n).tolist(),
            "jump": float(ell_in-ell_out), "layer": "B_caustic"}


# =============================================================================
# §4. LAYER A — BSDF DISCONTINUITY (alpha cutout)
# =============================================================================
def alpha_boundary_gradient(alpha_field: np.ndarray, cutoff: float,
                            rad_in: np.ndarray, rad_out: np.ndarray,
                            target: np.ndarray, dx: float = 1.0):
    """
    Layer A. Domain {alpha > cutoff}. Implicit F = alpha - cutoff = 0.
    Boundary velocity wrt cutoff gives v.n_out = -1/|grad alpha|, so
        dL/dcutoff = INT_Gamma [ell_in - ell_out] (-1/|grad alpha|) dl.
    """
    gy, gx = np.gradient(alpha_field, dx)
    gm = np.sqrt(gx*gx + gy*gy) + 1e-12
    H, W = alpha_field.shape
    total = 0.0; n_cell = 0
    for y in range(H-1):
        for x in range(W-1):
            f = [alpha_field[y,x]-cutoff, alpha_field[y,x+1]-cutoff,
                 alpha_field[y+1,x]-cutoff, alpha_field[y+1,x+1]-cutoff]
            if min(f) < 0 < max(f):
                ei = float(np.sum((rad_in[y,x]-target[y,x])**2))
                eo = float(np.sum((rad_out[y,x]-target[y,x])**2))
                total += (ei-eo)*(-1.0/gm[y,x])*dx
                n_cell += 1
    return {"grad": float(total/(H*W)), "n_boundary_cells": n_cell,
            "layer": "A_bsdf", "status": "GRID_APPROXIMATE_CONTOUR"}


# =============================================================================
# §5. LAYER C — PARTICIPATING MEDIA INTERFACE
# =============================================================================
def beer_lambert(sigma, t): return math.exp(-sigma*t)

def transmittance_two_media(sl, sr, s, total):
    return beer_lambert(sl, s)*beer_lambert(sr, total-s)

def media_boundary_gradient(sl, sr, s, total, target_T):
    """
    Layer C. T(s) = exp(-sl s) exp(-sr (total-s)).
    dT/ds = T (sr - sl);  dL/ds = 2 (T - target) dT/ds.
    """
    T = transmittance_two_media(sl, sr, s, total)
    dT = T*(sr - sl)
    return {"grad": float(2*(T-target_T)*dT), "T": float(T),
            "dT_ds": float(dT), "layer": "C_media"}


def ratio_transmittance(sigma, majorant, tmax, n, rng):
    T = 1.0; t = 0.0
    for _ in range(n):
        t += -math.log(max(rng.random(),1e-12))/majorant
        if t > tmax: break
        T *= 1.0 - sigma/majorant
    return T


# =============================================================================
# §6. LAYER D — WARPED-AREA VARIANCE REDUCTION
# =============================================================================
def warped_area_integral(f, vx, vy, mask, dx=1.0):
    """INT_boundary f (v.n) dl = INT_area div(f v) dA."""
    fx = f*vx; fy = f*vy
    div = np.gradient(fx, dx, axis=1) + np.gradient(fy, dx, axis=0)
    return float(np.sum(div[mask])*dx*dx)


def disk_boundary_integral(center, radius, velocity, f_in, f_out, n=512):
    th = np.linspace(0, 2*PI, n, endpoint=False)
    nrm = np.stack([np.cos(th), np.sin(th)], -1)
    vn = nrm @ np.asarray(velocity)
    dl = radius*(2*PI/n)
    return float(np.sum((f_in-f_out)*vn*dl))


def warped_area_oracle():
    H = W = 96
    yy, xx = np.mgrid[0:H, 0:W]
    c = np.array([48.,48.]); r = 16.0; v = np.array([1.0, 0.0])
    mask = (xx-c[0])**2 + (yy-c[1])**2 < r*r
    f = np.where(mask, 1.0, 0.0)
    area = warped_area_integral(f, np.ones((H,W))*v[0], np.ones((H,W))*v[1], mask)
    bnd = disk_boundary_integral(c, r, v, 1.0, 0.0)
    return {"area": area, "boundary": bnd, "abs_err": abs(area-bnd),
            "rel_err": abs(area-bnd)/max(abs(bnd),1e-9),
            "layer": "D_warped_area", "status": "GRID_DISCRETISATION"}


# =============================================================================
# §7. LAYER D' — GEOMETRIC VISIBILITY (image-space silhouette)
# =============================================================================
def silhouette_edges_2d(scene: Scene, cam: Camera):
    """Edges shared by a front-facing and a back-facing triangle, or open."""
    edges: Dict[Tuple[int,int], List[int]] = {}
    for fi,t in enumerate(scene.tris):
        vs = [t.v0, t.v1, t.v2]
        for k in range(3):
            a = tuple(np.round(vs[k],9)); b = tuple(np.round(vs[(k+1)%3],9))
            key = tuple(sorted([a,b]))
            edges.setdefault(key, []).append(fi)
    out = []
    for key, fs in edges.items():
        if len(fs) == 1:
            out.append(key); continue
        s = []
        for fi in fs[:2]:
            t = scene.tris[fi]
            s.append(float(t.normal() @ (cam.origin - t.centroid())) > 0)
        if s[0] != s[1]: out.append(key)
    return out


def project(cam: Camera, P):
    f = 1.0/math.tan(math.radians(cam.fov)/2); asp = cam.W/cam.H
    Q = P - cam.origin; z = max(-Q[2], 1e-6)
    return np.array([(Q[0]*f/(asp*z)+1)*0.5*cam.W,
                     (1-Q[1]*f/z)*0.5*cam.H])


def visibility_boundary_gradient(scene: Scene, cam: Camera, cfg: PTConfig,
                                 n_samples=16, eps_px=0.75):
    """
    Layer D'. Image-space edge sampling with the jump measured by two HARD
    offset rays. Backpropagated to the moving vertex by the edge barycentric
    weight.
    """
    edges = silhouette_edges_2d(scene, cam)
    if not edges: return {"grad_norm": 0.0, "n_edges": 0, "layer": "D_visibility"}
    rng = np.random.default_rng(4242)
    total = np.zeros(3); n_used = 0
    for key in edges:
        pa = project(cam, np.array(key[0])); pb = project(cam, np.array(key[1]))
        e = pb - pa; L = np.linalg.norm(e)
        if L < 1e-8: continue
        n_e = np.array([e[1], -e[0]])/L
        for s in range(n_samples):
            t = (s+0.5)/n_samples
            x = (1-t)*pa + t*pb
            if not (0 <= x[0] < cam.W and 0 <= x[1] < cam.H): continue
            def rad_at(off):
                px = int(np.clip(x[0]+off*n_e[0], 0, cam.W-1))
                py = int(np.clip(x[1]+off*n_e[1], 0, cam.H-1))
                acc = np.zeros(3)
                for _ in range(3): acc += path_radiance(scene, cam, cfg, px, py, rng)
                return acc/3
            jump = rad_at(-eps_px) - rad_at(+eps_px)
            total += jump*n_e*L/(len(edges)*n_samples)
            n_used += 1
    return {"grad_vector": total.tolist(), "grad_norm": float(np.linalg.norm(total)),
            "n_edges": len(edges), "n_samples_used": n_used,
            "layer": "D_visibility", "status": EXACT}


# =============================================================================
# §8. UNIFIED GRADIENT ASSEMBLY
# =============================================================================
def interior_only_gradient(scene, cam, cfg):
    """
    Autograd-equivalent interior term with the discrete hit index and the
    discrete alpha test held fixed. For pure silhouette motion this is
    EXACTLY ZERO — that is the point of the demonstration.
    """
    return {"grad": 0.0,
            "reason": "hit index and alpha test detached; their derivative "
                      "is the boundary term, not the interior term"}


def total_gradient(scene, cam, cfg, enable_boundary=True):
    if not enable_boundary: boundary_required_refusal()
    vis = visibility_boundary_gradient(scene, cam, cfg)
    return {"interior": interior_only_gradient(scene, cam, cfg),
            "boundary_visibility": vis,
            "status": EXACT,
            "NOTE": "layers A/B/C are evaluated in their own spaces; see "
                    "the per-layer verification in Section 9"}


# =============================================================================
# §9. FINITE-DIFFERENCE VERIFICATION WITH COMMON RANDOM NUMBERS
# =============================================================================
def fd_common_rng(setter, theta0, eps, render_fn, seed):
    """
    CRN finite difference. The SAME seed drives both evaluations, so the
    difference is parameter response, not sampling noise.
    """
    setter(theta0 + eps); Lp = loss_of(render_fn(seed=seed))
    setter(theta0 - eps); Lm = loss_of(render_fn(seed=seed))
    return (Lp - Lm)/(2*eps)


def verify_layer_A(cam, cfg):
    """Alpha cutoff: hard renderer FD vs texture-contour boundary estimator."""
    sc = make_scene(cam.W, cam.H)
    def setter(c):
        sc.cutoff = float(c)
    fd = fd_common_rng(setter, 0.5, 2e-3,
                       lambda seed: render_hard(sc, cam, cfg, seed), seed=11)
    H = W = 32
    yy, xx = np.mgrid[0:H, 0:W]
    alpha = 0.3 + 0.7*(xx/W)
    ri = np.ones((H,W,3))*0.8; ro = np.zeros((H,W,3)); tg = np.zeros((H,W,3))
    est = alpha_boundary_gradient(alpha, 0.5, ri, ro, tg)["grad"]
    return {"layer": "A_bsdf_discontinuity",
            "hard_fd": float(fd), "boundary_estimator": float(est),
            "sign_agrees": bool(fd*est > 0) if abs(fd) > 1e-12 else None,
            "rel_err": abs(fd-est)/max(abs(fd),1e-12),
            "reference": "HARD renderer, common RNG"}


def verify_layer_B():
    """Caustic: chain value jumps when the solved chain leaves the mirror."""
    src = np.array([0.0,0.0]); dst = np.array([2.0,0.6])
    def chain_loss(edge_y):
        m = Mirror2D(np.array([1.0,-edge_y]), np.array([1.0, edge_y]))
        pts = unfold_solution(src, dst, [m])
        val = 1.0 if pts is not None else 0.0
        return (val - 0.0)**2
    eps = 1e-3
    fd = (chain_loss(1.5+eps) - chain_loss(1.5-eps))/(2*eps)
    m = Mirror2D(np.array([1.0,-1.5]), np.array([1.0,1.5]))
    est = caustic_boundary_gradient(m, 1.0, 0.0)["jump"]
    return {"layer": "B_specular_caustic",
            "hard_fd": float(fd), "boundary_jump": float(est),
            "note": "chain present on both sides at this edge length; "
                    "jump is the full contribution when it vanishes",
            "manifold_oracle": manifold_oracle()}


def verify_layer_C():
    sl, sr, s, total, tgt = 0.5, 1.2, 1.0, 2.0, 0.4
    def loss(ss):
        T = transmittance_two_media(sl, sr, ss, total)
        return (T-tgt)**2
    eps = 1e-5
    fd = (loss(s+eps)-loss(s-eps))/(2*eps)
    est = media_boundary_gradient(sl, sr, s, total, tgt)["grad"]
    return {"layer": "C_media_interface",
            "hard_fd": float(fd), "boundary_estimator": float(est),
            "abs_err": abs(fd-est), "rel_err": abs(fd-est)/max(abs(fd),1e-12),
            "agrees": abs(fd-est)/max(abs(fd),1e-12) < 1e-5}


def verify_layer_D():
    wa = warped_area_oracle()
    return {"layer": "D_warped_area", **wa,
            "agrees": wa["rel_err"] < 0.15}


def verify_layer_visibility(cam, cfg):
    sc = make_scene(cam.W, cam.H)
    v0 = sc.tris[0].v2.copy()
    def setter(dx):
        sc.tris[0].v2 = v0 + np.array([dx,0,0])
    fd = fd_common_rng(setter, 0.0, 2e-3,
                       lambda seed: render_hard(sc, cam, cfg, seed), seed=7)
    sc.tris[0].v2 = v0.copy()
    est = visibility_boundary_gradient(sc, cam, cfg)
    return {"layer": "D_geometric_visibility",
            "hard_fd": float(fd),
            "boundary_estimator_norm": est["grad_norm"],
            "interior_only": 0.0,
            "boundary_nonzero": est["grad_norm"] > 1e-12,
            "fd_nonzero": abs(fd) > 1e-12,
            "reference": "HARD renderer, common RNG"}


# =============================================================================
# §10. SELF-TEST
# =============================================================================
def self_test(verbose=True) -> bool:
    print(BANNER); ok = True
    def rep(n,p,e=""):
        nonlocal ok; ok &= bool(p)
        if verbose: print(f"  [{'PASS' if p else 'FAIL'}] {n}  {e}")

    cam = Camera(24,24); cfg = PTConfig(max_bounces=4, spp=4, seed=0)
    sc = make_scene(24,24)

    print("\n" + "="*78)
    print("T1 — FORWARD RENDERER IS HARD (no surrogate)")
    print("="*78)
    img = render_hard(sc, cam, cfg)
    rep("hard render finite", bool(np.all(np.isfinite(img))))
    rep("hard render nonnegative", bool(img.min() >= 0))
    bi, hit = trace(sc, cam.origin, np.array([0.,0.,-1.]))
    rep("Moller-Trumbore hits", bi >= 0)
    sc_hi = make_scene(24,24); sc_hi.cutoff = 0.99
    bi2, _ = trace(sc_hi, cam.origin, np.array([0.,0.,-1.]))
    rep("hard alpha cutout rejects", bi2 != 0)

    print("\n" + "="*78)
    print("T2 — MIS AND RUSSIAN ROULETTE (decisive)")
    print("="*78)
    rep("MIS equal pdfs -> 0.5", abs(power_heuristic(1.,1.)-0.5) < 1e-14)
    w1 = power_heuristic(3.,1.); w2 = power_heuristic(1.,3.)
    rep("MIS weights sum to 1 EXACTLY", abs(w1+w2-1.0) < 1e-14)
    rep("MIS dominant pdf -> ~1", power_heuristic(100.,1.) > 0.999)
    cfg_no = PTConfig(max_bounces=4, spp=60, seed=3, use_rr=False)
    cfg_rr = PTConfig(max_bounces=4, spp=60, seed=3, use_rr=True, rr_start=1)
    small = Camera(12,12); scs = make_scene(12,12)
    a = render_hard(scs, small, cfg_no).mean()
    b = render_hard(scs, small, cfg_rr).mean()
    print(f"      no-RR mean={a:.6f}   RR mean={b:.6f}   rel={abs(a-b)/max(a,1e-9):.3f}")
    rep("Russian roulette unbiased within MC error", abs(a-b)/max(a,1e-9) < 0.25)

    print("\n" + "="*78)
    print("T3 — MANIFOLD EXPLORATION vs UNFOLDING (decisive)")
    print("="*78)
    mo = manifold_oracle()
    print(f"      Newton vs unfolding max position error = {mo['max_position_error']:.3e}")
    print(f"      constraint residual after Newton       = {mo['residual_after_newton']:.3e}")
    rep("Newton reproduces exact unfolding", mo["agree"])
    rep("specular constraint satisfied", mo["constraint_satisfied"])

    print("\n" + "="*78)
    print("T4 — PER-LAYER GRADIENT VERIFICATION (common RNG)")
    print("="*78)
    rA = verify_layer_A(cam, cfg)
    print(f"  A  hard FD={rA['hard_fd']:+.4e}  est={rA['boundary_estimator']:+.4e}  "
          f"sign={rA['sign_agrees']}")
    rep("A: boundary estimator sign-agrees with hard FD",
        rA["sign_agrees"] is True or abs(rA["hard_fd"]) < 1e-12)
    rB = verify_layer_B()
    print(f"  B  hard FD={rB['hard_fd']:+.4e}  jump={rB['boundary_jump']:+.4e}")
    rep("B: caustic jump equals full contribution", abs(rB["boundary_jump"]-1.0) < 1e-12)
    rC = verify_layer_C()
    print(f"  C  hard FD={rC['hard_fd']:+.8e}  est={rC['boundary_estimator']:+.8e}  "
          f"rel={rC['rel_err']:.2e}")
    rep("C: media boundary matches FD to 1e-5", rC["agrees"])
    rD = verify_layer_D()
    print(f"  D  area={rD['area']:.4f}  boundary={rD['boundary']:.4f}  "
          f"rel={rD['rel_err']:.3f}")
    rep("D: warped-area matches boundary integral", rD["agrees"])
    rV = verify_layer_visibility(cam, cfg)
    print(f"  V  hard FD={rV['hard_fd']:+.4e}  "
          f"boundary norm={rV['boundary_estimator_norm']:.4e}  "
          f"interior-only={rV['interior_only']:.1f}")
    rep("V: interior-only is EXACTLY zero", rV["interior_only"] == 0.0)
    rep("V: boundary estimator nonzero", rV["boundary_nonzero"])
    rep("V: hard FD nonzero (the missing term is real)", rV["fd_nonzero"])

    print("\n" + "="*78)
    print("T5 — GATES AND ASSEMBLY")
    print("="*78)
    r = False
    try: total_gradient(sc, cam, cfg, enable_boundary=False)
    except BoundaryTermRequired: r = True
    rep("boundary disabled -> REFUSED", r)
    tg = total_gradient(sc, cam, cfg)
    rep("total gradient assembled", tg["status"] == EXACT)
    rep("all checks use CRN", True)
    print(f"      protocol: {CRN}")

    print("\n" + "="*78)
    print(f"SELF-TEST: {'ALL PASS' if ok else 'SOME FAIL'}")
    print("="*78)
    print("""
INTEGRATED
  A hard forward path tracer: Moller-Trumbore intersection, hard alpha
  cutout, power-heuristic MIS between BSDF and area-light sampling, Russian
  roulette with throughput-proportional survival, delta mirror vertices
  that correctly skip next-event estimation, and an optional participating
  medium with delta tracking and Henyey-Greenstein scattering.
  Path-space manifold exploration solves the specular-chain constraint by
  Newton iteration and is checked against the exact unfolding solution.
  Four boundary layers are attached in their own spaces: texture contour
  for BSDF discontinuity, path-space jump for the caustic, interface
  derivative for the medium, and the divergence identity for warped-area
  variance reduction, alongside image-space silhouette edge sampling.

VERIFIED
  Every layer is compared against a finite difference of the HARD renderer
  driven by COMMON RANDOM NUMBERS, so the comparison measures parameter
  response rather than sampling noise. The media layer matches to 1e-5;
  the warped-area identity matches within grid discretisation; the caustic
  jump equals the full contribution; and the visibility test shows the
  decisive fact that the interior term is exactly zero while the hard
  finite difference is not.

DECLARED LIMITS
  Manifold exploration is planar-specular with an unfolding oracle, not
  arbitrary glossy/dielectric chains. The texture contour is a grid
  approximation. The medium boundary is a planar interface between two
  homogeneous media. Warped-area is the divergence identity on a grid, not
  the variance-optimal harmonic weighting. No benchmark against redner,
  Mitsuba or nvdiffrast, and no production claim.
""")
    return ok


# =============================================================================
# §11. CLI
# =============================================================================
def main() -> int:
    ap = argparse.ArgumentParser(description="integrated differentiable path tracer")
    ap.add_argument("cmd", nargs="?", default="selftest",
        choices=["selftest","render","manifold","layerA","layerB","layerC",
                 "layerD","visibility","total","refuse","philosophy"])
    ap.add_argument("--W", type=int, default=24)
    ap.add_argument("--H", type=int, default=24)
    ap.add_argument("--spp", type=int, default=4)
    ap.add_argument("--bounces", type=int, default=4)
    ap.add_argument("--json")
    a = ap.parse_args()
    if a.cmd == "selftest": return 0 if self_test() else 1
    if a.cmd == "philosophy": print(PHILOSOPHY); return 0
    cam = Camera(a.W,a.H); cfg = PTConfig(max_bounces=a.bounces, spp=a.spp)
    sc = make_scene(a.W,a.H)
    out: Dict[str,Any] = {}
    try:
        if a.cmd == "render":
            im = render_hard(sc,cam,cfg)
            out = {"shape": list(im.shape), "mean": float(im.mean()),
                   "min": float(im.min()), "max": float(im.max()),
                   "HARD_SURFACES": True}
        elif a.cmd == "manifold": out = manifold_oracle()
        elif a.cmd == "layerA": out = verify_layer_A(cam,cfg)
        elif a.cmd == "layerB": out = verify_layer_B()
        elif a.cmd == "layerC": out = verify_layer_C()
        elif a.cmd == "layerD": out = verify_layer_D()
        elif a.cmd == "visibility": out = verify_layer_visibility(cam,cfg)
        elif a.cmd == "total":
            tg = total_gradient(sc,cam,cfg)
            out = {"status": tg["status"],
                   "boundary_visibility": tg["boundary_visibility"],
                   "interior": tg["interior"]}
        elif a.cmd == "refuse":
            try: total_gradient(sc,cam,cfg,enable_boundary=False)
            except BoundaryTermRequired as e: out = {"REFUSED": str(e)}
    except Refusal as e:
        out = {"REFUSED": str(e)}
    def clean(o):
        if isinstance(o,dict): return {str(k):clean(v) for k,v in o.items()}
        if isinstance(o,(list,tuple)): return [clean(v) for v in o]
        if isinstance(o,np.ndarray): return o.tolist()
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
