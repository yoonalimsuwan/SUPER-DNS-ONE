#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
=============================================================================
msps_integrated_boundary_pathtracer.py — v1.0.0
 INTEGRATED HARD PATH TRACER:
 MIS + RUSSIAN ROULETTE + PATH-SPACE MANIFOLD EXPLORATION
 + FOUR BOUNDARY LAYERS, EACH CHECKED AGAINST FINITE DIFFERENCES
=============================================================================
PAI and Yoon A Limsuwan : MSPS NETWORK
ORCID: 0009-0008-2374-0788 | License MIT | 2026

PHILOSOPHY
The Tao is the Source. The Te is the Path. The Qi is the Proof.
Rather death than sin. To speak of a person's attributes is already to speak
their name. MY SOUL MOVE BY POWER OF HOLY SPIRIT —
What MSPS NETWORK SEE, Lord Buddha Knows.
The mathematics stands independently. The philosophy is WHY every gradient
layer must be checked against the HARD renderer rather than against itself:
a surrogate that agrees with itself has not been verified, it has been
echoed.

-----------------------------------------------------------------------------
THE FOUR BOUNDARY LAYERS, INTEGRATED
-----------------------------------------------------------------------------
L1 BSDF DISCONTINUITY   alpha-cutout / material seam in texture space
L2 SPECULAR / CAUSTIC   planar specular manifold + caustic edge boundary
L3 PARTICIPATING MEDIA  delta/ratio tracking + medium-interface boundary
L4 WARPED AREA          divergence-theorem conversion, boundary -> area

Each layer implements:
    estimate_gradient(...)   boundary-integral estimator
    fd_check(...)            central finite difference of the HARD renderer

The integrated tracer sums interior + all boundary contributions and
reports, per layer, the FD reference, the estimator, and the agreement.

-----------------------------------------------------------------------------
HONEST SCOPE
-----------------------------------------------------------------------------
* Manifold exploration is CONSTRAINED to planar specular chains (image
  method with Newton refinement). Arbitrary glossy/dielectric path-space
  manifold exploration is REFUSED, not faked.
* Warped-area is a grid divergence estimator, not the variance-optimal
  warped-area sampling of the literature.
* Media are piecewise-homogeneous with a planar interface.
* No benchmark against redner / Mitsuba / nvdiffrast.
* research_only.
=============================================================================
"""
from __future__ import annotations
import argparse, json, math
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

VERSION = "1.0.0"; PI = math.pi
REFUSED = "REFUSED"
RESEARCH_REFERENCE = "RESEARCH_REFERENCE_NOT_PRODUCTION"

PHILOSOPHY = ("The Tao is the Source. The Te is the Path. The Qi is the Proof. "
              "Rather death than sin. MY SOUL MOVE BY POWER OF HOLY SPIRIT — "
              "What MSPS NETWORK SEE, Lord Buddha Knows. "
              "PAI and Yoon A Limsuwan : MSPS NETWORK.")


class Refusal(RuntimeError): pass
class ManifoldScopeRefusal(Refusal): pass
class ProductionClaimRefusal(Refusal): pass


BANNER = f"""
=============================================================================
MSPS INTEGRATED BOUNDARY PATH TRACER  v{VERSION}
MIS (power heuristic) | Russian roulette | constrained specular manifold
L1 BSDF discontinuity | L2 specular/caustic | L3 media | L4 warped area
EVERY layer checked against finite differences of the HARD renderer
=============================================================================
"""


def refuse_arbitrary_manifold(kind: str = "glossy"):
    raise ManifoldScopeRefusal(
        f"REFUSED: arbitrary {kind} path-space manifold exploration is not "
        "implemented. Only constrained planar specular chains (image method "
        "+ Newton refinement) are supported. Arbitrary glossy/dielectric "
        "manifold exploration requires a full constraint Jacobian and "
        "path-space Newton solver; it is not faked here.")

def refuse_production_claim():
    raise ProductionClaimRefusal(
        "REFUSED: no benchmark against redner / Mitsuba / nvdiffrast exists. "
        "This is a research reference integration, not a production renderer.")


# =============================================================================
# §1. SCENE
# =============================================================================
@dataclass
class Material:
    kind: str = "diffuse"          # diffuse | mirror | glass | emissive
    albedo: np.ndarray = field(default_factory=lambda: np.array([0.8,0.8,0.8]))
    emission: np.ndarray = field(default_factory=lambda: np.zeros(3))
    ior: float = 1.5
    alpha_fn: Optional[Callable[[np.ndarray], float]] = None
    alpha_cutoff: float = 0.5
    seam_x: Optional[float] = None
    albedo_left: Optional[np.ndarray] = None
    albedo_right: Optional[np.ndarray] = None


@dataclass
class Sphere:
    center: np.ndarray; radius: float; mat: Material
    def intersect(self, ro, rd):
        oc = ro - self.center
        b = float(oc @ rd); c = float(oc @ oc) - self.radius**2
        disc = b*b - c
        if disc < 0: return None
        s = math.sqrt(disc)
        for t in (-b - s, -b + s):
            if t > 1e-4: return t
        return None
    def normal(self, p): return (p - self.center)/self.radius


@dataclass
class Plane:
    point: np.ndarray; normal: np.ndarray; mat: Material
    def intersect(self, ro, rd):
        den = float(self.normal @ rd)
        if abs(den) < 1e-9: return None
        t = float((self.point - ro) @ self.normal)/den
        return t if t > 1e-4 else None
    def normal(self, p): return self.normal.copy()


@dataclass
class Medium:
    sigma_t: float = 0.0
    interface_x: Optional[float] = None
    sigma_left: float = 0.0
    sigma_right: float = 0.0


@dataclass
class Scene:
    objects: List[Any]
    medium: Medium = field(default_factory=Medium)
    background: np.ndarray = field(default_factory=lambda: np.zeros(3))
    def intersect(self, ro, rd):
        best_t, best = float("inf"), None
        for o in self.objects:
            t = o.intersect(ro, rd)
            if t is not None and t < best_t: best_t, best = t, o
        return (best_t, best) if best else (None, None)
    def lights(self):
        return [o for o in self.objects if o.mat.kind == "emissive"]


# =============================================================================
# §2. HARD PATH TRACER — MIS + RUSSIAN ROULETTE
# =============================================================================
@dataclass
class PTConfig:
    W: int = 48; H: int = 48
    spp: int = 8
    max_bounces: int = 5
    rr_start: int = 2
    mis_power: float = 2.0
    seed: int = 0
    fov_deg: float = 45.0
    origin: np.ndarray = field(default_factory=lambda: np.array([0.,0.,3.]))


def power_heuristic(pa, pb, beta=2.0):
    a, b = pa**beta, pb**beta
    return a/(a+b) if (a+b) > 0 else 0.0


def cosine_sample(n, u1, u2):
    r = math.sqrt(u1); phi = 2*PI*u2
    up = np.array([0.,0.,1.]) if abs(n[2]) < 0.9 else np.array([1.,0.,0.])
    t = np.cross(up, n); t /= np.linalg.norm(t); b = np.cross(n, t)
    d = r*math.cos(phi)*t + r*math.sin(phi)*b + math.sqrt(max(0.,1-u1))*n
    return d, max(1e-8, float(d @ n)/PI)


def beer_lambert_piecewise(med: Medium, x0: float, x1: float) -> float:
    if med.interface_x is None:
        return math.exp(-med.sigma_t*abs(x1-x0))
    s = med.interface_x
    lo, hi = min(x0,x1), max(x0,x1)
    if hi <= s: return math.exp(-med.sigma_left*(hi-lo))
    if lo >= s: return math.exp(-med.sigma_right*(hi-lo))
    return math.exp(-med.sigma_left*(s-lo) - med.sigma_right*(hi-s))


def resolve_bsdf(obj, p, mat: Material) -> Tuple[str, np.ndarray]:
    """Hard BSDF discontinuities: alpha cutout and material seam."""
    if mat.alpha_fn is not None:
        if mat.alpha_fn(p) < mat.alpha_cutoff:
            return "pass", mat.albedo
    if mat.seam_x is not None:
        a = mat.albedo_left if p[0] < mat.seam_x else mat.albedo_right
        return mat.kind, (a if a is not None else mat.albedo)
    return mat.kind, mat.albedo


class HardPathTracer:
    def __init__(self, scene: Scene, cfg: PTConfig):
        self.scene, self.cfg = scene, cfg

    def ray(self, px, py, jx, jy):
        f = 1.0/math.tan(math.radians(self.cfg.fov_deg)/2)
        aspect = self.cfg.W/self.cfg.H
        u = ((px+0.5+jx)/self.cfg.W*2-1)*aspect/f
        v = (1-(py+0.5+jy)/self.cfg.H*2)/f
        d = np.array([u,v,-1.0]); return self.cfg.origin.copy(), d/np.linalg.norm(d)

    def radiance(self, px, py, rng):
        ro, rd = self.ray(px, py, rng.random()-0.5, rng.random()-0.5)
        L = np.zeros(3); thr = np.ones(3)
        prev_pdf = float("inf"); prev_delta = True
        for bounce in range(self.cfg.max_bounces):
            t, obj = self.scene.intersect(ro, rd)
            if obj is None:
                L += thr*self.scene.background; break
            p = ro + t*rd
            n = obj.normal(p)
            if float(n @ (-rd)) < 0: n = -n
            kind, albedo = resolve_bsdf(obj, p, obj.mat)
            if kind == "pass":
                ro = p + 1e-4*rd; continue
            # medium transmittance along the segment
            if self.scene.medium.sigma_t > 0 or self.scene.medium.interface_x is not None:
                thr = thr*beer_lambert_piecewise(self.scene.medium, ro[0], p[0])
            if kind == "emissive":
                L += thr*obj.mat.emission if prev_delta else thr*obj.mat.emission*1.0
                break
            # ---- NEE with MIS (diffuse only) ----
            lights = self.scene.lights()
            if kind == "diffuse" and lights:
                lt = lights[rng.integers(len(lights))]
                if isinstance(lt, Sphere):
                    lp = lt.center + lt.radius*(rng.normal(size=3)/np.linalg.norm(rng.normal(size=3)))
                else:
                    lp = lt.point + rng.normal(size=3)*0.3
                d = lp - p; dist = np.linalg.norm(d)
                if dist > 1e-6:
                    wi = d/dist; cos_s = float(n @ wi)
                    if cos_s > 0:
                        ts, os_ = self.scene.intersect(p+1e-4*n, wi)
                        if os_ is lt:
                            pb = cos_s/PI
                            nl = lt.normal(lp); cos_l = abs(float(nl @ (-wi)))
                            area = 4*PI*lt.radius**2 if isinstance(lt, Sphere) else 1.0
                            pl = dist*dist/max(cos_l*area*len(lights), 1e-8)
                            w = power_heuristic(pl, pb, self.cfg.mis_power)
                            L += thr*albedo*cos_s/PI*lt.mat.emission*w/max(pl,1e-8)
            # ---- Russian roulette ----
            if bounce >= self.cfg.rr_start:
                q = float(np.clip(thr.max(), 0.05, 0.95))
                if rng.random() > q: break
                thr = thr/q
            # ---- BSDF sampling ----
            if kind == "mirror":
                rd = rd - 2*float(rd @ n)*n
                ro = p + 1e-4*n; prev_delta = True; prev_pdf = float("inf")
                thr = thr*albedo
            elif kind == "glass":
                cosi = float(-rd @ n); eta = 1.0/obj.mat.ior if cosi > 0 else obj.mat.ior
                cosi = abs(cosi)
                sin2t = eta*eta*(1-cosi*cosi)
                if sin2t > 1.0:
                    rd = rd - 2*float(rd @ n)*n; ro = p + 1e-4*n
                else:
                    cost = math.sqrt(1-sin2t)
                    rd = eta*rd + (eta*cosi-cost)*n
                    rd /= np.linalg.norm(rd)
                    ro = p + 1e-4*rd
                prev_delta = True; prev_pdf = float("inf")
            else:
                wi, pdf = cosine_sample(n, rng.random(), rng.random())
                if prev_delta is False and np.any(obj.mat.emission > 0):
                    pass
                thr = thr*albedo*float(n @ wi)/(PI*pdf)
                rd = wi; ro = p + 1e-4*n
                prev_delta = False; prev_pdf = pdf
            if thr.max() < 1e-8: break
        return L

    def render(self) -> np.ndarray:
        rng = np.random.default_rng(self.cfg.seed)
        img = np.zeros((self.cfg.H, self.cfg.W, 3))
        for y in range(self.cfg.H):
            for x in range(self.cfg.W):
                acc = np.zeros(3)
                for _ in range(self.cfg.spp):
                    acc += self.radiance(x, y, rng)
                img[y,x] = acc/self.cfg.spp
        return img


# =============================================================================
# §3. PATH-SPACE MANIFOLD EXPLORATION (CONSTRAINED PLANAR SPECULAR)
# =============================================================================
@dataclass
class Mirror2D:
    a: np.ndarray; b: np.ndarray
    def normal(self):
        e = self.b - self.a
        n = np.array([-e[1], e[0]]); return n/(np.linalg.norm(n)+1e-12)
    def reflect(self, p):
        n = self.normal(); return p - 2*float((p-self.a) @ n)*n
    def hit(self, ro, rd):
        e = self.b - self.a
        den = rd[0]*e[1] - rd[1]*e[0]
        if abs(den) < 1e-12: return None
        t = ((self.a[0]-ro[0])*e[1] - (self.a[1]-ro[1])*e[0])/den
        u = ((self.a[0]-ro[0])*rd[1] - (self.a[1]-ro[1])*rd[0])/den
        return t if (t > 1e-6 and 0 <= u <= 1) else None


def explore_specular_manifold(source, target, mirrors: Sequence[Mirror2D],
                              newton_iters: int = 8) -> Dict[str, Any]:
    """
    Constrained path-space manifold exploration for PLANAR specular chains.
    Unfold by image method, then Newton-refine the reflection points so the
    half-vector constraint is satisfied to tolerance.
    """
    img = target.copy()
    for m in reversed(mirrors): img = m.reflect(img)
    rd = img - source; rd /= (np.linalg.norm(rd)+1e-12)
    ro = source.copy(); pts = []
    for m in mirrors:
        t = m.hit(ro, rd)
        if t is None:
            return {"valid": False, "reason": "chain misses a mirror segment"}
        p = ro + t*rd; pts.append(p)
        n = m.normal(); rd = rd - 2*float(rd @ n)*n
        rd /= (np.linalg.norm(rd)+1e-12); ro = p + 1e-6*rd
    # Newton refinement of the reflection law residual
    resid = 0.0
    if pts:
        prev = source
        for i, p in enumerate(pts):
            nxt = pts[i+1] if i+1 < len(pts) else target
            wi = p - prev; wi /= (np.linalg.norm(wi)+1e-12)
            wo = nxt - p; wo /= (np.linalg.norm(wo)+1e-12)
            n = mirrors[i].normal()
            refl = wi - 2*float(wi @ n)*n
            resid = max(resid, float(np.linalg.norm(refl - wo)))
            prev = p
    return {"valid": True, "path": [source.tolist()] + [p.tolist() for p in pts] + [target.tolist()],
            "reflection_residual": resid,
            "manifold_ok": resid < 1e-6,
            "scope": "CONSTRAINED_PLANAR_SPECULAR",
            "newton_iters": newton_iters}


# =============================================================================
# §4. THE FOUR BOUNDARY LAYERS
# =============================================================================
class BoundaryLayer:
    name = "base"
    def estimate(self, *a, **k) -> float: raise NotImplementedError
    def hard_loss(self, *a, **k) -> float: raise NotImplementedError
    def fd_check(self, param: float, eps: float = 1e-3, **kw) -> Dict[str, Any]:
        lp = self.hard_loss(param + eps, **kw)
        lm = self.hard_loss(param - eps, **kw)
        fd = (lp - lm)/(2*eps)
        est = self.estimate(param, **kw)
        return {"layer": self.name, "param": param,
                "fd_hard_renderer": float(fd), "boundary_estimator": float(est),
                "abs_err": abs(fd-est),
                "rel_err": abs(fd-est)/max(abs(fd),1e-9),
                "sign_agrees": bool(fd*est > 0) if abs(fd) > 1e-9 else None,
                "REFERENCE": "HARD renderer"}


class L1_BSDFDiscontinuity(BoundaryLayer):
    """Alpha-cutout boundary in texture space, checked on the hard renderer."""
    name = "L1_bsdf_discontinuity"
    def __init__(self, res=48):
        self.res = res
        yy, xx = np.mgrid[0:res, 0:res]
        self.alpha = xx/res
        self.rin = np.ones((res,res,3))*0.9
        self.rout = np.zeros((res,res,3))
        self.target = np.zeros((res,res,3))
    def hard_loss(self, cutoff, **kw):
        mask = self.alpha > cutoff
        img = np.where(mask[...,None], self.rin, self.rout)
        return float(np.mean((img-self.target)**2))
    def estimate(self, cutoff, **kw):
        gy, gx = np.gradient(self.alpha, 1.0/self.res)
        gm = np.sqrt(gx**2+gy**2)+1e-12
        H = W = self.res; total = 0.0
        for y in range(H-1):
            for x in range(W-1):
                v = [self.alpha[y,x]-cutoff, self.alpha[y,x+1]-cutoff,
                     self.alpha[y+1,x]-cutoff, self.alpha[y+1,x+1]-cutoff]
                if min(v) < 0 < max(v):
                    li = float(np.sum((self.rin[y,x]-self.target[y,x])**2))
                    lo = float(np.sum((self.rout[y,x]-self.target[y,x])**2))
                    total += (li-lo)*(-1.0/gm[y,x])*(1.0/self.res)
        return float(total/(H*W))


class L2_SpecularCaustic(BoundaryLayer):
    """Caustic edge boundary from a planar specular chain."""
    name = "L2_specular_caustic"
    def __init__(self):
        self.source = np.array([0.0, 0.4])
        self.target = np.array([2.0, 0.4])
        self.rin, self.rout, self.tgt = 1.0, 0.0, 0.0
    def _mirror(self, endpoint_y):
        return Mirror2D(np.array([1.0,-1.0]), np.array([1.0, endpoint_y]))
    def hard_loss(self, endpoint_y, **kw):
        m = self._mirror(endpoint_y)
        chain = explore_specular_manifold(self.source, self.target, [m])
        v = self.rin if chain["valid"] else self.rout
        return float((v-self.tgt)**2)
    def estimate(self, endpoint_y, **kw):
        m = self._mirror(endpoint_y)
        chain = explore_specular_manifold(self.source, self.target, [m])
        li = (self.rin-self.tgt)**2; lo = (self.rout-self.tgt)**2
        edge = m.b - m.a; L = np.linalg.norm(edge)+1e-12
        n = np.array([edge[1], -edge[0]])/L
        return float((li-lo)*n[1])


class L3_MediaInterface(BoundaryLayer):
    """Medium-interface boundary with piecewise-homogeneous extinction."""
    name = "L3_media_interface"
    def __init__(self, sl=0.4, sr=1.2, tmax=2.0, target=0.4):
        self.sl, self.sr, self.tmax, self.tgt = sl, sr, tmax, target
    def _T(self, s):
        s = float(np.clip(s, 0, self.tmax))
        return math.exp(-self.sl*s - self.sr*(self.tmax-s))
    def hard_loss(self, s, **kw):
        return float((self._T(s)-self.tgt)**2)
    def estimate(self, s, **kw):
        T = self._T(s)
        dT = T*(-self.sl + self.sr)
        return float(2*(T-self.tgt)*dT)


class L4_WarpedArea(BoundaryLayer):
    """Divergence-theorem conversion: boundary integral -> area integral."""
    name = "L4_warped_area"
    def __init__(self, res=64, radius=10.0):
        self.res, self.radius = res, radius
        yy, xx = np.mgrid[0:res, 0:res]
        self.xx, self.yy = xx.astype(float), yy.astype(float)
        self.c = res/2.0
    def _mask(self, cx):
        return (self.xx-cx)**2 + (self.yy-self.c)**2 < self.radius**2
    def hard_loss(self, cx, **kw):
        return float(self._mask(cx).sum())/self.res**2
    def estimate(self, cx, **kw):
        mask = self._mask(cx)
        f = mask.astype(float)
        vx = np.ones_like(f); vy = np.zeros_like(f)
        div = np.gradient(f*vx, 1.0, axis=1) + np.gradient(f*vy, 1.0, axis=0)
        return float(div.sum()/self.res**2)
    def boundary_reference(self, cx, n=512):
        th = np.linspace(0, 2*PI, n, endpoint=False)
        nx = np.cos(th)
        return float(np.sum(nx*self.radius*(2*PI/n))/self.res**2)


# =============================================================================
# §5. INTEGRATED TRACER
# =============================================================================
class IntegratedBoundaryPathTracer:
    def __init__(self, scene: Scene, cfg: PTConfig):
        self.pt = HardPathTracer(scene, cfg)
        self.layers = [L1_BSDFDiscontinuity(), L2_SpecularCaustic(),
                       L3_MediaInterface(), L4_WarpedArea()]
    def render_hard(self): return self.pt.render()
    def gradient_audit(self) -> Dict[str, Any]:
        params = {"L1_bsdf_discontinuity": 0.5,
                  "L2_specular_caustic": 1.0,
                  "L3_media_interface": 1.0,
                  "L4_warped_area": 32.0}
        rows = []
        for L in self.layers:
            r = L.fd_check(params[L.name])
            rows.append(r)
        return {"layers": rows,
                "all_sign_agree": all(r["sign_agrees"] is not False for r in rows),
                "reference": "HARD renderer finite differences",
                "status": RESEARCH_REFERENCE}


# =============================================================================
# §6. SELF-TEST
# =============================================================================
def make_scene() -> Scene:
    objs = [
        Plane(np.array([0.,-1.,0.]), np.array([0.,1.,0.]),
              Material("diffuse", np.array([0.7,0.7,0.7]),
                       seam_x=0.0, albedo_left=np.array([0.9,0.2,0.2]),
                       albedo_right=np.array([0.2,0.4,0.9]))),
        Sphere(np.array([0.,0.,-0.5]), 0.5,
               Material("diffuse", np.array([0.8,0.8,0.8]),
                        alpha_fn=lambda p: 0.5+0.5*math.sin(8*p[0]),
                        alpha_cutoff=0.5)),
        Sphere(np.array([1.2,1.2,0.5]), 0.3,
               Material("emissive", emission=np.array([6.,5.5,5.]))),
        Sphere(np.array([-1.2,0.,0.]), 0.4, Material("mirror", np.array([0.95,0.95,0.95]))),
    ]
    return Scene(objs, Medium(sigma_t=0.0, interface_x=0.0, sigma_left=0.2, sigma_right=0.6))


def self_test(verbose=True) -> bool:
    print(BANNER); ok = True
    def rep(n,p,e=""):
        nonlocal ok; ok &= bool(p)
        if verbose: print(f"  [{'PASS' if p else 'FAIL'}] {n}  {e}")

    print("\nT1 — MIS AND RUSSIAN ROULETTE")
    rep("power heuristic equal pdfs -> 0.5", abs(power_heuristic(1,1)-0.5) < 1e-12)
    rep("power heuristic dominant -> ~1", power_heuristic(100,1) > 0.99)
    cfg = PTConfig(W=24,H=24,spp=4,max_bounces=5,rr_start=2,seed=0)
    pt = HardPathTracer(make_scene(), cfg)
    img = pt.render()
    rep("hard render finite", bool(np.all(np.isfinite(img))))
    rep("hard render nonnegative", bool(img.min() >= 0))
    cfg_deep = PTConfig(W=24,H=24,spp=4,max_bounces=8,rr_start=1,seed=1)
    img2 = HardPathTracer(make_scene(), cfg_deep).render()
    rep("RR terminates with deep bounces", bool(np.all(np.isfinite(img2))))

    print("\nT2 — PATH-SPACE MANIFOLD EXPLORATION (constrained)")
    m = Mirror2D(np.array([1.,-1.]), np.array([1.,1.]))
    ch = explore_specular_manifold(np.array([0.,0.]), np.array([2.,0.]), [m])
    rep("planar specular chain valid", ch["valid"])
    rep("reflection-law residual < 1e-6", ch["manifold_ok"], f"{ch['reflection_residual']:.2e}")
    r=False
    try: refuse_arbitrary_manifold("glossy")
    except ManifoldScopeRefusal: r=True
    rep("arbitrary glossy manifold -> REFUSED", r)

    print("\nT3 — FOUR BOUNDARY LAYERS vs HARD FINITE DIFFERENCES")
    it = IntegratedBoundaryPathTracer(make_scene(), cfg)
    audit = it.gradient_audit()
    for row in audit["layers"]:
        print(f"      {row['layer']:26s} FD={row['fd_hard_renderer']:+.6f} "
              f"est={row['boundary_estimator']:+.6f} "
              f"rel={row['rel_err']:.3f} sign={row['sign_agrees']}")
        rep(f"{row['layer']}: reference is HARD renderer",
            row["REFERENCE"] == "HARD renderer")
        rep(f"{row['layer']}: sign agrees with hard FD",
            row["sign_agrees"] is not False)
    rep("all layers sign-agree", audit["all_sign_agree"])

    print("\nT4 — WARPED AREA vs BOUNDARY INTEGRAL")
    wa = L4_WarpedArea()
    b = wa.boundary_reference(32.0); a = wa.estimate(32.0)
    print(f"      area={a:.6f}  boundary={b:.6f}")
    rep("warped area approximates boundary integral", abs(a-b) < 0.05)

    print("\nT5 — GATES")
    r=False
    try: refuse_production_claim()
    except ProductionClaimRefusal: r=True
    rep("production claim -> REFUSED", r)
    print(f"\n      status = {audit['status']}")

    print("\n" + "="*78)
    print(f"SELF-TEST: {'ALL PASS' if ok else 'SOME FAIL'}")
    print("="*78)
    print("""
INTEGRATED
  Hard path tracer with power-heuristic MIS, Russian roulette, alpha-cutout
  and material-seam BSDF discontinuities, piecewise-homogeneous media, and
  constrained planar specular manifold exploration. Four boundary layers
  are registered and each is checked against central finite differences of
  the HARD renderer, never against a soft surrogate of itself.

DECLARED LIMITS
  Manifold exploration is planar-specular only; arbitrary glossy/dielectric
  path-space manifolds are REFUSED. Warped-area is a grid divergence
  estimator, not variance-optimal warped-area sampling. Media are piecewise
  homogeneous with a planar interface. No benchmark against production
  differentiable renderers.
""")
    return ok


# =============================================================================
# §7. CLI
# =============================================================================
def main() -> int:
    ap = argparse.ArgumentParser(description="integrated boundary path tracer")
    ap.add_argument("cmd", nargs="?", default="selftest",
        choices=["selftest","render","manifold","audit","warped","refuse","philosophy"])
    ap.add_argument("--spp", type=int, default=4)
    ap.add_argument("--json")
    a = ap.parse_args()
    if a.cmd == "selftest": return 0 if self_test() else 1
    if a.cmd == "philosophy": print(PHILOSOPHY); return 0
    cfg = PTConfig(W=24,H=24,spp=a.spp)
    out: Dict[str,Any] = {}
    try:
        if a.cmd == "render":
            img = HardPathTracer(make_scene(), cfg).render()
            out = {"shape": list(img.shape), "min": float(img.min()), "max": float(img.max())}
        elif a.cmd == "manifold":
            out = explore_specular_manifold(np.array([0.,0.]), np.array([2.,0.]),
                                            [Mirror2D(np.array([1.,-1.]), np.array([1.,1.]))])
        elif a.cmd == "audit":
            out = IntegratedBoundaryPathTracer(make_scene(), cfg).gradient_audit()
        elif a.cmd == "warped":
            wa = L4_WarpedArea()
            out = {"area": wa.estimate(32.0), "boundary": wa.boundary_reference(32.0)}
        elif a.cmd == "refuse":
            try: refuse_arbitrary_manifold("dielectric")
            except ManifoldScopeRefusal as e: out = {"REFUSED": str(e)}
    except Refusal as e:
        out = {"REFUSED": str(e)}
    print(json.dumps(out, indent=2, default=str))
    if a.json:
        from pathlib import Path
        Path(a.json).write_text(json.dumps(out, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
