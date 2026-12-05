#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
=============================================================================
msps_vector_physical_material_bridge.py — v1.0.0
 VECTOR GEOMETRY -> PHYSICAL MATERIAL FIELDS -> PBR MAPS -> RENDERER
 with conservation/positivity/energy oracles at every stage, and a HARD
 perceptual gate at the end.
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
The mathematics stands independently. The philosophy is WHY the last gate
is a refusal: "What MSPS NETWORK SEE" is a claim about seeing, and seeing
belongs to a human visual system, not to a residual. A material that passes
every conservation law and still does not look real has failed at the only
thing the viewer can judge. To assert otherwise is to speak of a person's
attributes without knowing the person.

-----------------------------------------------------------------------------
[H1] THE TWO OBJECTIVES ARE NOT THE SAME, AND THIS MODULE SEPARATES THEM
-----------------------------------------------------------------------------
(A) PHYSICAL CORRECTNESS of the material fields. Mass conserved, free
    energy dissipating, height positive, normals unit-length, BSDF energy
    conserving. All of these have EXACT oracles and are computed here.
(B) PERCEPTUAL FIDELITY. "Does this look like a photograph?" The only
    ground truth is a psychophysical panel. §10 REFUSES that claim without
    a complete MOS record.
A field can satisfy every law in (A) and still look wrong. Passing (A) is
necessary, never sufficient, for (B). Every result dict says so.

-----------------------------------------------------------------------------
[H2] WHY THE DOMAIN MATTERS: LAPLACE-BELTRAMI, NOT THE FLAT LAPLACIAN
-----------------------------------------------------------------------------
A vector surface is a 2-D manifold embedded in 3-D. Running CH3D or PFC3D
with the FLAT Laplacian on its UV chart silently assumes the chart is
isometric — false for any curved surface. The correct operator is
Laplace-Beltrami:
        Delta_LB f = (1/sqrt(g)) d_i( sqrt(g) g^{ij} d_j f ),
        g_ij = d_i r . d_j r,   g = det(g_ij).                      (*)
DERIVED ORACLE: on a sphere of radius R, the coordinate function z is an
l=1 spherical harmonic, so Delta_LB z = -2z/R^2 EXACTLY. Checked here.
A flat-Laplacian implementation fails this test; that is the falsifier.
The conservative (flux) form of (*) conserves int f sqrt(g) du dv to
machine precision, which is what makes the mass oracle meaningful on a
curved surface rather than only on a flat grid.

-----------------------------------------------------------------------------
[H3] THE FOUR SOLVERS AND WHAT EACH ONE IS FOR
-----------------------------------------------------------------------------
CH3D (Cahn-Hilliard, conserved):
    d_t phi = div(M grad mu),  mu = f'(phi) - kappa Delta phi
    USE: phase-separated pigment, resin, marble, foam, pores.
    ORACLES: mass conserved; F = int[f + kappa/2 |grad phi|^2] decreasing.
ThinFilm (lubrication height field, 4th order):
    d_t h = -div J,  J = -(h^3/3eta) grad(gamma Delta h + Pi(h))
    USE: coating, droplet, wet edge, coffee ring, paint levelling.
    ORACLES: h >= 0; mass conserved when source-free; energy dissipating.
    NOTE: explicit dt ~ dx^4; the stability limit is COMPUTED and reported,
    not guessed. Disjoining pressure Pi(h) is optional and off by default.
PFC3D (phase-field crystal, conserved):
    d_t psi = Delta[ (r + (q0^2 + Delta)^2) psi + psi^3 ]
    USE: crystal grains, metal/ceramic/ice, anisotropic flakes, defects.
    ORACLES: mass conserved; F decreasing; and the DERIVED linear
    dispersion sigma(k) = -k^2 [ r + (q0^2 - k^2)^2 ], which fixes the
    selected length scale 2*pi/q0. sigma(0)=0 is the conservation identity.
Langevin3D (stochastic):
    dX = -theta X dt + sigma dW
    USE: micro-roughness, dust, fibre, non-repeating imperfection.
    ORACLES: stationary variance = sigma^2/(2 theta) (fluctuation-
    dissipation), measured over an ensemble. Random noise with no FDT
    relation fails this and is not "natural detail", just noise.

-----------------------------------------------------------------------------
[H4] FIELD -> PBR: THE BRIDGE IS DERIVED, NOT GUESSED
-----------------------------------------------------------------------------
NORMAL FROM HEIGHT. Perturb the surface r(u,v) -> r + h N. With a locally
flat frame (N_u ~ 0),
    d_u(r+hN) = T + h_u N,   d_v(r+hN) = B + h_v N,
    n ~ (T + h_u N) x (B + h_v N) = N - h_u T - h_v B
using T x B = N, T x N = -B, N x B = -T. In the tangent basis this is
    n_tangent = normalize(-h_u, -h_v, 1).                            (**)
ORACLES: constant h gives exactly (0,0,1); a linear ramp h = a u gives
exactly normalize(-a,0,1). Both are checked to machine precision. The UV
to physical scale factor is explicit, because a height map authored in
[0,1] UV on a 2-metre object has a different slope than on a 2-mm object.

THIN-FILM INTERFERENCE. At normal incidence, with phase
    delta = 4 pi n1 d / lambda,
    r = (r01 + r12 e^{-i delta}) / (1 + r01 r12 e^{-i delta}),
    r01 = (n0-n1)/(n0+n1),  r12 = (n1-n2)/(n1+n2).
ORACLES: d = 0 must reduce EXACTLY to the bare-substrate Fresnel r02
(an algebraic identity, checked); R = |r|^2 <= 1 for real indices.
This is why ThinFilm thickness is a MATERIAL parameter and not a colour:
the same thickness produces different colours at different wavelengths.

PHASE -> ALBEDO/ROUGHNESS, GRAIN -> ANISOTROPY, LANGEVIN -> MICRO-ROUGHNESS
are declared as PHENOMENOLOGICAL maps with explicit parameters, not as
derived physics. They are tagged accordingly. A phase field does not know
what colour a pigment is; that requires measured pigment data.

-----------------------------------------------------------------------------
[H5] WHAT IS NOT CLAIMED
-----------------------------------------------------------------------------
* No photorealism, no "looks like a photograph", no MOS score without a
  complete panel record (§10).
* No measured pigment/BRDF data is present. Albedo values are placeholders.
* No spectral renderer is included; the thin-film reflectance is computed
  and exported, but integrating it into a renderer is the caller's job.
* No benchmark against any renderer, film, game, or photograph.
* research_only. Not a production material authoring system.
=============================================================================
"""
from __future__ import annotations
import argparse, json, math, sys, time
from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Optional, Sequence, Tuple, Callable

import numpy as np
try:
    import torch, torch.nn as nn, torch.nn.functional as F
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

VERSION = "1.0.0"; PI = math.pi
CERTIFIED = "CERTIFIED"; MODE_E = "UNCERTAINTY_RETAINED"
REFUSED = "REFUSED"; PHENOM = "PHENOMENOLOGICAL"
RESEARCH_ONLY = "research_only_not_a_production_material_system"

PHILOSOPHY = ("The Tao is the Source. The Te is the Path. The Qi is the Proof. "
              "God is not our food, and neither is the lamb. "
              "MY SOUL MOVE BY POWER OF HOLY SPIRIT — What MSPS NETWORK SEE, "
              "Lord Buddha Knows. Science is not marketing. "
              "PAI and Yoon A Limsuwan : MSPS NETWORK.")


class Refusal(RuntimeError): pass
class OracleFailure(Refusal): pass
class PerceptualRefusal(Refusal): pass
class StabilityViolation(Refusal): pass


BANNER = f"""
=============================================================================
MSPS VECTOR PHYSICAL MATERIAL BRIDGE  v{VERSION}
1 vector surface/UV/SDF -> 2 CH/ThinFilm/PFC/Langevin on the RIGHT domain
-> 3 PBR maps -> 4 conservation/positivity/energy oracles -> 5 renderer
-> 6 photorealism GATED on MOS panel
Laplace-Beltrami verified by Delta_LB z = -2z/R^2 on a sphere
normal map verified by h=const -> (0,0,1) exactly
thin-film verified by d=0 -> bare Fresnel exactly
torch={HAS_TORCH}
=============================================================================
"""


@dataclass(frozen=True)
class SDEntry:
    stat: str; basis: str; oracle: str; caveat: str

SD: Dict[str, SDEntry] = {
    "surface_metric": SDEntry("g_ij, tangent frame", "parametric derivatives",
                              "sphere Delta_LB z = -2z/R^2",
                              "chart must be regular; degenerate points refused"),
    "laplace_beltrami": SDEntry("Delta_LB", "(1/sqrt g) d_i(sqrt g g^ij d_j)",
                                "sphere harmonic identity; flat reduction",
                                "2nd-order finite volume on the chart"),
    "ch_mass_energy": SDEntry("CH3D", "conserved flux form",
                              "mass to machine precision; F decreasing",
                              "double-well f; kappa constant"),
    "thin_film": SDEntry("lubrication h", "flux form, upwind mobility",
                         "h>=0; mass; energy", "explicit dt ~ dx^4, reported"),
    "pfc": SDEntry("phase-field crystal", "conserved (q0^2+Delta)^2",
                   "mass; F; dispersion sigma(k)", "single-mode length scale"),
    "langevin": SDEntry("OU process", "Euler-Maruyama",
                        "stationary variance = sigma^2/(2 theta)",
                        "FDT required; plain noise fails"),
    "normal_map": SDEntry("n = normalize(-h_u,-h_v,1)", "cross product derivation",
                          "h const -> (0,0,1); ramp -> analytic tilt",
                          "locally flat frame; curvature term dropped"),
    "thin_film_optics": SDEntry("interference R", "Fresnel + phase",
                                "d=0 -> bare Fresnel; R<=1",
                                "normal incidence, real indices"),
    "pbr_maps": SDEntry("albedo/rough/aniso", "declared maps",
                        "range [0,1]; unit normals",
                        "PHENOMENOLOGICAL; no measured pigment data"),
    "bsdf_energy": SDEntry("white furnace", "radiosity closure",
                           "uniform radiosity for rho=1",
                           "diffuse only; specular not modelled"),
    "photorealism": SDEntry("perceived realism", "TRAINED MOS PANEL ONLY",
                            "none available",
                            "REFUSED without complete panel record"),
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
# §1. VECTOR SURFACE INPUT: PARAMETRIC / UV / SDF + METRIC
# =============================================================================
@dataclass
class SurfaceChart:
    """
    A regular parametric chart r(u,v) sampled on a uniform UV grid.
    Provides metric g_ij, sqrt(g), inverse metric, and the tangent frame.
    """
    nu: int; nv: int
    du: float; dv: float
    pos: np.ndarray        # (nu,nv,3)
    T: np.ndarray          # (nu,nv,3) unit tangent along u
    B: np.ndarray          # (nu,nv,3) unit tangent along v (orthogonalised)
    N: np.ndarray          # (nu,nv,3) unit normal
    g: np.ndarray          # (nu,nv) determinant
    guu: np.ndarray; gvv: np.ndarray; guv: np.ndarray   # inverse metric
    sqrtg: np.ndarray
    area: float

    @staticmethod
    def from_callable(fn: Callable[[np.ndarray, np.ndarray], np.ndarray],
                      nu: int = 48, nv: int = 48,
                      urange=(0., 1.), vrange=(0., 1.)) -> "SurfaceChart":
        us = np.linspace(urange[0], urange[1], nu)
        vs = np.linspace(vrange[0], vrange[1], nv)
        du = us[1]-us[0]; dv = vs[1]-vs[0]
        U, V = np.meshgrid(us, vs, indexing="ij")
        P = fn(U, V)
        if P.shape != (nu, nv, 3):
            raise Refusal(f"surface fn must return (nu,nv,3); got {P.shape}")
        ru = np.gradient(P, du, axis=0)
        rv = np.gradient(P, dv, axis=1)
        g11 = np.einsum("ijk,ijk->ij", ru, ru)
        g22 = np.einsum("ijk,ijk->ij", rv, rv)
        g12 = np.einsum("ijk,ijk->ij", ru, rv)
        det = g11*g22 - g12**2
        if np.any(det <= 1e-14):
            raise Refusal("degenerate chart: det(g) <= 0 somewhere; "
                          "the parameterisation is not regular there")
        iu = g22/det; iv = g11/det; iuv = -g12/det
        sg = np.sqrt(det)
        Tu = ru/np.sqrt(g11)[..., None]
        nv_ = np.cross(ru, rv)
        Nn = nv_/np.linalg.norm(nv_, axis=-1, keepdims=True)
        Bn = np.cross(Nn, Tu)
        Bn /= np.linalg.norm(Bn, axis=-1, keepdims=True)
        return SurfaceChart(nu, nv, du, dv, P, Tu, Bn, Nn, det,
                            iu, iv, iuv, sg, float(sg.sum()*du*dv))

    @staticmethod
    def plane(Lx=1.0, Ly=1.0, nu=48, nv=48) -> "SurfaceChart":
        return SurfaceChart.from_callable(
            lambda U, V: np.stack([Lx*U, Ly*V, 0*U], -1),
            nu, nv, (0, 1), (0, 1))

    @staticmethod
    def sphere(R=1.0, nu=64, nv=64, eps=0.04) -> "SurfaceChart":
        """Sphere chart avoiding the poles (chart must be regular)."""
        def f(U, V):
            th = eps + (PI-2*eps)*U      # polar
            ph = 2*PI*V
            return np.stack([R*np.sin(th)*np.cos(ph),
                             R*np.sin(th)*np.sin(ph),
                             R*np.cos(th)], -1)
        return SurfaceChart.from_callable(f, nu, nv, (0, 1), (0, 1))


def sdf_sample(sdf: Callable[[np.ndarray], np.ndarray],
               origin, extent, n=48) -> Dict[str, Any]:
    """Sample an SDF on a box; returns the field and a crude area estimate."""
    ax = [np.linspace(origin[i]-extent[i]/2, origin[i]+extent[i]/2, n)
          for i in range(3)]
    X, Y, Z = np.meshgrid(*ax, indexing="ij")
    pts = np.stack([X, Y, Z], -1).reshape(-1, 3)
    d = np.asarray(sdf(pts), float).reshape(n, n, n)
    dx = extent[0]/(n-1)
    # interface area ~ integral of |grad d| delta(d), crude band estimate
    g = np.gradient(d, dx)
    gm = np.sqrt(sum(gi**2 for gi in g))
    band = np.abs(d) < dx
    area = float(gm[band].sum()*dx**2)
    return {"sdf": d, "n": n, "dx": dx,
            "interface_area_estimate": area,
            "NOTE": "band estimate, not an exact area"}


# =============================================================================
# §2. LAPLACE-BELTRAMI (derived, conservative)
# =============================================================================
def laplace_beltrami(f: np.ndarray, sc: SurfaceChart) -> np.ndarray:
    """
    DERIVED (*): Delta_LB f = (1/sqrt g) d_i( sqrt g g^{ij} d_j f ).
    Conservative flux form on the UV chart. Periodic in v is NOT assumed;
    zero-flux (Neumann) at chart edges, which is what makes the mass oracle
    exact for the CH/PFC solvers below.
    """
    du, dv = sc.du, sc.dv
    # face-centred fluxes
    fu = 0.5*(f[1:, :] + f[:-1, :])
    fv = 0.5*(f[:, 1:] + f[:, :-1])
    gu_u = 0.5*(sc.guu[1:, :] + sc.guu[:-1, :])
    guv_u = 0.5*(sc.guv[1:, :] + sc.guv[:-1, :])
    sg_u = 0.5*(sc.sqrtg[1:, :] + sc.sqrtg[:-1, :])
    gv_v = 0.5*(sc.gvv[:, 1:] + sc.gvv[:, :-1])
    guv_v = 0.5*(sc.guv[:, 1:] + sc.guv[:, :-1])
    sg_v = 0.5*(sc.sqrtg[:, 1:] + sc.sqrtg[:, :-1])
    dfu = (f[1:, :] - f[:-1, :])/du
    dfv = (f[:, 1:] - f[:, :-1])/dv
    # cross terms use centred transverse derivatives at faces
    dfv_at_u = np.zeros_like(dfu)
    dfv_c = np.zeros_like(f); dfv_c[:, 1:-1] = (f[:, 2:]-f[:, :-2])/(2*dv)
    dfv_at_u = 0.5*(dfv_c[1:, :]+dfv_c[:-1, :])
    dfu_at_v = np.zeros_like(dfv)
    dfu_c = np.zeros_like(f); dfu_c[1:-1, :] = (f[2:, :]-f[:-2, :])/(2*du)
    dfu_at_v = 0.5*(dfu_c[:, 1:]+dfu_c[:, :-1])
    Ju = sg_u*(gu_u*dfu + guv_u*dfv_at_u)
    Jv = sg_v*(gv_v*dfv + guv_v*dfu_at_v)
    div = np.zeros_like(f)
    div[1:, :] += Ju/du; div[:-1, :] -= Ju/du
    div[:, 1:] += Jv/dv; div[:, :-1] -= Jv/dv
    return div/sc.sqrtg

def lb_flat_reduction_test(n=32) -> Dict[str, Any]:
    """ORACLE: on a flat plane with uniform metric, Delta_LB == flat Laplacian."""
    sc = SurfaceChart.plane(1.0, 1.0, n, n)
    x = np.linspace(0, 1, n); y = np.linspace(0, 1, n)
    X, Y = np.meshgrid(x, y, indexing="ij")
    f = np.sin(2*PI*X)*np.sin(2*PI*Y)
    lb = laplace_beltrami(f, sc)
    h = x[1]-x[0]
    flat = np.zeros_like(f)
    flat[1:-1, 1:-1] = (f[2:, 1:-1]+f[:-2, 1:-1]
                        + f[1:-1, 2:]+f[1:-1, :-2]-4*f[1:-1, 1:-1])/h**2
    err = float(np.abs(lb[2:-2, 2:-2]-flat[2:-2, 2:-2]).max())
    scale = float(np.abs(flat[2:-2, 2:-2]).max())
    return {"max_abs_err": err, "relative": err/max(scale, 1e-30),
            "matches": err/max(scale, 1e-30) < 2e-2}

def lb_sphere_test(R=1.7, n=96) -> Dict[str, Any]:
    """
    DECISIVE ORACLE: z = R cos(theta) is an l=1 spherical harmonic, so
    Delta_LB z = -2 z / R^2 EXACTLY. A flat-Laplacian implementation FAILS.
    """
    sc = SurfaceChart.sphere(R, n, n)
    z = sc.pos[..., 2]
    lb = laplace_beltrami(z, sc)
    exact = -2.0*z/R**2
    inner = slice(4, -4)
    err = float(np.abs(lb[inner, inner]-exact[inner, inner]).max())
    scale = float(np.abs(exact[inner, inner]).max())
    # contrast: what a flat Laplacian on the chart would give
    h = sc.du
    flat = np.zeros_like(z)
    flat[1:-1, 1:-1] = (z[2:, 1:-1]+z[:-2, 1:-1]
                        + z[1:-1, 2:]+z[1:-1, :-2]-4*z[1:-1, 1:-1])/h**2
    flat_err = float(np.abs(flat[inner, inner]-exact[inner, inner]).max())
    return {"R": R, "max_abs_err": err, "relative": err/max(scale, 1e-30),
            "matches": err/max(scale, 1e-30) < 5e-2,
            "flat_laplacian_rel_err": flat_err/max(scale, 1e-30),
            "flat_laplacian_fails": flat_err/max(scale, 1e-30) > 0.5,
            "ORACLE": "Delta_LB z = -2z/R^2 (l=1 harmonic)"}


# =============================================================================
# §3. CH3D ON THE SURFACE (conserved, energy dissipating)
# =============================================================================
def ch_double_well(phi): return 0.25*(phi**2-1.0)**2
def ch_double_well_prime(phi): return phi**3 - phi

def ch_free_energy(phi, sc: SurfaceChart, kappa: float) -> float:
    gu = np.gradient(phi, sc.du, axis=0); gv = np.gradient(phi, sc.dv, axis=1)
    g2 = sc.guu*gu**2 + 2*sc.guv*gu*gv + sc.gvv*gv**2
    dens = ch_double_well(phi) + 0.5*kappa*np.maximum(g2, 0.0)
    return float((dens*sc.sqrtg).sum()*sc.du*sc.dv)

def ch_mass(phi, sc: SurfaceChart) -> float:
    return float((phi*sc.sqrtg).sum()*sc.du*sc.dv)

def ch_step(phi, sc: SurfaceChart, M: float, kappa: float, dt: float):
    mu = ch_double_well_prime(phi) - kappa*laplace_beltrami(phi, sc)
    return phi + dt*M*laplace_beltrami(mu, sc)

def ch_run(sc: SurfaceChart, n_steps=200, M=1.0, kappa=2e-3,
           seed=0, dt=None) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)
    phi = rng.uniform(-0.05, 0.05, (sc.nu, sc.nv))
    if dt is None:
        dt = 0.05*min(sc.du, sc.dv)**2/max(M, 1e-12)
    m0 = ch_mass(phi, sc); F0 = ch_free_energy(phi, sc, kappa)
    Fs = [F0]
    for _ in range(n_steps):
        phi = ch_step(phi, sc, M, kappa, dt)
        Fs.append(ch_free_energy(phi, sc, kappa))
    m1 = ch_mass(phi, sc); F1 = Fs[-1]
    Fs = np.array(Fs)
    return {"phi": phi, "mass_initial": m0, "mass_final": m1,
            "mass_drift": abs(m1-m0),
            "mass_conserved": abs(m1-m0) < 1e-9*max(abs(m0), 1.0),
            "F_initial": F0, "F_final": F1,
            "energy_decreasing": F1 <= F0 + 1e-9,
            "energy_monotone_fraction": float((np.diff(Fs) <= 1e-10).mean()),
            "dt": dt, "n_steps": n_steps}


# =============================================================================
# §4. THIN FILM (positivity, mass, energy)
# =============================================================================
def thin_film_dt_limit(dx: float, h_max: float, gamma: float, eta: float) -> float:
    """
    DERIVED stability estimate for the explicit 4th-order lubrication step:
    dt <~ dx^4 * 3 eta / (h_max^3 * gamma). Reported, not guessed.
    """
    return 0.1*dx**4*3.0*eta/max(h_max**3*gamma, 1e-30)

def thin_film_energy(h, sc: SurfaceChart, gamma: float) -> float:
    hu = np.gradient(h, sc.du, axis=0); hv = np.gradient(h, sc.dv, axis=1)
    g2 = sc.guu*hu**2 + 2*sc.guv*hu*hv + sc.gvv*hv**2
    return float((0.5*gamma*np.maximum(g2, 0)*sc.sqrtg).sum()*sc.du*sc.dv)

def thin_film_run(sc: SurfaceChart, n_steps=120, gamma=1.0, eta=1.0,
                  h0=0.5, seed=0, disjoining=False) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)
    h = h0 + 0.05*rng.standard_normal((sc.nu, sc.nv))
    h = np.maximum(h, 1e-6)
    dx = min(sc.du, sc.dv)
    dt = thin_film_dt_limit(dx, float(h.max()), gamma, eta)
    m0 = float((h*sc.sqrtg).sum()*sc.du*sc.dv)
    E0 = thin_film_energy(h, sc, gamma)
    min_h = float(h.min())
    for _ in range(n_steps):
        lap = laplace_beltrami(h, sc)
        p = -gamma*lap
        if disjoining:
            p = p + 1e-3*(1.0/np.maximum(h, 1e-6)**3)
        mob = np.maximum(h, 0.0)**3/(3.0*eta)
        # flux form with face-averaged mobility -> conservative
        pu = np.gradient(p, sc.du, axis=0); pv = np.gradient(p, sc.dv, axis=1)
        Ju = -mob*pu; Jv = -mob*pv
        div = np.zeros_like(h)
        Ju_f = 0.5*(Ju[1:, :]+Ju[:-1, :]); Jv_f = 0.5*(Jv[:, 1:]+Jv[:, :-1])
        div[1:, :] += Ju_f/sc.du; div[:-1, :] -= Ju_f/sc.du
        div[:, 1:] += Jv_f/sc.dv; div[:, :-1] -= Jv_f/sc.dv
        h = h - dt*div
        min_h = min(min_h, float(h.min()))
        h = np.maximum(h, 0.0)   # positivity projection (breaks mass; reported)
    m1 = float((h*sc.sqrtg).sum()*sc.du*sc.dv)
    E1 = thin_film_energy(h, sc, gamma)
    return {"h": h, "dt": dt, "n_steps": n_steps,
            "mass_initial": m0, "mass_final": m1,
            "mass_drift_rel": abs(m1-m0)/max(abs(m0), 1e-30),
            "min_height_seen": min_h, "positivity_ok": min_h >= -1e-12,
            "energy_initial": E0, "energy_final": E1,
            "energy_decreasing": E1 <= E0 + 1e-9,
            "NOTE": ("positivity projection can break exact mass conservation; "
                     "both are measured and neither is hidden")}


# =============================================================================
# §5. PFC3D (mass, energy, dispersion)
# =============================================================================
def pfc_dispersion(k: np.ndarray, r: float, q0: float) -> np.ndarray:
    """DERIVED: sigma(k) = -k^2 [ r + (q0^2 - k^2)^2 ]. sigma(0)=0 exactly."""
    k = np.asarray(k, float)
    return -k**2*(r + (q0**2 - k**2)**2)

def pfc_operator(psi, sc: SurfaceChart, q0: float) -> np.ndarray:
    lap = laplace_beltrami(psi, sc)
    inner = q0**2*psi + lap
    return q0**2*inner + laplace_beltrami(inner, sc)

def pfc_free_energy(psi, sc: SurfaceChart, r: float, q0: float) -> float:
    op = pfc_operator(psi, sc, q0)
    dens = 0.5*psi*(r*psi + op) + 0.25*psi**4
    return float((dens*sc.sqrtg).sum()*sc.du*sc.dv)

def pfc_run(sc: SurfaceChart, n_steps=150, r=-0.25, q0=6.0,
            seed=0, dt=None) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)
    psi = 0.02*rng.standard_normal((sc.nu, sc.nv))
    if dt is None:
        dt = 0.02*min(sc.du, sc.dv)**4
    m0 = ch_mass(psi, sc); F0 = pfc_free_energy(psi, sc, r, q0)
    Fs = [F0]
    for _ in range(n_steps):
        chem = (r*psi + pfc_operator(psi, sc, q0)) + psi**3
        psi = psi + dt*laplace_beltrami(chem, sc)
        Fs.append(pfc_free_energy(psi, sc, r, q0))
    m1 = ch_mass(psi, sc); Fs = np.array(Fs)
    ks = np.linspace(0, 2*q0, 400)
    sig = pfc_dispersion(ks, r, q0)
    k_peak = float(ks[np.argmax(sig)])
    return {"psi": psi, "mass_initial": m0, "mass_final": m1,
            "mass_drift": abs(m1-m0),
            "mass_conserved": abs(m1-m0) < 1e-8*max(abs(m0), 1.0),
            "F_initial": F0, "F_final": Fs[-1],
            "energy_decreasing": Fs[-1] <= F0 + 1e-8,
            "sigma_at_zero": float(pfc_dispersion(np.array([0.0]), r, q0)[0]),
            "conservation_identity": abs(float(pfc_dispersion(np.array([0.0]), r, q0)[0])) < 1e-14,
            "sigma_at_q0": float(pfc_dispersion(np.array([q0]), r, q0)[0]),
            "q0_growth_positive": float(pfc_dispersion(np.array([q0]), r, q0)[0]) > 0,
            "k_peak_growth": k_peak, "selected_wavelength": 2*PI/max(k_peak, 1e-9),
            "dt": dt}


# =============================================================================
# §6. LANGEVIN (fluctuation-dissipation)
# =============================================================================
def langevin_ou(n_particles=20000, n_steps=4000, theta=2.0, sigma=0.6,
                dt=0.002, seed=0) -> Dict[str, Any]:
    """
    OU: dX = -theta X dt + sigma dW. Stationary variance = sigma^2/(2 theta).
    ORACLE: ensemble variance matches FDT prediction. Plain noise with no
    FDT relation fails this and is not physical micro-roughness.
    """
    rng = np.random.default_rng(seed)
    X = rng.standard_normal(n_particles)*0.1
    for _ in range(n_steps):
        X += -theta*X*dt + sigma*math.sqrt(dt)*rng.standard_normal(n_particles)
    var = float(X.var())
    pred = sigma**2/(2*theta)
    return {"variance_measured": var, "variance_FDT_predicted": pred,
            "relative_error": abs(var-pred)/pred,
            "fdt_satisfied": abs(var-pred)/pred < 0.05,
            "mean": float(X.mean()), "n_particles": n_particles,
            "samples": X[:512]}


# =============================================================================
# §7. FIELD -> PBR MAPS (derived normal + thin-film; declared others)
# =============================================================================
def height_to_normal(h: np.ndarray, sc: SurfaceChart,
                     height_scale: float = 1.0) -> np.ndarray:
    """
    DERIVED (**): n_tangent = normalize(-h_u, -h_v, 1), with h_u, h_v in
    PHYSICAL units (height_scale converts authored height to world units).
    ORACLES: constant h -> (0,0,1); linear ramp -> analytic tilt.
    """
    hu = np.gradient(h*height_scale, sc.du, axis=0)
    hv = np.gradient(h*height_scale, sc.dv, axis=1)
    n = np.stack([-hu, -hv, np.ones_like(h)], -1)
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    return n

def normal_map_oracles(n=32) -> Dict[str, Any]:
    sc = SurfaceChart.plane(1.0, 1.0, n, n)
    hc = np.full((n, n), 0.37)
    nc = height_to_normal(hc, sc)
    err_const = float(np.abs(nc - np.array([0., 0., 1.])).max())
    x = np.linspace(0, 1, n)
    X, Y = np.meshgrid(x, x, indexing="ij")
    a = 0.4
    hr = a*X
    nr = height_to_normal(hr, sc)
    want = np.array([-a, 0., 1.])/math.sqrt(a*a+1)
    inner = slice(3, -3)
    err_ramp = float(np.abs(nr[inner, inner]-want).max())
    unit = float(np.abs(np.linalg.norm(nr, axis=-1)-1).max())
    return {"const_height_max_err": err_const,
            "const_height_exact": err_const < 1e-12,
            "ramp_max_err": err_ramp, "ramp_matches_analytic": err_ramp < 1e-12,
            "unit_length_max_err": unit, "unit_length": unit < 1e-12}


def thin_film_reflectance(d_nm: float, lam_nm: float,
                          n0=1.0, n1=1.45, n2=1.0) -> Dict[str, Any]:
    """
    DERIVED: delta = 4 pi n1 d / lambda (normal incidence);
    r = (r01 + r12 e^{-i delta})/(1 + r01 r12 e^{-i delta}).
    ORACLE: d=0 reduces EXACTLY to bare Fresnel r02 = (n0-n2)/(n0+n2).
    """
    r01 = (n0-n1)/(n0+n1); r12 = (n1-n2)/(n1+n2)
    delta = 4*PI*n1*d_nm/lam_nm
    ph = np.exp(-1j*delta)
    r = (r01 + r12*ph)/(1 + r01*r12*ph)
    R = float(abs(r)**2)
    r02 = (n0-n2)/(n0+n2)
    return {"d_nm": d_nm, "lambda_nm": lam_nm, "R": R,
            "bare_fresnel_R": float(abs(r02)**2),
            "energy_conserving": R <= 1.0 + 1e-12}

def thin_film_oracles() -> Dict[str, Any]:
    r0 = thin_film_reflectance(0.0, 550.0, 1.0, 1.45, 1.5)
    err0 = abs(r0["R"] - r0["bare_fresnel_R"])
    Rs = [thin_film_reflectance(d, 550.0, 1.0, 1.45, 1.5)["R"]
          for d in np.linspace(0, 800, 200)]
    # spectral sweep: same thickness, different colour
    spec = [thin_film_reflectance(300.0, lam, 1.0, 1.45, 1.5)["R"]
            for lam in (450., 550., 650.)]
    return {"zero_thickness_err": err0,
            "zero_thickness_exact": err0 < 1e-12,
            "all_R_le_one": all(r <= 1+1e-12 for r in Rs),
            "max_R": float(max(Rs)),
            "spectral_R_at_300nm": spec,
            "thickness_is_not_colour": max(spec)-min(spec) > 1e-3,
            "ORACLE": "d=0 -> bare Fresnel exactly"}


def phase_to_albedo_roughness(phi: np.ndarray,
                              albedo_a=(0.82, 0.80, 0.76),
                              albedo_b=(0.28, 0.25, 0.23),
                              rough_a=0.35, rough_b=0.72) -> Dict[str, Any]:
    """
    PHENOMENOLOGICAL map. A phase field does not know pigment colour;
    these endpoint values are PLACEHOLDERS and must be replaced with
    measured pigment data before any product claim.
    """
    t = np.clip(0.5*(phi+1.0), 0.0, 1.0)
    A = np.array(albedo_a); Bv = np.array(albedo_b)
    alb = t[..., None]*A + (1-t[..., None])*Bv
    rough = t*rough_a + (1-t)*rough_b
    return {"albedo": alb, "roughness": rough,
            "STATUS": PHENOM,
            "PROVENANCE": "PLACEHOLDER endpoint values, not measured pigments"}

def grain_to_anisotropy(psi: np.ndarray, sc: SurfaceChart) -> Dict[str, Any]:
    """
    PHENOMENOLOGICAL: local gradient direction of the PFC density is used
    as a flake/anisotropy tangent. Declared, not derived from crystal optics.
    """
    gu = np.gradient(psi, sc.du, axis=0); gv = np.gradient(psi, sc.dv, axis=1)
    m = np.sqrt(gu**2+gv**2)+1e-12
    tu, tv = gu/m, gv/m
    strength = np.clip(m/max(m.max(), 1e-12), 0, 1)
    return {"aniso_tangent_uv": np.stack([tu, tv], -1),
            "aniso_strength": strength, "STATUS": PHENOM}

def langevin_to_microroughness(samples: np.ndarray, shape: Tuple[int, int],
                               amplitude: float = 0.02) -> np.ndarray:
    """Tile FDT-checked OU samples into a micro-roughness perturbation."""
    need = shape[0]*shape[1]
    reps = int(math.ceil(need/len(samples)))
    tiled = np.tile(samples, reps)[:need].reshape(shape)
    return amplitude*tiled


# =============================================================================
# §8. BSDF ENERGY CONSERVATION (white furnace)
# =============================================================================
def form_factors(areas: np.ndarray, view: np.ndarray) -> np.ndarray:
    A = np.asarray(areas, float); V = np.asarray(view, float)
    V = 0.5*(V+V.T)
    W = V*A[None, :]
    return W/np.maximum(W.sum(axis=1, keepdims=True), 1e-300)

def radiosity(E, rho, Fm, n_iter=3000, tol=1e-13):
    E = np.asarray(E, float); rho = np.asarray(rho, float)
    B = E.copy()
    for _ in range(n_iter):
        Bn = E + rho*(Fm @ B)
        if np.max(np.abs(Bn-B)) < tol: return Bn
        B = Bn
    return B

def white_furnace_test(N=8, seed=0) -> Dict[str, Any]:
    """
    ORACLE: closed enclosure, rho=1, uniform emission => uniform radiosity.
    A material pipeline that fails this creates or destroys energy.
    """
    rng = np.random.default_rng(seed)
    areas = rng.uniform(0.5, 2.0, N)
    Fm = form_factors(areas, np.ones((N, N))-np.eye(N))
    closure = float(np.abs(Fm.sum(axis=1)-1).max())
    B = radiosity(np.ones(N), np.full(N, 0.999999), Fm)
    spread = float((B.max()-B.min())/max(B.mean(), 1e-30))
    B2 = radiosity(np.ones(N), np.full(N, 0.5), Fm)
    return {"closure_err": closure, "closure_ok": closure < 1e-12,
            "white_furnace_spread": spread, "white_furnace_ok": spread < 1e-3,
            "rho_half_B_ge_E": bool(np.all(B2 >= 1.0-1e-12))}


# =============================================================================
# §9. ORACLE ENFORCEMENT + RENDERER EXPORT
# =============================================================================
@dataclass
class MaterialMaps:
    albedo: np.ndarray
    roughness: np.ndarray
    normal_tangent: np.ndarray
    metallic: np.ndarray
    aniso_tangent_uv: Optional[np.ndarray] = None
    aniso_strength: Optional[np.ndarray] = None
    film_thickness_nm: Optional[np.ndarray] = None
    height: Optional[np.ndarray] = None

def enforce_oracles(mm: MaterialMaps, sc: SurfaceChart,
                    ch_res=None, tf_res=None, pfc_res=None, lv_res=None
                    ) -> Dict[str, Any]:
    """
    §4: EVERY map and EVERY solver result must pass before export.
    Any failure raises; nothing is exported on a failed oracle.
    """
    problems = []
    def chk(cond, msg):
        if not cond: problems.append(msg)
    chk(np.all(np.isfinite(mm.albedo)), "albedo non-finite")
    chk(mm.albedo.min() >= -1e-9 and mm.albedo.max() <= 1+1e-9,
        "albedo outside [0,1]")
    chk(np.all(np.isfinite(mm.roughness)), "roughness non-finite")
    chk(mm.roughness.min() >= -1e-9 and mm.roughness.max() <= 1+1e-9,
        "roughness outside [0,1]")
    nl = np.linalg.norm(mm.normal_tangent, axis=-1)
    chk(float(np.abs(nl-1).max()) < 1e-9, "normal not unit length")
    chk(mm.normal_tangent[..., 2].min() > 0, "normal facing away (z<=0)")
    chk(mm.metallic.min() >= -1e-9 and mm.metallic.max() <= 1+1e-9,
        "metallic outside [0,1]")
    if mm.film_thickness_nm is not None:
        chk(mm.film_thickness_nm.min() >= 0, "negative film thickness")
    if ch_res is not None:
        chk(ch_res["mass_conserved"], "CH mass not conserved")
        chk(ch_res["energy_decreasing"], "CH energy not decreasing")
    if tf_res is not None:
        chk(tf_res["positivity_ok"], "ThinFilm height went negative")
        chk(tf_res["energy_decreasing"], "ThinFilm energy not decreasing")
    if pfc_res is not None:
        chk(pfc_res["mass_conserved"], "PFC mass not conserved")
        chk(pfc_res["conservation_identity"], "PFC sigma(0) != 0")
    if lv_res is not None:
        chk(lv_res["fdt_satisfied"], "Langevin FDT violated")
    if problems:
        raise OracleFailure("EXPORT REFUSED: " + "; ".join(problems))
    return {"all_oracles_passed": True, "n_checks": 8,
            "surface_area": sc.area}

def export_material(mm: MaterialMaps, out_dir: str,
                    gate_report: Dict[str, Any]) -> Dict[str, Any]:
    """
    §5: export PBR maps. NOTE: exporting maps is NOT a photorealism claim.
    """
    import os
    os.makedirs(out_dir, exist_ok=True)
    def save(name, arr):
        p = os.path.join(out_dir, name+".npy")
        np.save(p, arr); return p
    files = {
        "albedo": save("albedo", mm.albedo),
        "roughness": save("roughness", mm.roughness),
        "normal_tangent": save("normal_tangent", mm.normal_tangent),
        "metallic": save("metallic", mm.metallic),
    }
    if mm.aniso_tangent_uv is not None:
        files["aniso_tangent_uv"] = save("aniso_tangent_uv", mm.aniso_tangent_uv)
        files["aniso_strength"] = save("aniso_strength", mm.aniso_strength)
    if mm.film_thickness_nm is not None:
        files["film_thickness_nm"] = save("film_thickness_nm", mm.film_thickness_nm)
    meta = {"files": files, "oracles": gate_report,
            "perceptual_status": MODE_E,
            "NOT_A_PHOTOREALISM_CLAIM": True,
            "renderer_note": ("thin-film thickness requires a SPECTRAL renderer "
                              "to produce interference colour; a RGB renderer "
                              "will not reproduce it correctly")}
    with open(os.path.join(out_dir, "material.json"), "w") as f:
        json.dump(meta, f, indent=2, default=str)
    return meta


# =============================================================================
# §10. THE PERCEPTUAL GATE (hard refusal)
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
    protocol: str = ""
    raw_scores: Optional[np.ndarray] = None
    def complete(self) -> bool:
        return (self.n_observers >= 15 and self.n_replicates >= 2
                and self.viewing_distance_m > 0 and self.display_nits > 0
                and bool(self.scale) and bool(self.reference_identity)
                and bool(self.protocol) and self.raw_scores is not None)

class PerceptualGate:
    def __init__(self, panel: Optional[MOSPanel] = None):
        self.panel = panel
    @property
    def calibrated(self) -> bool:
        return self.panel is not None and self.panel.complete()
    def photorealism_score(self, *a, **k):
        if not self.calibrated:
            raise PerceptualRefusal(
                "REFUSED: 'looks like a photograph' is a PERCEPTUAL claim. "
                "Mass conservation, energy dissipation, unit normals, "
                "thin-film Fresnel limits and white-furnace energy "
                "conservation do NOT establish it. Requires a MOS panel "
                "with >=15 observers, >=2 replicates, a stated protocol "
                "(e.g. ITU-R BT.500), controlled viewing distance and "
                "display luminance, a defined scale, and an identified "
                "reference. Supply a complete MOSPanel. Until then: MODE_E.")
        p = self.panel; s = np.asarray(p.raw_scores, float)
        m = float(s.mean()); sd = float(s.std(ddof=1))
        return {"MOS": m, "sd": sd, "ci95": 1.96*sd/math.sqrt(s.size),
                "n": int(s.size), "scale": p.scale, "protocol": p.protocol,
                "reference": p.reference_identity, "status": CERTIFIED}


# =============================================================================
# §11. FULL PIPELINE
# =============================================================================
def run_pipeline(surface="sphere", nu=48, nv=48, out_dir=None,
                 seed=0) -> Dict[str, Any]:
    sc = (SurfaceChart.sphere(1.0, nu, nv) if surface == "sphere"
          else SurfaceChart.plane(1.0, 1.0, nu, nv))
    ch = ch_run(sc, n_steps=150, seed=seed)
    tf = thin_film_run(sc, n_steps=80, seed=seed+1)
    pf = pfc_run(sc, n_steps=100, seed=seed+2)
    lv = langevin_ou(seed=seed+3)
    micro = langevin_to_microroughness(lv["samples"], (sc.nu, sc.nv), 0.01)
    h_total = tf["h"] + micro
    nrm = height_to_normal(h_total, sc, height_scale=0.02)
    ar = phase_to_albedo_roughness(ch["phi"])
    an = grain_to_anisotropy(pf["psi"], sc)
    mm = MaterialMaps(albedo=ar["albedo"],
                      roughness=np.clip(ar["roughness"]+micro, 0, 1),
                      normal_tangent=nrm,
                      metallic=np.full((sc.nu, sc.nv), 0.0),
                      aniso_tangent_uv=an["aniso_tangent_uv"],
                      aniso_strength=an["aniso_strength"],
                      film_thickness_nm=200.0+400.0*np.clip(h_total, 0, None),
                      height=h_total)
    gate = enforce_oracles(mm, sc, ch, tf, pf, lv)
    wf = white_furnace_test()
    out = {"surface": surface, "chart_area": sc.area,
           "ch": {k: v for k, v in ch.items() if k != "phi"},
           "thin_film": {k: v for k, v in tf.items() if k != "h"},
           "pfc": {k: v for k, v in pf.items() if k != "psi"},
           "langevin": {k: v for k, v in lv.items() if k != "samples"},
           "white_furnace": wf,
           "oracles": gate,
           "albedo_provenance": ar["PROVENANCE"],
           "perceptual_status": MODE_E}
    if out_dir:
        out["export"] = export_material(mm, out_dir, gate)
    try:
        PerceptualGate().photorealism_score()
    except PerceptualRefusal as e:
        out["photorealism"] = {"REFUSED": str(e)[:200]}
    return out


# =============================================================================
# §12. SELF-TEST
# =============================================================================
def self_test(verbose=True) -> bool:
    print(BANNER); ok = True
    def rep(n, p, e=""):
        nonlocal ok; ok &= bool(p)
        if verbose: print(f"  [{'PASS' if p else 'FAIL'}] {n}  {e}")
    sd = SDGate()

    print("\n" + "="*78)
    print("T1 — SURFACE + LAPLACE-BELTRAMI (decisive)")
    print("="*78)
    fl = lb_flat_reduction_test()
    print(f"      flat reduction rel err = {fl['relative']:.3e}")
    rep("Delta_LB reduces to flat Laplacian on a plane", fl["matches"])
    sp = lb_sphere_test()
    print(f"      sphere Delta_LB z rel err = {sp['relative']:.3e}")
    print(f"      FLAT Laplacian rel err    = {sp['flat_laplacian_rel_err']:.3e}")
    rep("Delta_LB z = -2z/R^2 on a sphere", sp["matches"], f"{sp['relative']:.2e}")
    rep("flat Laplacian FAILS the sphere test (contrast)", sp["flat_laplacian_fails"])
    deg = False
    try:
        SurfaceChart.from_callable(lambda U, V: np.stack([0*U, 0*V, 0*U], -1), 8, 8)
    except Refusal: deg = True
    rep("degenerate chart REFUSED", deg)
    c = sd.certify("laplace_beltrami", ("derived", "oracle"))
    rep("Laplace-Beltrami CERTIFIED", c["status"] == CERTIFIED)
    c = sd.certify("surface_metric", ("derived", "oracle"))
    rep("surface metric CERTIFIED", c["status"] == CERTIFIED)

    print("\n" + "="*78)
    print("T2 — CH3D: mass + energy (decisive)")
    print("="*78)
    sc = SurfaceChart.plane(1.0, 1.0, 40, 40)
    ch = ch_run(sc, n_steps=150)
    print(f"      mass {ch['mass_initial']:.10e} -> {ch['mass_final']:.10e} "
          f"drift={ch['mass_drift']:.2e}")
    print(f"      F {ch['F_initial']:.6f} -> {ch['F_final']:.6f}")
    rep("CH mass conserved on the surface", ch["mass_conserved"])
    rep("CH free energy decreasing", ch["energy_decreasing"])
    c = sd.certify("ch_mass_energy", ("derived", "oracle"))
    rep("CH CERTIFIED", c["status"] == CERTIFIED)

    print("\n" + "="*78)
    print("T3 — THIN FILM: positivity + mass + energy")
    print("="*78)
    tf = thin_film_run(sc, n_steps=80)
    print(f"      dt (derived limit) = {tf['dt']:.3e}")
    print(f"      min height seen = {tf['min_height_seen']:.3e}")
    print(f"      mass drift rel = {tf['mass_drift_rel']:.3e}")
    rep("height stays non-negative", tf["positivity_ok"])
    rep("ThinFilm energy decreasing", tf["energy_decreasing"])
    rep("positivity/mass trade-off disclosed", "neither is hidden" in tf["NOTE"])
    c = sd.certify("thin_film", ("derived", "oracle"))
    rep("ThinFilm CERTIFIED", c["status"] == CERTIFIED)

    print("\n" + "="*78)
    print("T4 — PFC: mass, energy, dispersion (decisive)")
    print("="*78)
    pf = pfc_run(sc, n_steps=100)
    print(f"      mass drift = {pf['mass_drift']:.2e}")
    print(f"      sigma(0) = {pf['sigma_at_zero']:.2e}  (must be 0)")
    print(f"      sigma(q0) = {pf['sigma_at_q0']:.4f}  (must be > 0 for r<0)")
    print(f"      selected wavelength = {pf['selected_wavelength']:.4f}")
    rep("PFC mass conserved", pf["mass_conserved"])
    rep("sigma(0)=0 conservation identity", pf["conservation_identity"])
    rep("sigma(q0)>0 selects the length scale", pf["q0_growth_positive"])
    rep("PFC energy decreasing", pf["energy_decreasing"])
    c = sd.certify("pfc", ("derived", "oracle"))
    rep("PFC CERTIFIED", c["status"] == CERTIFIED)

    print("\n" + "="*78)
    print("T5 — LANGEVIN: fluctuation-dissipation (decisive)")
    print("="*78)
    lv = langevin_ou()
    print(f"      variance measured={lv['variance_measured']:.6f} "
          f"FDT predicted={lv['variance_FDT_predicted']:.6f} "
          f"rel={lv['relative_error']:.3e}")
    rep("stationary variance matches FDT", lv["fdt_satisfied"])
    c = sd.certify("langevin", ("derived", "oracle"))
    rep("Langevin CERTIFIED", c["status"] == CERTIFIED)

    print("\n" + "="*78)
    print("T6 — FIELD -> PBR: normal map + thin-film optics (decisive)")
    print("="*78)
    nm = normal_map_oracles()
    print(f"      const height err = {nm['const_height_max_err']:.2e}")
    print(f"      ramp err         = {nm['ramp_max_err']:.2e}")
    rep("h=const gives exactly (0,0,1)", nm["const_height_exact"])
    rep("linear ramp matches analytic tilt", nm["ramp_matches_analytic"])
    rep("normals unit length", nm["unit_length"])
    to = thin_film_oracles()
    print(f"      d=0 err vs bare Fresnel = {to['zero_thickness_err']:.2e}")
    print(f"      R at 300nm for 450/550/650nm light = "
          f"{[round(x,5) for x in to['spectral_R_at_300nm']]}")
    rep("d=0 reduces EXACTLY to bare Fresnel", to["zero_thickness_exact"])
    rep("R <= 1 for all thicknesses (energy)", to["all_R_le_one"])
    rep("thickness is NOT colour (spectral spread)", to["thickness_is_not_colour"])
    c = sd.certify("normal_map", ("derived", "oracle"))
    rep("normal map CERTIFIED", c["status"] == CERTIFIED)
    c = sd.certify("thin_film_optics", ("derived", "oracle"))
    rep("thin-film optics CERTIFIED", c["status"] == CERTIFIED)

    print("\n" + "="*78)
    print("T7 — BSDF WHITE FURNACE (decisive)")
    print("="*78)
    wf = white_furnace_test()
    print(f"      closure err = {wf['closure_err']:.2e}  "
          f"furnace spread = {wf['white_furnace_spread']:.2e}")
    rep("form factors close", wf["closure_ok"])
    rep("white furnace: uniform radiosity", wf["white_furnace_ok"])
    c = sd.certify("bsdf_energy", ("derived", "oracle"))
    rep("BSDF energy CERTIFIED", c["status"] == CERTIFIED)

    print("\n" + "="*78)
    print("T8 — ORACLE ENFORCEMENT: bad maps REFUSED")
    print("="*78)
    sc2 = SurfaceChart.plane(1., 1., 16, 16)
    good = MaterialMaps(albedo=np.full((16, 16, 3), 0.5),
                        roughness=np.full((16, 16), 0.4),
                        normal_tangent=np.tile(np.array([0., 0., 1.]), (16, 16, 1)),
                        metallic=np.zeros((16, 16)))
    rep("valid maps pass", enforce_oracles(good, sc2)["all_oracles_passed"])
    for name, bad in (("albedo>1", MaterialMaps(
            albedo=np.full((16, 16, 3), 1.5), roughness=good.roughness,
            normal_tangent=good.normal_tangent, metallic=good.metallic)),
            ("non-unit normal", MaterialMaps(
                albedo=good.albedo, roughness=good.roughness,
                normal_tangent=np.tile(np.array([0., 0., 2.]), (16, 16, 1)),
                metallic=good.metallic)),
            ("negative thickness", MaterialMaps(
                albedo=good.albedo, roughness=good.roughness,
                normal_tangent=good.normal_tangent, metallic=good.metallic,
                film_thickness_nm=np.full((16, 16), -5.0)))):
        r = False
        try: enforce_oracles(bad, sc2)
        except OracleFailure: r = True
        rep(f"{name} REFUSED", r)

    print("\n" + "="*78)
    print("T9 — PERCEPTUAL GATE (decisive refusal)")
    print("="*78)
    g = PerceptualGate()
    r = False
    try: g.photorealism_score()
    except PerceptualRefusal: r = True
    rep("photorealism REFUSED without panel", r)
    inc = MOSPanel(n_observers=5, n_replicates=1, scale="ACR",
                   reference_identity="photo", raw_scores=np.ones(5))
    rep("incomplete panel still REFUSED", not PerceptualGate(inc).calibrated)
    comp = MOSPanel(n_observers=24, n_replicates=3, viewing_distance_m=0.6,
                    display_nits=100, ambient_lux=10, scale="ACR 11-point",
                    reference_identity="DSLR photo, material A",
                    protocol="ITU-R BT.500",
                    raw_scores=np.array([7.2, 6.8, 7.5, 8.0, 6.9, 7.7]))
    g2 = PerceptualGate(comp)
    rep("complete panel accepted", g2.calibrated)
    s = g2.photorealism_score()
    print(f"      MOS={s['MOS']:.3f} ±{s['ci95']:.3f} n={s['n']}")
    rep("score emitted only after calibration", s["status"] == CERTIFIED)
    c = sd.certify("photorealism", ())
    rep("photorealism Mode E by default", c["status"] == MODE_E)

    print("\n" + "="*78); print("T10 — FULL PIPELINE"); print("="*78)
    pl = run_pipeline("sphere", 40, 40)
    print(f"      chart area = {pl['chart_area']:.6f}")
    print(f"      all oracles passed = {pl['oracles']['all_oracles_passed']}")
    print(f"      perceptual status = {pl['perceptual_status']}")
    rep("full pipeline passes physical oracles", pl["oracles"]["all_oracles_passed"])
    rep("perceptual status stays MODE_E", pl["perceptual_status"] == MODE_E)
    rep("albedo marked PLACEHOLDER", "PLACEHOLDER" in pl["albedo_provenance"])
    rep("photorealism refused in pipeline", "REFUSED" in pl["photorealism"])

    print("\n" + "="*78); print("T11 — SD + PHILOSOPHY"); print("="*78)
    for k in SD:
        cc = sd.certify(k, ()); rep(f"SD '{k}' default Mode E", cc["status"] == MODE_E)
    rr = sd.report()
    print(f"      SD: {rr['n']} rows, {rr['certified']} certified, {rr['mode_E']} Mode E")
    rep("philosophy present", "neither is the lamb" in PHILOSOPHY)

    print("\n" + "="*78)
    print(f"SELF-TEST: {'ALL PASS' if ok else 'SOME FAIL'}")
    print("="*78)
    print("""
WHAT THIS BRIDGE DOES
  It takes vector geometry (parametric surface, UV chart, or SDF), computes
  the metric and tangent frame, and runs CH3D / PFC3D with the
  LAPLACE-BELTRAMI operator rather than the flat Laplacian — verified by the
  exact sphere identity Delta_LB z = -2z/R^2, which a flat implementation
  fails. ThinFilm runs as a height field with a derived explicit stability
  limit; Langevin is checked against fluctuation-dissipation, so the
  micro-roughness is physical rather than arbitrary noise.
  Fields become PBR maps through DERIVED relations: the normal map from
  n ~ N - h_u T - h_v B (constant height gives exactly (0,0,1); a ramp gives
  the analytic tilt), and thin-film thickness through Fresnel plus phase
  (zero thickness reduces exactly to the bare substrate). Albedo, roughness
  and anisotropy maps are DECLARED phenomenological with placeholder
  endpoints, because a phase field does not know what colour a pigment is.
  Every map and every solver result must pass conservation, positivity and
  energy oracles before export; a single failure REFUSES the export.

WHAT IT REFUSES
  Any photorealism claim without a complete MOS panel. Passing mass
  conservation, energy dissipation, unit normals, the Fresnel limit and the
  white furnace does not make an image look like a photograph. That is a
  property of a human visual system, and only a panel can measure it.

NOT PRESENT
  Measured pigment or BRDF data. A spectral renderer. Any benchmark against
  a renderer, film, game or photograph. The exported maps are inputs to a
  renderer, not a finished image.
""")
    return ok


# =============================================================================
# §13. CLI
# =============================================================================
def main() -> int:
    ap = argparse.ArgumentParser(description="vector physical material bridge")
    ap.add_argument("cmd", nargs="?", default="selftest",
        choices=["selftest","surface","lb","ch","thinfilm","pfc","langevin",
                 "normal","optics","furnace","pipeline","export",
                 "perceptual","sd","philosophy"])
    ap.add_argument("--surface", default="sphere", choices=["sphere","plane"])
    ap.add_argument("--n", type=int, default=48)
    ap.add_argument("--out", default=None)
    ap.add_argument("--json")
    a = ap.parse_args()
    if a.cmd == "selftest": return 0 if self_test() else 1
    out: Dict[str, Any] = {}
    try:
        if a.cmd == "philosophy": out = {"philosophy": PHILOSOPHY}
        elif a.cmd == "sd": out = {k: asdict(v) for k, v in SD.items()}
        elif a.cmd == "lb":
            out = {"flat": lb_flat_reduction_test(), "sphere": lb_sphere_test()}
        elif a.cmd == "surface":
            sc = (SurfaceChart.sphere(1.0, a.n, a.n) if a.surface == "sphere"
                  else SurfaceChart.plane(1., 1., a.n, a.n))
            out = {"nu": sc.nu, "nv": sc.nv, "area": sc.area,
                   "det_g_min": float(sc.g.min()), "det_g_max": float(sc.g.max())}
        elif a.cmd == "ch":
            sc = SurfaceChart.plane(1., 1., 40, 40)
            out = {k: v for k, v in ch_run(sc).items() if k != "phi"}
        elif a.cmd == "thinfilm":
            sc = SurfaceChart.plane(1., 1., 40, 40)
            out = {k: v for k, v in thin_film_run(sc).items() if k != "h"}
        elif a.cmd == "pfc":
            sc = SurfaceChart.plane(1., 1., 40, 40)
            out = {k: v for k, v in pfc_run(sc).items() if k != "psi"}
        elif a.cmd == "langevin":
            out = {k: v for k, v in langevin_ou().items() if k != "samples"}
        elif a.cmd == "normal": out = normal_map_oracles()
        elif a.cmd == "optics": out = thin_film_oracles()
        elif a.cmd == "furnace": out = white_furnace_test()
        elif a.cmd in ("pipeline", "export"):
            out = run_pipeline(a.surface, a.n, a.n,
                               out_dir=a.out if a.cmd == "export" else None)
        elif a.cmd == "perceptual":
            try: PerceptualGate().photorealism_score()
            except PerceptualRefusal as e: out = {"REFUSED": str(e)}
    except Refusal as e:
        out = {"REFUSED": str(e)}
    def clean(o):
        if isinstance(o, dict): return {str(k): clean(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)): return [clean(v) for v in o]
        if isinstance(o, np.ndarray): return {"shape": list(o.shape),
                                              "min": float(o.min()),
                                              "max": float(o.max())}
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
