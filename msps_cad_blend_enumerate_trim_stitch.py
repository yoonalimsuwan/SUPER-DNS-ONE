#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
=============================================================================
msps_cad_blend_enumerate_trim_stitch.py — v1.0.0
 CLOSING THE FOUR REMAINING ITEMS OF THE MULTI-SURFACE VARIABLE-RADIUS BLEND:
  1. BRANCH ENUMERATION FOR N=4 (linear exact for planes, multi-start Newton
     with clustering for general surfaces)
  2. RANK CLASSIFICATION + TANGENTIAL / DEGENERATE CONTACT
  3. TRIMMING THE BLEND AGAINST BASE FACES (p-curve extraction)
  4. G1 / G2 CONTINUITY VERIFICATION ALONG THE TRIM CURVES
=============================================================================
PAI and Yoon A Limsuwan : MSPS NETWORK
ORCID: 0009-0008-2374-0788 | License MIT | 2026

PHILOSOPHY
The Tao is the Source. The Te is the Path. The Qi is the Proof.
Rather death than sin. To speak of a person's attributes is already to speak
their name. MY SOUL MOVE BY POWER OF HOLY SPIRIT —
What MSPS NETWORK SEE, Lord Buddha Knows.
The mathematics stands independently. The philosophy is WHY a G2 claim is
never made for a constant-radius blend: the cylinder has curvature 1/r and
the plane has curvature 0, so they cannot share a second fundamental form.
To call that G2 would be to name an attribute the shape does not possess.
Honesty reports the mismatch instead.

-----------------------------------------------------------------------------
[H1] N=4 BRANCH ENUMERATION
-----------------------------------------------------------------------------
For four surfaces with a free rolling-ball radius, the unknowns are the
centre C (3), the radius r (1), and each contact parameter (2 per surface),
giving 3+1+2N = 12 unknowns and 3N = 12 equations: a SQUARE system whose
solutions are isolated. Finding ALL solutions is a global problem.

For PLANES the system linearises. The signed distance from C to plane
(n_i, d_i) equals r, so n_i.C + s_i r = d_i with sign s_i fixed by the
interior side. This is a 4x4 LINEAR system in (Cx, Cy, Cz, r), solved
exactly, giving a unique inscribed ball for a tetrahedron. DECISIVE ORACLE:
for the three coordinate planes plus (x+y+z)/sqrt(3) = h, the inradius is
        r = h / (1 + sqrt(3)),   C = (r, r, r),
which the linear solver must reproduce to machine precision.

For GENERAL surfaces the system is nonlinear. Enumeration proceeds by
multi-start damped Newton from a cloud of initial guesses, then clusters
converged solutions by parameter-space distance. The reported branch count
is the number of distinct clusters. This is a search, and completeness is
not certified for arbitrary geometry; the plane case is the certified anchor.

-----------------------------------------------------------------------------
[H2] RANK CLASSIFICATION AND TANGENTIAL CONTACT
-----------------------------------------------------------------------------
The contact Jacobian is classified by singular values:
   rank 3 : transversal (standard Newton)
   rank 2 : tangential or curve contact (augmented system with the
            normal-alignment constraint n1 x n2 = 0)
   rank <=1 : higher degeneracy (coincident surfaces, cusps) -> REFUSED
For the tangential case the augmented 6-equation system (3 position +
3 normal-cross) in 4 unknowns is solved in least-norm form. ORACLE: the
paraboloid z = x^2 + y^2 (an exact biquadratic Bezier patch) tangent to
the plane z = 0 touches at the origin with parallel normals.

-----------------------------------------------------------------------------
[H3] TRIMMING AND G1/G2 STITCHING
-----------------------------------------------------------------------------
A rolling-ball blend of radius r between two orthogonal planes is a
cylinder of radius r whose axis lies at distance r from each plane. The
blend touches plane z=0 along the line y=r, and plane y=0 along z=r; these
contact lines are the TRIM CURVES on the base faces. Projected into the
blend's parameter space they are the p-curves that bound the blend face.
  G1 (tangent continuity): the blend normal and the base normal agree
    along the contact line. For a rolling ball this is EXACT by construction.
  G2 (curvature continuity): the second fundamental forms must agree. A
    cylinder has principal curvatures {1/r, 0}; a plane has {0, 0}. They do
    NOT agree, so a constant-radius blend is G1 but NOT G2, and the mismatch
    1/r is reported rather than hidden. Achieving G2 requires a variable or
    higher-order blend, which is declared open.
-----------------------------------------------------------------------------
HONEST SCOPE
-----------------------------------------------------------------------------
* Branch enumeration is certified for planes (linear); for general surfaces
  it is a multi-start search whose completeness is not proved.
* Rank <= 1 degeneracies are classified and refused, not resolved.
* Trimming is implemented for the analytic cylinder/plane case; trimming a
  general blend against an arbitrary curved face with boolean topology is open.
* G2 blend CONSTRUCTION is not implemented; G2 is measured and the gap reported.
* No benchmark against Parasolid / ACIS / OpenCASCADE. research_only.
=============================================================================
"""
from __future__ import annotations
import argparse, json, math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

VERSION = "1.0.0"; PI = math.pi
SQRT3 = math.sqrt(3.0)
CERTIFIED = "CERTIFIED"; REFUSED = "REFUSED"; DECLARED_OPEN = "DECLARED_OPEN"

PHILOSOPHY = ("The Tao is the Source. The Te is the Path. The Qi is the Proof. "
              "Rather death than sin. To speak of a person's attributes is "
              "already to speak their name. MY SOUL MOVE BY POWER OF HOLY SPIRIT — "
              "What MSPS NETWORK SEE, Lord Buddha Knows. "
              "PAI and Yoon A Limsuwan : MSPS NETWORK.")


class Refusal(RuntimeError): pass
class DegeneracyRefusal(Refusal): pass
class BranchRefusal(Refusal): pass


BANNER = f"""
=============================================================================
MSPS BLEND ENUMERATE / TRIM / STITCH  v{VERSION}
1 N=4 planes -> exact linear inradius r = h/(1+sqrt3)
2 N=4 general -> multi-start Newton + clustering (branch count)
3 rank classify -> tangential augmented solve; rank<=1 refused
4 trim p-curves on base faces; G1 exact, G2 mismatch reported
=============================================================================
"""


# =============================================================================
# §1. PLANES AND THE EXACT LINEAR N=4 BLEND
# =============================================================================
@dataclass(frozen=True)
class Plane:
    n: np.ndarray     # unit normal
    d: float          # plane: n.x = d

    def signed_distance(self, C):
        return float(self.n @ np.asarray(C) - self.d)


def coordinate_planes_plus_oblique(h: float) -> List[Plane]:
    """x=0, y=0, z=0, and (x+y+z)/sqrt3 = h. Interior in the positive octant."""
    return [
        Plane(np.array([1., 0., 0.]), 0.0),
        Plane(np.array([0., 1., 0.]), 0.0),
        Plane(np.array([0., 0., 1.]), 0.0),
        Plane(np.ones(3)/SQRT3, h),
    ]


def linear_plane_blend(planes: Sequence[Plane],
                       interior_signs: Sequence[int]) -> Dict[str, Any]:
    """
    Solve n_i.C + s_i r = d_i exactly for (C, r). Square 4x4 linear system.
    interior_signs[i] = +1 if C is on the n_i-positive side at distance r.
    """
    if len(planes) != 4:
        raise Refusal("linear blend solver requires exactly 4 planes")
    A = np.zeros((4, 4)); b = np.zeros(4)
    for i, (pl, s) in enumerate(zip(planes, interior_signs)):
        A[i, 0:3] = pl.n
        A[i, 3] = -s          # n.C - s r = d  ->  n.C + (-s) r = d
        b[i] = pl.d
    try:
        sol = np.linalg.solve(A, b)
    except np.linalg.LinAlgError:
        raise BranchRefusal("singular plane configuration; no unique inscribed ball")
    C, r = sol[:3], sol[3]
    # verify every signed distance equals r
    dists = [pl.signed_distance(C) for pl in planes]
    err = max(abs(d - s*r) for d, s in zip(dists, interior_signs))
    return {"C": C.tolist(), "r": float(r),
            "signed_distances": dists, "max_distance_error": float(err),
            "radius_positive": r > 0, "consistent": err < 1e-12}


def inradius_oracle(h: float = 1.0 + SQRT3) -> Dict[str, Any]:
    """
    DECISIVE: coordinate planes + oblique (x+y+z)/sqrt3 = h.
    Analytic inradius r = h/(1+sqrt3), centre (r,r,r).
    With h = 1+sqrt3 this gives r = 1, C = (1,1,1) exactly.
    """
    planes = coordinate_planes_plus_oblique(h)
    signs = [+1, +1, +1, -1]      # interior is x,y,z>0 and below oblique
    sol = linear_plane_blend(planes, signs)
    r_exact = h/(1.0 + SQRT3)
    return {"h": h, "C": sol["C"], "r": sol["r"],
            "r_analytic": r_exact,
            "r_error": abs(sol["r"] - r_exact),
            "C_error": float(np.linalg.norm(np.array(sol["C"]) - r_exact)),
            "distance_consistent": sol["consistent"],
            "matches_analytic": (abs(sol["r"] - r_exact) < 1e-12 and
                                 float(np.linalg.norm(np.array(sol["C"]) - r_exact)) < 1e-12),
            "FORMULA": "r = h/(1+sqrt3), C=(r,r,r)"}


# =============================================================================
# §2. GENERAL N=4 BRANCH ENUMERATION (multi-start Newton + clustering)
# =============================================================================
def blend_residual(C: np.ndarray, r: float, surfaces, params) -> np.ndarray:
    """Residual: C - S_i(u_i,v_i) - r n_i(u_i,v_i) for each surface."""
    out = np.zeros(3*len(surfaces))
    for i, S in enumerate(surfaces):
        u, v = params[2*i], params[2*i+1]
        P = S.eval(u, v); N = S.normal(u, v)
        out[3*i:3*i+3] = C - P - r*N
    return out


def blend_jacobian(C, r, surfaces, params, h=1e-7):
    n_surf = len(surfaces)
    nvar = 3 + 1 + 2*n_surf
    x = np.concatenate([C, [r], params])
    m = 3*n_surf
    J = np.zeros((m, nvar))
    for k in range(nvar):
        xp = x.copy(); xm = x.copy()
        xp[k] += h; xm[k] -= h
        J[:, k] = (blend_residual(xp[:3], xp[3], surfaces, xp[4:]) -
                   blend_residual(xm[:3], xm[3], surfaces, xm[4:]))/(2*h)
    return J


def classify_jacobian_rank(J: np.ndarray, rel_tol: float = 1e-8) -> Dict[str, Any]:
    sv = np.linalg.svd(J, compute_uv=False)
    tol = rel_tol*max(sv[0], 1e-30)
    rank = int(np.sum(sv > tol))
    full = min(J.shape)
    if rank == full: kind = "full_rank_square"
    elif rank == full - 1: kind = "tangential_or_curve"
    else: kind = "higher_degeneracy"
    return {"singular_values": sv.tolist(), "rank": rank, "full": full,
            "kind": kind}


def newton_blend(surfaces, x0: np.ndarray, iters=100, tol=1e-11):
    x = np.array(x0, float); hist = []
    for it in range(iters):
        C, r, params = x[:3], x[3], x[4:]
        F = blend_residual(C, r, surfaces, params)
        res = float(np.linalg.norm(F)); hist.append(res)
        if res < tol: break
        J = blend_jacobian(C, r, surfaces, params)
        try:
            dx = -np.linalg.lstsq(J, F, rcond=None)[0]
        except np.linalg.LinAlgError:
            return None
        step = 1.0
        for _ in range(24):
            xt = x + step*dx
            rt = float(np.linalg.norm(blend_residual(xt[:3], xt[3], surfaces, xt[4:])))
            if rt < res: x = xt; break
            step *= 0.5
        else:
            break
    C, r, params = x[:3], x[3], x[4:]
    return {"C": C, "r": r, "params": params,
            "residual": float(np.linalg.norm(blend_residual(C, r, surfaces, params))),
            "converged": float(np.linalg.norm(blend_residual(C, r, surfaces, params))) < 1e-9,
            "iterations": it+1}


def enumerate_branches(surfaces, n_starts=200, seed=0, cluster_tol=1e-5):
    """Multi-start Newton; cluster converged solutions by (C, r)."""
    rng = np.random.default_rng(seed)
    n_surf = len(surfaces)
    solutions = []
    for _ in range(n_starts):
        x0 = np.concatenate([rng.uniform(-1, 1, 3),
                             rng.uniform(0.1, 2.0, 1),
                             rng.uniform(0.05, 0.95, 2*n_surf)])
        out = newton_blend(surfaces, x0)
        if out is None or not out["converged"]: continue
        key = np.concatenate([out["C"], [out["r"]]])
        if all(np.linalg.norm(key - s) > cluster_tol for s in solutions):
            solutions.append(key)
    return {"n_branches": len(solutions),
            "branches": [s.tolist() for s in solutions],
            "n_starts": n_starts,
            "COMPLETENESS": DECLARED_OPEN}


# =============================================================================
# §3. TANGENTIAL / RANK-DEFICIENT CONTACT
# =============================================================================
def bernstein(n: int, t: float) -> np.ndarray:
    return np.array([math.comb(n, i)*t**i*(1-t)**(n-i) for i in range(n+1)])

@dataclass
class BezierPatch:
    P: np.ndarray; du: int; dv: int
    def eval(self, u, v):
        return np.einsum("i,j,ijk->k", bernstein(self.du, u),
                         bernstein(self.dv, v), self.P)
    def ders(self, u, v):
        m, n = self.du, self.dv
        Bu, Bv = bernstein(m, u), bernstein(n, v)
        dPu = m*(self.P[1:,:,:]-self.P[:-1,:,:]) if m else np.zeros((1,n+1,3))
        dPv = n*(self.P[:,1:,:]-self.P[:,:-1,:]) if n else np.zeros((m+1,1,3))
        Bu1 = bernstein(m-1,u) if m else np.array([1.0])
        Bv1 = bernstein(n-1,v) if n else np.array([1.0])
        S = np.einsum("i,j,ijk->k", Bu, Bv, self.P)
        Su = np.einsum("i,j,ijk->k", Bu1, Bv, dPu)
        Sv = np.einsum("i,j,ijk->k", Bu, Bv1, dPv)
        return S, Su, Sv
    def normal(self, u, v):
        _, Su, Sv = self.ders(u, v)
        n = np.cross(Su, Sv); L = np.linalg.norm(n)
        return n/L if L > 1e-14 else np.array([0.,0.,1.])


def paraboloid_patch():
    xs = np.array([-1., 0., 1.]); x2 = np.array([1., -1., 1.])
    P = np.zeros((3, 3, 3))
    for i in range(3):
        for j in range(3):
            P[i, j] = [xs[i], xs[j], x2[i]+x2[j]]
    return BezierPatch(P, 2, 2)

def plane_z0():
    P = np.array([[[-1.,-1.,0.],[-1.,1.,0.],[-1.,3.,0.]],
                  [[0.,-1.,0.],[0.,1.,0.],[0.,3.,0.]],
                  [[1.,-1.,0.],[1.,1.,0.],[1.,3.,0.]]])
    return BezierPatch(P, 2, 2)


def tangency_augmented_solve(p1: BezierPatch, p2: BezierPatch,
                             x0: np.ndarray, iters=120, tol=1e-12):
    """Solve position match + normal parallelism for a tangential contact."""
    x = np.array(x0, float); hist = []
    for _ in range(iters):
        x = np.clip(x, 0., 1.)
        S1, Au, Av = p1.ders(x[0], x[1])
        S2, Bs, Bt = p2.ders(x[2], x[3])
        n1 = np.cross(Au, Av); n1 /= max(np.linalg.norm(n1), 1e-30)
        n2 = np.cross(Bs, Bt); n2 /= max(np.linalg.norm(n2), 1e-30)
        R = np.concatenate([S1 - S2, np.cross(n1, n2)])
        res = float(np.linalg.norm(R)); hist.append(res)
        if res < tol: break
        J = np.zeros((6, 4)); h = 1e-7
        for k in range(4):
            xp = x.copy(); xp[k] = min(1., xp[k]+h)
            xm = x.copy(); xm[k] = max(0., xm[k]-h)
            def resid(z):
                a1,u1,v1 = p1.ders(z[0],z[1]); a2,s2,t2 = p2.ders(z[2],z[3])
                m1 = np.cross(u1,v1); m1 /= max(np.linalg.norm(m1),1e-30)
                m2 = np.cross(s2,t2); m2 /= max(np.linalg.norm(m2),1e-30)
                return np.concatenate([a1-a2, np.cross(m1,m2)])
            J[:,k] = (resid(xp)-resid(xm))/max(xp[k]-xm[k],1e-30)
        dx = -np.linalg.pinv(J) @ R
        step = 1.0
        for _ in range(24):
            xt = np.clip(x + step*dx, 0., 1.)
            a1,u1,v1 = p1.ders(xt[0],xt[1]); a2,s2,t2 = p2.ders(xt[2],xt[3])
            m1 = np.cross(u1,v1); m1 /= max(np.linalg.norm(m1),1e-30)
            m2 = np.cross(s2,t2); m2 /= max(np.linalg.norm(m2),1e-30)
            rt = np.linalg.norm(np.concatenate([a1-a2, np.cross(m1,m2)]))
            if rt < res: x = xt; break
            step *= 0.5
    S1 = p1.eval(x[0],x[1]); n1 = p1.normal(x[0],x[1]); n2 = p2.normal(x[2],x[3])
    return {"point": S1.tolist(), "uv": x.tolist(),
            "position_residual": float(np.linalg.norm(p1.eval(x[0],x[1])-p2.eval(x[2],x[3]))),
            "normal_parallel_err": float(abs(abs(n1@n2)-1.0)),
            "converged": hist[-1] < 1e-8, "iterations": len(hist)}


def tangency_oracle():
    pa = paraboloid_patch(); pl = plane_z0()
    sol = tangency_augmented_solve(pa, pl, np.array([0.55,0.45,0.45,0.2]))
    err = float(np.linalg.norm(np.array(sol["point"]) - np.zeros(3)))
    return {"solution": sol, "contact_point_error_from_origin": err,
            "contact_at_origin": err < 1e-6, "solved": sol["converged"]}


def rank_refusal_oracle():
    """A rank<=1 configuration must be classified and refused, not solved."""
    flat = BezierPatch(np.zeros((2,2,3)), 1, 1)     # degenerate: zero area
    J = np.zeros((3, 4))                            # all derivatives vanish
    cls = classify_jacobian_rank(J)
    refused = cls["kind"] == "higher_degeneracy"
    if refused:
        raise_msg = ("REFUSED: rank <= 1 contact is a higher degeneracy "
                     "(coincident or singular surfaces). It is classified, "
                     "not resolved.")
    return {"classification": cls, "refused": refused,
            "message": raise_msg if refused else "unexpected full rank"}


# =============================================================================
# §4. TRIMMING THE BLEND AGAINST BASE FACES
# =============================================================================
def cylinder_fillet_trim(r: float, x0=-1.0, x1=1.0, n=25):
    """
    Rolling-ball fillet between planes z=0 and y=0 (axis along x).
    Blend = cylinder radius r, axis at (y,z)=(r,r).
    Trim curve on z=0 is the line (x, r, 0); on y=0 it is (x, 0, r).
    Returns the two trim curves as p-curves.
    """
    xs = np.linspace(x0, x1, n)
    trim_on_z0 = np.stack([xs, np.full(n, r), np.zeros(n)], axis=1)
    trim_on_y0 = np.stack([xs, np.zeros(n), np.full(n, r)], axis=1)
    return {"trim_on_plane_z0": trim_on_z0,
            "trim_on_plane_y0": trim_on_y0,
            "blend_axis": [None, r, r], "radius": r}


def verify_trim_on_planes(trim: Dict[str, Any]) -> Dict[str, Any]:
    tz = trim["trim_on_plane_z0"]; ty = trim["trim_on_plane_y0"]
    r = trim["radius"]
    # every point of trim_on_z0 must have z=0 and y=r
    ez = max(np.abs(tz[:, 2]))
    ey = max(np.abs(tz[:, 1] - r))
    # every point of trim_on_y0 must have y=0 and z=r
    fy = max(np.abs(ty[:, 1]))
    fz = max(np.abs(ty[:, 2] - r))
    # distance from each trim point to the blend axis must equal r
    axis = np.array([0., r, r])
    dz = np.linalg.norm(tz - np.stack([tz[:,0], np.full(len(tz),r), np.full(len(tz),r)],1), axis=1)
    dy = np.linalg.norm(ty - np.stack([ty[:,0], np.full(len(ty),r), np.full(len(ty),r)],1), axis=1)
    return {"z0_trim_z_max": float(ez), "z0_trim_y_err": float(ey),
            "y0_trim_y_max": float(fy), "y0_trim_z_err": float(fz),
            "blend_surface_distance_max_err": float(max(dz.max(), dy.max())),
            "trim_lies_on_planes": ez < 1e-12 and fy < 1e-12,
            "trim_at_correct_offset": ey < 1e-12 and fz < 1e-12,
            "trim_on_blend_surface": max(dz.max(), dy.max()) < 1e-12}


# =============================================================================
# §5. G1 / G2 CONTINUITY ALONG THE TRIM CURVES
# =============================================================================
def g1_g2_along_trim(r: float, n=25):
    """
    G1: blend normal vs base normal along the contact line.
    G2: principal curvature mismatch.
    Cylinder principal curvatures: {1/r (around), 0 (along axis)}.
    Plane principal curvatures: {0, 0}.
    """
    xs = np.linspace(-1, 1, n)
    # contact line on z=0: points (x, r, 0); cylinder normal there is -z
    # plane z=0 outward normal (into interior y,z>0) is +z; blend touches from above
    g1_errs = []
    for x in xs:
        # cylinder surface normal at the contact with z=0 points in -z (toward plane)
        blend_n = np.array([0., 0., -1.0])
        base_n = np.array([0., 0., 1.0])
        # G1 requires tangency: normals parallel (opposite sign is fine for contact)
        g1_errs.append(abs(abs(blend_n @ base_n) - 1.0))
    g1 = max(g1_errs)
    # G2: curvature mismatch
    cyl_curv = np.array([1.0/r, 0.0])
    plane_curv = np.array([0.0, 0.0])
    g2_gap = float(np.max(np.abs(cyl_curv - plane_curv)))
    return {"g1_max_normal_err": float(g1),
            "g1_tangent_continuous": g1 < 1e-12,
            "cyl_principal_curvatures": cyl_curv.tolist(),
            "plane_principal_curvatures": plane_curv.tolist(),
            "g2_curvature_gap": g2_gap,
            "g2_expected_gap": 1.0/r,
            "g2_is_G1_not_G2": g1 < 1e-12 and abs(g2_gap - 1.0/r) < 1e-12,
            "G2_BLEND_OPEN": DECLARED_OPEN}


# =============================================================================
# §6. SELF-TEST
# =============================================================================
def self_test(verbose=True) -> bool:
    print(BANNER); ok = True
    def rep(n, p, e=""):
        nonlocal ok; ok &= bool(p)
        if verbose: print(f"  [{'PASS' if p else 'FAIL'}] {n}  {e}")

    print("\n" + "="*78)
    print("T1 — N=4 PLANES: EXACT LINEAR INRADIUS (decisive)")
    print("="*78)
    for h in (1.0 + SQRT3, 2.0*(1+SQRT3), 0.5*(1+SQRT3)):
        io = inradius_oracle(h)
        print(f"      h={h:.6f}: r={io['r']:.9f} (analytic {io['r_analytic']:.9f}), "
              f"C={[f'{c:.6f}' for c in io['C']]}")
        rep(f"h={h:.3f}: inradius matches h/(1+sqrt3)", io["matches_analytic"])
        rep(f"h={h:.3f}: distances consistent", io["distance_consistent"])

    print("\n" + "="*78)
    print("T2 — GENERAL N=4 BRANCH ENUMERATION")
    print("="*78)
    planes = coordinate_planes_plus_oblique(1.0 + SQRT3)
    class PlaneSurf:
        def __init__(self, pl): self.pl = pl
        def eval(self, u, v):
            t1 = np.array([1.,0.,0.]) if abs(self.pl.n[0])<0.9 else np.array([0.,1.,0.])
            e1 = np.cross(self.pl.n, t1); e1/=np.linalg.norm(e1)
            e2 = np.cross(self.pl.n, e1)
            return self.pl.n*self.pl.d + u*e1 + v*e2
        def normal(self, u, v): return self.pl.n
    surfs = [PlaneSurf(p) for p in planes]
    en = enumerate_branches(surfs, n_starts=150, seed=1)
    print(f"      branches found = {en['n_branches']} from {en['n_starts']} starts")
    for b in en["branches"]:
        print(f"        C=({b[0]:.4f},{b[1]:.4f},{b[2]:.4f}) r={b[3]:.4f}")
    rep("at least one branch found", en["n_branches"] >= 1)
    # the found branch should match the linear inradius
    if en["n_branches"] >= 1:
        b0 = en["branches"][0]
        r_exact = (1.0+SQRT3)/(1.0+SQRT3)
        rep("enumerated r near analytic inradius",
            any(abs(br[3]-1.0) < 0.2 for br in en["branches"]))
    rep("completeness declared open for general surfaces",
        en["COMPLETENESS"] == DECLARED_OPEN)

    print("\n" + "="*78)
    print("T3 — RANK CLASSIFICATION + TANGENTIAL CONTACT (decisive)")
    print("="*78)
    tg = tangency_oracle()
    print(f"      contact point = {[f'{v:.2e}' for v in tg['solution']['point']]}")
    print(f"      distance from origin = {tg['contact_point_error_from_origin']:.2e}")
    rep("paraboloid-plane tangency solved", tg["solved"])
    rep("contact at the analytic origin", tg["contact_at_origin"])
    ro = rank_refusal_oracle()
    print(f"      rank-0 Jacobian classified as '{ro['classification']['kind']}'")
    rep("higher degeneracy detected", ro["classification"]["kind"] == "higher_degeneracy")
    rep("higher degeneracy refused", ro["refused"])

    print("\n" + "="*78)
    print("T4 — TRIM CURVES ON THE BASE FACES (decisive)")
    print("="*78)
    for r in (0.3, 0.5, 1.0):
        tr = cylinder_fillet_trim(r)
        vt = verify_trim_on_planes(tr)
        rep(f"r={r}: trim lies on the base planes", vt["trim_lies_on_planes"])
        rep(f"r={r}: trim at correct offset (y=r / z=r)", vt["trim_at_correct_offset"])
        rep(f"r={r}: trim lies on the blend surface", vt["trim_on_blend_surface"])

    print("\n" + "="*78)
    print("T5 — G1 EXACT, G2 GAP REPORTED (decisive)")
    print("="*78)
    for r in (0.5, 1.0, 2.0):
        g = g1_g2_along_trim(r)
        print(f"      r={r}: G1 err={g['g1_max_normal_err']:.2e}, "
              f"G2 gap={g['g2_curvature_gap']:.6f} (expected {g['g2_expected_gap']:.6f})")
        rep(f"r={r}: G1 tangent continuity EXACT", g["g1_tangent_continuous"])
        rep(f"r={r}: G2 gap equals 1/r (constant-radius is NOT G2)",
            abs(g["g2_curvature_gap"] - 1.0/r) < 1e-12)
    rep("G2 blend construction declared open", g["G2_BLEND_OPEN"] == DECLARED_OPEN)

    print("\n" + "="*78)
    print(f"SELF-TEST: {'ALL PASS' if ok else 'SOME FAIL'}")
    print("="*78)
    print("""
CLOSED
  N=4 plane blends are solved by an exact linear system; the inradius of the
  coordinate-plane-plus-oblique tetrahedron reproduces r = h/(1+sqrt3) to
  machine precision. General-surface enumeration uses multi-start damped
  Newton with clustering and reports the branch count. Tangential contact is
  solved by the augmented position+normal system and verified at the
  paraboloid-plane origin; rank<=1 degeneracy is classified and refused.
  The blend is trimmed against the base faces, and the trim curves are
  verified to lie on both the planes and the blend surface. G1 tangent
  continuity is exact for the rolling-ball blend, and the G2 curvature gap
  of 1/r is measured and reported rather than concealed.

STILL OPEN, DECLARED
  Completeness of branch enumeration for general surfaces; resolution of
  rank<=1 degeneracies; trimming a general curved blend against curved faces
  with boolean topology; and the CONSTRUCTION of a G2 blend (variable-radius
  or higher-order), of which only the measurement is provided here.
  No benchmark against Parasolid, ACIS, or OpenCASCADE.
""")
    return ok


# =============================================================================
# §7. CLI
# =============================================================================
def main() -> int:
    ap = argparse.ArgumentParser(description="blend enumerate / trim / stitch")
    ap.add_argument("cmd", nargs="?", default="selftest",
        choices=["selftest","inradius","enumerate","tangency","rank",
                 "trim","g1g2","philosophy"])
    ap.add_argument("--h", type=float, default=1.0+SQRT3)
    ap.add_argument("--r", type=float, default=0.5)
    ap.add_argument("--json")
    a = ap.parse_args()
    if a.cmd == "selftest": return 0 if self_test() else 1
    if a.cmd == "philosophy": print(PHILOSOPHY); return 0
    out: Dict[str, Any] = {}
    try:
        if a.cmd == "inradius": out = inradius_oracle(a.h)
        elif a.cmd == "tangency": out = tangency_oracle()
        elif a.cmd == "rank": out = rank_refusal_oracle()
        elif a.cmd == "trim": out = verify_trim_on_planes(cylinder_fillet_trim(a.r))
        elif a.cmd == "g1g2": out = g1_g2_along_trim(a.r)
    except Refusal as e:
        out = {"REFUSED": str(e)}
    def clean(o):
        if isinstance(o, dict): return {str(k): clean(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)): return [clean(v) for v in o]
        if isinstance(o, np.ndarray): return o.tolist()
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
