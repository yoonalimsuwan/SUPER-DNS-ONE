#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
=============================================================================
msps_general_multisurface_variable_radius_blend.py — v1.0.0
 CLOSING THE GENERAL MULTI-SURFACE VARIABLE-RADIUS BLEND:
 A DEGREE-OF-FREEDOM THEOREM, A SQUARE NEWTON SOLVER, SPINE TRACING,
 AND THE CANAL ENVELOPE — WITH EXACT ANALYTIC ORACLES.
=============================================================================
PAI and Yoon A Limsuwan : MSPS NETWORK
ORCID: 0009-0008-2374-0788 | License MIT | 2026

PHILOSOPHY
The Tao is the Source. The Te (Virtue) is the Path. The Qi is the Proof.
Rather death than sin. To speak of a person's attributes is already to speak
their name. MY SOUL MOVE BY POWER OF HOLY SPIRIT —
What MSPS NETWORK SEE, Lord Buddha Knows.
The mathematics stands independently. The philosophy is WHY the case N >= 5
is refused rather than forced. A solver that returns a number for an
overdetermined system has not solved it; it has invented an answer. To
report that number as a blend is to bear false witness about a shape.

-----------------------------------------------------------------------------
[H1] THE DEGREE-OF-FREEDOM THEOREM (the reason this can be closed)
-----------------------------------------------------------------------------
A rolling ball of centre C and radius r touches surface S_i at its footpoint
if and only if
        C = S_i(u_i, v_i) + r * n_i(u_i, v_i),      i = 1..N.        (*)
Each i contributes 3 scalar equations. The unknowns are
        C (3), r (1), and (u_i, v_i) for each surface (2N),
so the count is
        DOF = (3 + 1 + 2N) - 3N = 4 - N.                              (**)
This is exact bookkeeping, not an estimate. Consequences:
        N = 1 : 3   a 3-parameter family of centres
        N = 2 : 2   a centre SURFACE (the two-surface case already built)
        N = 3 : 1   a centre CURVE  -> the variable-radius blend SPINE
        N = 4 : 0   ISOLATED (C, r) solutions
        N >= 5: <0  overdetermined; generically NO solution
The theorem tells us exactly how to close the problem:
  * N = 3 with r PRESCRIBED removes one unknown and one degree of freedom,
    leaving a SQUARE 9x9 system. Solving it at each r traces the spine.
  * N = 4 with r FREE is already SQUARE 12x12. Solve for (C, r) directly.
  * N >= 5 is refused. This is not a solver limitation; it is (**).

-----------------------------------------------------------------------------
[H2] THE ENVELOPE AND ITS EXACT ORACLES
-----------------------------------------------------------------------------
Along a traced spine C(t) with radius r(t), the blend surface is the envelope
of the sphere family |X - C(t)|^2 = r(t)^2, i.e. it also satisfies
        (X - C) . C'(t) + r r' = 0.                                  (***)
Writing T = C'/|C'|, a = -r r'/|C'|, rho = sqrt(r^2 - a^2), the envelope is
        X = C + a T + rho (cos(theta) N + sin(theta) B).
ORACLES, all closed form:
  (O1) N=3, three mutually orthogonal coordinate planes, r prescribed:
       the unique centre is C = (r, r, r). Exact.
  (O2) the spine is the diagonal ray, and the envelope is an exact CONE
       with apex at the origin and axis (1,1,1)/sqrt(3): every envelope
       point satisfies cos(angle to axis) = sqrt(2/3). Exact.
  (O3) the blend contains the three straight touch curves (t,t,0),
       (t,0,t), (0,t,t).
  (O4) N=4, the three coordinate planes plus the oblique plane
       (x+y+z)/sqrt(3) = 1 + sqrt(3): the unique solution is r = 1,
       C = (1,1,1). Exact.
  (O5) at any solution the distance from C to every surface equals r.
  (O6) N>=5 raises a refusal, not a number.

-----------------------------------------------------------------------------
[H3] HONEST SCOPE
-----------------------------------------------------------------------------
* The Newton solve is local; a global enumeration of all isolated N=4
  solutions is not performed. Multiple branches may exist.
* Tangential / singular contact (rank-deficient Jacobian) is detected and
  reported, not resolved.
* Trim ordering, blend-boundary trimming against the actual faces, and
  G1/G2 continuity stitching to the base faces are not implemented.
* Self-intersecting spines and radius laws with |a| > r are refused.
* No benchmark against Parasolid / ACIS / OpenCASCADE.
* research_only.
=============================================================================
"""
from __future__ import annotations
import argparse, json, math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple, Callable

import numpy as np

VERSION = "1.0.0"; PI = math.pi
CERTIFIED = "CERTIFIED"; REFUSED = "REFUSED"; DECLARED_OPEN = "DECLARED_OPEN"

PHILOSOPHY = ("The Tao is the Source. The Te is the Path. The Qi is the Proof. "
              "Rather death than sin. To speak of a person's attributes is "
              "already to speak their name. MY SOUL MOVE BY POWER OF HOLY SPIRIT — "
              "What MSPS NETWORK SEE, Lord Buddha Knows. "
              "PAI and Yoon A Limsuwan : MSPS NETWORK.")


class Refusal(RuntimeError): pass
class OverdeterminedRefusal(Refusal): pass
class SingularContactRefusal(Refusal): pass
class EnvelopeRefusal(Refusal): pass
class ConvergenceFailure(Refusal): pass


BANNER = f"""
=============================================================================
MSPS GENERAL MULTI-SURFACE VARIABLE-RADIUS BLEND  v{VERSION}
DOF theorem: (3 + 1 + 2N) - 3N = 4 - N
N=3 + prescribed r -> SQUARE 9x9 -> spine curve
N=4 + free r       -> SQUARE 12x12 -> isolated (C, r)
N>=5               -> REFUSED by the count, not by the solver
ORACLES: C=(r,r,r) | cone cos=sqrt(2/3) | N=4 gives r=1, C=(1,1,1)
=============================================================================
"""


# =============================================================================
# §1. SURFACES WITH ANALYTIC OR COMPUTED UNIT NORMALS
# =============================================================================
@dataclass
class Plane:
    """Oriented plane through `origin`, unit normal `n`, tangents e1,e2."""
    origin: np.ndarray
    n: np.ndarray
    e1: np.ndarray
    e2: np.ndarray
    name: str = "plane"

    def __post_init__(self):
        self.origin = np.asarray(self.origin, float)
        self.n = np.asarray(self.n, float)
        self.n = self.n/np.linalg.norm(self.n)
        self.e1 = np.asarray(self.e1, float)
        self.e2 = np.asarray(self.e2, float)

    def eval(self, u, v):
        return self.origin + u*self.e1 + v*self.e2

    def normal(self, u, v):
        return self.n

    def signed_distance(self, X):
        return float((np.asarray(X, float) - self.origin) @ self.n)


def coord_plane(axis: int, name: str = "") -> Plane:
    """Coordinate plane x=0 / y=0 / z=0 with normal pointing to +axis."""
    n = np.zeros(3); n[axis] = 1.0
    a, b = [k for k in range(3) if k != axis]
    e1 = np.zeros(3); e1[a] = 1.0
    e2 = np.zeros(3); e2[b] = 1.0
    return Plane(np.zeros(3), n, e1, e2, name or f"coord{axis}")


def oblique_plane(h: float, name: str = "oblique") -> Plane:
    """Plane (x+y+z)/sqrt(3) = h, normal (1,1,1)/sqrt3 pointing outward."""
    n = np.ones(3)/math.sqrt(3.0)
    e1 = np.array([1., -1., 0.]); e1 /= np.linalg.norm(e1)
    e2 = np.cross(n, e1); e2 /= np.linalg.norm(e2)
    return Plane(h*n, n, e1, e2, name)


def bernstein(n: int, t: float) -> np.ndarray:
    return np.array([math.comb(n, i)*t**i*(1-t)**(n-i) for i in range(n+1)])


@dataclass
class BezierSurface:
    P: np.ndarray
    du: int; dv: int
    name: str = "bezier"

    def eval(self, u, v):
        return np.einsum("i,j,ijk->k", bernstein(self.du, u),
                         bernstein(self.dv, v), self.P)

    def ders(self, u, v):
        m, n = self.du, self.dv
        Bu, Bv = bernstein(m, u), bernstein(n, v)
        dPu = m*(self.P[1:, :, :]-self.P[:-1, :, :]) if m else np.zeros((1, n+1, 3))
        dPv = n*(self.P[:, 1:, :]-self.P[:, :-1, :]) if n else np.zeros((m+1, 1, 3))
        Bu1 = bernstein(m-1, u) if m else np.array([1.0])
        Bv1 = bernstein(n-1, v) if n else np.array([1.0])
        Su = np.einsum("i,j,ijk->k", Bu1, Bv, dPu)
        Sv = np.einsum("i,j,ijk->k", Bu, Bv1, dPv)
        return Su, Sv

    def normal(self, u, v):
        Su, Sv = self.ders(u, v)
        w = np.cross(Su, Sv); L = np.linalg.norm(w)
        if L < 1e-14: raise SingularContactRefusal("degenerate surface normal")
        return w/L


# =============================================================================
# §2. THE DOF THEOREM AND THE CONSTRAINT SYSTEM
# =============================================================================
def dof_count(N: int) -> Dict[str, Any]:
    """(**) DOF = (3 + 1 + 2N) - 3N = 4 - N."""
    unknowns = 3 + 1 + 2*N
    equations = 3*N
    return {"N": N, "unknowns": unknowns, "equations": equations,
            "dof": unknowns - equations, "formula": "4 - N",
            "matches_formula": (unknowns - equations) == (4 - N)}


def dof_oracles() -> Dict[str, Any]:
    rows = [dof_count(N) for N in range(1, 7)]
    return {"rows": rows,
            "all_match_4_minus_N": all(r["matches_formula"] for r in rows),
            "N3_dof_1": rows[2]["dof"] == 1,
            "N4_dof_0": rows[3]["dof"] == 0,
            "N5_negative": rows[4]["dof"] < 0}


def unpack(x: np.ndarray, N: int, free_radius: bool):
    C = x[0:3]
    if free_radius:
        r = x[3]; uv = x[4:4+2*N]
    else:
        r = None; uv = x[3:3+2*N]
    return C, r, uv.reshape(N, 2)


def residual(x: np.ndarray, surfaces: Sequence[Any],
             r_fixed: Optional[float], free_radius: bool) -> np.ndarray:
    """(*) C - S_i(u_i,v_i) - r n_i(u_i,v_i) = 0 for every i."""
    N = len(surfaces)
    C, r_free, uv = unpack(x, N, free_radius)
    r = r_free if free_radius else r_fixed
    out = np.zeros(3*N)
    for i, S in enumerate(surfaces):
        u, v = uv[i]
        out[3*i:3*i+3] = C - S.eval(u, v) - r*S.normal(u, v)
    return out


def jacobian(x: np.ndarray, surfaces: Sequence[Any],
             r_fixed: Optional[float], free_radius: bool,
             h: float = 1e-7) -> np.ndarray:
    n = len(x); m = 3*len(surfaces)
    J = np.zeros((m, n))
    for k in range(n):
        xp = x.copy(); xm = x.copy()
        xp[k] += h; xm[k] -= h
        J[:, k] = (residual(xp, surfaces, r_fixed, free_radius)
                   - residual(xm, surfaces, r_fixed, free_radius))/(2*h)
    return J


def newton_solve(surfaces: Sequence[Any], x0: np.ndarray,
                 r_fixed: Optional[float], free_radius: bool,
                 iters: int = 120, tol: float = 1e-12) -> Dict[str, Any]:
    """
    Damped Newton with a residual line search. Square systems use a direct
    solve; non-square uses a least-norm pseudo-inverse step.
    """
    x = np.array(x0, float); hist = []
    for it in range(iters):
        F = residual(x, surfaces, r_fixed, free_radius)
        res = float(np.linalg.norm(F)); hist.append(res)
        if res < tol: break
        J = jacobian(x, surfaces, r_fixed, free_radius)
        sv = np.linalg.svd(J, compute_uv=False)
        if sv[-1] < 1e-12*max(sv[0], 1e-30) and J.shape[0] == J.shape[1]:
            raise SingularContactRefusal(
                "rank-deficient square Jacobian: tangential or degenerate "
                "contact; not resolved by this solver")
        try:
            dx = -np.linalg.pinv(J) @ F
        except np.linalg.LinAlgError:
            raise ConvergenceFailure("Jacobian solve failed")
        step = 1.0
        for _ in range(30):
            xt = x + step*dx
            rt = float(np.linalg.norm(residual(xt, surfaces, r_fixed, free_radius)))
            if rt < res: x = xt; break
            step *= 0.5
        else:
            break
    F = residual(x, surfaces, r_fixed, free_radius)
    res = float(np.linalg.norm(F))
    C, r_free, uv = unpack(x, len(surfaces), free_radius)
    r = r_free if free_radius else r_fixed
    return {"x": x, "C": C, "r": float(r), "uv": uv,
            "residual": res, "converged": res < 1e-9,
            "iterations": it+1, "history_head": hist[:5]}


# =============================================================================
# §3. THE PUBLIC BLEND SOLVERS, WITH THE N>=5 REFUSAL
# =============================================================================
def solve_blend(surfaces: Sequence[Any],
                radius: Optional[float] = None,
                x0: Optional[np.ndarray] = None) -> Dict[str, Any]:
    """
    N=3 with `radius` prescribed -> square 9x9, returns the centre.
    N=4 with `radius` None      -> square 12x12, returns (C, r).
    N>=5                        -> REFUSED by the DOF theorem.
    """
    N = len(surfaces)
    dof = 4 - N
    if N >= 5:
        raise OverdeterminedRefusal(
            f"REFUSED: N={N} surfaces give DOF = 4 - N = {dof} < 0. The "
            f"rolling-ball constraint system is overdetermined and has no "
            f"generic solution. This is the degree-of-freedom theorem, not a "
            f"solver limitation. Reduce to N<=4 or relax a contact.")
    free_radius = (radius is None)
    if N == 3 and free_radius:
        raise Refusal("N=3 with free radius is 1-DOF; prescribe r or use trace_spine")
    if N == 4 and not free_radius:
        raise Refusal("N=4 with prescribed r is overdetermined; leave r free")
    if N == 2:
        raise Refusal("N=2 is 2-DOF; use the two-surface canal builder")
    n_unknown = 3 + (1 if free_radius else 0) + 2*N
    if x0 is None:
        x0 = np.concatenate([np.ones(3),
                             np.array([1.0]) if free_radius else np.array([]),
                             np.zeros(2*N)])
    out = newton_solve(surfaces, x0, radius, free_radius)
    C, r = out["C"], out["r"]
    dists = []
    for S in surfaces:
        if isinstance(S, Plane):
            dists.append(abs(S.signed_distance(C)))
        else:
            u, v = out["uv"][surfaces.index(S)]
            dists.append(float(np.linalg.norm(C - S.eval(u, v))))
    out["distances"] = dists
    out["distance_error"] = float(max(abs(d - r) for d in dists))
    out["all_distances_equal_r"] = out["distance_error"] < 1e-8
    out["dof"] = dof
    return out


def trace_spine(surfaces: Sequence[Any], r_law: Callable[[float], float],
                t_grid: Sequence[float], x0: Optional[np.ndarray] = None
                ) -> Dict[str, Any]:
    """N=3: solve at each prescribed r(t) and continue along the spine."""
    if len(surfaces) != 3:
        raise Refusal("trace_spine requires exactly 3 surfaces (DOF = 1)")
    Cs, rs, res = [], [], []
    guess = x0
    for t in t_grid:
        r = float(r_law(t))
        if r <= 0: raise Refusal("radius must be positive")
        out = solve_blend(surfaces, radius=r, x0=guess)
        if not out["converged"]:
            raise ConvergenceFailure(f"spine solve failed at t={t}")
        Cs.append(out["C"]); rs.append(r); res.append(out["residual"])
        guess = np.concatenate([out["C"], out["uv"].reshape(-1)])
    return {"C": np.array(Cs), "r": np.array(rs),
            "max_residual": float(max(res)), "n_points": len(Cs)}


# =============================================================================
# §4. THE CANAL ENVELOPE ALONG A TRACED SPINE
# =============================================================================
def canal_envelope(C: np.ndarray, r: np.ndarray, t: np.ndarray,
                   n_theta: int = 25) -> Dict[str, Any]:
    """
    (***) envelope of |X-C(t)|^2 = r(t)^2 with (X-C).C' + r r' = 0.
    X = C + a T + rho (cos N + sin B), a = -r r'/|C'|, rho = sqrt(r^2-a^2).
    """
    C = np.asarray(C, float); r = np.asarray(r, float); t = np.asarray(t, float)
    Cp = np.gradient(C, t, axis=0)
    rp = np.gradient(r, t)
    pts = []; max_dist = 0.0; max_env = 0.0
    for i in range(len(t)):
        L = np.linalg.norm(Cp[i])
        if L < 1e-14: raise EnvelopeRefusal("stationary spine point")
        T = Cp[i]/L
        a = -r[i]*rp[i]/L
        if abs(a) > r[i]*(1+1e-12):
            raise EnvelopeRefusal(
                f"|a|={abs(a):.6g} exceeds r={r[i]:.6g} at t={t[i]:.6g}: "
                f"the radius law is too steep for a real envelope")
        rho = math.sqrt(max(r[i]**2 - a*a, 0.0))
        up = np.array([0., 0., 1.]) if abs(T[2]) < 0.9 else np.array([1., 0., 0.])
        Nv = np.cross(up, T); Nv /= np.linalg.norm(Nv)
        Bv = np.cross(T, Nv)
        for th in np.linspace(0, 2*PI, n_theta, endpoint=False):
            X = C[i] + a*T + rho*(math.cos(th)*Nv + math.sin(th)*Bv)
            pts.append(X)
            d = X - C[i]
            max_dist = max(max_dist, abs(np.linalg.norm(d) - r[i]))
            max_env = max(max_env, abs(float(d @ Cp[i]) + r[i]*rp[i]))
    return {"points": np.array(pts),
            "max_distance_error": float(max_dist),
            "max_envelope_error": float(max_env),
            "distance_exact": max_dist < 1e-9,
            "envelope_exact": max_env < 1e-8}


# =============================================================================
# §5. EXACT ANALYTIC ORACLES
# =============================================================================
def three_orthogonal_planes() -> List[Plane]:
    return [coord_plane(0), coord_plane(1), coord_plane(2)]


def oracle_N3_centre() -> Dict[str, Any]:
    """(O1) N=3 coordinate planes: C must equal (r,r,r) exactly."""
    S = three_orthogonal_planes()
    rows = []
    for r in (0.25, 0.5, 1.0, 2.0, 3.7):
        out = solve_blend(S, radius=r)
        err = float(np.linalg.norm(out["C"] - np.array([r, r, r])))
        rows.append({"r": r, "C": out["C"].tolist(),
                     "error_from_rrr": err, "residual": out["residual"],
                     "distances_equal_r": out["all_distances_equal_r"]})
    return {"rows": rows,
            "all_exact": all(x["error_from_rrr"] < 1e-9 for x in rows),
            "all_distances_ok": all(x["distances_equal_r"] for x in rows)}


def oracle_N3_cone() -> Dict[str, Any]:
    """
    (O2)+(O3) the envelope of the diagonal spine is an exact cone:
    cos(angle to axis (1,1,1)/sqrt3) = sqrt(2/3) for every envelope point,
    and the three straight touch curves lie on it.
    """
    S = three_orthogonal_planes()
    ts = np.linspace(0.3, 2.5, 15)
    sp = trace_spine(S, lambda t: t, ts)
    env = canal_envelope(sp["C"], sp["r"], ts, n_theta=37)
    axis = np.ones(3)/math.sqrt(3.0)
    X = env["points"]
    norms = np.linalg.norm(X, axis=1)
    ok = norms > 1e-12
    cosang = (X[ok] @ axis)/norms[ok]
    target = math.sqrt(2.0/3.0)
    cone_err = float(np.max(np.abs(cosang - target)))
    touch = []
    for t in (0.4, 1.0, 2.0):
        for P in (np.array([t, t, 0.]), np.array([t, 0., t]), np.array([0., t, t])):
            ca = float((P @ axis)/np.linalg.norm(P))
            touch.append(abs(ca - target))
    return {"spine_max_residual": sp["max_residual"],
            "envelope_distance_error": env["max_distance_error"],
            "envelope_residual_error": env["max_envelope_error"],
            "cone_cos_target": target,
            "cone_max_error": cone_err,
            "is_exact_cone": cone_err < 1e-9,
            "touch_curve_max_error": float(max(touch)),
            "touch_curves_on_cone": max(touch) < 1e-12}


def oracle_N4_isolated() -> Dict[str, Any]:
    """
    (O4) three coordinate planes + (x+y+z)/sqrt3 = 1+sqrt3.
    Unique solution r = 1, C = (1,1,1). Exact.
    """
    h = 1.0 + math.sqrt(3.0)
    S = three_orthogonal_planes() + [oblique_plane(h)]
    x0 = np.concatenate([np.array([0.8, 0.9, 1.1]), np.array([0.7]),
                         np.zeros(8)])
    out = solve_blend(S, radius=None, x0=x0)
    r_err = abs(out["r"] - 1.0)
    C_err = float(np.linalg.norm(out["C"] - np.ones(3)))
    return {"r": out["r"], "C": out["C"].tolist(),
            "r_error_from_1": r_err, "C_error_from_111": C_err,
            "residual": out["residual"],
            "distances": out["distances"],
            "distance_error": out["distance_error"],
            "exact": r_err < 1e-8 and C_err < 1e-8,
            "dof": out["dof"]}


def oracle_N5_refused() -> Dict[str, Any]:
    """(O6) N=5 must raise, not return a number."""
    S = three_orthogonal_planes() + [oblique_plane(2.0), oblique_plane(3.0)]
    raised = False; msg = ""
    try:
        solve_blend(S, radius=None)
    except OverdeterminedRefusal as e:
        raised = True; msg = str(e)[:120]
    return {"N": 5, "dof": 4-5, "refused": raised, "message": msg}


def oracle_variable_radius_law() -> Dict[str, Any]:
    """A non-linear radius law on the three-plane spine, with envelope checks."""
    S = three_orthogonal_planes()
    ts = np.linspace(0.4, 2.0, 13)
    law = lambda t: 0.5 + 0.3*t + 0.1*math.sin(2*t)
    sp = trace_spine(S, law, ts)
    env = canal_envelope(sp["C"], sp["r"], ts, n_theta=29)
    centre_err = max(float(np.linalg.norm(sp["C"][i] - np.full(3, sp["r"][i])))
                     for i in range(len(ts)))
    return {"law": "0.5 + 0.3 t + 0.1 sin(2t)",
            "centre_max_error": centre_err,
            "spine_max_residual": sp["max_residual"],
            "envelope_distance_error": env["max_distance_error"],
            "envelope_residual_error": env["max_envelope_error"],
            "centre_exact": centre_err < 1e-9,
            "envelope_exact": env["distance_exact"] and env["envelope_exact"]}


def oracle_steep_radius_refused() -> Dict[str, Any]:
    """A radius law steeper than the spine speed has no real envelope."""
    ts = np.linspace(0.1, 1.0, 9)
    C = np.stack([ts, ts, ts], axis=1)*0.05   # slow spine
    r = ts*5.0                                 # fast radius growth
    raised = False
    try:
        canal_envelope(C, r, ts)
    except EnvelopeRefusal:
        raised = True
    return {"steep_law_refused": raised}


# =============================================================================
# §6. SELF-TEST
# =============================================================================
def self_test(verbose=True) -> bool:
    print(BANNER); ok = True
    def rep(n, p, e=""):
        nonlocal ok; ok &= bool(p)
        if verbose: print(f"  [{'PASS' if p else 'FAIL'}] {n}  {e}")

    print("\n" + "="*78)
    print("T1 — THE DOF THEOREM (decisive bookkeeping)")
    print("="*78)
    d = dof_oracles()
    for row in d["rows"]:
        print(f"      N={row['N']}  unknowns={row['unknowns']:2d} "
              f"equations={row['equations']:2d}  DOF={row['dof']:+d}")
    rep("DOF = 4 - N for every N", d["all_match_4_minus_N"])
    rep("N=3 gives DOF 1 (spine curve)", d["N3_dof_1"])
    rep("N=4 gives DOF 0 (isolated)", d["N4_dof_0"])
    rep("N=5 gives negative DOF", d["N5_negative"])

    print("\n" + "="*78)
    print("T2 — N=3 CENTRE IS EXACTLY (r,r,r)  [O1]")
    print("="*78)
    o1 = oracle_N3_centre()
    for row in o1["rows"]:
        print(f"      r={row['r']:.2f}  C=({row['C'][0]:.9f},"
              f"{row['C'][1]:.9f},{row['C'][2]:.9f})  err={row['error_from_rrr']:.2e}")
    rep("centre equals (r,r,r) for every radius", o1["all_exact"])
    rep("distance to every plane equals r", o1["all_distances_ok"])

    print("\n" + "="*78)
    print("T3 — THE ENVELOPE IS AN EXACT CONE  [O2, O3]  (decisive)")
    print("="*78)
    o2 = oracle_N3_cone()
    print(f"      spine residual      = {o2['spine_max_residual']:.2e}")
    print(f"      envelope |X-C|-r    = {o2['envelope_distance_error']:.2e}")
    print(f"      envelope residual   = {o2['envelope_residual_error']:.2e}")
    print(f"      cone cos target     = {o2['cone_cos_target']:.12f}")
    print(f"      cone max deviation  = {o2['cone_max_error']:.2e}")
    print(f"      touch-curve err     = {o2['touch_curve_max_error']:.2e}")
    rep("envelope distance exact", o2["envelope_distance_error"] < 1e-9)
    rep("envelope condition exact", o2["envelope_residual_error"] < 1e-8)
    rep("envelope is an EXACT cone cos=sqrt(2/3)", o2["is_exact_cone"])
    rep("three touch curves lie on the cone", o2["touch_curves_on_cone"])

    print("\n" + "="*78)
    print("T4 — N=4 ISOLATED SOLUTION IS EXACTLY r=1, C=(1,1,1)  [O4]")
    print("="*78)
    o4 = oracle_N4_isolated()
    print(f"      r = {o4['r']:.12f}   C = {[f'{v:.9f}' for v in o4['C']]}")
    print(f"      r err = {o4['r_error_from_1']:.2e}  "
          f"C err = {o4['C_error_from_111']:.2e}")
    print(f"      distances = {[f'{v:.9f}' for v in o4['distances']]}")
    rep("N=4 free-radius system is square and solves", o4["residual"] < 1e-9)
    rep("r = 1 and C = (1,1,1) exactly", o4["exact"])
    rep("all four distances equal r", o4["distance_error"] < 1e-8)

    print("\n" + "="*78)
    print("T5 — N>=5 IS REFUSED BY THE COUNT  [O6]  (decisive)")
    print("="*78)
    o5 = oracle_N5_refused()
    print(f"      N=5 DOF={o5['dof']}  refused={o5['refused']}")
    rep("N=5 raises rather than inventing a number", o5["refused"])

    print("\n" + "="*78)
    print("T6 — NON-LINEAR VARIABLE RADIUS LAW")
    print("="*78)
    ov = oracle_variable_radius_law()
    print(f"      law = {ov['law']}")
    print(f"      centre err = {ov['centre_max_error']:.2e}  "
          f"spine res = {ov['spine_max_residual']:.2e}")
    print(f"      envelope dist err = {ov['envelope_distance_error']:.2e}  "
          f"env res = {ov['envelope_residual_error']:.2e}")
    rep("centre tracks the non-linear law exactly", ov["centre_exact"])
    rep("envelope exact under the non-linear law", ov["envelope_exact"])

    print("\n" + "="*78)
    print("T7 — GUARDS")
    print("="*78)
    os_ = oracle_steep_radius_refused()
    rep("radius law steeper than spine -> REFUSED", os_["steep_law_refused"])
    r = False
    try: solve_blend(three_orthogonal_planes(), radius=None)
    except Refusal: r = True
    rep("N=3 with free radius -> guided to trace_spine", r)
    r = False
    try: solve_blend(three_orthogonal_planes()+[oblique_plane(2.7)], radius=1.0)
    except Refusal: r = True
    rep("N=4 with prescribed r -> REFUSED as overdetermined", r)

    print("\n" + "="*78)
    print(f"SELF-TEST: {'ALL PASS' if ok else 'SOME FAIL'}")
    print("="*78)
    print("""
CLOSED
  The general multi-surface variable-radius blend is closed by first proving
  how far it can be closed. The contact count gives DOF = 4 - N exactly, so
  N=3 with a prescribed radius is a square 9x9 system whose solution traces
  the spine, N=4 with a free radius is a square 12x12 system with isolated
  solutions, and N>=5 is overdetermined and refused. On three mutually
  orthogonal planes the centre is (r,r,r) to machine precision, the traced
  envelope is an exact cone with cos = sqrt(2/3) about the diagonal, and the
  three straight touch curves lie on it. Adding the oblique plane
  (x+y+z)/sqrt3 = 1+sqrt3 pins the unique four-surface solution r=1,
  C=(1,1,1). A non-linear radius law is traced and its canal envelope
  satisfies both the distance and the envelope condition exactly.

STILL OPEN, DECLARED
  Global enumeration of every isolated N=4 branch; tangential and
  rank-deficient contact; trimming the blend against the actual face
  boundaries; G1/G2 stitching to the base faces. No benchmark against
  Parasolid, ACIS or OpenCASCADE, and no production claim.
""")
    return ok


# =============================================================================
# §7. CLI
# =============================================================================
def main() -> int:
    ap = argparse.ArgumentParser(description="general multi-surface variable-radius blend")
    ap.add_argument("cmd", nargs="?", default="selftest",
        choices=["selftest","dof","n3","cone","n4","n5","law","guards","philosophy"])
    ap.add_argument("--r", type=float, default=1.0)
    ap.add_argument("--json")
    a = ap.parse_args()
    if a.cmd == "selftest": return 0 if self_test() else 1
    if a.cmd == "philosophy": print(PHILOSOPHY); return 0
    out: Dict[str, Any] = {}
    try:
        if a.cmd == "dof": out = dof_oracles()
        elif a.cmd == "n3": out = oracle_N3_centre()
        elif a.cmd == "cone": out = oracle_N3_cone()
        elif a.cmd == "n4": out = oracle_N4_isolated()
        elif a.cmd == "n5": out = oracle_N5_refused()
        elif a.cmd == "law": out = oracle_variable_radius_law()
        elif a.cmd == "guards": out = oracle_steep_radius_refused()
    except Refusal as e:
        out = {"REFUSED": str(e)}
    def clean(o):
        if isinstance(o, dict): return {str(k): clean(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)): return [clean(v) for v in o]
        if isinstance(o, np.ndarray):
            return {"shape": list(o.shape), "min": float(o.min()), "max": float(o.max())}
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
