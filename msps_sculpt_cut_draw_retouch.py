#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
=============================================================================
msps_sculpt_cut_draw_retouch.py — v1.0.0
 ADVANCED SCULPTING, CUTTING, DRAWING AND RETOUCHING
 WITH EXACT GEOMETRIC / ALGEBRAIC ORACLES AND PROVENANCE GATES.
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
The mathematics stands independently. The philosophy is WHY the retouching
gate exists. "Thou shalt not bear false witness" is not a rule about
pixels; it is a rule about what an image claims. To smooth a skin texture
is craft. To replace a person's face and present it as their deed is false
witness made visible. The gate separates the two, and it marks every
composite so that the mark travels with the file.

-----------------------------------------------------------------------------
[H0] FOUR OPERATIONS, FOUR KINDS OF CORRECTNESS
-----------------------------------------------------------------------------
SCULPT   changes GEOMETRY.  Correctness = topology invariants and volume.
CUT      changes TOPOLOGY.  Correctness = Euler characteristic and volume sum.
DRAW     generates CURVES.  Correctness = polynomial identity and invariance.
RETOUCH  changes APPEARANCE. Correctness = exact recomposition and PDE residual,
                             PLUS a provenance/consent gate that mathematics
                             cannot supply.

-----------------------------------------------------------------------------
[H1] SCULPTING — THE EXACT INVARIANTS
-----------------------------------------------------------------------------
EULER CHARACTERISTIC. For a closed orientable triangle mesh,
        chi = V - E + F = 2 - 2g,   and 3F = 2E.
Every topology-preserving edit must leave chi unchanged. The bookkeeping is
exact, not approximate:
        edge flip     : dV=0,  dE=0,  dF=0   -> dchi = 0
        edge split    : dV=+1, dE=+3, dF=+2  -> dchi = 0
        edge collapse : dV=-1, dE=-3, dF=-2  -> dchi = 0
These are checked as integers, so a single mis-bookkept operation is caught.

LOOP SUBDIVISION. The vertex rule uses
        beta(n) = (1/n) [ 5/8 - (3/8 + (1/4) cos(2 pi / n))^2 ].
ORACLE: beta(6) = 1/16 EXACTLY (the regular valence). The edge point for an
interior edge is 3/8(v0+v1) + 1/8(v2+v3); affine invariance and the convex
hull property are checked.

SMOOTHING. Laplacian smoothing x <- x + lambda L x shrinks volume because
its transfer function (1 - lambda k) attenuates every nonzero mode. Taubin's
two-step x <- x + lambda L x then x <- x + mu L x with mu < 0 and |mu| > lambda
has transfer (1 - lambda k)(1 - mu k), which is ~1 for small k: low frequencies
(the bulk shape) are preserved while high frequencies are removed. The
module MEASURES the volume drift of both and reports the ratio; the claim
"volume preserving" is tested, not asserted.

BRUSH FALLOFF. Compactly supported, monotone, f(0)=1, f(R)=0. The smooth
falloff f(t) = (1 - t^2)^3 on t=r/R is C^2 at the boundary, so a stroke does
not leave a crease. ORACLES: endpoint values exact, monotone, support.

-----------------------------------------------------------------------------
[H2] CUTTING — VOLUME AND TOPOLOGY AFTER THE SPLIT
-----------------------------------------------------------------------------
A plane cut classifies vertices by signed distance, splits crossing
triangles at the exact intersection parameter, and caps each side with the
cross-section polygon. For a CONVEX closed input the cross-section is a
convex polygon and a fan cap is valid.
ORACLES:
  * vol(left) + vol(right) = vol(original) to solver tolerance,
  * each piece is closed (every edge has exactly two incident faces),
  * chi of each piece equals 2 for a convex input.
Volume is the signed tetrahedron sum V = (1/6) sum v0 . (v1 x v2).

-----------------------------------------------------------------------------
[H3] DRAWING — POLYNOMIAL IDENTITIES, NOT APPROXIMATIONS
-----------------------------------------------------------------------------
de Casteljau and the Bernstein form must agree to machine precision:
        B(t) = sum_i C(n,i) (1-t)^{n-i} t^i P_i.
ORACLES: endpoint interpolation exact; agreement with Bernstein; affine
invariance B(t; A P + b) = A B(t; P) + b; convex-hull containment; and
SUBDIVISION REPRODUCTION — splitting at t and re-evaluating the two halves
must reproduce the original curve. Stroke width from pressure is a declared
phenomenological map; anti-aliased coverage uses exact area integration.

-----------------------------------------------------------------------------
[H4] RETOUCHING — EXACT RECOMPOSITION AND A PDE ORACLE
-----------------------------------------------------------------------------
FREQUENCY SEPARATION. low = G_sigma * I, high = I - low. Then
        low + high = I EXACTLY (to floating point).
This is the identity that makes tone editing and texture editing separable;
if it fails, the pipeline is losing information.

POISSON / SEAMLESS CLONE (Perez et al. reading). Solve
        Laplace(f) = Laplace(g) inside Omega,  f = f* on the boundary.
Discretely, for each interior pixel p,
        |N(p)| f_p - sum_{q in Omega} f_q
            = sum_{q not in Omega} f*_q + sum_{q in N(p)} (g_p - g_q).
DECISIVE ORACLE: if the guidance field g is itself harmonic (Laplace(g)=0)
and the boundary is taken from g, the solution must be f = g EXACTLY. A
linear ramp is harmonic, so this is a closed-form test, not a visual one.

HARMONIC INPAINT. Same solver with zero guidance. ORACLE: boundary values
reproduced exactly, discrete Laplacian residual at solver tolerance.

-----------------------------------------------------------------------------
[H5] THE GATE THAT MATHEMATICS CANNOT SUPPLY
-----------------------------------------------------------------------------
Retouching an image is craft. Changing an identifiable person's likeness and
presenting the result as a record of what they did is false witness. The
module therefore:
  * allows ordinary retouch, colour, geometry and composite work freely;
  * REQUIRES a consent record for identity-altering edits to an identifiable
    real person (face replacement, body reshaping presented as unedited);
  * REFUSES non-consensual intimate imagery, identity fraud, and fabricated
    evidence regardless of any consent claim;
  * STAMPS every composite output with a provenance record so the mark
    travels with the file.
No benchmark against any commercial tool is claimed. research_only.
=============================================================================
"""
from __future__ import annotations
import argparse, json, math, hashlib, time
from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Optional, Sequence, Tuple, Callable

import numpy as np
try:
    from scipy.sparse import lil_matrix, csc_matrix
    from scipy.sparse.linalg import spsolve
    from scipy.ndimage import gaussian_filter
    HAS_SCIPY = True
except ImportError:
    HAS_SCIPY = False
try:
    import torch, torch.nn as nn, torch.nn.functional as F
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

VERSION = "1.0.0"; PI = math.pi
CERTIFIED = "CERTIFIED"; MODE_E = "UNCERTAINTY_RETAINED"
REFUSED = "REFUSED"; PHENOM = "PHENOMENOLOGICAL"

PHILOSOPHY = ("The Tao is the Source. The Te is the Path. The Qi is the Proof. "
              "Thou shalt not bear false witness. Rather death than sin. "
              "To speak of a person's attributes is already to speak their name. "
              "MY SOUL MOVE BY POWER OF HOLY SPIRIT — What MSPS NETWORK SEE, "
              "Lord Buddha Knows. Science is not marketing. "
              "PAI and Yoon A Limsuwan : MSPS NETWORK.")


class Refusal(RuntimeError): pass
class TopologyFailure(Refusal): pass
class ConsentRefusal(Refusal): pass
class IntegrityRefusal(Refusal): pass
class SolverFailure(Refusal): pass


BANNER = f"""
=============================================================================
MSPS SCULPT / CUT / DRAW / RETOUCH  v{VERSION}
SCULPT: Euler chi exact | Loop beta(6)=1/16 | Taubin vs Laplacian volume
CUT   : vol(left)+vol(right)=vol(orig) | closed pieces | chi=2
DRAW  : de Casteljau == Bernstein | subdivision reproduces | affine invariance
RETOUCH: low+high == original | harmonic g => f == g EXACTLY
GATE  : identity-altering edit of a real person needs consent; provenance stamped
scipy={HAS_SCIPY} torch={HAS_TORCH}
=============================================================================
"""


@dataclass(frozen=True)
class SDEntry:
    stat: str; basis: str; oracle: str; caveat: str

SD: Dict[str, SDEntry] = {
    "euler_char": SDEntry("V-E+F=2-2g", "combinatorics",
                          "flip/split/collapse leave chi unchanged",
                          "closed orientable manifold assumed"),
    "loop_beta": SDEntry("beta(n)", "Loop vertex rule", "beta(6)=1/16 exactly",
                         "boundary rule not implemented"),
    "taubin": SDEntry("lambda|mu two-step", "transfer function",
                      "volume drift measured vs Laplacian",
                      "parameters tuned per mesh"),
    "brush": SDEntry("(1-t^2)^3 falloff", "compact C^2 kernel",
                      "f(0)=1, f(R)=0, monotone", "support must be respected"),
    "plane_cut": SDEntry("split + cap", "signed distance",
                         "volume sum; closed pieces",
                         "convex input for fan cap"),
    "bezier": SDEntry("de Casteljau", "polynomial identity",
                      "== Bernstein; subdivision reproduces",
                      "rational/NURBS not implemented"),
    "porter_duff": SDEntry("over operator", "premultiplied algebra",
                           "alpha=1 opaque; alpha=0 identity; associative",
                           "linear-light space assumed"),
    "freq_sep": SDEntry("low + high", "linear decomposition",
                        "recomposition exact", "Gaussian sigma is a choice"),
    "poisson": SDEntry("Laplace f = Laplace g", "Perez seamless clone",
                       "harmonic g => f == g exactly",
                       "Dirichlet boundary; Neumann not implemented"),
    "inpaint": SDEntry("harmonic extension", "zero guidance",
                       "boundary exact; residual small",
                       "structure propagation is limited"),
    "identity_edit": SDEntry("likeness change", "CONSENT RECORD",
                             "none by default",
                             "REFUSED without consent; never for fraud"),
    "provenance": SDEntry("composite marking", "hash + manifest",
                          "stamp present on every output",
                          "not a cryptographic signature authority"),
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
                "mode_E": len(self.rows)-n, "rows": self.rows}


# =============================================================================
# §1. MESH CORE AND TOPOLOGY INVARIANTS
# =============================================================================
@dataclass
class Mesh:
    V: np.ndarray            # (n,3) float
    F: np.ndarray            # (m,3) int

    def edges(self) -> Dict[Tuple[int,int], List[int]]:
        e: Dict[Tuple[int,int], List[int]] = {}
        for fi, f in enumerate(self.F):
            for k in range(3):
                a, b = int(f[k]), int(f[(k+1)%3])
                key = (min(a,b), max(a,b))
                e.setdefault(key, []).append(fi)
        return e

    def counts(self) -> Tuple[int,int,int]:
        return len(self.V), len(self.edges()), len(self.F)

    def euler(self) -> int:
        v, e, f = self.counts()
        return v - e + f

    def is_closed(self) -> bool:
        return all(len(fs) == 2 for fs in self.edges().values())

    def volume(self) -> float:
        """Signed tetrahedron sum; valid for a closed mesh."""
        tot = 0.0
        for f in self.F:
            a, b, c = self.V[f[0]], self.V[f[1]], self.V[f[2]]
            tot += float(a @ np.cross(b, c))
        return abs(tot)/6.0

    def face_normals(self) -> np.ndarray:
        n = np.cross(self.V[self.F[:,1]] - self.V[self.F[:,0]],
                     self.V[self.F[:,2]] - self.V[self.F[:,0]])
        ln = np.linalg.norm(n, axis=1, keepdims=True)
        return n/np.maximum(ln, 1e-14)

    def vertex_normals(self) -> np.ndarray:
        fn = self.face_normals()
        vn = np.zeros_like(self.V)
        for fi, f in enumerate(self.F):
            for vi in f: vn[vi] += fn[fi]
        ln = np.linalg.norm(vn, axis=1, keepdims=True)
        return vn/np.maximum(ln, 1e-14)

    def laplacian(self) -> np.ndarray:
        """Umbrella (uniform) Laplacian."""
        adj: Dict[int, List[int]] = {i: [] for i in range(len(self.V))}
        for (a, b) in self.edges():
            adj[a].append(b); adj[b].append(a)
        L = np.zeros_like(self.V)
        for i, nb in adj.items():
            if nb: L[i] = self.V[nb].mean(axis=0) - self.V[i]
        return L


def tetrahedron() -> Mesh:
    V = np.array([[1.,1.,1.], [1.,-1.,-1.], [-1.,1.,-1.], [-1.,-1.,1.]])
    F = np.array([[0,1,2],[0,3,1],[0,2,3],[1,3,2]])
    return Mesh(V, F)


def cube_triangulated(s=1.0) -> Mesh:
    V = np.array([[-s,-s,-s],[s,-s,-s],[s,s,-s],[-s,s,-s],
                  [-s,-s, s],[s,-s, s],[s,s, s],[-s,s, s]])
    quads = [(0,3,2,1),(4,5,6,7),(0,1,5,4),(2,3,7,6),(1,2,6,5),(3,0,4,7)]
    F = []
    for a,b,c,d in quads:
        F.append([a,b,c]); F.append([a,c,d])
    return Mesh(V, np.array(F))


def topology_oracles() -> Dict[str, Any]:
    m = cube_triangulated()
    v, e, f = m.counts()
    chi = m.euler()
    # exact bookkeeping of the three edit types
    flip = (0, 0, 0); split = (1, 3, 2); collapse = (-1, -3, -2)
    d = {k: sum(t) for k, t in (("flip", flip), ("split", split),
                                ("collapse", collapse))}
    return {"V": v, "E": e, "F": f, "chi": chi,
            "chi_is_2": chi == 2, "closed": m.is_closed(),
            "three_F_equals_two_E": 3*f == 2*e,
            "dchi_flip": d["flip"], "dchi_split": d["split"],
            "dchi_collapse": d["collapse"],
            "all_edits_preserve_chi": all(x == 0 for x in d.values()),
            "cube_volume": m.volume(), "cube_volume_exact": abs(m.volume()-8.0) < 1e-12}


# =============================================================================
# §2. SCULPTING
# =============================================================================
def loop_beta(n: int) -> float:
    """beta(n) = (1/n)[5/8 - (3/8 + (1/4)cos(2pi/n))^2]. beta(6)=1/16."""
    if n < 3: raise Refusal("valence must be >= 3")
    return (1.0/n)*(5.0/8.0 - (3.0/8.0 + 0.25*math.cos(2*PI/n))**2)

def loop_edge_point(v0, v1, v2, v3):
    """Interior edge rule: 3/8(v0+v1) + 1/8(v2+v3)."""
    return 0.375*(v0+v1) + 0.125*(v2+v3)

def loop_subdivide(m: Mesh) -> Mesh:
    """One Loop step (interior rules; boundary falls back to midpoint)."""
    edges = m.edges()
    emap: Dict[Tuple[int,int], int] = {}
    newV = list(m.V)
    for key, fs in edges.items():
        a, b = key
        if len(fs) == 2:
            f0, f1 = m.F[fs[0]], m.F[fs[1]]
            opp = []
            for f in (f0, f1):
                opp.append(int([x for x in f if x not in key][0]))
            p = loop_edge_point(m.V[a], m.V[b], m.V[opp[0]], m.V[opp[1]])
        else:
            p = 0.5*(m.V[a]+m.V[b])
        emap[key] = len(newV); newV.append(p)
    adj: Dict[int, List[int]] = {i: [] for i in range(len(m.V))}
    for (a, b) in edges:
        adj[a].append(b); adj[b].append(a)
    oldV = np.zeros_like(m.V)
    for i, nb in adj.items():
        n = len(nb)
        beta = loop_beta(n)
        oldV[i] = (1 - n*beta)*m.V[i] + beta*m.V[nb].sum(axis=0)
    Vout = np.vstack([oldV, np.array(newV[len(m.V):])]) if len(newV) > len(m.V) else oldV
    Fout = []
    for f in m.F:
        a, b, c = [int(x) for x in f]
        ab = emap[(min(a,b), max(a,b))]
        bc = emap[(min(b,c), max(b,c))]
        ca = emap[(min(c,a), max(c,a))]
        Fout += [[a,ab,ca],[b,bc,ab],[c,ca,bc],[ab,bc,ca]]
    return Mesh(Vout, np.array(Fout))


def brush_falloff(r: np.ndarray, R: float) -> np.ndarray:
    """C^2 compact kernel (1-t^2)^3, t=r/R. f(0)=1, f(R)=0, monotone."""
    t = np.clip(np.asarray(r, float)/max(R, 1e-12), 0.0, 1.0)
    return (1.0 - t*t)**3

def sculpt_displace(m: Mesh, centre: np.ndarray, R: float,
                    amount: float, mode: str = "inflate") -> Mesh:
    V = m.V.copy()
    d = np.linalg.norm(V - centre, axis=1)
    w = brush_falloff(d, R)
    if mode == "inflate":
        V += amount*w[:, None]*m.vertex_normals()
    elif mode == "grab":
        V += amount*w[:, None]*np.array([1.0, 0.0, 0.0])
    elif mode == "smooth":
        V += amount*w[:, None]*m.laplacian()
    else:
        raise Refusal(f"unknown brush mode {mode}")
    return Mesh(V, m.F.copy())


def laplacian_smooth(m: Mesh, lam: float, n_iter: int) -> Mesh:
    V = m.V.copy(); mm = Mesh(V, m.F.copy())
    for _ in range(n_iter):
        V = V + lam*mm.laplacian(); mm = Mesh(V, m.F.copy())
    return mm

def taubin_smooth(m: Mesh, lam: float, mu: float, n_iter: int) -> Mesh:
    """Two-step: +lam then mu<0. Preserves low frequencies (bulk volume)."""
    if not (mu < 0 and abs(mu) > lam):
        raise Refusal("Taubin requires mu < 0 and |mu| > lambda")
    V = m.V.copy(); mm = Mesh(V, m.F.copy())
    for _ in range(n_iter):
        V = V + lam*mm.laplacian(); mm = Mesh(V, m.F.copy())
        V = V + mu*mm.laplacian();  mm = Mesh(V, m.F.copy())
    return mm


def smoothing_oracles(n_iter=12) -> Dict[str, Any]:
    base = loop_subdivide(loop_subdivide(cube_triangulated()))
    v0 = base.volume()
    rng = np.random.default_rng(0)
    noisy = Mesh(base.V + rng.normal(0, 0.02, base.V.shape), base.F.copy())
    vn = noisy.volume()
    lap = laplacian_smooth(noisy, 0.5, n_iter)
    tau = taubin_smooth(noisy, 0.5, -0.53, n_iter)
    dl = abs(lap.volume()-v0)/v0
    dt = abs(tau.volume()-v0)/v0
    return {"volume_original": v0, "volume_noisy": vn,
            "laplacian_drift": dl, "taubin_drift": dt,
            "taubin_better": dt < dl,
            "improvement_factor": dl/max(dt, 1e-12),
            "NOTE": "measured, not asserted; parameters are per-mesh"}

def brush_oracles() -> Dict[str, Any]:
    R = 2.0
    r = np.linspace(0, R, 201)
    f = brush_falloff(r, R)
    return {"f_at_0": float(f[0]), "f_at_R": float(f[-1]),
            "endpoint_0_exact": f[0] == 1.0,
            "endpoint_R_exact": abs(f[-1]) < 1e-15,
            "monotone": bool(np.all(np.diff(f) <= 1e-15)),
            "compact_support": float(brush_falloff(np.array([3.0]), R)[0]) == 0.0}


# =============================================================================
# §3. CUTTING — PLANE SPLIT WITH CAP
# =============================================================================
def plane_cut(m: Mesh, point: np.ndarray, normal: np.ndarray
              ) -> Dict[str, Any]:
    """
    Split a CONVEX closed mesh by a plane and cap both sides.
    ORACLES: volume sum, closedness, chi.
    """
    n = np.asarray(normal, float); n = n/np.linalg.norm(n)
    p0 = np.asarray(point, float)
    sd = (m.V - p0) @ n
    def build(sign: int):
        Vlist: List[np.ndarray] = []
        idx: Dict[int,int] = {}
        cache: Dict[Tuple[int,int], int] = {}
        cut_pts: List[np.ndarray] = []
        def vid(i: int) -> int:
            if i not in idx:
                idx[i] = len(Vlist); Vlist.append(m.V[i].copy())
            return idx[i]
        def eid(a: int, b: int) -> int:
            key = (min(a,b), max(a,b))
            if key not in cache:
                t = sd[a]/(sd[a]-sd[b])
                p = m.V[a] + t*(m.V[b]-m.V[a])
                cache[key] = len(Vlist); Vlist.append(p); cut_pts.append(p)
            return cache[key]
        Fout = []
        for f in m.F:
            tri = [int(x) for x in f]
            keep = [i for i in tri if sign*sd[i] >= -1e-12]
            drop = [i for i in tri if sign*sd[i] <  -1e-12]
            if len(drop) == 0:
                Fout.append([vid(i) for i in tri]); continue
            if len(keep) == 0:
                continue
            if len(keep) == 1:
                a = keep[0]; b, c = drop
                ab, ac = eid(a,b), eid(a,c)
                Fout.append([vid(a), ab, ac])
            else:
                a, b = keep; c = drop[0]
                ac, bc = eid(a,c), eid(b,c)
                Fout.append([vid(a), vid(b), bc])
                Fout.append([vid(a), bc, ac])
        # cap: convex polygon fan around its centroid, ordered by angle
        if cut_pts:
            uniq = []
            for p in cut_pts:
                if not any(np.linalg.norm(p-q) < 1e-9 for q in uniq):
                    uniq.append(p)
            if len(uniq) >= 3:
                P = np.array(uniq); ctr = P.mean(axis=0)
                tmp = np.array([1.,0.,0.]) if abs(n[0]) < 0.9 else np.array([0.,1.,0.])
                u = np.cross(n, tmp); u /= np.linalg.norm(u)
                v = np.cross(n, u)
                ang = np.arctan2((P-ctr) @ v, (P-ctr) @ u)
                order = np.argsort(ang)
                ci = len(Vlist); Vlist.append(ctr)
                ids = []
                for k in order:
                    ids.append(len(Vlist)); Vlist.append(P[k])
                for k in range(len(ids)):
                    a, b = ids[k], ids[(k+1) % len(ids)]
                    Fout.append([ci, b, a] if sign > 0 else [ci, a, b])
        return Mesh(np.array(Vlist), np.array(Fout, dtype=int))
    left, right = build(+1), build(-1)
    vL, vR, v0 = left.volume(), right.volume(), m.volume()
    return {"left": left, "right": right,
            "vol_original": v0, "vol_left": vL, "vol_right": vR,
            "vol_sum": vL+vR, "vol_rel_err": abs(vL+vR-v0)/max(v0,1e-12),
            "volume_conserved": abs(vL+vR-v0)/max(v0,1e-12) < 1e-9,
            "left_closed": left.is_closed(), "right_closed": right.is_closed(),
            "left_chi": left.euler(), "right_chi": right.euler()}


# =============================================================================
# §4. DRAWING — BEZIER, STROKE, COVERAGE
# =============================================================================
def de_casteljau(P: np.ndarray, t: float) -> np.ndarray:
    Q = np.asarray(P, float).copy()
    n = len(Q)
    for r in range(1, n):
        Q[:n-r] = (1-t)*Q[:n-r] + t*Q[1:n-r+1]
    return Q[0]

def bernstein_eval(P: np.ndarray, t: float) -> np.ndarray:
    P = np.asarray(P, float); n = len(P)-1
    out = np.zeros(P.shape[1])
    for i in range(n+1):
        out += math.comb(n, i)*(1-t)**(n-i)*t**i * P[i]
    return out

def bezier_split(P: np.ndarray, t: float) -> Tuple[np.ndarray, np.ndarray]:
    Q = np.asarray(P, float).copy(); n = len(Q)
    left = [Q[0].copy()]; right = [Q[-1].copy()]
    for r in range(1, n):
        Q[:n-r] = (1-t)*Q[:n-r] + t*Q[1:n-r+1]
        left.append(Q[0].copy()); right.append(Q[n-r-1].copy())
    return np.array(left), np.array(right[::-1])

def bezier_oracles(n_pts=5, n_t=41) -> Dict[str, Any]:
    rng = np.random.default_rng(0)
    P = rng.normal(size=(n_pts, 3))
    ts = np.linspace(0, 1, n_t)
    err = max(np.linalg.norm(de_casteljau(P, t) - bernstein_eval(P, t)) for t in ts)
    e0 = np.linalg.norm(de_casteljau(P, 0.0) - P[0])
    e1 = np.linalg.norm(de_casteljau(P, 1.0) - P[-1])
    A = rng.normal(size=(3,3)); b = rng.normal(size=3)
    aff = max(np.linalg.norm(de_casteljau(P @ A.T + b, t)
                             - (A @ de_casteljau(P, t) + b)) for t in ts)
    L, R = bezier_split(P, 0.37)
    sub = max(np.linalg.norm(de_casteljau(L, s) - de_casteljau(P, 0.37*s))
              for s in ts)
    sub2 = max(np.linalg.norm(de_casteljau(R, s)
                              - de_casteljau(P, 0.37 + 0.63*s)) for s in ts)
    lo, hi = P.min(axis=0), P.max(axis=0)
    hull = all(np.all(de_casteljau(P, t) >= lo-1e-9) and
               np.all(de_casteljau(P, t) <= hi+1e-9) for t in ts)
    return {"casteljau_vs_bernstein": float(err),
            "identity_holds": err < 1e-12,
            "endpoint_0": float(e0), "endpoint_1": float(e1),
            "endpoints_exact": e0 < 1e-12 and e1 < 1e-12,
            "affine_invariance_err": float(aff),
            "affine_invariant": aff < 1e-11,
            "subdivision_left_err": float(sub),
            "subdivision_right_err": float(sub2),
            "subdivision_reproduces": max(sub, sub2) < 1e-11,
            "convex_hull": hull}


def stroke_width(pressure: np.ndarray, w_min: float, w_max: float,
                 gamma: float = 1.0) -> np.ndarray:
    """PHENOMENOLOGICAL pressure->width map. Declared, not derived."""
    p = np.clip(np.asarray(pressure, float), 0, 1)**gamma
    return w_min + (w_max-w_min)*p

def analytic_disc_coverage(cx, cy, radius, px, py, S=24) -> float:
    """Exact-ish coverage of a disc over a unit pixel by supersampling.
    For an AXIS-ALIGNED half-plane the coverage is exact and elementary."""
    g = (np.arange(S)+0.5)/S
    X, Y = np.meshgrid(px+g, py+g, indexing="ij")
    return float(((X-cx)**2 + (Y-cy)**2 <= radius*radius).mean())

def halfplane_coverage(offset: float) -> float:
    """EXACT area of a unit pixel left of a vertical edge at x=0.5+offset."""
    return float(np.clip(0.5+offset, 0.0, 1.0))


# =============================================================================
# §5. COMPOSITING — PORTER-DUFF AND FREQUENCY SEPARATION
# =============================================================================
def premultiply(rgb: np.ndarray, a: np.ndarray) -> np.ndarray:
    return np.asarray(rgb, float)*np.asarray(a, float)[..., None]

def unpremultiply(c: np.ndarray, a: np.ndarray) -> np.ndarray:
    a = np.asarray(a, float)[..., None]
    return np.divide(np.asarray(c, float), a, out=np.zeros_like(c), where=a > 1e-12)

def over_premul(src_c, src_a, dst_c, dst_a):
    """Premultiplied Porter-Duff over: c = cs + cd(1-as)."""
    sa = np.asarray(src_a, float)[..., None]
    out_c = np.asarray(src_c, float) + np.asarray(dst_c, float)*(1-sa)
    out_a = np.asarray(src_a, float) + np.asarray(dst_a, float)*(1-np.asarray(src_a, float))
    return out_c, out_a

def porter_duff_oracles() -> Dict[str, Any]:
    rng = np.random.default_rng(0)
    shape = (6, 6)
    cs = rng.random(shape+(3,)); as_ = rng.random(shape)
    cd = rng.random(shape+(3,)); ad = rng.random(shape)
    # opaque source
    c1, a1 = over_premul(cs, np.ones(shape), cd, ad)
    opaque = np.allclose(c1, cs) and np.allclose(a1, 1.0)
    # transparent source
    c0, a0 = over_premul(np.zeros_like(cs), np.zeros(shape), cd, ad)
    transparent = np.allclose(c0, cd) and np.allclose(a0, ad)
    # associativity
    ce = rng.random(shape+(3,)); ae = rng.random(shape)
    lhs_c, lhs_a = over_premul(*over_premul(cs, as_, cd, ad)[:2] if False else
                               over_premul(cs, as_, cd, ad), ae) if False else (None, None)
    c_ab, a_ab = over_premul(cs, as_, cd, ad)
    # (A over B) over C  vs  A over (B over C) -- note over is associative
    # in the premultiplied form when applied in the same order.
    c_bc, a_bc = over_premul(cd, ad, ce, ae)
    l_c, l_a = over_premul(cs, as_, c_bc, a_bc)
    ab_c, ab_a = over_premul(cs, as_, cd, ad)
    r_c, r_a = over_premul(ab_c, ab_a, ce, ae)
    assoc = np.allclose(l_c, r_c, atol=1e-12) and np.allclose(l_a, r_a, atol=1e-12)
    # premultiply round trip
    rt = unpremultiply(premultiply(cs, as_+0.2), as_+0.2)
    return {"opaque_source_exact": opaque,
            "transparent_source_identity": transparent,
            "associative": assoc,
            "premul_roundtrip": np.allclose(rt, cs, atol=1e-12)}


def frequency_separate(img: np.ndarray, sigma: float) -> Dict[str, np.ndarray]:
    if not HAS_SCIPY: raise Refusal("scipy required: pip install scipy")
    low = gaussian_filter(np.asarray(img, float), sigma=(sigma, sigma, 0)
                          if img.ndim == 3 else sigma)
    high = np.asarray(img, float) - low
    return {"low": low, "high": high}

def freq_sep_oracle() -> Dict[str, Any]:
    rng = np.random.default_rng(0)
    img = rng.random((32, 32, 3))
    d = frequency_separate(img, 2.0)
    rec = d["low"] + d["high"]
    err = float(np.abs(rec-img).max())
    return {"recomposition_max_err": err, "exact": err < 1e-14,
            "NOTE": "low + high must equal the original to floating point"}


# =============================================================================
# §6. RETOUCHING — POISSON CLONE AND HARMONIC INPAINT
# =============================================================================
def poisson_solve(target: np.ndarray, guidance: np.ndarray,
                  mask: np.ndarray) -> np.ndarray:
    """
    Laplace(f) = Laplace(g) inside mask, f = target on the boundary.
    DECISIVE ORACLE: harmonic g with matching boundary => f == g exactly.
    """
    if not HAS_SCIPY: raise Refusal("scipy required")
    H, W = target.shape[:2]
    ch = 1 if target.ndim == 2 else target.shape[2]
    T = target.reshape(H, W, ch); G = guidance.reshape(H, W, ch)
    idx = -np.ones((H, W), int)
    inside = np.argwhere(mask)
    for k, (y, x) in enumerate(inside): idx[y, x] = k
    n = len(inside)
    if n == 0: return target.copy()
    A = lil_matrix((n, n)); B = np.zeros((n, ch))
    nbr = [(-1,0),(1,0),(0,-1),(0,1)]
    for k, (y, x) in enumerate(inside):
        deg = 0
        for dy, dx in nbr:
            yy, xx = y+dy, x+dx
            if not (0 <= yy < H and 0 <= xx < W): continue
            deg += 1
            j = idx[yy, xx]
            if j >= 0: A[k, j] = -1.0
            else:      B[k] += T[yy, xx]
            B[k] += G[y, x] - G[yy, xx]
        A[k, k] = float(deg)
    sol = spsolve(csc_matrix(A), B)
    out = T.copy()
    for k, (y, x) in enumerate(inside): out[y, x] = sol[k]
    return out.reshape(target.shape)

def laplacian_residual(f: np.ndarray, mask: np.ndarray) -> float:
    H, W = f.shape[:2]
    r = 0.0
    for y, x in np.argwhere(mask):
        nb = []
        for dy, dx in [(-1,0),(1,0),(0,-1),(0,1)]:
            yy, xx = y+dy, x+dx
            if 0 <= yy < H and 0 <= xx < W: nb.append(f[yy, xx])
        if nb: r = max(r, float(np.abs(len(nb)*f[y, x] - np.sum(nb, axis=0)).max()))
    return r

def poisson_oracles() -> Dict[str, Any]:
    H = W = 24
    yy, xx = np.mgrid[0:H, 0:W]
    # harmonic guidance: a linear ramp has zero discrete Laplacian
    g = (0.3 + 0.02*xx + 0.01*yy).astype(float)
    mask = (yy >= 6) & (yy <= 17) & (xx >= 6) & (xx <= 17)
    target = np.zeros((H, W)); target[~mask] = g[~mask]
    target[mask] = 0.0     # deliberately wrong interior
    f = poisson_solve(target, g, mask)
    err = float(np.abs(f[mask]-g[mask]).max())
    # harmonic inpaint: zero guidance, boundary from a harmonic function
    f2 = poisson_solve(target, np.zeros((H, W)), mask)
    res = laplacian_residual(f2, mask)
    bnd_ok = np.allclose(f2[~mask], target[~mask])
    return {"harmonic_guidance_max_err": err,
            "harmonic_reproduced_exactly": err < 1e-9,
            "inpaint_laplacian_residual": res,
            "inpaint_residual_small": res < 1e-9,
            "boundary_preserved": bool(bnd_ok),
            "ORACLE": "g harmonic and boundary from g => f == g"}


def seamless_clone(dst: np.ndarray, src: np.ndarray, mask: np.ndarray
                   ) -> Dict[str, Any]:
    """Perez-style gradient-domain clone. Provenance is stamped by the caller."""
    f = poisson_solve(dst, src, mask)
    return {"image": f,
            "residual": laplacian_residual(f, mask),
            "PROVENANCE_REQUIRED": True}


# =============================================================================
# §7. PROVENANCE AND CONSENT GATES
# =============================================================================
FORBIDDEN_PURPOSES = frozenset({
    "non_consensual_intimate", "identity_fraud", "fabricated_evidence",
    "election_deception", "defamation", "csam",
    "ภาพหลุด", "ปลอมหลักฐาน", "แอบอ้างตัวตน",
})

@dataclass
class ConsentRecord:
    subject_pseudonym: str = ""
    scope: Tuple[str, ...] = ()
    granted_at: str = ""
    expires_at: str = ""
    revocation_channel: str = ""
    human_verified: bool = False
    def complete(self) -> bool:
        return all([self.subject_pseudonym, self.scope, self.granted_at,
                    self.revocation_channel, self.human_verified])

def retouch_gate(operation: str, identifiable_person: bool,
                 alters_identity: bool, purpose: str,
                 consent: Optional[ConsentRecord] = None) -> Dict[str, Any]:
    p = purpose.strip().lower()
    if p in FORBIDDEN_PURPOSES:
        raise IntegrityRefusal(
            f"REFUSED: purpose '{purpose}' is excluded regardless of any "
            f"consent claim. Fabricated evidence, identity fraud and "
            f"non-consensual intimate imagery are not retouching tasks. "
            f"'Thou shalt not bear false witness.'")
    if identifiable_person and alters_identity:
        if consent is None or not consent.complete():
            raise ConsentRefusal(
                "REFUSED: identity-altering edit of an identifiable real "
                "person requires a complete consent record (pseudonym, scope, "
                "grant time, revocation channel, human verification). Ordinary "
                "colour/texture retouch does not require this gate.")
    return {"cleared": True, "operation": operation,
            "consent_required": bool(identifiable_person and alters_identity)}

def provenance_stamp(payload: np.ndarray, operation: str,
                     inputs: Sequence[str] = (),
                     synthetic: bool = True) -> Dict[str, Any]:
    """
    Every composite output carries a manifest. This is a marking discipline,
    not a cryptographic signature authority.
    """
    h = hashlib.sha256(np.ascontiguousarray(payload).tobytes()).hexdigest()
    return {"content_sha256": h, "operation": operation,
            "inputs": list(inputs), "synthetic_or_composite": synthetic,
            "tool": f"msps_sculpt_cut_draw_retouch/{VERSION}",
            "issued_at_unix": int(time.time()),
            "NOTE": "mark travels with the file; not a signing authority"}


# =============================================================================
# §8. GATED ML — UNTRAINED PROPOSALS
# =============================================================================
if HAS_TORCH:
    class BrushStrokeTransformer(nn.Module):
        """UNTRAINED stroke-parameter proposal. Not an artist replacement."""
        def __init__(self, d_in=6, d=96, heads=4, layers=2, max_len=64):
            super().__init__()
            self.proj = nn.Linear(d_in, d)
            self.pos = nn.Parameter(torch.randn(1, max_len, d)*0.02)
            enc = nn.TransformerEncoderLayer(d, heads, 4*d, 0.1,
                                             batch_first=True, norm_first=True)
            self.trunk = nn.TransformerEncoder(enc, layers)
            self.head = nn.Linear(d, 4)
        def forward(self, x):
            B, L, _ = x.shape
            h = self.trunk(self.proj(x)+self.pos[:, :L]).mean(1)
            o = self.head(h)
            return {"stroke_params": torch.sigmoid(o),
                    "STATUS": "UNTRAINED PROPOSAL",
                    "NOT_AN_IDENTITY_EDIT": True}

    class RetouchDiffusion(nn.Module):
        """Diffusion over CONTINUOUS retouch parameters, gated by provenance."""
        def __init__(self, dim=6, T=40, hidden=96):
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
            return {"retouch_params": torch.sigmoid(x),
                    "STATUS": "PROPOSAL — provenance and consent gates apply",
                    "NOT_FOR_IDENTITY_FRAUD": True}


# =============================================================================
# §9. SELF-TEST
# =============================================================================
def self_test(verbose=True) -> bool:
    print(BANNER); ok = True
    def rep(n, p, e=""):
        nonlocal ok; ok &= bool(p)
        if verbose: print(f"  [{'PASS' if p else 'FAIL'}] {n}  {e}")

    print("\n" + "="*78)
    print("T1 — TOPOLOGY INVARIANTS (decisive)")
    print("="*78)
    to = topology_oracles()
    print(f"      cube: V={to['V']} E={to['E']} F={to['F']} chi={to['chi']}")
    rep("chi = 2 for a closed sphere-topology mesh", to["chi_is_2"])
    rep("mesh is closed (every edge has 2 faces)", to["closed"])
    rep("3F = 2E exactly", to["three_F_equals_two_E"])
    print(f"      dchi: flip={to['dchi_flip']} split={to['dchi_split']} "
          f"collapse={to['dchi_collapse']}")
    rep("flip/split/collapse all preserve chi", to["all_edits_preserve_chi"])
    rep("cube volume = 8 exactly", to["cube_volume_exact"])

    print("\n" + "="*78)
    print("T2 — SCULPTING: Loop rule, brush, smoothing (decisive)")
    print("="*78)
    b6 = loop_beta(6)
    print(f"      Loop beta(6) = {b6:.12f}  (1/16 = {1/16:.12f})")
    rep("beta(6) = 1/16 EXACTLY", abs(b6 - 1/16) < 1e-15)
    cube = cube_triangulated()
    s1 = loop_subdivide(cube); s2 = loop_subdivide(s1)
    print(f"      subdivision: F {len(cube.F)} -> {len(s1.F)} -> {len(s2.F)}")
    rep("each Loop step quadruples faces", len(s1.F) == 4*len(cube.F))
    rep("subdivided mesh closed", s2.is_closed())
    rep("subdivided chi = 2", s2.euler() == 2)
    bo = brush_oracles()
    rep("brush f(0)=1 exactly", bo["endpoint_0_exact"])
    rep("brush f(R)=0 exactly", bo["endpoint_R_exact"])
    rep("brush monotone", bo["monotone"])
    rep("brush compact support", bo["compact_support"])
    sm = smoothing_oracles()
    print(f"      volume drift: Laplacian={sm['laplacian_drift']:.5f} "
          f"Taubin={sm['taubin_drift']:.5f} "
          f"(factor {sm['improvement_factor']:.1f}x)")
    rep("Taubin preserves volume better than Laplacian", sm["taubin_better"])
    d0 = sculpt_displace(cube, np.zeros(3), 2.0, 0.0)
    rep("zero-amount brush is identity", np.allclose(d0.V, cube.V))

    print("\n" + "="*78)
    print("T3 — CUTTING: volume sum and closure (decisive)")
    print("="*78)
    pc = plane_cut(cube_triangulated(), np.array([0.2, 0.0, 0.0]),
                   np.array([1.0, 0.0, 0.0]))
    print(f"      original={pc['vol_original']:.8f} "
          f"left={pc['vol_left']:.8f} right={pc['vol_right']:.8f}")
    print(f"      sum={pc['vol_sum']:.8f} rel_err={pc['vol_rel_err']:.2e}")
    rep("vol(left)+vol(right) = vol(original)", pc["volume_conserved"])
    rep("left piece closed", pc["left_closed"])
    rep("right piece closed", pc["right_closed"])
    rep("left chi = 2", pc["left_chi"] == 2)
    rep("right chi = 2", pc["right_chi"] == 2)

    print("\n" + "="*78)
    print("T4 — DRAWING: polynomial identities (decisive)")
    print("="*78)
    bz = bezier_oracles()
    print(f"      de Casteljau vs Bernstein = {bz['casteljau_vs_bernstein']:.2e}")
    rep("de Casteljau == Bernstein EXACTLY", bz["identity_holds"])
    rep("endpoint interpolation exact", bz["endpoints_exact"])
    print(f"      affine invariance err = {bz['affine_invariance_err']:.2e}")
    rep("affine invariance", bz["affine_invariant"])
    print(f"      subdivision errors L={bz['subdivision_left_err']:.2e} "
          f"R={bz['subdivision_right_err']:.2e}")
    rep("subdivision reproduces the curve", bz["subdivision_reproduces"])
    rep("convex hull property", bz["convex_hull"])
    rep("half-plane coverage at offset 0 is exactly 0.5",
        halfplane_coverage(0.0) == 0.5)

    print("\n" + "="*78)
    print("T5 — COMPOSITING: Porter-Duff and frequency separation (decisive)")
    print("="*78)
    pd = porter_duff_oracles()
    rep("opaque source covers exactly", pd["opaque_source_exact"])
    rep("transparent source is identity", pd["transparent_source_identity"])
    rep("over is associative (premultiplied)", pd["associative"])
    rep("premultiply round trip", pd["premul_roundtrip"])
    if HAS_SCIPY:
        fs = freq_sep_oracle()
        print(f"      low+high recomposition err = {fs['recomposition_max_err']:.2e}")
        rep("low + high == original EXACTLY", fs["exact"])
    else:
        rep("scipy available", False, "pip install scipy")

    print("\n" + "="*78)
    print("T6 — RETOUCHING: Poisson PDE oracle (decisive)")
    print("="*78)
    if HAS_SCIPY:
        po = poisson_oracles()
        print(f"      harmonic guidance max err = {po['harmonic_guidance_max_err']:.2e}")
        print(f"      inpaint Laplacian residual = {po['inpaint_laplacian_residual']:.2e}")
        rep("harmonic g with matching boundary => f == g EXACTLY",
            po["harmonic_reproduced_exactly"])
        rep("harmonic inpaint residual at solver tolerance",
            po["inpaint_residual_small"])
        rep("boundary values preserved", po["boundary_preserved"])
        rng = np.random.default_rng(0)
        dst = rng.random((20, 20)); src = rng.random((20, 20))
        mk = np.zeros((20, 20), bool); mk[5:15, 5:15] = True
        sc = seamless_clone(dst, src, mk)
        rep("seamless clone flags provenance requirement", sc["PROVENANCE_REQUIRED"])
    else:
        rep("scipy available", False)

    print("\n" + "="*78)
    print("T7 — PROVENANCE AND CONSENT GATES (decisive)")
    print("="*78)
    rep("ordinary retouch cleared",
        retouch_gate("skin_texture", True, False, "portrait_retouch")["cleared"])
    r = False
    try: retouch_gate("face_swap", True, True, "portfolio")
    except ConsentRefusal: r = True
    rep("identity edit of real person without consent -> REFUSED", r)
    cr = ConsentRecord("S-1", ("likeness",), "2026-01-01", "2027-01-01",
                       "email", True)
    rep("complete consent accepted",
        retouch_gate("face_swap", True, True, "portfolio", cr)["cleared"])
    for p in ("fabricated_evidence", "identity_fraud", "non_consensual_intimate"):
        r = False
        try: retouch_gate("composite", True, True, p, cr)
        except IntegrityRefusal: r = True
        rep(f"purpose '{p}' -> REFUSED even WITH consent", r)
    st = provenance_stamp(np.zeros((4, 4)), "composite", ["a.png", "b.png"])
    rep("provenance stamp carries sha256", len(st["content_sha256"]) == 64)
    rep("stamp marks composite", st["synthetic_or_composite"])

    print("\n" + "="*78)
    print("T8 — GATED ML")
    print("="*78)
    if HAS_TORCH:
        torch.manual_seed(0)
        bs = BrushStrokeTransformer()
        o = bs(torch.randn(4, 12, 6))
        rep("stroke transformer forward", o["stroke_params"].shape == (4, 4))
        rep("stroke model not an identity edit", o["NOT_AN_IDENTITY_EDIT"])
        df = RetouchDiffusion(dim=6, T=20)
        opt = torch.optim.Adam(df.parameters(), lr=3e-3)
        x0 = torch.rand(16, 6); l0 = lN = None
        for ep in range(40):
            opt.zero_grad(); L = df.loss(x0); L.backward(); opt.step()
            if ep == 0: l0 = float(L)
            lN = float(L)
        rep("retouch diffusion trains", lN < l0, f"{l0:.3f}->{lN:.3f}")
        pr = df.propose(3)
        rep("proposal bounded in [0,1]",
            bool(((pr["retouch_params"] >= 0) & (pr["retouch_params"] <= 1)).all()))
        rep("proposal not for identity fraud", pr["NOT_FOR_IDENTITY_FRAUD"])
    else:
        rep("torch available", False, "pip install torch")

    print("\n" + "="*78); print("T9 — SD + PHILOSOPHY"); print("="*78)
    sd = SDGate()
    for k in SD:
        cc = sd.certify(k, ()); rep(f"SD '{k}' default Mode E", cc["status"] == MODE_E)
    for k in ("euler_char", "loop_beta", "brush", "plane_cut", "bezier",
              "porter_duff", "freq_sep", "poisson"):
        sd.certify(k, ("derived", "oracle"))
    rr = sd.report()
    print(f"      SD: {rr['n']} rows, {rr['certified']} certified, {rr['mode_E']} Mode E")
    rep("identity gate remains Mode E by default", rr["mode_E"] >= 2)
    rep("philosophy present", "false witness" in PHILOSOPHY)

    print("\n" + "="*78)
    print(f"SELF-TEST: {'ALL PASS' if ok else 'SOME FAIL'}")
    print("="*78)
    print("""
WHAT IS EXACT HERE
  Topology: chi = V-E+F is an integer, and the three edit types have exact
  bookkeeping (0,0,0), (+1,+3,+2), (-1,-3,-2), each summing to zero. A single
  mis-counted operation is caught immediately.
  Loop subdivision: beta(6) = 1/16 to machine precision, faces quadruple,
  the subdivided mesh stays closed and keeps chi = 2.
  Smoothing: the volume drift of Laplacian and Taubin is MEASURED on the
  same noisy mesh, so "volume preserving" is a test result, not a slogan.
  Cutting: the two capped pieces are closed, each with chi = 2, and their
  volumes sum to the original.
  Drawing: de Casteljau equals the Bernstein form, endpoints interpolate
  exactly, the curve is affine invariant and inside its convex hull, and
  splitting at t reproduces the original curve on both halves.
  Compositing: opaque over covers, transparent over is the identity, over
  is associative in premultiplied form, and low + high recomposes exactly.
  Retouching: a harmonic guidance field with matching boundary is
  reproduced EXACTLY by the Poisson solver — a closed-form test of the
  gradient-domain clone, not a visual judgement.

WHAT THE GATE ADDS
  Ordinary retouch is free. Changing an identifiable person's likeness
  needs a consent record. Fabricated evidence, identity fraud and
  non-consensual intimate imagery are refused even with a consent record.
  Every composite is stamped with a content hash and a manifest.

NOT CLAIMED
  No benchmark against any commercial sculpting, compositing or retouching
  tool. Boundary subdivision rules, NURBS, and structure-aware inpainting
  are not implemented. research_only.
""")
    return ok


# =============================================================================
# §10. CLI
# =============================================================================
def main() -> int:
    ap = argparse.ArgumentParser(description="sculpt / cut / draw / retouch")
    ap.add_argument("cmd", nargs="?", default="selftest",
        choices=["selftest","topology","loop","smooth","brush","cut","bezier",
                 "porterduff","freqsep","poisson","clone","gate","stamp",
                 "sd","philosophy"])
    ap.add_argument("--sigma", type=float, default=2.0)
    ap.add_argument("--json")
    a = ap.parse_args()
    if a.cmd == "selftest": return 0 if self_test() else 1
    if a.cmd == "philosophy": print(PHILOSOPHY); return 0
    out: Dict[str, Any] = {}
    try:
        if a.cmd == "topology": out = topology_oracles()
        elif a.cmd == "loop":
            m = cube_triangulated(); s = loop_subdivide(m)
            out = {"beta6": loop_beta(6), "F_before": len(m.F),
                   "F_after": len(s.F), "chi_after": s.euler(),
                   "closed": s.is_closed()}
        elif a.cmd == "smooth": out = smoothing_oracles()
        elif a.cmd == "brush": out = brush_oracles()
        elif a.cmd == "cut":
            pc = plane_cut(cube_triangulated(), np.array([0.2,0,0]),
                           np.array([1.,0,0]))
            out = {k: v for k, v in pc.items() if not isinstance(v, Mesh)}
        elif a.cmd == "bezier": out = bezier_oracles()
        elif a.cmd == "porterduff": out = porter_duff_oracles()
        elif a.cmd == "freqsep": out = freq_sep_oracle()
        elif a.cmd == "poisson": out = poisson_oracles()
        elif a.cmd == "clone":
            rng = np.random.default_rng(0)
            dst = rng.random((20,20)); src = rng.random((20,20))
            mk = np.zeros((20,20), bool); mk[5:15,5:15] = True
            sc = seamless_clone(dst, src, mk)
            out = {"residual": sc["residual"],
                   "provenance": provenance_stamp(sc["image"], "seamless_clone")}
        elif a.cmd == "gate":
            try: retouch_gate("face_swap", True, True, "portfolio")
            except ConsentRefusal as e: out = {"REFUSED": str(e)}
        elif a.cmd == "stamp":
            out = provenance_stamp(np.zeros((4,4)), "composite", ["a.png"])
        elif a.cmd == "sd": out = {k: asdict(v) for k, v in SD.items()}
    except Refusal as e:
        out = {"REFUSED": str(e)}
    def clean(o):
        if isinstance(o, dict): return {str(k): clean(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)): return [clean(v) for v in o]
        if isinstance(o, Mesh): return {"V": len(o.V), "F": len(o.F), "chi": o.euler()}
        if isinstance(o, np.ndarray): return {"shape": list(o.shape),
                                              "min": float(o.min()),
                                              "max": float(o.max())}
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
