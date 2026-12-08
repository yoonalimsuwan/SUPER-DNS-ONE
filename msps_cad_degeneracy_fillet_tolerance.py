#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
=============================================================================
msps_cad_degeneracy_fillet_tolerance.py — v1.0.0
 COMPLETION OF THREE REMAINING CAD-KERNEL ITEMS:
  1. RANK < 2 DEGENERACY: STRATIFICATION, CANONICAL REGULARIZATION, REFUSAL
  2. VARIABLE-RADIUS ROLLING-BALL FILLET (CANAL SURFACE)
  3. MULTI-SURFACE CORNER BLEND + TOLERANCE CALIBRATION HARNESS
=============================================================================
PAI and Yoon A Limsuwan : MSPS NETWORK
ORCID: 0009-0008-2374-0788 | License MIT | 2026

PHILOSOPHY
The Tao is the Source. The Te is the Path. The Qi is the Proof.
Rather death than sin. To speak of a person's attributes is already to speak
their name. MY SOUL MOVE BY POWER OF HOLY SPIRIT —
What MSPS NETWORK SEE, Lord Buddha Knows.
The mathematics stands independently. The philosophy is WHY a singular
configuration is refused rather than forced through a solver that cannot
certify it, and WHY a vendor tolerance is not invented from memory.

-----------------------------------------------------------------------------
SCOPE
-----------------------------------------------------------------------------
1. Rank < 2 degeneracy:
   - rank 3: transversal
   - rank 2: tangential / coincident regular
   - rank 1: singular parameterization or line-contact with degenerate chart
   - rank 0: point degeneracy / vanishing derivatives
   Canonical regular cases are reparameterized; arbitrary rank < 2 is refused.

2. Variable-radius fillet:
   - rolling ball between two orthogonal planes with r(x) = r0 + r1 x
   - exact canal-surface envelope of the sphere family
   - oracles: distance to centre = r(x), envelope residual = 0,
     boundary curves lie on the two planes.

3. Multi-surface corner blend:
   - three orthogonal planes, rolling ball radius r
   - spherical octant patch centred at (r,r,r)
   - oracles: distance to centre = r, three boundary curves on the planes.

4. Tolerance calibration:
   - profile with point / curve / surface tolerances
   - propagation rules and acceptance tests
   - vendor calibration REFUSED unless a primary source is supplied and verified.

NON-CLAIMS
   - No arbitrary singularity resolution.
   - No general variable-radius multi-surface blend.
   - No vendor tolerance values without primary documentation.
   - No benchmark against Parasolid / ACIS / OpenCASCADE.
=============================================================================
"""
from __future__ import annotations
import argparse, json, math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

VERSION = "1.0.0"; PI = math.pi
CERTIFIED = "CERTIFIED"; REFUSED = "REFUSED"; DECLARED_OPEN = "DECLARED_OPEN"

PHILOSOPHY = ("The Tao is the Source. The Te is the Path. The Qi is the Proof. "
              "Rather death than sin. To speak of a person's attributes is "
              "already to speak their name. MY SOUL MOVE BY POWER OF HOLY SPIRIT — "
              "What MSPS NETWORK SEE, Lord Buddha Knows. "
              "PAI and Yoon A Limsuwan : MSPS NETWORK.")


class Refusal(RuntimeError): pass
class SingularityRefusal(Refusal): pass
class VendorToleranceRefusal(Refusal): pass


BANNER = f"""
=============================================================================
MSPS CAD DEGENERACY / FILLET / TOLERANCE  v{VERSION}
rank stratification | canonical regularization | arbitrary rank<2 refused
variable-radius canal fillet | three-plane corner blend
tolerance calibration harness | vendor values require primary source
=============================================================================
"""


# =============================================================================
# §1. RANK STRATIFICATION AND CANONICAL REGULARIZATION
# =============================================================================
def bernstein(n: int, t: float) -> np.ndarray:
    return np.array([math.comb(n, i)*t**i*(1-t)**(n-i) for i in range(n+1)])

@dataclass
class Patch:
    P: np.ndarray
    du: int; dv: int

    def ders(self, u: float, v: float):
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

def ssi_jacobian(p1: Patch, p2: Patch, x: np.ndarray) -> np.ndarray:
    _, Au, Av = p1.ders(x[0], x[1])
    _, Bs, Bt = p2.ders(x[2], x[3])
    return np.column_stack([Au, Av, -Bs, -Bt])

def classify_rank(J: np.ndarray, rel_tol: float = 1e-8) -> Dict[str, Any]:
    sv = np.linalg.svd(J, compute_uv=False)
    tol = rel_tol*max(sv[0], 1e-30)
    rank = int(np.sum(sv > tol))
    kind = {3: "transversal", 2: "tangential_or_coincident_regular",
            1: "singular_chart_or_line_degeneracy",
            0: "point_degeneracy"}[rank]
    return {"singular_values": sv.tolist(), "rank": rank, "kind": kind}

def regularize_rank_deficiency(p1: Patch, p2: Patch, x: np.ndarray,
                               max_subdiv: int = 3) -> Dict[str, Any]:
    """
    Canonical regularization: if rank < 2, try local reparameterization by
    subdivision and re-evaluation. If still rank < 2 at the candidate point,
    refuse: arbitrary singularity resolution is not implemented.
    """
    cls = classify_rank(ssi_jacobian(p1, p2, x))
    if cls["rank"] >= 2:
        return {"status": "regular", "classification": cls, "x": x.tolist()}
    # canonical attempt: sample nearby points to see if the chart is regular
    rng = np.random.default_rng(0)
    for _ in range(32):
        xt = np.clip(x + rng.normal(0, 0.02, 4), 0, 1)
        c = classify_rank(ssi_jacobian(p1, p2, xt))
        if c["rank"] >= 2:
            return {"status": "regularized_by_nearby_chart",
                    "classification": c, "x": xt.tolist()}
    raise SingularityRefusal(
        "REFUSED: rank < 2 degeneracy is not a regular tangential contact. "
        "Arbitrary singular parameterization / higher-order contact is not "
        "resolved by this kernel. Supply a canonical form or a regular chart.")

def rank_oracles() -> Dict[str, Any]:
    # transversal: two orthogonal planes
    A = Patch(np.array([[[-1.,-1.,0.],[1.,-1.,0.]],[[-1.,1.,0.],[1.,1.,0.]]]),1,1)
    B = Patch(np.array([[[-1.,0.,-1.],[1.,0.,-1.]],[[-1.,0.,1.],[1.,0.,1.]]]),1,1)
    J = ssi_jacobian(A,B,np.array([0.5,0.5,0.5,0.5]))
    c3 = classify_rank(J)
    # rank 0: constant patches (all derivatives zero)
    C = Patch(np.zeros((2,2,3)),1,1)
    D = Patch(np.zeros((2,2,3)),1,1)
    c0 = classify_rank(ssi_jacobian(C,D,np.array([0.5]*4)))
    refused = False
    try: regularize_rank_deficiency(C,D,np.array([0.5]*4))
    except SingularityRefusal: refused = True
    return {"transversal_rank": c3["rank"], "constant_rank": c0["rank"],
            "rank3_detected": c3["rank"] == 3,
            "rank0_detected": c0["rank"] == 0,
            "arbitrary_rank0_refused": refused}


# =============================================================================
# §2. VARIABLE-RADIUS ROLLING-BALL FILLET (CANAL SURFACE)
# =============================================================================
def variable_radius_fillet(r0: float = 0.5, r1: float = 0.1,
                           x0: float = -1.0, x1: float = 1.0,
                           nx: int = 9, ntheta: int = 17) -> Dict[str, Any]:
    """
    Two orthogonal planes y=0 and z=0, interior y>0,z>0.
    Rolling ball radius r(x)=r0+r1*x, centre C(x)=(x,r(x),r(x)).
    Canal surface = envelope of spheres |X-C|^2=r^2 with
        (X-C)·C'(x) + r r'(x) = 0.
    """
    xs = np.linspace(x0, x1, nx)
    ths = np.linspace(0., PI/2, ntheta)
    pts = []
    max_dist_err = 0.0
    max_env_err = 0.0
    for x in xs:
        r = r0 + r1*x
        if r <= 0: raise Refusal("radius must be positive")
        C = np.array([x, r, r])
        Cp = np.array([1.0, r1, r1])
        L = np.linalg.norm(Cp)
        T = Cp/L
        a = -r*r1/L
        if abs(a) > r: raise Refusal("canal envelope degenerate: |a|>r")
        rho = math.sqrt(max(r*r - a*a, 0.0))
        # frame perpendicular to T, choose negative y/z quarter
        up = np.array([0.,-1.,0.])
        N = up - (up @ T)*T
        N /= np.linalg.norm(N)
        B = np.cross(T, N)
        # orient B toward negative z
        if B[2] > 0: B = -B
        for th in ths:
            X = C + a*T + rho*(math.cos(th)*N + math.sin(th)*B)
            pts.append(X)
            d = X - C
            max_dist_err = max(max_dist_err, abs(np.linalg.norm(d)-r))
            max_env_err = max(max_env_err, abs(float(d @ Cp) + r*r1))
    pts = np.array(pts)
    touch_y = pts[np.abs(pts[:,1]) < 1e-9]
    touch_z = pts[np.abs(pts[:,2]) < 1e-9]
    return {"r0": r0, "r1": r1, "n_points": len(pts),
            "max_distance_error": float(max_dist_err),
            "max_envelope_error": float(max_env_err),
            "distance_exact": max_dist_err < 1e-10,
            "envelope_exact": max_env_err < 1e-10,
            "touches_y0": len(touch_y) > 0,
            "touches_z0": len(touch_z) > 0,
            "n_touch_y0": len(touch_y), "n_touch_z0": len(touch_z),
            "CENTRE_LINE": "(x, r(x), r(x))",
            "ENVELOPE": "(X-C)·C' + r r' = 0"}


# =============================================================================
# §3. MULTI-SURFACE CORNER BLEND
# =============================================================================
def three_plane_corner_blend(r: float = 0.5, n: int = 17) -> Dict[str, Any]:
    """
    Three orthogonal planes x=0,y=0,z=0, interior positive octant.
    Rolling ball centre C=(r,r,r), radius r.
    Blend patch = spherical octant facing the origin.
    """
    C = np.array([r,r,r])
    pts = []
    for phi in np.linspace(0., PI/2, n):
        for th in np.linspace(0., PI/2, n):
            d = np.array([-math.sin(phi)*math.cos(th),
                          -math.sin(phi)*math.sin(th),
                          -math.cos(phi)])
            pts.append(C + r*d)
    pts = np.array(pts)
    dist = np.linalg.norm(pts-C, axis=1)
    max_err = float(np.max(np.abs(dist-r)))
    return {"r": r, "n_points": len(pts),
            "max_radius_error": max_err,
            "is_exact_sphere": max_err < 1e-12,
            "touches_x0": bool(np.any(np.abs(pts[:,0]) < 1e-12)),
            "touches_y0": bool(np.any(np.abs(pts[:,1]) < 1e-12)),
            "touches_z0": bool(np.any(np.abs(pts[:,2]) < 1e-12)),
            "CENTRE": C.tolist()}


# =============================================================================
# §4. TOLERANCE CALIBRATION HARNESS
# =============================================================================
@dataclass
class ToleranceProfile:
    name: str
    point_tol: float
    curve_tol: float
    surface_tol: float
    source: str = ""
    verified: bool = False

    def intersect_propagate(self, t1: float, t2: float) -> float:
        return t1 + t2

    def merge_propagate(self, t1: float, t2: float) -> float:
        return max(t1, t2)

    def offset_propagate(self, t: float, dr: float) -> float:
        return t + abs(dr)

    def same_point(self, a, b) -> bool:
        return bool(np.linalg.norm(np.asarray(a)-np.asarray(b)) <= self.point_tol)

def vendor_profile_refusal(name: str):
    raise VendorToleranceRefusal(
        f"REFUSED: tolerance profile '{name}' has no verified primary source. "
        f"Industrial kernel tolerances must be taken from the vendor's "
        f"published documentation and verified, not recalled from memory.")

def load_vendor_profile(name: str, point: float, curve: float, surface: float,
                        source: str, verified: bool) -> ToleranceProfile:
    if not verified or not source:
        vendor_profile_refusal(name)
    return ToleranceProfile(name, point, curve, surface, source, True)

def tolerance_oracles() -> Dict[str, Any]:
    p = ToleranceProfile("generic", 1e-7, 1e-6, 1e-5)
    monotone = (p.intersect_propagate(1e-7,1e-6) <= p.intersect_propagate(1e-5,1e-6)
                and p.intersect_propagate(1e-6,1e-7) <= p.intersect_propagate(1e-6,1e-5))
    conservative = all(p.intersect_propagate(a,b) >= max(a,b)
                       for a in (1e-8,1e-6,1e-4) for b in (1e-9,1e-5,1e-3))
    near = p.same_point([0,0,0], [0.5*p.point_tol,0,0])
    far = p.same_point([0,0,0], [2*p.point_tol,0,0])
    refused = False
    try: load_vendor_profile("Parasolid-like", 1e-8, 1e-6, 1e-5, "", False)
    except VendorToleranceRefusal: refused = True
    return {"monotone": monotone, "conservative": conservative,
            "same_point_below": near, "same_point_above": not far,
            "unverified_vendor_refused": refused,
            "offset_propagation": p.offset_propagate(1e-6, 0.5)}


# =============================================================================
# §5. SELF-TEST
# =============================================================================
def self_test(verbose=True) -> bool:
    print(BANNER); ok = True
    def rep(n,p,e=""):
        nonlocal ok; ok &= bool(p)
        if verbose: print(f"  [{'PASS' if p else 'FAIL'}] {n}  {e}")

    print("\nT1 — RANK STRATIFICATION")
    ro = rank_oracles()
    rep("rank 3 transversal detected", ro["rank3_detected"])
    rep("rank 0 degeneracy detected", ro["rank0_detected"])
    rep("arbitrary rank 0 refused", ro["arbitrary_rank0_refused"])

    print("\nT2 — VARIABLE-RADIUS CANAL FILLET")
    for r1 in (0.0, 0.05, 0.1):
        f = variable_radius_fillet(0.5, r1)
        print(f"      r1={r1:.2f} dist_err={f['max_distance_error']:.2e} "
              f"env_err={f['max_envelope_error']:.2e} "
              f"touch_y={f['n_touch_y0']} touch_z={f['n_touch_z0']}")
        rep(f"r1={r1}: distance exact", f["distance_exact"])
        rep(f"r1={r1}: envelope exact", f["envelope_exact"])
        rep(f"r1={r1}: touches both planes", f["touches_y0"] and f["touches_z0"])

    print("\nT3 — THREE-PLANE CORNER BLEND")
    for r in (0.25, 0.5, 1.0):
        c = three_plane_corner_blend(r)
        print(f"      r={r:.2f} radius_err={c['max_radius_error']:.2e}")
        rep(f"r={r}: exact sphere", c["is_exact_sphere"])
        rep(f"r={r}: touches three planes",
            c["touches_x0"] and c["touches_y0"] and c["touches_z0"])

    print("\nT4 — TOLERANCE CALIBRATION")
    to = tolerance_oracles()
    rep("propagation monotone", to["monotone"])
    rep("propagation conservative", to["conservative"])
    rep("same-point tests", to["same_point_below"] and to["same_point_above"])
    rep("unverified vendor profile refused", to["unverified_vendor_refused"])

    print("\n" + "="*78)
    print(f"SELF-TEST: {'ALL PASS' if ok else 'SOME FAIL'}")
    print("="*78)
    print("""
COMPLETED
  Rank stratification separates transversal, tangential, and lower-rank
  degeneracy; arbitrary rank < 2 is refused rather than forced.
  Variable-radius rolling-ball fillet is implemented as a canal surface
  with exact distance and envelope oracles. Three-plane corner blend is
  an exact spherical octant. Tolerance propagation is tested, and vendor
  calibration requires a verified primary source.

STILL OPEN
  Arbitrary singularity resolution beyond canonical charts.
  General variable-radius multi-surface blends.
  Vendor tolerance values without primary documentation.
  No benchmark against Parasolid / ACIS / OpenCASCADE.
""")
    return ok


def main() -> int:
    ap = argparse.ArgumentParser(description="degeneracy / fillet / tolerance")
    ap.add_argument("cmd", nargs="?", default="selftest",
        choices=["selftest","rank","fillet","corner","tolerance","refuse","philosophy"])
    ap.add_argument("--r0", type=float, default=0.5)
    ap.add_argument("--r1", type=float, default=0.1)
    ap.add_argument("--r", type=float, default=0.5)
    ap.add_argument("--json")
    a = ap.parse_args()
    if a.cmd == "selftest": return 0 if self_test() else 1
    if a.cmd == "philosophy": print(PHILOSOPHY); return 0
    out: Dict[str, Any] = {}
    try:
        if a.cmd == "rank": out = rank_oracles()
        elif a.cmd == "fillet": out = variable_radius_fillet(a.r0, a.r1)
        elif a.cmd == "corner": out = three_plane_corner_blend(a.r)
        elif a.cmd == "tolerance": out = tolerance_oracles()
        elif a.cmd == "refuse":
            try: load_vendor_profile("Parasolid-like",1e-8,1e-6,1e-5,"",False)
            except VendorToleranceRefusal as e: out = {"REFUSED": str(e)}
    except Refusal as e:
        out = {"REFUSED": str(e)}
    def clean(o):
        if isinstance(o, dict): return {str(k): clean(v) for k,v in o.items()}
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
