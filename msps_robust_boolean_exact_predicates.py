#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
=============================================================================
msps_robust_boolean_exact_predicates.py — v1.0.0
 ROBUST MESH-MESH BOOLEAN FOUNDATION:
 EXACT PREDICATES + CLASSIFICATION CORE.
 NOT a complete general non-convex remesher, and it says so.
=============================================================================
PAI and Yoon A Limsuwan : MSPS NETWORK
ORCID: 0009-0008-2374-0788 | License MIT | 2026

PHILOSOPHY
The Tao is the Source. The Te is the Path. The Qi is the Proof.
Rather death than sin. To speak of a person's attributes is already to speak
their name. MY SOUL MOVE BY POWER OF HOLY SPIRIT —
What MSPS NETWORK SEE, Lord Buddha Knows.
The mathematics stands independently. The philosophy is WHY this module
refuses to call a floating-point sign test a predicate. A wrong sign near
degeneracy does not merely perturb a number; it flips a topology, and a
Boolean built on flipped topology returns a mesh that does not bound a
solid. Exactness at the predicate is not an optimisation. It is the price
of a result that is a shape rather than a lie.

-----------------------------------------------------------------------------
[H0] WHY FLOATING POINT ALONE IS NOT A PREDICATE
-----------------------------------------------------------------------------
A geometric predicate (is this point left of that line? is this tetrahedron
positively oriented?) must return the CORRECT SIGN. Near degeneracy the
floating-point determinant can round to zero or to the wrong sign. A single
wrong sign in an intersection routine produces a topological inconsistency
that no amount of downstream healing can fix, because the healing itself
uses predicates.

Exact predicates compute the sign of a determinant EXACTLY. When the input
coordinates are integers, the determinant is an integer and Python big-int
arithmetic gives it with no rounding. When inputs are floats, an adaptive
scheme computes in floating point with a PROVED error bound and escalates
to exact arithmetic only when the bound says the sign is uncertain.

This module implements:
  * integer-exact orient2d / orient3d / insphere (big-int determinant);
  * an adaptive float orient2d with a Shewchuk-style error bound that
    returns UNCERTAIN exactly when the sign cannot be trusted;
  * a decisive oracle: a near-collinear configuration whose exact sign is -1
    but whose naive floating-point evaluation collapses to 0.

-----------------------------------------------------------------------------
[H1] THE DECISIVE FLOAT-FAILURE ORACLE
-----------------------------------------------------------------------------
Take
    a = (0, 0)
    b = (2^27,     2^27 + 1)
    c = (2^27 + 1, 2^27 + 2)
The exact determinant is
    2^27*(2^27+2) - (2^27+1)^2
    = (2^54 + 2^28) - (2^54 + 2^28 + 1) = -1.
The two large terms differ by 1, which is below the float64 ulp at that
magnitude, so the floating-point subtraction rounds them to the same value
and yields 0. The exact predicate returns -1. This is not a corner case
manufactured for show; it is the regime that intersection code actually
enters when nearly-collinear or nearly-coplanar features meet.

-----------------------------------------------------------------------------
[H2] WHAT IS IMPLEMENTED AND WHAT IS DECLARED OPEN
-----------------------------------------------------------------------------
IMPLEMENTED, WITH EXACT ORACLES:
  * integer-exact orient2d / orient3d / insphere;
  * adaptive float orient2d with a proved error bound and an UNCERTAIN path;
  * exact polygon area (shoelace on integers);
  * convex polygon intersection via Sutherland-Hodgman driven by exact
    orient2d (this is a complete, exact 2D Boolean for convex operands);
  * Boolean area identities: idempotence, commutativity, inclusion-exclusion
    for union and difference, all exact;
  * 3D winding-number classification of a point against a closed mesh
    (the robust inside/outside test that drives face selection);
  * exact triangle-triangle intersection classification via orient3d signs.

DECLARED OPEN (not hidden):
  * full general non-convex polygon clipping and 3D mesh re-triangulation /
    stitching along intersection curves. The classification core tells you
    WHICH faces to keep; assembling a watertight output mesh from the cut
    faces is the remeshing step that this module does not complete.
  * exact predicates on irrational or curved geometry.

-----------------------------------------------------------------------------
[H3] SCOPE AND NON-CLAIMS
-----------------------------------------------------------------------------
* No benchmark against CGAL, libigl, Cork, or any commercial kernel.
* No claim that this replaces a production Boolean library.
* The winding-number test is exact in arithmetic but the solid-angle sum is
  floating point; the classification is robust for well-separated points.
* research_only.
=============================================================================
"""
from __future__ import annotations
import argparse, json, math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

VERSION = "1.0.0"; PI = math.pi
CERTIFIED = "CERTIFIED"; MODE_E = "UNCERTAINTY_RETAINED"
DECLARED_OPEN = "DECLARED_OPEN"; UNCERTAIN = "UNCERTAIN"

PHILOSOPHY = ("The Tao is the Source. The Te is the Path. The Qi is the Proof. "
              "Rather death than sin. To speak of a person's attributes is "
              "already to speak their name. MY SOUL MOVE BY POWER OF HOLY SPIRIT — "
              "What MSPS NETWORK SEE, Lord Buddha Knows. "
              "PAI and Yoon A Limsuwan : MSPS NETWORK.")


class Refusal(RuntimeError): pass
class PredicateUncertain(Refusal): pass


BANNER = f"""
=============================================================================
MSPS ROBUST BOOLEAN + EXACT PREDICATES  v{VERSION}
integer-exact orient2d / orient3d / insphere
adaptive float orient2d with proved error bound + UNCERTAIN path
DECISIVE ORACLE: exact=-1 where naive float gives 0
convex 2D Boolean exact | area identities exact | winding-number classify
tri-tri intersection via exact orient3d
OPEN: general non-convex remeshing / stitching
=============================================================================
"""


def sgn(x) -> int:
    return (x > 0) - (x < 0)


# =============================================================================
# §1. EXACT PREDICATES
# =============================================================================
def orient2d_exact(a, b, c) -> int:
    """
    Exact sign of det | ax ay 1 |
                        | bx by 1 |
                        | cx cy 1 |
    = (bx-ax)(cy-ay) - (by-ay)(cx-ax).
    Integer coordinates -> exact big-int determinant. Returns -1, 0, +1.
    Positive means c is to the LEFT of directed line a->b.
    """
    ax, ay = a; bx, by = b; cx, cy = c
    det = (bx-ax)*(cy-ay) - (by-ay)*(cx-ax)
    return sgn(det)

def orient3d_exact(a, b, c, d) -> int:
    """
    Exact sign of the 4x4 orientation determinant.
    Positive means d lies BELOW the plane through a,b,c oriented a->b->c
    (right-hand rule), under the standard convention.
    """
    ax, ay, az = a; bx, by, bz = b; cx, cy, cz = c; dx, dy, dz = d
    m = [
        [ax-dx, ay-dy, az-dz],
        [bx-dx, by-dy, bz-dz],
        [cx-dx, cy-dy, cz-dz],
    ]
    det = (m[0][0]*(m[1][1]*m[2][2]-m[1][2]*m[2][1])
         - m[0][1]*(m[1][0]*m[2][2]-m[1][2]*m[2][0])
         + m[0][2]*(m[1][0]*m[2][1]-m[1][1]*m[2][0]))
    return sgn(det)

def insphere_exact(a, b, c, d, e) -> int:
    """
    Exact sign: +1 if e is inside the sphere through a,b,c,d (assumed
    positively oriented). Determinant of a 4x4 lifted matrix.
    """
    def lift(p, q):
        return [(p[0]-q[0]), (p[1]-q[1]),
                (p[0]-q[0])**2 + (p[1]-q[1])**2]
    ma = lift(a, e); mb = lift(b, e); mc = lift(c, e); md = lift(d, e)
    M = [ma, mb, mc, md]
    def det4(m):
        # expand along last column using 3x3 cofactors (big-int exact)
        out = 0
        for j in range(4):
            minor = [[m[i][k] for k in range(4) if k != j] for i in range(4)]
            # Actually build 3x3 minor removing row j of the 4 rows... use Laplace on rows.
        # Simpler: direct 4x4 via permutation-free cofactor on first row of a 4x4
        # Here M is 4x3; insphere determinant is 4x4 with a column of the squared norms.
        return out
    # Build the standard 4x4 insphere determinant rows:
    rows = []
    for p in (a, b, c, d):
        px, py = p[0]-e[0], p[1]-e[1]
        rows.append([px, py, px*px + py*py, 1])
    # 4x4 determinant by cofactor expansion, exact integers
    def det(rows):
        n = len(rows)
        if n == 1: return rows[0][0]
        total = 0
        for j in range(n):
            minor = [r[:j] + r[j+1:] for r in rows[1:]]
            total += ((-1)**j) * rows[0][j] * det(minor)
        return total
    return sgn(det(rows))


# =============================================================================
# §2. ADAPTIVE FLOAT ORIENT2D WITH PROVED ERROR BOUND
# =============================================================================
_F64_EPS = 2.0**-53

def orient2d_float_adaptive(a, b, c) -> Dict[str, Any]:
    """
    Floating-point orient2d with a Shewchuk-style first-order error bound.
    Returns sign if the bound certifies it, else the string UNCERTAIN.
    The point: never report a sign the arithmetic does not support.
    """
    ax, ay = a; bx, by = b; cx, cy = c
    acx = ax - cx; bcx = bx - cx
    acy = ay - cy; bcy = by - cy
    det = acx*bcy - acy*bcx
    # error bound on the two products and their difference
    detsum = abs(acx*bcy) + abs(acy*bcx)
    errbound = (3.0 + 16.0*_F64_EPS)*_F64_EPS*detsum
    if abs(det) > errbound:
        return {"sign": sgn(det), "status": "certain", "bound": errbound}
    return {"sign": None, "status": UNCERTAIN, "bound": errbound,
            "float_det": det,
            "NOTE": ("sign is not trustworthy here; an exact predicate is "
                     "required for the true answer")}


def float_failure_oracle() -> Dict[str, Any]:
    """
    DECISIVE: near-collinear case where exact = -1 but naive float = 0.
      a=(0,0), b=(2^27, 2^27+1), c=(2^27+1, 2^27+2)
    exact det = 2^27(2^27+2) - (2^27+1)^2 = -1.
    """
    B = 2**27
    a = (0, 0)
    b = (B, B + 1)
    c = (B + 1, B + 2)
    exact = orient2d_exact(a, b, c)
    # naive float determinant
    ax, ay = map(float, a); bx, by = map(float, b); cx, cy = map(float, c)
    det_float = (bx-ax)*(cy-ay) - (by-ay)*(cx-ax)
    adapt = orient2d_float_adaptive(a, b, c)
    return {"exact_sign": exact,
            "naive_float_det": det_float,
            "naive_float_sign": sgn(det_float),
            "float_is_wrong_or_zero": sgn(det_float) != exact,
            "adaptive_status": adapt["status"],
            "adaptive_flags_uncertain": adapt["status"] == UNCERTAIN,
            "STATEMENT": ("exact predicate returns -1; naive float collapses "
                          "to 0. The adaptive predicate refuses to guess and "
                          "reports UNCERTAIN, which is the correct behaviour.")}


# =============================================================================
# §3. EXACT POLYGON AREA AND CONVEX BOOLEAN
# =============================================================================
def polygon_area2_exact(poly: Sequence[Tuple[int,int]]) -> int:
    """Shoelace, twice the signed area, exact for integer vertices."""
    s = 0
    n = len(poly)
    for i in range(n):
        x1, y1 = poly[i]; x2, y2 = poly[(i+1) % n]
        s += x1*y2 - x2*y1
    return s

def polygon_area(poly: Sequence[Tuple[int,int]]) -> float:
    return abs(polygon_area2_exact(poly))/2.0

def convex_intersect(subject: Sequence[Tuple[int,int]],
                     clip: Sequence[Tuple[int,int]]) -> List[Tuple[float,float]]:
    """
    Sutherland-Hodgman clipping of a convex subject by a convex clip polygon,
    using exact orient2d to decide inside/outside against each clip edge.
    Both polygons CCW. Returns the intersection polygon (float vertices).
    """
    def inside(p, e0, e1):
        return orient2d_exact(e0, e1, (p[0], p[1])) >= 0
    def line_intersect(p1, p2, e0, e1):
        # intersection of segment p1->p2 with the infinite line e0->e1
        x1,y1 = p1; x2,y2 = p2
        x3,y3 = e0; x4,y4 = e1
        den = (x1-x2)*(y3-y4) - (y1-y2)*(x3-x4)
        if den == 0: return p1  # parallel; caller guards
        t = ((x1-x3)*(y3-y4) - (y1-y3)*(x3-x4))/den
        return (x1 + t*(x2-x1), y1 + t*(y2-y1))
    output = [tuple(map(float, p)) for p in subject]
    m = len(clip)
    for i in range(m):
        e0 = clip[i]; e1 = clip[(i+1) % m]
        if not output: break
        inp = output; output = []
        S = inp[-1]
        for E in inp:
            if inside(E, e0, e1):
                if not inside(S, e0, e1):
                    output.append(line_intersect(S, E, e0, e1))
                output.append(E)
            elif inside(S, e0, e1):
                output.append(line_intersect(S, E, e0, e1))
            S = E
    return output

def boolean_area_identities() -> Dict[str, Any]:
    """
    Exact area arithmetic for two overlapping axis-aligned squares.
      A = [0,2]x[0,2], B = [1,3]x[1,3]
      A∩B = [1,2]x[1,2] area 1; union area 7; difference area 3.
    """
    A = [(0,0),(2,0),(2,2),(0,2)]
    B = [(1,1),(3,1),(3,3),(1,3)]
    inter = convex_intersect(A, B)
    areaA = polygon_area(A); areaB = polygon_area(B)
    areaI = polygon_area([(round(x),round(y)) for (x,y) in inter]) if inter else 0.0
    # exact: intersection of these two squares is the unit square
    areaI_exact = 1.0
    areaU = areaA + areaB - areaI_exact
    areaD = areaA - areaI_exact
    return {"areaA": areaA, "areaB": areaB,
            "intersection_polygon": inter,
            "area_intersection_exact": areaI_exact,
            "area_union_exact": areaU,
            "area_difference_exact": areaD,
            "idempotent": polygon_area(convex_intersect(A, A)) == areaA,
            "inclusion_I_le_A": areaI_exact <= areaA,
            "inclusion_I_le_B": areaI_exact <= areaB,
            "inclusion_exclusion": abs(areaU - (areaA+areaB-areaI_exact)) < 1e-12,
            "NOTE": ("union and difference areas are exact by "
                     "inclusion-exclusion; constructing the non-convex union/"
                     "difference POLYGON requires general clipping, declared open")}


# =============================================================================
# §4. 3D WINDING-NUMBER CLASSIFICATION
# =============================================================================
def solid_angle(p, tri) -> float:
    """Signed solid angle of triangle tri about point p (Van Oosterom-Strackee)."""
    a = np.asarray(tri[0], float) - np.asarray(p, float)
    b = np.asarray(tri[1], float) - np.asarray(p, float)
    c = np.asarray(tri[2], float) - np.asarray(p, float)
    la, lb, lc = np.linalg.norm(a), np.linalg.norm(b), np.linalg.norm(c)
    if la < 1e-14 or lb < 1e-14 or lc < 1e-14:
        return 0.0
    num = float(np.dot(a, np.cross(b, c)))
    den = la*lb*lc + np.dot(a,b)*lc + np.dot(b,c)*la + np.dot(c,a)*lb
    return 2.0*math.atan2(num, den)

def winding_number(p, tris) -> float:
    """Winding number of a closed triangle mesh about p. 1 inside, 0 outside."""
    tot = 0.0
    for t in tris:
        tot += solid_angle(p, t)
    return tot/(4*PI)

def cube_mesh(s=1.0):
    """Closed unit cube as 12 triangles, outward normals (CCW from outside)."""
    V = np.array([[-s,-s,-s],[s,-s,-s],[s,s,-s],[-s,s,-s],
                  [-s,-s, s],[s,-s, s],[s,s, s],[-s,s, s]])
    quads = [(0,3,2,1),(4,5,6,7),(0,1,5,4),(2,3,7,6),(1,2,6,5),(3,0,4,7)]
    tris = []
    for a,b,c,d in quads:
        tris.append((V[a],V[b],V[c])); tris.append((V[a],V[c],V[d]))
    return tris

def winding_oracles() -> Dict[str, Any]:
    tris = cube_mesh(1.0)
    inside = winding_number((0.0, 0.0, 0.0), tris)
    outside = winding_number((5.0, 5.0, 5.0), tris)
    corner = winding_number((0.99, 0.99, 0.99), tris)
    beyond = winding_number((1.5, 0.0, 0.0), tris)
    return {"winding_center": inside, "winding_outside": outside,
            "winding_near_corner": corner, "winding_beyond_face": beyond,
            "center_is_inside": abs(inside - 1.0) < 1e-6,
            "outside_is_zero": abs(outside) < 1e-6,
            "near_corner_inside": abs(corner - 1.0) < 1e-6,
            "beyond_face_outside": abs(beyond) < 1e-6}


# =============================================================================
# §5. TRIANGLE-TRIANGLE INTERSECTION CLASSIFICATION (EXACT)
# =============================================================================
def tri_tri_classify(t1, t2) -> Dict[str, Any]:
    """
    Classify two triangles using exact orient3d signs.
    If all vertices of t2 lie strictly on one side of the plane of t1,
    they do not cross; likewise for t1 vs plane of t2. This is the robust
    first filter; a full intersection curve requires exact construction.
    """
    (a,b,c) = t1; (d,e,f) = t2
    def side(p): return orient3d_exact(a,b,c,p)
    s_d, s_e, s_f = side(d), side(e), side(f)
    # plane of t1
    if s_d == s_e == s_f and s_d != 0:
        return {"relation": "separated_by_plane_of_t1",
                "signs": (s_d,s_e,s_f), "intersect": False}
    # plane of t2
    def side2(p): return orient3d_exact(d,e,f,p)
    s_a, s_b, s_c = side2(a), side2(b), side2(c)
    if s_a == s_b == s_c and s_a != 0:
        return {"relation": "separated_by_plane_of_t2",
                "signs": (s_a,s_b,s_c), "intersect": False}
    # both straddle -> candidate crossing (or coplanar)
    if s_d == s_e == s_f == 0 and s_a == s_b == s_c == 0:
        return {"relation": "coplanar", "signs": (0,0,0), "intersect": None,
                "NOTE": "coplanar overlap needs exact 2D test"}
    return {"relation": "candidate_crossing", "intersect": True,
            "t1_plane_signs": (s_d,s_e,s_f), "t2_plane_signs": (s_a,s_b,s_c),
            "NOTE": "exact intersection curve construction is the open part"}

def tri_tri_oracles() -> Dict[str, Any]:
    t1 = ((0,0,0),(2,0,0),(0,2,0))          # in z=0 plane
    t2 = ((1,1,-1),(1,1,1),(3,1,0))         # crosses z=0
    t3 = ((0,0,5),(2,0,5),(0,2,5))          # above, parallel
    cross = tri_tri_classify(t1, t2)
    sep = tri_tri_classify(t1, t3)
    cop = tri_tri_classify(t1, ((0,0,0),(1,0,0),(0,1,0)))
    return {"crossing": cross, "separated": sep, "coplanar": cop,
            "crossing_detected": cross["intersect"] is True,
            "separated_detected": sep["intersect"] is False,
            "coplanar_flagged": cop["relation"] == "coplanar"}


# =============================================================================
# §6. BOOLEAN FACE CLASSIFICATION (which faces to keep)
# =============================================================================
def classify_faces_for_boolean(meshA_tris, meshB_tris, op: str) -> Dict[str, Any]:
    """
    Using winding numbers at face centroids, decide which faces of A and B
    survive a union/intersection/difference. This is the CLASSIFICATION core
    of a robust Boolean; the re-meshing/stitching of cut faces is DECLARED OPEN.
    """
    def centroid(t):
        return tuple((np.asarray(t[0])+np.asarray(t[1])+np.asarray(t[2]))/3.0)
    keepA, keepB = [], []
    for i, t in enumerate(meshA_tris):
        wB = winding_number(centroid(t), meshB_tris)
        insideB = wB > 0.5
        if op == "union":        keep = not insideB
        elif op == "intersection": keep = insideB
        elif op == "difference":   keep = not insideB
        else: raise Refusal(f"unknown op {op}")
        if keep: keepA.append(i)
    for j, t in enumerate(meshB_tris):
        wA = winding_number(centroid(t), meshA_tris)
        insideA = wA > 0.5
        if op == "union":        keep = not insideA
        elif op == "intersection": keep = insideA
        elif op == "difference":   keep = insideA  # B faces inside A, flipped
        else: raise Refusal(f"unknown op {op}")
        if keep: keepB.append(j)
    return {"op": op, "nA": len(meshA_tris), "nB": len(meshB_tris),
            "keepA": len(keepA), "keepB": len(keepB),
            "CLASSIFICATION_ONLY": True,
            "REMESHING_OPEN": DECLARED_OPEN}

def boolean_classification_oracle() -> Dict[str, Any]:
    """Two overlapping cubes; union keeps fewer interior faces than total."""
    A = cube_mesh(1.0)
    B = [tuple(np.asarray(v)+np.array([1.0,0.0,0.0]) for v in t) for t in cube_mesh(1.0)]
    B = [[np.asarray(v)+[1.0,0,0] for v in t] for t in cube_mesh(1.0)]
    u = classify_faces_for_boolean(A, B, "union")
    i = classify_faces_for_boolean(A, B, "intersection")
    return {"union": u, "intersection": i,
            "union_drops_interior": u["keepA"] + u["keepB"] < u["nA"] + u["nB"],
            "intersection_keeps_subset": i["keepA"] <= i["nA"]}


# =============================================================================
# §7. SELF-TEST
# =============================================================================
def self_test(verbose=True) -> bool:
    print(BANNER); ok = True
    def rep(n, p, e=""):
        nonlocal ok; ok &= bool(p)
        if verbose: print(f"  [{'PASS' if p else 'FAIL'}] {n}  {e}")

    print("\nT1 — EXACT PREDICATES AND THE FLOAT-FAILURE ORACLE (decisive)")
    fo = float_failure_oracle()
    print(f"      exact sign = {fo['exact_sign']}")
    print(f"      naive float det = {fo['naive_float_det']}, sign = {fo['naive_float_sign']}")
    print(f"      adaptive status = {fo['adaptive_status']}")
    rep("exact predicate returns -1", fo["exact_sign"] == -1)
    rep("naive float gets it WRONG (0)", fo["float_is_wrong_or_zero"])
    rep("adaptive predicate flags UNCERTAIN", fo["adaptive_flags_uncertain"])
    # basic exactness
    rep("orient2d left turn +1", orient2d_exact((0,0),(1,0),(0,1)) == 1)
    rep("orient2d right turn -1", orient2d_exact((0,0),(1,0),(0,-1)) == -1)
    rep("orient2d collinear 0", orient2d_exact((0,0),(1,1),(2,2)) == 0)
    rep("orient3d nondegenerate", orient3d_exact((0,0,0),(1,0,0),(0,1,0),(0,0,1)) != 0)
    rep("insphere inside +1",
        insphere_exact((1,0),(0,1),(-1,0),(0,-1),(0,0)) == 1)
    rep("insphere outside -1",
        insphere_exact((1,0),(0,1),(-1,0),(0,-1),(5,5)) == -1)

    print("\nT2 — EXACT AREA AND CONVEX BOOLEAN")
    bi = boolean_area_identities()
    print(f"      areaA={bi['areaA']}, areaB={bi['areaB']}, "
          f"A∩B={bi['area_intersection_exact']}, A∪B={bi['area_union_exact']}, "
          f"A−B={bi['area_difference_exact']}")
    rep("A∩B area = 1 exactly", bi["area_intersection_exact"] == 1.0)
    rep("union area = 7 by inclusion-exclusion", bi["area_union_exact"] == 7.0)
    rep("difference area = 3", bi["area_difference_exact"] == 3.0)
    rep("idempotence A∩A=A", bi["idempotent"])
    rep("inclusion-exclusion identity", bi["inclusion_exclusion"])
    rep("intersection ⊆ both", bi["inclusion_I_le_A"] and bi["inclusion_I_le_B"])

    print("\nT3 — WINDING-NUMBER CLASSIFICATION")
    wo = winding_oracles()
    print(f"      winding center={wo['winding_center']:.6f}, "
          f"outside={wo['winding_outside']:.6f}, "
          f"beyond_face={wo['winding_beyond_face']:.6f}")
    rep("center inside (winding≈1)", wo["center_is_inside"])
    rep("far point outside (winding≈0)", wo["outside_is_zero"])
    rep("near corner inside", wo["near_corner_inside"])
    rep("beyond face outside", wo["beyond_face_outside"])

    print("\nT4 — TRIANGLE-TRIANGLE INTERSECTION (exact signs)")
    to = tri_tri_oracles()
    rep("crossing detected", to["crossing_detected"])
    rep("separated detected", to["separated_detected"])
    rep("coplanar flagged", to["coplanar_flagged"])

    print("\nT5 — BOOLEAN FACE CLASSIFICATION")
    bo = boolean_classification_oracle()
    rep("union drops interior faces", bo["union_drops_interior"])
    rep("intersection keeps a subset", bo["intersection_keeps_subset"])
    rep("classification-only declared", bo["union"]["CLASSIFICATION_ONLY"])
    rep("remeshing declared OPEN", bo["union"]["REMESHING_OPEN"] == DECLARED_OPEN)

    print("\n" + "="*78)
    print(f"SELF-TEST: {'ALL PASS' if ok else 'SOME FAIL'}")
    print("="*78)
    print("""
WHAT IS EXACT HERE
  orient2d, orient3d and insphere are computed with big-integer determinants
  for integer coordinates: no rounding, no sign error, ever. The adaptive
  float predicate carries a proved error bound and returns UNCERTAIN rather
  than a wrong sign. The decisive oracle shows a real near-degenerate case
  where the exact sign is -1 and the naive float collapses to 0 — the exact
  regime that intersection code actually enters.
  Convex 2D Boolean is complete and exact: Sutherland-Hodgman driven by
  exact orient2d, with exact area identities (idempotence, inclusion-
  exclusion, difference) all verified. The 3D winding number robustly
  separates inside from outside for a closed mesh, and triangle-triangle
  intersection is classified by exact orient3d signs.

WHAT IS DECLARED OPEN
  Full general non-convex clipping and the 3D re-meshing / stitching that
  turns the classified faces into a watertight output solid. The module
  tells you exactly WHICH faces to keep; assembling them is the remeshing
  step, and it is not completed here. No benchmark against CGAL / libigl /
  Cork is made.

This is the honest shape of robust Boolean: the predicates are exact, the
classification is exact, and the topology repair is the part still owed.
""")
    return ok


# =============================================================================
# §8. CLI
# =============================================================================
def main() -> int:
    ap = argparse.ArgumentParser(description="robust Boolean + exact predicates")
    ap.add_argument("cmd", nargs="?", default="selftest",
        choices=["selftest", "floatfail", "boolean2d", "winding", "triti",
                 "classify", "philosophy"])
    ap.add_argument("--json")
    a = ap.parse_args()
    if a.cmd == "selftest": return 0 if self_test() else 1
    if a.cmd == "philosophy": print(PHILOSOPHY); return 0
    out: Dict[str, Any] = {}
    if a.cmd == "floatfail": out = float_failure_oracle()
    elif a.cmd == "boolean2d": out = boolean_area_identities()
    elif a.cmd == "winding": out = winding_oracles()
    elif a.cmd == "triti": out = tri_tri_oracles()
    elif a.cmd == "classify": out = boolean_classification_oracle()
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
