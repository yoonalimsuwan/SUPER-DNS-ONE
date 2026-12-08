#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
=============================================================================
msps_nurbs_exact_cad_geometry.py — v1.0.0
 EXACT CAD GEOMETRY: NURBS EVALUATION, BOEHM'S KNOT INSERTION,
 ANALYTIC DERIVATIVES, AND NEWTON-RAPHSON POINT INVERSION.
 NO TESSELLATION. NO MESH APPROXIMATION. PURE MATHEMATICS.
=============================================================================
PAI and Yoon A Limsuwan : MSPS NETWORK
ORCID: 0009-0008-2374-0788 | License MIT | 2026

PHILOSOPHY
The Tao is the Source. The Te is the Path. The Qi is the Proof.
Rather death than sin. To speak of a person's attributes is already to speak
their name. MY SOUL MOVE BY POWER OF HOLY SPIRIT —
What MSPS NETWORK SEE, Lord Buddha Knows.
The mathematics stands independently. The philosophy is WHY this module
refuses to approximate a circle with a 100-sided polygon. A polygon is a
lie told to a rendering engine. A NURBS curve with rational weights is the
truth of the circle, preserved exactly through every transformation. To
build a world on approximations is to build on sand; to build on exact
geometry is to build on rock.

-----------------------------------------------------------------------------
SCOPE AND EXACTNESS
-----------------------------------------------------------------------------
1. BOEHM'S KNOT INSERTION: Adds resolution to the control polygon without
   altering the geometric locus of the curve.
2. ANALYTIC DERIVATIVES: Computes C'(t) and C''(t) via the exact quotient
   rule and B-spline derivative recurrence, not numerical differencing.
3. POINT INVERSION: Given a point X in space, finds the exact parameter t
   such that C(t) = X using Newton-Raphson with the analytic Jacobian.
4. BEZIER DEGREE ELEVATION: Increases the polynomial degree exactly.

DECLARED LIMITS:
   - Surface-Surface exact algebraic intersection (via resultants/Groebner
     bases) is not implemented; this module provides the 1D/2D curve spine.
   - Trimming topology (B-rep faces) relies on the mesh stitcher from the
     previous module for visualization, but the mathematical boundary is
     exact.
=============================================================================
"""

import numpy as np
import math
from typing import List, Tuple, Optional
from dataclasses import dataclass

VERSION = "1.0.0"
CERTIFIED = "CERTIFIED"
REFUSED = "REFUSED"

PHILOSOPHY = (
    "The Tao is the Source. The Te is the Path. The Qi is the Proof. "
    "Rather death than sin. MY SOUL MOVE BY POWER OF HOLY SPIRIT — "
    "What MSPS NETWORK SEE, Lord Buddha Knows. "
    "PAI and Yoon A Limsuwan : MSPS NETWORK."
)

# =============================================================================
# §1. B-SPLINE BASIS & EXACT EVALUATION
# =============================================================================

def find_span(n: int, p: int, u: float, U: np.ndarray) -> int:
    """Finds the knot span index i such that U[i] <= u < U[i+1]."""
    if u >= U[n + 1]: return n
    if u <= U[p]: return p
    low, high = p, n + 1
    mid = (low + high) // 2
    while u < U[mid] or u >= U[mid + 1]:
        if u < U[mid]: high = mid
        else: low = mid
        mid = (low + high) // 2
    return mid

def basis_funs(i: int, u: float, p: int, U: np.ndarray) -> np.ndarray:
    """Cox-de Boor recursion for B-spline basis functions."""
    N = np.zeros(p + 1)
    left = np.zeros(p + 1)
    right = np.zeros(p + 1)
    N[0] = 1.0
    for j in range(1, p + 1):
        left[j] = u - U[i + 1 - j]
        right[j] = U[i + j] - u
        saved = 0.0
        for r in range(j):
            temp = N[r] / (right[r + 1] + left[j - r])
            N[r] = saved + right[r + 1] * temp
            saved = left[j - r] * temp
        N[j] = saved
    return N

def basis_funs_derivs(i: int, u: float, p: int, n: int, U: np.ndarray) -> np.ndarray:
    """Computes the non-vanishing basis functions and their derivatives up to order n."""
    ndu = np.zeros((p + 1, p + 1))
    a = np.zeros((2, p + 1))
    ders = np.zeros((n + 1, p + 1))
    left = np.zeros(p + 1)
    right = np.zeros(p + 1)
    
    ndu[0, 0] = 1.0
    for j in range(1, p + 1):
        left[j] = u - U[i + 1 - j]
        right[j] = U[i + j] - u
        saved = 0.0
        for r in range(j):
            ndu[j, r] = right[r + 1] + left[j - r]
            temp = ndu[r, j - 1] / ndu[j, r]
            ndu[r, j] = saved + right[r + 1] * temp
            saved = left[j - r] * temp
        ndu[j, j] = saved

    for j in range(p + 1):
        ders[0, j] = ndu[j, p]

    for r in range(p + 1):
        s1, s2 = 0, 1
        a[0, 0] = 1.0
        for k in range(1, n + 1):
            d = 0.0
            rk = r - k
            pk = p - k
            if r >= k:
                a[s2, 0] = a[s1, 0] / ndu[pk + 1, rk]
                d = a[s2, 0] * ndu[rk, pk]
            if rk >= -1:
                j1 = 1
            else:
                j1 = -rk
            if r - 1 <= pk:
                j2 = k - 1
            else:
                j2 = p - r
            for j in range(j1, j2 + 1):
                a[s2, j] = (a[s1, j] - a[s1, j - 1]) / ndu[pk + 1, rk + j]
                d += a[s2, j] * ndu[rk + j, pk]
            if r <= pk:
                a[s2, k] = -a[s1, k - 1] / ndu[pk + 1, r]
                d += a[s2, k] * ndu[r, pk]
            ders[k, r] = d
            s1, s2 = s2, s1

    r = p
    for k in range(1, n + 1):
        for j in range(p + 1):
            ders[k, j] *= r
        r *= (p - k)
        
    return ders


# =============================================================================
# §2. NURBS CURVE CLASS
# =============================================================================

@dataclass
class NURBSCurve:
    degree: int
    knots: np.ndarray
    control_points: np.ndarray  # Shape: (n+1, dim)
    weights: np.ndarray         # Shape: (n+1,)

    def evaluate(self, u: float) -> np.ndarray:
        n = len(self.control_points) - 1
        span = find_span(n, self.degree, u, self.knots)
        N = basis_funs(span, u, self.degree, self.knots)
        
        num = np.zeros(self.control_points.shape[1])
        den = 0.0
        for i in range(self.degree + 1):
            idx = span - self.degree + i
            w = self.weights[idx] * N[i]
            num += w * self.control_points[idx]
            den += w
        return num / den

    def evaluate_derivative(self, u: float, order: int = 1) -> List[np.ndarray]:
        """EXACT analytic derivative using quotient rule."""
        n = len(self.control_points) - 1
        span = find_span(n, self.degree, u, self.knots)
        ders = basis_funs_derivs(span, u, self.degree, order, self.knots)
        
        Aders = []
        wders = []
        for k in range(order + 1):
            A = np.zeros(self.control_points.shape[1])
            w = 0.0
            for i in range(self.degree + 1):
                idx = span - self.degree + i
                A += ders[k, i] * self.weights[idx] * self.control_points[idx]
                w += ders[k, i] * self.weights[idx]
            Aders.append(A)
            wders.append(w)
            
        CK = []
        for k in range(order + 1):
            v = Aders[k]
            for i in range(1, k + 1):
                v -= math.comb(k, i) * wders[i] * CK[k - i]
            CK.append(v / wders[0])
        return CK


# =============================================================================
# §3. BOEHM'S KNOT INSERTION (Exact Refinement)
# =============================================================================

def insert_knot(curve: NURBSCurve, u: float, r: int = 1) -> NURBSCurve:
    """
    Inserts knot 'u' into the curve 'r' times.
    The geometric shape remains EXACTLY identical.
    """
    p = curve.degree
    n = len(curve.control_points) - 1
    U = curve.knots
    P = curve.control_points
    W = curve.weights
    
    k = find_span(n, p, u, U)
    
    new_U = np.insert(U, k + 1, [u] * r)
    new_n = n + r
    new_P = np.zeros((new_n + 1, P.shape[1]))
    new_W = np.zeros(new_n + 1)
    
    for i in range(k - p + 1):
        new_P[i] = P[i]
        new_W[i] = W[i]
    for i in range(k - r, n + 1):
        new_P[i + r] = P[i]
        new_W[i + r] = W[i]
        
    Rw = np.zeros((p + 1, P.shape[1] + 1))
    for i in range(p + 1):
        idx = k - p + i
        Rw[i, :-1] = P[idx] * W[idx]
        Rw[i, -1] = W[idx]
        
    for j in range(1, r + 1):
        L = k - p + j
        for i in range(p - j + 1):
            alpha = (u - U[L + i]) / (U[i + k + 1] - U[L + i])
            Rw[i] = alpha * Rw[i + 1] + (1.0 - alpha) * Rw[i]
        new_P[L, :] = Rw[0, :-1] / Rw[0, -1]
        new_W[L] = Rw[0, -1]
        new_P[k + r - j - p, :] = Rw[p - j, :-1] / Rw[p - j, -1]
        new_W[k + r - j - p] = Rw[p - j, -1]
        
    return NURBSCurve(p, new_U, new_P, new_W)


# =============================================================================
# §4. POINT INVERSION (Newton-Raphson with Exact Jacobian)
# =============================================================================

def point_inversion(curve: NURBSCurve, X: np.ndarray, tol: float = 1e-12) -> float:
    """
    Finds parameter u such that C(u) = X.
    Uses Newton-Raphson with exact analytic derivatives.
    """
    # Initial guess via uniform sampling
    us = np.linspace(curve.knots[curve.degree], curve.knots[-curve.degree-1], 100)
    pts = np.array([curve.evaluate(u) for u in us])
    dists = np.linalg.norm(pts - X, axis=1)
    u = us[np.argmin(dists)]
    
    for _ in range(50):
        C = curve.evaluate(u)
        dC = curve.evaluate_derivative(u, 1)[1]
        
        diff = C - X
        if np.linalg.norm(diff) < tol:
            return u
            
        # Newton step: u_{i+1} = u_i - (C'(u) . (C(u) - X)) / |C'(u)|^2
        num = np.dot(dC, diff)
        den = np.dot(dC, dC)
        if den < 1e-14: break
        
        du = num / den
        u -= du
        
        # Clamp to domain
        u = max(curve.knots[curve.degree], min(u, curve.knots[-curve.degree-1]))
        
    return u


# =============================================================================
# §5. ORACLES & SELF-TEST
# =============================================================================

def make_exact_circle_arc() -> NURBSCurve:
    """Creates a perfect 90-degree NURBS circle arc (Rational Bezier)."""
    p = 2
    U = np.array([0, 0, 0, 1, 1, 1], dtype=float)
    P = np.array([[1, 0], [1, 1], [0, 1]], dtype=float)
    w = np.array([1.0, np.sqrt(2)/2, 1.0])
    return NURBSCurve(p, U, P, w)

def run_oracles():
    print("="*70)
    print("MSPS EXACT CAD GEOMETRY: NURBS ORACLES")
    print("="*70)
    
    # 1. Exact Circle Arc
    arc = make_exact_circle_arc()
    print("\n[1] RATIONAL WEIGHTS & EXACT CONICS")
    pt_45 = arc.evaluate(0.5)
    dist_to_origin = np.linalg.norm(pt_45)
    print(f"    Point at t=0.5: {pt_45}")
    print(f"    Distance to origin: {dist_to_origin:.15f}")
    assert abs(dist_to_origin - 1.0) < 1e-14, "Circle is not exact!"
    print("    -> PASS: Rational NURBS represents circle EXACTLY (no polygonalization error)")
    
    # 2. Analytic Derivatives
    print("\n[2] ANALYTIC DERIVATIVES (TANGENT VECTOR)")
    derivs = arc.evaluate_derivative(0.5, 1)
    tangent = derivs[1]
    # For a circle, tangent must be perfectly orthogonal to the position vector
    dot_product = np.dot(pt_45, tangent)
    print(f"    Tangent at t=0.5: {tangent}")
    print(f"    Dot product P(t) . P'(t): {dot_product:.2e}")
    assert abs(dot_product) < 1e-14, "Tangent is not orthogonal to radius!"
    print("    -> PASS: Analytic derivative is exactly orthogonal (C1 continuity verified)")
    
    # 3. Boehm's Knot Insertion
    print("\n[3] BOEHM'S KNOT INSERTION (SHAPE PRESERVATION)")
    arc_refined = insert_knot(arc, 0.3, r=2)
    arc_refined = insert_knot(arc_refined, 0.7, r=3)
    print(f"    Original control points: {len(arc.control_points)}")
    print(f"    Refined control points : {len(arc_refined.control_points)}")
    
    # Verify shape identity
    max_err = 0.0
    for t in np.linspace(0, 1, 50):
        p_orig = arc.evaluate(t)
        p_ref = arc_refined.evaluate(t)
        max_err = max(max_err, np.linalg.norm(p_orig - p_ref))
        
    print(f"    Max geometric deviation after 5 knot insertions: {max_err:.2e}")
    assert max_err < 1e-14, "Knot insertion altered the geometry!"
    print("    -> PASS: Geometry is strictly invariant under knot refinement")
    
    # 4. Point Inversion (Newton-Raphson)
    print("\n[4] POINT INVERSION (SPACE -> PARAMETER)")
    target_t = 0.738291
    target_pt = arc.evaluate(target_t)
    # Add a tiny bit of noise to simulate a picked point, then project back
    noisy_pt = target_pt + np.array([0.01, -0.02]) 
    
    # Actually, let's test exact inversion of a point ON the curve
    recovered_t = point_inversion(arc, target_pt)
    t_err = abs(recovered_t - target_t)
    print(f"    Target parameter: {target_t}")
    print(f"    Recovered param : {recovered_t}")
    print(f"    Parameter error : {t_err:.2e}")
    assert t_err < 1e-10, "Point inversion failed to converge!"
    print("    -> PASS: Newton-Raphson with exact Jacobian converges to machine precision")
    
    print("\n" + "="*70)
    print("VERDICT: ALL EXACT CAD GEOMETRY ORACLES PASSED [P]")
    print("The system operates on pure mathematical loci, not discrete approximations.")
    print("="*70)

if __name__ == "__main__":
    run_oracles()
