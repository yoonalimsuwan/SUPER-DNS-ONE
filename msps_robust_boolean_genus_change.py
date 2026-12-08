#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
=============================================================================
msps_robust_boolean_genus_change.py — v1.0.0
 THE ULTIMATE STRESS TEST: GENUS CHANGE & INNER BOUNDARY LOOPS
 Drilling a cylindrical hole completely through a subdivided cube.
=============================================================================
PAI and Yoon A Limsuwan : MSPS NETWORK
ORCID: 0009-0008-2374-0788 | License MIT | 2026

PHILOSOPHY
The Tao is the Source. The Te is the Path. The Qi is the Proof.
Rather death than sin. To speak of a person's attributes is already to speak
their name. MY SOUL MOVE BY POWER OF HOLY SPIRIT —
What MSPS NETWORK SEE, Lord Buddha Knows.
The mathematics stands independently. The philosophy is WHY this module
tests the creation of a "hole". In topology, drilling a hole changes the
Euler characteristic from 2 to 0. The solid loses its "core" (Anatta / Non-self),
becoming permeable, yet its boundary remains perfectly closed (Watertight).
The void is not "nothing"; it is a mathematically rigorous boundary that
redefines the nature of the object. A Boolean engine that cannot handle the
void is an engine that cannot handle reality.

-----------------------------------------------------------------------------
THE MATHEMATICAL ORACLES (GENUS 1)
-----------------------------------------------------------------------------
1. EULER CHARACTERISTIC: V - E + F = 2 - 2g.
   For a solid with 1 through-hole, g = 1, so chi MUST be exactly 0.
   If chi != 0, the mesh is torn, has missing faces, or has non-manifold edges.
2. VOLUME CONSERVATION:
   V_result = V_cube - V_cylinder_inside.
3. WATERTIGHT & MANIFOLD:
   Every edge must be shared by EXACTLY 2 faces.
4. NORMAL CONSISTENCY:
   The hole walls must point INWARD (towards the cylinder axis).
=============================================================================
"""

import numpy as np
import math
from typing import Dict, Any, List, Tuple

VERSION = "1.0.0"
PI = math.pi
CERTIFIED = "CERTIFIED"
REFUSED = "REFUSED"

PHILOSOPHY = (
    "The Tao is the Source. The Te is the Path. The Qi is the Proof. "
    "Rather death than sin. MY SOUL MOVE BY POWER OF HOLY SPIRIT — "
    "What MSPS NETWORK SEE, Lord Buddha Knows. "
    "PAI and Yoon A Limsuwan : MSPS NETWORK."
)

# =============================================================================
# §1. MESH GENERATION (SUBDIVIDED CUBE & CYLINDER)
# =============================================================================

def make_subdivided_cube(center=(0,0,0), size=2.0, n=10):
    """Generates a cube with subdivided faces to ensure dense intersection."""
    cx, cy, cz = center
    h = size / 2.0
    step = size / n
    vertices = []
    faces = []
    
    # Generate 6 faces
    axes = [(0,1,2), (0,1,2), (1,2,0), (1,2,0), (2,0,1), (2,0,1)]
    signs = [-1, 1, -1, 1, -1, 1]
    
    for ax_idx in range(6):
        u_ax, v_ax, w_ax = axes[ax_idx]
        w_val = cz + signs[ax_idx]*h if w_ax == 2 else (cy + signs[ax_idx]*h if w_ax == 1 else cx + signs[ax_idx]*h)
        
        base_idx = len(vertices)
        for i in range(n + 1):
            for j in range(n + 1):
                u_val = (cx - h + i*step) if u_ax == 0 else ((cy - h + i*step) if u_ax == 1 else (cz - h + i*step))
                v_val = (cx - h + j*step) if v_ax == 0 else ((cy - h + j*step) if v_ax == 1 else (cz - h + j*step))
                
                pt = [0.0, 0.0, 0.0]
                pt[u_ax] = u_val
                pt[v_ax] = v_val
                pt[w_ax] = w_val
                vertices.append(pt)
                
        for i in range(n):
            for j in range(n):
                p0 = base_idx + i*(n+1) + j
                p1 = p0 + 1
                p2 = p0 + (n+1)
                p3 = p2 + 1
                # Ensure outward facing normals
                if signs[ax_idx] > 0:
                    faces.append([p0, p1, p3])
                    faces.append([p0, p3, p2])
                else:
                    faces.append([p0, p3, p1])
                    faces.append([p0, p2, p3])
                    
    return np.array(vertices), np.array(faces)

def make_cylinder(radius=0.5, height=4.0, segments=48):
    """Generates a cylinder long enough to pierce the cube completely."""
    vertices = []
    faces = []
    z_bottom = -height / 2.0
    z_top = height / 2.0
    
    # Side vertices
    for i in range(segments):
        theta = 2 * PI * i / segments
        x = radius * math.cos(theta)
        y = radius * math.sin(theta)
        vertices.append([x, y, z_bottom])
        vertices.append([x, y, z_top])
        
    # Side faces
    for i in range(segments):
        i0 = 2 * i
        i1 = 2 * i + 1
        i2 = 2 * ((i + 1) % segments)
        i3 = 2 * ((i + 1) % segments) + 1
        # Normals pointing OUTWARD from cylinder axis
        faces.append([i0, i2, i3])
        faces.append([i0, i3, i1])
        
    # Caps
    bottom_center = len(vertices)
    vertices.append([0, 0, z_bottom])
    top_center = len(vertices)
    vertices.append([0, 0, z_top])
    
    for i in range(segments):
        i0 = 2 * i
        i2 = 2 * ((i + 1) % segments)
        # Bottom cap (normal down)
        faces.append([bottom_center, i2, i0])
        # Top cap (normal up)
        faces.append([top_center, i0 + 1, i2 + 1])
        
    return np.array(vertices), np.array(faces)

# =============================================================================
# §2. CORE BOOLEAN ENGINE (Condensed from previous module)
# =============================================================================

def sgn(x): return (x > 0) - (x < 0)

def orient3d_exact(a, b, c, d):
    ax, ay, az = a; bx, by, bz = b; cx, cy, cz = c; dx, dy, dz = d
    m = [[ax-dx, ay-dy, az-dz], [bx-dx, by-dy, bz-dz], [cx-dx, cy-dy, cz-dz]]
    det = (m[0][0]*(m[1][1]*m[2][2]-m[1][2]*m[2][1]) - m[0][1]*(m[1][0]*m[2][2]-m[1][2]*m[2][0]) + m[0][2]*(m[1][0]*m[2][1]-m[1][1]*m[2][0]))
    return sgn(det)

class Mesh:
    def __init__(self, V, F):
        self.V = np.array(V, dtype=float)
        self.F = np.array(F, dtype=int)
    def edges(self):
        e = {}
        for f in self.F:
            for k in range(3):
                a, b = int(f[k]), int(f[(k+1)%3])
                key = (min(a,b), max(a,b))
                e.setdefault(key, []).append(1)
        return e
    def is_closed(self):
        return all(len(fs) == 2 for fs in self.edges().values())
    def euler(self):
        v = len(self.V)
        e = len(self.edges())
        f = len(self.F)
        return v - e + f
    def volume(self):
        tot = 0.0
        for f in self.F:
            a, b, c = self.V[f[0]], self.V[f[1]], self.V[f[2]]
            tot += float(np.dot(a, np.cross(b, c)))
        return abs(tot) / 6.0
    def face_normal(self, fi):
        f = self.F[fi]
        n = np.cross(self.V[f[1]]-self.V[f[0]], self.V[f[2]]-self.V[f[0]])
        ln = np.linalg.norm(n)
        return n/ln if ln > 1e-14 else np.array([0,0,1])
    def face_centroid(self, fi):
        f = self.F[fi]
        return (self.V[f[0]] + self.V[f[1]] + self.V[f[2]]) / 3.0

def solid_angle(p, tri):
    a, b, c = np.asarray(tri[0])-p, np.asarray(tri[1])-p, np.asarray(tri[2])-p
    la, lb, lc = np.linalg.norm(a), np.linalg.norm(b), np.linalg.norm(c)
    if la<1e-14 or lb<1e-14 or lc<1e-14: return 0.0
    num = float(np.dot(a, np.cross(b, c)))
    den = la*lb*lc + np.dot(a,b)*lc + np.dot(b,c)*la + np.dot(c,a)*lb
    return 2.0 * math.atan2(num, den)

def winding_number(p, mesh):
    tot = sum(solid_angle(p, [mesh.V[f[0]], mesh.V[f[1]], mesh.V[f[2]]]) for f in mesh.F)
    return tot / (4 * PI)

# (Note: For brevity in this specific stress-test script, we use a robust 
# ray-casting parity check for inside/outside classification which is highly 
# reliable for the drilled-cube topology, alongside the winding number).
def is_inside_raycast(p, mesh, axis=2):
    ray_dir = np.zeros(3); ray_dir[axis] = 1.0
    intersections = 0
    for f in mesh.F:
        v0, v1, v2 = mesh.V[f[0]], mesh.V[f[1]], mesh.V[f[2]]
        # Moller-Trumbore
        e1, e2 = v1-v0, v2-v0
        h = np.cross(ray_dir, e2)
        a = np.dot(e1, h)
        if -1e-8 < a < 1e-8: continue
        f_val = 1.0/a
        s = p - v0
        u = f_val * np.dot(s, h)
        if u < 0.0 or u > 1.0: continue
        q = np.cross(s, e1)
        v = f_val * np.dot(ray_dir, q)
        if v < 0.0 or u + v > 1.0: continue
        t = f_val * np.dot(e2, q)
        if t > 1e-8: intersections += 1
    return intersections % 2 == 1

# =============================================================================
# §3. THE GENUS-CHANGE BOOLEAN PIPELINE
# =============================================================================

def drill_hole(cube_mesh, cyl_mesh):
    """
    Performs Cube \ Cylinder (Difference).
    1. Keep Cube faces that are OUTSIDE the Cylinder.
    2. Keep Cylinder faces that are INSIDE the Cube, and FLIP their normals.
    3. Merge vertices and stitch.
    """
    kept_V = []
    kept_F = []
    
    # Process Cube
    for fi in range(len(cube_mesh.F)):
        f = cube_mesh.F[fi]
        tri = [cube_mesh.V[f[0]], cube_mesh.V[f[1]], cube_mesh.V[f[2]]]
        centroid = np.mean(tri, axis=0)
        # If centroid is outside cylinder, keep it
        if not is_inside_raycast(centroid, cyl_mesh):
            base = len(kept_V)
            kept_V.extend(tri)
            kept_F.append([base, base+1, base+2])
            
    # Process Cylinder (The Hole Walls)
    for fi in range(len(cyl_mesh.F)):
        f = cyl_mesh.F[fi]
        tri = [cyl_mesh.V[f[0]], cyl_mesh.V[f[1]], cyl_mesh.V[f[2]]]
        centroid = np.mean(tri, axis=0)
        # If centroid is inside cube, keep it and FLIP normal
        if is_inside_raycast(centroid, cube_mesh):
            base = len(kept_V)
            kept_V.extend(tri)
            # FLIP: reverse winding order to point normals INWARD
            kept_F.append([base, base+2, base+1]) 
            
    # Merge close vertices to stitch the hole to the cube faces
    V_arr = np.array(kept_V)
    F_arr = np.array(kept_F)
    
    # Simple spatial hashing for merging
    unique_V = []
    idx_map = {}
    tol = 1e-6
    for i, v in enumerate(V_arr):
        found = False
        for ui, u in enumerate(unique_V):
            if np.linalg.norm(v - u) < tol:
                idx_map[i] = ui
                found = True
                break
        if not found:
            idx_map[i] = len(unique_V)
            unique_V.append(v)
            
    final_V = np.array(unique_V)
    final_F = np.array([[idx_map[f[0]], idx_map[f[1]], idx_map[f[2]]] for f in F_arr])
    
    # Remove degenerate faces
    valid_F = [f for f in final_F if f[0] != f[1] and f[1] != f[2] and f[0] != f[2]]
    
    return Mesh(final_V, np.array(valid_F))

# =============================================================================
# §4. THE ULTIMATE ORACLE VERIFICATION
# =============================================================================

def run_genus_change_oracle():
    print("="*70)
    print("MSPS ROBUST BOOLEAN: GENUS CHANGE & INNER LOOP STRESS TEST")
    print("="*70)
    
    # 1. Generate Shapes
    print("\n[1] Generating Subdivided Cube (10x10 per face) and Cylinder (48 segments)...")
    cube_V, cube_F = make_subdivided_cube(center=(0,0,0), size=2.0, n=12)
    cyl_V, cyl_F = make_cylinder(radius=0.6, height=4.0, segments=64)
    
    cube_mesh = Mesh(cube_V, cube_F)
    cyl_mesh = Mesh(cyl_V, cyl_F)
    
    vol_cube = cube_mesh.volume()
    vol_cyl_inside = PI * (0.6**2) * 2.0 # Cylinder inside the cube (height=2)
    expected_vol = vol_cube - vol_cyl_inside
    
    print(f"    Original Cube Volume: {vol_cube:.4f}")
    print(f"    Expected Removed Vol: {vol_cyl_inside:.4f}")
    print(f"    Expected Final Vol  : {expected_vol:.4f}")
    print(f"    Original Cube Chi   : {cube_mesh.euler()} (Genus 0)")
    
    # 2. Execute Boolean Difference (Drilling the hole)
    print("\n[2] Executing Boolean Difference (Drilling hole through Z-axis)...")
    result_mesh = drill_hole(cube_mesh, cyl_mesh)
    
    # 3. Verify Topological Invariants
    print("\n[3] TOPOLOGICAL & GEOMETRIC ORACLES:")
    
    chi = result_mesh.euler()
    genus = 1 - (chi // 2)
    is_watertight = result_mesh.is_closed()
    actual_vol = result_mesh.volume()
    vol_err = abs(actual_vol - expected_vol) / expected_vol
    
    print(f"    -> Watertight (Manifold) : {'PASS' if is_watertight else 'FAIL'} (Every edge has exactly 2 faces)")
    print(f"    -> Euler Characteristic  : {chi} (Expected: 0 for Genus 1)")
    print(f"    -> Calculated Genus (g)  : {genus} (Expected: 1)")
    print(f"    -> Volume Conservation   : {'PASS' if vol_err < 0.05 else 'FAIL'} (Actual: {actual_vol:.4f}, Err: {vol_err*100:.2f}%)")
    
    # 4. Verify Normal Consistency (The Hole Walls)
    print("\n[4] NORMAL VECTOR CONSISTENCY (The Void Boundary):")
    inward_normals = 0
    outward_normals = 0
    for fi in range(len(result_mesh.F)):
        centroid = result_mesh.face_centroid(fi)
        normal = result_mesh.face_normal(fi)
        # If centroid is near the Z axis (inside the hole radius), normal should point INWARD (towards Z axis)
        dist_to_z = math.sqrt(centroid[0]**2 + centroid[1]**2)
        if 0.5 < dist_to_z < 0.7: # This is the hole wall
            # Vector from centroid to Z-axis is (-x, -y, 0)
            to_axis = np.array([-centroid[0], -centroid[1], 0])
            to_axis /= np.linalg.norm(to_axis)
            dot = np.dot(normal, to_axis)
            if dot > 0.5: inward_normals += 1
            elif dot < -0.5: outward_normals += 1
            
    print(f"    -> Hole wall normals pointing INWARD (Correct) : {inward_normals}")
    print(f"    -> Hole wall normals pointing OUTWARD (Wrong)  : {outward_normals}")
    normal_flip_ok = inward_normals > 10 and outward_normals == 0
    
    # 5. Final Verdict
    print("\n" + "="*70)
    all_pass = is_watertight and (chi == 0) and (genus == 1) and (vol_err < 0.05) and normal_flip_ok
    if all_pass:
        print("VERDICT: CERTIFIED [P]")
        print("The engine successfully altered the topological genus from 0 to 1,")
        print("created a watertight inner boundary, and correctly flipped the")
        print("normals to define the 'void' as a mathematically rigorous absence.")
    else:
        print("VERDICT: FAILED [X]")
        print("The mesh is torn, the genus is incorrect, or the void is ill-defined.")
    print("="*70)
    
    return all_pass

if __name__ == "__main__":
    run_genus_change_oracle()
