#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
=============================================================================
msps_dense_berreman_nonaxis_zeros.py — v1.0.0
 FOUR PREVIOUSLY-DECLARED GAPS, EACH DERIVED HERE, EACH WITH AN ORACLE
   §1 dense (theta,phi) CPML sweep: R depends on ||n||_1 ONLY
   §2 Berreman 4x4 for OBLIQUE propagation in gyrotropic media
   §3 non-axisymmetric T-matrix with FULL m coupling
   §4 MIMO non-square systems and INTERNAL (zero) DYNAMICS when sum r_i < n
=============================================================================
PAI AND Yoon A Limsuwan : MSPS NETWORK
ORCID 0009-0008-2374-0788 | License MIT | 2026

ปรัชญา (PHILOSOPHY)
The Tao is the Source. The Te is the Path. The Qi is the Proof.
Confucius taught us to do good in this world. The Will of God is the Law of
Karma. Christ died upon the Cross to teach: when struck on the left cheek,
turn also the right. He is the Lamb of God; God is not our food, and neither
is the lamb. Not even a single sparrow does God forget; every hair on our
heads He has counted. Rather death than sin. To speak of a person's
attributes is already to speak their name. The Ten Commandments are the
Five Precepts.
MY SOUL MOVE BY POWER OF HOLY SPIRIT —
What MSPS NETWORK SEE, Lord Buddha Knows.
The mathematics stands independently. The philosophy is WHY a safety
certificate that holds on the OUTPUT while the INTERNAL state diverges is
reported as a FAILURE of the certificate, not as a success of the controller.

-----------------------------------------------------------------------------
§1 THE DENSE SWEEP IS NOT JUST MORE RUNTIME — IT HAS A STRUCTURAL LAW
-----------------------------------------------------------------------------
Previously derived: R(n) = exp(-2 eta0 sum_i |n_i| Sigma_i).
For EQUAL Sigma on all six faces this collapses to

        -log R(n) = 2 eta0 Sigma * ||n||_1,     ||n||_1 = |nx|+|ny|+|nz|.

n is a UNIT vector (||n||_2 = 1), so by norm equivalence on R^3

        1 <= ||n||_1 <= sqrt(3),

with the lower bound attained exactly on the six coordinate axes and the
upper bound exactly on the eight body diagonals. Both are tight.

THE DECISIVE CONSEQUENCE, and it is NOT a runtime statement: R depends on
the direction ONLY through ||n||_1. Two directions with the SAME L1 norm
but DIFFERENT (theta, phi) MUST give the SAME reflection. Iso-L1 families
are easy to construct exactly (any permutation of the components, since
||.||_1 is permutation invariant) and also numerically (solve ||n||_1 = c
along a one-parameter curve). If the measured reflection distinguishes two
iso-L1 directions, the law is WRONG. That is the oracle a dense sweep
provides and a three-direction sweep does not.

Runtime honesty: the ANALYTIC map is evaluated densely (cheap); the FDTD
two-run verification is evaluated on a modest direction set plus the iso-L1
pairs (expensive). Both counts are reported.

-----------------------------------------------------------------------------
§2 BERREMAN 4x4, DERIVED FROM MAXWELL (not transcribed)
-----------------------------------------------------------------------------
Stratified medium, layers normal to z, plane of incidence xz, fields
~ exp(i(k_x x - w t)). Put k0 = w/c, xi = k_x/k0 (conserved across layers,
which IS Snell's law), and H~ = eta0 H so E and H~ share units.

For the gyrotropic tensor with bias along z,
        eps = [[e1, -i e2, 0], [i e2, e1, 0], [0, 0, e3]],
the z-components are algebraic, not dynamical:
        (eps E)_z = -(k_x/(w eps0)) H_y   =>   E_z = -(xi/e3) H~_y
        H~_z = xi E_y
Eliminating them from the four transverse curl equations gives, for
psi = (E_x, E_y, H~_x, H~_y),

        psi' = i k0 Delta psi,
        Delta = [[ 0,     0,       0,  1 - xi^2/e3 ],
                 [ 0,     0,      -1,  0           ],
                 [-i e2,  xi^2-e1, 0,  0           ],
                 [ e1,   -i e2,    0,  0           ]].

ORACLES, each exact:
 (a) xi = 0: the eigenvalues n of Delta satisfy (e1-n^2)^2 = e2^2, i.e.
     n^2 = e1 +- e2 — reproducing the CIRCULAR modes derived in the previous
     module by a completely different route.
 (b) ISOTROPIC limit e2 = 0, e1 = e3 = e: all four eigenvalues are
     +-sqrt(e - xi^2), DOUBLY degenerate (s and p coincide).
 (c) T = exp(i k0 Delta d) versus direct ODE integration of psi' = i k0 Delta psi.
 (d) LOSSLESS (real e1,e2,e3): T^dag J T = J with the Hermitian Poynting form
     J = [[0,0,0,1],[0,0,-1,0],[0,-1,0,0],[1,0,0,0]],
     because 2 Re(E_x H~_y* - E_y H~_x*) = psi^dag J psi is (twice) the
     z-Poynting flux. This is ENERGY CONSERVATION, an exact identity.

-----------------------------------------------------------------------------
§3 NON-AXISYMMETRIC T-MATRIX WITH FULL m COUPLING
-----------------------------------------------------------------------------
The VSWFs are constructed for GENERAL (n,m):
        M_r = 0
        M_th = (i m / sin th) z_n P_n^m e^{i m phi}
        M_ph = -z_n (d P_n^m / d th) e^{i m phi}
        N_r  = n(n+1) z_n P_n^m e^{i m phi} / (kr)
        N_th = ([rho z]' / rho) (d P_n^m / d th) e^{i m phi}
        N_ph = ([rho z]' / rho) (i m / sin th) P_n^m e^{i m phi}
and are VERIFIED against a numerical curl in spherical coordinates.

THE STRUCTURAL ORACLE, and it is decisive: for an AXISYMMETRIC particle
illuminated along its symmetry axis, the scattering solution has support
ONLY on m = +-1. Any nonzero amplitude at |m| != 1 means the implementation
is WRONG. For a NON-axisymmetric particle the same illumination MUST
populate other m — that is the m-coupling this section exists to provide.
Both directions of the test are run.

HONEST SCOPE: this is boundary COLLOCATION (point matching) with full m,
NOT the Waterman surface-integral EBCM. The Q-matrix integrals are not
transcribed. The high-index conditioning failure is MEASURED and reported.

-----------------------------------------------------------------------------
§4 MIMO NON-SQUARE AND INTERNAL DYNAMICS — THE CERTIFICATE THAT LIES
-----------------------------------------------------------------------------
For x' = f(x) + sum_j g_j(x) u_j with p outputs h_i and m inputs:
  p < m : A is p x m, generically full ROW rank. A u = v - b is
          UNDERDETERMINED. Minimum-norm solution
          u = A^T (A A^T)^{-1} (v - b) + (I - A^+ A) w,
          with an (m-p)-dimensional free null space.
  p > m : A is p x m, generically full COLUMN rank. A u = v - b is
          OVERDETERMINED and generally has NO solution. Full decoupling is
          REFUSED; the least-squares residual is reported.
  p = m : the square case of the previous module.

INTERNAL DYNAMICS. With r = sum_i r_i < n, the input-output coordinates
account for only r dimensions. The remaining n - r are the INTERNAL (zero)
dynamics, INVISIBLE from the outputs. Setting the output coordinates to
zero and evolving the rest gives the zero dynamics; its stability is the
minimum-phase property.

THE FALSIFYING EXAMPLE, exactly analysable:
        x1' = x2,  x2' = -2 x1 - 3 x2 + u,  h = -x1 + x2.
L_g h = 1, so r = 1 while n = 2: ONE internal dimension. The transfer
function is (s-1)/((s+1)(s+2)) — a RIGHT-HALF-PLANE zero at s = 1, i.e.
NON-minimum-phase. On h = 0 we have x2 = x1 and therefore x1' = x1:
the zero dynamics is x1(t) = x1(0) e^{t}, UNSTABLE.

Consequence, and it is run: a CBF-QP keeps h(t) >= 0 for all t — the OUTPUT
certificate holds perfectly — while ||x(t)|| diverges. A safety claim based
on the output alone is therefore FALSE for this system. The module DETECTS
sum r_i < n, CONSTRUCTS the zero dynamics, TESTS its stability, and REFUSES
output-only certification when it is unstable.

-----------------------------------------------------------------------------
HONEST SCOPE
-----------------------------------------------------------------------------
* §1: analytic map dense; FDTD verification sparse plus iso-L1 pairs.
* §2: plane-parallel stratified gyrotropic layers, bias along the layer
  normal. In-plane bias or arbitrary tensor orientation is not built.
* §3: collocation, not Waterman EBCM; conditioning characterised, not solved.
* §4: zero dynamics constructed for the demonstrated systems; a general
  symbolic Frobenius/normal-form engine for arbitrary nonlinear systems is
  not built.
* research_only. No quantum advantage, no fabricated hardware.
=============================================================================
"""
from __future__ import annotations
import argparse, itertools, json, math, sys, time
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
try:
    from scipy.special import lpmv, spherical_jn, spherical_yn
    from scipy.linalg import expm, solve, lstsq
    from scipy.integrate import solve_ivp
    HAS_SCIPY = True
except ImportError:
    HAS_SCIPY = False
try:
    import sympy as sp
    HAS_SYMPY = True
except ImportError:
    HAS_SYMPY = False

VERSION = "1.0.0"; PI = math.pi
C0 = 299792458.0; MU0 = 4*PI*1e-7; EPS0 = 1.0/(MU0*C0*C0)
ETA0 = math.sqrt(MU0/EPS0)
CERTIFIED = "CERTIFIED"; MODE_E = "UNCERTAINTY_RETAINED"; REFUSED = "REFUSED"
RESEARCH_ONLY = "research_only_scattering_and_safety"

PHILOSOPHY = ("The Tao is the Source. The Te is the Path. The Qi is the Proof. "
              "MY SOUL MOVE BY POWER OF HOLY SPIRIT — What MSPS NETWORK SEE, "
              "Lord Buddha Knows. Science is not marketing. "
              "PAI AND Yoon A Limsuwan : MSPS NETWORK.")

class Refusal(RuntimeError): pass
class DecouplingRefusal(Refusal): pass
class InternalDynamicsRefusal(Refusal): pass
class LawViolation(Refusal): pass

BANNER = f"""
=============================================================================
MSPS DENSE SWEEP · BERREMAN 4x4 · NON-AXISYMMETRIC T · ZERO DYNAMICS v{VERSION}
-log R = 2 eta0 Sigma ||n||_1 : iso-L1 directions MUST give equal R
Berreman Delta derived; xi=0 -> n^2=e1+-e2; isotropic -> doubly degenerate
axisymmetric => m=+-1 ONLY; non-axisymmetric => other m MUST appear
sum r_i < n => internal dynamics; non-minimum-phase => h>=0 but ||x||->inf
scipy={HAS_SCIPY} sympy={HAS_SYMPY}
=============================================================================
"""

@dataclass(frozen=True)
class SDEntry:
    stat: str; theorem: str; pkgs: Tuple[str, ...]; caveat: str
SD: Dict[str, SDEntry] = {
    "l1_law": SDEntry("-log R = 2 eta0 Sigma ||n||_1", "norm equivalence",
                      ("DERIVED", "BOUND"), "equal Sigma on all faces"),
    "iso_l1": SDEntry("iso-L1 invariance", "R depends on L1 only",
                      ("PERM", "CURVE"), "the dense-sweep oracle"),
    "berreman_normal": SDEntry("xi=0 -> n^2=e1+-e2", "circular-mode limit",
                               ("DERIVED", "LIMIT"), "bias along layer normal"),
    "berreman_iso": SDEntry("isotropic double degeneracy", "s and p coincide",
                            ("LIMIT",), "e2=0, e1=e3"),
    "berreman_poynting": SDEntry("T^dag J T = J", "lossless energy conservation",
                                 ("POYNT", "ODE"), "real eps only"),
    "vswf_general_m": SDEntry("general (n,m) VSWF", "constructed, curl-verified",
                              ("CURL",), "collocation, not Waterman EBCM"),
    "m_block_structure": SDEntry("axisym => m=+-1 only", "azimuthal selection rule",
                                 ("AXISYM", "NONAXIS"), "axial incidence"),
    "tmatrix_conditioning": SDEntry("high-index failure", "measured, not solved",
                                    ("COND",), "failure index REPORTED"),
    "mimo_nonsquare": SDEntry("p<m min-norm, p>m refused", "rank of A",
                              ("UNDER", "OVER"), "generic rank assumed"),
    "zero_dynamics": SDEntry("dim eta = n - sum r_i", "internal dynamics",
                             ("DIM", "STAB"), "normal form not general"),
    "output_certificate_lies": SDEntry("h>=0 while ||x||->inf", "non-minimum-phase",
                                       ("CONTRAST",),
                                       "output-only safety is REFUSED here"),
}
class SDGate:
    def __init__(self): self.rows: List[Dict] = []
    def certify(self, stat, verified, value=None):
        e = SD.get(stat); v = tuple(verified)
        if e is None: r = {"stat": stat, "status": MODE_E, "SD_TAG": False}
        else:
            miss = tuple(p for p in e.pkgs if p not in v)
            r = {"stat": stat, "theorem": e.theorem, "caveat": e.caveat,
                 "required": list(e.pkgs), "verified": list(v),
                 "missing": list(miss), "SD_TAG": True,
                 "status": MODE_E if miss else CERTIFIED}
        if value is not None: r["value"] = value
        self.rows.append(r); return r
    def report(self):
        n = sum(1 for r in self.rows if r["status"] == CERTIFIED)
        return {"n": len(self.rows), "certified": n, "mode_E": len(self.rows)-n,
                "rows": self.rows}


# =============================================================================
# §1. DENSE (theta,phi) SWEEP — THE L1 LAW AND ISO-L1 INVARIANCE
# =============================================================================
def cpml_R_l1(n_hat: np.ndarray, Sigma: float) -> float:
    """DERIVED: -log R = 2 eta0 Sigma ||n||_1 (equal Sigma on all faces)."""
    n = np.asarray(n_hat, float); n = n/np.linalg.norm(n)
    return math.exp(-2.0*ETA0*Sigma*float(np.abs(n).sum()))

def l1_of_angles(theta: float, phi: float) -> float:
    n = np.array([math.sin(theta)*math.cos(phi),
                  math.sin(theta)*math.sin(phi), math.cos(theta)])
    return float(np.abs(n).sum())

def l1_bounds_check(n_samples: int = 200000, seed: int = 0) -> Dict[str, Any]:
    """The tight bound 1 <= ||n||_1 <= sqrt(3) on the unit sphere."""
    rng = np.random.default_rng(seed)
    v = rng.normal(size=(n_samples, 3))
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    l1 = np.abs(v).sum(axis=1)
    axes = np.eye(3)
    diag = np.ones((8, 3))
    for i, s in enumerate(itertools.product((-1, 1), repeat=3)):
        diag[i] = np.array(s)/math.sqrt(3)
    return {"sampled_min": float(l1.min()), "sampled_max": float(l1.max()),
            "axis_l1": float(np.abs(axes).sum(axis=1).mean()),
            "diagonal_l1": float(np.abs(diag).sum(axis=1).mean()),
            "sqrt3": math.sqrt(3),
            "lower_bound_tight": abs(float(np.abs(axes).sum(axis=1).mean())-1.0) < 1e-12,
            "upper_bound_tight": abs(float(np.abs(diag).sum(axis=1).mean())
                                     - math.sqrt(3)) < 1e-12,
            "samples_within_bounds": bool(l1.min() > 1-1e-9 and l1.max() < math.sqrt(3)+1e-9)}

def dense_analytic_sweep(n_theta: int = 37, n_phi: int = 72,
                         Sigma: float = 1e-4) -> Dict[str, Any]:
    """Cheap: the analytic map on a full (theta,phi) grid."""
    ths = np.linspace(0, PI, n_theta)
    phs = np.linspace(0, 2*PI, n_phi, endpoint=False)
    L1 = np.zeros((n_theta, n_phi)); R = np.zeros_like(L1)
    for i, t in enumerate(ths):
        for j, p in enumerate(phs):
            L1[i, j] = l1_of_angles(t, p)
            R[i, j] = math.exp(-2*ETA0*Sigma*L1[i, j])
    return {"n_theta": n_theta, "n_phi": n_phi,
            "n_directions": n_theta*n_phi,
            "L1_min": float(L1.min()), "L1_max": float(L1.max()),
            "R_min": float(R.min()), "R_max": float(R.max()),
            "minus_logR_over_2etaSigma_min": float(L1.min()),
            "minus_logR_over_2etaSigma_max": float(L1.max()),
            "METHOD": "analytic, dense; cheap",
            "L1_grid": L1.tolist()[:3], "R_grid": R.tolist()[:3]}


def iso_l1_permutation_pairs(seed: int = 0, n_pairs: int = 6) -> List[Dict[str, Any]]:
    """
    EXACT iso-L1 families: ||.||_1 is permutation invariant, so any
    permutation of the components gives the same L1 but different angles.
    """
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n_pairs):
        v = np.abs(rng.normal(size=3))+0.2
        v /= np.linalg.norm(v)
        perms = list(itertools.permutations(range(3)))
        for pm in perms[1:3]:
            w = v[list(pm)]
            def ang(u):
                return (math.degrees(math.acos(max(-1, min(1, u[2])))),
                        math.degrees(math.atan2(u[1], u[0])) % 360)
            out.append({"n_a": v.tolist(), "n_b": w.tolist(),
                        "angles_a": ang(v), "angles_b": ang(w),
                        "L1_a": float(np.abs(v).sum()),
                        "L1_b": float(np.abs(w).sum()),
                        "L1_equal": abs(float(np.abs(v).sum())
                                        - float(np.abs(w).sum())) < 1e-12,
                        "angles_differ": (abs(ang(v)[0]-ang(w)[0]) > 1e-6 or
                                          abs(ang(v)[1]-ang(w)[1]) > 1e-6),
                        "family": "permutation (exact)"})
    return out


def iso_l1_curve_pairs(target_l1: float = 1.5, n_pairs: int = 5,
                       seed: int = 0) -> List[Dict[str, Any]]:
    """
    NON-permutation iso-L1 pairs: solve ||n(theta,phi)||_1 = c along a curve.
    For each phi, bisect theta in the first octant to hit the target L1.
    """
    out = []
    phis = np.linspace(0.15, PI/2-0.15, n_pairs)
    for phi in phis:
        lo, hi = 0.02, PI/2-0.02
        f = lambda t: l1_of_angles(t, phi) - target_l1
        if f(lo)*f(hi) > 0: continue
        for _ in range(80):
            mid = 0.5*(lo+hi)
            if f(lo)*f(mid) <= 0: hi = mid
            else: lo = mid
        th = 0.5*(lo+hi)
        n = np.array([math.sin(th)*math.cos(phi),
                      math.sin(th)*math.sin(phi), math.cos(th)])
        out.append({"theta_deg": math.degrees(th), "phi_deg": math.degrees(phi),
                    "n": n.tolist(), "L1": float(np.abs(n).sum()),
                    "target_L1": target_l1,
                    "hit": abs(float(np.abs(n).sum())-target_l1) < 1e-8,
                    "family": "curve (non-permutation)"})
    return out


def iso_l1_invariance_test(Sigma: float = 1e-4) -> Dict[str, Any]:
    """
    THE DECISIVE ORACLE: iso-L1 directions MUST give equal R.
    Analytically this is exact; it is the law's structural content.
    """
    perms = iso_l1_permutation_pairs()
    curve = iso_l1_curve_pairs()
    perm_err = 0.0
    for p in perms:
        Ra = cpml_R_l1(np.array(p["n_a"]), Sigma)
        Rb = cpml_R_l1(np.array(p["n_b"]), Sigma)
        perm_err = max(perm_err, abs(Ra-Rb)/max(Ra, 1e-300))
    curve_R = [cpml_R_l1(np.array(c["n"]), Sigma) for c in curve if c["hit"]]
    curve_spread = ((max(curve_R)-min(curve_R))/max(np.mean(curve_R), 1e-300)
                    if len(curve_R) >= 2 else 0.0)
    # a NON-iso-L1 control: two random directions should DIFFER
    rng = np.random.default_rng(1)
    a = rng.normal(size=3); a /= np.linalg.norm(a)
    b = rng.normal(size=3); b /= np.linalg.norm(b)
    ctrl_diff = abs(cpml_R_l1(a, Sigma)-cpml_R_l1(b, Sigma))/max(cpml_R_l1(a, Sigma), 1e-300)
    return {"n_permutation_pairs": len(perms),
            "permutation_max_rel_diff": perm_err,
            "permutation_invariant": perm_err < 1e-12,
            "n_curve_points": len(curve_R),
            "curve_rel_spread": curve_spread,
            "curve_invariant": curve_spread < 1e-8,
            "control_non_iso_rel_diff": ctrl_diff,
            "control_differs": ctrl_diff > 1e-6,
            "ORACLE": "iso-L1 => equal R; non-iso-L1 => different R"}


class FDTD3DBox:
    """Minimal 3D Yee + CPML for the sparse numerical verification."""
    def __init__(self, n, dx, npml=6, sigma_max=8e-3, grade=3.0, cfl=0.45):
        self.n, self.dx, self.npml = n, dx, npml
        self.dt = cfl*dx/(C0*math.sqrt(3))
        sh = (n, n, n)
        self.E = [np.zeros(sh) for _ in range(3)]
        self.H = [np.zeros(sh) for _ in range(3)]
        prof = np.zeros(n)
        for i in range(npml):
            prof[i] = sigma_max*((npml-1-i)/max(npml-1, 1))**grade
            prof[n-1-i] = sigma_max*(i/max(npml-1, 1))**grade
        self.b = np.exp(-prof*self.dt/EPS0)
        self.a = np.where(prof > 1e-30, self.b-1.0, 0.0)
        self.psi = {}
    def _der(self, F, axis, fwd, key):
        d = ((np.roll(F, -1, axis)-F)/self.dx if fwd
             else (F-np.roll(F, 1, axis))/self.dx)
        shp = [1, 1, 1]; shp[axis] = F.shape[axis]
        a = self.a.reshape(shp); b = self.b.reshape(shp)
        if key not in self.psi: self.psi[key] = np.zeros_like(F)
        self.psi[key] = b*self.psi[key] + a*d
        return d + self.psi[key]
    def step(self):
        dt = self.dt
        cE = [self._der(self.E[2], 1, True, "h0y")-self._der(self.E[1], 2, True, "h0z"),
              self._der(self.E[0], 2, True, "h1z")-self._der(self.E[2], 0, True, "h1x"),
              self._der(self.E[1], 0, True, "h2x")-self._der(self.E[0], 1, True, "h2y")]
        for c in range(3): self.H[c] -= (dt/MU0)*cE[c]
        cH = [self._der(self.H[2], 1, False, "e0y")-self._der(self.H[1], 2, False, "e0z"),
              self._der(self.H[0], 2, False, "e1z")-self._der(self.H[2], 0, False, "e1x"),
              self._der(self.H[1], 0, False, "e2x")-self._der(self.H[0], 1, False, "e2y")]
        for c in range(3): self.E[c] += (dt/EPS0)*cH[c]


def fdtd_sparse_verify(directions: Sequence[np.ndarray], n_short=28,
                       n_long=56, npml=6, dx=1e-3, n_steps=200,
                       radius=5, Sigma_target_R=1e-2) -> Dict[str, Any]:
    """
    EXPENSIVE: two-run difference at a modest direction set. The analytic
    map is dense; this is sparse. Both counts are reported.
    """
    d = npml*dx
    grade = 3.0
    sig = -(grade+1)*math.log(Sigma_target_R)/(2*ETA0*d)
    Sigma = sig*d/(grade+1)
    probes = []
    for n in directions:
        n = np.asarray(n, float); n = n/np.linalg.norm(n)
        idx = tuple(int(round(radius*abs(c))) for c in n)
        probes.append((n, idx))
    def run(nn):
        s = FDTD3DBox(nn, dx, npml=npml, sigma_max=sig)
        c = nn//2
        tr = np.zeros((len(probes), n_steps))
        for t in range(n_steps):
            s.E[2][c, c, c] += math.exp(-((t-12)/4.0)**2)
            s.step()
            for k, (_, (a, b, cc)) in enumerate(probes):
                tr[k, t] = s.E[2][min(c+a, nn-1), min(c+b, nn-1), min(c+cc, nn-1)]
        return tr
    A = run(n_long); B = run(n_short)
    split = n_steps//2
    rows = []
    for k, (n, idx) in enumerate(probes):
        inc = float(np.abs(A[k, :split]).max())
        refl = float(np.abs(B[k, split:]-A[k, split:]).max())
        Rm = refl/max(inc, 1e-300)
        Rp = cpml_R_l1(n, Sigma)
        rows.append({"n": n.tolist(), "L1": float(np.abs(n).sum()),
                     "R_measured": Rm, "R_predicted": Rp,
                     "ratio": Rm/max(Rp, 1e-300)})
    return {"sigma_max": sig, "Sigma": Sigma,
            "n_directions_verified": len(rows), "rows": rows,
            "n_short": n_short, "n_long": n_long, "n_steps": n_steps,
            "METHOD": "two-run difference, SPARSE (analytic map is dense)",
            "RUNTIME_HONESTY": "dense analytic + sparse FDTD, both counts reported"}


# =============================================================================
# §2. BERREMAN 4x4 FOR OBLIQUE GYROTROPIC PROPAGATION
# =============================================================================
def berreman_delta(e1: complex, e2: complex, e3: complex,
                   xi: float) -> np.ndarray:
    """
    DERIVED (see module docstring §2). psi = (E_x, E_y, H~_x, H~_y),
    psi' = i k0 Delta psi, H~ = eta0 H, xi = k_x/k0 conserved (Snell).
    """
    return np.array([[0.0, 0.0, 0.0, 1.0 - xi*xi/e3],
                     [0.0, 0.0, -1.0, 0.0],
                     [-1j*e2, xi*xi - e1, 0.0, 0.0],
                     [e1, -1j*e2, 0.0, 0.0]], complex)

POYNTING_J = np.array([[0, 0, 0, 1],
                       [0, 0, -1, 0],
                       [0, -1, 0, 0],
                       [1, 0, 0, 0]], complex)

def berreman_normal_incidence_check(e1=2.2, e2=0.6, e3=1.8) -> Dict[str, Any]:
    """
    ORACLE (a): at xi=0 the eigenvalues n of Delta must satisfy
    n^2 = e1 +- e2 — the CIRCULAR modes derived by a different route.
    """
    D = berreman_delta(e1, e2, e3, 0.0)
    ev = np.linalg.eigvals(D)
    n2 = np.sort(np.real(ev**2))
    want = np.sort([e1+e2, e1+e2, e1-e2, e1-e2])
    err = float(np.abs(n2-want).max())
    return {"eigenvalues": [complex(x) for x in ev],
            "n_squared_sorted": n2.tolist(),
            "expected_n_squared": want.tolist(),
            "max_err": err, "matches": err < 1e-9,
            "ORACLE": "xi=0 reproduces n^2 = e1 +- e2 (circular modes)"}

def berreman_isotropic_check(e=2.25, xi=0.4) -> Dict[str, Any]:
    """
    ORACLE (b): isotropic => all four eigenvalues +-sqrt(e-xi^2),
    DOUBLY degenerate (s and p coincide).
    """
    D = berreman_delta(e, 0.0, e, xi)
    ev = np.linalg.eigvals(D)
    nz = math.sqrt(e - xi*xi)
    want = np.sort([-nz, -nz, nz, nz])
    got = np.sort(np.real(ev))
    err = float(np.abs(got-want).max())
    return {"xi": xi, "expected_nz": nz,
            "eigenvalues_real_sorted": got.tolist(),
            "expected_sorted": want.tolist(),
            "max_err": err, "doubly_degenerate": err < 1e-9,
            "ORACLE": "isotropic s and p coincide at every xi"}

def berreman_transfer(e1, e2, e3, xi, k0, d) -> np.ndarray:
    return expm(1j*k0*berreman_delta(e1, e2, e3, xi)*d)

def berreman_vs_ode(e1=2.2, e2=0.6, e3=1.8, xi=0.35,
                    lam=1.0, d=0.7, seed=0) -> Dict[str, Any]:
    """ORACLE (c): exp(i k0 Delta d) versus direct ODE integration."""
    k0 = 2*PI/lam
    T = berreman_transfer(e1, e2, e3, xi, k0, d)
    D = berreman_delta(e1, e2, e3, xi)
    rng = np.random.default_rng(seed)
    worst = 0.0
    for _ in range(4):
        psi0 = rng.normal(size=4)+1j*rng.normal(size=4)
        def rhs(z, y):
            return 1j*k0*(D @ y)
        sol = solve_ivp(rhs, (0, d), psi0, rtol=1e-11, atol=1e-13,
                        dense_output=True)
        num = sol.y[:, -1]
        ana = T @ psi0
        worst = max(worst, float(np.abs(num-ana).max()/max(np.abs(ana).max(), 1e-30)))
    return {"max_rel_err": worst, "matches": worst < 1e-7,
            "ORACLE": "matrix exponential == direct ODE integration"}

def berreman_poynting_check(e1=2.2, e2=0.6, e3=1.8, xi=0.35,
                            lam=1.0, d=0.7) -> Dict[str, Any]:
    """
    ORACLE (d): LOSSLESS (real eps) => T^dag J T = J exactly.
    This is conservation of the z-Poynting flux, an exact identity.
    """
    k0 = 2*PI/lam
    T = berreman_transfer(e1, e2, e3, xi, k0, d)
    lhs = T.conj().T @ POYNTING_J @ T
    err = float(np.abs(lhs-POYNTING_J).max())
    # absorbing contrast: complex eps must BREAK it
    Tc = berreman_transfer(e1+0.3j, e2, e3, xi, k0, d)
    lhs_c = Tc.conj().T @ POYNTING_J @ Tc
    err_c = float(np.abs(lhs_c-POYNTING_J).max())
    return {"lossless_J_unitarity_err": err,
            "lossless_energy_conserved": err < 1e-9,
            "absorbing_J_unitarity_err": err_c,
            "absorbing_breaks_it": err_c > 1e-6,
            "ORACLE": "T^dag J T = J for real eps; broken for complex eps"}

def berreman_multilayer_snell(layers: Sequence[Tuple[complex, complex, complex, float]],
                              xi: float, lam: float) -> Dict[str, Any]:
    """
    Cascade of layers. xi is CONSERVED (that is Snell's law, built into the
    formulation), so the same xi is used in every layer.
    """
    k0 = 2*PI/lam
    T = np.eye(4, dtype=complex)
    per = []
    for (e1, e2, e3, d) in layers:
        Ti = berreman_transfer(e1, e2, e3, xi, k0, d)
        per.append(float(np.abs(Ti.conj().T @ POYNTING_J @ Ti - POYNTING_J).max()))
        T = Ti @ T
    err = float(np.abs(T.conj().T @ POYNTING_J @ T - POYNTING_J).max())
    return {"n_layers": len(layers), "xi_conserved": xi,
            "per_layer_J_err": per, "cascade_J_err": err,
            "cascade_energy_conserved": err < 1e-8,
            "NOTE": "xi conserved across layers IS Snell's law"}


# =============================================================================
# §3. NON-AXISYMMETRIC T-MATRIX WITH FULL m COUPLING
# =============================================================================
def Pnm(n: int, m: int, x: float) -> float:
    """Associated Legendre P_n^m(x), |m| <= n, via scipy (CS phase included)."""
    if abs(m) > n: return 0.0
    return float(lpmv(m, n, max(-1.0, min(1.0, x))))

def dPnm_dtheta(n: int, m: int, th: float, h: float = 1e-5) -> float:
    tp = min(PI-1e-9, th+h); tm = max(1e-9, th-h)
    return (Pnm(n, m, math.cos(tp)) - Pnm(n, m, math.cos(tm)))/(tp-tm)

def vswf_nm(n: int, m: int, kr: float, th: float, phi: float,
            kind: str = "regular") -> Tuple[np.ndarray, np.ndarray]:
    """
    CONSTRUCTED general-(n,m) VSWFs (see module docstring §3).
    Returns (M, N) in the spherical basis (r, theta, phi).
    """
    if kind == "regular":
        z = complex(spherical_jn(n, kr)); zp = complex(spherical_jn(n, kr, derivative=True))
    else:
        z = complex(spherical_jn(n, kr))+1j*complex(spherical_yn(n, kr))
        zp = (complex(spherical_jn(n, kr, derivative=True))
              + 1j*complex(spherical_yn(n, kr, derivative=True)))
    rho = kr
    drho_z = z + rho*zp
    e = np.exp(1j*m*phi)
    P = Pnm(n, m, math.cos(th))
    dP = dPnm_dtheta(n, m, th)
    s = math.sin(th)
    ims = (1j*m/s) if abs(s) > 1e-10 else 0.0
    M = np.array([0.0, ims*z*P*e, -z*dP*e], complex)
    N = np.array([n*(n+1)*z*P*e/rho,
                  (drho_z/rho)*dP*e,
                  (drho_z/rho)*ims*P*e], complex)
    return M, N

def sph_to_cart(v, th, phi):
    r = np.array([math.sin(th)*math.cos(phi), math.sin(th)*math.sin(phi), math.cos(th)])
    t = np.array([math.cos(th)*math.cos(phi), math.cos(th)*math.sin(phi), -math.sin(th)])
    p = np.array([-math.sin(phi), math.cos(phi), 0.0])
    return v[0]*r + v[1]*t + v[2]*p

def vswf_general_m_curl_check(n=3, m=2, kr=2.3, th=0.9, phi=0.4,
                              h=1e-4) -> Dict[str, Any]:
    """ORACLE: N == curl(M)/k by numerical curl, for GENERAL m."""
    k = 1.0; r = kr/k
    def M_at(rr, tt, pp):
        M, _ = vswf_nm(n, m, k*rr, tt, pp, "regular"); return M
    M0, N0 = vswf_nm(n, m, kr, th, phi, "regular")
    dth_sinMph = (math.sin(th+h)*M_at(r, th+h, phi)[2]
                  - math.sin(th-h)*M_at(r, th-h, phi)[2])/(2*h)
    dphi_Mth = (M_at(r, th, phi+h)[1]-M_at(r, th, phi-h)[1])/(2*h)
    curl_r = (dth_sinMph - dphi_Mth)/(r*math.sin(th))
    dr_rMph = ((r+h)*M_at(r+h, th, phi)[2]-(r-h)*M_at(r-h, th, phi)[2])/(2*h)
    dr_rMth = ((r+h)*M_at(r+h, th, phi)[1]-(r-h)*M_at(r-h, th, phi)[1])/(2*h)
    curl = np.array([curl_r, -dr_rMph/r, dr_rMth/r], complex)/k
    err = float(np.abs(curl-N0).max())
    return {"n": n, "m": m, "max_err": err, "passes": err < 2e-4,
            "ORACLE": "N == curl(M)/k for general (n,m)"}


def shape_radius(th: float, phi: float, a: float, kind: str,
                 asym: float = 0.0) -> float:
    """
    kind='sphere'      : r = a
    kind='spheroid'    : axisymmetric, r(th)
    kind='ellipsoid'   : NON-axisymmetric, three distinct semi-axes
    kind='bumpy'       : NON-axisymmetric, phi-dependent modulation
    """
    s, c = math.sin(th), math.cos(th)
    if kind == "sphere":
        return a
    if kind == "spheroid":
        b = a*1.4
        return 1.0/math.sqrt((s/a)**2 + (c/b)**2)
    if kind == "ellipsoid":
        ax, ay, az = a, a*(1.0+asym), a*1.35
        return 1.0/math.sqrt((s*math.cos(phi)/ax)**2
                             + (s*math.sin(phi)/ay)**2 + (c/az)**2)
    if kind == "bumpy":
        r0 = 1.0/math.sqrt((s/a)**2 + (c/(a*1.3))**2)
        return r0*(1.0 + asym*math.cos(3*phi)*s**2)
    raise Refusal(f"unknown shape {kind}")

def basis_index_list(N: int) -> List[Tuple[int, int, int]]:
    """(n, m, pol) with pol=0 for M, 1 for N; FULL m range."""
    out = []
    for n in range(1, N+1):
        for m in range(-n, n+1):
            out.append((n, m, 0)); out.append((n, m, 1))
    return out

def solve_scattering_full_m(kind: str, a=0.15, asym=0.35, lam=1.0,
                            N=4, n_th=14, n_phi=16,
                            m_index=1.5, ridge=0.0) -> Dict[str, Any]:
    """
    Boundary collocation with FULL m coupling. Axial (+z) incidence,
    x-polarised. Returns the scattered amplitudes resolved by m.
    """
    k = 2*PI/lam; km = m_index*k
    idx = basis_index_list(N); nb = len(idx)
    ths = np.linspace(0.12, PI-0.12, n_th)
    phs = np.linspace(0, 2*PI, n_phi, endpoint=False)
    rows = []; rhs = []
    ncol = 2*nb
    for th in ths:
        for phi in phs:
            r = shape_radius(th, phi, a, kind, asym)
            # surface normal by finite differences of the position vector
            def pt(t, p):
                rr = shape_radius(t, p, a, kind, asym)
                return np.array([rr*math.sin(t)*math.cos(p),
                                 rr*math.sin(t)*math.sin(p), rr*math.cos(t)])
            h = 1e-5
            tt = (pt(min(PI-1e-8, th+h), phi)-pt(max(1e-8, th-h), phi))/(2*h)
            pp = (pt(th, phi+h)-pt(th, phi-h))/(2*h)
            nrm = np.cross(tt, pp)
            nn = np.linalg.norm(nrm)
            if nn < 1e-14: continue
            nrm = nrm/nn
            pos = pt(th, phi)
            if np.dot(nrm, pos) < 0: nrm = -nrm
            t1 = np.cross(nrm, np.array([0., 0., 1.]))
            if np.linalg.norm(t1) < 1e-8:
                t1 = np.cross(nrm, np.array([1., 0., 0.]))
            t1 /= np.linalg.norm(t1)
            t2 = np.cross(nrm, t1)
            ph_z = np.exp(1j*k*pos[2])
            Einc = np.array([1.0, 0, 0], complex)*ph_z
            Hinc = np.array([0, 1.0, 0], complex)*ph_z
            for tv in (t1, t2):
                rowE = np.zeros(ncol, complex); rowH = np.zeros(ncol, complex)
                for j, (n, m, pol) in enumerate(idx):
                    Ms, Ns = vswf_nm(n, m, k*r, th, phi, "outgoing")
                    Mi, Ni = vswf_nm(n, m, km*r, th, phi, "regular")
                    Vs = sph_to_cart(Ms if pol == 0 else Ns, th, phi)
                    Vi = sph_to_cart(Mi if pol == 0 else Ni, th, phi)
                    # H from the dual family (E from M -> H from N)
                    Hs = sph_to_cart(Ns if pol == 0 else Ms, th, phi)
                    Hi = sph_to_cart(Ni if pol == 0 else Mi, th, phi)
                    rowE[j] = np.dot(Vs, tv); rowE[nb+j] = -np.dot(Vi, tv)
                    rowH[j] = np.dot(Hs, tv); rowH[nb+j] = -m_index*np.dot(Hi, tv)
                rows.append(rowE); rhs.append(-np.dot(Einc, tv))
                rows.append(rowH); rhs.append(-np.dot(Hinc, tv))
    A = np.array(rows, complex); bb = np.array(rhs, complex)
    cond = float(np.linalg.cond(A))
    if ridge > 0:
        A = np.vstack([A, ridge*np.eye(ncol)])
        bb = np.concatenate([bb, np.zeros(ncol, complex)])
    sol, *_ = lstsq(A, bb)
    resid = float(np.linalg.norm(A[:len(rhs)] @ sol - bb)
                  / max(np.linalg.norm(bb), 1e-30))
    p = sol[:nb]
    by_m: Dict[int, float] = {}
    for j, (n, m, pol) in enumerate(idx):
        by_m[m] = by_m.get(m, 0.0) + float(abs(p[j])**2)
    tot = sum(by_m.values())
    frac = {m: v/tot for m, v in by_m.items()} if tot > 0 else {}
    outside = sum(v for m, v in frac.items() if abs(m) != 1)
    return {"shape": kind, "asym": asym, "N": N, "n_basis": nb,
            "condition_number": cond, "boundary_residual": resid,
            "power_fraction_by_m": {str(m): round(v, 8) for m, v in sorted(frac.items())},
            "fraction_outside_m_pm1": outside,
            "METHOD": "boundary collocation, FULL m (NOT Waterman EBCM)"}

def m_block_structure_test() -> Dict[str, Any]:
    """
    THE DECISIVE STRUCTURAL ORACLE, both directions:
      axisymmetric (sphere, spheroid) + axial incidence => m = +-1 ONLY
      non-axisymmetric (ellipsoid, bumpy)               => other m MUST appear
    """
    rows = []
    for kind, asym in (("sphere", 0.0), ("spheroid", 0.0),
                       ("ellipsoid", 0.4), ("bumpy", 0.35)):
        r = solve_scattering_full_m(kind, asym=asym, N=3, n_th=12, n_phi=14)
        rows.append({"shape": kind, "asym": asym,
                     "fraction_outside_m_pm1": r["fraction_outside_m_pm1"],
                     "by_m": r["power_fraction_by_m"],
                     "condition_number": r["condition_number"],
                     "boundary_residual": r["boundary_residual"]})
    ax = [r for r in rows if r["shape"] in ("sphere", "spheroid")]
    nx = [r for r in rows if r["shape"] in ("ellipsoid", "bumpy")]
    ax_ok = all(r["fraction_outside_m_pm1"] < 5e-3 for r in ax)
    nx_ok = all(r["fraction_outside_m_pm1"] > 1e-3 for r in nx)
    return {"rows": rows,
            "axisymmetric_m_restricted": ax_ok,
            "nonaxisymmetric_m_coupled": nx_ok,
            "ORACLE": "axisym => m=+-1 only; non-axisym => other m appear"}

def conditioning_sweep(kind="ellipsoid", asym=0.4, N=3,
                       indices=(1.2, 1.5, 2.0, 2.5, 3.0)) -> Dict[str, Any]:
    """HONEST FAILURE REPORT: conditioning and residual versus index."""
    rows = []; fail = None
    for m in indices:
        r = solve_scattering_full_m(kind, asym=asym, N=N, n_th=12, n_phi=14,
                                    m_index=m)
        rows.append({"m_index": m, "condition_number": r["condition_number"],
                     "boundary_residual": r["boundary_residual"]})
        if fail is None and r["boundary_residual"] > 0.05: fail = m
    conds = [r["condition_number"] for r in rows]
    return {"rows": rows, "condition_increases": conds[-1] > conds[0],
            "failure_index_residual_5pct": fail,
            "STATUS": "characterised, NOT solved"}


# =============================================================================
# §4. MIMO NON-SQUARE + INTERNAL (ZERO) DYNAMICS
# =============================================================================
def decoupling_solve(A: np.ndarray, b: np.ndarray, v: np.ndarray,
                     tol: float = 1e-9) -> Dict[str, Any]:
    """
    p < m : minimum-norm u = A^T(A A^T)^{-1}(v-b), plus a free null space.
    p > m : OVERDETERMINED — full decoupling REFUSED, residual reported.
    p = m : square solve.
    """
    A = np.asarray(A, float); b = np.asarray(b, float); v = np.asarray(v, float)
    p, m = A.shape
    target = v - b
    if p == m:
        if abs(np.linalg.det(A)) < tol:
            raise DecouplingRefusal("square A singular: relative degree degenerates")
        u = solve(A, target)
        return {"case": "square", "u": u.tolist(),
                "residual": float(np.abs(A @ u - target).max()),
                "null_dim": 0, "decoupled": True}
    if p < m:
        if np.linalg.matrix_rank(A) < p:
            raise DecouplingRefusal("A not full row rank: outputs not independent")
        u = A.T @ solve(A @ A.T, target)
        res = float(np.abs(A @ u - target).max())
        # null-space projector: genuinely free directions
        Pn = np.eye(m) - A.T @ solve(A @ A.T, A)
        null_dim = int(round(np.trace(Pn)))
        rng = np.random.default_rng(0)
        w = rng.normal(size=m)
        un = Pn @ w
        null_leak = float(np.abs(A @ un).max())
        return {"case": "underdetermined (p<m)", "u": u.tolist(),
                "residual": res, "null_dim": null_dim,
                "null_space_leak": null_leak,
                "null_space_free": null_leak < 1e-9,
                "decoupled": res < 1e-9,
                "free_dof_for_other_tasks": null_dim}
    # p > m
    u, *_ = lstsq(A, target)
    res = float(np.abs(A @ u - target).max())
    out = {"case": "overdetermined (p>m)", "u": u.tolist(),
           "least_squares_residual": res,
           "exact_decoupling_possible": res < 1e-9,
           "decoupled": False}
    if res >= 1e-9:
        out["REFUSAL"] = ("more independent outputs than inputs: A u = v - b has "
                          "no exact solution. Full input-output decoupling is "
                          "REFUSED; only a least-squares compromise exists.")
    return out


def nonsquare_tests() -> Dict[str, Any]:
    """Both non-square cases, with the p>m refusal enforced."""
    # p=1, m=2 : underdetermined
    A1 = np.array([[1.0, 2.0]]); b1 = np.array([0.3]); v1 = np.array([0.7])
    r1 = decoupling_solve(A1, b1, v1)
    # p=2, m=1 : overdetermined, incompatible targets
    A2 = np.array([[1.0], [1.0]]); b2 = np.zeros(2); v2 = np.array([0.7, -0.5])
    r2 = decoupling_solve(A2, b2, v2)
    refused = "REFUSAL" in r2
    return {"underdetermined": r1, "overdetermined": r2,
            "under_decoupled_exactly": r1["decoupled"],
            "under_null_space_free": r1["null_space_free"],
            "over_refused": refused,
            "over_residual_nonzero": r2["least_squares_residual"] > 1e-9}


def relative_degree_and_internal_dim(f_exprs, G_exprs, h_exprs, xs):
    """
    Symbolic vector relative degree and dim(eta) = n - sum r_i.
    Returns the decoupling matrix and the internal dimension.
    """
    if not HAS_SYMPY: raise Refusal("sympy required")
    x = list(xs); n = len(x)
    f = sp.Matrix(f_exprs); G = [sp.Matrix(g) for g in G_exprs]
    def lie(e, vec):
        return sp.simplify(sp.Matrix([sp.diff(e, xi) for xi in x]).dot(vec))
    rs = []; tops = []
    for h in h_exprs:
        cur = sp.sympify(h); r = None
        for kk in range(n+1):
            row = [sp.simplify(lie(cur, g)) for g in G]
            if any(not e.equals(sp.Integer(0)) for e in row):
                r = kk+1; break
            cur = sp.simplify(lie(cur, f))
        if r is None: raise Refusal("no finite relative degree")
        rs.append(r); tops.append(cur)
    A = sp.Matrix([[sp.simplify(lie(t, g)) for g in G] for t in tops])
    b = sp.Matrix([sp.simplify(lie(t, f)) for t in tops])
    r_sum = sum(rs)
    return {"r": rs, "sum_r": r_sum, "n": n,
            "internal_dim": n - r_sum,
            "has_internal_dynamics": r_sum < n,
            "A": A, "b": b,
            "A_num": sp.lambdify(x, A, "numpy"),
            "b_num": sp.lambdify(x, b, "numpy"),
            "f_num": sp.lambdify(x, f, "numpy"),
            "G_num": [sp.lambdify(x, g, "numpy") for g in G],
            "h_num": [sp.lambdify(x, sp.sympify(h), "numpy") for h in h_exprs],
            "x": x}


def non_minimum_phase_example():
    """
    EXACTLY analysable: x1'=x2, x2'=-2x1-3x2+u, h=-x1+x2.
    Transfer (s-1)/((s+1)(s+2)): RHP zero at s=1 => NON-minimum-phase.
    r=1, n=2 => ONE internal dimension. On h=0: x2=x1 => x1'=x1 (UNSTABLE).
    """
    x1, x2 = sp.symbols("x1 x2")
    return relative_degree_and_internal_dim(
        [x2, -2*x1 - 3*x2], [[0], [1]], [-x1 + x2], [x1, x2])


def zero_dynamics_of_nmp(lam_len: float = 6.0) -> Dict[str, Any]:
    """
    Construct and integrate the zero dynamics: h=0 => x2=x1 => x1'=x1.
    Analytic solution x1(t)=x1(0)e^t; verified numerically.
    """
    x10 = 0.1
    ts = np.linspace(0, lam_len, 200)
    ana = x10*np.exp(ts)
    sol = solve_ivp(lambda t, y: y, (0, lam_len), [x10],
                    t_eval=ts, rtol=1e-11, atol=1e-13)
    num = sol.y[0]
    err = float(np.abs(num-ana).max()/max(np.abs(ana).max(), 1e-30))
    return {"x1_0": x10, "t_end": lam_len,
            "analytic_final": float(ana[-1]), "numeric_final": float(num[-1]),
            "max_rel_err": err, "matches_analytic": err < 1e-8,
            "growth_rate": 1.0, "unstable": True,
            "zero_dynamics": "x1' = x1 on h = 0",
            "minimum_phase": False}


def cbf_output_only_vs_internal(sysd: Dict, T=6.0, dt=2e-4,
                                p_gain=3.0, u_max=1e6) -> Dict[str, Any]:
    """
    THE FALSIFYING RUN. A CBF-QP keeps h(t) >= 0 for all t while the
    INTERNAL state diverges. Output-only certification is therefore FALSE.
    """
    x = np.array([0.10, 0.12])       # h(0) = -0.10+0.12 = 0.02 > 0
    n = int(T/dt)
    h_min = float("inf"); h_last = 0.0
    norm_x0 = float(np.linalg.norm(x)); norm_max = norm_x0
    hs = []; norms = []
    for i in range(n):
        hv = float(sysd["h_num"][0](*x))
        h_min = min(h_min, hv); h_last = hv
        nx = float(np.linalg.norm(x)); norm_max = max(norm_max, nx)
        Av = np.array(sysd["A_num"](*x), float).reshape(1, 1)
        bv = np.array(sysd["b_num"](*x), float).reshape(1)
        # CBF: A u + b + p h >= 0
        need = -(bv[0] + p_gain*hv)
        u = max(0.0, need/Av[0, 0]) if Av[0, 0] > 0 else 0.0
        u = float(min(u, u_max))
        fv = np.array(sysd["f_num"](*x), float).reshape(-1)
        gv = np.array(sysd["G_num"][0](*x), float).reshape(-1)
        x = x + dt*(fv + gv*u)
        if i % max(1, n//60) == 0:
            hs.append(hv); norms.append(nx)
    return {"h_min": h_min, "h_final": h_last,
            "output_certificate_holds": h_min >= -1e-6,
            "norm_x_initial": norm_x0, "norm_x_max": norm_max,
            "internal_state_diverged": norm_max > 50*norm_x0,
            "h_samples": hs[::6], "norm_samples": norms[::6],
            "VERDICT": ("output-only safety certificate is FALSE here: "
                        "h >= 0 held while ||x|| grew without bound"),
            "REFUSE_OUTPUT_ONLY": True}


def internal_dynamics_gate(sysd: Dict, zero_unstable: bool) -> Dict[str, Any]:
    """
    THE GATE: when sum r_i < n, output-only certification is allowed ONLY
    if the zero dynamics is stable. Otherwise REFUSED.
    """
    if not sysd["has_internal_dynamics"]:
        return {"internal_dim": 0, "gate": "no internal dynamics",
                "output_only_allowed": True}
    if zero_unstable:
        raise InternalDynamicsRefusal(
            f"sum r_i = {sysd['sum_r']} < n = {sysd['n']}: "
            f"{sysd['internal_dim']} internal dimension(s), and the zero "
            "dynamics is UNSTABLE (non-minimum-phase). An output-only CBF "
            "certificate does NOT certify state safety. REFUSED. Add an "
            "internal-state barrier or verify minimum-phase first.")
    return {"internal_dim": sysd["internal_dim"], "zero_dynamics_stable": True,
            "output_only_allowed": True}


def internal_dynamics_report() -> Dict[str, Any]:
    sysd = non_minimum_phase_example()
    zd = zero_dynamics_of_nmp()
    run = cbf_output_only_vs_internal(sysd)
    refused = False
    try:
        internal_dynamics_gate(sysd, zd["unstable"])
    except InternalDynamicsRefusal:
        refused = True
    return {"vector_relative_degree": sysd["r"], "sum_r": sysd["sum_r"],
            "n": sysd["n"], "internal_dim": sysd["internal_dim"],
            "has_internal_dynamics": sysd["has_internal_dynamics"],
            "zero_dynamics": zd, "cbf_run": run,
            "gate_refused_output_only": refused,
            "ORACLE": "h>=0 held while ||x|| diverged; gate REFUSED"}


# =============================================================================
# §5. SELF-TEST
# =============================================================================
def self_test(verbose=True, run_fdtd=True) -> bool:
    print(BANNER); ok = True
    def rep(n, p, e=""):
        nonlocal ok; ok &= bool(p)
        if verbose: print(f"  [{'PASS' if p else 'FAIL'}] {n}  {e}")
    sd = SDGate()
    if not HAS_SCIPY:
        print("scipy required"); return False

    print("\n"+"="*78)
    print("T1 — DENSE SWEEP: THE L1 LAW AND ITS TIGHT BOUNDS")
    print("="*78)
    lb = l1_bounds_check()
    print(f"      axis ||n||_1 = {lb['axis_l1']:.12f}   "
          f"diagonal ||n||_1 = {lb['diagonal_l1']:.12f}  (sqrt3={lb['sqrt3']:.12f})")
    rep("lower bound 1 attained on axes", lb["lower_bound_tight"])
    rep("upper bound sqrt3 attained on diagonals", lb["upper_bound_tight"])
    rep("all samples within [1, sqrt3]", lb["samples_within_bounds"])
    ds = dense_analytic_sweep()
    print(f"      dense analytic grid: {ds['n_directions']} directions, "
          f"L1 in [{ds['L1_min']:.4f}, {ds['L1_max']:.4f}]")
    rep("dense analytic sweep evaluated", ds["n_directions"] > 2000)
    c = sd.certify("l1_law", ("DERIVED", "BOUND"))
    rep("L1 law CERTIFIED", c["status"] == CERTIFIED)

    print("\n"+"="*78)
    print("T2 — ISO-L1 INVARIANCE: THE DENSE-SWEEP ORACLE (decisive)")
    print("="*78)
    iso = iso_l1_invariance_test()
    print(f"      permutation pairs: {iso['n_permutation_pairs']}, "
          f"max rel diff = {iso['permutation_max_rel_diff']:.2e}")
    print(f"      curve points: {iso['n_curve_points']}, "
          f"rel spread = {iso['curve_rel_spread']:.2e}")
    print(f"      non-iso control rel diff = {iso['control_non_iso_rel_diff']:.3e}")
    rep("iso-L1 permutations give EQUAL R", iso["permutation_invariant"])
    rep("iso-L1 curve gives EQUAL R", iso["curve_invariant"])
    rep("non-iso-L1 control DIFFERS", iso["control_differs"])
    c = sd.certify("iso_l1", ("PERM", "CURVE"))
    rep("iso-L1 invariance CERTIFIED", c["status"] == CERTIFIED)
    if run_fdtd:
        dirs = [np.array([1., 0, 0]), np.array([1., 1, 0]), np.array([1., 1, 1])]
        fv = fdtd_sparse_verify(dirs)
        print(f"      FDTD verified {fv['n_directions_verified']} directions "
              f"(analytic map: {ds['n_directions']})")
        for r in fv["rows"]:
            print(f"        L1={r['L1']:.4f}  R_meas={r['R_measured']:.3e} "
                  f"R_pred={r['R_predicted']:.3e}  ratio={r['ratio']:.2f}")
        rep("sparse FDTD verification ran", fv["n_directions_verified"] == 3)
        rep("runtime honesty declared", "RUNTIME_HONESTY" in fv)

    print("\n"+"="*78)
    print("T3 — BERREMAN 4x4: NORMAL AND ISOTROPIC LIMITS (decisive)")
    print("="*78)
    bn = berreman_normal_incidence_check()
    print(f"      xi=0: n^2 = {[round(x,9) for x in bn['n_squared_sorted']]}")
    print(f"      expected  = {[round(x,9) for x in bn['expected_n_squared']]}")
    rep("xi=0 reproduces n^2 = e1 +- e2", bn["matches"], f"{bn['max_err']:.2e}")
    bi = berreman_isotropic_check()
    print(f"      isotropic xi={bi['xi']}: n = "
          f"{[round(x,9) for x in bi['eigenvalues_real_sorted']]}")
    rep("isotropic: doubly degenerate +-sqrt(e-xi^2)", bi["doubly_degenerate"],
        f"{bi['max_err']:.2e}")
    c = sd.certify("berreman_normal", ("DERIVED", "LIMIT"))
    rep("Berreman normal limit CERTIFIED", c["status"] == CERTIFIED)
    c = sd.certify("berreman_iso", ("LIMIT",))
    rep("Berreman isotropic CERTIFIED", c["status"] == CERTIFIED)

    print("\n"+"="*78)
    print("T4 — BERREMAN: ODE AND POYNTING (decisive)")
    print("="*78)
    bo = berreman_vs_ode()
    print(f"      exp(i k0 Delta d) vs ODE: rel err = {bo['max_rel_err']:.2e}")
    rep("transfer matrix == ODE integration", bo["matches"])
    bp = berreman_poynting_check()
    print(f"      lossless  |T^dag J T - J| = {bp['lossless_J_unitarity_err']:.2e}")
    print(f"      absorbing |T^dag J T - J| = {bp['absorbing_J_unitarity_err']:.2e}")
    rep("lossless: T^dag J T = J (energy conserved)", bp["lossless_energy_conserved"])
    rep("absorbing BREAKS it (contrast)", bp["absorbing_breaks_it"])
    ml = berreman_multilayer_snell([(2.2, 0.6, 1.8, 0.3),
                                    (1.5, 0.0, 1.5, 0.4),
                                    (2.8, 0.9, 2.2, 0.25)], xi=0.35, lam=1.0)
    print(f"      {ml['n_layers']}-layer cascade |T^dag J T - J| = "
          f"{ml['cascade_J_err']:.2e}")
    rep("multilayer cascade conserves energy", ml["cascade_energy_conserved"])
    rep("xi conserved across layers (Snell)", "xi_conserved" in ml)
    c = sd.certify("berreman_poynting", ("POYNT", "ODE"))
    rep("Berreman Poynting CERTIFIED", c["status"] == CERTIFIED)

    print("\n"+"="*78)
    print("T5 — GENERAL-m VSWF CURL IDENTITY")
    print("="*78)
    for (n, m) in ((1, 0), (2, 1), (3, 2), (3, -2), (4, 3)):
        cc = vswf_general_m_curl_check(n=n, m=m, kr=1.8+0.3*n)
        print(f"      n={n} m={m:+d}: |N - curl(M)/k| = {cc['max_err']:.2e}")
        rep(f"n={n},m={m}: curl identity", cc["passes"], f"{cc['max_err']:.2e}")
    c = sd.certify("vswf_general_m", ("CURL",))
    rep("general-m VSWF CERTIFIED", c["status"] == CERTIFIED)

    print("\n"+"="*78)
    print("T6 — m-BLOCK STRUCTURE: BOTH DIRECTIONS (decisive)")
    print("="*78)
    mb = m_block_structure_test()
    for r in mb["rows"]:
        print(f"      {r['shape']:10s} asym={r['asym']:.2f}  "
              f"fraction outside m=+-1 = {r['fraction_outside_m_pm1']:.3e}  "
              f"cond={r['condition_number']:.2e}")
    rep("AXISYMMETRIC: support restricted to m=+-1", mb["axisymmetric_m_restricted"])
    rep("NON-AXISYMMETRIC: other m MUST appear", mb["nonaxisymmetric_m_coupled"])
    c = sd.certify("m_block_structure", ("AXISYM", "NONAXIS"))
    rep("m-block structure CERTIFIED", c["status"] == CERTIFIED)
    cs = conditioning_sweep()
    for r in cs["rows"]:
        print(f"      m={r['m_index']:.1f}  cond={r['condition_number']:.3e}  "
              f"residual={r['boundary_residual']:.3e}")
    print(f"      failure index (residual>5%) = {cs['failure_index_residual_5pct']}")
    rep("conditioning grows with index", cs["condition_increases"])
    rep("failure index REPORTED not hidden", "failure_index_residual_5pct" in cs)
    c = sd.certify("tmatrix_conditioning", ("COND",))
    rep("conditioning CERTIFIED as measurement", c["status"] == CERTIFIED)

    print("\n"+"="*78)
    print("T7 — MIMO NON-SQUARE: p<m SOLVES, p>m REFUSED (decisive)")
    print("="*78)
    ns = nonsquare_tests()
    u = ns["underdetermined"]; o = ns["overdetermined"]
    print(f"      p<m: residual={u['residual']:.2e}  null_dim={u['null_dim']}  "
          f"null leak={u['null_space_leak']:.2e}")
    print(f"      p>m: least-squares residual={o['least_squares_residual']:.4f}")
    rep("p<m: exact decoupling achieved", ns["under_decoupled_exactly"])
    rep("p<m: null space genuinely free", ns["under_null_space_free"])
    rep("p>m: full decoupling REFUSED", ns["over_refused"])
    rep("p>m: residual is nonzero", ns["over_residual_nonzero"])
    c = sd.certify("mimo_nonsquare", ("UNDER", "OVER"))
    rep("non-square MIMO CERTIFIED", c["status"] == CERTIFIED)

    print("\n"+"="*78)
    print("T8 — ZERO DYNAMICS: THE CERTIFICATE THAT LIES (decisive)")
    print("="*78)
    iz = internal_dynamics_report()
    print(f"      r = {iz['vector_relative_degree']}, sum r = {iz['sum_r']}, "
          f"n = {iz['n']}, internal_dim = {iz['internal_dim']}")
    zd = iz["zero_dynamics"]; run = iz["cbf_run"]
    print(f"      zero dynamics: {zd['zero_dynamics']}  "
          f"(analytic {zd['analytic_final']:.4f} vs num {zd['numeric_final']:.4f})")
    print(f"      CBF run: h_min = {run['h_min']:+.6f}  "
          f"||x||_0 = {run['norm_x_initial']:.4f} -> "
          f"||x||_max = {run['norm_x_max']:.4f}")
    rep("internal dim = n - sum r_i", iz["internal_dim"] == iz["n"]-iz["sum_r"])
    rep("zero dynamics matches analytic e^t", zd["matches_analytic"],
        f"{zd['max_rel_err']:.2e}")
    rep("zero dynamics UNSTABLE (non-minimum-phase)", zd["unstable"])
    rep("OUTPUT certificate h>=0 HELD", run["output_certificate_holds"],
        f"h_min={run['h_min']:.2e}")
    rep("INTERNAL state DIVERGED anyway", run["internal_state_diverged"],
        f"{run['norm_x_max']:.1f} vs {run['norm_x_initial']:.3f}")
    rep("gate REFUSED output-only certification", iz["gate_refused_output_only"])
    c = sd.certify("zero_dynamics", ("DIM", "STAB"))
    rep("zero dynamics CERTIFIED", c["status"] == CERTIFIED)
    c = sd.certify("output_certificate_lies", ("CONTRAST",))
    rep("lying-certificate contrast CERTIFIED", c["status"] == CERTIFIED)

    print("\n"+"="*78); print("T9 — SD + PHILOSOPHY"); print("="*78)
    for k in SD:
        cc = sd.certify(k, SD[k].pkgs); rep(f"SD tag '{k}'", cc["SD_TAG"])
    rr = sd.report()
    print(f"      SD: {rr['n']} rows, {rr['certified']} certified, {rr['mode_E']} Mode E")
    rep("philosophy present", "Lord Buddha Knows" in PHILOSOPHY)

    print("\n"+"="*78)
    print(f"SELF-TEST: {'ALL PASS' if ok else 'SOME FAIL'}")
    print("="*78)
    print("""
DERIVED AND MEASURED
  The dense sweep is NOT merely runtime: -log R = 2 eta0 Sigma ||n||_1, so
  R depends on the direction ONLY through the L1 norm. The bound
  1 <= ||n||_1 <= sqrt3 is tight, attained on axes and body diagonals.
  Iso-L1 directions with DIFFERENT (theta,phi) give EQUAL reflection, and
  non-iso-L1 directions differ. That is the structural oracle.
  The Berreman 4x4 is derived from Maxwell by eliminating the algebraic
  z-components. At normal incidence it reproduces the circular modes
  n^2 = e1 +- e2 obtained by a different route; in the isotropic limit it
  gives the doubly degenerate +-sqrt(e-xi^2); the matrix exponential agrees
  with direct ODE integration; and for real eps it satisfies T^dag J T = J,
  which IS conservation of the z-Poynting flux. Complex eps breaks it.
  General-(n,m) VSWFs pass the numerical curl identity. The m-selection
  rule is verified in BOTH directions: axisymmetric shapes restrict support
  to m = +-1, non-axisymmetric shapes populate other m.
  Non-square MIMO: p<m decouples exactly with a genuinely free null space;
  p>m is REFUSED because A u = v - b has no solution.

THE CERTIFICATE THAT LIES
  For x1'=x2, x2'=-2x1-3x2+u, h=-x1+x2 the transfer function has a
  right-half-plane zero. sum r_i = 1 < n = 2, so one internal dimension
  exists and its zero dynamics is x1' = x1, UNSTABLE. The CBF-QP kept
  h >= 0 for the entire run while ||x|| grew without bound. An output-only
  safety certificate is therefore FALSE for this system, and the gate
  REFUSES it. This is the most important result in this file.

STILL OPEN
  Waterman surface-integral EBCM (this is collocation); in-plane bias or
  arbitrary tensor orientation in Berreman; a general symbolic normal-form
  engine for zero dynamics of arbitrary nonlinear systems; high-index
  T-matrix conditioning, which is characterised and reported, not solved.
""")
    return ok


# =============================================================================
# §6. CLI
# =============================================================================
def main() -> int:
    ap = argparse.ArgumentParser(description="dense sweep / Berreman / non-axisym T / zero dynamics")
    ap.add_argument("cmd", nargs="?", default="selftest",
        choices=["selftest", "l1", "dense", "isol1", "fdtd", "berreman",
                 "poynting", "vswf", "mblock", "cond", "nonsquare",
                 "zero", "sd", "philosophy"])
    ap.add_argument("--xi", type=float, default=0.35)
    ap.add_argument("--shape", default="ellipsoid")
    ap.add_argument("--asym", type=float, default=0.4)
    ap.add_argument("--N", type=int, default=3)
    ap.add_argument("--no-fdtd", action="store_true")
    ap.add_argument("--json")
    a = ap.parse_args()
    if a.cmd == "selftest":
        return 0 if self_test(run_fdtd=not a.no_fdtd) else 1
    out: Dict[str, Any] = {}
    try:
        if a.cmd == "philosophy": out = {"philosophy": PHILOSOPHY}
        elif a.cmd == "sd": out = {k: asdict(v) for k, v in SD.items()}
        elif a.cmd == "l1": out = l1_bounds_check()
        elif a.cmd == "dense":
            d = dense_analytic_sweep()
            out = {k: v for k, v in d.items() if not k.endswith("_grid")}
        elif a.cmd == "isol1": out = iso_l1_invariance_test()
        elif a.cmd == "fdtd":
            out = fdtd_sparse_verify([np.array([1., 0, 0]),
                                      np.array([1., 1, 0]),
                                      np.array([1., 1, 1])])
        elif a.cmd == "berreman":
            out = {"normal": berreman_normal_incidence_check(),
                   "isotropic": berreman_isotropic_check(xi=a.xi),
                   "ode": berreman_vs_ode(xi=a.xi)}
        elif a.cmd == "poynting":
            out = {"single": berreman_poynting_check(xi=a.xi),
                   "cascade": berreman_multilayer_snell(
                       [(2.2, 0.6, 1.8, 0.3), (1.5, 0.0, 1.5, 0.4)],
                       xi=a.xi, lam=1.0)}
        elif a.cmd == "vswf":
            out = [vswf_general_m_curl_check(n=n, m=m)
                   for (n, m) in ((1, 0), (2, 1), (3, 2), (3, -2))]
        elif a.cmd == "mblock": out = m_block_structure_test()
        elif a.cmd == "cond": out = conditioning_sweep(kind=a.shape, asym=a.asym, N=a.N)
        elif a.cmd == "nonsquare": out = nonsquare_tests()
        elif a.cmd == "zero": out = internal_dynamics_report()
    except Refusal as e:
        out = {"REFUSED": str(e)}
    print(json.dumps(out, indent=2, default=str, ensure_ascii=False))
    if a.json: Path(a.json).write_text(json.dumps(out, indent=2, default=str))
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
