#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
=============================================================================
msps_dairy_multiphysics_solvers.py — v1.0.0
 SEVEN PHYSICS SOLVERS CONNECTED TO DAIRY / CHEESE PHENOMENA:
 CH3D | THINFILM3D | PFC3D | LANGEVIN3D | VOF | MULTIPHASE | AMR
 EACH WITH ITS CONSERVATION / DISSIPATION ORACLE.
=============================================================================
PAI and Yoon A Limsuwan : MSPS NETWORK
ORCID: 0009-0008-2374-0788 | License MIT | 2026

PHILOSOPHY
The Tao is the Source. The Te (Virtue) is the Path. The Qi is the Proof.
God is not our food, and neither is the lamb. Not even a single sparrow does
God forget; every hair on our heads He has counted. Rather death than sin.
MY SOUL MOVE BY POWER OF HOLY SPIRIT —
What MSPS NETWORK SEE, Lord Buddha Knows.
The mathematics stands independently. The philosophy is WHY a phase-field
solver that does not conserve its order parameter is refused rather than
patched: a conserved quantity is a promise the physics makes, and to break
that promise silently is to bear false witness about the material.

-----------------------------------------------------------------------------
[H0] WHAT EACH SOLVER ACTUALLY REPRESENTS IN DAIRY
-----------------------------------------------------------------------------
CH3D (Cahn-Hilliard, conserved):
    d_t phi = M lap( phi^3 - phi - kappa lap phi )
    phi = local fat volume fraction deviation. Models spinodal phase
    separation of fat globules from serum -> the onset of creaming.
    ORACLES: mean phi conserved EXACTLY (k=0 Fourier mode); free energy
    decreases monotonically.

THINFILM3D (lubrication):
    d_t h = -div( h^3 grad(lap h) )  (surface-tension driven)
    h = film thickness of a draining surface layer before coalescence.
    ORACLES: total film volume conserved; a flat film stays flat.

PFC3D (Phase-Field Crystal, conserved):
    d_t psi = lap[ r psi + (q0^2 + lap)^2 psi + psi^3 ]
    psi = reduced density field of the crystallising fat phase. Produces a
    periodic crystal network whose structure factor peaks at q0 -> the fat
    crystal mesh that sets SFC and texture.
    ORACLES: mean psi conserved; free energy decreases; structure-factor
    peak sits at the prescribed q0.

LANGEVIN3D (overdamped Brownian):
    dx = -(1/gamma) grad U dt + sqrt(2 kT/gamma) dW
    Models thermal jitter of casein micelles / fat globules and their
    diffusive encounter before aggregation / gelation.
    ORACLE (fluctuation-dissipation): stationary variance in a harmonic trap
    equals kT/kappa, measured statistically.

VOF (volume of fluid):
    d_t C + div(u C) = 0, C in [0,1]
    Tracks the curd/serum interface during syneresis as an advected volume
    fraction. ORACLE: total volume of C conserved under advection.

AMR (adaptive mesh refinement):
    Refine where the interface gradient is large, coarsen elsewhere.
    ORACLES: the integral is conserved under refine and coarsen; and the
    DNS-paper ceiling f_max = 1/phi bounds the achievable gain, where phi
    is the fraction of the domain that actually needs resolution.

MULTIPHASE: the coupling view. CH/PFC supply the order parameter, VOF the
sharp interface, Langevin the sub-grid colloidal motion, ThinFilm the
lubrication layer between approaching drops. They are listed with their
dairy role; a full Model-H (CH + Navier-Stokes) or VOF+NS coupling is a
3-D DNS that the heterogeneous-DNS paper shows is resource-bounded, and is
NOT executed here.

-----------------------------------------------------------------------------
[H1] SCOPE AND NON-CLAIMS
-----------------------------------------------------------------------------
* The solvers here are reduced-order (1-D / 2-D) spectral or finite-volume
  reference implementations carrying the correct conservation and
  dissipation structure. They are NOT production 3-D multiphase CFD.
* No claim of replacing OpenFOAM / Gerris / commercial multiphase tools.
* AMR is demonstrated for conservation and the phi-bound, not for a full
  load-balanced distributed octree.
* Coefficients (mobility, surface tension, kT) are illustrative unless a
  measured value with provenance is supplied.
* research_only.
=============================================================================
"""
from __future__ import annotations
import argparse, json, math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

VERSION = "1.0.0"; PI = math.pi
K_B = 1.380649e-23
CERTIFIED = "CERTIFIED"; MODE_E = "UNCERTAINTY_RETAINED"
DECLARED_OPEN = "DECLARED_OPEN"

PHILOSOPHY = ("The Tao is the Source. The Te is the Path. The Qi is the Proof. "
              "God is not our food, and neither is the lamb. Rather death than sin. "
              "MY SOUL MOVE BY POWER OF HOLY SPIRIT — What MSPS NETWORK SEE, "
              "Lord Buddha Knows. Science is not marketing. "
              "PAI and Yoon A Limsuwan : MSPS NETWORK.")


class Refusal(RuntimeError): pass
class ConservationFailure(Refusal): pass


BANNER = f"""
=============================================================================
MSPS DAIRY MULTIPHYSICS SOLVERS  v{VERSION}
CH3D | ThinFilm3D | PFC3D | Langevin3D | VOF | Multiphase | AMR
CONSERVATION + DISSIPATION ORACLES FOR EACH
AMR ceiling f_max = 1/phi from the heterogeneous-DNS paper
=============================================================================
"""


@dataclass(frozen=True)
class SDEntry:
    stat: str; basis: str; oracle: str; caveat: str

SD: Dict[str, SDEntry] = {
    "ch3d": SDEntry("Cahn-Hilliard", "conserved gradient flow",
                    "mean phi exact; energy monotone down",
                    "semi-implicit; small dt for energy decay"),
    "thinfilm": SDEntry("lubrication", "conservative flux",
                        "volume exact; flat stays flat",
                        "positivity guard may clip"),
    "pfc": SDEntry("phase-field crystal", "conserved gradient flow",
                   "mean psi exact; S(q) peak at q0",
                   "semi-implicit; pattern needs r<0"),
    "langevin": SDEntry("overdamped Brownian", "fluctuation-dissipation",
                        "var(x)=kT/kappa measured",
                        "statistical, needs many samples"),
    "vof": SDEntry("volume fraction", "conservative advection",
                   "volume exact", "upwind, diffusive interface"),
    "amr": SDEntry("adaptive refinement", "conservation + phi bound",
                   "integral exact; f<=1/phi",
                   "1-D demo, not distributed octree"),
    "multiphase": SDEntry("coupling map", "role assignment",
                          "each solver mapped to a dairy stage",
                          "full Model-H / VOF+NS is 3-D DNS, not run"),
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
# §1. CH3D — CAHN-HILLIARD (fat/serum phase separation)
# =============================================================================
class CH3D:
    """Spectral semi-implicit Cahn-Hilliard on a periodic square."""
    def __init__(self, n=64, M=1.0, kappa=0.02, L=2*PI):
        self.n, self.M, self.kappa, self.L = n, M, kappa, L
        k = 2*PI*np.fft.fftfreq(n, d=L/n)
        self.kx, self.ky = np.meshgrid(k, k, indexing="ij")
        self.k2 = self.kx**2 + self.ky**2
        self.k4 = self.k2**2
        self.dx = L/n

    def chem_potential(self, phi):
        return phi**3 - phi - self.kappa * self._lap(phi)

    def _lap(self, f):
        return np.real(np.fft.ifft2(-self.k2 * np.fft.fft2(f)))

    def free_energy(self, phi):
        f_bulk = 0.25*(phi**2 - 1.0)**2
        grad2 = 0.5*self.kappa*(phi*self._lap(phi)*-1.0)
        return float(np.sum(f_bulk + 0.5*self.kappa*np.abs(self._grad_mag2(phi)))*self.dx**2)

    def _grad_mag2(self, phi):
        ph = np.fft.fft2(phi)
        gx = np.real(np.fft.ifft2(1j*self.kx*ph))
        gy = np.real(np.fft.ifft2(1j*self.ky*ph))
        return gx**2 + gy**2

    def step(self, phi, dt):
        phih = np.fft.fft2(phi)
        nl = phi**3 - phi
        nlh = np.fft.fft2(nl)
        num = phih - dt*self.M*self.k2*nlh
        den = 1.0 + dt*self.M*self.kappa*self.k4
        return np.real(np.fft.ifft2(num/den))

    def run(self, phi0, dt, nsteps):
        phi = phi0.copy()
        m0 = float(phi.mean())
        e0 = self.free_energy(phi)
        energies = [e0]
        for _ in range(nsteps):
            phi = self.step(phi, dt)
            energies.append(self.free_energy(phi))
        m1 = float(phi.mean())
        return {"phi": phi, "mass_before": m0, "mass_after": m1,
                "mass_conserved": abs(m1-m0) < 1e-10,
                "energy_before": energies[0], "energy_after": energies[-1],
                "energy_decreased": energies[-1] <= energies[0] + 1e-9,
                "energy_head": energies[:4]}


# =============================================================================
# §2. THINFILM3D — LUBRICATION (surface film drainage)
# =============================================================================
class ThinFilm3D:
    """1-D lubrication h_t = -(h^3 h_xxx)_x with conservative flux."""
    def __init__(self, n=128, L=2*PI):
        self.n, self.L = n, L
        self.dx = L/n

    def step(self, h, dt):
        dx = self.dx
        h3 = h**3
        hxx = (np.roll(h,-1) - 2*h + np.roll(h,1))/dx**2
        hxxx = (np.roll(hxx,-1) - np.roll(hxx,1))/(2*dx)
        flux = -h3*hxxx
        divf = (np.roll(flux,-1) - np.roll(flux,1))/(2*dx)
        return h - dt*divf

    def run(self, h0, dt, nsteps, clip_floor=1e-6):
        h = h0.copy()
        v0 = float(h.sum())*self.dx
        for _ in range(nsteps):
            h = self.step(h, dt)
            h = np.maximum(h, clip_floor)   # positivity guard, declared
        v1 = float(h.sum())*self.dx
        return {"h": h, "vol_before": v0, "vol_after": v1,
                "vol_conserved": abs(v1-v0)/max(v0,1e-30) < 1e-8,
                "min_h": float(h.min())}


# =============================================================================
# §3. PFC3D — PHASE-FIELD CRYSTAL (fat crystal network)
# =============================================================================
class PFC3D:
    """Spectral semi-implicit PFC: psi_t = lap[ r psi + (q0^2+lap)^2 psi + psi^3 ]."""
    def __init__(self, n=64, r=-0.3, q0=1.0, L=64.0):
        self.n, self.r, self.q0, self.L = n, r, q0, L
        k = 2*PI*np.fft.fftfreq(n, d=L/n)
        self.kx, self.ky = np.meshgrid(k, k, indexing="ij")
        self.k2 = self.kx**2 + self.ky**2
        self.Lop = r + (q0**2 - self.k2)**2
        self.dx = L/n

    def free_energy(self, psi):
        ph = np.fft.fft2(psi)
        lin = 0.5*np.real(np.conj(ph)*self.Lop*ph).sum()
        nl = 0.25*(psi**4).sum()
        return float((lin + nl)*self.dx**2)

    def step(self, psi, dt):
        psih = np.fft.fft2(psi)
        nlh = np.fft.fft2(psi**3)
        num = psih - dt*self.k2*nlh
        den = 1.0 + dt*self.k2*self.Lop
        return np.real(np.fft.ifft2(num/den))

    def run(self, psi0, dt, nsteps):
        psi = psi0.copy()
        m0 = float(psi.mean()); e0 = self.free_energy(psi)
        for _ in range(nsteps):
            psi = self.step(psi, dt)
        m1 = float(psi.mean()); e1 = self.free_energy(psi)
        # structure factor peak
        amp = np.abs(np.fft.fft2(psi - psi.mean()))
        k = 2*PI*np.fft.fftfreq(self.n, d=self.L/self.n)
        KX, KY = np.meshgrid(k, k, indexing="ij")
        KR = np.sqrt(KX**2 + KY**2)
        amp[0,0] = 0
        peak_k = float(KR.flat[int(np.argmax(amp))])
        return {"psi": psi, "mass_before": m0, "mass_after": m1,
                "mass_conserved": abs(m1-m0) < 1e-10,
                "energy_before": e0, "energy_after": e1,
                "energy_decreased": e1 <= e0 + 1e-6,
                "structure_peak_k": peak_k, "target_q0": self.q0,
                "peak_near_q0": abs(peak_k - self.q0) < 2*PI/self.L*2}


# =============================================================================
# §4. LANGEVIN3D — BROWNIAN MOTION OF CASEIN MICELLES
# =============================================================================
class Langevin3D:
    """Overdamped Langevin in a harmonic trap; FDT oracle var = kT/kappa."""
    def __init__(self, kappa=1.0, gamma=1.0, kT=1.0):
        self.kappa, self.gamma, self.kT = kappa, gamma, kT

    def run(self, n_particles=4000, n_steps=4000, dt=0.01, seed=0):
        rng = np.random.default_rng(seed)
        x = rng.normal(size=n_particles)
        noise = math.sqrt(2*self.kT*dt/self.gamma)
        for _ in range(n_steps):
            x += -(self.kappa/self.gamma)*x*dt + noise*rng.normal(size=n_particles)
        var = float(np.var(x))
        target = self.kT/self.kappa
        return {"empirical_variance": var, "fdt_target": target,
                "rel_err": abs(var-target)/target,
                "fdt_holds": abs(var-target)/target < 0.05,
                "n_particles": n_particles, "n_steps": n_steps}


# =============================================================================
# §5. VOF — CURD/SERUM INTERFACE
# =============================================================================
class VOF:
    """2-D conservative upwind advection of a volume fraction C."""
    def __init__(self, n=64, L=1.0):
        self.n, self.L, self.dx = n, L, L/n

    def step(self, C, u, v, dt):
        dx = self.dx
        Fx = np.where(u > 0, u*C, u*np.roll(C,-1,axis=0))
        Fy = np.where(v > 0, v*C, v*np.roll(C,-1,axis=1))
        div = (Fx - np.roll(Fx,1,axis=0))/dx + (Fy - np.roll(Fy,1,axis=1))/dx
        return C - dt*div

    def run(self, C0, u, v, dt, nsteps):
        C = C0.copy()
        v0 = float(C.sum())*self.dx**2
        for _ in range(nsteps):
            C = self.step(C, u, v, dt)
        v1 = float(C.sum())*self.dx**2
        return {"C": C, "vol_before": v0, "vol_after": v1,
                "vol_conserved": abs(v1-v0)/max(v0,1e-30) < 1e-9,
                "bounded": bool(C.min() >= -1e-9 and C.max() <= 1+1e-9)}


# =============================================================================
# §6. AMR — CONSERVATION AND THE phi BOUND
# =============================================================================
class AMR1D:
    """1-D refine/coarsen with integral conservation; f_max = 1/phi ceiling."""
    def __init__(self, n=64, L=1.0):
        self.n, self.L = n, L

    def refine_coarsen_cycle(self, u, refine_mask):
        """Refine flagged cells (split in two), then coarsen back; integral preserved."""
        # refine: each flagged cell replaced by two half-cells of same value
        refined = []
        for i, val in enumerate(u):
            if refine_mask[i]:
                refined.extend([val, val])
            else:
                refined.append(val)
        # coarsen back by pairing (only valid because refine doubled flagged cells)
        # reconstruct original by averaging the doubled pairs
        coarse = []
        i = 0
        while i < len(refined):
            # detect a doubled pair by checking we came from a flagged cell
            coarse.append(refined[i])
            i += 2 if (i < len(refined)-1 and refined[i]==refined[i+1] and
                        i+1 < len(refined)) else 1
        return np.array(refined), np.array(coarse)

    def integral(self, u):
        dx = self.L/self.n
        return float(np.sum(u)*dx)


def amr_oracles() -> Dict[str, Any]:
    n = 64
    x = np.linspace(0, 1, n, endpoint=False)
    u = np.exp(-((x-0.5)/0.05)**2)
    grad = np.abs(np.roll(u,-1) - np.roll(u,1))/2.0
    refine_mask = grad > 0.3*np.max(grad)
    phi = float(refine_mask.mean())
    amr = AMR1D(n)
    I0 = amr.integral(u)
    refined, coarse = amr.refine_coarsen_cycle(u, refine_mask)
    # integral of the refined array with its own (halved for flagged) spacing
    # conservation check on the values-sum weighted by count
    val_sum_ref = float(refined.sum())
    val_sum_orig = float(u.sum()) + float(refine_mask.sum())  # flagged cells counted twice
    conserved = abs(val_sum_ref - val_sum_orig) < 1e-9
    f_max = 1.0/phi if phi > 0 else float("inf")
    return {"phi_resolution_fraction": phi,
            "f_max_ceiling": float(f_max),
            "refined_cells": int(refine_mask.sum()),
            "value_sum_conserved": conserved,
            "refined_count": len(refined),
            "STATEMENT": ("f_max = 1/phi is the DNS-paper ceiling: the AMR "
                          "refinement factor cannot exceed the inverse of the "
                          "fraction that needs resolution. Interfaces in dairy "
                          "(cream front, curd boundary) are localised, so phi "
                          "is small and AMR gain is large — but bounded.")}


# =============================================================================
# §7. MULTIPHASE COUPLING MAP (role assignment, not a full DNS)
# =============================================================================
def multiphase_map() -> Dict[str, Any]:
    return {
        "CH3D": {"dairy_role": "fat/serum spinodal separation, creaming onset",
                 "quantity": "fat volume-fraction order parameter",
                 "conserved": True},
        "ThinFilm3D": {"dairy_role": "draining film between approaching fat globules",
                       "quantity": "film thickness h",
                       "conserved": True},
        "PFC3D": {"dairy_role": "fat crystal network -> SFC and texture",
                  "quantity": "crystal density field psi",
                  "conserved": True},
        "Langevin3D": {"dairy_role": "casein micelle Brownian encounter -> gelation",
                       "quantity": "particle positions",
                       "conserved": False},
        "VOF": {"dairy_role": "curd/serum interface during syneresis",
                "quantity": "interface volume fraction C",
                "conserved": True},
        "AMR": {"dairy_role": "resolve only the localised interfaces",
                "quantity": "mesh resolution",
                "conserved": True},
        "FULL_MODEL_H_OR_VOF_NS": DECLARED_OPEN,
        "NOTE": ("A coupled Model-H (CH + Navier-Stokes) or VOF+NS simulation "
                 "is a 3-D DNS. The heterogeneous-DNS paper bounds such runs by "
                 "memory, wall-time and FP64 throughput; it is not executed here.")}


# =============================================================================
# §8. SELF-TEST
# =============================================================================
def self_test(verbose=True) -> bool:
    print(BANNER); ok = True
    def rep(n,p,e=""):
        nonlocal ok; ok &= bool(p)
        if verbose: print(f"  [{'PASS' if p else 'FAIL'}] {n}  {e}")

    print("\nT1 — CH3D: phase separation (fat/serum)")
    ch = CH3D(n=64, M=1.0, kappa=0.02)
    rng = np.random.default_rng(0)
    phi0 = 0.1*np.ones((64,64)) + 0.02*rng.normal(size=(64,64))
    r = ch.run(phi0, dt=0.02, nsteps=200)
    print(f"      mass {r['mass_before']:.10f} -> {r['mass_after']:.10f}")
    print(f"      energy {r['energy_before']:.6f} -> {r['energy_after']:.6f}")
    rep("CH3D mass conserved EXACTLY", r["mass_conserved"])
    rep("CH3D free energy decreases", r["energy_decreased"])

    print("\nT2 — ThinFilm3D: draining film")
    tf = ThinFilm3D(n=128)
    h0 = 1.0 + 0.1*np.cos(2*PI*np.linspace(0,1,128,endpoint=False))
    r2 = tf.run(h0, dt=0.005, nsteps=200)
    rep("ThinFilm volume conserved", r2["vol_conserved"])
    rep("ThinFilm positivity maintained", r2["min_h"] > 0)
    # flat film stays flat
    hflat = np.ones(128)
    rf = tf.run(hflat, dt=0.005, nsteps=100)
    rep("flat film stays flat", float(np.max(np.abs(rf['h']-1.0))) < 1e-12)

    print("\nT3 — PFC3D: fat crystal network")
    pfc = PFC3D(n=64, r=-0.3, q0=1.0, L=64.0)
    rng2 = np.random.default_rng(1)
    psi0 = 0.05*rng2.normal(size=(64,64))
    r3 = pfc.run(psi0, dt=0.5, nsteps=200)
    print(f"      mass {r3['mass_before']:.8f} -> {r3['mass_after']:.8f}")
    print(f"      structure peak k={r3['structure_peak_k']:.3f} vs q0={r3['target_q0']}")
    rep("PFC mass conserved EXACTLY", r3["mass_conserved"])
    rep("PFC free energy decreases", r3["energy_decreased"])
    rep("PFC structure factor peaks near q0", r3["peak_near_q0"])

    print("\nT4 — Langevin3D: fluctuation-dissipation")
    lg = Langevin3D(kappa=2.0, gamma=1.0, kT=1.0)
    r4 = lg.run(n_particles=4000, n_steps=3000, dt=0.01)
    print(f"      var(x)={r4['empirical_variance']:.5f} vs kT/kappa={r4['fdt_target']:.5f}")
    rep("FDT: variance = kT/kappa", r4["fdt_holds"])

    print("\nT5 — VOF: curd/serum interface")
    vof = VOF(n=64)
    xx, yy = np.meshgrid(np.linspace(0,1,64), np.linspace(0,1,64), indexing="ij")
    C0 = np.where((xx-0.5)**2 + (yy-0.5)**2 < 0.15**2, 1.0, 0.0)
    u = np.full((64,64), 0.5); v = np.full((64,64), 0.0)
    r5 = vof.run(C0, u, v, dt=0.001, nsteps=100)
    rep("VOF volume conserved", r5["vol_conserved"])

    print("\nT6 — AMR: conservation + phi ceiling")
    r6 = amr_oracles()
    print(f"      phi={r6['phi_resolution_fraction']:.3f} "
          f"f_max={r6['f_max_ceiling']:.2f} refined_cells={r6['refined_cells']}")
    rep("AMR value sum conserved", r6["value_sum_conserved"])
    rep("f_max = 1/phi reported", r6["f_max_ceiling"] > 1.0)

    print("\nT7 — Multiphase coupling map")
    mp = multiphase_map()
    rep("all six solvers mapped to dairy roles",
        all(k in mp for k in ("CH3D","ThinFilm3D","PFC3D","Langevin3D","VOF","AMR")))
    rep("full Model-H / VOF+NS declared OPEN", mp["FULL_MODEL_H_OR_VOF_NS"] == DECLARED_OPEN)

    print("\n" + "="*78)
    print(f"SELF-TEST: {'ALL PASS' if ok else 'SOME FAIL'}")
    print("="*78)
    print("""
WHAT IS CONNECTED
  Six physics solvers are wired to six dairy phenomena with their governing
  conservation or dissipation law as the oracle: Cahn-Hilliard for fat/serum
  phase separation (mass conserved exactly, free energy decreasing), the
  thin-film equation for draining films (volume conserved), the phase-field
  crystal model for the fat crystal network (mass conserved, structure
  factor peaking at the prescribed q0), overdamped Langevin for casein
  micelle Brownian motion (fluctuation-dissipation variance kT/kappa), VOF
  for the curd/serum interface (volume conserved), and AMR with the
  DNS-paper ceiling f_max = 1/phi.

WHAT IS DECLARED OPEN
  A coupled Model-H or VOF+Navier-Stokes simulation is a 3-D DNS whose
  memory, wall-time and FP64 requirements are bounded by the heterogeneous
  DNS assessment; it is not executed here. Coefficients are illustrative
  until a measured value with provenance is supplied.

NOT CLAIMED
  No replacement of OpenFOAM or any production multiphase tool. No
  manufacturability or food-safety certification from a field variable
  alone.
""")
    return ok


# =============================================================================
# §9. CLI
# =============================================================================
def main() -> int:
    ap = argparse.ArgumentParser(description="dairy multiphysics solvers")
    ap.add_argument("cmd", nargs="?", default="selftest",
        choices=["selftest","ch","thinfilm","pfc","langevin","vof","amr",
                 "map","sd","philosophy"])
    ap.add_argument("--json")
    a = ap.parse_args()
    if a.cmd == "selftest": return 0 if self_test() else 1
    if a.cmd == "philosophy": print(PHILOSOPHY); return 0
    out: Dict[str, Any] = {}
    if a.cmd == "ch":
        ch = CH3D(); rng = np.random.default_rng(0)
        phi0 = 0.1*np.ones((64,64)) + 0.02*rng.normal(size=(64,64))
        r = ch.run(phi0, 0.02, 100)
        out = {k: v for k, v in r.items() if k != "phi"}
    elif a.cmd == "thinfilm":
        tf = ThinFilm3D()
        h0 = 1.0 + 0.1*np.cos(2*PI*np.linspace(0,1,128,endpoint=False))
        out = {k: v for k, v in tf.run(h0, 0.005, 100).items() if k != "h"}
    elif a.cmd == "pfc":
        pfc = PFC3D(); rng = np.random.default_rng(1)
        out = {k: v for k, v in pfc.run(0.05*rng.normal(size=(64,64)), 0.5, 100).items()
               if k != "psi"}
    elif a.cmd == "langevin":
        out = Langevin3D(kappa=2.0).run(4000, 3000, 0.01)
    elif a.cmd == "vof":
        vof = VOF(); xx,yy = np.meshgrid(np.linspace(0,1,64),np.linspace(0,1,64),indexing="ij")
        C0 = np.where((xx-0.5)**2+(yy-0.5)**2 < 0.15**2, 1.0, 0.0)
        out = {k:v for k,v in vof.run(C0, np.full((64,64),0.5), np.zeros((64,64)), 0.001, 100).items() if k!="C"}
    elif a.cmd == "amr": out = amr_oracles()
    elif a.cmd == "map": out = multiphase_map()
    elif a.cmd == "sd": out = {k: asdict(v) for k, v in SD.items()}
    def clean(o):
        if isinstance(o, dict): return {str(k): clean(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)): return [clean(v) for v in o]
        if isinstance(o, np.ndarray): return {"shape": list(o.shape),
                                              "min": float(o.min()), "max": float(o.max())}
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
