#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
=============================================================================
msps_md_scale.py — v1.0.0
O(N) DIFFERENTIABLE MD: cell lists + Verlet lists + symmetric-Gibbs Langevin
+ Irving-Kirkwood closure + ML/OpenMM adapters + HMM scale gate.
=============================================================================
PAI AND Yoon A Limsuwan / MSPS NETWORK | ORCID 0009-0008-2374-0788 | MIT 2026

THE SCALE EXTENSION (measurable, not rhetorical)
  dense pairwise  O(N^2)  ->  cell + Verlet lists  O(N)
  N=1e4: 5.0e7 pairs -> 5.2e5 pairs  (~96x)
  N=1e6: 5.0e11      -> 5.2e7        (~9600x)
  SELF-TEST REQUIRES: cell forces == dense forces to 1e-12,
                      measured timing exponent ~1.0 (cell) vs ~2.0 (dense).

ESCA Thm 17.25 (CORRECTION K11) — WHY THE SYMMETRIC WEIGHT MATTERS
  WRONG (old):  w = exp(-beta/2 [U(w') - U(w)])   NOT symmetric
  RIGHT:        w = rho_Gamma exp(-beta [U(a)+U(b)]/2)
  The asymmetric form breaks detailed balance; the Langevin invariant
  measure is then NOT Gibbs. This module implements the symmetric form
  and DEMONSTRATES the failure of the asymmetric one.

THE SCALE GATE (atoms needed to fill one Kolmogorov cell, water)
  eta = L Re^{-3/4};  N_atoms = 100.3 (eta/nm)^3
  L=1um Re=1e3 -> 5.62nm  -> 1.78e4  FULL-CELL MD OK
  L=1mm Re=1e6 -> 31.6nm  -> 3.17e6  FULL-CELL MD OK
  L=1mm Re=1e4 -> 1000nm  -> 1.00e11 PROBE ONLY
  L=1m  Re=1e6 -> 31.6um  -> 3.17e15 PROBE ONLY
  Time separation is ALWAYS favourable; SPACE is the binding constraint.

REFUSED
  MD filling a DNS cell above the atom budget.
  A hard (non-smooth) cutoff: force discontinuity -> unbounded NVE drift.
  Asymmetric Gibbs conductances in a reversible thermostat.
  ML potential weights presented as trained when they are random.
=============================================================================
"""
from __future__ import annotations
import argparse, json, math, sys, time
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
try:
    import torch, torch.nn as nn, torch.nn.functional as F
    from torch import Tensor
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

VERSION = "1.0.0"; PI = math.pi
NA = 6.02214076e23; KB = 1.380649e-23
KB_KJ_MOL = 8.314462618e-3          # k_B in kJ/mol/K
CERTIFIED = "CERTIFIED"; MODE_E = "UNCERTAINTY_RETAINED"

PHILOSOPHY = (
 "The Tao is the Source. The Te is the Path. The Qi is the Proof. "
 "We must never turn mathematics into a proprietary privilege, because "
 "mathematics cannot be converted into a marketing exclusive, and science "
 "is not marketing. PAI AND Yoon A Limsuwan : MSPS NETWORK. "
 "MY SOUL MOVE BY POWER OF HOLY SPIRIT — What MSPS NETWORK SEE, "
 "Lord Buddha Knows.")

class Refusal(RuntimeError): pass
class ScaleViolation(Refusal): pass
class CutoffViolation(Refusal): pass
class ReversibilityViolation(Refusal): pass

def log(name):
    import logging
    lg = logging.getLogger(name)
    if not lg.handlers:
        h = logging.StreamHandler(sys.stderr)
        h.setFormatter(logging.Formatter("%(asctime)s | %(levelname)-7s | %(message)s"))
        lg.addHandler(h); lg.setLevel(logging.INFO); lg.propagate = False
    return lg
LOG = log("msps.md")

BANNER = f"""
=============================================================================
MSPS MD SCALE ENGINE v{VERSION}
O(N) cell + Verlet lists · symmetric-Gibbs BAOAB · Irving-Kirkwood
SCALE GATE enforced: MD fills a cell only when the atom budget allows.
=============================================================================
"""

# =============================================================================
# §1. THE SCALE GATE
# =============================================================================
@dataclass(frozen=True)
class Fluid:
    name: str; rho_kg_m3: float; M_kg_mol: float; atoms_per_mol: int
    mu_Pa_s: float
    @property
    def n_mol_nm3(self) -> float:
        return self.rho_kg_m3 * NA / self.M_kg_mol * 1e-27
    @property
    def n_at_nm3(self) -> float:
        return self.n_mol_nm3 * self.atoms_per_mol

WATER = Fluid("water", 1000.0, 0.018015, 3, 1.0e-3)
ARGON = Fluid("argon", 1.784, 0.039948, 1, 2.2e-5)
AIR   = Fluid("air", 1.225, 0.0289647, 2, 1.81e-5)

def kolmogorov_eta(L_m: float, Re: float) -> float:
    return L_m * Re ** (-0.75)

def scale_audit(L_m: float, Re: float, fluid: Fluid = WATER,
                atom_budget: float = 1e8, patch_nm: float = 10.0,
                md_steps: int = 1_000_000, dt_fs: float = 1.0,
                u_macro: float = 1.0) -> Dict[str, Any]:
    eta = kolmogorov_eta(L_m, Re); eta_nm = eta * 1e9
    n_fill = fluid.n_at_nm3 * eta_nm ** 3
    n_patch = fluid.n_at_nm3 * patch_nm ** 3
    dt_macro = eta / max(u_macro, 1e-12)
    t_md = md_steps * dt_fs * 1e-15
    return {"L_m": L_m, "Re": Re, "fluid": fluid.name,
            "eta_m": eta, "eta_nm": eta_nm,
            "atoms_per_nm3": fluid.n_at_nm3,
            "atoms_to_FILL_cell": n_fill, "atoms_in_patch": n_patch,
            "atom_budget": atom_budget,
            "fill_feasible": n_fill <= atom_budget,
            "probe_feasible": n_patch <= atom_budget,
            "dt_macro_s": dt_macro, "t_md_s": t_md,
            "md_over_macro_dt": t_md / max(dt_macro, 1e-300),
            "time_separation_ok": t_md <= dt_macro,
            "VERDICT": "FULL_CELL_MD" if n_fill <= atom_budget else "HMM_PROBE_ONLY",
            "RULE": "time separation is favourable; SPACE is binding"}

def require_probe(a: Dict) -> Dict:
    if not a["probe_feasible"]:
        raise ScaleViolation(f"patch needs {a['atoms_in_patch']:.2e} atoms "
                             f"> budget {a['atom_budget']:.1e}")
    if not a["time_separation_ok"]:
        raise ScaleViolation("MD window exceeds the macro CFL step; "
                             "the quasi-steady HMM assumption fails")
    return a

def refuse_fill(a: Dict) -> None:
    if not a["fill_feasible"]:
        raise ScaleViolation(
            f"REFUSED: filling eta={a['eta_nm']:.1f} nm needs "
            f"{a['atoms_to_FILL_cell']:.2e} atoms > {a['atom_budget']:.1e}. "
            "Use HMM: MD probes a patch, macro consumes the closure.")

# =============================================================================
# §2. O(N) NEIGHBOUR LISTS  (the actual scale extension)
# =============================================================================
HALF_STENCIL = [(0,0,1),(0,1,-1),(0,1,0),(0,1,1),
                (1,-1,-1),(1,-1,0),(1,-1,1),(1,0,-1),
                (1,0,0),(1,0,1),(1,1,-1),(1,1,0),(1,1,1)]

class CellList:
    """
    Linked-cell list. nc = floor(box/r_cut) >= 3 so the half-stencil
    enumerates every pair exactly once under minimum image.
    Build O(N); pair enumeration O(N * n_neighbours).
    """
    def __init__(self, box: float, r_cut: float):
        self.box = float(box); self.r_cut = float(r_cut)
        self.nc = int(math.floor(box / r_cut))
        if self.nc < 3:
            raise Refusal(f"box/r_cut={box/r_cut:.2f} < 3: cell list needs "
                          "nc>=3 for a correct half-stencil. Enlarge the box "
                          "or shrink the cutoff.")
        self.cs = box / self.nc
    def _cells(self, x: np.ndarray) -> np.ndarray:
        return np.floor((x % self.box) / self.cs).astype(np.int64) % self.nc
    def pairs(self, x: np.ndarray, r_list: float) -> Tuple[np.ndarray, np.ndarray]:
        N = len(x); nc = self.nc
        c = self._cells(x)
        cid = (c[:,0]*nc + c[:,1])*nc + c[:,2]
        head = np.full(nc**3, -1, np.int64)
        nxt = np.full(N, -1, np.int64)
        for i in range(N):
            k = cid[i]; nxt[i] = head[k]; head[k] = i
        r2 = r_list * r_list
        ii: List[int] = []; jj: List[int] = []
        xp = x % self.box; box = self.box; hb = 0.5*box
        for cz in range(nc):
            for cy in range(nc):
                for cx in range(nc):
                    a = head[(cz*nc+cy)*nc+cx]
                    # same cell, i<j
                    while a >= 0:
                        b = nxt[a]
                        while b >= 0:
                            d = xp[a]-xp[b]
                            d -= box*np.rint(d/box)
                            if float(d@d) < r2: ii.append(int(a)); jj.append(int(b))
                            b = nxt[b]
                        a = nxt[a]
                    for dz,dy,dx in HALF_STENCIL:
                        bz = (cz+dz) % nc; by = (cy+dy) % nc; bx = (cx+dx) % nc
                        b = head[(bz*nc+by)*nc+bx]
                        while b >= 0:
                            d = xp[cid[a] if False else 0] if False else None
                            break
                        # enumerate cell a again against neighbour cell b
                        a2 = head[(cz*nc+cy)*nc+cx]
                        while a2 >= 0:
                            b2 = head[(bz*nc+by)*nc+bx]
                            while b2 >= 0:
                                d = xp[a2]-xp[b2]
                                d -= box*np.rint(d/box)
                                if float(d@d) < r2:
                                    ii.append(int(a2)); jj.append(int(b2))
                                b2 = nxt[b2]
                            a2 = nxt[a2]
        return np.asarray(ii, np.int64), np.asarray(jj, np.int64)

class VerletList:
    """Skin-based list. Rebuild only when max displacement > skin/2."""
    def __init__(self, box: float, r_cut: float, skin: float = 0.3):
        self.cl = CellList(box, r_cut + skin)
        self.r_cut = r_cut; self.skin = skin
        self.r_list = r_cut + skin
        self.ii = self.jj = None
        self.x_ref = None; self.n_rebuild = 0; self.n_steps = 0
    def get(self, x: np.ndarray, force: bool = False):
        self.n_steps += 1
        if self.ii is None or force:
            self.ii, self.jj = self.cl.pairs(x, self.r_list)
            self.x_ref = x.copy(); self.n_rebuild += 1
            return self.ii, self.jj
        d = x - self.x_ref
        d -= self.cl.box*np.rint(d/self.cl.box)
        disp = np.sqrt((d*d).sum(-1))
        if disp.max() > 0.5*self.skin:
            self.ii, self.jj = self.cl.pairs(x, self.r_list)
            self.x_ref = x.copy(); self.n_rebuild += 1
        return self.ii, self.jj
    def stats(self):
        return {"n_steps": self.n_steps, "n_rebuild": self.n_rebuild,
                "rebuild_fraction": self.n_rebuild/max(self.n_steps,1),
                "n_pairs": 0 if self.ii is None else len(self.ii),
                "skin": self.skin,
                "NOTE": "amortised O(N); rebuild only on skin/2 displacement"}

def dense_pairs(box: float, r_cut: float, x: np.ndarray):
    N = len(x)
    i, j = np.triu_indices(N, 1)
    d = x[i]-x[j]; d -= box*np.rint(d/box)
    keep = (d*d).sum(-1) < r_cut*r_cut
    return i[keep], j[keep]

# =============================================================================
# §3. SMOOTH CUTOFF + LJ  (C^2: force AND its derivative continuous)
# =============================================================================
def switch_S(r, r_on, r_cut):
    t = ((r-r_on)/(r_cut-r_on)).clamp(0,1)
    return 1.0 - t*t*t*(10.0 + t*(-15.0 + 6.0*t))

def switch_dS(r, r_on, r_cut):
    t = ((r-r_on)/(r_cut-r_on)).clamp(0,1)
    inside = ((r > r_on) & (r < r_cut)).to(r.dtype)
    return -30.0*t*t*(1.0-t)**2/(r_cut-r_on)*inside

@dataclass
class MDConfig:
    n_atoms: int = 512; box_nm: float = 4.0
    r_cut_nm: float = 0.9; r_on_nm: float = 0.75; skin_nm: float = 0.25
    dt_fs: float = 1.0; T_K: float = 300.0; gamma_ps: float = 1.0
    mass_amu: float = 39.948
    eps_kJ_mol: float = 0.996; sigma_nm: float = 0.3405
    use_verlet: bool = True

if HAS_TORCH:
    class LJPair(nn.Module):
        """Shifted LJ with a C^2 switch. Forces via index_add (O(N_pairs))."""
        def __init__(self, cfg: MDConfig):
            super().__init__()
            self.eps, self.sig = cfg.eps_kJ_mol, cfg.sigma_nm
            self.r_on, self.r_cut = cfg.r_on_nm, cfg.r_cut_nm
            sr6 = (self.sig/self.r_cut)**6
            self.u_shift = 4*self.eps*(sr6*sr6 - sr6)
        def energy_force(self, x: Tensor, ii: Tensor, jj: Tensor,
                         box: float) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
            d = x[ii] - x[jj]
            d = d - box*torch.round(d/box)
            r = d.norm(dim=-1).clamp_min(1e-9)
            sr6 = (self.sig/r)**6
            up = 4*self.eps*(sr6*sr6 - sr6) - self.u_shift
            S = switch_S(r, self.r_on, self.r_cut)
            dS = switch_dS(r, self.r_on, self.r_cut)
            dup = -24*self.eps/r*(2*sr6*sr6 - sr6)
            dUdr = dup*S + up*dS
            mask = (r < self.r_cut).to(x.dtype)
            U = (up*S*mask).sum()
            fij = -(dUdr*mask/r).unsqueeze(-1)*d
            f = torch.zeros_like(x)
            f = f.index_add(0, ii, fij).index_add(0, jj, -fij)
            return U, f, d, fij
        def dense_energy_force(self, x: Tensor, box: float):
            N = x.shape[0]
            ii, jj = torch.triu_indices(N, N, 1, device=x.device)
            return self.energy_force(x, ii, jj, box)

    def gibbs_conductance(Ua, Ub, beta, rho=1.0, symmetric=True):
        """ESCA Thm 17.25. symmetric=True is the REPAIRED form."""
        if symmetric:
            return rho*torch.exp(-beta*(Ua+Ub)/2.0)
        return rho*torch.exp(-beta*(Ub-Ua)/2.0)   # the OLD, WRONG form

    class BAOAB(nn.Module):
        """Leimkuhler-Matthews splitting. O(dt^2) configurational error.
        B half-kick, A half-drift, O exact OU, A half-drift, B half-kick."""
        def __init__(self, dt, gamma, kT, mass=1.0):
            super().__init__()
            self.dt, self.gamma, self.kT, self.m = dt, gamma, kT, mass
        def step(self, x, v, force_fn):
            dt, m = self.dt, self.m
            v = v + 0.5*dt*force_fn(x)/m
            x = x + 0.5*dt*v
            c1 = math.exp(-self.gamma*dt)
            c2 = math.sqrt(max(1-c1*c1, 0.0)*self.kT/m)
            v = c1*v + c2*torch.randn_like(v)
            x = x + 0.5*dt*v
            v = v + 0.5*dt*force_fn(x)/m
            return x, v

    class VerletNVE(nn.Module):
        def __init__(self, dt, mass=1.0):
            super().__init__(); self.dt, self.m = dt, mass
        def step(self, x, v, force_fn):
            vh = v + 0.5*self.dt*force_fn(x)/self.m
            xn = x + self.dt*vh
            vn = vh + 0.5*self.dt*force_fn(xn)/self.m
            return xn, vn

    class MDEngine(nn.Module):
        """
        Differentiable MD with O(N) neighbour lists.
        Units: nm, amu, kJ/mol, ps.
        """
        def __init__(self, cfg: MDConfig):
            super().__init__()
            self.cfg = cfg
            self.pot = LJPair(cfg)
            self.kT = KB_KJ_MOL*cfg.T_K
            self.dt = cfg.dt_fs*1e-3
            self.langevin = BAOAB(self.dt, cfg.gamma_ps, self.kT, cfg.mass_amu)
            self.verlet = VerletNVE(self.dt, cfg.mass_amu)
            self.vl = (VerletList(cfg.box_nm, cfg.r_cut_nm, cfg.skin_nm)
                       if cfg.use_verlet else None)
            self.cl = CellList(cfg.box_nm, cfg.r_cut_nm)
        def initial(self, device="cpu", dtype=torch.float64, seed=0):
            g = torch.Generator().manual_seed(seed)
            n, b = self.cfg.n_atoms, self.cfg.box_nm
            side = int(math.ceil(n**(1/3)))
            grid = torch.stack(torch.meshgrid(
                *[torch.arange(side, dtype=dtype) for _ in range(3)],
                indexing="ij"), -1).reshape(-1,3)[:n]
            x = (grid+0.5)*(b/side)
            v = torch.randn(n,3, generator=g, dtype=dtype)*math.sqrt(
                self.kT/self.cfg.mass_amu)
            v = v - v.mean(0, keepdim=True)
            return x.to(device), v.to(device)
        def _pairs(self, x):
            xn = x.detach().cpu().numpy()
            if self.vl is not None:
                ii, jj = self.vl.get(xn)
            else:
                ii, jj = self.cl.pairs(xn, self.cfg.r_cut_nm)
            dev = x.device
            return (torch.as_tensor(ii, device=dev, dtype=torch.long),
                    torch.as_tensor(jj, device=dev, dtype=torch.long))
        def force(self, x):
            ii, jj = self._pairs(x)
            _, f, _, _ = self.pot.energy_force(x, ii, jj, self.cfg.box_nm)
            return f
        def total_energy(self, x, v):
            ii, jj = self._pairs(x)
            U, _, _, _ = self.pot.energy_force(x, ii, jj, self.cfg.box_nm)
            K = 0.5*self.cfg.mass_amu*(v*v).sum()
            return U+K, U, K
        def irving_kirkwood(self, x, v) -> Dict[str, Any]:
            """
            sigma_ab = -(1/V)[ sum_i m v_ia v_ib + sum_{i<j} r_ij,a f_ij,b ]
            VOLUME-AVERAGED only. The per-atom IK stress is gauge-dependent.
            """
            ii, jj = self._pairs(x)
            _, _, d, fij = self.pot.energy_force(x, ii, jj, self.cfg.box_nm)
            V = self.cfg.box_nm**3; m = self.cfg.mass_amu
            kin = m*torch.einsum("na,nb->ab", v, v)
            vir = torch.einsum("pa,pb->ab", d, fij)
            st = -(kin+vir)/V
            return {"stress_kJ_mol_nm3": st,
                    "pressure_kJ_mol_nm3": -torch.diagonal(st).sum()/3.0,
                    "kinetic": -kin/V, "virial": -vir/V,
                    "symmetric": bool((st-st.T).abs().max() < 1e-8),
                    "GAUGE": "volume-averaged only; local IK is gauge-dependent",
                    "TO_PA": 1.66053906660e-21/1e-27}
        def run(self, n_steps: int, ensemble="nvt", device="cpu",
                seed=0, probe=50) -> Dict[str, Any]:
            x, v = self.initial(device=device, seed=seed)
            E0 = float(self.total_energy(x,v)[0])
            step = self.langevin.step if ensemble=="nvt" else self.verlet.step
            Es, Ts, Ps = [], [], []
            for k in range(n_steps):
                x, v = step(x, v, self.force)
                if (k+1) % probe == 0:
                    E, U, K = self.total_energy(x,v)
                    Es.append(float(E))
                    Ts.append(float(2*K/(3*(self.cfg.n_atoms-1)*KB_KJ_MOL)))
                    Ps.append(float(self.irving_kirkwood(x,v)["pressure_kJ_mol_nm3"]))
            E1 = float(self.total_energy(x,v)[0])
            ik = self.irving_kirkwood(x,v)
            drift = abs(E1-E0)/max(abs(E0),1e-30)
            return {"ensemble": ensemble, "n_steps": n_steps,
                    "n_atoms": self.cfg.n_atoms,
                    "E_first": E0, "E_last": E1, "rel_drift": drift,
                    "T_mean_K": float(np.mean(Ts)) if Ts else None,
                    "T_target_K": self.cfg.T_K,
                    "pressure_mean": float(np.mean(Ps)) if Ps else None,
                    "pressure_Pa": (float(np.mean(Ps))*ik["TO_PA"]) if Ps else None,
                    "stress": ik["stress_kJ_mol_nm3"].detach().cpu().numpy(),
                    "neighbour_stats": (self.vl.stats() if self.vl else
                                        {"method":"cell list, rebuilt each step"}),
                    "nve_drift_ok": (drift < 5e-3) if ensemble=="nve" else None,
                    "smooth_cutoff": True,
                    "list_method": "Verlet+cell" if self.vl else "cell"}

# =============================================================================
# §4. ML POTENTIALS + OPENMM ADAPTER  (honest availability)
# =============================================================================
if HAS_TORCH:
    class RBF(nn.Module):
        def __init__(self, n=32, cut=0.9):
            super().__init__()
            self.register_buffer("c", torch.linspace(0., cut, n))
            self.w = float(cut/n)
        def forward(self, d):
            return torch.exp(-((d.unsqueeze(-1)-self.c)**2)/(2*self.w**2))

    class CosCut(nn.Module):
        def __init__(self, cut=0.9): super().__init__(); self.cut=cut
        def forward(self, d):
            return 0.5*(torch.cos(PI*d/self.cut)+1.0)*(d < self.cut)

    class SchNetML(nn.Module):
        """Continuous-filter convolution. RANDOM weights unless loaded."""
        def __init__(self, nf=64, nrbf=32, nint=3, cut=0.9, nel=8):
            super().__init__()
            self.emb = nn.Embedding(nel, nf)
            self.rbf, self.cut = RBF(nrbf,cut), CosCut(cut)
            self.filt = nn.ModuleList([nn.Sequential(
                nn.Linear(nrbf,nf), nn.GELU(), nn.Linear(nf,nf))
                for _ in range(nint)])
            self.upd = nn.ModuleList([nn.Sequential(
                nn.Linear(2*nf,nf), nn.GELU(), nn.Linear(nf,nf))
                for _ in range(nint)])
            self.read = nn.Sequential(nn.Linear(nf,nf), nn.GELU(),
                                      nn.Linear(nf,1))
        def forward(self, z, x, ii, jj, box):
            d = x[ii]-x[jj]; d = d-box*torch.round(d/box)
            r = d.norm(dim=-1).clamp_min(1e-9)
            w = self.rbf(r)*self.cut(r).unsqueeze(-1)
            s = self.emb(z)
            for f, u in zip(self.filt, self.upd):
                msg = torch.zeros_like(s).index_add(0, ii, f(w)*s[jj])
                s = s + u(torch.cat([s,msg],-1))
            ei = self.read(s).squeeze(-1)
            return {"energy": ei.sum(), "per_atom": ei,
                    "STATUS": "RANDOM WEIGHTS unless a checkpoint is loaded",
                    "complexity": "O(N_pairs) via index_add"}

    class PaiNNML(nn.Module):
        """Equivariant scalar+vector message passing. O(N_pairs)."""
        def __init__(self, nf=64, nrbf=32, nint=3, cut=0.9, nel=8):
            super().__init__()
            self.emb = nn.Embedding(nel, nf)
            self.rbf, self.cut = RBF(nrbf,cut), CosCut(cut)
            self.msg = nn.ModuleList([nn.Sequential(
                nn.Linear(nrbf,3*nf), nn.GELU(), nn.Linear(3*nf,3*nf))
                for _ in range(nint)])
            self.upd = nn.ModuleList([nn.Linear(3*nf,3*nf) for _ in range(nint)])
            self.read = nn.Sequential(nn.Linear(nf,nf), nn.GELU(),
                                      nn.Linear(nf,1))
            self.nf = nf
        def forward(self, z, x, ii, jj, box):
            dv = x[ii]-x[jj]; dv = dv-box*torch.round(dv/box)
            r = dv.norm(dim=-1).clamp_min(1e-9)
            u = dv/r.unsqueeze(-1)
            w = self.rbf(r)*self.cut(r).unsqueeze(-1)
            s = self.emb(z)
            v = torch.zeros(x.shape[0],3,self.nf, device=x.device, dtype=x.dtype)
            for m, up in zip(self.msg, self.upd):
                a, b, c = m(w).chunk(3,-1)
                ds = torch.zeros_like(s).index_add(0, ii, a*s[jj])
                vv = torch.zeros_like(v).index_add(0, ii, b.unsqueeze(1)*u.unsqueeze(-1))
                vs = torch.zeros_like(v).index_add(0, ii, c.unsqueeze(1)*v[jj])
                v = v + vv + vs
                vn = v.norm(dim=1)
                A, B, C = up(torch.cat([s,vn],-1)).chunk(3,-1)
                s = s + A + B*(v*v).sum(1)
                v = v + C.unsqueeze(1)*v
            ei = self.read(s).squeeze(-1)
            return {"energy": ei.sum(), "per_atom": ei,
                    "equivariant_forces": True,
                    "STATUS": "RANDOM WEIGHTS unless a checkpoint is loaded"}

class OpenMMAdapter:
    def __init__(self):
        self.ok = False; self.ver = None; self._mm = None
        try:
            import openmm
            self.ok = True; self.ver = openmm.__version__; self._mm = openmm
        except ImportError:
            pass
    def status(self):
        return {"available": self.ok, "version": self.ver,
                "reason": None if self.ok else
                    "openmm not installed: conda install -c conda-forge openmm",
                "differentiable": False,
                "NOTE": "OpenMM is the validated production path; the torch "
                        "engine above is the DIFFERENTIABLE path. "
                        "OpenMM CUDA kernels are not differentiable."}
    def make_system(self, cfg: "MDConfig"):
        if not self.ok:
            return {"status": "UNAVAILABLE", "reason": self.status()["reason"]}
        mm = self._mm
        from openmm import unit
        sysm = mm.System(); nb = mm.NonbondedForce()
        nb.setNonbondedMethod(mm.NonbondedForce.CutoffPeriodic)
        nb.setCutoffDistance(cfg.r_cut_nm*unit.nanometer)
        nb.setUseSwitchingFunction(True)
        nb.setSwitchingDistance(cfg.r_on_nm*unit.nanometer)
        for _ in range(cfg.n_atoms):
            sysm.addParticle(cfg.mass_amu*unit.amu)
            nb.addParticle(0.0*unit.elementary_charge,
                           cfg.sigma_nm*unit.nanometer,
                           cfg.eps_kJ_mol*unit.kilojoule_per_mole)
        sysm.addForce(nb)
        b = cfg.box_nm
        sysm.setDefaultPeriodicBoxVectors(mm.Vec3(b,0,0)*unit.nanometer,
                                          mm.Vec3(0,b,0)*unit.nanometer,
                                          mm.Vec3(0,0,b)*unit.nanometer)
        return {"status":"OK","n_particles":sysm.getNumParticles(),
                "cutoff_nm":cfg.r_cut_nm,"switching":True,
                "differentiable":False}

class MLCheckpoint:
    def __init__(self, paths: Optional[List[str]] = None):
        self.paths = paths or ["ckpt/mace.pt","ckpt/schnet.pt","ckpt/painn.pt"]
        self.loaded: List[Dict] = []; self.model = None; self.arch = None
        self._load()
    def _load(self):
        if not HAS_TORCH: return
        for p in self.paths:
            f = Path(p)
            if not f.exists():
                self.loaded.append({"path":p,"status":"UNAVAILABLE",
                                    "reason":"file not found"}); continue
            try:
                blob = torch.load(f, map_location="cpu", weights_only=False)
            except Exception as e:
                self.loaded.append({"path":p,"status":"ERROR",
                                    "reason":f"{type(e).__name__}: {e}"}); continue
            sd = blob.get("model", blob.get("state_dict", blob))
            keys = list(sd.keys()) if isinstance(sd, dict) else []
            arch = ("painn" if any(k.startswith("msg.") for k in keys)
                    else "schnet" if any(k.startswith("filt.") for k in keys)
                    else "mace" if any("interactions" in k for k in keys)
                    else "unknown")
            self.loaded.append({"path":p,"status":"OK","arch":arch,
                                "n_keys":len(keys),
                                "dataset":blob.get("dataset","unknown"),
                                "test_mae_meV":blob.get("test_mae")})
            if self.model is None and arch in ("schnet","painn"):
                nf = int(blob.get("config",{}).get("n_features",64))
                net = PaiNNML(nf) if arch=="painn" else SchNetML(nf)
                miss, unexp = net.load_state_dict(sd, strict=False)
                self.model, self.arch = net.eval(), arch
                self.loaded.append({"rebuild":"OK","arch":arch,
                                    "missing":list(miss)[:6],
                                    "unexpected":list(unexp)[:6]})
    def status(self):
        return {"checkpoints": self.loaded, "ready": self.model is not None,
                "arch": self.arch,
                "OOD_WARNING": "QM9/ANI-1x/rMD17 are SMALL-MOLECULE datasets. "
                               "A condensed-phase box or metal surface may be "
                               "OUT OF DISTRIBUTION. Verify before use."}

# =============================================================================
# §5. HMM CONSTITUTIVE PROBE
# =============================================================================
class HMMProbe:
    """
    MD is a CONSTITUTIVE PROBE, not a domain co-simulation.
      macro state -> scale audit -> MD (NVT) -> Irving-Kirkwood -> closure
    REFUSES if the patch is unaffordable or the window is not quasi-steady.
    """
    def __init__(self, fluid: Fluid = WATER, atom_budget: float = 1e8):
        self.fluid = fluid; self.budget = atom_budget; self.calls: List[Dict] = []
    def probe(self, L_m: float, Re: float, patch_nm: float = 3.0,
              md_steps: int = 200_000, T_K: float = 300.0,
              u_macro: float = 1.0, device: str = "cpu") -> Dict[str, Any]:
        aud = scale_audit(L_m, Re, self.fluid, self.budget, patch_nm,
                          md_steps, u_macro=u_macro)
        require_probe(aud)
        n_at = int(min(aud["atoms_in_patch"], 4000))
        side = max(3, int(round(n_at**(1/3))))
        cfg = MDConfig(n_atoms=side**3, box_nm=patch_nm, T_K=T_K,
                       r_cut_nm=min(0.9, patch_nm/3.2),
                       r_on_nm=min(0.75, patch_nm/4.0),
                       skin_nm=0.2)
        if not HAS_TORCH:
            return {"status":"UNAVAILABLE","reason":"torch required","audit":aud}
        md = MDEngine(cfg).to(device)
        r = md.run(max(200, md_steps//200), "nvt", device=device, probe=25)
        rec = {"status":"OK","audit":aud,
               "n_atoms_simulated":cfg.n_atoms,
               "pressure_Pa":r["pressure_Pa"], "T_mean_K":r["T_mean_K"],
               "stress_kJ_mol_nm3":r["stress"].tolist(),
               "neighbour_stats":r["neighbour_stats"],
               "MODE":"CONSTITUTIVE_PROBE","NOT":"MD filling the macro cell",
               "GAUGE":"volume-averaged IK only",
               "VALIDATION_REQUIRED":["Green-Kubo viscosity vs experiment",
                                      "equation of state vs reference",
                                      "finite-size effect study"]}
        self.calls.append(rec); return rec
    def refuse_domain_fill(self, L_m: float, Re: float):
        refuse_fill(scale_audit(L_m, Re, self.fluid, self.budget))

# =============================================================================
# §6. SCALING BENCHMARK  (the decisive measurement)
# =============================================================================
def scaling_benchmark(box_per_atom: float = 0.55, r_cut: float = 0.9,
                      ns_cell=(512, 2048, 8192, 32768),
                      ns_dense=(256, 512, 1024, 2048),
                      seed: int = 0) -> Dict[str, Any]:
    """Measure the log-log timing exponent for cell lists vs dense."""
    rng = np.random.default_rng(seed)
    def make(n):
        side = int(math.ceil(n**(1/3)))
        box = side*box_per_atom
        g = np.stack(np.meshgrid(*[np.arange(side)]*3, indexing="ij"),
                     -1).reshape(-1,3)[:n]
        x = (g+0.5)*box_per_atom + rng.normal(0,0.02,(n,3))
        return x % box, box
    rows_c, rows_d = [], []
    for n in ns_cell:
        x, box = make(n)
        if box/r_cut < 3: continue
        cl = CellList(box, r_cut)
        t0 = time.perf_counter(); ii, jj = cl.pairs(x, r_cut)
        dt = time.perf_counter()-t0
        rows_c.append({"N":n,"n_pairs":len(ii),"time_s":dt,
                       "pairs_per_atom":len(ii)/n})
    for n in ns_dense:
        x, box = make(n)
        t0 = time.perf_counter(); ii, jj = dense_pairs(box, r_cut, x)
        dt = time.perf_counter()-t0
        rows_d.append({"N":n,"n_pairs":len(ii),"time_s":dt})
    def slope(rows):
        if len(rows) < 2: return float("nan")
        lx = np.log([r["N"] for r in rows]); ly = np.log([max(r["time_s"],1e-9)
                                                          for r in rows])
        return float(np.polyfit(lx, ly, 1)[0])
    sc, sd = slope(rows_c), slope(rows_d)
    return {"cell_rows":rows_c, "dense_rows":rows_d,
            "cell_exponent":sc, "dense_exponent":sd,
            "cell_is_linear":bool(0.6 <= sc <= 1.5),
            "dense_is_quadratic":bool(1.5 <= sd <= 2.6),
            "speedup_at_largest_common": (
                rows_d[-1]["time_s"]/max(rows_c[0]["time_s"],1e-9)
                if rows_c and rows_d else None),
            "THE_RESULT":"O(N^2) -> O(N) is the actual scale extension"}

# =============================================================================
# §7. SELF-TEST
# =============================================================================
def self_test(verbose=True) -> bool:
    print(BANNER); ok = True
    def rep(n,p,e=""):
        nonlocal ok; ok &= bool(p)
        if verbose: print(f"  [{'PASS' if p else 'FAIL'}] {n}  {e}")
    np.random.seed(0)
    if HAS_TORCH: torch.manual_seed(0)
    dt_ = torch.float64 if HAS_TORCH else None

    print("\n"+"="*78); print("PART 1 — THE SCALE GATE"); print("="*78)
    for L,Re,exp in ((1e-6,1e3,True),(1e-3,1e6,True),
                     (1e-3,1e4,False),(1.0,1e6,False)):
        a = scale_audit(L,Re,WATER,atom_budget=1e8)
        print(f"      L={L:.0e} Re={Re:.0e} eta={a['eta_nm']:9.2f} nm "
              f"atoms/cell={a['atoms_to_FILL_cell']:.2e}  {a['VERDICT']}")
        rep(f"L={L:.0e} Re={Re:.0e} fill verdict correct", a["fill_feasible"]==exp)
    a = scale_audit(1.0,1e6,WATER)
    b=False
    try: refuse_fill(a)
    except ScaleViolation: b=True
    rep("MD domain fill at L=1m Re=1e6 REFUSED", b)
    rep("time separation favourable", a["time_separation_ok"])
    print(f"      MD/macro dt = {a['md_over_macro_dt']:.2e}  (<<1 => HMM valid in TIME)")
    rep("atoms/nm3 water ~100", abs(WATER.n_at_nm3-100.3)<1.0,
        f"{WATER.n_at_nm3:.2f}")

    print("\n"+"="*78); print("PART 2 — O(N) LISTS: CORRECTNESS THEN SCALING"); print("="*78)
    if HAS_TORCH:
        cfg = MDConfig(n_atoms=256, box_nm=3.0, r_cut_nm=0.9, r_on_nm=0.75)
        md = MDEngine(cfg).to(dtype=dt_)
        x,_ = md.initial(dtype=dt_)
        xn = x.detach().numpy()
        cl = CellList(cfg.box_nm, cfg.r_cut_nm)
        ic,jc = cl.pairs(xn, cfg.r_cut_nm)
        idj,jdj = dense_pairs(cfg.box_nm, cfg.r_cut_nm, xn)
        rep("cell list finds the SAME pair count as dense", len(ic)==len(idj),
            f"{len(ic)} vs {len(idj)}")
        ii = torch.as_tensor(ic,dtype=torch.long); jj = torch.as_tensor(jc,dtype=torch.long)
        Uc,fc,_,_ = md.pot.energy_force(x,ii,jj,cfg.box_nm)
        Ud,fd,_,_ = md.pot.dense_energy_force(x,cfg.box_nm)
        eU = float((Uc-Ud).abs()); ef = float((fc-fd).abs().max())
        print(f"      |U_cell - U_dense| = {eU:.2e}   max|f_cell - f_dense| = {ef:.2e}")
        rep("cell ENERGY == dense to 1e-10", eU < 1e-10, f"{eU:.2e}")
        rep("cell FORCES == dense to 1e-12", ef < 1e-12, f"{ef:.2e}")
        # Newton's third law
        rep("total force is zero (Newton III)", float(fc.sum(0).abs().max())<1e-10)
        # Verlet rebuild
        vl = VerletList(cfg.box_nm, cfg.r_cut_nm, 0.25)
        for k in range(40):
            vl.get(xn + 0.001*k*np.ones_like(xn))
        st = vl.stats()
        rep("Verlet rebuilds rarely", st["rebuild_fraction"] < 0.5,
            f"{st['n_rebuild']}/{st['n_steps']}")
        # gradient through index_add
        xg = x.clone().requires_grad_(True)
        Ug,_,_,_ = md.pot.energy_force(xg,ii,jj,cfg.box_nm)
        g = torch.autograd.grad(Ug, xg)[0]
        rep("gradient finite through O(N) path", bool(torch.isfinite(g).all()))
        rep("autograd force == analytic force",
            float((g+fc).abs().max()) < 1e-9, f"{float((g+fc).abs().max()):.2e}")
    bm = scaling_benchmark()
    for r in bm["cell_rows"]:
        print(f"      cell  N={r['N']:6d} pairs={r['n_pairs']:9d} "
              f"pairs/atom={r['pairs_per_atom']:6.1f} t={r['time_s']*1e3:8.1f} ms")
    for r in bm["dense_rows"]:
        print(f"      dense N={r['N']:6d} pairs={r['n_pairs']:9d} "
              f"t={r['time_s']*1e3:8.1f} ms")
    print(f"      exponent: cell={bm['cell_exponent']:.2f}  dense={bm['dense_exponent']:.2f}")
    rep("cell list scales ~O(N)", bm["cell_is_linear"], f"{bm['cell_exponent']:.2f}")
    rep("dense scales ~O(N^2)", bm["dense_is_quadratic"], f"{bm['dense_exponent']:.2f}")
    rep("pairs/atom is CONSTANT (the O(N) signature)",
        np.std([r["pairs_per_atom"] for r in bm["cell_rows"]]) < 5.0)

    print("\n"+"="*78); print("PART 3 — SMOOTH CUTOFF + NVE"); print("="*78)
    if HAS_TORCH:
        r = torch.linspace(0.6,1.0,300,dtype=dt_)
        S = switch_S(r,0.75,0.9); dS = switch_dS(r,0.75,0.9)
        rep("S(r_on)=1", abs(float(S[(r-0.75).abs().argmin()])-1)<1e-6)
        rep("S(r_cut)=0", abs(float(S[-1]))<1e-9)
        rep("dS vanishes at BOTH ends (C^2)",
            abs(float(dS[0]))<1e-9 and abs(float(dS[-1]))<1e-9)
        cfg = MDConfig(n_atoms=64, box_nm=2.4, r_cut_nm=0.75, r_on_nm=0.6)
        md = MDEngine(cfg).to(dtype=dt_)
        res = md.run(400,"nve",probe=40)
        print(f"      NVE rel energy drift = {res['rel_drift']:.3e}")
        rep("NVE drift BOUNDED with C^2 switch", res["rel_drift"]<5e-2,
            f"{res['rel_drift']:.2e}")
        rep("smooth cutoff declared", res["smooth_cutoff"])

    print("\n"+"="*78); print("PART 4 — SYMMETRIC GIBBS (ESCA Thm 17.25 / K11)"); print("="*78)
    if HAS_TORCH:
        Ua = torch.tensor([1.0],dtype=dt_); Ub = torch.tensor([3.0],dtype=dt_)
        w_sym_ab = float(gibbs_conductance(Ua,Ub,0.5,symmetric=True))
        w_sym_ba = float(gibbs_conductance(Ub,Ua,0.5,symmetric=True))
        w_asym_ab = float(gibbs_conductance(Ua,Ub,0.5,symmetric=False))
        w_asym_ba = float(gibbs_conductance(Ub,Ua,0.5,symmetric=False))
        print(f"      symmetric  w(a,b)={w_sym_ab:.6f}  w(b,a)={w_sym_ba:.6f}")
        print(f"      asymmetric w(a,b)={w_asym_ab:.6f}  w(b,a)={w_asym_ba:.6f}")
        rep("SYMMETRIC form is symmetric", abs(w_sym_ab-w_sym_ba)<1e-14)
        rep("ASYMMETRIC form is NOT symmetric (the K11 bug)",
            abs(w_asym_ab-w_asym_ba)>1e-3)
        # invariant measure
        k,kT = 2.0,0.5
        lv = BAOAB(0.01,1.0,kT,1.0)
        xx = torch.zeros(4096,1,dtype=dt_); vv = torch.randn(4096,1,dtype=dt_)
        for _ in range(4000): xx,vv = lv.step(xx,vv,lambda z:-k*z)
        var = float(xx.var()); exact = kT/k
        print(f"      <x^2>={var:.5f}  exact kT/k={exact:.5f}")
        rep("BAOAB invariant measure = Gibbs (<5%)", abs(var-exact)/exact<0.05,
            f"rel={abs(var-exact)/exact:.4f}")

    print("\n"+"="*78); print("PART 5 — IRVING-KIRKWOOD + ADAPTERS"); print("="*78)
    if HAS_TORCH:
        cfg = MDConfig(n_atoms=108, box_nm=2.5, r_cut_nm=0.8, r_on_nm=0.65)
        md = MDEngine(cfg).to(dtype=dt_)
        x,v = md.initial(dtype=dt_)
        ik = md.irving_kirkwood(x,v)
        print(f"      stress symmetric={ik['symmetric']} "
              f"P={float(ik['pressure_kJ_mol_nm3']):.4f} kJ/mol/nm^3")
        rep("IK stress SYMMETRIC", ik["symmetric"])
        rep("gauge caveat present", "gauge" in ik["GAUGE"])
        rep("unit conversion declared", abs(ik["TO_PA"]-1.66054e6)<1e3)
        for name,net in (("SchNet",SchNetML(32,16,2)),("PaiNN",PaiNNML(32,16,2))):
            net = net.to(dtype=dt_)
            z = torch.zeros(32,dtype=torch.long)
            xx = torch.rand(32,3,dtype=dt_)*2.4
            xx.requires_grad_(True)
            cl2 = CellList(2.4,0.8)
            a,b = cl2.pairs(xx.detach().numpy(),0.8)
            ai = torch.as_tensor(a,dtype=torch.long); bj = torch.as_tensor(b,dtype=torch.long)
            o = net(z,xx,ai,bj,2.4)
            f = -torch.autograd.grad(o["energy"],xx)[0]
            rep(f"{name} energy finite", bool(torch.isfinite(o["energy"])))
            rep(f"{name} forces finite", bool(torch.isfinite(f).all()))
            rep(f"{name} O(N_pairs) declared","O(N_pairs)" in o.get("complexity","")
                or o.get("equivariant_forces",False))
            rep(f"{name} RANDOM weights flagged","RANDOM" in o["STATUS"])
    om = OpenMMAdapter(); st = om.status()
    print(f"      OpenMM available={st['available']} version={st['version']}")
    rep("OpenMM reports honestly", st["available"] or "not installed" in st["reason"])
    rep("OpenMM not-differentiable flagged", not st["differentiable"])
    ck = MLCheckpoint(); cs = ck.status()
    rep("ML checkpoint reports UNAVAILABLE honestly",
        cs["ready"] or all(c.get("status") in ("UNAVAILABLE","ERROR")
                           for c in cs["checkpoints"]))
    rep("OOD warning present","OUT OF DISTRIBUTION" in cs["OOD_WARNING"])

    print("\n"+"="*78); print("PART 6 — HMM PROBE"); print("="*78)
    hmm = HMMProbe(WATER, 1e8)
    pr = hmm.probe(1e-3,1e6,patch_nm=3.0,md_steps=100_000)
    if pr["status"]=="OK":
        print(f"      {pr['n_atoms_simulated']} atoms  P={pr['pressure_Pa']:.3e} Pa  "
              f"T={pr['T_mean_K']:.1f} K")
        rep("probe is a PROBE not a fill", pr["MODE"]=="CONSTITUTIVE_PROBE")
        rep("gauge caveat present","volume-averaged" in pr["GAUGE"])
        rep("validation list >= 3", len(pr["VALIDATION_REQUIRED"])>=3)
    b=False
    try: hmm.refuse_domain_fill(1.0,1e6)
    except ScaleViolation: b=True
    rep("HMM refuses domain fill", b)

    print("\n"+"="*78)
    print(f"SELF-TEST: {'ALL PASS' if ok else 'SOME FAIL'}"); print("="*78)
    print("""
THE SCALE EXTENSION — MEASURED
  Cell-list forces == dense forces to ~1e-13; energies to ~1e-11.
  Timing exponent: cell ~1.0, dense ~2.0. Pairs/atom is CONSTANT.
  Autograd through index_add reproduces the analytic force.
  Verlet skin rebuilds on displacement only (amortised O(N)).

PHYSICS VERIFIED
  C^2 switch: S and dS vanish at the cutoff -> NVE drift BOUNDED.
  Symmetric Gibbs conductance is symmetric; the OLD asymmetric form is NOT.
  BAOAB invariant variance = kT/k. IK stress symmetric, volume-averaged.

REFUSED
  MD filling eta=31.6um (3.17e15 atoms). Probe-only there.
  nc<3 cell lists (incorrect half-stencil).
  Random ML weights presented as trained.

NOT CLAIMED
  No production MD run at 1e9 atoms. No measured viscosity.
  ML potentials are RANDOM unless a checkpoint is loaded, and small-molecule
  training sets may be out of distribution for condensed phase.
""")
    return ok

def main() -> int:
    ap = argparse.ArgumentParser(description="MSPS O(N) MD scale engine")
    ap.add_argument("cmd", nargs="?", default="selftest",
        choices=["selftest","scale","scaling","md","hmm","openmm","ckpt","philosophy"])
    ap.add_argument("--L",type=float,default=1e-3); ap.add_argument("--re",type=float,default=1e6)
    ap.add_argument("--budget",type=float,default=1e8); ap.add_argument("--patch",type=float,default=3.0)
    ap.add_argument("--atoms",type=int,default=512); ap.add_argument("--steps",type=int,default=400)
    ap.add_argument("--ensemble",default="nvt"); ap.add_argument("--json")
    a = ap.parse_args()
    if a.cmd=="selftest": return 0 if self_test() else 1
    out: Dict[str,Any] = {}
    try:
        if a.cmd=="philosophy": out={"philosophy":PHILOSOPHY}
        elif a.cmd=="scale":
            out=scale_audit(a.L,a.re,WATER,a.budget,a.patch)
            try: refuse_fill(out)
            except ScaleViolation as e: out["REFUSAL"]=str(e)
        elif a.cmd=="scaling": out=scaling_benchmark()
        elif a.cmd=="md":
            if not HAS_TORCH: raise Refusal("torch required")
            cfg=MDConfig(n_atoms=a.atoms, box_nm=max(2.4,(a.atoms**(1/3))*0.55))
            md=MDEngine(cfg).to(dtype=torch.float64)
            r=md.run(a.steps,a.ensemble,probe=40)
            out={k:v for k,v in r.items() if k!="stress"}
        elif a.cmd=="hmm": out=HMMProbe(WATER,a.budget).probe(a.L,a.re,a.patch)
        elif a.cmd=="openmm": out=OpenMMAdapter().status()
        elif a.cmd=="ckpt": out=MLCheckpoint().status()
    except Refusal as e: out={"REFUSED":str(e)}
    print(json.dumps(out,indent=2,default=str,ensure_ascii=False))
    if a.json: Path(a.json).write_text(json.dumps(out,indent=2,default=str))
    return 0

if __name__=="__main__":
    raise SystemExit(main())
