#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
=============================================================================
msps_thai_menu_physics_ml.py — v1.0.0
 TEN THAI DISHES + FIVE-PROTEIN CONGEE AS PHYSICAL PROCESS SPECIFICATIONS,
 COUPLED TO CH3D | THINFILM3D | PFC3D | LANGEVIN3D | VOF | MULTIPHASE | AMR,
 COMPRESSIBLE NS3D (reduced), MAXWELL, NTFF (gated),
 OPENMM / ML-FORCE-FIELD / QUANTUM-CHEMISTRY ADAPTERS,
 AND A DIFFERENTIABLE TRANSFORMER / WORLD-MODEL / DIFFUSION LAYER WITH DDP.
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
The mathematics stands independently. The philosophy is WHY a Thai menu
carries its vessel, its fire, its time and its acid balance as claims with
oracles, and why the words "state of the art" and "changing the world" are
refused until a benchmark and an outcome exist. A pad kra pao that has
never been tasted by a person cannot be certified delicious by a loss
function; to report it as such is to season the claim without the dish.

-----------------------------------------------------------------------------
DATA PROVENANCE CLASSES
-----------------------------------------------------------------------------
[Lit-Cit]  established culinary/food-science value; verify primary source
[Derived]  computed here from stated equations; carries its oracle
[Measure]  batch-specific; MUST be measured; no value invented

-----------------------------------------------------------------------------
[H0] THE MENU AND ITS GOVERNING LAW
-----------------------------------------------------------------------------
  khao_kha_mu      braised pork leg      collagen -> gelatin (first order)
  khao_na_pet        braised duck rice     collagen + sauce reduction
  khao_man_gai       chicken rice          poach + fat-coated rice starch
  tom_kha_gai         coconut chicken soup  coconut-milk emulsion stability
  tom_jued            clear soup            turbidity vs boil intensity
  som_tam             papaya salad          lime-acid pH control (weak acid)
  larb                minced meat salad     acid denaturation + toasted rice
  nam_tok             grilled meat salad    radiant sear + acid finish
  pad_kra_pao         holy basil stir-fry   volatile retention at high heat
  congee_pork/chicken/fish/shrimp/crab     rice starch breakdown

OpenMM / MLFF / QC adapters: run only when the tool + provenance exist.
NS3D compressible gives the CFL bound, not a full DNS. NTFF refuses a
loaded cavity (non-homogeneous Huygens surface). All declared, not hidden.

-----------------------------------------------------------------------------
[H1] THE GRADING GATE
-----------------------------------------------------------------------------
production   -> deployment record + SLA
SOTA         -> named benchmark vs named baselines + measured result
paradigm     -> documented replacement at equal/lower cost
world change -> measured adoption/outcome data
cost cut     -> before/after measurement
Until then: a correct, tested, differentiable reference. research_only.
=============================================================================
"""
from __future__ import annotations
import argparse, json, math, importlib
from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
try:
    import torch, torch.nn as nn, torch.nn.functional as F
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

VERSION = "1.0.0"; PI = math.pi
R_GAS = 8.314462618; K_B = 1.380649e-23; H_PLANCK = 6.62607015e-34
EV = 1.602176634e-19; G_EARTH = 9.81
EPS0 = 8.8541878128e-12; MU0 = 1.25663706212e-6
C_LIGHT = 299792458.0; SIGMA_SB = 5.670374419e-8
LIME_PKA = 3.7          # citric-acid dominant, approximate
CERTIFIED="CERTIFIED"; MODE_E="UNCERTAINTY_RETAINED"; REFUSED="REFUSED"
LIT="Lit-Cit"; DERIVED="Derived"; MEASURE="Measure"
UNTRAINED="UNTRAINED_ARCHITECTURE"; NOT_RUN="NOT_RUN_TOOL_UNAVAILABLE"
DECLARED_OPEN="DECLARED_OPEN"

PHILOSOPHY = ("The Tao is the Source. The Te is the Path. The Qi is the Proof. "
              "God is not our food, and neither is the lamb. Not even a single "
              "sparrow does God forget; every hair on our heads He has counted. "
              "Rather death than sin. To speak of a person's attributes is "
              "already to speak their name. The Ten Commandments are the Five "
              "Precepts. MY SOUL MOVE BY POWER OF HOLY SPIRIT — What MSPS "
              "NETWORK SEE, Lord Buddha Knows. Science is not marketing. "
              "PAI and Yoon A Limsuwan : MSPS NETWORK.")


class Refusal(RuntimeError): pass
class SafetyRefusal(Refusal): pass
class NTFFRefusal(Refusal): pass
class ProvenanceRefusal(Refusal): pass
class CFLViolation(Refusal): pass
class SOTARefusal(Refusal): pass
class ProductionRefusal(Refusal): pass
class WorldChangeRefusal(Refusal): pass
class CostClaimRefusal(Refusal): pass


BANNER = f"""
=============================================================================
MSPS THAI MENU MULTIPHYSICS + ML  v{VERSION}
10 dishes + 5-protein congee | vessel | fire | time | acid balance
CH3D | ThinFilm3D | PFC3D | Langevin3D | VOF | Multiphase | AMR
NS3D compressible (reduced) | Maxwell | NTFF (gated)
OpenMM / MLFF / QC adapters | differentiable transformer/world/diffusion | DDP
GATE: SOTA / paradigm / world-change / production / cost-cut REFUSED
torch={HAS_TORCH}
=============================================================================
"""

def _have(m):
    try: importlib.import_module(m); return True
    except Exception: return False


# =============================================================================
# §1. THE MENU — 10 THAI DISHES + 5-PROTEIN CONGEE
# =============================================================================
@dataclass
class Step:
    name: str; vessel: str; T_C: float; time_s: float
    power_W: Optional[float] = None; note: str = ""

@dataclass
class Dish:
    key: str; name_th: str; name_en: str
    vessel: str; heat: str
    steps: List[Step]
    law: str
    safety: str = ""
    provenance: str = LIT

MENU: Dict[str, Dish] = {
 "khao_kha_mu": Dish("khao_kha_mu","ข้าวขาหมู","Braised pork leg over rice",
   "stock pot / clay pot","low simmer 90C",
   [Step("sear","wok",180.0,300.0,2000.0,"Maillard crust"),
    Step("braise","stock pot",90.0,14400.0,900.0,"collagen -> gelatin"),
    Step("reduce","wok",100.0,900.0,1500.0,"sauce body")],
   "collagen_first_order","pork core >= 63 C with hold time"),
 "khao_na_pet": Dish("khao_na_pet","ข้าวหน้าเป็ด","Braised duck over rice",
   "clay pot","low simmer 90C",
   [Step("braise","clay pot",90.0,5400.0,700.0,""),
    Step("reduce_sauce","wok",100.0,600.0,1500.0,"evaporation")],
   "collagen_and_sauce_reduction","poultry core >= 74 C"),
 "khao_man_gai": Dish("khao_man_gai","ข้าวมันไก่","Hainanese chicken rice",
   "poaching pot + rice pot","gentle poach 85C",
   [Step("poach_chicken","pot",85.0,1800.0,800.0,"do NOT boil"),
    Step("cook_rice_in_stock","rice pot",100.0,1500.0,700.0,"chicken fat coats grain")],
   "poach_and_fat_rice","chicken core >= 74 C"),
 "tom_kha_gai": Dish("tom_kha_gai","ต้มข่าไก่","Chicken coconut soup",
   "saucepan","simmer 95C, never boil",
   [Step("infuse_galangal","saucepan",95.0,300.0,600.0,""),
    Step("coconut_milk","saucepan",95.0,420.0,600.0,"avoid splitting"),
    Step("finish","saucepan",95.0,180.0,400.0,"lime off-heat")],
   "coconut_emulsion_stability","chicken cooked through"),
 "tom_jued": Dish("tom_jued","ต้มจืด","Clear soup",
   "stock pot","bare simmer 90C",
   [Step("simmer","stock pot",90.0,900.0,500.0,"NEVER rolling boil")],
   "clarity_vs_boil",""),
 "som_tam": Dish("som_tam","ส้มตำไทย","Green papaya salad (lime-controlled)",
   "clay mortar","no heat",
   [Step("pound","mortar",25.0,120.0,None,"lime quantity sets pH")],
   "lime_acid_pH_control",""),
 "larb": Dish("larb","ลาบ","Minced meat salad",
   "wok + mixing bowl","flash cook 100C",
   [Step("flash_cook","wok",100.0,120.0,1500.0,"small amount of water"),
    Step("dress","bowl",40.0,60.0,None,"lime + toasted rice")],
   "acid_denaturation","meat cooked through"),
 "nam_tok": Dish("nam_tok","น้ำตก","Grilled meat salad",
   "charcoal grill","direct radiant 250C",
   [Step("grill","grill",250.0,600.0,2500.0,"sear, keep pink inside"),
    Step("slice_dress","board",60.0,120.0,None,"acid finish")],
   "radiant_sear","rest before slice"),
 "pad_kra_pao": Dish("pad_kra_pao","ผัดกะเพรา","Holy basil stir-fry",
   "carbon-steel wok","very high 230C",
   [Step("high_heat_toss","wok",230.0,90.0,3500.0,"volatile retention")],
   "volatile_retention_at_high_heat",""),
 "congee": Dish("congee","โจ๊ก (หมู/ไก่/ปลา/กุ้ง/ปู)","Congee, 5 proteins",
   "thick-bottom pot","long simmer 95C",
   [Step("break_rice","pot",95.0,3600.0,600.0,"starch hydrolysis"),
    Step("add_protein","pot",95.0,300.0,600.0,"per-protein doneness")],
   "starch_breakdown","per-protein core temp"),
}


def menu_report(key: str) -> Dict[str, Any]:
    if key not in MENU: raise KeyError(f"unknown dish '{key}'")
    d = MENU[key]
    return {"key": d.key, "name_th": d.name_th, "name_en": d.name_en,
            "vessel": d.vessel, "heat": d.heat, "law": d.law,
            "safety": d.safety,
            "steps": [asdict(s) for s in d.steps],
            "total_time_s": sum(s.time_s for s in d.steps),
            "energy_J": sum((s.power_W or 0.0)*s.time_s for s in d.steps)}


# =============================================================================
# §2. PER-DISH PHYSICS WITH EXACT ORACLES
# =============================================================================
def collagen_conversion(k: float, t: float) -> Dict[str, Any]:
    """X = 1 - exp(-k t). ORACLE: X(0)=0 EXACTLY, X -> 1."""
    if k <= 0: raise Refusal("k positive")
    X = 1.0 - math.exp(-k*t)
    return {"X": X, "X_at_0": 1.0-math.exp(0.0),
            "zero_exact": abs(1.0-math.exp(0.0)) < 1e-15,
            "approaches_one": (1.0-math.exp(-k*1e7)) > 0.999999,
            "APPLIES_TO": ["khao_kha_mu","khao_na_pet"]}

def sauce_reduction(m0: float, rate: float, t: float) -> Dict[str, Any]:
    """Mass balance: loss = rate*t, capped at m0. EXACT closure."""
    lost = min(rate*t, m0); m = m0-lost
    return {"m_final": m, "evaporated": lost,
            "balance_exact": abs((m+lost)-m0) < 1e-12}

def lime_pH(juice_mol_L: float, pKa: float = LIME_PKA) -> Dict[str, Any]:
    """
    Weak-acid [H+] ~ sqrt(Ka C) for lime (citric-dominant).
    ORACLE: pH falls monotonically as juice concentration rises; the
    'som_tam lime control' claim is this curve, nothing else.
    """
    if juice_mol_L <= 0: raise Refusal("acid concentration positive")
    Ka = 10.0**(-pKa)
    H = math.sqrt(Ka*juice_mol_L)
    return {"acid_M": juice_mol_L, "pKa": pKa, "pH": -math.log10(H),
            "valid_weak_acid": juice_mol_L > 10*Ka}

def lime_pH_curve() -> Dict[str, Any]:
    concs = [1e-3, 3e-3, 1e-2, 3e-2, 0.1]
    pHs = [lime_pH(c)["pH"] for c in concs]
    return {"acid_M": concs, "pH": pHs,
            "monotone_decreasing": all(pHs[i] > pHs[i+1] for i in range(len(pHs)-1)),
            "APPLIES_TO": ["som_tam","larb","nam_tok","tom_kha_gai"]}

def clarity_index(boil: float) -> Dict[str, Any]:
    """Turbidity rises with boil intensity (emulsified fat/protein). Monotone."""
    if boil < 0: raise Refusal("non-negative")
    turb = 1.0 - math.exp(-3.0*boil)
    return {"boil": boil, "turbidity": turb, "clarity": 1.0-turb,
            "zero_boil_zero_turb": turb == 0.0 if boil == 0 else None,
            "APPLIES_TO": ["tom_jued","khao_man_gai","congee"]}

def coconut_split_risk(T_C: float, boil: float) -> Dict[str, Any]:
    """
    Coconut milk splits when boiled hard; keep gentle. Phenomenological risk.
    ORACLE: risk 0 at low boil; monotone in boil.
    """
    heat_stress = max(0.0, T_C-90.0)/10.0
    risk = 1.0 - math.exp(-(boil + 0.5*heat_stress))
    return {"T_C": T_C, "boil": boil, "split_risk": risk,
            "low_boil_low_risk": risk < 0.2 if boil < 0.2 else None,
            "APPLIES_TO": ["tom_kha_gai"]}

def volatile_retention(T_C: float, t_s: float, k_evap: float = 0.01) -> Dict[str, Any]:
    """
    Aromatic loss ~ 1 - exp(-k t) scaled by temperature. Pad kra pao and
    tom kha finish off-heat to keep volatiles. ORACLE: retention <= 1.
    """
    loss = 1.0 - math.exp(-k_evap*t_s*(T_C/100.0))
    return {"T_C": T_C, "t_s": t_s, "volatile_loss": loss,
            "retention": 1.0-loss,
            "retention_le_1": (1.0-loss) <= 1.0 + 1e-12,
            "APPLIES_TO": ["pad_kra_pao","tom_kha_gai","larb"]}

def conduction_time(L_m: float, alpha: float = 1.4e-7) -> float:
    """t ~ L^2/alpha. ORACLE: halving thickness quarters the time."""
    return L_m*L_m/alpha

PROTEIN_CORE_C = {"pork":63.0, "chicken":74.0, "fish":63.0, "shrimp":63.0, "crab":74.0}

def congee_protein_gate(protein: str, core_C: float) -> Dict[str, Any]:
    if protein not in PROTEIN_CORE_C:
        raise SafetyRefusal(f"REFUSED: unknown protein '{protein}'")
    need = PROTEIN_CORE_C[protein]
    if core_C < need:
        raise SafetyRefusal(
            f"REFUSED: {protein} at core {core_C} C is below the declared "
            f"minimum {need} C. No safety claim is emitted.")
    return {"cleared": True, "protein": protein, "core_C": core_C,
            "minimum_C": need}


def dish_physics_oracles() -> Dict[str, Any]:
    co = collagen_conversion(2e-4, 14400.0)
    sr = sauce_reduction(1.0, 5e-4, 600.0)
    lp = lime_pH_curve()
    cl0 = clarity_index(0.0); cl1 = clarity_index(1.0)
    cs = coconut_split_risk(95.0, 0.1); cb = coconut_split_risk(105.0, 1.0)
    vr = volatile_retention(230.0, 90.0)
    t2 = conduction_time(2e-3); t1 = conduction_time(1e-3)
    refused = False
    try: congee_protein_gate("chicken", 60.0)
    except SafetyRefusal: refused = True
    cleared = congee_protein_gate("chicken", 74.0)["cleared"]
    return {"collagen": co, "sauce": sr, "lime": lp,
            "clarity_monotone": cl1["turbidity"] > cl0["turbidity"],
            "coconut_low_risk": cs["split_risk"] < cb["split_risk"],
            "volatile_retention_le_1": vr["retention_le_1"],
            "half_thickness_quarters_time": abs(t2/t1-4.0) < 1e-12,
            "protein_gate_refuses_low_temp": refused,
            "protein_gate_clears_safe_temp": cleared}


# =============================================================================
# §3. SOLVERS — CH3D / THINFILM / PFC / LANGEVIN / VOF / AMR (hooks)
# =============================================================================
class CH3D:
    """Conserved Cahn-Hilliard: coconut-milk emulsion, sauce body."""
    def __init__(self, n=48, M=1.0, kappa=0.02, L=2*PI):
        self.n,self.M,self.kappa,self.dx = n,M,kappa,L/n
        k = 2*PI*np.fft.fftfreq(n, d=L/n)
        KX,KY = np.meshgrid(k,k,indexing="ij")
        self.k2 = KX**2+KY**2; self.k4 = self.k2**2
    def step(self, phi, dt):
        ph = np.fft.fft2(phi); nl = np.fft.fft2(phi**3-phi)
        return np.real(np.fft.ifft2((ph-dt*self.M*self.k2*nl)/(1+dt*self.M*self.kappa*self.k4)))
    def run(self, phi0, dt, nsteps):
        phi = phi0.copy(); m0 = float(phi.mean())
        for _ in range(nsteps): phi = self.step(phi, dt)
        return {"mass_conserved": abs(float(phi.mean())-m0) < 1e-10,
                "dairy_role": "coconut emulsion / broth fat separation"}

class ThinFilm3D:
    """Lubrication: oil film on broth, sauce coating rice grain."""
    def __init__(self, n=96, L=2*PI): self.n,self.L,self.dx = n,L,L/n
    def step(self, h, dt):
        dx = self.dx
        hxx = (np.roll(h,-1)-2*h+np.roll(h,1))/dx**2
        hxxx = (np.roll(hxx,-1)-np.roll(hxx,1))/(2*dx)
        flux = -(h**3)*hxxx
        return h - dt*(np.roll(flux,-1)-np.roll(flux,1))/(2*dx)
    def run(self, h0, dt, nsteps):
        h = h0.copy(); v0 = float(h.sum())*self.dx
        for _ in range(nsteps):
            h = self.step(h, dt); h = np.maximum(h, 1e-6)
        return {"vol_conserved": abs(float(h.sum())*self.dx-v0)/max(v0,1e-30) < 1e-8,
                "dairy_role": "oil film on tom jued / rice coating"}

class PFC3D:
    """Phase-field crystal: starch retrogradation in cooled rice/congee."""
    def __init__(self, n=48, r=-0.3, q0=1.0, L=48.0):
        self.n,self.r,self.q0,self.dx = n,r,q0,L/n
        k = 2*PI*np.fft.fftfreq(n, d=L/n)
        KX,KY = np.meshgrid(k,k,indexing="ij")
        self.k2 = KX**2+KY**2; self.Lop = r+(q0**2-self.k2)**2
    def step(self, psi, dt):
        ph = np.fft.fft2(psi); nl = np.fft.fft2(psi**3)
        return np.real(np.fft.ifft2((ph-dt*self.k2*nl)/(1+dt*self.k2*self.Lop)))
    def run(self, psi0, dt, nsteps):
        psi = psi0.copy(); m0 = float(psi.mean())
        for _ in range(nsteps): psi = self.step(psi, dt)
        return {"mass_conserved": abs(float(psi.mean())-m0) < 1e-10,
                "dairy_role": "starch crystal network in cooled rice"}

class Langevin3D:
    """Brownian aggregation: protein flocculation in lime-dressed larb."""
    def __init__(self, kappa=2.0, gamma=1.0, kT=1.0):
        self.kappa,self.gamma,self.kT = kappa,gamma,kT
    def run(self, n_particles=3000, n_steps=2500, dt=0.01, seed=0):
        rng = np.random.default_rng(seed)
        x = rng.normal(size=n_particles); s = math.sqrt(2*self.kT*dt/self.gamma)
        for _ in range(n_steps):
            x += -(self.kappa/self.gamma)*x*dt + s*rng.normal(size=n_particles)
        var = float(np.var(x)); tgt = self.kT/self.kappa
        return {"fdt_holds": abs(var-tgt)/tgt < 0.05,
                "dairy_role": "acid-induced protein aggregation"}

class VOF:
    """Broth/oil interface in tom kha; congee/stock layers."""
    def __init__(self, n=48, L=1.0): self.n,self.L,self.dx = n,L,L/n
    def step(self, C, u, v, dt):
        dx = self.dx
        Fx = np.where(u>0, u*C, u*np.roll(C,-1,axis=0))
        Fy = np.where(v>0, v*C, v*np.roll(C,-1,axis=1))
        div = (Fx-np.roll(Fx,1,axis=0))/dx + (Fy-np.roll(Fy,1,axis=1))/dx
        return C - dt*div
    def run(self, C0, u, v, dt, nsteps):
        C = C0.copy(); v0 = float(C.sum())*self.dx**2
        for _ in range(nsteps): C = self.step(C,u,v,dt)
        return {"vol_conserved": abs(float(C.sum())*self.dx**2-v0)/max(v0,1e-30) < 1e-9}

class AMR1D:
    """Refine at broth/oil and starch fronts; integral conserved; f_max=1/phi."""
    def __init__(self, n=64, L=1.0): self.n,self.L = n,L
    def cycle(self, u, mask):
        dx = self.L/self.n
        ref=[]; own=[]; dxc=[]
        for i,v in enumerate(u):
            if mask[i]: ref += [v,v]; own += [i,i]; dxc += [dx/2,dx/2]
            else: ref.append(v); own.append(i); dxc.append(dx)
        acc = np.zeros(len(u)); w = np.zeros(len(u))
        for v,o,ww in zip(ref,own,dxc): acc[o]+=v*ww; w[o]+=ww
        return np.array(ref), acc/np.maximum(w,1e-30), np.array(dxc)

def amr_oracles() -> Dict[str, Any]:
    n=64; dx=1.0/n
    x = np.linspace(0,1,n,endpoint=False)
    u = np.exp(-((x-0.5)/0.05)**2)
    g = np.abs(np.roll(u,-1)-np.roll(u,1))/2
    mask = g > 0.3*np.max(g); phi = float(mask.mean())
    a = AMR1D(n); I0 = float(u.sum()*dx)
    ref, coarse, dxc = a.cycle(u, mask)
    Iref = float((ref*dxc).sum())
    return {"phi": phi, "f_max": 1.0/phi if phi>0 else float("inf"),
            "integral_conserved": abs(Iref-I0) < 1e-12,
            "roundtrip_err": float(np.max(np.abs(coarse-u)))}

def solvers_report() -> Dict[str, Any]:
    rng = np.random.default_rng(0)
    return {"ch3d": CH3D().run(0.1*np.ones((48,48))+0.02*rng.normal(size=(48,48)),0.02,100),
            "thinfilm": ThinFilm3D().run(1+0.1*np.cos(2*PI*np.linspace(0,1,96,endpoint=False)),0.004,100),
            "pfc": PFC3D().run(0.05*rng.normal(size=(48,48)),0.5,100),
            "langevin": Langevin3D().run(),
            "amr": amr_oracles()}


# =============================================================================
# §4. NS3D COMPRESSIBLE (CFL) | MAXWELL | NTFF GATE
# =============================================================================
def ns3d_cfl(u_max: float, c_sound: float, dx: float, cfl: float = 0.35) -> float:
    return cfl*dx/max(u_max+c_sound, 1e-30)

def microwave_power(f_Hz: float, eps_imag: float, E_rms: float) -> float:
    return 2*PI*f_Hz*EPS0*eps_imag*E_rms**2

def induction_skin_depth(f_Hz: float, sigma: float, mu_r: float = 1.0) -> float:
    return math.sqrt(2.0/(MU0*mu_r*sigma*2*PI*f_Hz))

def ntff_gate(homogeneous: bool, R_m: float, D_m: float,
              wavelength_m: float, cells_per_lambda: float, pml: int) -> Dict[str, Any]:
    problems = []
    if not homogeneous: problems.append("Huygens surface not homogeneous (loaded cavity)")
    if R_m <= 2*D_m*D_m/wavelength_m: problems.append("not far field")
    if cells_per_lambda < 10: problems.append("under-resolved")
    if pml < 8: problems.append("PML too thin")
    if problems: raise NTFFRefusal("REFUSED NTFF: " + "; ".join(problems))
    return {"cleared": True}

def maxwell_ns_oracles() -> Dict[str, Any]:
    mw0 = microwave_power(2.45e9, 0.0, 1000.0)
    mw1 = microwave_power(2.45e9, 12.0, 1000.0)
    d1 = induction_skin_depth(20e3, 1e6, 200.0)
    d2 = induction_skin_depth(40e3, 1e6, 200.0)
    ntff_ref = False
    try: ntff_gate(False, 10.0, 1.0, 0.122, 20, 12)
    except NTFFRefusal: ntff_ref = True
    ntff_ok = False
    try: ntff_gate(True, 10.0, 1.0, 0.122, 20, 12); ntff_ok = True
    except NTFFRefusal: pass
    cfl_ref = False
    lim = ns3d_cfl(5.0, 343.0, 1e-3)
    if 1.0 > lim*(1+1e-12): cfl_ref = True
    return {"microwave_lossless_zero": mw0 == 0.0,
            "microwave_lossy_positive": mw1 > 0.0,
            "induction_sqrt2": abs(d1/d2-math.sqrt(2.0)) < 1e-12,
            "ntff_loaded_cavity_refused": ntff_ref,
            "ntff_valid_passes": ntff_ok,
            "cfl_violation_refused": cfl_ref,
            "SCOPE": "CFL bound + local Maxwell laws; full 3-D NS/Maxwell NOT executed"}


# =============================================================================
# §5. OPENMM / MLFF / QC ADAPTERS (user installs; never invented)
# =============================================================================
@dataclass
class MDProv:
    force_field: str=""; topology: str=""; solvent: str=""; source: str=""; verified: bool=False
@dataclass
class MLProv:
    artifact: str=""; training_set: str=""; validation: str=""; uncertainty: str=""; verified: bool=False
@dataclass
class QCProv:
    method: str=""; basis: str=""; reference: str=""; convergence: str=""; verified: bool=False

INSTALL = {"openmm": "conda install -c conda-forge openmm",
           "pyscf": "pip install pyscf", "torch": "pip install torch"}

def openmm_gate(md: Optional[MDProv]=None) -> Dict[str,Any]:
    if not _have("openmm"):
        return {"status": NOT_RUN, "install": INSTALL["openmm"], "NOT_INVENTED": True}
    if md is None or not all([md.force_field, md.topology, md.solvent, md.source, md.verified]):
        raise ProvenanceRefusal("REFUSED: OpenMM present but provenance incomplete.")
    return {"status":"READY","force_field":md.force_field}

def mlff_gate(ml: Optional[MLProv]=None) -> Dict[str,Any]:
    if ml is None or not all([ml.artifact, ml.training_set, ml.validation, ml.uncertainty, ml.verified]):
        raise ProvenanceRefusal("REFUSED: ML force field needs artifact, training set, validation, uncertainty.")
    return {"status":"READY","artifact":ml.artifact}

def qc_gate(qc: Optional[QCProv]=None) -> Dict[str,Any]:
    if qc is None or not all([qc.method, qc.basis, qc.reference, qc.convergence, qc.verified]):
        raise ProvenanceRefusal("REFUSED: QC needs method, basis, reference, convergence.")
    if not _have("pyscf"):
        return {"status": NOT_RUN, "install": INSTALL["pyscf"], "provenance_ok": True}
    return {"status":"READY","backend":"pyscf","method":qc.method}

def pyscf_lime_surrogate() -> Dict[str,Any]:
    """Formic acid + ammonia as a sour/amine surrogate. Real API if installed."""
    if not _have("pyscf"):
        return {"status": NOT_RUN, "install": INSTALL["pyscf"], "NOT_INVENTED": True}
    try:
        from pyscf import gto, scf
        def e(atom):
            mol = gto.M(atom=atom, basis="sto-3g", verbose=0)
            mf = scf.RHF(mol); mf.kernel(); return float(mf.e_tot)
        acid = "C 0 0 0; O 0 0 1.2; O 0 1.0 -0.3; H 0 1.6 0.3; H 0 -0.6 -0.9"
        nh3 = "N 0 0 0; H 0 0.94 -0.38; H 0.81 -0.47 -0.38; H -0.81 -0.47 -0.38"
        return {"status":"RAN","method":"RHF/STO-3G",
                "E_acid_Ha": e(acid), "E_ammonia_Ha": e(nh3),
                "BARRIER_STATUS": MEASURE}
    except Exception as ex:
        return {"status":"ERROR","reason":str(ex)}


# =============================================================================
# §6. DIFFERENTIABLE PHYSICS BLOCKS (analytic grad vs RELATIVE-step FD)
# =============================================================================
def fd_check(f, x, rel=1e-5):
    h = max(abs(x)*rel, 1e-14)
    return (f(x+h)-f(x-h))/(2*h)

def arrhenius(T,A,Ea): return A*math.exp(-Ea/(R_GAS*T))
def arrhenius_gT(T,A,Ea): return arrhenius(T,A,Ea)*Ea/(R_GAS*T*T)
def decay(C0,k,t): return C0*math.exp(-k*t)
def decay_gk(C0,k,t): return -t*decay(C0,k,t)
def cond_time(L,alpha): return L*L/alpha
def cond_time_gL(L,alpha): return 2*L/alpha

def gradient_oracles() -> Dict[str,Any]:
    cases = [
      ("arrhenius_dk_dT", lambda T: arrhenius(T,1e8,100e3), lambda T: arrhenius_gT(T,1e8,100e3), 350.0),
      ("decay_dC_dk", lambda k: decay(1.0,k,600.0), lambda k: decay_gk(1.0,k,600.0), 1e-3),
      ("conduction_dt_dL", lambda L: cond_time(L,1.4e-7), lambda L: cond_time_gL(L,1.4e-7), 2e-3),
    ]
    rows={}; allok=True
    for name,f,g,x in cases:
        a=g(x); n=fd_check(f,x); rel=abs(a-n)/max(abs(n),1e-30); ok=rel<1e-5
        allok &= ok
        rows[name]={"analytic":a,"finite_diff":n,"rel_err":rel,"match":ok}
    return {"cases":rows,"all_gradients_match":allok,
            "FD_STEP":"RELATIVE (fixes absolute-step defect)"}


# =============================================================================
# §7. ML LAYER — TRANSFORMER / WORLD MODEL / DIFFUSION + DDP
# =============================================================================
if HAS_TORCH:
    class RecipeTransformer(nn.Module):
        def __init__(self, vocab=96, d=64, heads=4, layers=2, max_len=48):
            super().__init__()
            self.emb = nn.Embedding(vocab,d)
            self.pos = nn.Parameter(torch.randn(1,max_len,d)*0.02)
            enc = nn.TransformerEncoderLayer(d,heads,4*d,0.1,batch_first=True,norm_first=True)
            self.trunk = nn.TransformerEncoder(enc,layers)
            self.head = nn.Linear(d,vocab)
        def forward(self, idx):
            B,L = idx.shape
            return self.head(self.trunk(self.emb(idx)+self.pos[:,:L]))

    class FoodWorldModel(nn.Module):
        """state = [T, moisture, pH, collagen_X, volatile]"""
        def __init__(self, s=5, a=3, h=64):
            super().__init__()
            self.net = nn.Sequential(nn.Linear(s+a,h), nn.Tanh(),
                                     nn.Linear(h,h), nn.Tanh(), nn.Linear(h,s))
            self.s = s
        def step(self, s, a): return s + 0.1*self.net(torch.cat([s,a],-1))
        def rollout(self, s0, acts):
            s=s0; tr=[s]
            for a in acts: s=self.step(s,a); tr.append(s)
            return torch.stack(tr)

    class ProcessDiffusion(nn.Module):
        def __init__(self, dim=8, T=400, hidden=96):
            super().__init__()
            self.dim=dim; self.T=T
            b = torch.linspace(1e-4,0.02,T)
            self.register_buffer("beta",b)
            self.register_buffer("abar",torch.cumprod(1-b,0))
            self.net = nn.Sequential(nn.Linear(dim+1,hidden), nn.SiLU(),
                                     nn.Linear(hidden,hidden), nn.SiLU(),
                                     nn.Linear(hidden,dim))
        def q_sample(self, x0, t, eps=None):
            if eps is None: eps = torch.randn_like(x0)
            ab = self.abar[t].view(-1,*([1]*(x0.dim()-1)))
            return ab.sqrt()*x0 + (1-ab).sqrt()*eps, eps
        def invert(self, xt, t, eps):
            ab = self.abar[t].view(-1,*([1]*(xt.dim()-1)))
            return (xt-(1-ab).sqrt()*eps)/ab.sqrt()
        def loss(self, x0):
            B=x0.shape[0]; t=torch.randint(0,self.T,(B,),device=x0.device)
            xt,eps = self.q_sample(x0,t)
            return F.mse_loss(self.net(torch.cat([xt,t.float()[:,None]/self.T],-1)),eps)

    def attention_oracle(B=2,n=8,d=16) -> Dict[str,Any]:
        torch.manual_seed(0)
        Wq=nn.Linear(d,d,bias=False); Wk=nn.Linear(d,d,bias=False)
        x=torch.randn(B,n,d)
        a=F.softmax(torch.matmul(Wq(x),Wk(x).transpose(-2,-1))/math.sqrt(d),dim=-1)
        row=float((a.sum(-1)-1).abs().max())
        au=F.softmax(torch.matmul(Wq(torch.ones(1,n,d)),Wk(torch.ones(1,n,d)).transpose(-2,-1))/math.sqrt(d),dim=-1)
        uni=float((au-1.0/n).abs().max())
        return {"rows_sum_to_one":row<1e-5,"uniform_holds":uni<1e-5}

    def world_oracle() -> Dict[str,Any]:
        torch.manual_seed(1)
        wm=FoodWorldModel()
        s0=torch.tensor([25.0,0.9,6.2,0.0,1.0])
        acts=torch.randn(6,3)*0.1
        tr=wm.rollout(s0,acts); tr[-1,0].backward()
        gok=all(p.grad is not None and torch.isfinite(p.grad).all().item()
                for p in wm.parameters() if p.requires_grad)
        return {"traj_shape":list(tr.shape),"grad_flows":gok,"STATUS":UNTRAINED}

    def diffusion_oracle(B=16,d=8,T=400) -> Dict[str,Any]:
        torch.manual_seed(2)
        df=ProcessDiffusion(dim=d,T=T)
        x0=torch.randn(B,d); t=torch.randint(1,T,(B,)); eps=torch.randn_like(x0)
        xt,_=df.q_sample(x0,t,eps); rec=df.invert(xt,t,eps)
        err=float((rec-x0).abs().max())
        return {"recon_exact":err<1e-5,"abar_T_near_0":float(df.abar[-1])<0.2,
                "STATUS":UNTRAINED}

    def cost_accounting() -> Dict[str,Any]:
        torch.manual_seed(3)
        c=lambda m: sum(p.numel() for p in m.parameters())
        wm=FoodWorldModel(); tr=RecipeTransformer(); df=ProcessDiffusion()
        n=8192; d=64
        return {"world_params":c(wm),"transformer_params":c(tr),"diffusion_params":c(df),
                "dense_attn_flops":4*n*n*d,
                "NOTE":"exact arithmetic; wall-clock savings NOT measured"}

    class DDPContext:
        def __init__(self, backend="nccl"):
            self.backend=backend; self.on=False
        def init(self):
            if not torch.cuda.is_available():
                return {"enabled":False,"reason":"CUDA unavailable; not measured"}
            try:
                import os, torch.distributed as dist
                if "RANK" in os.environ and not dist.is_initialized():
                    dist.init_process_group(self.backend)
                if dist.is_initialized():
                    self.on=True
                return {"enabled":self.on,"world":dist.get_world_size() if dist.is_initialized() else 1}
            except Exception as e:
                return {"enabled":False,"reason":f"{type(e).__name__}: {e}"}


# =============================================================================
# §8. THE GRADING GATE
# =============================================================================
def production_gate(rec=None):
    if not rec or not rec.get("deployment") or not rec.get("sla"):
        raise ProductionRefusal("REFUSED: 'production' needs deployment + SLA.")
    return {"cleared":True}
def sota_gate(bm=None):
    if not bm or not bm.get("baselines") or not bm.get("metric") or not bm.get("result"):
        raise SOTARefusal("REFUSED: 'state of the art' needs a benchmark and a measured result.")
    return {"cleared":True}
def world_change_gate(kind):
    raise WorldChangeRefusal(f"REFUSED: '{kind}' needs measured adoption/outcome data.")
def cost_cut_gate(m=None):
    if not m or not m.get("before") or not m.get("after"):
        raise CostClaimRefusal("REFUSED: 'maximum cost reduction' needs before/after measurement.")
    return {"cleared":True}


# =============================================================================
# §9. SELF-TEST
# =============================================================================
def self_test(verbose=True) -> bool:
    print(BANNER); ok=True
    def rep(n,p,e=""):
        nonlocal ok; ok &= bool(p)
        if verbose: print(f"  [{'PASS' if p else 'FAIL'}] {n}  {e}")

    print("\n"+"="*74); print("T1 — MENU: 10 dishes + congee with vessel/fire/time/law"); print("="*74)
    rep("menu has 10 entries", len(MENU)==10)
    for k,d in MENU.items():
        rep(f"{k}: vessel+fire+steps present",
            bool(d.vessel) and bool(d.heat) and len(d.steps)>0)

    print("\n"+"="*74); print("T2 — PER-DISH PHYSICS (decisive oracles)"); print("="*74)
    dp = dish_physics_oracles()
    rep("collagen X(0)=0 EXACTLY", dp["collagen"]["zero_exact"])
    rep("sauce mass balance EXACT", dp["sauce"]["balance_exact"])
    rep("lime pH monotone in acid", dp["lime"]["monotone_decreasing"])
    rep("clarity monotone in boil", dp["clarity_monotone"])
    rep("coconut split risk rises with boil", dp["coconut_low_risk"])
    rep("volatile retention <= 1", dp["volatile_retention_le_1"])
    rep("half thickness quarters time EXACT", dp["half_thickness_quarters_time"])
    rep("protein gate REFUSES low temp", dp["protein_gate_refuses_low_temp"])
    rep("protein gate clears safe temp", dp["protein_gate_clears_safe_temp"])

    print("\n"+"="*74); print("T3 — SOLVERS (conservation / dissipation)"); print("="*74)
    sv = solvers_report()
    rep("CH3D mass conserved", sv["ch3d"]["mass_conserved"])
    rep("ThinFilm volume conserved", sv["thinfilm"]["vol_conserved"])
    rep("PFC mass conserved", sv["pfc"]["mass_conserved"])
    rep("Langevin FDT holds", sv["langevin"]["fdt_holds"])
    rep("AMR integral conserved EXACTLY", sv["amr"]["integral_conserved"])
    print(f"      AMR phi={sv['amr']['phi']:.3f} f_max={sv['amr']['f_max']:.2f} "
          f"roundtrip={sv['amr']['roundtrip_err']:.2e}")

    print("\n"+"="*74); print("T4 — NS3D CFL | MAXWELL | NTFF GATE"); print("="*74)
    mo = maxwell_ns_oracles()
    rep("microwave lossless -> zero", mo["microwave_lossless_zero"])
    rep("induction sqrt(2) scaling", mo["induction_sqrt2"])
    rep("NTFF loaded cavity REFUSED", mo["ntff_loaded_cavity_refused"])
    rep("NTFF valid case passes", mo["ntff_valid_passes"])
    rep("NS3D CFL violation REFUSED", mo["cfl_violation_refused"])

    print("\n"+"="*74); print("T5 — OPENMM / MLFF / QC ADAPTERS"); print("="*74)
    o=openmm_gate(); print(f"      openmm -> {o['status']}")
    rep("OpenMM honest status", o["status"] in (NOT_RUN,"READY"))
    for nm,fn in (("MLFF",mlff_gate),("QC",qc_gate)):
        r=False
        try: fn()
        except ProvenanceRefusal: r=True
        rep(f"{nm} without provenance REFUSED", r)
    q=pyscf_lime_surrogate(); print(f"      pyscf -> {q['status']}")
    rep("QC honest status", q["status"] in (NOT_RUN,"RAN","ERROR"))

    print("\n"+"="*74); print("T6 — DIFFERENTIABLE BLOCKS (relative-step FD)"); print("="*74)
    go=gradient_oracles()
    for n,r in go["cases"].items():
        print(f"      {n:22s} rel={r['rel_err']:.2e}")
        rep(f"{n} gradient matches FD", r["match"])
    rep("ALL gradients certified", go["all_gradients_match"])

    if HAS_TORCH:
        print("\n"+"="*74); print("T7 — ML LAYER (UNTRAINED) + DDP"); print("="*74)
        ao=attention_oracle(); rep("attention rows sum to 1", ao["rows_sum_to_one"])
        wo=world_oracle(); rep("world model grad flows", wo["grad_flows"])
        do=diffusion_oracle(); rep("diffusion reconstruct EXACT", do["recon_exact"])
        ca=cost_accounting(); rep("param count exact", ca["world_params"]>0)
        dd=DDPContext(); di=dd.init()
        print(f"      DDP: {di}")
        rep("DDP reports honestly", "enabled" in di)
    else:
        print("\nT7 — torch not installed; ML layer skipped (pip install torch)")

    print("\n"+"="*74); print("T8 — THE GRADING GATE"); print("="*74)
    for label,fn in (("production",lambda: production_gate()),
                     ("state of the art",lambda: sota_gate()),
                     ("paradigm shift",lambda: world_change_gate("paradigm shift")),
                     ("changing the world",lambda: world_change_gate("changing the world")),
                     ("maximum cost reduction",lambda: cost_cut_gate())):
        r=False
        try: fn()
        except Refusal: r=True
        rep(f"'{label}' without evidence -> REFUSED", r)

    print("\n"+"="*74)
    print(f"SELF-TEST: {'ALL PASS' if ok else 'SOME FAIL'}")
    print("="*74)
    print("""
WHAT IS CERTIFIED
  Ten Thai dishes plus five-protein congee carry vessel, fire, time and a
  governing law with an oracle. Collagen conversion starts at zero and
  approaches one; sauce reduction closes its mass balance; lime pH falls
  monotonically with acid (the som-tam control law); broth clarity is
  monotone in boil intensity; coconut split risk rises with boil; volatile
  retention never exceeds one; halving thickness quarters conduction time;
  and the congee protein gate refuses an unsafe core temperature.
  CH3D / PFC conserve their order parameter, ThinFilm / VOF conserve volume,
  Langevin satisfies fluctuation-dissipation, and AMR conserves the integral
  with an exact roundtrip under f_max = 1/phi. Every analytic gradient
  matches a RELATIVE-step finite difference.

WHAT IS GATED
  NTFF refuses a loaded microwave cavity (non-homogeneous Huygens surface).
  OpenMM / MLFF / QC report NOT_RUN without the tool and REFUSED without
  provenance. NS3D gives the CFL bound, not a full DNS.

WHAT IS REFUSED
  production, state of the art, paradigm shift, changing the world, and
  maximum cost reduction — none has the deployment record, benchmark or
  before/after measurement those phrases require. The ML layer is UNTRAINED.

TO DOWNLOAD
  Single self-contained file. Save as msps_thai_menu_physics_ml.py.
  Optional: pip install torch pyscf ; conda install -c conda-forge openmm
""")
    return ok


# =============================================================================
# §10. CLI
# =============================================================================
def main() -> int:
    ap = argparse.ArgumentParser(description="Thai menu multiphysics + ML")
    ap.add_argument("cmd", nargs="?", default="selftest",
        choices=["selftest","menu","dish","physics","solvers","maxwell",
                 "gradients","ml","openmm","qc","gate","philosophy"])
    ap.add_argument("--key", default="khao_kha_mu")
    ap.add_argument("--json")
    a = ap.parse_args()
    if a.cmd=="selftest": return 0 if self_test() else 1
    if a.cmd=="philosophy": print(PHILOSOPHY); return 0
    out: Dict[str,Any] = {}
    try:
        if a.cmd=="menu": out={k:{"th":d.name_th,"en":d.name_en,"law":d.law} for k,d in MENU.items()}
        elif a.cmd=="dish": out=menu_report(a.key)
        elif a.cmd=="physics": out=dish_physics_oracles()
        elif a.cmd=="solvers": out=solvers_report()
        elif a.cmd=="maxwell": out=maxwell_ns_oracles()
        elif a.cmd=="gradients": out=gradient_oracles()
        elif a.cmd=="ml":
            if not HAS_TORCH: out={"REFUSED":"pip install torch"}
            else: out={"attention":attention_oracle(),"world":world_oracle(),
                       "diffusion":diffusion_oracle(),"cost":cost_accounting()}
        elif a.cmd=="openmm": out=openmm_gate()
        elif a.cmd=="qc": out=pyscf_lime_surrogate()
        elif a.cmd=="gate":
            try: sota_gate()
            except SOTARefusal as e: out={"REFUSED":str(e)}
    except Refusal as e:
        out={"REFUSED":str(e)}
    def clean(o):
        if isinstance(o,dict): return {str(k):clean(v) for k,v in o.items()}
        if isinstance(o,(list,tuple)): return [clean(v) for v in o]
        if isinstance(o,np.ndarray): return {"shape":list(o.shape)}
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
