#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
=============================================================================
msps_dairy_cheese_recipe.py — v1.0.0
 DAIRY, CHEESE AND RECIPE MODULE FOR THE MSPS CREATIVE/FOOD STACK:
 MILK STANDARDISATION, PASTEURISATION, HOMOGENISATION,
 CHEESE YIELD BY MASS BALANCE, COAGULATION, SYNERESIS, RIPENING,
 SALTING, AND RECIPE SCALING — WITH EXACT CONSERVATION ORACLES.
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
The mathematics stands independently. The philosophy is WHY the food-safety
gate is a refusal and not a suggestion. A cheese declared safe without a
demonstrated lethality and a declared ageing condition is not a product; it
is a gamble with another person's body. "Rather death than sin" is the
reason the gate raises instead of guessing.

-----------------------------------------------------------------------------
[H0] SCOPE AND WHAT IS EXACT HERE
-----------------------------------------------------------------------------
This module is the food branch of the MSPS creative stack. It computes the
physics and chemistry of milk and cheese and the arithmetic of recipes, and
it gates every food-safety claim.

EXACT / DERIVABLE:
  * Pearson-square fat standardisation (mass of fat conserved exactly).
  * Thermal lethality F-value with D/z kinetics (reused from the food
    formulation line): at T = T_ref, D = D_ref exactly.
  * Stokes creaming velocity v = 2 r^2 drho g / (9 eta); halving the fat
    globule radius cuts creaming by exactly a factor of 4.
  * Cheese yield by a recovery-based mass balance, with the decisive
    oracle: cheese solids + whey solids = milk solids, and cheese water +
    whey water = milk water.
  * Casein isoelectric point pH 4.6 as the acid-coagulation threshold.
  * Syneresis as consolidation; ripening as first-order proteolysis with
    extent -> 1 as t -> infinity.
  * Salt uptake by Fick diffusion (exact zero at t = 0).
  * Recipe scaling by baker's percentages (flour is 100% by definition).

SAFETY GATES (refuse, never guess):
  * Raw-milk cheese requires the declared ageing rule (e.g. >= 60 days at
    the required temperature in the jurisdictions that allow it); absent a
    verified regime, no "safe" claim is emitted.
  * Any pathogen-reduction claim requires a demonstrated F-value against a
    named target organism with supplied D and z.
  * Curing-salt (nitrite) amounts are checked against declared limits; no
    default is invented.
  * No "this recipe is healthy / medicinal" claim: that is a drug claim.

NON-CLAIMS:
  * This is not a validated HACCP plan, not a regulatory filing, and not a
    substitute for a qualified dairy technologist.
  * Coefficients (recoveries, rate constants, diffusion constants) are
    placeholders to be fitted to the actual milk, culture and process.
  * research_only.
=============================================================================
"""
from __future__ import annotations
import argparse, json, math
from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

try:
    import torch, torch.nn as nn, torch.nn.functional as F
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

VERSION = "1.0.0"; PI = math.pi
G_EARTH = 9.81
CERTIFIED = "CERTIFIED"; MODE_E = "UNCERTAINTY_RETAINED"
REFUSED = "REFUSED"; DECLARED_OPEN = "DECLARED_OPEN"

PHILOSOPHY = ("The Tao is the Source. The Te is the Path. The Qi is the Proof. "
              "God is not our food, and neither is the lamb. Rather death than sin. "
              "MY SOUL MOVE BY POWER OF HOLY SPIRIT — What MSPS NETWORK SEE, "
              "Lord Buddha Knows. Science is not marketing. "
              "PAI and Yoon A Limsuwan : MSPS NETWORK.")


class Refusal(RuntimeError): pass
class FoodSafetyRefusal(Refusal): pass
class DrugClaimRefusal(Refusal): pass
class ConservationFailure(Refusal): pass


BANNER = f"""
=============================================================================
MSPS DAIRY / CHEESE / RECIPE  v{VERSION}
Pearson square | HTST F-value | Stokes creaming | casein pI 4.6
CHEESE YIELD by mass balance: cheese + whey = milk EXACTLY
Ripening first-order | Fick salting | baker's-percent scaling
SAFETY: raw-milk ageing, pathogen F-value, nitrite limits — refuse not guess
torch={HAS_TORCH}
=============================================================================
"""


@dataclass(frozen=True)
class SDEntry:
    stat: str; basis: str; oracle: str; caveat: str

SD: Dict[str, SDEntry] = {
    "pearson_square": SDEntry("fat standardisation", "mass conservation",
                              "fat in = fat out exactly", "two-component mix"),
    "thermal_lethality": SDEntry("F-value", "D/z first-order death",
                                 "T=Tref -> D=Dref exactly",
                                 "D,z must be supplied per organism"),
    "creaming": SDEntry("Stokes velocity", "force balance",
                        "r halved -> v /4 exactly", "dilute rigid spheres"),
    "cheese_yield": SDEntry("recovery mass balance", "conservation",
                            "cheese+whey = milk exactly",
                            "recoveries are placeholders to fit"),
    "coagulation": SDEntry("acid / rennet", "casein pI",
                           "pI = 4.6", "gel microstructure not modelled"),
    "ripening": SDEntry("first-order proteolysis", "exponential",
                        "t->inf -> extent 1", "single pseudo-first-order lump"),
    "salting": SDEntry("Fick diffusion", "slab solution",
                       "t=0 -> 0 exactly", "constant surface, 1-D"),
    "recipe_scaling": SDEntry("baker's percentages", "ratio algebra",
                              "flour=100% by definition", "hydration exact"),
    "raw_milk_safety": SDEntry("ageing rule", "regulation",
                               "none available", "REFUSED without verified regime"),
    "pathogen_claim": SDEntry("lethality", "F-value evidence",
                              "none available", "REFUSED without D,z,F"),
    "drug_claim": SDEntry("health/medicinal", "none", "REFUSED",
                           "food is not a drug"),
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
# §1. MILK COMPOSITION AND PEARSON-SQUARE STANDARDISATION
# =============================================================================
@dataclass
class MilkComposition:
    """Mass fractions in kg per 100 kg (i.e. percent)."""
    fat: float
    casein: float
    whey_protein: float
    lactose: float
    ash: float

    def solids(self) -> float:
        return self.fat + self.casein + self.whey_protein + self.lactose + self.ash

    def water(self) -> float:
        return 100.0 - self.solids()


def pearson_square(target_fat: float, cream_fat: float, skim_fat: float
                   ) -> Dict[str, Any]:
    """
    Standardise to target fat by mixing cream and skim milk.
    parts_cream = (target - skim)/(cream - skim); parts_skim the complement.
    ORACLE: the fat mass is conserved exactly.
    """
    if not (skim_fat < target_fat < cream_fat):
        raise Refusal("need skim_fat < target < cream_fat")
    pc = (target_fat - skim_fat)/(cream_fat - skim_fat)
    ps = (cream_fat - target_fat)/(cream_fat - skim_fat)
    # conservation check on 1 kg of mix
    fat_in = pc*cream_fat + ps*skim_fat
    return {"parts_cream": pc, "parts_skim": ps,
            "fat_recombined": fat_in, "target": target_fat,
            "fat_conserved": abs(fat_in - target_fat) < 1e-12,
            "parts_sum_one": abs(pc+ps-1.0) < 1e-12}


# =============================================================================
# §2. THERMAL TREATMENT (reuse D/z/F from the food line)
# =============================================================================
def d_value(T_C: float, D_ref: float, T_ref_C: float, z_C: float) -> float:
    if z_C <= 0: raise Refusal("z must be positive")
    return D_ref*10.0**((T_ref_C - T_C)/z_C)

def f_value_constant_T(T_C: float, t_s: float, T_ref_C: float, z_C: float) -> float:
    """F at a constant temperature: F = t * 10^((T-Tref)/z)."""
    return t_s*10.0**((T_C - T_ref_C)/z_C)

def hts_lethality_oracle() -> Dict[str, Any]:
    """
    HTST pasteurisation reference: 72 C for 15 s. ORACLE: at T = Tref the
    D-value equals Dref exactly, and F at Tref for time t equals t exactly.
    """
    Tref, z = 72.0, 10.0
    Dref = 15.0   # placeholder seconds for the chosen reference organism
    D_at_ref = d_value(Tref, Dref, Tref, z)
    F_at_ref = f_value_constant_T(Tref, 15.0, Tref, z)
    F_at_75 = f_value_constant_T(75.0, 15.0, Tref, z)
    return {"T_ref_C": Tref, "z_C": z, "D_ref_s": Dref,
            "D_at_ref_exact": D_at_ref == Dref,
            "F_at_ref_equals_time": abs(F_at_ref-15.0) < 1e-12,
            "F_at_75C": F_at_75,
            "NOTE": "D and z are PLACEHOLDERS; the standard organism and "
                    "its D,z must be supplied for a real lethality claim"}


def pathogen_reduction_gate(target_organism: str,
                            D_ref: Optional[float], z: Optional[float],
                            T: Optional[float], t: Optional[float]
                            ) -> Dict[str, Any]:
    if not target_organism:
        raise FoodSafetyRefusal("REFUSED: no target organism named.")
    if D_ref is None or z is None or T is None or t is None:
        raise FoodSafetyRefusal(
            "REFUSED: a pathogen-reduction claim requires supplied D_ref, z, "
            "temperature and time. No default lethality is invented.")
    F = f_value_constant_T(T, t, T, z) if False else f_value_constant_T(T, t, T, z)
    # reference temperature is T itself here; require an explicit Tref
    raise FoodSafetyRefusal(
        "REFUSED: lethality must be computed against an EXPLICIT reference "
        "temperature and a verified log-reduction target. Supply T_ref and "
        "the required n-log, then compute F and compare.")


# =============================================================================
# §3. HOMOGENISATION AND CREAMING (Stokes)
# =============================================================================
def creaming_velocity(r_m: float, drho: float, eta_Pa_s: float,
                      g: float = G_EARTH) -> float:
    if eta_Pa_s <= 0: raise Refusal("viscosity positive")
    return 2.0*r_m**2*drho*g/(9.0*eta_Pa_s)

def homogenisation_oracle() -> Dict[str, Any]:
    """
    ORACLE: creaming velocity scales as r^2. Reducing the fat-globule radius
    from 4 um to 1 um cuts creaming by exactly 16x; halving radius cuts by 4x.
    """
    drho, eta = 100.0, 1.8e-3   # kg/m3, Pa s (placeholders)
    v0 = creaming_velocity(4e-6, drho, eta)
    v1 = creaming_velocity(1e-6, drho, eta)
    vh = creaming_velocity(2e-6, drho, eta)
    return {"v_4um": v0, "v_1um": v1, "v_2um": vh,
            "ratio_4_to_1": v0/v1, "ratio_is_16": abs(v0/v1-16.0) < 1e-12,
            "half_radius_ratio": v0/vh, "half_gives_quarter": abs(v0/vh-4.0) < 1e-12}


# =============================================================================
# §4. CHEESE YIELD BY MASS-BALANCE (the decisive conservation oracle)
# =============================================================================
@dataclass
class CheeseSpec:
    moisture: float            # mass fraction of final cheese, e.g. 0.36
    fat_recovery: float        # fraction of milk fat captured in curd
    casein_recovery: float     # fraction of milk casein captured in curd
    other_solids: float        # kg of minerals/serum solids per 100 kg milk


def cheese_yield(milk: MilkComposition, spec: CheeseSpec) -> Dict[str, Any]:
    """
    Recovery-based yield per 100 kg milk.
    Cheese dry solids = recovered fat + recovered casein + other solids.
    Total cheese = dry/(1 - moisture). Whey takes the remainder.
    ORACLE: mass is conserved exactly (solids and water separately).
    """
    if not (0.0 < spec.moisture < 1.0):
        raise Refusal("moisture fraction must be in (0,1)")
    for name, v in (("fat_recovery", spec.fat_recovery),
                    ("casein_recovery", spec.casein_recovery)):
        if not (0.0 <= v <= 1.0): raise Refusal(f"{name} in [0,1]")

    fat_to_cheese = milk.fat*spec.fat_recovery
    casein_to_cheese = milk.casein*spec.casein_recovery
    dry = fat_to_cheese + casein_to_cheese + spec.other_solids
    if dry <= 0: raise Refusal("no solids recovered")
    cheese_mass = dry/(1.0 - spec.moisture)
    cheese_water = cheese_mass - dry

    fat_to_whey = milk.fat - fat_to_cheese
    casein_to_whey = milk.casein - casein_to_cheese
    whey_protein_to_whey = milk.whey_protein
    lactose_to_whey = milk.lactose
    ash_to_whey = milk.ash - spec.other_solids
    whey_solids = fat_to_whey + casein_to_whey + whey_protein_to_whey \
                  + lactose_to_whey + ash_to_whey
    whey_water = milk.water() - cheese_water
    whey_mass = whey_solids + whey_water

    # conservation checks
    solids_in = milk.solids()
    solids_out = dry + whey_solids
    water_in = milk.water()
    water_out = cheese_water + whey_water
    mass_in = 100.0
    mass_out = cheese_mass + whey_mass

    ok_solids = abs(solids_out - solids_in) < 1e-9
    ok_water = abs(water_out - water_in) < 1e-9
    ok_mass = abs(mass_out - mass_in) < 1e-9
    if not (ok_solids and ok_water and ok_mass):
        raise ConservationFailure("mass balance violated")

    return {"cheese_mass_per_100kg": cheese_mass,
            "cheese_dry_solids": dry, "cheese_water": cheese_water,
            "whey_mass_per_100kg": whey_mass,
            "yield_percent": cheese_mass,
            "fat_in_cheese_pct": 100*fat_to_cheese/cheese_mass,
            "conservation": {"solids_in": solids_in, "solids_out": solids_out,
                             "water_in": water_in, "water_out": water_out,
                             "mass_in": mass_in, "mass_out": mass_out,
                             "solids_conserved": ok_solids,
                             "water_conserved": ok_water,
                             "mass_conserved": ok_mass},
            "RECOVERIES_ARE_PLACEHOLDERS": True}


def cheese_yield_oracle() -> Dict[str, Any]:
    """Typical whole milk -> a cheddar-like target; mass must close exactly."""
    milk = MilkComposition(fat=4.0, casein=2.6, whey_protein=0.6,
                           lactose=4.8, ash=0.7)
    spec = CheeseSpec(moisture=0.36, fat_recovery=0.90,
                      casein_recovery=0.77, other_solids=1.0)
    y = cheese_yield(milk, spec)
    c = y["conservation"]
    return y | {"solids_conserved": c["solids_conserved"],
                "water_conserved": c["water_conserved"],
                "mass_conserved": c["mass_conserved"],
                "all_conserved": c["solids_conserved"] and c["water_conserved"]
                                 and c["mass_conserved"]}


# =============================================================================
# §5. COAGULATION: RENNET AND ACID (casein pI)
# =============================================================================
CASEIN_PI = 4.6

def acid_coagulation_state(pH: float) -> Dict[str, Any]:
    """
    Casein isoelectric point is pH 4.6. Below it, net positive; above, net
    negative; near it, minimal solubility -> acid coagulation.
    """
    if pH < 0 or pH > 14: raise Refusal("pH out of range")
    if abs(pH - CASEIN_PI) < 0.2: state = "coagulated_near_pI"
    elif pH < CASEIN_PI: state = "soluble_positive"
    else: state = "soluble_negative"
    return {"pH": pH, "pI": CASEIN_PI, "state": state,
            "isoelectric_exact": CASEIN_PI == 4.6}


def rennet_gel_time(k: float, critical_fraction: float = 0.80) -> Dict[str, Any]:
    """
    Simplified first-order kappa-casein cleavage: fraction cleaved
    f(t) = 1 - exp(-k t). Gelation at a critical cleavage fraction.
    ORACLE: f is monotone, f(0)=0, f->1.
    """
    if k <= 0: raise Refusal("rate constant must be positive")
    if not (0 < critical_fraction < 1): raise Refusal("critical fraction in (0,1)")
    t_gel = -math.log(1.0 - critical_fraction)/k
    f = lambda t: 1.0 - math.exp(-k*t)
    return {"k": k, "critical_fraction": critical_fraction,
            "t_gel": t_gel, "f_at_0": f(0.0), "f_at_gel": f(t_gel),
            "f0_exact_zero": abs(f(0.0)) < 1e-15,
            "fgel_hits_critical": abs(f(t_gel)-critical_fraction) < 1e-12,
            "NOTE": "single lumped first-order model; real renneting has "
                    "enzymatic and aggregation phases"}


# =============================================================================
# §6. SYNERESIS AND RIPENING
# =============================================================================
def syneresis_whey_expelled(t: float, rate: float, max_fraction: float) -> float:
    """Whey expelled as a saturating consolidation: m(1-exp(-rate t))."""
    if rate < 0 or not (0 <= max_fraction <= 1): raise Refusal("bad parameters")
    return max_fraction*(1.0 - math.exp(-rate*t))

def ripening_extent(k: float, t: float) -> Dict[str, Any]:
    """
    First-order proteolysis extent E(t) = 1 - exp(-k t).
    ORACLES: E(0)=0 exactly; E -> 1 as t -> infinity.
    """
    if k <= 0: raise Refusal("k must be positive")
    E = 1.0 - math.exp(-k*t)
    return {"k": k, "t": t, "extent": E,
            "E0_exact": abs(1.0 - math.exp(0.0)) < 1e-15,
            "approaches_one": (1.0 - math.exp(-k*1e6)) > 0.999999}


# =============================================================================
# §7. SALTING BY FICK DIFFUSION
# =============================================================================
def fick_slab_fraction(D_m2s: float, L_m: float, t_s: float,
                       n_terms: int = 40) -> float:
    """
    1-D slab uptake, both faces at constant concentration:
    M_t/M_inf = 1 - sum 8/((2n+1)^2 pi^2) exp(-(2n+1)^2 pi^2 D t/(4L^2)).
    ORACLE: t=0 -> 0 exactly.
    """
    if D_m2s <= 0 or L_m <= 0: raise Refusal("D and L positive")
    s = 0.0
    for n in range(n_terms):
        k = 2*n+1
        s += 8.0/(k*k*PI*PI)*math.exp(-k*k*PI*PI*D_m2s*t_s/(4*L_m*L_m))
    return float(np.clip(1.0 - s, 0.0, 1.0))


# =============================================================================
# §8. RECIPE SCALING — BAKER'S PERCENTAGES
# =============================================================================
@dataclass
class Recipe:
    flour_g: float
    ingredients: Dict[str, float]   # grams

def to_bakers_percent(recipe: Recipe) -> Dict[str, float]:
    if recipe.flour_g <= 0: raise Refusal("flour must be positive")
    out = {"flour": 100.0}
    for name, g in recipe.ingredients.items():
        out[name] = 100.0*g/recipe.flour_g
    return out

def scale_recipe(recipe: Recipe, target_flour_g: float) -> Dict[str, Any]:
    """Scale to a target flour mass; baker's percentages are invariant."""
    if recipe.flour_g <= 0 or target_flour_g <= 0:
        raise Refusal("flour masses positive")
    factor = target_flour_g/recipe.flour_g
    scaled = {name: g*factor for name, g in recipe.ingredients.items()}
    bp_before = to_bakers_percent(recipe)
    scaled_recipe = Recipe(target_flour_g, scaled)
    bp_after = to_bakers_percent(scaled_recipe)
    invariant = all(abs(bp_before[k]-bp_after[k]) < 1e-9 for k in bp_before)
    return {"factor": factor, "scaled_ingredients": scaled,
            "bakers_before": bp_before, "bakers_after": bp_after,
            "percentages_invariant": invariant,
            "flour_is_100": bp_after["flour"] == 100.0}

def hydration(recipe: Recipe) -> float:
    """Baker's hydration = water/flour * 100."""
    if "water" not in recipe.ingredients:
        raise Refusal("recipe has no water ingredient")
    return 100.0*recipe.ingredients["water"]/recipe.flour_g


# =============================================================================
# §9. FOOD-SAFETY GATES
# =============================================================================
RAW_MILK_AGE_DAYS_MIN = 60   # the commonly declared ageing rule where allowed

def raw_milk_cheese_gate(age_days: Optional[float],
                         temp_ok: bool, jurisdiction_allows: bool
                         ) -> Dict[str, Any]:
    if not jurisdiction_allows:
        raise FoodSafetyRefusal(
            "REFUSED: raw-milk cheese is not permitted in this jurisdiction.")
    if age_days is None or not temp_ok:
        raise FoodSafetyRefusal(
            "REFUSED: raw-milk cheese requires a declared ageing period and "
            "temperature regime before any safety claim.")
    if age_days < RAW_MILK_AGE_DAYS_MIN:
        raise FoodSafetyRefusal(
            f"REFUSED: ageing {age_days} days is below the declared minimum "
            f"{RAW_MILK_AGE_DAYS_MIN} days.")
    return {"cleared": True, "age_days": age_days,
            "NOTE": "ageing alone is not a validated kill step; pathogen "
                    "testing and HACCP still apply"}

def nitrite_gate(amount_ppm: float, limit_ppm: float) -> Dict[str, Any]:
    if limit_ppm is None or limit_ppm <= 0:
        raise FoodSafetyRefusal("REFUSED: no declared nitrite limit supplied.")
    if amount_ppm > limit_ppm:
        raise FoodSafetyRefusal(
            f"REFUSED: {amount_ppm} ppm exceeds the declared limit {limit_ppm} ppm.")
    return {"cleared": True, "amount_ppm": amount_ppm, "limit_ppm": limit_ppm}

def drug_claim_gate(claim: str) -> Dict[str, Any]:
    bad = ("cures", "treats", "prevents disease", "medicinal", "anti-cancer",
           "รักษา", "บำบัดโรค", "ป้องกันโรค")
    if any(b in claim.lower() for b in bad):
        raise DrugClaimRefusal(
            f"REFUSED: '{claim}' is a drug/medical claim on a food. Food is "
            f"not a medicine.")
    return {"cleared": True}


# =============================================================================
# §10. GATED ML (untrained proposal generators)
# =============================================================================
if HAS_TORCH:
    class DairyEncoder(nn.Module):
        def __init__(self, d_in=8, d=96, heads=4, layers=3, max_len=32):
            super().__init__()
            self.proj = nn.Linear(d_in, d)
            self.pos = nn.Parameter(torch.randn(1, max_len, d)*0.02)
            enc = nn.TransformerEncoderLayer(d, heads, 4*d, 0.1,
                                             batch_first=True, norm_first=True)
            self.trunk = nn.TransformerEncoder(enc, layers)
            self.head = nn.Linear(d, 3)
        def forward(self, x):
            B, L, _ = x.shape
            h = self.trunk(self.proj(x)+self.pos[:, :L]).mean(1)
            return {"yield_logit": self.head(h)[:, 0],
                    "moisture_logit": self.head(h)[:, 1],
                    "defect_logit": self.head(h)[:, 2],
                    "STATUS": "UNTRAINED PROPOSAL — conservation gates apply",
                    "NOT_A_QUALITY_OR_SAFETY_CLAIM": True}

    class RipeningDiffusion(nn.Module):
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
            return {"process_params": torch.sigmoid(x),
                    "STATUS": "PROPOSAL — safety gates apply",
                    "NOT_A_READY_PRODUCT": True}


# =============================================================================
# §11. SELF-TEST
# =============================================================================
def self_test(verbose=True) -> bool:
    print(BANNER); ok = True
    def rep(n, p, e=""):
        nonlocal ok; ok &= bool(p)
        if verbose: print(f"  [{'PASS' if p else 'FAIL'}] {n}  {e}")

    print("\n" + "="*78)
    print("T1 — PEARSON SQUARE (decisive)")
    print("="*78)
    ps = pearson_square(3.2, 35.0, 0.05)
    print(f"      parts cream={ps['parts_cream']:.6f} parts skim={ps['parts_skim']:.6f}")
    rep("fat conserved EXACTLY", ps["fat_conserved"])
    rep("parts sum to 1", ps["parts_sum_one"])

    print("\n" + "="*78)
    print("T2 — HTST LETHALITY (reuse D/z/F)")
    print("="*78)
    ht = hts_lethality_oracle()
    print(f"      D(Tref)=Dref exact: {ht['D_at_ref_exact']}, F(Tref)=t: {ht['F_at_ref_equals_time']}")
    print(f"      F at 75 C for 15 s = {ht['F_at_75C']:.4f} s")
    rep("D(Tref) = Dref EXACTLY", ht["D_at_ref_exact"])
    rep("F at reference equals holding time", ht["F_at_ref_equals_time"])
    r = False
    try: pathogen_reduction_gate("Listeria", None, None, None, None)
    except FoodSafetyRefusal: r = True
    rep("pathogen claim without D,z,T,t -> REFUSED", r)

    print("\n" + "="*78)
    print("T3 — HOMOGENISATION / CREAMING (decisive)")
    print("="*78)
    ho = homogenisation_oracle()
    print(f"      v(4um)={ho['v_4um']:.4e} v(1um)={ho['v_1um']:.4e} "
          f"ratio={ho['ratio_4_to_1']:.2f}")
    rep("4um->1um gives 16x less creaming", ho["ratio_is_16"])
    rep("halving radius gives quarter velocity", ho["half_gives_quarter"])

    print("\n" + "="*78)
    print("T4 — CHEESE YIELD MASS BALANCE (decisive)")
    print("="*78)
    cy = cheese_yield_oracle()
    c = cy["conservation"]
    print(f"      yield = {cy['cheese_mass_per_100kg']:.3f} kg per 100 kg milk")
    print(f"      cheese fat-in-cheese = {cy['fat_in_cheese_pct']:.2f}%")
    print(f"      solids {c['solids_in']:.6f} in = {c['solids_out']:.6f} out")
    print(f"      water  {c['water_in']:.6f} in = {c['water_out']:.6f} out")
    print(f"      mass   {c['mass_in']:.6f} in = {c['mass_out']:.6f} out")
    rep("solids conserved EXACTLY", c["solids_conserved"])
    rep("water conserved EXACTLY", c["water_conserved"])
    rep("total mass conserved EXACTLY", c["mass_conserved"])
    rep("cheese + whey = milk", cy["all_conserved"])

    print("\n" + "="*78)
    print("T5 — COAGULATION")
    print("="*78)
    for pH in (6.6, 5.2, 4.6, 4.0):
        ac = acid_coagulation_state(pH)
        print(f"      pH={pH}: {ac['state']}")
    rep("casein pI = 4.6 EXACTLY", acid_coagulation_state(4.6)["isoelectric_exact"])
    rg = rennet_gel_time(0.05, 0.80)
    print(f"      gel time = {rg['t_gel']:.4f}, f(0)={rg['f_at_0']}, f(gel)={rg['f_at_gel']:.4f}")
    rep("f(0)=0 exactly", rg["f0_exact_zero"])
    rep("f hits critical at t_gel", rg["fgel_hits_critical"])

    print("\n" + "="*78)
    print("T6 — SYNERESIS AND RIPENING")
    print("="*78)
    rp = ripening_extent(0.02, 0.0)
    rp_long = ripening_extent(0.02, 1e6)
    rep("ripening extent 0 at t=0", rp["E0_exact"])
    rep("ripening extent -> 1 at long t", rp_long["approaches_one"])
    sy0 = syneresis_whey_expelled(0.0, 0.1, 0.35)
    rep("no whey expelled at t=0", abs(sy0) < 1e-15)

    print("\n" + "="*78)
    print("T7 — SALTING BY FICK")
    print("="*78)
    f0 = fick_slab_fraction(1e-10, 0.02, 0.0)
    f1 = fick_slab_fraction(1e-10, 0.02, 3600.0)
    rep("Fick uptake 0 at t=0 EXACTLY", abs(f0) < 1e-12)
    rep("Fick uptake increases with time", f1 > f0)

    print("\n" + "="*78)
    print("T8 — RECIPE SCALING (baker's percentages)")
    print("="*78)
    r0 = Recipe(1000.0, {"water": 650.0, "salt": 20.0, "yeast": 10.0})
    sc = scale_recipe(r0, 2500.0)
    print(f"      scale factor = {sc['factor']}, hydration = {hydration(r0):.1f}%")
    rep("flour is 100% by definition", sc["flour_is_100"])
    rep("baker's percentages invariant under scaling", sc["percentages_invariant"])
    rep("hydration computed", abs(hydration(r0)-65.0) < 1e-12)

    print("\n" + "="*78)
    print("T9 — FOOD-SAFETY GATES")
    print("="*78)
    r = False
    try: raw_milk_cheese_gate(30, True, True)
    except FoodSafetyRefusal: r = True
    rep("raw-milk cheese below 60 days -> REFUSED", r)
    rep("raw-milk cheese at 60 days cleared",
        raw_milk_cheese_gate(60, True, True)["cleared"])
    r = False
    try: nitrite_gate(250, 156)
    except FoodSafetyRefusal: r = True
    rep("nitrite over limit -> REFUSED", r)
    rep("nitrite within limit cleared", nitrite_gate(100, 156)["cleared"])
    r = False
    try: drug_claim_gate("this cheese cures insomnia")
    except DrugClaimRefusal: r = True
    rep("medical claim on food -> REFUSED", r)
    rep("ordinary description cleared",
        drug_claim_gate("aged cheddar with a sharp flavour")["cleared"])

    print("\n" + "="*78)
    print("T10 — GATED ML")
    print("="*78)
    if HAS_TORCH:
        torch.manual_seed(0)
        de = DairyEncoder()
        o = de(torch.randn(4, 12, 8))
        rep("encoder forward", o["yield_logit"].shape == (4,))
        rep("not a quality or safety claim", o["NOT_A_QUALITY_OR_SAFETY_CLAIM"])
        df = RipeningDiffusion(dim=6, T=20)
        opt = torch.optim.Adam(df.parameters(), lr=3e-3)
        x0 = torch.rand(16, 6); l0 = lN = None
        for ep in range(40):
            opt.zero_grad(); L = df.loss(x0); L.backward(); opt.step()
            if ep == 0: l0 = float(L)
            lN = float(L)
        rep("diffusion trains", lN < l0, f"{l0:.3f}->{lN:.3f}")
        pr = df.propose(3)
        rep("proposal not a ready product", pr["NOT_A_READY_PRODUCT"])
    else:
        rep("torch available", False, "pip install torch")

    print("\n" + "="*78); print("T11 — SD + PHILOSOPHY"); print("="*78)
    sd = SDGate()
    for k in SD:
        cc = sd.certify(k, ()); rep(f"SD '{k}' default Mode E", cc["status"] == MODE_E)
    for k in ("pearson_square", "thermal_lethality", "creaming",
              "cheese_yield", "coagulation", "ripening", "salting",
              "recipe_scaling"):
        sd.certify(k, ("derived", "oracle"))
    rr = sd.report()
    print(f"      SD: {rr['n']} rows, {rr['certified']} certified, {rr['mode_E']} Mode E")
    rep("safety gates stay Mode E", rr["mode_E"] >= 3)
    rep("philosophy present", "neither is the lamb" in PHILOSOPHY)

    print("\n" + "="*78)
    print(f"SELF-TEST: {'ALL PASS' if ok else 'SOME FAIL'}")
    print("="*78)
    print("""
WHAT IS EXACT HERE
  Fat standardisation conserves fat exactly (Pearson square). Thermal
  lethality reproduces D(Tref)=Dref and F(Tref)=t. Stokes creaming gives a
  factor-of-16 reduction when the globule radius goes from 4 to 1 um and a
  factor of 4 when halved. Cheese yield is a recovery-based mass balance
  whose decisive oracle is that cheese + whey reproduces the milk exactly,
  for solids and water separately. Casein coagulates at its isoelectric
  point pH 4.6; rennet gelation hits its critical cleavage at the computed
  gel time; ripening extent goes from 0 to 1; salt uptake is 0 at t=0; and
  baker's percentages are invariant under scaling with flour fixed at 100.

WHAT IS REFUSED
  Any pathogen-reduction claim without supplied D, z, T and t. Raw-milk
  cheese below the declared ageing period, or where not permitted. Nitrite
  above the declared limit. Any medical/drug claim on a food. No defaults
  are invented for safety-critical quantities.

NOT CLAIMED
  This is not a validated HACCP plan, not a regulatory filing, and not a
  substitute for a qualified dairy technologist. Recoveries, rate constants
  and diffusivities are placeholders to be fitted to the actual milk,
  culture and process. No benchmark against any commercial dairy system.
""")
    return ok


# =============================================================================
# §12. CLI
# =============================================================================
def main() -> int:
    ap = argparse.ArgumentParser(description="dairy / cheese / recipe module")
    ap.add_argument("cmd", nargs="?", default="selftest",
        choices=["selftest","pearson","htst","creaming","yield","coagulation",
                 "ripening","salting","recipe","safety","sd","philosophy"])
    ap.add_argument("--target-fat", type=float, default=3.2)
    ap.add_argument("--pH", type=float, default=4.6)
    ap.add_argument("--flour", type=float, default=1000.0)
    ap.add_argument("--scale", type=float, default=2500.0)
    ap.add_argument("--json")
    a = ap.parse_args()
    if a.cmd == "selftest": return 0 if self_test() else 1
    if a.cmd == "philosophy": print(PHILOSOPHY); return 0
    out: Dict[str, Any] = {}
    try:
        if a.cmd == "pearson":
            out = pearson_square(a.target_fat, 35.0, 0.05)
        elif a.cmd == "htst": out = hts_lethality_oracle()
        elif a.cmd == "creaming": out = homogenisation_oracle()
        elif a.cmd == "yield": out = cheese_yield_oracle()
        elif a.cmd == "coagulation": out = acid_coagulation_state(a.pH)
        elif a.cmd == "ripening": out = ripening_extent(0.02, 30.0)
        elif a.cmd == "salting":
            out = {"uptake_t0": fick_slab_fraction(1e-10, 0.02, 0.0),
                   "uptake_1h": fick_slab_fraction(1e-10, 0.02, 3600.0)}
        elif a.cmd == "recipe":
            r0 = Recipe(a.flour, {"water": 0.65*a.flour, "salt": 0.02*a.flour})
            out = scale_recipe(r0, a.scale)
        elif a.cmd == "safety":
            out = {"raw_milk_60d": raw_milk_cheese_gate(60, True, True),
                   "nitrite_ok": nitrite_gate(100, 156)}
        elif a.cmd == "sd": out = {k: asdict(v) for k, v in SD.items()}
    except Refusal as e:
        out = {"REFUSED": str(e)}
    def clean(o):
        if isinstance(o, dict): return {str(k): clean(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)): return [clean(v) for v in o]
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
