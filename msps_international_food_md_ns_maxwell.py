#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
=============================================================================
msps_international_food_md_ns_maxwell.py — v1.0.0
 INTERNATIONAL RECIPE PROCESS SPECIFICATIONS AT MD / NAVIER-STOKES / MAXWELL
 BOUNDARIES, WITH COOKWARE HEAT TRANSFER, OPENMM/ML GATES, AND QUANTUM-
 CHEMISTRY GATES FOR FOOD REACTIONS.
=============================================================================
PAI and Yoon A Limsuwan : MSPS NETWORK
ORCID: 0009-0008-2374-0788 | License MIT | 2026

SCOPE
-----
This module represents recipes as PHYSICAL PROCESS SPECIFICATIONS:
  * heating / simmering / boiling / steaming
  * frying / wok toss / sauté
  * extraction / infusion
  * emulsification / gelatinisation / starch swelling
  * baking / roasting / radiative heating

It provides:
  * cookware heat-transfer models (Biot/Fourier/lumped capacitance)
  * 1-D heat diffusion with conservation oracle
  * stirred-tank thermal model for soups/sauces
  * Maxwell layers: microwave dielectric heating, induction skin depth,
    radiative oven flux
  * OpenMM / ML force-field gate: refuses without force field and provenance
  * quantum chemistry gate: refuses without method, basis, and reference
  * food-safety gate: no low-acid canning or unvalidated lethality claims

NON-CLAIMS
----------
  * No full 3-D Navier-Stokes DNS is executed here.
  * No full Maxwell solver is executed here.
  * No MD trajectory is generated without force fields and topology.
  * No quantum chemical reaction energies are invented.
  * No medical, nutritional, or culinary-safety certification is given.
  * All material and kinetic parameters are PLACEHOLDERS unless supplied
    with provenance.
=============================================================================
"""

from __future__ import annotations
import argparse
import json
import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

VERSION = "1.0.0"
PI = math.pi
K_B = 1.380649e-23
R_GAS = 8.314462618
H_PLANCK = 6.62607015e-34
EPS0 = 8.8541878128e-12
MU0 = 1.25663706212e-6
C_LIGHT = 299792458.0
SIGMA_SB = 5.670374419e-8

CERTIFIED = "CERTIFIED"
MODE_E = "UNCERTAINTY_RETAINED"
REFUSED = "REFUSED"
PLACEHOLDER = "PLACEHOLDER-REQUIRES-PROVENANCE"


class Refusal(RuntimeError):
    pass


class MDRefusal(Refusal):
    pass


class QCRefusal(Refusal):
    pass


class SafetyRefusal(Refusal):
    pass


class CookwareRefusal(Refusal):
    pass


BANNER = f"""
=============================================================================
MSPS INTERNATIONAL FOOD / COOKWARE / MD / NS / MAXWELL GATE  v{VERSION}
recipe = physical process spec, not culinary dogma
cookware = Biot / Fourier / lumped capacitance
Maxwell = microwave dielectric heating | induction skin depth | radiation
OpenMM/ML/QC = refuse without force field, method, basis, provenance
safety = no low-acid canning, no unvalidated lethality
=============================================================================
"""


# =============================================================================
# §1. COOKWARE AND HEAT TRANSFER
# =============================================================================

def biot_number(h_conv_W_m2K: float, characteristic_length_m: float,
                k_material_W_mK: float) -> Dict[str, Any]:
    """
    Bi = h Lc / k.
    ORACLE: lumped capacitance is valid when Bi < 0.1.
    """
    if h_conv_W_m2K <= 0 or characteristic_length_m <= 0 or k_material_W_m2K := k_material_W_mK <= 0:
        raise CookwareRefusal("h, Lc, k must be positive")
    Bi = h_conv_W_m2K * characteristic_length_m / k_material_W_mK
    return {"Bi": float(Bi),
            "lumped_capacitance_valid": Bi < 0.1,
            "INTERNAL_GRADIENTS_IMPORTANT": Bi >= 0.1}


def fourier_number(alpha_m2_s: float, t_s: float, L_m: float) -> float:
    """Fo = alpha t / L^2."""
    if alpha_m2_s <= 0 or t_s < 0 or L_m <= 0:
        raise CookwareRefusal("alpha, t, L invalid")
    return alpha_m2_s * t_s / (L_m * L_m)


@dataclass
class Material:
    name: str
    k_W_mK: float
    rho_kg_m3: float
    cp_J_kgK: float
    emissivity: float = 0.9
    provenance: str = PLACEHOLDER

    def alpha(self) -> float:
        return self.k_W_mK / (self.rho_kg_m3 * self.cp_J_kgK)


COMMON_COOKWARE = {
    "copper": Material("copper", 390.0, 8960.0, 385.0, 0.8),
    "aluminum": Material("aluminum", 220.0, 2700.0, 900.0, 0.85),
    "cast_iron": Material("cast_iron", 55.0, 7200.0, 450.0, 0.9),
    "stainless_steel": Material("stainless_steel", 16.0, 8000.0, 500.0, 0.85),
    "carbon_steel": Material("carbon_steel", 50.0, 7850.0, 490.0, 0.9),
    "ceramic": Material("ceramic", 1.5, 2300.0, 800.0, 0.95),
    "glass": Material("glass", 1.0, 2500.0, 840.0, 0.95),
}


def cookware_oracles() -> Dict[str, Any]:
    """
    Thin copper with high k gives small Bi -> lumped valid.
    Thick ceramic gives larger Bi -> internal gradients matter.
    """
    thin_copper = biot_number(1200.0, 0.0008, COMMON_COOKWARE["copper"].k_W_mK)
    thick_ceramic = biot_number(1200.0, 0.006, COMMON_COOKWARE["ceramic"].k_W_mK)
    al = COMMON_COOKWARE["aluminum"]
    ci = COMMON_COOKWARE["cast_iron"]
    return {"thin_copper": thin_copper,
            "thick_ceramic": thick_ceramic,
            "copper_lumped_valid": thin_copper["lumped_capacitance_valid"],
            "ceramic_gradients_matter": not thick_ceramic["lumped_capacitance_valid"],
            "alpha_aluminum": al.alpha(),
            "alpha_cast_iron": ci.alpha(),
            "aluminum_diffuses_faster": al.alpha() > ci.alpha(),
            "STATUS": PLACEHOLDER}


def heat_conduction_1d_periodic(T0: np.ndarray, alpha: float, dx: float,
                                t_total: float) -> Dict[str, Any]:
    """
    1-D heat equation with periodic boundaries.
    ORACLE: mean temperature is conserved exactly by the discrete Laplacian.
    """
    T = np.asarray(T0, float).copy()
    n = len(T)
    if n < 3:
        raise CookwareRefusal("need at least 3 grid points")
    dt = 0.4 * dx * dx / (2.0 * alpha)
    nsteps = int(math.ceil(t_total / dt))
    mean0 = float(T.mean())
    for _ in range(nsteps):
        lap = np.roll(T, -1) - 2.0*T + np.roll(T, 1)
        T = T + alpha * dt / (dx*dx) * lap
    mean1 = float(T.mean())
    return {"mean_before": mean0, "mean_after": mean1,
            "mean_conserved": abs(mean1 - mean0) < 1e-12,
            "n_steps": nsteps, "dt": dt,
            "FINAL_PROFILE": T.tolist()[:8]}


def stirred_tank_heating(T0_C: float, T_env_C: float, tau_s: float,
                         t_s: float) -> Dict[str, Any]:
    """
    Lumped stirred pot/sauce model:
        T(t) = T_env + (T0 - T_env) exp(-t/tau)
    ORACLES: T(0)=T0 exactly, T(inf)=T_env.
    """
    if tau_s <= 0:
        raise CookwareRefusal("tau must be positive")
    T = T_env_C + (T0_C - T_env_C) * math.exp(-t_s / tau_s)
    return {"T_C": float(T), "T0_C": T0_C, "T_env_C": T_env_C,
            "tau_s": tau_s, "t_s": t_s,
            "initial_exact": abs((T_env_C + (T0_C-T_env_C)) - T0_C) < 1e-12,
            "long_time_limit": T_env_C,
            "MODEL": "lumped stirred tank, not full 3D NS"}


# =============================================================================
# §2. MAXWELL LAYERS FOR COOKING
# =============================================================================

def microwave_power_density(f_Hz: float, eps_r_imag: float,
                            E_rms_V_m: float) -> Dict[str, Any]:
    """
    P_v = 2 pi f eps0 eps'' |E|^2.
    ORACLE: eps'' = 0 gives zero heating exactly.
    """
    if f_Hz <= 0 or eps_r_imag < 0:
        raise CookwareRefusal("frequency and eps'' invalid")
    Pv = 2.0 * PI * f_Hz * EPS0 * eps_r_imag * E_rms_V_m**2
    return {"P_v_W_m3": float(Pv),
            "zero_loss_zero_heating": Pv == 0.0 if eps_r_imag == 0.0 else None,
            "MODEL": "local dielectric heating, not full Maxwell solver"}


def microwave_penetration_depth(f_Hz: float, eps_r_real: float,
                                eps_r_imag: float) -> Dict[str, Any]:
    """
    Low-loss approximation:
        D_p ~ c/(2 pi f) sqrt(eps') / eps''
    ORACLE: eps'' -> 0 gives infinite penetration.
    """
    if eps_r_real <= 0:
        raise CookwareRefusal("eps' positive")
    if eps_r_imag <= 0:
        return {"D_p_m": float("inf"), "lossless": True}
    Dp = C_LIGHT / (2.0*PI*f_Hz) * math.sqrt(eps_r_real) / eps_r_imag
    return {"D_p_m": float(Dp), "lossless": False,
            "LOW_LOSS_ASSUMPTION": eps_r_imag / eps_r_real < 0.1}


def induction_skin_depth(f_Hz: float, sigma_S_m: float,
                         mu_r: float = 1.0) -> Dict[str, Any]:
    """
    Skin depth delta = sqrt(2/(mu sigma omega)).
    ORACLE: doubling frequency divides depth by sqrt(2).
    """
    if f_Hz <= 0 or sigma_S_m <= 0 or mu_r <= 0:
        raise CookwareRefusal("induction parameters invalid")
    omega = 2.0 * PI * f_Hz
    delta = math.sqrt(2.0 / (MU0 * mu_r * sigma_S_m * omega))
    return {"skin_depth_m": float(delta),
            "frequency_Hz": f_Hz,
            "sigma_S_m": sigma_S_m,
            "mu_r": mu_r}


def induction_oracle() -> Dict[str, Any]:
    sigma_iron = 1.0e6
    d1 = induction_skin_depth(20_000.0, sigma_iron, 200.0)["skin_depth_m"]
    d2 = induction_skin_depth(40_000.0, sigma_iron, 200.0)["skin_depth_m"]
    return {"d_20kHz": d1, "d_40kHz": d2,
            "sqrt2_scaling": abs(d1/d2 - math.sqrt(2.0)) < 1e-12}


def radiative_oven_flux(T_wall_K: float, T_food_K: float,
                        emissivity: float = 0.9) -> Dict[str, Any]:
    """
    q = eps sigma (T_wall^4 - T_food^4).
    ORACLE: equal temperatures give zero net flux.
    """
    if T_wall_K <= 0 or T_food_K <= 0:
        raise CookwareRefusal("temperatures positive K")
    q = emissivity * SIGMA_SB * (T_wall_K**4 - T_food_K**4)
    return {"q_W_m2": float(q),
            "zero_at_equal_temperature": abs(q) < 1e-12 if T_wall_K == T_food_K else None}


# =============================================================================
# §3. INGREDIENTS, RECIPES, AND INTERNATIONAL PROCESS SPECS
# =============================================================================

@dataclass
class Ingredient:
    name: str
    mass_kg: float
    cp_J_kgK: float
    water_fraction: float
    provenance: str = PLACEHOLDER


@dataclass
class ProcessStep:
    name: str
    mode: str
    target_C: float
    time_s: float
    power_W: Optional[float] = None
    notes: str = ""


@dataclass
class RecipeSpec:
    cuisine: str
    dish: str
    vessel: str
    ingredients: List[Ingredient]
    steps: List[ProcessStep]
    safety_note: str = ""

    def heat_capacity_J_K(self) -> float:
        return sum(i.mass_kg * i.cp_J_kgK for i in self.ingredients)

    def sensible_heat_J(self, T_start_C: float, T_end_C: float) -> float:
        return self.heat_capacity_J_K() * (T_end_C - T_start_C)

    def step_energy_J(self) -> float:
        return sum((s.power_W or 0.0) * s.time_s for s in self.steps)


def make_international_recipes() -> Dict[str, RecipeSpec]:
    """
    These are physical process examples, not authoritative culinary recipes.
    Ingredient cp values are placeholders near water-rich foods and must be
    replaced with measured values for engineering use.
    """
    broth_like = dict(cp_J_kgK=4000.0, water_fraction=0.9)
    return {
        "thai_tom_yum_broth": RecipeSpec(
            cuisine="Thai",
            dish="Tom Yum broth infusion",
            vessel="stainless pot",
            ingredients=[
                Ingredient("water_broth", 1.0, 4180.0, 0.98),
                Ingredient("aromatics", 0.15, 3000.0, 0.8),
            ],
            steps=[
                ProcessStep("bring_to_simmer", "heat", 95.0, 480.0, 1200.0,
                            "avoid hard boil for clear broth"),
                ProcessStep("infuse", "extract", 90.0, 300.0, 300.0,
                            "volatile extraction; cover reduces loss"),
            ],
            safety_note="do not hold low-acid broth warm for long periods",
        ),
        "italian_risotto": RecipeSpec(
            cuisine="Italian",
            dish="Risotto starch gelatinisation",
            vessel="wide sauté pan",
            ingredients=[
                Ingredient("rice_starch_matrix", 0.30, 1800.0, 0.15),
                Ingredient("stock", 1.20, 4100.0, 0.95),
                Ingredient("fat_emulsion", 0.05, 2000.0, 0.15),
            ],
            steps=[
                ProcessStep("toast", "sauté", 110.0, 120.0, 700.0,
                            "surface drying and aroma"),
                ProcessStep("gradual_stock", "simmer", 98.0, 900.0, 900.0,
                            "starch swelling; stirring controls heat transfer"),
            ],
            safety_note="serve hot; rapid cooling if stored",
        ),
        "chinese_wok_stirfry": RecipeSpec(
            cuisine="Chinese",
            dish="Wok stir-fry",
            vessel="carbon steel wok",
            ingredients=[
                Ingredient("vegetables", 0.25, 3500.0, 0.9),
                Ingredient("protein", 0.15, 3300.0, 0.7),
                Ingredient("oil", 0.02, 2000.0, 0.01),
            ],
            steps=[
                ProcessStep("preheat_wok", "radiation_conduction", 230.0, 60.0, 3000.0,
                            "wok heat capacity matters"),
                ProcessStep("toss_fry", "high_heat_mix", 120.0, 120.0, 2500.0,
                            "small batches avoid steaming"),
            ],
            safety_note="avoid smoke ignition; control oil temperature",
        ),
        "japanese_dashi": RecipeSpec(
            cuisine="Japanese",
            dish="Dashi extraction",
            vessel="light pot",
            ingredients=[
                Ingredient("water", 1.0, 4180.0, 0.99),
                Ingredient("kombu_katsuobushi", 0.03, 2500.0, 0.15),
            ],
            steps=[
                ProcessStep("cold_soak", "extract", 20.0, 1800.0, 0.0,
                            "diffusion extraction"),
                ProcessStep("gentle_heat", "heat", 65.0, 600.0, 200.0,
                            "avoid hard boil for clarity"),
            ],
            safety_note="not a preservation process",
        ),
        "indian_tarka_curry_base": RecipeSpec(
            cuisine="Indian",
            dish="Tarka / curry base",
            vessel="heavy-bottom pan",
            ingredients=[
                Ingredient("oil_ghee", 0.08, 2000.0, 0.01),
                Ingredient("onion_aromatics", 0.20, 3300.0, 0.85),
                Ingredient("spices", 0.02, 2000.0, 0.10),
            ],
            steps=[
                ProcessStep("temper_spices", "fry", 120.0, 60.0, 900.0,
                            "fat-soluble aroma extraction"),
                ProcessStep("brown_onion", "maillard_evaporation", 110.0, 600.0, 800.0,
                            "water removal before browning accelerates"),
            ],
            safety_note="control splatter and oil temperature",
        ),
        "french_emulsion_sauce": RecipeSpec(
            cuisine="French",
            dish="Emulsion sauce",
            vessel="saucepan / whisk bowl",
            ingredients=[
                Ingredient("aqueous_phase", 0.20, 4100.0, 0.95),
                Ingredient("fat_phase", 0.10, 2000.0, 0.10),
                Ingredient("emulsifier_protein", 0.02, 3000.0, 0.7),
            ],
            steps=[
                ProcessStep("warm_aqueous", "heat", 60.0, 240.0, 300.0,
                            "below protein curdling range"),
                ProcessStep("emulsify", "shear_mix", 60.0, 180.0, 100.0,
                            "droplet size controls stability"),
            ],
            safety_note="do not hold emulsion in danger zone",
        ),
    }


def recipe_energy_report(recipe: RecipeSpec, T_start_C: float = 25.0,
                         T_target_C: float = 95.0) -> Dict[str, Any]:
    sensible = recipe.sensible_heat_J(T_start_C, T_target_C)
    supplied = recipe.step_energy_J()
    if supplied <= 0:
        raise CookwareRefusal("recipe has no supplied energy estimate")
    return {"dish": recipe.dish,
            "cuisine": recipe.cuisine,
            "heat_capacity_J_K": recipe.heat_capacity_J_K(),
            "sensible_heat_J": sensible,
            "step_energy_J": supplied,
            "apparent_efficiency": sensible / supplied if supplied > sensible else 1.0,
            "NOTE": "efficiency here is not a certified appliance efficiency"}


# =============================================================================
# §4. FOOD SAFETY GATE
# =============================================================================

def food_safety_gate(process: str, low_acid_canning: bool,
                     lethality_record: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    if low_acid_canning:
        raise SafetyRefusal(
            "REFUSED: low-acid canning requires a validated thermal process "
            "and regulatory controls. This module does not provide canning "
            "processes."
        )
    if process in ("sous_vide_long_hold", "pasteurisation", "cook_chill"):
        if not lethality_record:
            raise SafetyRefusal(
                "REFUSED: pasteurisation / sous-vide safety claims require a "
                "validated lethality record with organism, D, z, temperature, "
                "time, and packaging controls."
            )
    return {"cleared": True, "process": process,
            "NOT_A_HACCP_CERTIFICATION": True}


# =============================================================================
# §5. OPENMM / ML FORCE FIELD / QUANTUM CHEMISTRY GATES
# =============================================================================

@dataclass
class MDProvenance:
    force_field: str = ""
    topology: str = ""
    solvent_model: str = ""
    parameter_source: str = ""
    verified: bool = False


def openmm_md_gate(md: Optional[MDProvenance]) -> Dict[str, Any]:
    if md is None or not md.force_field or not md.topology or not md.solvent_model \
       or not md.parameter_source or not md.verified:
        raise MDRefusal(
            "REFUSED: no OpenMM MD run. A food MD simulation requires a "
            "specified force field, topology, solvent model, parameter source, "
            "and verification. No force-field parameters are invented here."
        )
    return {"status": "READY_FOR_EXTERNAL_OPENMM_RUN",
            "force_field": md.force_field,
            "NOT_RUN_IN_THIS_MODULE": True}


@dataclass
class MLForceField:
    training_set: str = ""
    model: str = ""
    validation: str = ""
    uncertainty: str = ""
    verified: bool = False


def ml_force_field_gate(ml: Optional[MLForceField]) -> Dict[str, Any]:
    if ml is None or not ml.training_set or not ml.model or not ml.validation \
       or not ml.uncertainty or not ml.verified:
        raise MDRefusal(
            "REFUSED: an ML force field requires a documented training set, "
            "model architecture, validation against reference data, and "
            "uncertainty estimates. It is not safe to invent food force "
            "fields from the prompt."
        )
    return {"status": "READY_FOR_ML_POTENTIAL_EVALUATION",
            "model": ml.model,
            "NOT_TRAINING_HERE": True}


@dataclass
class QCProvenance:
    method: str = ""
    basis_set: str = ""
    reference_data: str = ""
    convergence_criteria: str = ""
    verified: bool = False


def quantum_chemistry_gate(qc: Optional[QCProvenance]) -> Dict[str, Any]:
    if qc is None or not qc.method or not qc.basis_set or not qc.reference_data \
       or not qc.convergence_criteria or not qc.verified:
        raise QCRefusal(
            "REFUSED: quantum chemistry for food reactions requires a declared "
            "method (e.g. DFT functional), basis set, reference data, and "
            "convergence criteria. Reaction barriers and flavour compound "
            "energies are not invented here."
        )
    return {"status": "READY_FOR_EXTERNAL_QC_RUN",
            "method": qc.method,
            "NOT_RUN_IN_THIS_MODULE": True}


def eyring_rate(T_K: float, dG_act_J_mol: float) -> Dict[str, Any]:
    """
    Eyring surrogate:
        k = (k_B T / h) exp(-dG‡ / R T)
    ORACLE: dG‡ = 0 gives k = k_B T / h exactly.
    This is NOT a substitute for measured food reaction kinetics.
    """
    if T_K <= 0:
        raise Refusal("T must be positive")
    prefactor = K_B * T_K / H_PLANCK
    k = prefactor * math.exp(-dG_act_J_mol / (R_GAS * T_K))
    return {"k_s_inv": float(k),
            "prefactor_kBT_h": float(prefactor),
            "zero_barrier_exact": abs(k - prefactor) < 1e-12 if dG_act_J_mol == 0 else None,
            "MODEL": "Eyring surrogate; real food kinetics need measured dG‡"}


def arrhenius_rate(A_s_inv: float, Ea_J_mol: float, T_K: float) -> float:
    if T_K <= 0 or A_s_inv < 0:
        raise Refusal("Arrhenius parameters invalid")
    return A_s_inv * math.exp(-Ea_J_mol / (R_GAS * T_K))


# =============================================================================
# §6. SELF-TEST
# =============================================================================

def self_test(verbose: bool = True) -> bool:
    print(BANNER)
    ok = True

    def rep(name: str, passed: bool, extra: str = ""):
        nonlocal ok
        ok &= bool(passed)
        if verbose:
            print(f"  [{'PASS' if passed else 'FAIL'}] {name}  {extra}")

    print("\nT1 — COOKWARE HEAT TRANSFER")
    cw = cookware_oracles()
    rep("thin copper lumped valid", cw["copper_lumped_valid"])
    rep("thick ceramic gradients matter", cw["ceramic_gradients_matter"])
    rep("aluminum diffusivity > cast iron", cw["aluminum_diffuses_faster"])

    print("\nT2 — 1-D HEAT EQUATION CONSERVATION")
    rng = np.random.default_rng(0)
    T0 = 20.0 + rng.normal(0, 2, 64)
    hc = heat_conduction_1d_periodic(T0, alpha=1e-6, dx=1e-3, t_total=10.0)
    rep("periodic mean conserved exactly", hc["mean_conserved"])

    print("\nT3 — STIRRED POT MODEL")
    st0 = stirred_tank_heating(25.0, 95.0, 300.0, 0.0)
    stinf = stirred_tank_heating(25.0, 95.0, 300.0, 1e6)
    rep("T(0)=T0 exactly", abs(st0["T_C"] - 25.0) < 1e-12)
    rep("T(inf) -> environment", abs(stinf["T_C"] - 95.0) < 1e-6)

    print("\nT4 — MAXWELL COOKING LAYERS")
    mw0 = microwave_power_density(2.45e9, 0.0, 1000.0)
    mw1 = microwave_power_density(2.45e9, 12.0, 1000.0)
    rep("lossless microwave zero heating", mw0["P_v_W_m3"] == 0.0)
    rep("lossy microwave positive heating", mw1["P_v_W_m3"] > 0.0)
    pd0 = microwave_penetration_depth(2.45e9, 78.0, 0.0)
    rep("lossless penetration infinite", pd0["lossless"])
    io = induction_oracle()
    rep("induction skin depth sqrt(2) scaling", io["sqrt2_scaling"])
    rad = radiative_oven_flux(500.0, 500.0)
    rep("radiation zero at equal temperature", rad["zero_at_equal_temperature"])

    print("\nT5 — INTERNATIONAL RECIPE PROCESS SPECS")
    recipes = make_international_recipes()
    for key, r in recipes.items():
        rep(f"{key} has positive heat capacity", r.heat_capacity_J_K() > 0.0)
        en = recipe_energy_report(r, 25.0, 95.0)
        print(f"      {r.cuisine:10s} {r.dish:34s} sensible={en['sensible_heat_J']:.3e} J "
              f"supplied={en['step_energy_J']:.3e} J")
        rep(f"{key} step energy positive", en["step_energy_J"] > 0.0)

    print("\nT6 — SAFETY / MD / QC GATES")
    r = False
    try:
        food_safety_gate("low_acid_canning", True, None)
    except SafetyRefusal:
        r = True
    rep("low-acid canning refused", r)

    r = False
    try:
        openmm_md_gate(None)
    except MDRefusal:
        r = True
    rep("OpenMM without force field refused", r)

    r = False
    try:
        ml_force_field_gate(None)
    except MDRefusal:
        r = True
    rep("ML force field without validation refused", r)

    r = False
    try:
        quantum_chemistry_gate(None)
    except QCRefusal:
        r = True
    rep("QC without method/basis/reference refused", r)

    ey = eyring_rate(350.0, 0.0)
    rep("Eyring zero barrier exact", ey["zero_barrier_exact"])

    print("\n" + "=" * 78)
    print(f"SELF-TEST: {'ALL PASS' if ok else 'SOME FAIL'}")
    print("=" * 78)
    print("""
WHAT THIS MODULE DOES
  It expresses international dishes as physical process specifications and
  gives cookware heat-transfer oracles, Maxwell heating layers, and strict
  gates for OpenMM/ML/QC. It can estimate sensible heat, stirred-pot heating,
  microwave dielectric heating, induction skin depth, and radiative oven flux.

WHAT IT REFUSES
  It refuses to invent force fields, quantum reaction barriers, low-acid
  canning processes, or validated lethality claims. Full 3-D Navier-Stokes
  and full Maxwell solvers are not executed here; they must be supplied as
  external verified solvers with real material properties.

NEXT STEP FOR REAL SIMULATION
  Supply measured ingredient properties, cookware dimensions, heater power,
  appliance geometry, and verified OpenMM/QC inputs. Then the module can
  orchestrate external solvers instead of using surrogate models.
""")
    return ok


# =============================================================================
# §7. CLI
# =============================================================================

def main() -> int:
    ap = argparse.ArgumentParser(description="international food MD/NS/Maxwell gate")
    ap.add_argument("cmd", nargs="?", default="selftest",
                    choices=["selftest", "cookware", "recipes", "microwave",
                             "induction", "radiation", "stirred", "md", "qc",
                             "safety"])
    ap.add_argument("--eps-im", type=float, default=12.0)
    ap.add_argument("--E", type=float, default=1000.0)
    ap.add_argument("--freq", type=float, default=2.45e9)
    ap.add_argument("--json")
    a = ap.parse_args()

    if a.cmd == "selftest":
        return 0 if self_test() else 1

    out: Dict[str, Any] = {}
    try:
        if a.cmd == "cookware":
            out = cookware_oracles()
        elif a.cmd == "recipes":
            recipes = make_international_recipes()
            out = {k: recipe_energy_report(v) for k, v in recipes.items()}
        elif a.cmd == "microwave":
            out = {"power": microwave_power_density(a.freq, a.eps_im, a.E),
                   "penetration": microwave_penetration_depth(a.freq, 78.0, a.eps_im)}
        elif a.cmd == "induction":
            out = {"skin_20k": induction_skin_depth(20000.0, 1e6, 200.0),
                   "sqrt2": induction_oracle()}
        elif a.cmd == "radiation":
            out = radiative_oven_flux(220.0 + 273.15, 100.0 + 273.15)
        elif a.cmd == "stirred":
            out = stirred_tank_heating(25.0, 95.0, 300.0, 300.0)
        elif a.cmd == "md":
            try:
                openmm_md_gate(None)
            except MDRefusal as e:
                out = {"REFUSED": str(e)}
        elif a.cmd == "qc":
            try:
                quantum_chemistry_gate(None)
            except QCRefusal as e:
                out = {"REFUSED": str(e)}
        elif a.cmd == "safety":
            try:
                food_safety_gate("low_acid_canning", True, None)
            except SafetyRefusal as e:
                out = {"REFUSED": str(e)}
    except Refusal as e:
        out = {"REFUSED": str(e)}

    def clean(o):
        if isinstance(o, dict):
            return {str(k): clean(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [clean(v) for v in o]
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, (np.floating, np.integer)):
            return o.item()
        if isinstance(o, (int, float, str, bool)) or o is None:
            return o
        return str(o)

    print(json.dumps(clean(out), indent=2, ensure_ascii=False))
    if a.json:
        from pathlib import Path
        Path(a.json).write_text(json.dumps(clean(out), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
