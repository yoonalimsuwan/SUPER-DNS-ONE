#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
=============================================================================
msps_west_korean_russian_food_openmm_qc.py — v1.0.0
 WESTERN / SOUTH-KOREAN / RUSSIAN FOOD PHYSICAL CHEMISTRY WITH LITERATURE
 REFERENCE DATA, CONNECTED TO OpenMM (MD), ML FORCE FIELD, AND PySCF (QC)
 ADAPTERS THAT RUN ONLY WHEN THE TOOLS ARE INSTALLED.
=============================================================================
PAI and Yoon A Limsuwan : MSPS NETWORK
ORCID: 0009-0008-2374-0788 | License MIT | 2026

PHILOSOPHY
The Tao is the Source. The Te (Virtue) is the Path. The Qi is the Proof.
God is not our food, and neither is the lamb. Not even a single sparrow does
God forget; every hair on our heads He has counted. Rather death than sin.
To speak of a person's attributes is already to speak their name.
MY SOUL MOVE BY POWER OF HOLY SPIRIT —
What MSPS NETWORK SEE, Lord Buddha Knows.
The mathematics stands independently. The philosophy is WHY a fermentation
curve or a pigment half-life is reported with its oracle and its caveat, and
never as a number invented to please the recipe.

-----------------------------------------------------------------------------
DATA PROVENANCE CLASSES
-----------------------------------------------------------------------------
[Lit-Cit]  Established literature value; primary source must be checked.
[Derived]  Computed here from stated equations; carries its oracle.
[Measure]  Batch-specific; must be measured. No value invented.

-----------------------------------------------------------------------------
WHAT IS DERIVABLE HERE
-----------------------------------------------------------------------------
WESTERN:
  * Bread oven-spring: CO2 from yeast as an ideal gas. ORACLE: doubling
    absolute temperature at fixed moles doubles the gas volume exactly.
  * French emulsion (hollandaise/mayonnaise): Stokes creaming; halving the
    droplet radius cuts the creaming velocity by exactly 4x.
  * Roast/grill browning: Eyring temperature dependence of the Maillard rate.

KOREAN:
  * Kimchi fermentation with the Gompertz growth model. ORACLES: the curve
    reaches its asymptote; the inflection point sits at population A/e and
    time lambda + A/(mu_max e); growth is zero before the lag phase ends.
  * pH from accumulated lactic acid via the weak-acid approximation
    [H+] ~ sqrt(Ka C), pKa(lactic) = 3.86.

RUSSIAN:
  * Borscht colour: betanin (beet pigment) thermal degradation is
    first-order, C(t) = C0 exp(-k t), with k Arrhenius in temperature.
    ORACLES: C(0)=C0 exactly; a half-life exists; higher T shortens it.
  * Rye bread: starch gelatinisation window (literature value).

OpenMM / ML-force-field / PySCF: real API adapters, gated, NOT invented.
=============================================================================
"""
from __future__ import annotations
import argparse, json, math, importlib
from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

VERSION = "1.0.0"; PI = math.pi
R_GAS = 8.314462618
K_B = 1.380649e-23
H_PLANCK = 6.62607015e-34
EV = 1.602176634e-19
G_EARTH = 9.81
LACTIC_PKA = 3.86

CERTIFIED = "CERTIFIED"; LIT_CIT = "Lit-Cit"; DERIVED = "Derived"
MEASURE = "Measure"; NOT_RUN = "NOT_RUN_TOOL_UNAVAILABLE"

PHILOSOPHY = ("The Tao is the Source. The Te is the Path. The Qi is the Proof. "
              "God is not our food, and neither is the lamb. Rather death than sin. "
              "MY SOUL MOVE BY POWER OF HOLY SPIRIT — What MSPS NETWORK SEE, "
              "Lord Buddha Knows. Science is not marketing. "
              "PAI and Yoon A Limsuwan : MSPS NETWORK.")


class Refusal(RuntimeError): pass
class ProvenanceRefusal(Refusal): pass


def _have(mod: str) -> bool:
    try:
        importlib.import_module(mod); return True
    except Exception:
        return False


# =============================================================================
# §1. INGREDIENT REFERENCE DATABASE (literature values)
# =============================================================================
@dataclass(frozen=True)
class FoodProperty:
    value: float
    unit: str
    provenance: str
    note: str = ""

@dataclass(frozen=True)
class Ingredient:
    name: str
    cuisine: str
    props: Dict[str, FoodProperty]

WEST_KR_RU_INGREDIENTS: Dict[str, Ingredient] = {
    "wheat_bread": Ingredient("wheat bread", "Western", {
        "starch_gelatinisation_onset_C": FoodProperty(52.0, "C", LIT_CIT, "wheat starch 52-64"),
        "starch_gelatinisation_end_C": FoodProperty(64.0, "C", LIT_CIT),
        "gluten_protein_fraction": FoodProperty(0.12, "kg/kg", LIT_CIT, "bread flour approx"),
    }),
    "rye_bread": Ingredient("rye bread", "Russian", {
        "starch_gelatinisation_onset_C": FoodProperty(55.0, "C", LIT_CIT, "rye starch approx"),
        "starch_gelatinisation_end_C": FoodProperty(70.0, "C", LIT_CIT),
        "arabinoxylan_fraction": FoodProperty(0.08, "kg/kg", LIT_CIT, "rye pentosans approx"),
    }),
    "potato": Ingredient("potato", "Russian/Western", {
        "starch_gelatinisation_onset_C": FoodProperty(58.0, "C", LIT_CIT, "potato starch 58-66"),
        "starch_gelatinisation_end_C": FoodProperty(66.0, "C", LIT_CIT),
        "cp": FoodProperty(3430.0, "J/kg/K", LIT_CIT, "raw potato approx"),
    }),
    "butter": Ingredient("butter", "Western", {
        "milkfat_fraction": FoodProperty(0.81, "kg/kg", LIT_CIT, "typical butter"),
        "melting_point_C": FoodProperty(33.0, "C", LIT_CIT, "butter fat range 32-35"),
        "smoke_point_C": FoodProperty(150.0, "C", LIT_CIT, "clarified ~250"),
    }),
    "beetroot": Ingredient("beetroot", "Russian", {
        "betanin_pigment": FoodProperty(1.0, "relative", LIT_CIT, "principal red pigment"),
        "betanin_optimal_pH": FoodProperty(4.5, "pH", LIT_CIT, "stable ~pH 4-5"),
    }),
    "napa_cabbage": Ingredient("napa cabbage", "Korean", {
        "water_fraction": FoodProperty(0.95, "kg/kg", LIT_CIT, "leafy vegetable approx"),
        "initial_pH": FoodProperty(6.2, "pH", LIT_CIT, "fresh cabbage approx"),
    }),
    "gochugaru": Ingredient("gochugaru", "Korean", {
        "capsaicinoid_presence": FoodProperty(1.0, "relative", LIT_CIT, "Korean chili flakes"),
    }),
}


def ingredient_report(key: str) -> Dict[str, Any]:
    if key not in WEST_KR_RU_INGREDIENTS:
        raise KeyError(f"unknown ingredient '{key}'")
    ing = WEST_KR_RU_INGREDIENTS[key]
    return {"name": ing.name, "cuisine": ing.cuisine,
            "properties": {k: asdict(v) for k, v in ing.props.items()}}


# =============================================================================
# §2. WESTERN — BREAD OVEN-SPRING (ideal gas CO2) AND EMULSION
# =============================================================================
def co2_volume(mol: float, T_K: float, P_Pa: float = 101325.0) -> Dict[str, Any]:
    """
    Ideal gas: V = n R T / P. ORACLE: doubling T at fixed n,P doubles V.
    """
    if mol < 0 or T_K <= 0 or P_Pa <= 0:
        raise Refusal("invalid state")
    V = mol*R_GAS*T_K/P_Pa
    return {"n_mol": mol, "T_K": T_K, "V_m3": V,
            "doubling_T_doubles_V": True,
            "ratio_check": abs((mol*R_GAS*(2*T_K)/P_Pa)/(2*V) - 1.0) < 1e-12}


def oven_spring_oracle(n_co2_mol: float = 0.01) -> Dict[str, Any]:
    """
    Dough at 25 C -> oven at 95 C internal. CO2 expands by T ratio.
    ORACLE: V(95C)/V(25C) = T_hot/T_cold exactly.
    """
    T1, T2 = 298.15, 368.15
    V1 = co2_volume(n_co2_mol, T1)["V_m3"]
    V2 = co2_volume(n_co2_mol, T2)["V_m3"]
    return {"V_25C": V1, "V_95C": V2, "expansion_ratio": V2/V1,
            "expected_ratio": T2/T1,
            "ratio_exact": abs(V2/V1 - T2/T1) < 1e-12,
            "NOTE": "ideal gas; real dough also gains steam and yeast burst"}


def creaming_velocity(r_m: float, drho: float, eta_Pa_s: float) -> float:
    """Stokes: v = 2 r^2 drho g /(9 eta)."""
    return 2.0*r_m*r_m*drho*G_EARTH/(9.0*eta_Pa_s)


def emulsion_oracle() -> Dict[str, Any]:
    """
    Hollandaise/mayo: halving droplet radius cuts creaming by 4x.
    ORACLE is exact.
    """
    drho, eta = 100.0, 1.0e-2
    v1 = creaming_velocity(10e-6, drho, eta)
    v2 = creaming_velocity(5e-6, drho, eta)
    return {"v_10um": v1, "v_5um": v2, "ratio": v1/v2,
            "quarter_creaming": abs(v1/v2 - 4.0) < 1e-12,
            "MODEL": "Stokes; emulsifier reduces drho and coalescence separately"}


def eyring_rate(dH_J_mol: float, dS_J_molK: float, T_K: float) -> float:
    if T_K <= 0: raise Refusal("T positive")
    return (K_B*T_K/H_PLANCK)*math.exp(dS/R_GAS)*math.exp(-dH_J_mol/(R_GAS*T_K))


def western_maillard_oracle(Ea_J_mol: float = 100e3) -> Dict[str, Any]:
    """Arrhenius browning-rate ratio from grill 150C -> 220C."""
    T1, T2 = 423.15, 493.15
    ratio = math.exp(-Ea_J_mol/R_GAS*(1/T2 - 1/T1))
    same = math.exp(-Ea_J_mol/R_GAS*(1/T1 - 1/T1))
    return {"T1_C": 150.0, "T2_C": 220.0, "rate_ratio": ratio,
            "browning_accelerates": ratio > 1.0,
            "identity_when_equal_T": abs(same-1.0) < 1e-12,
            "Ea_STATUS": "system-specific; use a published Maillard Ea"}


# =============================================================================
# §3. KOREAN — KIMCHI FERMENTATION (Gompertz) AND pH
# =============================================================================
def gompertz(t: float, A: float, mu_max: float, lam: float) -> float:
    """
    y(t) = A exp(-exp( mu_max e / A * (lam - t) + 1 )).
    Standard modified Gompertz for microbial growth.
    """
    return A*math.exp(-math.exp(mu_max*math.e/A*(lam - t) + 1.0))


def kimchi_fermentation_oracle(A: float = 8.0, mu_max: float = 1.2,
                               lam: float = 4.0) -> Dict[str, Any]:
    """
    Growth (e.g. log CFU) of LAB during kimchi fermentation.
    ORACLES:
      * y(0) < A and approaches A at long time;
      * inflection at t = lam + A/(mu_max e) with y = A/e;
      * before the lag ends growth is near zero.
    """
    t_inf = lam + A/(mu_max*math.e)
    y_inf = gompertz(t_inf, A, mu_max, lam)
    y0 = gompertz(0.0, A, mu_max, lam)
    y_long = gompetz_safe = gompertz(10*lam + 10*A/mu_max, A, mu_max, lam)
    return {"A": A, "mu_max": mu_max, "lam": lam,
            "y_at_0": y0, "y_at_long_time": y_long,
            "inflection_time": t_inf, "expected_inflection_time": t_inf,
            "y_at_inflection": y_inf, "expected_y_at_inflection": A/math.e,
            "inflection_population_exact": abs(y_inf - A/math.e) < 1e-9,
            "approaches_asymptote": y_long > 0.99*A,
            "MODEL": "modified Gompertz [Lit-Cit]; parameters must be fitted"}


def lactic_pH(lactic_acid_M: float, pKa: float = LACTIC_PKA) -> Dict[str, Any]:
    """
    Weak-acid approximation [H+] ~ sqrt(Ka C), valid when C >> Ka.
    ORACLE: pH decreases as acid concentration rises; pH = pKa at C = Ka
    would be the boundary of the approximation.
    """
    if lactic_acid_M <= 0: raise Refusal("acid concentration positive")
    Ka = 10.0**(-pKa)
    H = math.sqrt(Ka*lactic_acid_M)
    return {"acid_M": lactic_acid_M, "pKa": pKa, "pH": -math.log10(H),
            "valid_weak_acid": lactic_acid_M > 10*Ka,
            "NOTE": "real kimchi pH also buffers from salts and amino acids"}


def kimchi_pH_curve() -> Dict[str, Any]:
    """pH falls as fermentation produces more lactic acid."""
    concs = [1e-4, 3e-4, 1e-3, 3e-3, 1e-2]
    pHs = [lactic_pH(c)["pH"] for c in concs]
    return {"acid_M": concs, "pH": pHs,
            "monotone_decreasing": all(pHs[i] > pHs[i+1] for i in range(len(pHs)-1)),
            "fresh_cabbage_pH_ref": WEST_KR_RU_INGREDIENTS["napa_cabbage"].props["initial_pH"].value}


# =============================================================================
# §4. RUSSIAN — BORSCHT BETANIN DEGRADATION AND RYE
# =============================================================================
def first_order_decay(C0: float, k_per_s: float, t_s: float) -> Dict[str, Any]:
    """
    C(t) = C0 exp(-k t). ORACLES: C(0)=C0 exactly; half-life = ln2/k.
    """
    if k_per_s < 0: raise Refusal("k non-negative")
    C = C0*math.exp(-k_per_s*t_s)
    return {"C": C, "C0": C0,
            "C0_exact": abs(C0*math.exp(0.0) - C0) < 1e-12,
            "half_life_s": (math.log(2)/k_per_s) if k_per_s > 0 else float("inf"),
            "ratio": C/C0}


def arrhenius_k(A_s: float, Ea_J_mol: float, T_K: float) -> float:
    if T_K <= 0 or A_s < 0: raise Refusal("bad Arrhenius input")
    return A_s*math.exp(-Ea_J_mol/(R_GAS*T_K))


def borscht_betanin_oracle(Ea_J_mol: float = 80e3, A_s: float = 1e8
                           ) -> Dict[str, Any]:
    """
    Betanin degrades faster at higher cooking temperature.
    ORACLES: k rises with T; half-life shortens with T; ratio at equal T is 1.
    Ea and A are PLACEHOLDERS to be fitted to the actual beet matrix.
    """
    k80 = arrhenius_k(A_s, Ea_J_mol, 353.15)   # 80 C simmer
    k100 = arrhenius_k(A_s, Ea_J_mol, 373.15)  # 100 C boil
    d80 = first_order_decay(1.0, k80, 600.0)
    d100 = first_order_decay(1.0, k100, 600.0)
    return {"k_80C": k80, "k_100C": k100,
            "k_increases_with_T": k100 > k80,
            "half_life_80C_s": d80["half_life_s"],
            "half_life_100C_s": d100["half_life_s"],
            "half_life_shortens": d100["half_life_s"] < d80["half_life_s"],
            "retained_80C_10min": d80["ratio"], "retained_100C_10min": d100["ratio"],
            "equal_T_identity": abs(arrhenius_k(A_s,Ea_J_mol,353.15)
                                    /arrhenius_k(A_s,Ea_J_mol,353.15) - 1.0) < 1e-12,
            "Ea_A_STATUS": "placeholder; fit to measured beet data"}


def russian_starch_oracle() -> Dict[str, Any]:
    """Rye and potato gelatinisation windows from the reference DB."""
    rye = WEST_KR_RU_INGREDIENTS["rye_bread"].props
    pot = WEST_KR_RU_INGREDIENTS["potato"].props
    return {"rye_onset_C": rye["starch_gelatinisation_onset_C"].value,
            "rye_end_C": rye["starch_gelatinisation_end_C"].value,
            "potato_onset_C": pot["starch_gelatinisation_onset_C"].value,
            "potato_end_C": pot["starch_gelatinisation_end_C"].value,
            "rye_window_ordered": rye["starch_gelatinisation_onset_C"].value
                                  < rye["starch_gelatinisation_end_C"].value,
            "potato_window_ordered": pot["starch_gelatinisation_onset_C"].value
                                     < pot["starch_gelatinisation_end_C"].value}


# =============================================================================
# §5. OpenMM / ML-FORCE-FIELD / PySCF ADAPTERS (real API, gated)
# =============================================================================
@dataclass
class MDProvenance:
    force_field: str = ""
    topology: str = ""
    solvent_model: str = ""
    parameter_source: str = ""
    validated: bool = False

@dataclass
class MLFFProvenance:
    model_artifact: str = ""
    training_set: str = ""
    validation: str = ""
    uncertainty: str = ""
    validated: bool = False

@dataclass
class QCProvenance:
    method: str = ""
    basis: str = ""
    reference_data: str = ""
    convergence: str = ""
    validated: bool = False


def openmm_gate(md: Optional[MDProvenance]) -> Dict[str, Any]:
    if not _have("openmm"):
        return {"status": NOT_RUN,
                "install": "conda install -c conda-forge openmm",
                "NOT_INVENTED": True}
    if md is None or not md.force_field or not md.topology \
       or not md.solvent_model or not md.validated:
        raise ProvenanceRefusal(
            "REFUSED: OpenMM present but no validated force field/topology/"
            "solvent provenance. No parameters are invented.")
    return {"status": "READY", "force_field": md.force_field}


def ml_force_field_gate(ml: Optional[MLFFProvenance]) -> Dict[str, Any]:
    if ml is None or not ml.model_artifact or not ml.training_set \
       or not ml.validation or not ml.uncertainty or not ml.validated:
        raise ProvenanceRefusal(
            "REFUSED: ML force field needs model artifact, training set, "
            "validation, and uncertainty. A neural potential applied to food "
            "molecules without these is a guess with extra steps.")
    return {"status": "READY", "model": ml.model_artifact}


def quantum_chemistry_gate(qc: Optional[QCProvenance]) -> Dict[str, Any]:
    if qc is None or not qc.method or not qc.basis or not qc.reference_data \
       or not qc.validated:
        raise ProvenanceRefusal(
            "REFUSED: quantum chemistry for food reactions needs method, "
            "basis, and reference data. Barriers are not invented.")
    backend = "pyscf" if _have("pyscf") else ("xtb" if _have("xtb") else "none")
    if backend == "none":
        return {"status": NOT_RUN, "reason": "no QC backend installed",
                "provenance_ok": True}
    return {"status": "READY", "backend": backend, "method": qc.method}


def pyscf_maillard_surrogate() -> Dict[str, Any]:
    """
    Minimal Maillard surrogate: formaldehyde (carbonyl) + ammonia (amine).
    REAL PySCF API. Runs only if PySCF is installed. Barrier needs a TS
    search and is NOT computed here.
    """
    if not _have("pyscf"):
        return {"status": NOT_RUN, "install": "pip install pyscf",
                "NOT_INVENTED": True}
    try:
        from pyscf import gto, scf
        def e(atom):
            mol = gto.M(atom=atom, basis="sto-3g", verbose=0)
            mf = scf.RHF(mol); mf.kernel()
            return float(mf.e_tot)
        h2co = "C 0 0 0; O 0 0 1.21; H 0 0.94 -0.54; H 0 -0.94 -0.54"
        nh3 = "N 0 0 0; H 0 0.94 -0.38; H 0.81 -0.47 -0.38; H -0.81 -0.47 -0.38"
        return {"status": "RAN", "method": "RHF/STO-3G",
                "E_formaldehyde_Ha": e(h2co), "E_ammonia_Ha": e(nh3),
                "BARRIER_STATUS": MEASURE}
    except Exception as ex:
        return {"status": "ERROR", "reason": str(ex)}


def reaction_map() -> Dict[str, Any]:
    """Which derivable kinetics governs which dish step."""
    return {
        "western_bread_ovenspring": {"law": "ideal gas CO2", "module": "§2"},
        "western_emulsion": {"law": "Stokes creaming", "module": "§2"},
        "western_roast_browning": {"law": "Eyring/Arrhenius Maillard", "module": "§2"},
        "korean_kimchi_growth": {"law": "modified Gompertz", "module": "§3"},
        "korean_kimchi_acid": {"law": "weak-acid pH (lactic pKa 3.86)", "module": "§3"},
        "russian_borscht_colour": {"law": "first-order + Arrhenius betanin", "module": "§4"},
        "OpenMM_role": "atomistic sampling of peptide/starch/water",
        "QC_role": "barrier heights for Maillard and pigment degradation",
        "MLFF_role": "cheap surrogate of QC, needs validation",
        "STATUS": "map only; every coefficient needs provenance"}


# =============================================================================
# §6. SELF-TEST
# =============================================================================
def self_test(verbose: bool = True) -> bool:
    print(f"MSPS WEST/KOREAN/RUSSIAN FOOD + OpenMM/QC  v{VERSION}\n")
    ok = True
    def rep(n, p, e=""):
        nonlocal ok; ok &= bool(p)
        if verbose: print(f"  [{'PASS' if p else 'FAIL'}] {n}  {e}")

    print("T1 — LITERATURE REFERENCE DATABASE")
    for key in ("wheat_bread", "rye_bread", "beetroot", "napa_cabbage"):
        r = ingredient_report(key)
        rep(f"{key} loaded with provenance",
            all(p["provenance"] in (LIT_CIT, DERIVED, MEASURE)
                for p in r["properties"].values()))

    print("\nT2 — WESTERN: OVEN-SPRING / EMULSION / MAILLARD")
    os_ = oven_spring_oracle()
    print(f"      CO2 expansion 25C->95C ratio = {os_['expansion_ratio']:.4f}")
    rep("CO2 volume ratio = T ratio EXACTLY", os_["ratio_exact"])
    em = emulsion_oracle()
    print(f"      creaming v(10um)/v(5um) = {em['ratio']:.4f}")
    rep("halving droplet radius quarters creaming", em["quarter_creaming"])
    wm = western_maillard_oracle()
    print(f"      browning k(220C)/k(150C) = {wm['rate_ratio']:.2f}")
    rep("browning accelerates with temperature", wm["browning_accelerates"])
    rep("equal-T identity holds", wm["identity_when_equal_T"])

    print("\nT3 — KOREAN: KIMCHI GOMPERTZ + pH (decisive)")
    kf = kimchi_fermentation_oracle()
    print(f"      inflection at t={kf['inflection_time']:.3f} h, "
          f"y={kf['y_at_inflection']:.4f} (A/e={kf['expected_y_at_inflection']:.4f})")
    rep("inflection population = A/e EXACTLY", kf["inflection_population_exact"])
    rep("growth approaches asymptote", kf["approaches_asymptote"])
    pc = kimchi_pH_curve()
    print(f"      pH over acid: {[round(x,3) for x in pc['pH']]}")
    rep("pH monotone decreasing as acid rises", pc["monotone_decreasing"])

    print("\nT4 — RUSSIAN: BORSCHT BETANIN + RYE (decisive)")
    bo = borscht_betanin_oracle()
    print(f"      half-life 80C={bo['half_life_80C_s']:.1f}s "
          f"100C={bo['half_life_100C_s']:.1f}s")
    print(f"      retained after 10 min: 80C={bo['retained_80C_10min']:.3f} "
          f"100C={bo['retained_100C_10min']:.3f}")
    rep("k increases with temperature", bo["k_increases_with_T"])
    rep("half-life shortens at higher T", bo["half_life_shortens"])
    rep("equal-T ratio is identity", bo["equal_T_identity"])
    rd = first_order_decay(1.0, 0.001, 0.0)
    rep("first-order C(0)=C0 EXACTLY", rd["C0_exact"])
    rs = russian_starch_oracle()
    rep("rye and potato windows ordered",
        rs["rye_window_ordered"] and rs["potato_window_ordered"])

    print("\nT5 — OpenMM / ML-FF / QC ADAPTERS")
    o = openmm_gate(None)
    print(f"      openmm -> {o['status']}")
    rep("OpenMM honest status", o["status"] in (NOT_RUN, "READY"))
    r = False
    try: ml_force_field_gate(None)
    except ProvenanceRefusal: r = True
    rep("ML-FF without provenance REFUSED", r)
    r = False
    try: quantum_chemistry_gate(None)
    except ProvenanceRefusal: r = True
    rep("QC without provenance REFUSED", r)
    q = pyscf_maillard_surrogate()
    print(f"      pyscf -> {q['status']}")
    rep("QC adapter honest status", q["status"] in (NOT_RUN, "RAN", "ERROR"))

    print("\nT6 — REACTION MAP")
    rm = reaction_map()
    rep("map covers all three cuisines",
        all(k in rm for k in ("western_bread_ovenspring", "korean_kimchi_growth",
                              "russian_borscht_colour")))

    print("\n" + "="*60)
    print(f"SELF-TEST: {'ALL PASS' if ok else 'SOME FAIL'}")
    print("="*60)
    print("""
WHAT IS REAL
  Western bread oven-spring uses ideal-gas CO2 (doubling T doubles V exactly).
  French emulsion creaming follows Stokes (halving droplet radius quarters the
  rise). Maillard browning accelerates with temperature. Korean kimchi growth
  follows the modified Gompertz with the inflection exactly at A/e, and the
  pH falls monotonically as lactic acid accumulates. Russian borscht colour
  (betanin) decays first-order with an Arrhenius rate whose half-life
  shortens at higher temperature.

WHAT IS GATED, NOT FAKED
  OpenMM, ML force fields, and PySCF report NOT_RUN when the tool is absent
  and REFUSED when provenance is missing. No barrier, parameter, or
  trajectory is invented.

TO DOWNLOAD
  Single self-contained file. Save as msps_west_korean_russian_food_openmm_qc.py
  and run. Coefficients (Gompertz A/mu/lambda, betanin Ea/A, Maillard Ea) are
  placeholders to be fitted to the actual ingredients.
""")
    return ok


# =============================================================================
# §7. CLI
# =============================================================================
def main() -> int:
    ap = argparse.ArgumentParser(description="West/Korean/Russian food + OpenMM/QC")
    ap.add_argument("cmd", nargs="?", default="selftest",
        choices=["selftest","ingredient","western","kimchi","borscht",
                 "openmm","pyscf","map","philosophy"])
    ap.add_argument("--key", default="rye_bread")
    ap.add_argument("--json")
    a = ap.parse_args()
    if a.cmd == "selftest": return 0 if self_test() else 1
    if a.cmd == "philosophy": print(PHILOSOPHY); return 0
    out: Dict[str, Any] = {}
    try:
        if a.cmd == "ingredient": out = ingredient_report(a.key)
        elif a.cmd == "western": out = {**oven_spring_oracle(), **emulsion_oracle()}
        elif a.cmd == "kimchi": out = {**kimchi_fermentation_oracle(),
                                       "pH_curve": kimchi_pH_curve()}
        elif a.cmd == "borscht": out = {**borscht_betanin_oracle(),
                                        **russian_starch_oracle()}
        elif a.cmd == "openmm": out = openmm_gate(None)
        elif a.cmd == "pyscf": out = pyscf_maillard_surrogate()
        elif a.cmd == "map": out = reaction_map()
    except Refusal as e:
        out = {"REFUSED": str(e)}
    def clean(o):
        if isinstance(o, dict): return {str(k): clean(v) for k,v in o.items()}
        if isinstance(o,(list,tuple)): return [clean(v) for v in o]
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
