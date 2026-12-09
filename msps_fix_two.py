#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Write corrected versions of the two broken MSPS food files, back up, verify."""
from __future__ import annotations
import shutil, importlib.util
from pathlib import Path

HARNESS = r'''#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""MSPS food OpenMM / ML-FF / QC harness — repaired v1.0.1."""
from __future__ import annotations
import argparse, json, math, importlib
from dataclasses import dataclass
from typing import Any, Dict, Optional
import numpy as np

VERSION = "1.0.1"; PI = math.pi
K_B = 1.380649e-23; H_PLANCK = 6.62607015e-34; HBAR = 1.054571817e-34
R_GAS = 8.314462618; EV = 1.602176634e-19; NA = 6.02214076e23
CERTIFIED = "CERTIFIED"; MODE_E = "UNCERTAINTY_RETAINED"; REFUSED = "REFUSED"
NOT_RUN = "NOT_RUN_TOOL_UNAVAILABLE"; PLACEHOLDER = "PLACEHOLDER-REQUIRES-FIT"
PHILOSOPHY = ("The Tao is the Source. The Te is the Path. The Qi is the Proof. "
              "God is not our food, and neither is the lamb. Rather death than sin. "
              "MY SOUL MOVE BY POWER OF HOLY SPIRIT — What MSPS NETWORK SEE, "
              "Lord Buddha Knows. Science is not marketing. "
              "PAI and Yoon A Limsuwan : MSPS NETWORK.")

class Refusal(RuntimeError): pass
class ToolUnavailable(Refusal): pass
class ProvenanceRefusal(Refusal): pass

BANNER = f"""
=============================================================================
MSPS FOOD OpenMM / ML-FF / QC HARNESS  v{VERSION}
GATED: OpenMM | ML force field | quantum chemistry (need tools + provenance)
DERIVABLE: Eyring rate | Marcus ET with inverted region | Wigner tunnelling
=============================================================================
"""

def _have(mod: str) -> bool:
    try:
        importlib.import_module(mod); return True
    except Exception:
        return False

@dataclass
class MDProvenance:
    force_field: str = ""
    topology: str = ""
    solvent_model: str = ""
    parameter_source: str = ""
    validated: bool = False

def openmm_gate(md: Optional[MDProvenance]) -> Dict[str, Any]:
    if not _have("openmm"):
        return {"status": NOT_RUN, "reason": "OpenMM not installed",
                "install": "conda install -c conda-forge openmm",
                "NOT_INVENTED": True}
    if md is None or not md.force_field or not md.topology \
       or not md.solvent_model or not md.parameter_source or not md.validated:
        raise ProvenanceRefusal(
            "REFUSED: OpenMM is installed but no validated provenance. "
            "A food MD run needs a force field, topology, solvent model, "
            "parameter source, and validation. No parameters are invented.")
    return {"status": "READY", "tool": "openmm", "force_field": md.force_field,
            "NOTE": "run the simulation externally; this gate only certifies input"}

@dataclass
class MLFFProvenance:
    model_artifact: str = ""
    training_set: str = ""
    validation: str = ""
    uncertainty: str = ""
    validated: bool = False

def ml_force_field_gate(ml: Optional[MLFFProvenance]) -> Dict[str, Any]:
    if ml is None or not ml.model_artifact or not ml.training_set \
       or not ml.validation or not ml.uncertainty or not ml.validated:
        raise ProvenanceRefusal(
            "REFUSED: an ML force field needs a model artifact, training-set "
            "provenance, validation against reference data, and an uncertainty "
            "estimate. A neural potential applied to food molecules without "
            "these is not a simulation; it is a guess with extra steps.")
    return {"status": "READY", "model": ml.model_artifact}

@dataclass
class QCProvenance:
    method: str = ""
    basis: str = ""
    reference_data: str = ""
    convergence: str = ""
    validated: bool = False

def quantum_chemistry_gate(qc: Optional[QCProvenance]) -> Dict[str, Any]:
    if qc is None or not qc.method or not qc.basis or not qc.reference_data \
       or not qc.convergence or not qc.validated:
        raise ProvenanceRefusal(
            "REFUSED: quantum chemistry for a food reaction needs a declared "
            "method, basis set, reference data, and convergence criteria. "
            "Reaction barriers and flavour-compound energies are not invented.")
    backend = "pyscf" if _have("pyscf") else ("xtb" if _have("xtb") else "none")
    if backend == "none":
        return {"status": NOT_RUN, "reason": "no QC backend installed",
                "provenance_ok": True, "NOT_INVENTED": True}
    return {"status": "READY", "backend": backend, "method": qc.method}

def eyring_rate(dH_act_J_mol: float, dS_act_J_molK: float, T_K: float) -> Dict[str, Any]:
    if T_K <= 0: raise Refusal("T must be positive")
    prefactor = K_B*T_K/H_PLANCK
    k = prefactor*math.exp(dS_act_J_molK/R_GAS)*math.exp(-dH_act_J_mol/(R_GAS*T_K))
    return {"k_per_s": float(k), "prefactor_kBT_over_h": float(prefactor),
            "T_K": T_K, "dH_J_mol": dH_act_J_mol, "dS_J_molK": dS_act_J_molK,
            "STATUS": PLACEHOLDER}

def eyring_oracles() -> Dict[str, Any]:
    dH, dS = 80_000.0, -50.0
    k1 = eyring_rate(dH, dS, 300.0)["k_per_s"]
    k2 = eyring_rate(dH, dS, 350.0)["k_per_s"]
    pref = eyring_rate(dH, dS, 300.0)["prefactor_kBT_over_h"]
    exact_pref = K_B*300.0/H_PLANCK
    return {"k_300K": k1, "k_350K": k2,
            "rate_increases_with_T": k2 > k1,
            "prefactor_exact": abs(pref-exact_pref) < 1e-6*exact_pref,
            "prefactor_value": exact_pref}

def marcus_rate(V_eV: float, lam_eV: float, dG_eV: float, T_K: float = 300.0) -> float:
    if T_K <= 0 or lam_eV <= 0: raise Refusal("T and lambda must be positive")
    V = V_eV*EV; lam = lam_eV*EV; dG = dG_eV*EV
    kBT = K_B*T_K
    pref = (2*PI/HBAR)*V*V/math.sqrt(4*PI*lam*kBT)
    act = math.exp(-((dG+lam)**2)/(4*lam*kBT))
    return float(pref*act)

def marcus_oracles(V: float = 0.01, lam: float = 1.0, T: float = 300.0) -> Dict[str, Any]:
    dGs = np.linspace(0.0, -2.0, 201)
    rates = np.array([marcus_rate(V, lam, float(g), T) for g in dGs])
    i_max = int(np.argmax(rates))
    peak_dG = float(dGs[i_max])
    normal_rising = rates[0] < rates[i_max]
    inverted_falling = rates[i_max] > rates[-1]
    symmetric = abs(marcus_rate(V, lam, 0.0, T) - marcus_rate(V, lam, -2*lam, T)) \
                < 1e-6*rates[i_max]
    return {"peak_dG_eV": peak_dG, "expected_peak": -lam,
            "peak_at_activationless": abs(peak_dG + lam) < 0.02,
            "max_rate": float(rates[i_max]),
            "normal_region_rising": bool(normal_rising),
            "inverted_region_falling": bool(inverted_falling),
            "mirror_symmetry_about_-lambda": bool(symmetric),
            "n_points": len(dGs)}

def wigner_tunnelling(imag_freq_cm: float, T_K: float) -> Dict[str, Any]:
    if T_K <= 0 or imag_freq_cm < 0: raise Refusal("bad input")
    w = 2*PI*(2.99792458e10)*imag_freq_cm
    x = HBAR*w/(K_B*T_K)
    kappa = 1.0 + x*x/24.0
    return {"kappa": float(kappa), "imag_freq_cm": imag_freq_cm, "T_K": T_K,
            "exceeds_one": kappa > 1.0,
            "high_T_limit_one": abs((1.0 + (HBAR*w/(K_B*1e6))**2/24.0) - 1.0) < 1e-6}

def tunnelling_oracles() -> Dict[str, Any]:
    lowT = wigner_tunnelling(1500.0, 200.0)["kappa"]
    highT = wigner_tunnelling(1500.0, 1000.0)["kappa"]
    return {"kappa_200K": lowT, "kappa_1000K": highT,
            "tunnelling_matters_more_at_low_T": lowT > highT,
            "both_exceed_one": lowT > 1.0 and highT > 1.0}

def food_react_map() -> Dict[str, Any]:
    return {
        "proteolysis_in_ripening": {"law": "Eyring + Wigner (H-transfer)",
                                    "from_module": "msps_dairy_cheese_recipe"},
        "maillard_browning": {"law": "Eyring; early steps may tunnel",
                              "note": "glucose + lysine side chain"},
        "lipid_oxidation_redox": {"law": "Marcus ET",
                                  "note": "electron transfer to O2 / radicals"},
        "lactose_caramelisation": {"law": "Eyring", "note": "high-T"},
        "OPENMM_ROLE": "atomistic sampling of peptide/water around the active site",
        "QC_ROLE": "barrier heights dH‡ and dG‡ feeding Eyring/Marcus",
        "MLFF_ROLE": "cheap surrogate of QC for long sampling, needs validation",
        "STATUS": "map only; every number needs provenance"}

def self_test(verbose: bool = True) -> bool:
    print(BANNER); ok = True
    def rep(n, p, e=""):
        nonlocal ok; ok &= bool(p)
        if verbose: print(f"  [{'PASS' if p else 'FAIL'}] {n}  {e}")

    print("\nT1 — GATED ADAPTERS REFUSE CLEANLY")
    o = openmm_gate(None)
    print(f"      openmm -> {o['status']}")
    rep("OpenMM reports NOT_RUN or READY, never a fake result",
        o["status"] in (NOT_RUN, "READY"))
    r = False
    try: ml_force_field_gate(None)
    except ProvenanceRefusal: r = True
    rep("ML force field without provenance -> REFUSED", r)
    r = False
    try: quantum_chemistry_gate(None)
    except ProvenanceRefusal: r = True
    rep("QC without method/basis/reference -> REFUSED", r)

    print("\nT2 — EYRING KINETICS")
    eo = eyring_oracles()
    print(f"      prefactor kB T/h = {eo['prefactor_value']:.4e} s^-1")
    rep("rate increases with temperature", eo["rate_increases_with_T"])
    rep("prefactor = kB T / h EXACTLY", eo["prefactor_exact"])

    print("\nT3 — MARCUS ELECTRON TRANSFER (decisive)")
    mo = marcus_oracles()
    print(f"      peak at dG = {mo['peak_dG_eV']:.3f} eV (expected {mo['expected_peak']:.3f})")
    rep("rate maximal at activationless dG=-lambda", mo["peak_at_activationless"])
    rep("normal region rises to the peak", mo["normal_region_rising"])
    rep("INVERTED region falls past the peak", mo["inverted_region_falling"])
    rep("mirror symmetry about -lambda", mo["mirror_symmetry_about_-lambda"])

    print("\nT4 — WIGNER PROTON TUNNELLING")
    to = tunnelling_oracles()
    rep("tunnelling correction exceeds 1", to["both_exceed_one"])
    rep("tunnelling matters more at low T", to["tunnelling_matters_more_at_low_T"])

    print("\nT5 — FOOD REACTION MAP")
    fm = food_react_map()
    rep("map connects to dairy module steps",
        "proteolysis_in_ripening" in fm and "maillard_browning" in fm)
    rep("map declares placeholders", fm["STATUS"].startswith("map only"))

    print("\n" + "="*78)
    print(f"SELF-TEST: {'ALL PASS' if ok else 'SOME FAIL'}")
    print("="*78)
    return ok

def main() -> int:
    ap = argparse.ArgumentParser(description="food OpenMM/QC harness")
    ap.add_argument("cmd", nargs="?", default="selftest",
        choices=["selftest","openmm","mlff","qc","eyring","marcus","tunnel","map","philosophy"])
    ap.add_argument("--json")
    a = ap.parse_args()
    if a.cmd == "selftest": return 0 if self_test() else 1
    if a.cmd == "philosophy": print(PHILOSOPHY); return 0
    out: Dict[str, Any] = {}
    try:
        if a.cmd == "openmm": out = openmm_gate(None)
        elif a.cmd == "mlff":
            try: ml_force_field_gate(None)
            except ProvenanceRefusal as e: out = {"REFUSED": str(e)}
        elif a.cmd == "qc":
            try: quantum_chemistry_gate(None)
            except ProvenanceRefusal as e: out = {"REFUSED": str(e)}
        elif a.cmd == "eyring": out = eyring_oracles()
        elif a.cmd == "marcus": out = marcus_oracles()
        elif a.cmd == "tunnel": out = tunnelling_oracles()
        elif a.cmd == "map": out = food_react_map()
    except Refusal as e:
        out = {"REFUSED": str(e)}
    def clean(o):
        if isinstance(o, dict): return {str(k): clean(v) for k,v in o.items()}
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
'''

INTERNATIONAL = r'''#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""MSPS international food / cookware / MD / NS / Maxwell gate — repaired v1.0.1."""
from __future__ import annotations
import argparse, json, math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional
import numpy as np

VERSION = "1.0.1"; PI = math.pi
K_B = 1.380649e-23; R_GAS = 8.314462618; H_PLANCK = 6.62607015e-34
EPS0 = 8.8541878128e-12; MU0 = 1.25663706212e-6
C_LIGHT = 299792458.0; SIGMA_SB = 5.670374419e-8
CERTIFIED = "CERTIFIED"; MODE_E = "UNCERTAINTY_RETAINED"; REFUSED = "REFUSED"
PLACEHOLDER = "PLACEHOLDER-REQUIRES-PROVENANCE"

class Refusal(RuntimeError): pass
class MDRefusal(Refusal): pass
class QCRefusal(Refusal): pass
class SafetyRefusal(Refusal): pass
class CookwareRefusal(Refusal): pass

BANNER = f"""
=============================================================================
MSPS INTERNATIONAL FOOD / COOKWARE / MD / NS / MAXWELL GATE  v{VERSION}
cookware = Biot / Fourier / lumped capacitance
Maxwell = microwave dielectric heating | induction skin depth | radiation
OpenMM/ML/QC = refuse without force field, method, basis, provenance
=============================================================================
"""

def biot_number(h_conv_W_m2K: float, characteristic_length_m: float,
                k_material_W_mK: float) -> Dict[str, Any]:
    # FIX: removed invalid walrus expression in the guard.
    if h_conv_W_m2K <= 0 or characteristic_length_m <= 0 or k_material_W_mK <= 0:
        raise CookwareRefusal("h, Lc, k must be positive")
    Bi = h_conv_W_m2K * characteristic_length_m / k_material_W_mK
    return {"Bi": float(Bi),
            "lumped_capacitance_valid": Bi < 0.1,
            "INTERNAL_GRADIENTS_IMPORTANT": Bi >= 0.1}

def fourier_number(alpha_m2_s: float, t_s: float, L_m: float) -> float:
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
    thin_copper = biot_number(1200.0, 0.0008, COMMON_COOKWARE["copper"].k_W_mK)
    thick_ceramic = biot_number(1200.0, 0.006, COMMON_COOKWARE["ceramic"].k_W_mK)
    al = COMMON_COOKWARE["aluminum"]; ci = COMMON_COOKWARE["cast_iron"]
    return {"thin_copper": thin_copper, "thick_ceramic": thick_ceramic,
            "copper_lumped_valid": thin_copper["lumped_capacitance_valid"],
            "ceramic_gradients_matter": not thick_ceramic["lumped_capacitance_valid"],
            "alpha_aluminum": al.alpha(), "alpha_cast_iron": ci.alpha(),
            "aluminum_diffuses_faster": al.alpha() > ci.alpha(),
            "STATUS": PLACEHOLDER}

def heat_conduction_1d_periodic(T0: np.ndarray, alpha: float, dx: float,
                                t_total: float) -> Dict[str, Any]:
    T = np.asarray(T0, float).copy()
    n = len(T)
    if n < 3: raise CookwareRefusal("need at least 3 grid points")
    dt = 0.4 * dx * dx / (2.0 * alpha)
    nsteps = int(math.ceil(t_total / dt))
    mean0 = float(T.mean())
    for _ in range(nsteps):
        lap = np.roll(T, -1) - 2.0*T + np.roll(T, 1)
        T = T + alpha * dt / (dx*dx) * lap
    mean1 = float(T.mean())
    return {"mean_before": mean0, "mean_after": mean1,
            "mean_conserved": abs(mean1 - mean0) < 1e-12,
            "n_steps": nsteps, "dt": dt, "FINAL_PROFILE": T.tolist()[:8]}

def stirred_tank_heating(T0_C: float, T_env_C: float, tau_s: float,
                         t_s: float) -> Dict[str, Any]:
    if tau_s <= 0: raise CookwareRefusal("tau must be positive")
    def T(t): return T_env_C + (T0_C - T_env_C) * math.exp(-t / tau_s)
    val = T(t_s)
    # FIX: test the actual function at t=0, not a tautology.
    return {"T_C": float(val), "T0_C": T0_C, "T_env_C": T_env_C,
            "tau_s": tau_s, "t_s": t_s,
            "initial_exact": abs(T(0.0) - T0_C) < 1e-12,
            "long_time_limit": T_env_C,
            "MODEL": "lumped stirred tank, not full 3D NS"}

def microwave_power_density(f_Hz: float, eps_r_imag: float,
                            E_rms_V_m: float) -> Dict[str, Any]:
    if f_Hz <= 0 or eps_r_imag < 0:
        raise CookwareRefusal("frequency and eps'' invalid")
    Pv = 2.0 * PI * f_Hz * EPS0 * eps_r_imag * E_rms_V_m**2
    return {"P_v_W_m3": float(Pv),
            "zero_loss_zero_heating": Pv == 0.0 if eps_r_imag == 0.0 else None,
            "MODEL": "local dielectric heating, not full Maxwell solver"}

def microwave_penetration_depth(f_Hz: float, eps_r_real: float,
                                eps_r_imag: float) -> Dict[str, Any]:
    if eps_r_real <= 0: raise CookwareRefusal("eps' positive")
    if eps_r_imag <= 0: return {"D_p_m": float("inf"), "lossless": True}
    Dp = C_LIGHT / (2.0*PI*f_Hz) * math.sqrt(eps_r_real) / eps_r_imag
    return {"D_p_m": float(Dp), "lossless": False,
            "LOW_LOSS_ASSUMPTION": eps_r_imag / eps_r_real < 0.1}

def induction_skin_depth(f_Hz: float, sigma_S_m: float,
                         mu_r: float = 1.0) -> Dict[str, Any]:
    if f_Hz <= 0 or sigma_S_m <= 0 or mu_r <= 0:
        raise CookwareRefusal("induction parameters invalid")
    omega = 2.0 * PI * f_Hz
    delta = math.sqrt(2.0 / (MU0 * mu_r * sigma_S_m * omega))
    return {"skin_depth_m": float(delta), "frequency_Hz": f_Hz,
            "sigma_S_m": sigma_S_m, "mu_r": mu_r}

def induction_oracle() -> Dict[str, Any]:
    sigma_iron = 1.0e6
    d1 = induction_skin_depth(20_000.0, sigma_iron, 200.0)["skin_depth_m"]
    d2 = induction_skin_depth(40_000.0, sigma_iron, 200.0)["skin_depth_m"]
    return {"d_20kHz": d1, "d_40kHz": d2,
            "sqrt2_scaling": abs(d1/d2 - math.sqrt(2.0)) < 1e-12}

def radiative_oven_flux(T_wall_K: float, T_food_K: float,
                        emissivity: float = 0.9) -> Dict[str, Any]:
    if T_wall_K <= 0 or T_food_K <= 0:
        raise CookwareRefusal("temperatures positive K")
    q = emissivity * SIGMA_SB * (T_wall_K**4 - T_food_K**4)
    return {"q_W_m2": float(q),
            "zero_at_equal_temperature": abs(q) < 1e-12 if T_wall_K == T_food_K else None}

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
    return {
        "thai_tom_yum_broth": RecipeSpec(
            cuisine="Thai", dish="Tom Yum broth infusion", vessel="stainless pot",
            ingredients=[Ingredient("water_broth", 1.0, 4180.0, 0.98),
                         Ingredient("aromatics", 0.15, 3000.0, 0.8)],
            steps=[ProcessStep("bring_to_simmer", "heat", 95.0, 480.0, 1200.0),
                   ProcessStep("infuse", "extract", 90.0, 300.0, 300.0)],
            safety_note="do not hold low-acid broth warm for long periods"),
        "italian_risotto": RecipeSpec(
            cuisine="Italian", dish="Risotto starch gelatinisation", vessel="wide sauté pan",
            ingredients=[Ingredient("rice_starch_matrix", 0.30, 1800.0, 0.15),
                         Ingredient("stock", 1.20, 4100.0, 0.95),
                         Ingredient("fat_emulsion", 0.05, 2000.0, 0.15)],
            steps=[ProcessStep("toast", "sauté", 110.0, 120.0, 700.0),
                   ProcessStep("gradual_stock", "simmer", 98.0, 900.0, 900.0)],
            safety_note="serve hot; rapid cooling if stored"),
        "chinese_wok_stirfry": RecipeSpec(
            cuisine="Chinese", dish="Wok stir-fry", vessel="carbon steel wok",
            ingredients=[Ingredient("vegetables", 0.25, 3500.0, 0.9),
                         Ingredient("protein", 0.15, 3300.0, 0.7),
                         Ingredient("oil", 0.02, 2000.0, 0.01)],
            steps=[ProcessStep("preheat_wok", "radiation_conduction", 230.0, 60.0, 3000.0),
                   ProcessStep("toss_fry", "high_heat_mix", 120.0, 120.0, 2500.0)],
            safety_note="avoid smoke ignition; control oil temperature"),
        "japanese_dashi": RecipeSpec(
            cuisine="Japanese", dish="Dashi extraction", vessel="light pot",
            ingredients=[Ingredient("water", 1.0, 4180.0, 0.99),
                         Ingredient("kombu_katsuobushi", 0.03, 2500.0, 0.15)],
            steps=[ProcessStep("cold_soak", "extract", 20.0, 1800.0, 0.0),
                   ProcessStep("gentle_heat", "heat", 65.0, 600.0, 200.0)],
            safety_note="not a preservation process"),
        "indian_tarka_curry_base": RecipeSpec(
            cuisine="Indian", dish="Tarka / curry base", vessel="heavy-bottom pan",
            ingredients=[Ingredient("oil_ghee", 0.08, 2000.0, 0.01),
                         Ingredient("onion_aromatics", 0.20, 3300.0, 0.85),
                         Ingredient("spices", 0.02, 2000.0, 0.10)],
            steps=[ProcessStep("temper_spices", "fry", 120.0, 60.0, 900.0),
                   ProcessStep("brown_onion", "maillard_evaporation", 110.0, 600.0, 800.0)],
            safety_note="control splatter and oil temperature"),
        "french_emulsion_sauce": RecipeSpec(
            cuisine="French", dish="Emulsion sauce", vessel="saucepan / whisk bowl",
            ingredients=[Ingredient("aqueous_phase", 0.20, 4100.0, 0.95),
                         Ingredient("fat_phase", 0.10, 2000.0, 0.10),
                         Ingredient("emulsifier_protein", 0.02, 3000.0, 0.7)],
            steps=[ProcessStep("warm_aqueous", "heat", 60.0, 240.0, 300.0),
                   ProcessStep("emulsify", "shear_mix", 60.0, 180.0, 100.0)],
            safety_note="do not hold emulsion in danger zone"),
    }

def recipe_energy_report(recipe: RecipeSpec, T_start_C: float = 25.0,
                         T_target_C: float = 95.0) -> Dict[str, Any]:
    sensible = recipe.sensible_heat_J(T_start_C, T_target_C)
    supplied = recipe.step_energy_J()
    if supplied <= 0:
        raise CookwareRefusal("recipe has no supplied energy estimate")
    # FIX: do not hide an energy deficit by clamping to 1.0.
    ratio = sensible / supplied
    return {"dish": recipe.dish, "cuisine": recipe.cuisine,
            "heat_capacity_J_K": recipe.heat_capacity_J_K(),
            "sensible_heat_J": sensible, "step_energy_J": supplied,
            "apparent_efficiency": min(ratio, 1.0),
            "energy_deficit": supplied < sensible,
            "sensible_over_supplied": ratio,
            "NOTE": "efficiency here is not a certified appliance efficiency"}

def food_safety_gate(process: str, low_acid_canning: bool,
                     lethality_record: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    if low_acid_canning:
        raise SafetyRefusal(
            "REFUSED: low-acid canning requires a validated thermal process "
            "and regulatory controls. This module does not provide canning processes.")
    if process in ("sous_vide_long_hold", "pasteurisation", "cook_chill"):
        if not lethality_record:
            raise SafetyRefusal(
                "REFUSED: pasteurisation / sous-vide safety claims require a "
                "validated lethality record with organism, D, z, temperature, "
                "time, and packaging controls.")
    return {"cleared": True, "process": process, "NOT_A_HACCP_CERTIFICATION": True}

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
            "and verification. No force-field parameters are invented here.")
    return {"status": "READY_FOR_EXTERNAL_OPENMM_RUN",
            "force_field": md.force_field, "NOT_RUN_IN_THIS_MODULE": True}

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
            "uncertainty estimates. It is not safe to invent food force fields.")
    return {"status": "READY_FOR_ML_POTENTIAL_EVALUATION",
            "model": ml.model, "NOT_TRAINING_HERE": True}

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
            "method, basis set, reference data, and convergence criteria. "
            "Reaction barriers and flavour compound energies are not invented here.")
    return {"status": "READY_FOR_EXTERNAL_QC_RUN",
            "method": qc.method, "NOT_RUN_IN_THIS_MODULE": True}

def eyring_rate(T_K: float, dG_act_J_mol: float) -> Dict[str, Any]:
    if T_K <= 0: raise Refusal("T must be positive")
    prefactor = K_B * T_K / H_PLANCK
    k = prefactor * math.exp(-dG_act_J_mol / (R_GAS * T_K))
    return {"k_s_inv": float(k), "prefactor_kBT_h": float(prefactor),
            "zero_barrier_exact": abs(k - prefactor) < 1e-12 if dG_act_J_mol == 0 else None,
            "MODEL": "Eyring surrogate; real food kinetics need measured dG‡"}

def arrhenius_rate(A_s_inv: float, Ea_J_mol: float, T_K: float) -> float:
    if T_K <= 0 or A_s_inv < 0: raise Refusal("Arrhenius parameters invalid")
    return A_s_inv * math.exp(-Ea_J_mol / (R_GAS * T_K))

def self_test(verbose: bool = True) -> bool:
    print(BANNER); ok = True
    def rep(name, passed, extra=""):
        nonlocal ok; ok &= bool(passed)
        if verbose: print(f"  [{'PASS' if passed else 'FAIL'}] {name}  {extra}")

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
    rep("T(0)=T0 exactly", st0["initial_exact"])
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
        rep(f"{key} step energy positive", en["step_energy_J"] > 0.0)

    print("\nT6 — SAFETY / MD / QC GATES")
    r = False
    try: food_safety_gate("low_acid_canning", True, None)
    except SafetyRefusal: r = True
    rep("low-acid canning refused", r)
    r = False
    try: openmm_md_gate(None)
    except MDRefusal: r = True
    rep("OpenMM without force field refused", r)
    r = False
    try: ml_force_field_gate(None)
    except MDRefusal: r = True
    rep("ML force field without validation refused", r)
    r = False
    try: quantum_chemistry_gate(None)
    except QCRefusal: r = True
    rep("QC without method/basis/reference refused", r)
    ey = eyring_rate(350.0, 0.0)
    rep("Eyring zero barrier exact", ey["zero_barrier_exact"])

    print("\n" + "=" * 78)
    print(f"SELF-TEST: {'ALL PASS' if ok else 'SOME FAIL'}")
    print("=" * 78)
    return ok

def main() -> int:
    ap = argparse.ArgumentParser(description="international food MD/NS/Maxwell gate")
    ap.add_argument("cmd", nargs="?", default="selftest",
        choices=["selftest","cookware","recipes","microwave","induction",
                 "radiation","stirred","md","qc","safety"])
    ap.add_argument("--eps-im", type=float, default=12.0)
    ap.add_argument("--E", type=float, default=1000.0)
    ap.add_argument("--freq", type=float, default=2.45e9)
    ap.add_argument("--json")
    a = ap.parse_args()
    if a.cmd == "selftest": return 0 if self_test() else 1
    out: Dict[str, Any] = {}
    try:
        if a.cmd == "cookware": out = cookware_oracles()
        elif a.cmd == "recipes":
            out = {k: recipe_energy_report(v) for k, v in make_international_recipes().items()}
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
            try: openmm_md_gate(None)
            except MDRefusal as e: out = {"REFUSED": str(e)}
        elif a.cmd == "qc":
            try: quantum_chemistry_gate(None)
            except QCRefusal as e: out = {"REFUSED": str(e)}
        elif a.cmd == "safety":
            try: food_safety_gate("low_acid_canning", True, None)
            except SafetyRefusal as e: out = {"REFUSED": str(e)}
    except Refusal as e:
        out = {"REFUSED": str(e)}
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
'''

TARGETS = {
    "msps_food_openmm_qc_harness.py": HARNESS,
    "msps_international_food_md_ns_maxwell.py": INTERNATIONAL,
}

def main() -> int:
    for name, src in TARGETS.items():
        p = Path(name)
        if p.exists():
            shutil.copy(p, p.with_suffix(".py.bak"))
        compile(src, name, "exec")
        p.write_text(src, encoding="utf-8")
        print(f"[WRITE] {name} (backup .py.bak)")

    print("\n" + "="*66)
    print("RUNNING SELF-TESTS")
    print("="*66)
    all_ok = True
    for name in TARGETS:
        p = Path(name)
        spec = importlib.util.spec_from_file_location(p.stem, p)
        mod = importlib.util.module_from_spec(spec)
        try:
            spec.loader.exec_module(mod)
            ok = mod.self_test(verbose=False)
            print(f"  [{'PASS' if ok else 'FAIL'}] {name}")
            all_ok &= bool(ok)
        except Exception as e:
            print(f"  [ERROR] {name}: {type(e).__name__}: {e}")
            all_ok = False
    print("="*66)
    print("ALL PASS" if all_ok else "SOME FAILED")
    return 0 if all_ok else 1

if __name__ == "__main__":
    raise SystemExit(main())
