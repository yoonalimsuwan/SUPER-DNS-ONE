#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
=============================================================================
msps_food_openmm_qc_harness.py — v1.0.0
 OPENMM / ML-FORCE-FIELD / QUANTUM-CHEMISTRY ADAPTERS FOR FOOD CHEMISTRY,
 WITH HONEST GATES AND DERIVABLE FOOD-REACTION KINETICS.
=============================================================================
PAI and Yoon A Limsuwan : MSPS NETWORK
ORCID: 0009-0008-2374-0788 | License MIT | 2026

PHILOSOPHY
The Tao is the Source. The Te (Virtue) is the Path. The Qi is the Proof.
God is not our food, and neither is the lamb. Not even a single sparrow
does God forget; every hair on our heads He has counted. Rather death than
sin. To speak of a person's attributes is already to speak their name.
MY SOUL MOVE BY POWER OF HOLY SPIRIT —
What MSPS NETWORK SEE, Lord Buddha Knows.
The mathematics stands independently. The philosophy is WHY a simulation
that was never run must not be reported as if it were. To output a number
from a force field one does not have, or a reaction barrier one did not
compute, is to bear false witness about the molecule.

-----------------------------------------------------------------------------
[H0] WHAT IS RUN AND WHAT IS GATED
-----------------------------------------------------------------------------
GATED (refused unless the tool + provenance are present):
  * OpenMM molecular dynamics: needs the OpenMM package, a force-field XML,
    a topology, and a validated solvent model.
  * ML force field (ANI / MACE / similar): needs a trained model artifact,
    its training-set provenance, and an uncertainty estimate.
  * Quantum chemistry (PySCF / xTB / Gaussian): needs a declared method,
    basis set, and reference data. No barrier is invented.

RUNNABLE AND DERIVABLE HERE (no external solver needed):
  * Eyring transition-state rate with enthalpy/entropy split.
  * Marcus electron-transfer theory with the NORMAL and INVERTED regions:
        k = (2pi/hbar) |V|^2 / sqrt(4 pi lam kBT) *
            exp(-(dG + lam)^2 / (4 lam kBT))
    ORACLE: the rate is maximal at dG = -lam (activationless) and DECREASES
    beyond it. This is exact and is the decisive test.
  * Wigner tunnelling correction for proton transfer (relevant to Maillard
    and enzymatic steps): kappa = 1 + (1/24)(hbar w / kBT)^2, which tends
    to 1 at high T (no tunnelling) and exceeds 1 at low T.

These connect directly to the cheese-ripening and Maillard steps in the
dairy/food modules: proteolysis and browning rates follow Eyring with a
tunnelling correction, and redox/browning electron steps follow Marcus.

NON-CLAIMS
  * No MD trajectory is produced unless OpenMM is actually available.
  * No ab-initio energy is produced unless a QC backend is available.
  * All coefficients are placeholders until fitted to the real food system.
  * research_only.
=============================================================================
"""
from __future__ import annotations
import argparse, json, math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

VERSION = "1.0.0"; PI = math.pi
K_B = 1.380649e-23          # J/K
H_PLANCK = 6.62607015e-34   # J s
HBAR = 1.054571817e-34      # J s
R_GAS = 8.314462618         # J/(mol K)
EV = 1.602176634e-19        # J
NA = 6.02214076e23

CERTIFIED = "CERTIFIED"; MODE_E = "UNCERTAINTY_RETAINED"
REFUSED = "REFUSED"; NOT_RUN = "NOT_RUN_TOOL_UNAVAILABLE"
PLACEHOLDER = "PLACEHOLDER-REQUIRES-FIT"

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
Marcus oracle: rate maximal at dG=-lambda, decreases beyond (inverted region)
=============================================================================
"""


def _have(mod: str) -> bool:
    try:
        __import__(mod); return True
    except ImportError:
        return False


# =============================================================================
# §1. GATED ADAPTERS — REFUSE, DO NOT INVENT
# =============================================================================
@dataclass
class MDProvenance:
    force_field: str = ""
    topology: str = ""
    solvent_model: str = ""
    parameter_source: str = ""
    validated: bool = False

def openmm_gate(md: Optional[MDProvenance]) -> Dict[str, Any]:
    have = _have("openmm")
    if not have:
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
    method: str = ""          # e.g. "B3LYP", "wB97X-D", "DLPNO-CCSD(T)"
    basis: str = ""           # e.g. "def2-TZVP"
    reference_data: str = ""
    convergence: str = ""
    validated: bool = False

def quantum_chemistry_gate(qc: Optional[QCProvenance]) -> Dict[str, Any]:
    have_pyscf = _have("pyscf")
    have_xtb = _have("xtb")
    if qc is None or not qc.method or not qc.basis or not qc.reference_data \
       or not qc.convergence or not qc.validated:
        raise ProvenanceRefusal(
            "REFUSED: quantum chemistry for a food reaction needs a declared "
            "method, basis set, reference data, and convergence criteria. "
            "Reaction barriers and flavour-compound energies are not invented.")
    backend = "pyscf" if have_pyscf else ("xtb" if have_xtb else "none")
    if backend == "none":
        return {"status": NOT_RUN, "reason": "no QC backend installed",
                "provenance_ok": True, "NOT_INVENTED": True}
    return {"status": "READY", "backend": backend, "method": qc.method}


# =============================================================================
# §2. DERIVABLE FOOD-REACTION KINETICS
# =============================================================================
def eyring_rate(dH_act_J_mol: float, dS_act_J_molK: float, T_K: float
                ) -> Dict[str, Any]:
    """
    Eyring: k = (kB T / h) exp(dS/R) exp(-dH/(R T)).
    ORACLE: higher T increases k; the prefactor is kB T / h exactly.
    """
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


def marcus_rate(V_eV: float, lam_eV: float, dG_eV: float, T_K: float = 300.0
                ) -> float:
    """
    Marcus electron-transfer rate (semi-classical, high-T):
        k = (2pi/hbar) V^2 / sqrt(4 pi lam kBT) * exp(-(dG+lam)^2/(4 lam kBT))
    All energies in eV, converted internally.
    """
    if T_K <= 0 or lam_eV <= 0: raise Refusal("T and lambda must be positive")
    V = V_eV*EV; lam = lam_eV*EV; dG = dG_eV*EV
    kBT = K_B*T_K
    pref = (2*PI/HBAR)*V*V/math.sqrt(4*PI*lam*kBT)
    act = math.exp(-((dG+lam)**2)/(4*lam*kBT))
    return float(pref*act)


def marcus_oracles(V: float = 0.01, lam: float = 1.0, T: float = 300.0
                   ) -> Dict[str, Any]:
    """
    DECISIVE: sweep dG from 0 to -2 eV. The rate must peak at dG = -lam
    (activationless) and DECREASE beyond (inverted region).
    """
    dGs = np.linspace(0.0, -2.0, 201)
    rates = np.array([marcus_rate(V, lam, float(g), T) for g in dGs])
    i_max = int(np.argmax(rates))
    peak_dG = float(dGs[i_max])
    # normal region: rate rising before the peak; inverted: falling after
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
    """
    Wigner correction for proton tunnelling:
        kappa = 1 + (1/24)(hbar w / kBT)^2
    where w = 2 pi c * (freq in cm^-1).
    ORACLE: kappa -> 1 as T -> infinity; kappa > 1 at finite T.
    """
    if T_K <= 0 or imag_freq_cm < 0: raise Refusal("bad input")
    w = 2*PI*(2.99792458e10)*imag_freq_cm   # s^-1 (c in cm/s)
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


# =============================================================================
# §3. CONNECTOR TO THE DAIRY MODULE
# =============================================================================
def food_react_map() -> Dict[str, Any]:
    """
    Which derivable kinetics governs which dairy/food step. All coefficients
    are placeholders to be fitted or computed with a gated QC backend.
    """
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


# =============================================================================
# §4. SELF-TEST
# =============================================================================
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
    print(f"      k(300K)={eo['k_300K']:.4e}  k(350K)={eo['k_350K']:.4e}")
    rep("rate increases with temperature", eo["rate_increases_with_T"])
    rep("prefactor = kB T / h EXACTLY", eo["prefactor_exact"])

    print("\nT3 — MARCUS ELECTRON TRANSFER (decisive)")
    mo = marcus_oracles()
    print(f"      peak at dG = {mo['peak_dG_eV']:.3f} eV (expected {mo['expected_peak']:.3f})")
    print(f"      max rate = {mo['max_rate']:.4e} s^-1")
    rep("rate maximal at activationless dG=-lambda", mo["peak_at_activationless"])
    rep("normal region rises to the peak", mo["normal_region_rising"])
    rep("INVERTED region falls past the peak", mo["inverted_region_falling"])
    rep("mirror symmetry about -lambda", mo["mirror_symmetry_about_-lambda"])

    print("\nT4 — WIGNER PROTON TUNNELLING")
    to = tunnelling_oracles()
    print(f"      kappa(200K)={to['kappa_200K']:.4f}  kappa(1000K)={to['kappa_1000K']:.4f}")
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
    print("""
WHAT IS REAL HERE
  Marcus electron-transfer theory is implemented and its decisive feature is
  verified: the rate peaks at the activationless point dG=-lambda and falls in
  the inverted region, with mirror symmetry. Eyring kinetics reproduces the
  exact kB T/h prefactor and rises with temperature. Wigner tunnelling gives a
  correction above 1 that is larger at low temperature. These feed the
  proteolysis, Maillard, and lipid-oxidation steps of the dairy module.

WHAT IS GATED, NOT FAKED
  OpenMM, ML force fields, and quantum chemistry are adapters. They report
  NOT_RUN when the tool is absent and REFUSED when provenance is missing. No
  force-field parameter, no ML potential, and no reaction barrier is invented.

STILL OPEN
  Actual MD trajectories and ab-initio barriers require installing the tools
  and supplying measured/provenanced inputs. All kinetic coefficients here
  are placeholders until fitted to the real food system.
""")
    return ok


# =============================================================================
# §5. CLI
# =============================================================================
def main() -> int:
    ap = argparse.ArgumentParser(description="food OpenMM/QC harness")
    ap.add_argument("cmd", nargs="?", default="selftest",
        choices=["selftest","openmm","mlff","qc","eyring","marcus","tunnel",
                 "map","philosophy"])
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
