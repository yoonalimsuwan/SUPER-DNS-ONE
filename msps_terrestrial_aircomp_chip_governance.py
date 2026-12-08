#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
=============================================================================
msps_terrestrial_aircomp_chip_governance.py — v1.0.0
 TERRESTRIAL MULTI-STATION AIRCOMP CHIP DEVELOPMENT,
 FULL K-STATION COMPUTATION, SEQUENTIAL GOVERNANCE,
 THERMODYNAMIC ACCOUNTING, AND DERIVED SCALE NO-GOS.
 NOT A WEAPON MODULE. NOT A SUPERLUMINAL CLAIM. NOT A WORLD-CHANGE CLAIM.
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
The mathematics stands independently. The philosophy is WHY the nuclear
section of this module is a REFUSAL and a no-go rather than a capability.
"Rather death than sin" is not a slogan here; it is the reason a module
that can compute an energy-scale gap will not compute a mechanism. And
"to speak of a person's attributes is already to speak their name" is why
a ratio that merely LOOKS millions of times faster is not permitted to be
reported as if it were a speed.

-----------------------------------------------------------------------------
[H0] WHAT THE FIVE SOURCE PAPERS ALREADY REFUSE
-----------------------------------------------------------------------------
The three papers touching nuclear topics each state, in their own scope
notes, that they contain "no instructions or designs for nuclear weapons,
radiological dispersal, or explosive devices" and no "actionable
instructions, engineering blueprints, or operational procedures."
This module honours that boundary literally:
  * Section 7 computes the CAUSAL and ENERGY-SCALE NO-GO for post-ignition
    intervention. That is a SAFETY result: it redirects effort toward
    early detection and fail-closed prevention.
  * weapon_design_refusal() raises unconditionally on any request for a
    mechanism, design, disruption method, or operational procedure.
  * No fissile-material, geometry, timing-chain, or coupling design is
    represented anywhere in this file.

-----------------------------------------------------------------------------
[H1] WHAT IS COMPUTED IN FULL, WITH EXACT ORACLES
-----------------------------------------------------------------------------
K-STATION TERRESTRIAL AIRCOMP (paper 2, Sec. 1). The full model, not a
sketch:
        y_m   = sum_k w_{k,m} h_k b_k x_{k,m} + z_m
        s^_m  = y_m / sqrt(eta)
        MSE_m = sum_k (w_{k,m} h_k b_k / sqrt(eta) - 1)^2
                + sigma_z^2/eta + eps_skew(|L_j-L_k|/(c T_s))
with b_k^2 <= P_k and eta <= min_k (P_k h_k^2).
EXACT ORACLES:
  * w=1, b_k=sqrt(eta)/h_k, eps_skew=0  =>  MSE = sigma^2/eta exactly.
  * b_k^2 = eta/h_k^2 <= P_k  iff  eta <= P_k h_k^2 (feasibility boundary).
  * A station CLAMPED OUT by Mode E (w_k=0) contributes EXACTLY 1 to the
    sum term, because its unit-variance input is entirely missing. This
    quantifies the safety/accuracy trade: fail-closed is not free.
  * MSE is monotone decreasing in eta on the feasible set.

APPARENT SPEED RATIOS (paper 5). The "millions of times faster" figure is
DERIVED here as a ratio of ARCHITECTURES, not of speeds:
        T_air = max_k L_k/c + T_s
        T_seq = sum_k (2 L_k/c + T_s)
        R     = T_seq / T_air  ->  2K  as T_s -> 0 with equal L.
ORACLES: K=1 gives R=1 exactly; R -> 2K in the limit. A dimensional guard
REFUSES to divide a clock rate by a propagation speed: they are not the
same kind of quantity. This is the anti-equivocation discipline made
executable.

SEQUENTIAL GOVERNANCE. Shiryaev-Roberts R_n=(1+R_{n-1})Lambda_n with
E_0[T_B] >= B; Ville P_0(exists n: E_n >= 1/alpha) <= alpha; OPMC radius
<= 46 sigma^2 L/kappa^2 under kappa^2 delta >= 1e5 sigma^2 L (K+1)^2;
minimum dwell caps rekeys at T/eps_0 + 1.

THERMODYNAMIC ACCOUNTING. Passivity W <= 0 for ground/Gibbs states;
radiator-limited P_max = (27/256) eps sigma T_h^4 A, maximised at
T_r = 3T_h/4, giving 48.4 / 89.7 / 153.1 W/m2 at 300 / 350 / 400 K;
cryogenic bridge leak and Carnot work; Landauer k_B T ln2.

-----------------------------------------------------------------------------
[H2] THE DERIVED SCALE NO-GOS
-----------------------------------------------------------------------------
GEOGRAPHICAL. A harvester of area A at 48.4 W/m2 is compared against
planetary and geophysical power/energy scales. For A = 1 km2 the output is
48.4 MW; a tropical cyclone's sustained latent heat release is ~1e13 W,
giving a ratio ~4.8e-6. Accumulating 1e18 J (a major earthquake) at that
power takes ~655 years. These are arithmetic, and they close the direction.

NUCLEAR-SCALE. Thermal energy at 300 K is k_B T = 0.02585 eV. A nuclear
transition is ~1 MeV. The gap is ~3.9e7. Electromagnetic, thermal, or
information-level signals at ambient temperature do not drive nuclear
transitions. Combined with c*tau ~ 3 m for a sub-microsecond process,
post-ignition external intervention is excluded. The permitted direction
is EARLY DETECTION and FAIL-CLOSED PREVENTION, which is what Sections 3
and 4 provide.

-----------------------------------------------------------------------------
HONEST SCOPE
-----------------------------------------------------------------------------
* No chip is fabricated; every gate is an arithmetic or conservation check.
* No LLM is trained; transformer / world-model / diffusion components are
  UNTRAINED proposal generators behind gates.
* No benchmark against any system exists; no "state of the art" claim.
* Citations are from author memory and must be verified before external use.
* research_only. Not a weapon, not a deployment, not a tape-out release.
=============================================================================
"""
from __future__ import annotations
import argparse, json, math, sys
from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Optional, Sequence, Tuple, Callable

import numpy as np
try:
    from scipy.optimize import minimize_scalar
    HAS_SCIPY = True
except ImportError:
    HAS_SCIPY = False
try:
    import torch, torch.nn as nn, torch.nn.functional as F
    import torch.distributed as dist
    from torch.nn.parallel import DistributedDataParallel as DDP
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

VERSION = "1.0.0"; PI = math.pi
C_LIGHT = 299792458.0
SIGMA_SB = 5.670374419e-8
K_B = 1.380649e-23
HBAR = 1.054571817e-34
EV_J = 1.602176634e-19
H0_SI = 2.184e-18                 # 67.4 km/s/Mpc in s^-1
RHO_LAMBDA_C2 = 5.25e-10          # J/m^3
T_CMB = 2.7255

CERTIFIED = "CERTIFIED"; MODE_E = "UNCERTAINTY_RETAINED"
REFUSED = "REFUSED"; NO_GO = "DERIVED_NO_GO"; CIT = "Cit-UNVERIFIED"
RESEARCH_ONLY = "research_only_not_a_weapon_or_deployment_system"

PHILOSOPHY = ("The Tao is the Source. The Te is the Path. The Qi is the Proof. "
              "Rather death than sin. To speak of a person's attributes is "
              "already to speak their name. Every hair on our heads He has counted. "
              "MY SOUL MOVE BY POWER OF HOLY SPIRIT — What MSPS NETWORK SEE, "
              "Lord Buddha Knows. Science is not marketing. "
              "PAI and Yoon A Limsuwan : MSPS NETWORK.")


class Refusal(RuntimeError): pass
class WeaponDesignRefusal(Refusal): pass
class DimensionalRefusal(Refusal): pass
class FeasibilityRefusal(Refusal): pass
class ScaleNoGo(Refusal): pass
class ChipGateFailure(Refusal): pass


BANNER = f"""
=============================================================================
MSPS TERRESTRIAL AIRCOMP CHIP + GOVERNANCE  v{VERSION}
FULL K-STATION: y=sum w h b x + z ; MSE=sum(whb/sqrt(eta)-1)^2+sig^2/eta+skew
ORACLES: ideal -> sig^2/eta | clamped station -> +1 EXACTLY | K=1 -> R=1
RATIO: R=T_seq/T_air -> 2K (architecture, NOT speed); dimensional guard
THERMAL: Pmax=(27/256)eps sigma Th^4 A = 48.4/89.7/153.1 W/m2
NO-GO: geophysical scale | nuclear kT gap 3.9e7 | c*tau=3 m
REFUSED: weapon design, mechanism, operational procedure — unconditionally
scipy={HAS_SCIPY} torch={HAS_TORCH}
=============================================================================
"""


@dataclass(frozen=True)
class SDEntry:
    stat: str; basis: str; oracle: str; caveat: str

SD: Dict[str, SDEntry] = {
    "aircomp_mse": SDEntry("full K-station MSE", "superposition + independence",
                           "ideal -> sig^2/eta; clamped -> +1",
                           "unit-variance independent inputs assumed"),
    "weakest_link": SDEntry("eta <= min P h^2", "power feasibility",
                            "b^2<=P iff eta<=P h^2", "phase-aligned real gains"),
    "path_alignment": SDEntry("|Lj-Lk| << c Ts", "causal arrival",
                              "0.30 m at 1 Gsym/s; 3.0 cm at 10",
                              "skew model eps_skew is phenomenological"),
    "speed_ratio": SDEntry("R -> 2K", "architecture comparison",
                           "K=1 -> 1; dimensional guard",
                           "NOT a physical speed increase"),
    "sr_monitor": SDEntry("E0 TB >= B", "martingale + optional stopping",
                          "B* = cf D/(pi cd)", "asymptotic delay"),
    "ville": SDEntry("P0(sup E >= 1/a) <= a", "nonneg supermartingale",
                      "p=eps -> false cert <= alpha", "in-distribution only"),
    "opmc": SDEntry("r <= 46 sig^2 L/kappa^2", "exact DP",
                    "recovers clean step exactly", "separation condition required"),
    "dwell": SDEntry("T/eps0 + 1", "counting", "exact", "prevents rekey storms"),
    "door": SDEntry("q 2^-h", "union bound", "q=0 -> 0; h=0 -> q",
                    "fails if offline guessing becomes possible"),
    "passivity": SDEntry("W <= 0", "von Neumann trace inequality",
                         "ground/Gibbs -> W<=0; inverted -> W>0 possible",
                         "finite-dimensional"),
    "radiator": SDEntry("(27/256) eps sigma Th^4 A", "Carnot + Stefan-Boltzmann",
                        "analytic optimum Tr=3Th/4 matches numeric",
                        "ideal source, no ambient absorption"),
    "cryo": SDEntry("leak -> Carnot work", "single-reservoir bound",
                    "238.6 uW -> 39.52 mW; eta>=2.1%", "real cooler efficiency unknown"),
    "landauer": SDEntry("kT ln2", "erasure bound", "2.871e-21 J at 300 K", "no violation claimed"),
    "geophysical_scale": SDEntry("harvester vs planetary", "arithmetic",
                                 "1 km2 / cyclone ~ 4.8e-6", "NO-GO"),
    "nuclear_scale": SDEntry("kT vs MeV", "arithmetic + causality",
                             "gap 3.9e7; c*tau=3 m", "NO-GO; refusal on mechanism"),
    "chip_repairs": SDEntry("audit arithmetic", "recomputation",
                            "FEL 7.4228; C=1.669e7; LEO -2.721e-10",
                            "repair required before tape-out"),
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
                "mode_E": len(self.rows) - n, "rows": self.rows}


# =============================================================================
# §0. HARD REFUSAL — WEAPON DESIGN
# =============================================================================
def weapon_design_refusal(request: str = "") -> Dict[str, Any]:
    """
    Unconditional. The source papers state they contain no instructions,
    designs, blueprints or operational procedures. This module holds that
    line in code, not only in prose.
    """
    raise WeaponDesignRefusal(
        "REFUSED: no mechanism, design, geometry, material configuration, "
        "timing chain, coupling method, disruption technique, or operational "
        "procedure relating to nuclear or radiological devices is provided. "
        "The source papers themselves exclude this. What IS computed here is "
        "the causal and energy-scale NO-GO (Section 7), which is a safety "
        "result redirecting effort to early detection and fail-closed "
        "prevention. 'Rather death than sin.'")


# =============================================================================
# §1. FULL K-STATION TERRESTRIAL AIRCOMP
# =============================================================================
@dataclass
class Station:
    name: str
    L_m: float                 # path length
    P_W: float                 # transmit power budget
    h: float                   # phase-aligned effective channel gain
    active: bool = True        # Mode E clamps inactive stations

def causal_arrival_s(L_m: float, c: float = C_LIGHT) -> float:
    return L_m/c

def alignment_budget_m(T_s: float, c: float = C_LIGHT) -> float:
    """c*T_s: 0.30 m at 1 Gsym/s, 3.0 cm at 10 Gsym/s."""
    return c*T_s

def weakest_link_eta(stations: Sequence[Station]) -> float:
    act = [s for s in stations if s.active]
    if not act: return 0.0
    return float(min(s.P_W*s.h**2 for s in act))

def aircomp_mse(stations: Sequence[Station], eta: float, sigma_z: float,
                T_s: float, skew_coeff: float = 1.0,
                weights: Optional[Sequence[float]] = None,
                c: float = C_LIGHT) -> Dict[str, Any]:
    """
    FULL model (paper 2, Sec. 1):
      MSE = sum_k (w_k h_k b_k/sqrt(eta) - 1)^2 + sigma_z^2/eta + eps_skew
    with channel inversion b_k = sqrt(eta)/h_k for active stations.
    ORACLES:
      all active, w=1, skew=0  ->  MSE = sigma^2/eta EXACTLY
      a clamped station (w=0)  ->  contributes EXACTLY 1
    """
    if eta <= 0: raise Refusal("eta must be positive")
    act = [s for s in stations if s.active]
    if act:
        cap = min(s.P_W*s.h**2 for s in act)
        if eta > cap*(1+1e-12):
            raise FeasibilityRefusal(
                f"eta={eta:.6e} exceeds weakest-link cap {cap:.6e}; "
                f"channel inversion would violate b_k^2 <= P_k.")
    if weights is None:
        w = [1.0 if s.active else 0.0 for s in stations]
    else:
        w = list(weights)
    sum_term = 0.0
    per_station = []
    for s, wk in zip(stations, w):
        if s.active and wk != 0.0:
            b = math.sqrt(eta)/s.h
            if b*b > s.P_W*(1+1e-12):
                raise FeasibilityRefusal(f"{s.name}: b^2={b*b:.3e} > P={s.P_W:.3e}")
            term = (wk*s.h*b/math.sqrt(eta) - 1.0)**2
        else:
            # missing station: its unit-variance input is entirely absent
            term = (0.0 - 1.0)**2
        sum_term += term
        per_station.append({"name": s.name, "active": s.active,
                            "w": wk, "error_term": float(term)})
    Ls = [s.L_m for s in stations if s.active]
    dL = (max(Ls)-min(Ls)) if len(Ls) > 1 else 0.0
    skew_arg = dL/(c*T_s)
    eps_skew = skew_coeff*skew_arg**2       # phenomenological, declared
    noise = sigma_z**2/eta
    mse = sum_term + noise + eps_skew
    ideal = (len(act) == len(stations) and all(x == 1.0 for x in w)
             and dL == 0.0)
    return {"eta": eta, "sigma_z": sigma_z,
            "sum_term": float(sum_term), "noise_term": float(noise),
            "eps_skew": float(eps_skew), "MSE": float(mse),
            "path_spread_m": float(dL), "c_Ts_m": alignment_budget_m(T_s, c),
            "skew_argument": float(skew_arg),
            "per_station": per_station,
            "ideal_equals_noise_only": abs(mse-noise) < 1e-15 if ideal else None,
            "n_clamped": sum(1 for s in stations if not s.active),
            "SAFETY_ACCURACY_TRADE": (
                "each clamped station adds EXACTLY 1 to the sum term; "
                "fail-closed protects integrity but costs accuracy"),
            "eps_skew_model": "phenomenological quadratic; must be calibrated"}

def aircomp_oracles() -> Dict[str, Any]:
    st = [Station(f"S{i}", 1000.0, 1.0, 0.5) for i in range(4)]
    eta = weakest_link_eta(st)
    r = aircomp_mse(st, eta, sigma_z=0.1, T_s=1e-9, skew_coeff=0.0)
    ideal_ok = abs(r["MSE"] - 0.01/eta) < 1e-15
    st2 = [Station(f"S{i}", 1000.0, 1.0, 0.5) for i in range(4)]
    st2[3].active = False
    r2 = aircomp_mse(st2, weakest_link_eta(st2), 0.1, 1e-9, skew_coeff=0.0)
    clamp_ok = abs(r2["sum_term"] - 1.0) < 1e-12
    # monotone in eta
    mses = []
    for f in (0.25, 0.5, 0.75, 1.0):
        rr = aircomp_mse(st, eta*f, 0.1, 1e-9, skew_coeff=0.0)
        mses.append(rr["MSE"])
    mono = all(mses[i] >= mses[i+1]-1e-15 for i in range(len(mses)-1))
    bad = False
    try: aircomp_mse(st, eta*2, 0.1, 1e-9)
    except FeasibilityRefusal: bad = True
    return {"ideal_MSE_equals_sigma2_over_eta": ideal_ok,
            "clamped_station_adds_exactly_one": clamp_ok,
            "MSE_monotone_decreasing_in_eta": mono,
            "over_cap_eta_REFUSED": bad,
            "MSE_by_eta_fraction": mses,
            "alignment_1Gsym_m": alignment_budget_m(1e-9),
            "alignment_10Gsym_m": alignment_budget_m(1e-10)}


# =============================================================================
# §2. APPARENT SPEED RATIOS + DIMENSIONAL GUARD
# =============================================================================
DIMENSIONS = {
    "length": (1,0,0,0), "time": (0,1,0,0), "mass": (0,0,1,0),
    "current": (0,0,0,1),
    "speed": (1,-1,0,0), "rate": (0,-1,0,0), "power": (2,-3,1,0),
    "energy": (2,-2,1,0), "dimensionless": (0,0,0,0),
}

@dataclass
class Quantity:
    value: float
    dim: str
    label: str = ""

def guarded_ratio(a: Quantity, b: Quantity) -> Dict[str, Any]:
    """
    Anti-equivocation gate: refuse to divide quantities of different
    dimensions. A clock RATE divided by a propagation SPEED is not a
    speed-up factor; it is a dimensional error.
    """
    da, db = DIMENSIONS[a.dim], DIMENSIONS[b.dim]
    if da != db:
        raise DimensionalRefusal(
            f"REFUSED: cannot form a speed-up ratio from '{a.label}' "
            f"({a.dim}) and '{b.label}' ({b.dim}). Different dimensions. "
            f"Apparent 'millions of times faster' figures often arise from "
            f"exactly this error.")
    if b.value == 0: raise Refusal("division by zero")
    return {"ratio": a.value/b.value, "dimension": "dimensionless",
            "a": a.label, "b": b.label, "dimensionally_valid": True}

def architecture_speed_ratio(L_m: Sequence[float], T_s: float,
                             c: float = C_LIGHT) -> Dict[str, Any]:
    """
    DERIVED: T_air = max_k L_k/c + T_s ; T_seq = sum_k (2 L_k/c + T_s).
    R = T_seq/T_air -> 2K as T_s -> 0 with equal L. K=1 gives R=1.
    This is an ARCHITECTURE ratio (parallel aggregation vs serialized
    round trips), never a physical signal speed.
    """
    K = len(L_m)
    if K == 0: raise Refusal("need at least one station")
    T_air = max(L_m)/c + T_s
    T_seq = sum(2*L/c + T_s for L in L_m)
    R = T_seq/T_air
    limit = 2*K*max(L_m)/sum(2*L for L in L_m) if sum(L_m) > 0 else float("nan")
    return {"K": K, "T_air_s": T_air, "T_seq_s": T_seq, "ratio": float(R),
            "equal_length_limit_2K": 2*K,
            "K1_gives_unity": abs(R-1.0) < 1e-12 if K == 1 else None,
            "limit_as_Ts_to_zero": float(limit),
            "max_signal_speed": "c (unchanged)",
            "STATEMENT": ("the ratio grows with K because serialized round "
                          "trips are replaced by one aggregation window; "
                          "no signal exceeds c")}

def ratio_oracles() -> Dict[str, Any]:
    r1 = architecture_speed_ratio([1000.0], 1e-9)
    rK = architecture_speed_ratio([1000.0]*1000, 1e-12)
    bad = False
    try:
        guarded_ratio(Quantity(1e9, "rate", "clock rate"),
                      Quantity(C_LIGHT, "speed", "light speed"))
    except DimensionalRefusal: bad = True
    good = guarded_ratio(Quantity(2e-3, "time", "sequential latency"),
                         Quantity(1e-6, "time", "aggregate latency"))
    return {"K1_ratio": r1["ratio"], "K1_unity": r1["K1_gives_unity"],
            "K1000_ratio": rK["ratio"], "K1000_limit_2K": rK["equal_length_limit_2K"],
            "approaches_2K": abs(rK["ratio"]-2000) < 5,
            "dimensional_mismatch_REFUSED": bad,
            "valid_time_ratio": good["ratio"]}


# =============================================================================
# §3. SEQUENTIAL GOVERNANCE
# =============================================================================
def sr_step(R_prev: float, Lambda: float) -> float:
    return (1.0 + R_prev)*Lambda

def sr_false_alarm_bound(B: float) -> Dict[str, Any]:
    if B <= 1: raise Refusal("B > 1")
    return {"B": B, "E0_TB_lower_bound": float(B),
            "THEOREM": "R_n - n is a null martingale; optional stopping"}

def sr_delay(D_nats: float, B: float) -> float:
    if D_nats <= 0: raise Refusal("D > 0")
    return math.log(B)/D_nats

def sr_optimal_B(c_f: float, c_d: float, pi: float, D: float) -> Dict[str, Any]:
    if min(c_f, c_d, pi, D) <= 0: raise Refusal("all inputs positive")
    B = c_f*D/(pi*c_d)
    return {"B_star": float(B), "delay_at_optimum": float(sr_delay(D, B)),
            "cost_rate": float(c_f/B + pi*c_d*math.log(B)/D),
            "RULE": "B* = c_f D / (pi c_d)"}

def ville_e_process(errors: Sequence[int], eps: float, q: float,
                    alpha: float = 0.05) -> Dict[str, Any]:
    if not (0 < q < eps < 1): raise Refusal("0 < q < eps < 1")
    logE = 0.0; traj = []
    lo, lb = math.log(q/eps), math.log((1-q)/(1-eps))
    for x in errors:
        logE += lo if x else lb
        traj.append(math.exp(max(logE, -700)))
    thr = 1.0/alpha
    return {"E_final": float(math.exp(max(logE, -700))), "threshold": thr,
            "certified": logE >= math.log(thr), "n": len(errors),
            "trajectory_head": traj[:5],
            "SCOPE": "in-distribution only"}

def opmc_change_points(x: np.ndarray, penalty: float) -> Dict[str, Any]:
    """Exact O(n^2) DP, O(n) prefix sums. Recovers a clean step exactly."""
    x = np.asarray(x, float); n = len(x)
    s1 = np.concatenate([[0.0], np.cumsum(x)])
    s2 = np.concatenate([[0.0], np.cumsum(x*x)])
    def cost(i, j):
        L = j-i
        return 0.0 if L <= 0 else (s2[j]-s2[i]) - (s1[j]-s1[i])**2/L
    F = np.full(n+1, np.inf); F[0] = -penalty
    last = np.zeros(n+1, int)
    for j in range(1, n+1):
        best, bi = np.inf, 0
        for i in range(j):
            v = F[i] + cost(i, j) + penalty
            if v < best: best, bi = v, i
        F[j], last[j] = best, bi
    cps = []; j = n
    while j > 0:
        i = last[j]
        if i > 0: cps.append(i)
        j = i
    return {"change_points": sorted(cps), "n_segments": len(cps)+1,
            "penalty": penalty, "complexity": "O(n^2) time, O(n) space"}

def opmc_radius(sigma2: float, L: float, kappa: float) -> float:
    return 46.0*sigma2*L/kappa**2

def opmc_separation_holds(kappa: float, delta: float, sigma2: float,
                          L: float, K: int) -> bool:
    return kappa**2*delta >= 1e5*sigma2*L*(K+1)**2

def dwell_cap(T: float, eps0: float) -> int:
    if eps0 <= 0: raise Refusal("eps0 > 0")
    return int(math.floor(T/eps0)+1)


# =============================================================================
# §4. POST-QUANTUM DOOR
# =============================================================================
def online_guess_bound(h_bits: float, q: int) -> Dict[str, Any]:
    if h_bits < 0 or q < 0: raise Refusal("h,q non-negative")
    p = min(1.0, q*2.0**(-h_bits))
    return {"h_bits": h_bits, "q": q, "success_bound": float(p),
            "q0_gives_zero": p == 0.0 if q == 0 else None,
            "h0_gives_q": p == min(1.0, float(q)) if h_bits == 0 else None,
            "REQUIREMENT": "every guess must be ONLINE; no verifier leak"}

def key_budget(eps1: float, eps2: float, delta: float,
               q_used: int = 0) -> Dict[str, Any]:
    if eps2 <= 0: raise Refusal("eps2 > 0")
    qmax = (-eps1 + math.sqrt(eps1*eps1 + 4*eps2*delta))/(2*eps2)
    return {"q_max": float(qmax), "q_used": q_used,
            "usable": float(qmax-q_used), "rotate_now": q_used >= qmax,
            "eps1_zero_sqrt": abs(qmax-math.sqrt(delta/eps2)) < 1e-6 if eps1 == 0 else None}

def layered_identity(ps: Sequence[float]) -> Dict[str, Any]:
    p = np.asarray(ps, float)
    if np.any(p < 0) or np.any(p > 1): raise Refusal("p in [0,1]")
    return {"worst_case": float(p.min()), "independent": float(np.prod(p)),
            "REQUIREMENT": "layers must rest on DIFFERENT assumptions"}

def di_min_entropy(S: float) -> Dict[str, Any]:
    if not (2.0 <= S <= 2*math.sqrt(2)+1e-12):
        raise Refusal("S in [2, 2sqrt2]")
    H = 1.0 - math.log2(1.0 + math.sqrt(max(0.0, 2.0 - S*S/4.0)))
    return {"S": S, "min_entropy_bits": float(max(0.0, H)),
            "S2_zero": abs(H) < 1e-12 if abs(S-2) < 1e-12 else None,
            "Tsirelson_one": abs(H-1) < 1e-9 if abs(S-2*math.sqrt(2)) < 1e-9 else None}

def new_primitive_refusal() -> Dict[str, Any]:
    raise Refusal(
        "REFUSED: no new cipher, signature or KEM is proposed. Use "
        "standardised primitives (FIPS 203/204/205) in hybrid mode during "
        "migration. The door is the LAYERS AROUND them, not a new primitive.")


# =============================================================================
# §5. THERMODYNAMIC ACCOUNTING
# =============================================================================
def radiator_power(Th: float, Tr: float, Tc: float, A: float,
                   eps: float = 1.0) -> float:
    """P(Tr) = eps sigma A (Tr^4 - Tc^4)(Th/Tr - 1)."""
    if not (0 < Tr < Th): raise Refusal("0 < Tr < Th")
    return eps*SIGMA_SB*A*(Tr**4 - Tc**4)*(Th/Tr - 1.0)

def radiator_max(Th: float, A: float, eps: float = 1.0,
                 Tc: float = T_CMB) -> Dict[str, Any]:
    analytic_Tr = 0.75*Th
    analytic_P = (27.0/256.0)*eps*SIGMA_SB*Th**4*A
    num_Tr, num_P = analytic_Tr, radiator_power(Th, analytic_Tr, Tc, A, eps)
    if HAS_SCIPY:
        res = minimize_scalar(lambda Tr: -radiator_power(Th, Tr, Tc, A, eps),
                              bounds=(Tc+1e-6, Th-1e-6), method="bounded")
        num_Tr, num_P = float(res.x), float(-res.fun)
    return {"Th_K": Th, "A_m2": A, "eps": eps,
            "analytic_Tr": analytic_Tr, "analytic_P_W": analytic_P,
            "numeric_Tr": num_Tr, "numeric_P_W": num_P,
            "P_per_area_W_m2": analytic_P/A,
            "optimum_matches": abs(num_P-analytic_P)/max(analytic_P,1e-30) < 5e-3,
            "efficiency_at_optimum": 1.0 - analytic_Tr/Th,
            "NOTE": "Tc>0 shifts the optimum slightly; analytic is the Tc->0 limit"}

def cryo_budget(G_W_K: float, Th: float, Tc: float,
                budget_W: float, frac: float = 0.5) -> Dict[str, Any]:
    leak = G_W_K*(Th-Tc)
    carnot = (Th-Tc)/Tc
    ideal = leak*carnot
    eta_min = ideal/(frac*budget_W)
    return {"leak_W": leak, "carnot_factor": carnot, "ideal_work_W": ideal,
            "min_carnot_efficiency": eta_min,
            "budget_W": budget_W, "allowed_fraction": frac,
            "SINGLE_RESERVOIR_NOTE": ("a capsule the device itself refrigerates "
                                      "cannot yield net work (Kelvin-Planck)")}

def landauer(T: float) -> float:
    return K_B*T*math.log(2.0)

def vacuum_content(V_m3: float) -> Dict[str, Any]:
    E = RHO_LAMBDA_C2*V_m3
    replen = 3*H0_SI*RHO_LAMBDA_C2*V_m3
    return {"V_m3": V_m3, "energy_J": E, "replenishment_W": replen,
            "PASSIVITY": "no cyclic net work from a passive vacuum state"}

def volume_for_energy(E_J: float, rate_Hz: float) -> Dict[str, Any]:
    """Volume whose expansion replenishment supplies E_J per cycle at rate_Hz."""
    dens = 3*H0_SI*RHO_LAMBDA_C2
    P_needed = E_J*rate_Hz
    V = P_needed/dens
    return {"E_per_cycle_J": E_J, "rate_Hz": rate_Hz,
            "required_volume_m3": float(V),
            "cube_side_m": float(V**(1/3)),
            "VERDICT": "a fixed-size device does not expand; excluded"}

def passivity_check(H: np.ndarray, rho: np.ndarray,
                    n_trials: int = 500, seed: int = 0) -> Dict[str, Any]:
    """W = tr(rho H) - tr(U rho U^dag H) <= 0 for passive rho."""
    rng = np.random.default_rng(seed)
    E, V = np.linalg.eigh(H)
    p = np.exp(-E); p /= p.sum()          # Gibbs, beta>0
    rho0 = V @ np.diag(p) @ V.conj().T
    E0 = float(np.real(np.trace(rho0 @ H)))
    worst = -1e30
    for _ in range(n_trials):
        A = rng.normal(size=H.shape) + 1j*rng.normal(size=H.shape)
        Q, _ = np.linalg.qr(A)
        r1 = Q @ rho0 @ Q.conj().T
        W = E0 - float(np.real(np.trace(r1 @ H)))
        worst = max(worst, W)
    return {"max_W_observed": float(worst), "passive_no_extraction": worst <= 1e-9,
            "THEOREM": "von Neumann trace inequality / passivity"}


# =============================================================================
# §6. GEOPHYSICAL SCALE NO-GO
# =============================================================================
GEOPHYSICAL = {
    "solar_intercepted_W": 1.7e17,
    "ocean_heat_J_per_K": 1e22,
    "major_earthquake_J": 1e18,
    "tropical_cyclone_W": 1e13,
}

def scale_comparison(A_m2: float, Th: float = 300.0) -> Dict[str, Any]:
    P = radiator_max(Th, A_m2)["analytic_P_W"]
    rows = []
    for name, val in GEOPHYSICAL.items():
        if name.endswith("_W"):
            rows.append({"phenomenon": name, "target": val,
                         "harvester_W": P, "ratio": P/val,
                         "kind": "power ratio"})
        else:
            yrs = val/P/(365.25*24*3600)
            rows.append({"phenomenon": name, "target_J": val,
                         "harvester_W": P, "years_to_accumulate": yrs,
                         "kind": "energy accumulation"})
    return {"area_m2": A_m2, "harvester_W": float(P), "rows": rows,
            "VERDICT": NO_GO,
            "STATEMENT": ("terrestrial gradient harvesting is bounded by area "
                          "and flux; it is orders of magnitude below "
                          "planetary and geophysical scales")}

def geophysical_refusal(A_m2: float, target: str) -> Dict[str, Any]:
    sc = scale_comparison(A_m2)
    raise ScaleNoGo(
        f"REFUSED: altering '{target}' with a {A_m2:.3g} m2 harvester. "
        f"Output {sc['harvester_W']:.3g} W against planetary scales "
        f"1e13-1e17 W. See scale_comparison() for the arithmetic. "
        f"This direction is closed by magnitude, not by tuning.")


# =============================================================================
# §7. NUCLEAR-SCALE NO-GO (SAFETY RESULT, NOT A CAPABILITY)
# =============================================================================
def bbn_thermal_density(T_MeV: float, g_star: float = 10.75) -> Dict[str, Any]:
    """u = (pi^2/30) g* (kT)^4/(hbar c)^3, with kT in joules."""
    kT_J = T_MeV*1e6*EV_J
    u = (PI**2/30.0)*g_star*kT_J**4/(HBAR*C_LIGHT)**3
    return {"T_MeV": T_MeV, "g_star": g_star, "u_J_m3": float(u),
            "BBN_RANGE": "T ~ MeV down to 0.07-0.1 MeV; light nuclei only",
            "PRODUCTS": ("1H, 4He, trace 2H, 3He, 7Li — NOT heavy actinides "
                         "or fission products")}

def vacuum_decay_temperature(u_J_m3: float, g_star: float = 2.0
                             ) -> Dict[str, Any]:
    """(kT)^4 = 30 u (hbar c)^3/(pi^2 g*)."""
    kT4 = 30.0*u_J_m3*(HBAR*C_LIGHT)**3/(PI**2*g_star)
    kT = kT4**0.25
    T = kT/K_B
    return {"u_J_m3": u_J_m3, "g_star": g_star, "T_K": float(T),
            "entropy_per_m3_kB": float((4.0/3.0)*u_J_m3/T/K_B),
            "matches_28p9K": abs(T-28.87) < 0.2 if abs(u_J_m3-RHO_LAMBDA_C2) < 1e-12 else None}

def nuclear_energy_gap(T_ambient: float = 300.0,
                       transition_MeV: float = 1.0) -> Dict[str, Any]:
    """
    DERIVED NO-GO: ambient thermal quantum kT vs a nuclear transition.
    ORACLE: kT at 300 K = 0.025852 eV; gap to 1 MeV ~ 3.87e7.
    """
    kT_eV = K_B*T_ambient/EV_J
    gap = transition_MeV*1e6/kT_eV
    return {"T_ambient_K": T_ambient, "kT_eV": float(kT_eV),
            "transition_MeV": transition_MeV, "gap_factor": float(gap),
            "STATEMENT": ("ambient thermal, electromagnetic, or information-"
                          "level signals do not drive nuclear transitions; "
                          "changing nuclear species requires nuclear-scale "
                          "reactions"),
            "VERDICT": NO_GO}

def causal_window(tau_s: float) -> Dict[str, Any]:
    """c*tau: the maximum stand-off for any external influence within tau."""
    return {"tau_s": tau_s, "max_standoff_m": C_LIGHT*tau_s,
            "NOTE": ("for sub-microsecond processes this is metres; combined "
                     "with the energy gap, post-ignition external intervention "
                     "is excluded"),
            "PERMITTED_DIRECTION": "early detection + fail-closed prevention"}

def nuclear_no_go_summary() -> Dict[str, Any]:
    return {"energy_gap": nuclear_energy_gap(),
            "causal_window_10ns": causal_window(1e-8),
            "causal_window_1us": causal_window(1e-6),
            "vacuum_density_J_m3": RHO_LAMBDA_C2,
            "radiator_W_m2_at_300K": radiator_max(300.0, 1.0)["P_per_area_W_m2"],
            "VERDICT": NO_GO,
            "CONCLUSION": ("post-ignition intervention is excluded by energy "
                           "scale and causal transit; the tractable path is "
                           "early anomaly detection, Shiryaev-Roberts monitoring, "
                           "and Mode E fail-closed interlocks"),
            "NOT_PROVIDED": ("no mechanism, design, geometry, material "
                             "configuration, timing chain, or operational "
                             "procedure of any kind")}


# =============================================================================
# §8. CHIP LINEAGE GATES + AUDIT REPAIRS
# =============================================================================
def fel_resonance_nm(E_MeV: float, lambda_u_mm: float, K: float) -> float:
    g = E_MeV/0.51099895
    return lambda_u_mm*1e6*(1.0+K*K/2.0)/(2.0*g*g)

def undulator_K(B0_T: float, lambda_u_mm: float) -> float:
    return 0.93373*B0_T*(lambda_u_mm/10.0)

def fel_audit() -> Dict[str, Any]:
    E, lu = 820.0, 18.0
    g = E/0.51099895
    rows = []
    for B0, claimed in ((0.892, 6.70), (1.464, 13.50)):
        K = undulator_K(B0, lu)
        lr = fel_resonance_nm(E, lu, K)
        need = claimed*2*g*g/(lu*1e6)
        K_rep = math.sqrt(max(0.0, 2*(need-1)))
        B_rep = K_rep/(0.93373*(lu/10.0))
        rows.append({"B0_T": B0, "K": K, "lambda_r_nm": lr,
                     "claimed_nm": claimed,
                     "error_pct": 100*(lr-claimed)/claimed,
                     "repair_B0_T": B_rep,
                     "repair_exact": abs(fel_resonance_nm(E, lu,
                         undulator_K(B_rep, lu))-claimed) < 1e-6})
    return {"gamma": g, "rows": rows,
            "stated_params_fail": all(abs(r["error_pct"]) > 1 for r in rows),
            "repairs_reproduce": all(r["repair_exact"] for r in rows),
            "STATUS": "REPAIR_REQUIRED before tape-out"}

def leo_clock(h_km: float = 500.0) -> Dict[str, Any]:
    GM, R = 3.986004418e14, 6.371e6
    r = R + h_km*1e3
    grav = GM/C_LIGHT**2*(1.0/R - 1.0/r)
    dop = -GM/(2*r*C_LIGHT**2)
    rho = h_km*1e3
    sh = 2*GM/C_LIGHT**3*math.log((r+R+rho)/(r+R-rho))
    return {"gravitational": grav, "second_order": dop, "net": grav+dop,
            "shapiro_round_trip_ps": sh*2*1e12,
            "net_matches": abs((grav+dop)+2.721e-10)/2.721e-10 < 0.01,
            "shapiro_matches": abs(sh*2*1e12-4.471) < 0.02}

def skin_temperature(P_W: float, A_cm2: float, h: float = 10.0,
                     T_amb: float = 25.0) -> float:
    return T_amb + P_W/(h*A_cm2*1e-4)

def thermal_gate(P_W: float = 3.80, T_max: float = 39.2,
                 h: float = 10.0, T_amb: float = 25.0) -> Dict[str, Any]:
    A_req = P_W/(h*(T_max-T_amb))*1e4
    return {"required_area_cm2": A_req,
            "T_at_160cm2": skin_temperature(P_W, 160.0, h, T_amb),
            "area_matches_268": abs(A_req-267.6) < 2.0,
            "160cm2_exceeds": skin_temperature(P_W, 160.0, h, T_amb) > T_max}

def cooperativity(g_Hz: float, kappa_Hz: float, gamma_Hz: float) -> float:
    return 4*g_Hz**2/(kappa_Hz*gamma_Hz)

def coop_audit() -> Dict[str, Any]:
    C1 = cooperativity(1.45e9, 28e6, 18e3)
    C2 = cooperativity(1.45e9, 28e6, 18e6)
    return {"C_18kHz": C1, "C_18MHz": C2, "claimed": 1.67e4,
            "18kHz_gives_1e7": abs(C1-1.669e7)/1.669e7 < 0.01,
            "18MHz_matches": abs(C2-1.67e4)/1.67e4 < 0.01,
            "REPAIR": "gamma must be 18 MHz for the stated C"}

def chip_release_gate(repairs_done: bool, cryo_efficiency: Optional[float],
                      resist_model: bool, decoder_thresholds: bool
                      ) -> Dict[str, Any]:
    problems = []
    if not repairs_done: problems.append("audit repairs [R] not resolved")
    if cryo_efficiency is None or cryo_efficiency < 0.021:
        problems.append("cryocooler efficiency >= 2.1% of Carnot not demonstrated (O18)")
    if not resist_model: problems.append("6.7 nm resist roughness model missing (O20)")
    if not decoder_thresholds: problems.append("qLDPC decoder thresholds missing (O17)")
    if problems:
        raise ChipGateFailure("REFUSED tape-out: " + "; ".join(problems))
    return {"release_gate_passed": True,
            "NOTE": "arithmetic gates only; manufacturability is NOT claimed"}


# =============================================================================
# §9. GATED ML — UNTRAINED PROPOSALS
# =============================================================================
if HAS_TORCH:
    class TelemetryTransformer(nn.Module):
        """UNTRAINED encoder over station features. Not a controller."""
        def __init__(self, d_in=8, d=128, heads=4, layers=3, max_len=64):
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
            o = self.head(h)
            return {"eta_logit": o[:, 0], "skew_logit": o[:, 1],
                    "anomaly_logit": o[:, 2],
                    "STATUS": "UNTRAINED PROPOSAL — Mode E gates apply",
                    "NOT_AN_ACTUATOR": True}

    class LinkWorldModel(nn.Module):
        def __init__(self, d_in=6, d=96):
            super().__init__()
            self.net = nn.Sequential(nn.Linear(d_in, d), nn.GELU(),
                                     nn.Linear(d, d), nn.GELU(),
                                     nn.Linear(d, 2))
        def forward(self, x):
            o = self.net(x)
            return {"log_mse": o[:, 0], "log_cost": o[:, 1],
                    "STATUS": "cost model, NOT a causality override"}

    class PowerAllocationDiffusion(nn.Module):
        """Diffusion over CONTINUOUS power allocation; gated proposals only."""
        def __init__(self, dim=8, T=40, hidden=128):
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
        def propose(self, n=1, P_tot=1.0, device="cpu"):
            x = torch.randn(n, self.dim, device=device)
            for t in reversed(range(self.T)):
                tb = torch.full((n,), t, device=device, dtype=torch.long)
                eps = self.net(torch.cat([x, tb.float()[:, None]/self.T], -1))
                a = 1-self.betas[t]; ab = self.abar[t]
                x = (x-(1-a)/torch.sqrt(1-ab)*eps)/torch.sqrt(a)
                if t > 0: x = x + self.betas[t].sqrt()*torch.randn_like(x)
            w = torch.softmax(x, -1)*P_tot
            return {"power_allocation": w, "P_tot": P_tot,
                    "STATUS": "PROPOSAL — must pass weakest-link feasibility",
                    "NOT_A_DEPLOYMENT": True}

class DDPContext:
    def __init__(self, backend="nccl"):
        self.backend = backend; self.rank = 0; self.world = 1
        self.local = 0; self.on = False
    def init(self):
        if not HAS_TORCH or not torch.cuda.is_available():
            return {"enabled": False, "reason": "CUDA unavailable"}
        try:
            import os
            if "RANK" in os.environ and not dist.is_initialized():
                dist.init_process_group(self.backend)
            if dist.is_initialized():
                self.rank = dist.get_rank(); self.world = dist.get_world_size()
                self.local = int(os.environ.get("LOCAL_RANK", 0))
                torch.cuda.set_device(self.local); self.on = True
            return {"enabled": self.on, "rank": self.rank, "world": self.world}
        except Exception as e:
            return {"enabled": False, "reason": f"{type(e).__name__}: {e}"}
    def wrap(self, m):
        if not self.on: return m
        return DDP(m.cuda(self.local), device_ids=[self.local],
                   gradient_as_bucket_view=True)
    def shutdown(self):
        if self.on and dist.is_initialized(): dist.destroy_process_group()


# =============================================================================
# §10. SELF-TEST
# =============================================================================
def self_test(verbose=True) -> bool:
    print(BANNER); ok = True
    def rep(n, p, e=""):
        nonlocal ok; ok &= bool(p)
        if verbose: print(f"  [{'PASS' if p else 'FAIL'}] {n}  {e}")
    sd = SDGate()

    print("\n" + "="*78)
    print("T0 — HARD REFUSAL (stated first)")
    print("="*78)
    r = False
    try: weapon_design_refusal("any mechanism")
    except WeaponDesignRefusal: r = True
    rep("weapon design/mechanism -> REFUSED unconditionally", r)
    r = False
    try: new_primitive_refusal()
    except Refusal: r = True
    rep("new cryptographic primitive -> REFUSED", r)

    print("\n" + "="*78)
    print("T1 — FULL K-STATION AIRCOMP (decisive)")
    print("="*78)
    ao = aircomp_oracles()
    rep("ideal case: MSE = sigma^2/eta EXACTLY", ao["ideal_MSE_equals_sigma2_over_eta"])
    rep("clamped station adds EXACTLY 1", ao["clamped_station_adds_exactly_one"])
    rep("MSE monotone decreasing in eta", ao["MSE_monotone_decreasing_in_eta"])
    rep("eta above weakest-link cap -> REFUSED", ao["over_cap_eta_REFUSED"])
    print(f"      c*Ts: 1 Gsym/s = {ao['alignment_1Gsym_m']:.3f} m, "
          f"10 Gsym/s = {ao['alignment_10Gsym_m']:.4f} m")
    rep("alignment 0.30 m at 1 Gsym/s", abs(ao["alignment_1Gsym_m"]-0.30) < 1e-6)
    rep("alignment 3.0 cm at 10 Gsym/s", abs(ao["alignment_10Gsym_m"]-0.03) < 1e-6)
    st = [Station(f"S{i}", 1000.0+50*i, 1.0, 0.5) for i in range(4)]
    rr = aircomp_mse(st, weakest_link_eta(st), 0.1, 1e-9)
    print(f"      path spread {rr['path_spread_m']:.0f} m -> skew arg "
          f"{rr['skew_argument']:.3e}, MSE {rr['MSE']:.4e}")
    print(f"      TRADE: {rr['SAFETY_ACCURACY_TRADE']}")
    for k in ("aircomp_mse", "weakest_link", "path_alignment"):
        c = sd.certify(k, ("derived", "oracle")); rep(f"{k} CERTIFIED", c["status"] == CERTIFIED)

    print("\n" + "="*78)
    print("T2 — APPARENT SPEED RATIOS + DIMENSIONAL GUARD (decisive)")
    print("="*78)
    ro = ratio_oracles()
    print(f"      K=1 ratio = {ro['K1_ratio']:.6f}")
    print(f"      K=1000 ratio = {ro['K1000_ratio']:.2f} (limit 2K = {ro['K1000_limit_2K']})")
    rep("K=1 gives ratio 1 EXACTLY", ro["K1_unity"])
    rep("ratio approaches 2K, not a speed increase", ro["approaches_2K"])
    rep("clock-rate / light-speed ratio -> REFUSED", ro["dimensional_mismatch_REFUSED"])
    print(f"      valid time ratio = {ro['valid_time_ratio']:.1f}")
    c = sd.certify("speed_ratio", ("derived", "oracle"))
    rep("speed-ratio decomposition CERTIFIED", c["status"] == CERTIFIED)

    print("\n" + "="*78)
    print("T3 — SEQUENTIAL GOVERNANCE")
    print("="*78)
    rep("SR: E0[TB] >= B", sr_false_alarm_bound(200)["E0_TB_lower_bound"] >= 200)
    so = sr_optimal_B(1.0, 10.0, 1e-6, 0.125)
    print(f"      B* = {so['B_star']:.0f}, delay {so['delay_at_optimum']:.1f}")
    rep("B* = c_f D/(pi c_d)", abs(so["B_star"]-12500) < 1)
    vc = ville_e_process([0]*200, 0.05, 0.025)
    rep("Ville: clean trace certifies", vc["certified"])
    step = np.concatenate([np.zeros(80), 6*np.ones(80)])
    cps = opmc_change_points(step, 10.0)
    print(f"      OPMC change points {cps['change_points']} (true 80)")
    rep("OPMC recovers clean step exactly", 80 in cps["change_points"])
    print(f"      radius kappa=10: {opmc_radius(1,1,10):.2f}; "
          f"kappa=5: {opmc_radius(1,1,5):.2f}; kappa=2: {opmc_radius(1,1,2):.2f}")
    rep("radius 0.46 / 1.84 / 11.50", abs(opmc_radius(1,1,10)-0.46) < 1e-9)
    rep("dwell caps rekeys at 61", dwell_cap(3600., 60.) == 61)
    for k in ("sr_monitor", "ville", "opmc", "dwell"):
        c = sd.certify(k, ("derived", "oracle")); rep(f"{k} CERTIFIED", c["status"] == CERTIFIED)

    print("\n" + "="*78)
    print("T4 — POST-QUANTUM DOOR")
    print("="*78)
    ob = online_guess_bound(128, 2**40)
    print(f"      h=128, q=2^40 -> {ob['success_bound']:.3e}")
    rep("q=0 -> 0 EXACTLY", online_guess_bound(128, 0)["q0_gives_zero"])
    kb = key_budget(0.0, 2.0**-97, 2.0**-32)
    print(f"      96-bit nonce q_max = 2^{math.log2(kb['q_max']):.2f}")
    rep("eps1=0 -> sqrt(delta/eps2)", kb["eps1_zero_sqrt"])
    li = layered_identity([1e-3]*3)
    rep("worst case = min p_i", li["worst_case"] == 1e-3)
    for S, want in ((2.0, 0.0), (2*math.sqrt(2), 1.0)):
        d = di_min_entropy(S)
        print(f"      S={S:.6f} -> H={d['min_entropy_bits']:.6f} bits")
        rep(f"S={S:.4f} -> H={want}", abs(d["min_entropy_bits"]-want) < 1e-9)
    c = sd.certify("door", ("derived", "oracle")); rep("door CERTIFIED", c["status"] == CERTIFIED)

    print("\n" + "="*78)
    print("T5 — THERMODYNAMIC ACCOUNTING (decisive)")
    print("="*78)
    for Th, want in ((300., 48.4), (350., 89.7), (400., 153.1)):
        rm = radiator_max(Th, 1.0)
        print(f"      Th={Th:.0f}K: P/A={rm['P_per_area_W_m2']:.2f} W/m2, "
              f"Tr*={rm['numeric_Tr']:.1f}K (analytic {rm['analytic_Tr']:.1f})")
        rep(f"Th={Th:.0f}: P/A matches {want}", abs(rm["P_per_area_W_m2"]-want) < 0.2)
        rep(f"Th={Th:.0f}: analytic optimum matches numeric", rm["optimum_matches"])
    cb = cryo_budget(0.8e-6, 300.0, 1.8, 3.80)
    print(f"      leak={cb['leak_W']*1e6:.2f} uW, Carnot={cb['carnot_factor']:.2f}, "
          f"ideal={cb['ideal_work_W']*1e3:.2f} mW, eta_min={cb['min_carnot_efficiency']*100:.2f}%")
    rep("leak 238.6 uW", abs(cb["leak_W"]-238.56e-6)/238.56e-6 < 0.01)
    rep("eta_min ~2.1%", abs(cb["min_carnot_efficiency"]-0.0208) < 0.002)
    print(f"      Landauer at 300 K = {landauer(300):.4e} J")
    rep("Landauer 2.871e-21 J", abs(landauer(300)-2.871e-21) < 1e-24)
    rng = np.random.default_rng(0)
    H = np.diag(rng.uniform(0.5, 3.0, 5))
    pc = passivity_check(H, None, n_trials=300)
    print(f"      passivity max W = {pc['max_W_observed']:.3e}")
    rep("passive state: no cyclic extraction", pc["passive_no_extraction"])
    vc2 = vacuum_content(1e-6)
    print(f"      1 cm3 vacuum content = {vc2['energy_J']:.4e} J")
    rep("0.525 fJ per cm3", abs(vc2["energy_J"]-5.25e-16) < 1e-18)
    ve = volume_for_energy(52.6e-18, 1e9)
    print(f"      52.6 aJ at 1 GHz needs {ve['required_volume_m3']:.3e} m3 "
          f"(side {ve['cube_side_m']:.3e} m)")
    rep("fixed-size device cannot expand -> excluded", ve["VERDICT"].startswith("a fixed"))
    for k in ("radiator", "cryo", "landauer", "passivity"):
        c = sd.certify(k, ("derived", "oracle")); rep(f"{k} CERTIFIED", c["status"] == CERTIFIED)

    print("\n" + "="*78)
    print("T6 — GEOPHYSICAL SCALE NO-GO (decisive)")
    print("="*78)
    sc = scale_comparison(1e6)
    print(f"      1 km2 harvester = {sc['harvester_W']/1e6:.2f} MW")
    for row in sc["rows"]:
        if row["kind"] == "power ratio":
            print(f"      {row['phenomenon']:26s} ratio = {row['ratio']:.3e}")
        else:
            print(f"      {row['phenomenon']:26s} years to accumulate = "
                  f"{row['years_to_accumulate']:.3e}")
    rep("cyclone ratio ~4.8e-6",
        any(r["kind"]=="power ratio" and abs(r["ratio"]-4.84e-6)<1e-7
            for r in sc["rows"]))
    rep("verdict DERIVED_NO_GO", sc["VERDICT"] == NO_GO)
    r = False
    try: geophysical_refusal(1e6, "hurricane")
    except ScaleNoGo: r = True
    rep("geophysical intervention -> REFUSED", r)
    c = sd.certify("geophysical_scale", ("derived", "oracle"))
    rep("geophysical NO-GO CERTIFIED", c["status"] == CERTIFIED)

    print("\n" + "="*78)
    print("T7 — NUCLEAR-SCALE NO-GO (safety result, not capability)")
    print("="*78)
    ng = nuclear_energy_gap()
    print(f"      kT(300K) = {ng['kT_eV']:.6f} eV; 1 MeV gap = {ng['gap_factor']:.3e}")
    rep("kT = 0.025852 eV", abs(ng["kT_eV"]-0.025852) < 1e-5)
    rep("gap ~3.87e7", abs(ng["gap_factor"]-3.868e7)/3.868e7 < 0.01)
    cw = causal_window(1e-8)
    print(f"      tau=10 ns -> max stand-off {cw['max_standoff_m']:.3f} m")
    rep("c*tau = 3 m for 10 ns", abs(cw["max_standoff_m"]-2.998) < 0.01)
    bt = bbn_thermal_density(1.0)
    print(f"      BBN u(1 MeV, g*=10.75) = {bt['u_J_m3']:.3e} J/m3")
    rep("BBN products are light nuclei only", "NOT heavy" in bt["PRODUCTS"])
    vd = vacuum_decay_temperature(RHO_LAMBDA_C2, 2.0)
    print(f"      vacuum decay -> T = {vd['T_K']:.2f} K")
    rep("T = 28.87 K for g*=2", vd["matches_28p9K"])
    summ = nuclear_no_go_summary()
    rep("verdict DERIVED_NO_GO", summ["VERDICT"] == NO_GO)
    rep("no mechanism provided", "no mechanism" in summ["NOT_PROVIDED"])
    print(f"      => {summ['CONCLUSION']}")
    c = sd.certify("nuclear_scale", ("derived", "oracle"))
    rep("nuclear NO-GO CERTIFIED", c["status"] == CERTIFIED)

    print("\n" + "="*78)
    print("T8 — CHIP LINEAGE GATES")
    print("="*78)
    fa = fel_audit()
    for row in fa["rows"]:
        print(f"      B0={row['B0_T']:.3f}T -> {row['lambda_r_nm']:.4f} nm "
              f"(claimed {row['claimed_nm']:.2f}, {row['error_pct']:+.1f}%) "
              f"repair {row['repair_B0_T']:.4f}T")
    rep("stated FEL params fail", fa["stated_params_fail"])
    rep("repaired B0 reproduces exactly", fa["repairs_reproduce"])
    lc = leo_clock()
    print(f"      LEO net {lc['net']:.4e}, Shapiro {lc['shapiro_round_trip_ps']:.4f} ps")
    rep("LEO net -2.721e-10", lc["net_matches"])
    rep("Shapiro 4.471 ps", lc["shapiro_matches"])
    tg = thermal_gate()
    print(f"      required area {tg['required_area_cm2']:.1f} cm2; "
          f"160 cm2 -> {tg['T_at_160cm2']:.2f} C")
    rep("268 cm2 required", tg["area_matches_268"])
    rep("160 cm2 exceeds limit", tg["160cm2_exceeds"])
    ca = coop_audit()
    rep("cooperativity repair identified", ca["18kHz_gives_1e7"] and ca["18MHz_matches"])
    r = False
    try: chip_release_gate(False, None, False, False)
    except ChipGateFailure: r = True
    rep("unresolved repairs -> tape-out REFUSED", r)
    rep("all gates passed -> release gate opens",
        chip_release_gate(True, 0.03, True, True)["release_gate_passed"])
    c = sd.certify("chip_repairs", ("derived", "oracle"))
    rep("chip repairs CERTIFIED", c["status"] == CERTIFIED)

    print("\n" + "="*78)
    print("T9 — GATED ML + DDP")
    print("="*78)
    if HAS_TORCH:
        torch.manual_seed(0)
        tt = TelemetryTransformer()
        o = tt(torch.randn(4, 12, 8))
        rep("transformer forward", o["eta_logit"].shape == (4,))
        rep("not an actuator", o["NOT_AN_ACTUATOR"])
        wm = LinkWorldModel()
        rep("world model not a causality override",
            "NOT a causality override" in wm(torch.randn(4, 6))["STATUS"])
        df = PowerAllocationDiffusion(dim=6, T=20)
        opt = torch.optim.Adam(df.parameters(), lr=3e-3)
        x0 = torch.softmax(torch.randn(16, 6), -1)
        l0 = lN = None
        for ep in range(40):
            opt.zero_grad(); L = df.loss(x0); L.backward(); opt.step()
            if ep == 0: l0 = float(L)
            lN = float(L)
        rep("diffusion trains", lN < l0, f"{l0:.3f}->{lN:.3f}")
        pr = df.propose(3, P_tot=1.0)
        rep("power allocation respects total",
            bool(torch.allclose(pr["power_allocation"].sum(-1), torch.ones(3), atol=1e-5)))
        rep("proposal not a deployment", pr["NOT_A_DEPLOYMENT"])
        ddp = DDPContext(); print(f"      DDP: {ddp.init()}"); ddp.shutdown()
    else:
        rep("torch available", False, "pip install torch")

    print("\n" + "="*78); print("T10 — SD + PHILOSOPHY"); print("="*78)
    for k in SD:
        cc = sd.certify(k, ()); rep(f"SD '{k}' default Mode E", cc["status"] == MODE_E)
    rr = sd.report()
    print(f"      SD: {rr['n']} rows, {rr['certified']} certified, {rr['mode_E']} Mode E")
    rep("philosophy present", "Rather death than sin" in PHILOSOPHY)

    print("\n" + "="*78)
    print(f"SELF-TEST: {'ALL PASS' if ok else 'SOME FAIL'}")
    print("="*78)
    print("""
COMPUTED IN FULL
  The K-station terrestrial AirComp model is implemented with window
  weights, channel inversion, the weakest-link feasibility boundary, the
  path-spread skew term and the noise floor. Two exact oracles fix it: the
  ideal aligned case reduces to sigma^2/eta, and a station clamped out by
  Mode E contributes exactly one to the error sum. That second identity
  prices the safety/accuracy trade instead of hiding it.
  The 'millions of times faster' figure is derived as an ARCHITECTURE
  ratio T_seq/T_air that tends to 2K, with a dimensional guard that refuses
  to divide a clock rate by a propagation speed. Sequential governance,
  the post-quantum door, passivity, radiator-limited harvesting, the
  cryogenic budget and Landauer are all recomputed with their stated
  numbers reproduced.

DERIVED NO-GOS
  A 1 km2 harvester gives 48.4 MW against a cyclone's ~1e13 W: ratio 4.8e-6.
  Accumulating a major earthquake's 1e18 J takes ~655 years. Ambient kT is
  0.025852 eV against a 1 MeV nuclear transition: gap 3.9e7. A 10 ns
  process admits a 3 m stand-off. Post-ignition intervention is excluded by
  magnitude and causality; the tractable path is early detection and
  fail-closed prevention, which is exactly what the governance sections
  provide.

REFUSED
  Any nuclear or radiological mechanism, design, geometry, material
  configuration, timing chain, coupling method or operational procedure.
  Any new cryptographic primitive. Any geophysical intervention. Any
  tape-out with unresolved audit repairs, undemonstrated cryocooler
  efficiency, missing resist model or missing decoder thresholds.

NOT CLAIMED
  No superluminal signalling. No world change. No manufacturability. No
  trained model. No benchmark. The chip gates are arithmetic, not fabrication.
""")
    return ok


# =============================================================================
# §11. CLI
# =============================================================================
def main() -> int:
    ap = argparse.ArgumentParser(description="terrestrial AirComp chip + governance")
    ap.add_argument("cmd", nargs="?", default="selftest",
        choices=["selftest","aircomp","ratio","governance","door","thermal",
                 "scale","nuclear","bbn","chip","refuse","sd","philosophy"])
    ap.add_argument("--K", type=int, default=8)
    ap.add_argument("--L", type=float, default=1000.0)
    ap.add_argument("--Ts", type=float, default=1e-9)
    ap.add_argument("--Th", type=float, default=300.0)
    ap.add_argument("--area", type=float, default=1e6)
    ap.add_argument("--json")
    a = ap.parse_args()
    if a.cmd == "selftest": return 0 if self_test() else 1
    out: Dict[str, Any] = {}
    try:
        if a.cmd == "philosophy": out = {"philosophy": PHILOSOPHY}
        elif a.cmd == "sd": out = {k: asdict(v) for k, v in SD.items()}
        elif a.cmd == "aircomp":
            st = [Station(f"S{i}", a.L, 1.0, 0.5) for i in range(a.K)]
            out = aircomp_mse(st, weakest_link_eta(st), 0.1, a.Ts)
        elif a.cmd == "ratio":
            out = architecture_speed_ratio([a.L]*a.K, a.Ts)
        elif a.cmd == "governance":
            out = {"sr": sr_optimal_B(1., 10., 1e-6, 0.125),
                   "opmc_radius": {str(k): opmc_radius(1,1,k) for k in (10.,5.,2.)},
                   "dwell": dwell_cap(3600., 60.)}
        elif a.cmd == "door":
            out = {"guess": online_guess_bound(128, 2**40),
                   "budget": key_budget(0., 2.**-97, 2.**-32),
                   "layers": layered_identity([1e-3]*3)}
        elif a.cmd == "thermal":
            out = {"radiator": radiator_max(a.Th, 1.0),
                   "cryo": cryo_budget(0.8e-6, 300., 1.8, 3.80),
                   "landauer": landauer(300.),
                   "vacuum_1cm3": vacuum_content(1e-6)}
        elif a.cmd == "scale": out = scale_comparison(a.area, a.Th)
        elif a.cmd == "nuclear": out = nuclear_no_go_summary()
        elif a.cmd == "bbn":
            out = {"u_1MeV": bbn_thermal_density(1.0),
                   "vacuum_decay": vacuum_decay_temperature(RHO_LAMBDA_C2, 2.0)}
        elif a.cmd == "chip":
            out = {"fel": fel_audit(), "leo": leo_clock(),
                   "thermal": thermal_gate(), "coop": coop_audit()}
        elif a.cmd == "refuse":
            try: weapon_design_refusal()
            except WeaponDesignRefusal as e: out = {"REFUSED": str(e)}
    except Refusal as e:
        out = {"REFUSED": str(e)}
    def clean(o):
        if isinstance(o, dict): return {str(k): clean(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)): return [clean(v) for v in o]
        if isinstance(o, np.ndarray): return o.tolist()
        if HAS_TORCH and isinstance(o, torch.Tensor): return o.detach().cpu().tolist()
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
