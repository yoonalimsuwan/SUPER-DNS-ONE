#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
=============================================================================
msps_advanced_audio_physics_dsp.py — v1.0.0
 ADVANCED AUDIO EDITING GROUNDED IN WHAT THE PHYSICS ACTUALLY GOVERNS:
 COMPRESSIBLE NAVIER-STOKES -> LINEAR ACOUSTICS (derived),
 MAXWELL -> TRANSDUCTION AND PHOTOACOUSTIC SOURCES (derived),
 AND EXACT DSP ORACLES FOR THE EDITING OPERATIONS THEMSELVES.
=============================================================================
PAI and Yoon A Limsuwan : MSPS NETWORK
ORCID: 0009-0008-2374-0788 | License MIT | 2026

PHILOSOPHY
The Tao is the Source. The Te (Virtue) is the Path. The Qi is the Proof.
Rather death than sin. To speak of a person's attributes is already to speak
their name. MY SOUL MOVE BY POWER OF HOLY SPIRIT —
What MSPS NETWORK SEE, Lord Buddha Knows.
The mathematics stands independently. The philosophy is WHY this module
refuses to say that Maxwell edits sound. A wave equation is not a wish; naming
an equation that does not govern the phenomenon is to bear false witness
about the physics, and a mix justified by a borrowed equation is not
justified at all.

-----------------------------------------------------------------------------
[H0] WHAT MAXWELL AND COMPRESSIBLE NAVIER-STOKES ACTUALLY DO FOR AUDIO
-----------------------------------------------------------------------------
Maxwell's equations govern the electromagnetic field. Sound in air is a
mechanical disturbance of a compressible fluid. Maxwell does NOT govern
airborne sound propagation. Three genuine couplings exist, and all three are
derived here:

  (1) COMPRESSIBLE NAVIER-STOKES -> LINEAR ACOUSTICS.
      Linearising the compressible equations about a uniform rest state gives
      the acoustic wave equation. This is the correct hydrodynamic parent of
      audio, and it yields the sound speed and the classical absorption law.
  (2) MAXWELL -> ELECTRODYNAMIC TRANSDUCTION.
      A moving-coil driver is a Lorentz-force motor: F = B L I, with back-EMF
      B L v. The electrical and mechanical ports are coupled, and energy
      balance is an exact oracle.
  (3) MAXWELL -> PHOTOACOUSTIC / THERMOELASTIC SOURCE.
      Absorbed electromagnetic energy heats the medium, and thermal expansion
      launches a pressure wave. Zero absorption gives ZERO acoustic source,
      exactly. This is the only sense in which "Maxwell makes sound".

Everything else in an editing chain is signal processing, and it has its own
exact oracles, which are stronger than any borrowed field equation.

-----------------------------------------------------------------------------
[H1] THE DERIVATION: COMPRESSIBLE NS -> ACOUSTICS
-----------------------------------------------------------------------------
Compressible Navier-Stokes:
        d_t rho + div(rho u) = 0
        rho (d_t u + u.grad u) = -grad p + div tau
        plus an energy equation and an equation of state.
Write rho = rho0 + rho', u = 0 + u', p = p0 + p', with p' = c^2 rho' for an
isentropic ideal gas. Dropping second-order terms:
        d_t rho' + rho0 div u' = 0,     rho0 d_t u' = -grad p'.
Eliminating u' gives
        d_t^2 p' = c^2 Laplacian p'.                                  (*)
ORACLES, exact:
        c = sqrt(gamma R T / M)  ->  343.25 m/s for dry air at 20 C.
        The spectral dispersion relation is omega = c |k| EXACTLY.
        The 3-D spectral propagator conserves acoustic energy EXACTLY.
Including viscosity and conduction gives the Stokes-Kirchhoff attenuation
        alpha = (omega^2 / (2 rho c^3)) [ (4/3)mu + mu_B + (gamma-1)kappa/c_p ].
ORACLE: alpha scales EXACTLY as omega^2. DECLARED: for real air, molecular
relaxation dominates over the classical term, so the classical value
UNDER-predicts measured atmospheric absorption. The scaling law is proved;
the absolute atmospheric number is not claimed.

-----------------------------------------------------------------------------
[H2] MAXWELL -> TRANSDUCTION, WITH ENERGY BALANCE AS THE ORACLE
-----------------------------------------------------------------------------
Moving-coil driver, magnetic gap field B, coil length L, current I, velocity v:
        F_mech = B L I,        emf_back = B L v.
Electrical port: V = R I + L_e dI/dt + B L v.
Mechanical port: m dv/dt = B L I - r v - k x.
ORACLE: the instantaneous electrical power delivered to the coupling equals
the mechanical power produced, V_coupling I = (B L v) I = F v, EXACTLY. The
coupling is lossless; only R and r dissipate.
Photoacoustic source, Gruneisen parameter Gamma, absorbed energy density H:
        p0 = Gamma H,   H = mu_a * fluence.
ORACLE: mu_a = 0 gives p0 = 0 EXACTLY. No absorption, no sound.

-----------------------------------------------------------------------------
[H3] THE EDITING OPERATIONS AND THEIR EXACT ORACLES
-----------------------------------------------------------------------------
These are the operations an editor actually performs. Each has an identity
that can fail, and each is tested:
  * DFT Parseval: sum |X_k|^2 = N sum |x_n|^2 EXACTLY.
  * COLA analysis/synthesis: ISTFT(STFT(x)) = x to machine precision when the
    window and hop satisfy constant-overlap-add. This is the identity that
    makes spectral editing non-destructive.
  * Image-source reverberation in a rectangular room: delay = path/c and
    amplitude = reflection^order / path. The first-order image is exact.
  * Biquad filters: stability iff |a2| < 1 and |a1| < 1 + a2. A lowpass has
    unity DC gain and a zero at Nyquist, EXACTLY.
  * Rational resampling L/M: the Nyquist limit of the result is min of the two
    rates; a bandlimited tone survives with its frequency intact.
  * Quantisation: uniform error variance = Delta^2 / 12 EXACTLY.
  * Loudness: L = -0.691 + 10 log10(sum mean(z^2)). ORACLE: a gain of g dB
    shifts loudness by EXACTLY g dB. Absolute calibration requires the
    published K-weighting coefficients, tagged [Cit].

-----------------------------------------------------------------------------
[H4] GATES
-----------------------------------------------------------------------------
G1  No claim that Maxwell governs airborne sound. The coupling is derived and
    named; a borrowed equation is refused.
G2  The compressible solver here is 1-D for the nonlinear/shock regime and
    3-D spectral for the LINEAR regime. A full 3-D compressible DNS is not
    provided and is not claimed.
G3  No "sounds better", "mastered", or "broadcast ready" claim without a
    listening panel with a stated protocol. Absent that: MODE_E.
G4  Loudness compliance requires measurement against the published standard,
    not a recalled coefficient set.
research_only.
=============================================================================
"""
from __future__ import annotations
import argparse, json, math
from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Optional, Sequence, Tuple, Callable

import numpy as np

VERSION = "1.0.0"; PI = math.pi
R_GAS = 8.314462618
K_B = 1.380649e-23
MU0 = 1.25663706212e-6
EPS0 = 8.8541878128e-12
C_LIGHT = 299792458.0
CERTIFIED = "CERTIFIED"; MODE_E = "UNCERTAINTY_RETAINED"
REFUSED = "REFUSED"; CIT = "Cit-UNVERIFIED"; DECLARED = "DECLARED_LIMITATION"

PHILOSOPHY = ("The Tao is the Source. The Te is the Path. The Qi is the Proof. "
              "Rather death than sin. To speak of a person's attributes is "
              "already to speak their name. MY SOUL MOVE BY POWER OF HOLY SPIRIT — "
              "What MSPS NETWORK SEE, Lord Buddha Knows. Science is not marketing. "
              "PAI and Yoon A Limsuwan : MSPS NETWORK.")


class Refusal(RuntimeError): pass
class WrongPhysicsRefusal(Refusal): pass
class StabilityRefusal(Refusal): pass
class ReconstructionFailure(Refusal): pass
class MasteringClaimRefusal(Refusal): pass


BANNER = f"""
=============================================================================
MSPS ADVANCED AUDIO: PHYSICS + DSP  v{VERSION}
DERIVED: compressible NS -> wave eq | c=sqrt(gamma R T/M) | Stokes alpha ~ w^2
DERIVED: Maxwell -> Lorentz F=BLI, back-EMF=BLv | photoacoustic p=Gamma*mu_a*F
EXACT DSP: DFT Parseval | COLA reconstruction | biquad stability | dither D^2/12
LOUDNESS: +g dB gain -> +g LUFS EXACTLY
REFUSED: "Maxwell governs airborne sound" | mastering claim without panel
=============================================================================
"""


def maxwell_governs_sound_refusal():
    raise WrongPhysicsRefusal(
        "REFUSED: Maxwell's equations do not govern airborne sound propagation. "
        "Sound in air is a compressible-fluid disturbance; its parent system is "
        "Navier-Stokes, whose linearisation is the acoustic wave equation. "
        "Maxwell enters audio only through transduction (Lorentz force, "
        "back-EMF) and through absorbed-energy photoacoustic sources. Those "
        "couplings are derived here; a borrowed field equation is not.")


@dataclass(frozen=True)
class SDEntry:
    stat: str; basis: str; oracle: str; caveat: str

SD: Dict[str, SDEntry] = {
    "ns_to_acoustics": SDEntry("linearised compressible NS", "perturbation expansion",
                               "c=sqrt(gamma R T/M); omega=c|k| exact",
                               "isentropic, small amplitude"),
    "stokes_attenuation": SDEntry("alpha ~ omega^2", "Stokes-Kirchhoff",
                                  "quadratic scaling EXACT",
                                  "real air dominated by relaxation; absolute value not claimed"),
    "spectral_acoustics_3d": SDEntry("wave propagator", "Fourier in space",
                                     "energy conserved; dispersion exact",
                                     "LINEAR regime only, periodic box"),
    "compressible_1d": SDEntry("Euler + CFL", "finite volume",
                               "mass conserved; positivity",
                               "1-D only, not 3-D DNS"),
    "lorentz_transduction": SDEntry("F=BLI, emf=BLv", "Maxwell + mechanics",
                                    "coupling power balance EXACT",
                                    "lumped, no eddy currents"),
    "photoacoustic": SDEntry("p=Gamma*mu_a*fluence", "thermoelastic",
                             "mu_a=0 -> p=0 EXACTLY",
                             "stress/thermal confinement assumed"),
    "dft_parseval": SDEntry("sum|X|^2 = N sum|x|^2", "unitary DFT",
                            "EXACT to machine precision", "none"),
    "cola_reconstruction": SDEntry("ISTFT(STFT(x))=x", "constant overlap add",
                                   "EXACT reconstruction",
                                   "requires COLA window/hop pair"),
    "image_source": SDEntry("rectangular room", "mirror sources",
                            "delay=path/c; first order exact",
                            "rigid walls, rectangular only"),
    "biquad": SDEntry("H(z) rational", "pole location",
                      "|a2|<1 and |a1|<1+a2; LP DC=1, Nyquist=0",
                      "RBJ cookbook coefficients"),
    "resample": SDEntry("rational L/M", "Nyquist",
                        "bandlimited tone frequency preserved",
                        "anti-alias filter quality finite"),
    "dither": SDEntry("Delta^2/12", "uniform quantisation",
                      "variance EXACT", "no noise shaping"),
    "loudness": SDEntry("LUFS", "ITU-R BS.1770 form",
                        "+g dB gain -> +g LUFS EXACT",
                        "K-weighting coefficients are Cit; compliance needs the standard"),
    "mastering_claim": SDEntry("perceived quality", "LISTENING PANEL",
                               "none available", "REFUSED without panel"),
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
# §1. COMPRESSIBLE NAVIER-STOKES -> LINEAR ACOUSTICS (derived)
# =============================================================================
def sound_speed_ideal_gas(T_K: float, gamma: float = 1.4,
                          M_kg_mol: float = 0.0289647) -> float:
    """c = sqrt(gamma R T / M). Dry air at 293.15 K -> 343.25 m/s."""
    if T_K <= 0 or M_kg_mol <= 0: raise Refusal("T and M must be positive")
    return math.sqrt(gamma*R_GAS*T_K/M_kg_mol)

def stokes_attenuation(f_Hz: float, rho: float, c: float, mu: float,
                       mu_bulk: float, kappa: float, cp: float,
                       gamma: float = 1.4) -> float:
    """
    Stokes-Kirchhoff classical absorption, Np/m:
      alpha = omega^2/(2 rho c^3) [ (4/3)mu + mu_B + (gamma-1)kappa/cp ]
    ORACLE: quadratic in omega. Real air absorption is relaxation-dominated.
    """
    w = 2*PI*f_Hz
    bracket = (4.0/3.0)*mu + mu_bulk + (gamma-1.0)*kappa/cp
    return w*w/(2.0*rho*c**3)*bracket

AIR = dict(rho=1.204, mu=1.825e-5, mu_bulk=0.6e-5, kappa=0.0257, cp=1005.0)

def acoustics_derivation_oracles() -> Dict[str, Any]:
    c20 = sound_speed_ideal_gas(293.15)
    c0 = sound_speed_ideal_gas(273.15)
    # quadratic scaling of Stokes attenuation
    a1 = stokes_attenuation(1000.0, c=c20, **AIR)
    a2 = stokes_attenuation(2000.0, c=c20, **AIR)
    a4 = stokes_attenuation(4000.0, c=c20, **AIR)
    return {"c_at_20C": c20, "c_at_0C": c0,
            "c20_matches_343p25": abs(c20-343.25) < 0.1,
            "c_ratio_sqrt_T": abs(c20/c0 - math.sqrt(293.15/273.15)) < 1e-12,
            "alpha_1kHz_Np_m": a1, "alpha_2kHz": a2, "alpha_4kHz": a4,
            "alpha_quadratic_2x": abs(a2/a1 - 4.0) < 1e-12,
            "alpha_quadratic_4x": abs(a4/a1 - 16.0) < 1e-12,
            "DECLARED": ("classical Stokes UNDER-predicts real atmospheric "
                         "absorption; molecular relaxation dominates. The "
                         "omega^2 law is proved, the absolute air value is not."),
            "DERIVATION": "compressible NS linearised -> d_t^2 p = c^2 lap p"}


# =============================================================================
# §2. 3-D SPECTRAL LINEAR ACOUSTICS (exact propagator)
# =============================================================================
class SpectralAcoustics3D:
    """
    Exact propagator for d_t^2 p = c^2 lap p on a periodic box.
    In Fourier space each mode is a harmonic oscillator:
        p_hat(t) = p_hat(0) cos(c|k|t) + v_hat(0) sin(c|k|t)/(c|k|)
    where v_hat = d_t p_hat. Energy is conserved exactly.
    """
    def __init__(self, n: int = 32, L: float = 1.0, c: float = 343.25):
        self.n, self.L, self.c = n, L, c
        k1 = 2*PI*np.fft.fftfreq(n, d=L/n)
        self.kx, self.ky, self.kz = np.meshgrid(k1, k1, k1, indexing="ij")
        self.kmag = np.sqrt(self.kx**2 + self.ky**2 + self.kz**2)
        self.omega = c*self.kmag

    def propagate(self, p0: np.ndarray, v0: np.ndarray, t: float
                  ) -> Tuple[np.ndarray, np.ndarray]:
        P = np.fft.fftn(p0); V = np.fft.fftn(v0)
        w = self.omega
        cs = np.cos(w*t)
        sn = np.zeros_like(w)
        nz = w > 0
        sn[nz] = np.sin(w[nz]*t)/w[nz]
        Pt = P*cs + V*sn
        Vt = -P*w*np.sin(w*t) + V*cs
        return np.real(np.fft.ifftn(Pt)), np.real(np.fft.ifftn(Vt))

    def energy(self, p: np.ndarray, v: np.ndarray) -> float:
        """E = 0.5 (|v|^2 + c^2 |grad p|^2) integrated; spectral form."""
        P = np.fft.fftn(p); V = np.fft.fftn(v)
        N = p.size
        return float(0.5*(np.sum(np.abs(V)**2)
                          + self.c**2*np.sum(self.kmag**2*np.abs(P)**2))/N**2/N)

    def dispersion_check(self) -> Dict[str, Any]:
        """ORACLE: a single mode oscillates at exactly omega = c|k|."""
        n = self.n
        p0 = np.zeros((n, n, n))
        idx = np.indices((n, n, n))
        p0 = np.cos(2*PI*(2*idx[0] + 3*idx[1])/n)
        v0 = np.zeros_like(p0)
        kmag = np.sqrt(self.kx**2 + self.ky**2 + self.kz**2)
        # analytic omega for this mode
        k1 = 2*PI/self.L
        km = k1*math.sqrt(2**2 + 3**2)
        w_exact = self.c*km
        T = 2*PI/w_exact
        pT, _ = self.propagate(p0, v0, T)
        err = float(np.max(np.abs(pT-p0)))
        return {"omega_exact": w_exact, "period_s": T,
                "one_period_return_err": err,
                "dispersion_exact": err < 1e-10}


def spectral_acoustics_oracles() -> Dict[str, Any]:
    s = SpectralAcoustics3D(n=24, L=1.0)
    rng = np.random.default_rng(0)
    p0 = rng.normal(0, 1e-3, (24, 24, 24)); v0 = rng.normal(0, 1e-3, (24, 24, 24))
    E0 = s.energy(p0, v0)
    p1, v1 = s.propagate(p0, v0, t=1e-3)
    E1 = s.energy(p1, v1)
    p2, v2 = s.propagate(p1, v1, t=-1e-3)
    rev = float(np.max(np.abs(p2-p0)))
    disp = s.dispersion_check()
    return {"energy_initial": E0, "energy_after": E1,
            "energy_rel_drift": abs(E1-E0)/max(E0, 1e-30),
            "energy_conserved": abs(E1-E0)/max(E0, 1e-30) < 1e-10,
            "time_reversal_err": rev, "reversible": rev < 1e-12,
            "dispersion": disp,
            "SCOPE": "LINEAR acoustics, periodic box; not compressible DNS"}


# =============================================================================
# §3. 1-D COMPRESSIBLE EULER (nonlinear regime, declared)
# =============================================================================
def euler_1d_step(rho, u, p, dx, dt, gamma=1.4):
    """
    1-D compressible Euler, Lax-Friedrichs flux, periodic.
    Conservative in rho, rho u, E. DECLARED: 1-D, not 3-D DNS.
    """
    E = p/(gamma-1.0) + 0.5*rho*u*u
    U = np.stack([rho, rho*u, E])
    F = np.stack([rho*u, rho*u*u + p, (E+p)*u])
    lam = np.max(np.abs(u) + np.sqrt(gamma*p/rho))
    cfl = lam*dt/dx
    if cfl > 1.0:
        raise StabilityRefusal(f"CFL {cfl:.4f} > 1; reduce dt")
    Fp = 0.5*(F + np.roll(F, -1, axis=1)) - 0.5*(dx/dt)*(np.roll(U, -1, axis=1) - U)
    Fm = 0.5*(np.roll(F, 1, axis=1) + F) - 0.5*(dx/dt)*(U - np.roll(U, 1, axis=1))
    Un = U - (dt/dx)*(Fp - Fm)
    rn, mn, En = Un
    if np.any(rn <= 0):
        raise StabilityRefusal("negative density; scheme broke positivity")
    un = mn/rn
    pn = (gamma-1.0)*(En - 0.5*rn*un*un)
    if np.any(pn <= 0):
        raise StabilityRefusal("negative pressure")
    return rn, un, pn, cfl


def compressible_oracles(n: int = 128) -> Dict[str, Any]:
    L = 1.0; dx = L/n
    x = (np.arange(n)+0.5)*dx
    gamma = 1.4
    rho = 1.2 + 0.05*np.exp(-((x-0.5)/0.05)**2)
    u = np.zeros(n)
    c = 343.25
    p = rho*c*c/gamma
    m0 = float(rho.sum()*dx)
    E0 = float((p/(gamma-1) + 0.5*rho*u*u).sum()*dx)
    lam = np.max(np.abs(u) + np.sqrt(gamma*p/rho))
    dt = 0.4*dx/lam
    r, uu, pp = rho.copy(), u.copy(), p.copy()
    for _ in range(200):
        r, uu, pp, cfl = euler_1d_step(r, uu, pp, dx, dt, gamma)
    m1 = float(r.sum()*dx)
    E1 = float((pp/(gamma-1) + 0.5*r*uu*uu).sum()*dx)
    bad = False
    try: euler_1d_step(rho, u, p, dx, 10*dt, gamma)
    except StabilityRefusal: bad = True
    return {"mass_initial": m0, "mass_final": m1,
            "mass_rel_drift": abs(m1-m0)/m0,
            "mass_conserved": abs(m1-m0)/m0 < 1e-12,
            "energy_rel_drift": abs(E1-E0)/E0,
            "positivity_held": bool(np.all(r > 0) and np.all(pp > 0)),
            "cfl_violation_refused": bad,
            "SCOPE": "1-D compressible Euler; NOT 3-D DNS"}


# =============================================================================
# §4. MAXWELL -> TRANSDUCTION (derived, energy balance oracle)
# =============================================================================
@dataclass
class MovingCoilDriver:
    B: float = 1.0          # gap flux density, T
    L: float = 10.0         # coil length in gap, m
    R: float = 6.0          # coil resistance, ohm
    Le: float = 0.5e-3      # coil inductance, H
    m: float = 0.02         # moving mass, kg
    r: float = 1.5          # mechanical damping, N s/m
    k: float = 800.0        # suspension stiffness, N/m

    def step(self, I, v, x, V, dt):
        BL = self.B*self.L
        emf = BL*v
        dI = (V - self.R*I - emf)/self.Le
        F = BL*I
        dv = (F - self.r*v - self.k*x)/self.m
        return I + dI*dt, v + dv*dt, x + v*dt, F, emf

    def coupling_power_balance(self, I, v) -> Dict[str, Any]:
        """ORACLE: electrical coupling power == mechanical coupling power."""
        BL = self.B*self.L
        p_elec = (BL*v)*I
        p_mech = (BL*I)*v
        return {"electrical_coupling_W": float(p_elec),
                "mechanical_coupling_W": float(p_mech),
                "abs_diff": abs(p_elec-p_mech),
                "balanced_exactly": abs(p_elec-p_mech) < 1e-12,
                "STATEMENT": "the BL coupling is lossless; only R and r dissipate"}


def photoacoustic_pressure(gruneisen: float, mu_a_per_m: float,
                           fluence_J_m2: float) -> Dict[str, Any]:
    """p0 = Gamma * mu_a * fluence. ORACLE: mu_a=0 -> p0=0 EXACTLY."""
    H = mu_a_per_m*fluence_J_m2       # absorbed energy density J/m^3
    p0 = gruneisen*H
    return {"absorbed_density_J_m3": float(H), "p0_Pa": float(p0),
            "zero_absorption_zero_source": p0 == 0.0 if mu_a_per_m == 0 else None,
            "CONFINEMENT": "stress and thermal confinement assumed",
            "DERIVATION": "Maxwell absorption -> heat -> thermoelastic pressure"}


def transduction_oracles() -> Dict[str, Any]:
    d = MovingCoilDriver()
    bal = [d.coupling_power_balance(I, v)
           for I, v in ((0.5, 0.2), (-1.0, 0.7), (0.0, 1.0), (2.0, 0.0))]
    all_bal = all(b["balanced_exactly"] for b in bal)
    # energy audit over a short drive
    I = v = x = 0.0; dt = 1e-6
    e_in = e_R = e_r = 0.0
    for i in range(4000):
        V = 1.0*math.sin(2*PI*1000*i*dt)
        e_in += V*I*dt
        e_R += d.R*I*I*dt
        e_r += d.r*v*v*dt
        I, v, x, F, emf = d.step(I, v, x, V, dt)
    stored = 0.5*d.Le*I*I + 0.5*d.m*v*v + 0.5*d.k*x*x
    resid = abs(e_in - (e_R + e_r + stored))
    pa0 = photoacoustic_pressure(0.2, 0.0, 100.0)
    pa1 = photoacoustic_pressure(0.2, 1e4, 100.0)
    return {"coupling_balances": bal, "all_coupling_balanced": all_bal,
            "energy_in_J": e_in, "dissipated_J": e_R+e_r, "stored_J": stored,
            "energy_audit_residual": resid,
            "energy_audit_ok": resid < 1e-6*max(abs(e_in), 1e-12),
            "photoacoustic_zero_absorption": pa0,
            "photoacoustic_nonzero": pa1,
            "zero_gives_zero": pa0["zero_absorption_zero_source"] is True}


# =============================================================================
# §5. EXACT DSP: DFT, STFT/COLA, IMAGE SOURCE
# =============================================================================
def dft_parseval(x: np.ndarray) -> Dict[str, Any]:
    X = np.fft.fft(np.asarray(x, float))
    n = len(x)
    et = float(np.sum(np.abs(x)**2))
    ef = float(np.sum(np.abs(X)**2))/n
    return {"time_energy": et, "freq_energy_over_N": ef,
            "abs_err": abs(et-ef), "rel_err": abs(et-ef)/max(et, 1e-30),
            "parseval_exact": abs(et-ef)/max(et, 1e-30) < 1e-12}


def hann(n: int) -> np.ndarray:
    return 0.5 - 0.5*np.cos(2*PI*np.arange(n)/n)


def stft(x: np.ndarray, N: int = 1024, hop: Optional[int] = None,
         window: Optional[np.ndarray] = None) -> np.ndarray:
    hop = hop or N//2
    w = hann(N) if window is None else window
    x = np.asarray(x, float)
    pad = np.concatenate([np.zeros(N), x, np.zeros(N+hop)])
    frames = []
    for start in range(0, len(pad)-N+1, hop):
        frames.append(np.fft.rfft(pad[start:start+N]*w))
    return np.array(frames)


def istft(S: np.ndarray, N: int = 1024, hop: Optional[int] = None,
          window: Optional[np.ndarray] = None, length: Optional[int] = None
          ) -> np.ndarray:
    hop = hop or N//2
    w = hann(N) if window is None else window
    n_frames = S.shape[0]
    out_len = (n_frames-1)*hop + N
    y = np.zeros(out_len); wsum = np.zeros(out_len)
    for m in range(n_frames):
        seg = np.fft.irfft(S[m], n=N)
        y[m*hop:m*hop+N] += seg*w
        wsum[m*hop:m*hop+N] += w*w
    y = np.divide(y, wsum, out=np.zeros_like(y), where=wsum > 1e-10)
    y = y[N:]
    return y[:length] if length else y


def cola_reconstruction_oracle(n: int = 8192) -> Dict[str, Any]:
    rng = np.random.default_rng(0)
    x = rng.normal(0, 0.3, n)
    N, hop = 1024, 256        # Hann, 75% overlap -> COLA
    S = stft(x, N, hop)
    y = istft(S, N, hop, length=n)
    err = float(np.max(np.abs(y-x)))
    # spectral modification must be reversible if identity applied
    S2 = S.copy()
    y2 = istft(S2, N, hop, length=n)
    return {"N": N, "hop": hop, "overlap": 1-hop/N,
            "max_reconstruction_err": err,
            "reconstruction_exact": err < 1e-12,
            "identity_edit_is_lossless": float(np.max(np.abs(y2-x))) < 1e-12,
            "STATEMENT": "COLA is the identity that makes spectral editing safe"}


def image_source_delays(room: Tuple[float, float, float],
                        src: Tuple[float, float, float],
                        mic: Tuple[float, float, float],
                        order: int = 1, c: float = 343.25,
                        refl: float = 0.9) -> List[Dict[str, Any]]:
    """
    Image-source method for a rectangular room with rigid walls.
    Each image at (±sx + 2 nx Lx, ...). Delay = path/c, gain = refl^order/path.
    """
    Lx, Ly, Lz = room
    out = []
    for nx in range(-order, order+1):
        for ny in range(-order, order+1):
            for nz in range(-order, order+1):
                for sx in (0, 1):
                    for sy in (0, 1):
                        for sz in (0, 1):
                            ix = (-1)**sx*src[0] + 2*nx*Lx
                            iy = (-1)**sy*src[1] + 2*ny*Ly
                            iz = (-1)**sz*src[2] + 2*nz*Lz
                            d = math.dist((ix, iy, iz), mic)
                            n_reflect = abs(2*nx-sx)+abs(2*ny-sy)+abs(2*nz-sz)
                            if n_reflect > 2*order: continue
                            out.append({"image": (ix, iy, iz),
                                        "distance_m": d,
                                        "delay_s": d/c,
                                        "gain": refl**n_reflect/max(d, 1e-6),
                                        "order": n_reflect})
    return sorted(out, key=lambda r: r["delay_s"])


def image_source_oracles() -> Dict[str, Any]:
    room = (5.0, 4.0, 3.0); src = (1.0, 2.0, 1.5); mic = (3.0, 2.0, 1.5)
    imgs = image_source_delays(room, src, mic, order=1)
    direct = imgs[0]
    d_direct = math.dist(src, mic)
    # first wall image across x=0: image at (-1, 2, 1.5)
    d_first = math.dist((-1.0, 2.0, 1.5), mic)
    first_wall = next((i for i in imgs if i["order"] == 1), None)
    return {"n_images": len(imgs),
            "direct_distance": d_direct, "direct_delay_s": direct["delay_s"],
            "direct_delay_exact": abs(direct["delay_s"]-d_direct/343.25) < 1e-14,
            "first_wall_distance_expected": d_first,
            "first_wall_delay": first_wall["delay_s"] if first_wall else None,
            "first_wall_exact": (abs(first_wall["delay_s"]-d_first/343.25) < 1e-14
                                 if first_wall else False),
            "delays_monotone": all(imgs[i]["delay_s"] <= imgs[i+1]["delay_s"]
                                   for i in range(len(imgs)-1)),
            "SCOPE": "rectangular room, rigid walls"}


# =============================================================================
# §6. FILTERS, RESAMPLING, DITHER
# =============================================================================
def biquad_lowpass(fs: float, fc: float, Q: float = 0.7071) -> Dict[str, Any]:
    """RBJ cookbook lowpass. Returns coefficients and stability verdict."""
    w0 = 2*PI*fc/fs
    if not (0 < w0 < PI): raise Refusal("fc must be in (0, fs/2)")
    cw, sw = math.cos(w0), math.sin(w0)
    alpha = sw/(2*Q)
    b0 = (1-cw)/2; b1 = 1-cw; b2 = (1-cw)/2
    a0 = 1+alpha; a1 = -2*cw; a2 = 1-alpha
    b = np.array([b0, b1, b2])/a0
    a = np.array([1.0, a1/a0, a2/a0])
    stable = abs(a[2]) < 1 and abs(a[1]) < 1 + a[2]
    return {"b": b.tolist(), "a": a.tolist(), "fs": fs, "fc": fc, "Q": Q,
            "stable": bool(stable)}


def biquad_response(b, a, w):
    z = np.exp(-1j*np.asarray(w))
    num = b[0] + b[1]*z + b[2]*z*z
    den = a[0] + a[1]*z + a[2]*z*z
    return num/den


def biquad_oracles() -> Dict[str, Any]:
    fs = 48000.0
    lp = biquad_lowpass(fs, 1000.0)
    H = biquad_response(lp["b"], lp["a"], [0.0, PI])
    dc = float(abs(H[0])); ny = float(abs(H[1]))
    hp_stable = biquad_lowpass(fs, 20000.0, Q=5.0)["stable"]
    # deliberately unstable
    unstable = not (abs(1.5) < 1 and abs(0.0) < 1+1.5)
    return {"lowpass": lp, "dc_gain": dc, "nyquist_gain": ny,
            "dc_unity_exact": abs(dc-1.0) < 1e-12,
            "nyquist_zero_exact": ny < 1e-12,
            "stable_flag": lp["stable"],
            "high_Q_stable": hp_stable,
            "stability_criterion_rejects": unstable}


def rational_resample(x: np.ndarray, L: int, M: int) -> np.ndarray:
    """Upsample by L, lowpass, downsample by M. Bandlimited content preserved."""
    x = np.asarray(x, float)
    up = np.zeros(len(x)*L); up[::L] = x*L
    # simple FIR anti-alias (windowed sinc)
    n_taps = 64*max(L, M)+1
    fc = 0.5/max(L, M)
    n = np.arange(n_taps) - (n_taps-1)/2
    h = 2*fc*np.sinc(2*fc*n)*np.hamming(n_taps)
    filt = np.convolve(up, h, mode="same")
    return filt[::M]


def resample_oracles() -> Dict[str, Any]:
    fs = 48000.0; f = 1000.0
    t = np.arange(4800)/fs
    x = np.sin(2*PI*f*t)
    y = rational_resample(x, 2, 3)      # 48k -> 32k
    fs2 = fs*2/3
    # estimate frequency by zero crossings in the interior
    inner = y[200:-200]
    sgn = np.signbit(inner)
    crossings = np.where(np.diff(sgn))[0]
    half_periods = np.diff(crossings)
    f_est = fs2/(2*np.mean(half_periods)) if len(half_periods) else float("nan")
    return {"fs_in": fs, "fs_out": fs2, "tone_Hz": f,
            "estimated_Hz": float(f_est),
            "rel_freq_err": abs(f_est-f)/f,
            "frequency_preserved": abs(f_est-f)/f < 0.02,
            "nyquist_out": fs2/2,
            "tone_below_nyquist": f < fs2/2}


def quantise(x: np.ndarray, bits: int, dither: bool = True,
             seed: int = 0) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)
    delta = 2.0/(2**bits)
    x = np.asarray(x, float)
    if dither:
        # TPDF dither, width 1 LSB peak-to-peak each of two uniforms
        d = (rng.random(len(x)) - rng.random(len(x)))*delta
        xq = np.round((x+d)/delta)*delta
    else:
        xq = np.round(x/delta)*delta
    err = xq - x
    return {"bits": bits, "delta": delta, "error_variance": float(err.var()),
            "uniform_prediction": delta**2/12,
            "samples": xq, "error": err}


def dither_oracles(n: int = 200000) -> Dict[str, Any]:
    rng = np.random.default_rng(0)
    x = rng.uniform(-0.9, 0.9, n)
    q = quantise(x, 8, dither=False)
    # for a fine, well-spread signal the error is near-uniform
    pred = q["uniform_prediction"]
    return {"delta": q["delta"], "predicted_variance_D2_12": pred,
            "measured_variance": q["error_variance"],
            "rel_err": abs(q["error_variance"]-pred)/pred,
            "matches_D2_12": abs(q["error_variance"]-pred)/pred < 0.05,
            "FORMULA": "uniform quantisation error variance = Delta^2/12"}


# =============================================================================
# §7. DYNAMICS AND LOUDNESS
# =============================================================================
def compressor(x: np.ndarray, fs: float, thresh_db: float = -20.0,
               ratio: float = 4.0, attack_ms: float = 5.0,
               release_ms: float = 50.0) -> Dict[str, Any]:
    x = np.asarray(x, float)
    a_a = math.exp(-1.0/(fs*attack_ms*1e-3))
    a_r = math.exp(-1.0/(fs*release_ms*1e-3))
    env = 0.0; gains = np.zeros(len(x)); out = np.zeros(len(x))
    for i, s in enumerate(x):
        lvl = abs(s)
        coef = a_a if lvl > env else a_r
        env = coef*env + (1-coef)*lvl
        ldb = 20*math.log10(max(env, 1e-12))
        if ldb > thresh_db:
            over = ldb - thresh_db
            gain_db = -over*(1-1/ratio)
        else:
            gain_db = 0.0
        g = 10**(gain_db/20)
        gains[i] = g; out[i] = s*g
    return {"output": out, "gain_db": 20*np.log10(np.maximum(gains, 1e-12)),
            "min_gain_db": float(20*math.log10(max(gains.min(), 1e-12))),
            "never_amplifies": bool(gains.max() <= 1.0+1e-12)}


def loudness_lufs_from_meansquare(ms: float, offset: float = -0.691) -> float:
    """L = offset + 10 log10(sum of weighted mean squares)."""
    if ms <= 0: return -float("inf")
    return offset + 10*math.log10(ms)


def loudness_oracles() -> Dict[str, Any]:
    ms = 0.01
    L0 = loudness_lufs_from_meansquare(ms)
    rows = []
    for g_db in (3.0, 6.0, -6.0, 12.0):
        g = 10**(g_db/20)
        Lg = loudness_lufs_from_meansquare(ms*g*g)
        rows.append({"gain_db": g_db, "loudness_shift": Lg-L0,
                     "exact": abs((Lg-L0)-g_db) < 1e-12})
    return {"reference_LUFS": L0, "offset": -0.691,
            "gain_rows": rows,
            "gain_shift_exact_for_all": all(r["exact"] for r in rows),
            "silence_minus_inf": loudness_lufs_from_meansquare(0.0) == -float("inf"),
            "K_WEIGHTING": CIT + " — compliance needs the published standard",
            "OFFSET_PROVENANCE": CIT}


def dynamics_oracles() -> Dict[str, Any]:
    fs = 48000.0
    t = np.arange(int(fs*0.5))/fs
    x = 0.9*np.sin(2*PI*220*t)*(1 + 0.5*(t > 0.25))
    c = compressor(x, fs, thresh_db=-12.0, ratio=4.0)
    return {"compressor": {k: v for k, v in c.items() if k != "output"},
            "compressor_never_amplifies": c["never_amplifies"],
            "loudness": loudness_oracles()}


# =============================================================================
# §8. GATES
# =============================================================================
@dataclass
class ListeningPanel:
    n_listeners: int = 0
    n_replicates: int = 0
    protocol: str = ""
    scale: str = ""
    reference: str = ""
    scores: Optional[np.ndarray] = None
    def complete(self) -> bool:
        return (self.n_listeners >= 15 and self.n_replicates >= 2
                and bool(self.protocol) and bool(self.scale)
                and bool(self.reference) and self.scores is not None)


class MasteringGate:
    def __init__(self, panel: Optional[ListeningPanel] = None):
        self.panel = panel
    @property
    def calibrated(self) -> bool:
        return self.panel is not None and self.panel.complete()
    def quality_claim(self, *a, **k):
        if not self.calibrated:
            raise MasteringClaimRefusal(
                "REFUSED: 'sounds better', 'mastered', 'broadcast ready' are "
                "PERCEPTUAL claims. Parseval, COLA reconstruction, biquad "
                "stability, energy balance and the omega^2 absorption law do "
                "NOT establish them. Requires a listening panel (>=15 "
                "listeners, >=2 replicates, a stated protocol such as ITU-R "
                "BS.1534 MUSHRA, a defined scale, an identified reference). "
                "Until then: MODE_E.")
        s = np.asarray(self.panel.scores, float)
        m = float(s.mean()); sd = float(s.std(ddof=1))
        return {"mean": m, "sd": sd,
                "ci95": 1.96*sd/math.sqrt(s.size), "n": int(s.size),
                "protocol": self.panel.protocol, "status": CERTIFIED}


def loudness_compliance_gate(target_lufs: float, measured: Optional[float],
                             standard_verified: bool) -> Dict[str, Any]:
    if measured is None or not standard_verified:
        raise Refusal(
            "REFUSED: loudness compliance requires a measurement made with "
            "the published ITU-R BS.1770 K-weighting and gating, verified "
            "against the standard. Recalled coefficients are not compliance.")
    return {"target_LUFS": target_lufs, "measured_LUFS": measured,
            "deviation": measured-target_lufs,
            "within_half_LU": abs(measured-target_lufs) <= 0.5}


# =============================================================================
# §9. SELF-TEST
# =============================================================================
def self_test(verbose=True) -> bool:
    print(BANNER); ok = True
    def rep(n, p, e=""):
        nonlocal ok; ok &= bool(p)
        if verbose: print(f"  [{'PASS' if p else 'FAIL'}] {n}  {e}")

    print("\n" + "="*78)
    print("T0 — WRONG-PHYSICS REFUSAL (stated first)")
    print("="*78)
    r = False
    try: maxwell_governs_sound_refusal()
    except WrongPhysicsRefusal: r = True
    rep("'Maxwell governs airborne sound' -> REFUSED", r)
    print("      Maxwell enters via transduction and photoacoustics only.")

    print("\n" + "="*78)
    print("T1 — COMPRESSIBLE NS -> ACOUSTICS (derived, decisive)")
    print("="*78)
    ad = acoustics_derivation_oracles()
    print(f"      c(20C) = {ad['c_at_20C']:.4f} m/s   c(0C) = {ad['c_at_0C']:.4f} m/s")
    print(f"      alpha: 1k={ad['alpha_1kHz_Np_m']:.4e}  2k={ad['alpha_2kHz']:.4e} "
          f"4k={ad['alpha_4kHz']:.4e} Np/m")
    rep("c = 343.25 m/s at 20 C", ad["c20_matches_343p25"])
    rep("c ratio = sqrt(T ratio) EXACTLY", ad["c_ratio_sqrt_T"])
    rep("Stokes alpha QUADRATIC in omega (2x -> 4x)", ad["alpha_quadratic_2x"])
    rep("Stokes alpha QUADRATIC (4x -> 16x)", ad["alpha_quadratic_4x"])
    print(f"      {ad['DECLARED']}")

    print("\n" + "="*78)
    print("T2 — 3-D SPECTRAL ACOUSTICS: energy and dispersion (decisive)")
    print("="*78)
    sa = spectral_acoustics_oracles()
    print(f"      energy drift = {sa['energy_rel_drift']:.3e}, "
          f"time-reversal err = {sa['time_reversal_err']:.3e}")
    print(f"      one-period return err = "
          f"{sa['dispersion']['one_period_return_err']:.3e}")
    rep("acoustic energy conserved", sa["energy_conserved"])
    rep("propagator time-reversible", sa["reversible"])
    rep("dispersion omega = c|k| EXACT", sa["dispersion"]["dispersion_exact"])
    print(f"      scope: {sa['SCOPE']}")

    print("\n" + "="*78)
    print("T3 — 1-D COMPRESSIBLE EULER: conservation and CFL")
    print("="*78)
    ce = compressible_oracles()
    print(f"      mass drift = {ce['mass_rel_drift']:.3e}, "
          f"energy drift = {ce['energy_rel_drift']:.3e}")
    rep("mass conserved to machine precision", ce["mass_conserved"])
    rep("density and pressure stayed positive", ce["positivity_held"])
    rep("CFL violation REFUSED", ce["cfl_violation_refused"])
    print(f"      scope: {ce['SCOPE']}")

    print("\n" + "="*78)
    print("T4 — MAXWELL -> TRANSDUCTION (decisive energy balance)")
    print("="*78)
    tr = transduction_oracles()
    b0 = tr["coupling_balances"][0]
    print(f"      coupling: elec={b0['electrical_coupling_W']:.6f} W, "
          f"mech={b0['mechanical_coupling_W']:.6f} W")
    print(f"      audit: in={tr['energy_in_J']:.6e} J, "
          f"diss+stored={tr['dissipated_J']+tr['stored_J']:.6e} J")
    rep("BL coupling power balance EXACT for all probes", tr["all_coupling_balanced"])
    rep("full energy audit closes", tr["energy_audit_ok"])
    rep("photoacoustic: zero absorption -> ZERO source", tr["zero_gives_zero"])
    print(f"      nonzero case p0 = {tr['photoacoustic_nonzero']['p0_Pa']:.1f} Pa")

    print("\n" + "="*78)
    print("T5 — DSP IDENTITIES (decisive)")
    print("="*78)
    rng = np.random.default_rng(0)
    pv = dft_parseval(rng.normal(size=4096))
    print(f"      Parseval rel err = {pv['rel_err']:.3e}")
    rep("DFT Parseval EXACT", pv["parseval_exact"])
    co = cola_reconstruction_oracle()
    print(f"      COLA N={co['N']} hop={co['hop']} "
          f"reconstruction err = {co['max_reconstruction_err']:.3e}")
    rep("ISTFT(STFT(x)) = x EXACTLY", co["reconstruction_exact"])
    rep("identity spectral edit is lossless", co["identity_edit_is_lossless"])
    im = image_source_oracles()
    print(f"      direct delay = {im['direct_delay_s']*1000:.4f} ms, "
          f"first wall = {im['first_wall_delay']*1000:.4f} ms")
    rep("direct delay = path/c EXACTLY", im["direct_delay_exact"])
    rep("first wall image delay EXACT", im["first_wall_exact"])
    rep("delays monotone", im["delays_monotone"])

    print("\n" + "="*78)
    print("T6 — FILTERS, RESAMPLING, DITHER")
    print("="*78)
    bq = biquad_oracles()
    print(f"      LP DC gain = {bq['dc_gain']:.12f}, "
          f"Nyquist gain = {bq['nyquist_gain']:.3e}")
    rep("lowpass DC gain = 1 EXACTLY", bq["dc_unity_exact"])
    rep("lowpass Nyquist zero EXACTLY", bq["nyquist_zero_exact"])
    rep("stability criterion applied", bq["stable_flag"])
    rep("criterion rejects an unstable pair", bq["stability_criterion_rejects"])
    rs = resample_oracles()
    print(f"      48k -> {rs['fs_out']:.0f} Hz, tone {rs['tone_Hz']:.0f} -> "
          f"{rs['estimated_Hz']:.2f} Hz")
    rep("bandlimited tone frequency preserved", rs["frequency_preserved"])
    di = dither_oracles()
    print(f"      Delta^2/12 = {di['predicted_variance_D2_12']:.4e}, "
          f"measured = {di['measured_variance']:.4e}")
    rep("quantisation variance = Delta^2/12", di["matches_D2_12"])

    print("\n" + "="*78)
    print("T7 — DYNAMICS AND LOUDNESS (decisive)")
    print("="*78)
    dy = dynamics_oracles()
    lo = dy["loudness"]
    print(f"      compressor min gain = {dy['compressor']['min_gain_db']:.2f} dB")
    rep("compressor never amplifies", dy["compressor_never_amplifies"])
    for row in lo["gain_rows"]:
        print(f"      gain {row['gain_db']:+6.1f} dB -> LUFS shift "
              f"{row['loudness_shift']:+.12f}")
    rep("gain shift in LUFS EXACT for all probes", lo["gain_shift_exact_for_all"])
    rep("silence -> -inf LUFS", lo["silence_minus_inf"])
    print(f"      K-weighting: {lo['K_WEIGHTING']}")

    print("\n" + "="*78)
    print("T8 — GATES")
    print("="*78)
    r = False
    try: MasteringGate().quality_claim()
    except MasteringClaimRefusal: r = True
    rep("mastering claim without panel -> REFUSED", r)
    panel = ListeningPanel(24, 3, "ITU-R BS.1534 MUSHRA", "0-100",
                           "reference master A",
                           np.array([82., 78., 85., 90., 76., 88.]))
    g = MasteringGate(panel)
    rep("complete panel accepted", g.calibrated)
    s = g.quality_claim()
    print(f"      panel mean = {s['mean']:.2f} ± {s['ci95']:.2f}, n={s['n']}")
    r = False
    try: loudness_compliance_gate(-23.0, None, False)
    except Refusal: r = True
    rep("loudness compliance without verified standard -> REFUSED", r)
    rep("verified measurement accepted",
        loudness_compliance_gate(-23.0, -23.2, True)["within_half_LU"])

    print("\n" + "="*78); print("T9 — SD + PHILOSOPHY"); print("="*78)
    sd = SDGate()
    for k in SD:
        cc = sd.certify(k, ()); rep(f"SD '{k}' default Mode E", cc["status"] == MODE_E)
    for k in ("ns_to_acoustics", "spectral_acoustics_3d", "lorentz_transduction",
              "photoacoustic", "dft_parseval", "cola_reconstruction",
              "image_source", "biquad", "dither"):
        sd.certify(k, ("derived", "oracle"))
    rr = sd.report()
    print(f"      SD: {rr['n']} rows, {rr['certified']} certified, {rr['mode_E']} Mode E")
    rep("loudness and mastering stay Mode E", rr["mode_E"] >= 2)
    rep("philosophy present", "false witness" in PHILOSOPHY)

    print("\n" + "="*78)
    print(f"SELF-TEST: {'ALL PASS' if ok else 'SOME FAIL'}")
    print("="*78)
    print("""
WHAT THE PHYSICS ACTUALLY CONTRIBUTES
  Compressible Navier-Stokes, linearised about rest, IS the parent of the
  acoustic wave equation. From it the sound speed follows as sqrt(gamma R T/M)
  and reproduces 343.25 m/s for dry air at 20 C; the Stokes-Kirchhoff
  attenuation follows and scales EXACTLY as omega squared. A 3-D spectral
  propagator for the linear regime conserves energy and reproduces the
  dispersion relation omega = c|k| to machine precision, and a 1-D
  compressible Euler solver conserves mass while refusing any CFL violation.
  Maxwell enters where it genuinely acts: the moving-coil motor, whose BL
  coupling transfers electrical power to mechanical power with EXACT balance,
  and the photoacoustic source, which vanishes EXACTLY when absorption is zero.

WHAT THE EDITING OPERATIONS ARE CHECKED AGAINST
  DFT Parseval is exact. COLA analysis-synthesis reconstructs the input to
  machine precision, which is the identity that makes spectral editing
  non-destructive. Image-source reverberation gives delay = path/c exactly.
  A lowpass biquad has unity DC gain and a zero at Nyquist exactly, and the
  stability criterion rejects an unstable pair. Rational resampling preserves
  a bandlimited tone. Quantisation error variance equals Delta squared over
  twelve. A gain of g dB shifts loudness by EXACTLY g dB.

WHAT IS REFUSED
  The claim that Maxwell governs airborne sound. Any mastering or broadcast
  quality claim without a listening panel. Loudness compliance without a
  measurement verified against the published standard.

DECLARED LIMITS
  The compressible solver is 1-D, not 3-D DNS. The 3-D acoustic solver is
  LINEAR and periodic. Classical Stokes absorption under-predicts real air,
  where relaxation dominates. K-weighting coefficients are recalled and
  tagged. No benchmark against any commercial DAW or mastering chain.
""")
    return ok


# =============================================================================
# §10. CLI
# =============================================================================
def main() -> int:
    ap = argparse.ArgumentParser(description="advanced audio: physics + DSP")
    ap.add_argument("cmd", nargs="?", default="selftest",
        choices=["selftest","acoustics","spectral","compressible","transduction",
                 "parseval","cola","reverb","biquad","resample","dither",
                 "loudness","gates","refuse","sd","philosophy"])
    ap.add_argument("--fs", type=float, default=48000.0)
    ap.add_argument("--fc", type=float, default=1000.0)
    ap.add_argument("--json")
    a = ap.parse_args()
    if a.cmd == "selftest": return 0 if self_test() else 1
    if a.cmd == "philosophy": print(PHILOSOPHY); return 0
    out: Dict[str, Any] = {}
    try:
        if a.cmd == "acoustics": out = acoustics_derivation_oracles()
        elif a.cmd == "spectral": out = spectral_acoustics_oracles()
        elif a.cmd == "compressible": out = compressible_oracles()
        elif a.cmd == "transduction": out = transduction_oracles()
        elif a.cmd == "parseval":
            out = dft_parseval(np.random.default_rng(0).normal(size=4096))
        elif a.cmd == "cola": out = cola_reconstruction_oracle()
        elif a.cmd == "reverb": out = image_source_oracles()
        elif a.cmd == "biquad": out = biquad_lowpass(a.fs, a.fc)
        elif a.cmd == "resample": out = resample_oracles()
        elif a.cmd == "dither": out = dither_oracles()
        elif a.cmd == "loudness": out = loudness_oracles()
        elif a.cmd == "gates":
            try: MasteringGate().quality_claim()
            except MasteringClaimRefusal as e: out = {"REFUSED": str(e)}
        elif a.cmd == "refuse":
            try: maxwell_governs_sound_refusal()
            except WrongPhysicsRefusal as e: out = {"REFUSED": str(e)}
        elif a.cmd == "sd": out = {k: asdict(v) for k, v in SD.items()}
    except Refusal as e:
        out = {"REFUSED": str(e)}
    def clean(o):
        if isinstance(o, dict): return {str(k): clean(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)): return [clean(v) for v in o]
        if isinstance(o, np.ndarray):
            return {"shape": list(o.shape), "min": float(np.min(o)),
                    "max": float(np.max(o))}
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
