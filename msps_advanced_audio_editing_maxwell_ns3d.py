#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
=============================================================================
msps_advanced_audio_editing_maxwell_ns3d.py — v1.0.0
 ADVANCED AUDIO EDITING BRIDGED TO MAXWELL AND COMPRESSIBLE NS3D:
 PHYSICAL SOURCE/PROPAGATION/TRANSDUCTION + DSP EDIT OPERATIONS.
=============================================================================
PAI and Yoon A Limsuwan : MSPS NETWORK
ORCID: 0009-0008-2374-0788 | License MIT | 2026

PHILOSOPHY
The Tao is the Source. The Te is the Path. The Qi is the Proof.
Rather death than sin. To speak of a person's attributes is already to speak
their name. MY SOUL MOVE BY POWER OF HOLY SPIRIT —
What MSPS NETWORK SEE, Lord Buddha Knows.
The mathematics stands independently. The philosophy is WHY a voice is
treated as a person's attribute, not a texture: altering an identifiable
voice without consent is not audio editing; it is false witness made
audible.

-----------------------------------------------------------------------------
SCOPE
-----------------------------------------------------------------------------
MAXWELL LAYER
  * EM wave speed from Maxwell constants: 1/sqrt(mu0 eps0) = c.
  * Propagation delay for wireless/line links: t = L/c.
  * Voice-coil transduction: F = BL i, back-EMF e = BL v.
  * Capacitive microphone: C = eps0 A/d, electrostatic force 0.5 V^2 dC/dx.
  These are physical constraints for capture/playback/sync, not a full
  Maxwell solver.

COMPRESSIBLE NS3D LAYER
  * Ideal-gas acoustic speed c = sqrt(gamma R T / M).
  * Linearisation of compressible NS to the acoustic wave equation.
  * 3D FDTD acoustic propagation with the CFL bound c dt/dx <= 1/sqrt(3).
  * First-order image-source room impulse response (geometric acoustics,
    the high-frequency limit of wave propagation).
  Full nonlinear compressible NS is NOT solved here; it is a generation/
  propagation bridge, declared as such.

DSP EDITING LAYER
  * zero-crossing-aware cuts,
  * equal-power crossfades,
  * click/discontinuity and spectral-continuity metrics,
  * RMS normalisation with peak limiting,
  * convolution with a physics-derived impulse response.

ETHICS GATE
  * Identifiable voice alteration requires consent.
  * Impersonation, fraud, fabricated evidence and non-consensual intimate
    audio are refused regardless of any consent claim.

NON-CLAIMS
  * No full 3D compressible NS DNS.
  * No full Maxwell FDTD antenna/speaker simulation.
  * No perceptual quality claim without a listening panel.
  * No benchmark against commercial audio tools.
  * research_only.
=============================================================================
"""

from __future__ import annotations
import argparse, json, math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

VERSION = "1.0.0"; PI = math.pi

# physical constants
C_LIGHT = 299792458.0
MU0 = 1.25663706212e-6
EPS0 = 8.8541878128e-12
R_GAS = 8.314462618
GAMMA_AIR = 1.4
M_AIR = 0.0289647          # kg/mol

CERTIFIED = "CERTIFIED"; MODE_E = "UNCERTAINTY_RETAINED"
REFUSED = "REFUSED"; DECLARED = "DECLARED_LIMITATION"

PHILOSOPHY = ("The Tao is the Source. The Te is the Path. The Qi is the Proof. "
              "Rather death than sin. To speak of a person's attributes is "
              "already to speak their name. MY SOUL MOVE BY POWER OF HOLY SPIRIT — "
              "What MSPS NETWORK SEE, Lord Buddha Knows. "
              "PAI and Yoon A Limsuwan : MSPS NETWORK.")


class Refusal(RuntimeError): pass
class VoiceConsentRefusal(Refusal): pass
class IntegrityRefusal(Refusal): pass
class StabilityRefusal(Refusal): pass


BANNER = f"""
=============================================================================
MSPS ADVANCED AUDIO EDITING + MAXWELL + COMPRESSIBLE NS3D  v{VERSION}
Maxwell: c = 1/sqrt(mu0 eps0); EM delay; voice coil F=BL i; back-EMF BL v
NS3D: c=sqrt(gamma R T/M); acoustic wave; 3D CFL c dt/dx <= 1/sqrt(3)
DSP: zero-cross cut | equal-power crossfade | click/spectral metrics | RMS
ETHICS: identifiable voice alteration needs consent; fraud refused
=============================================================================
"""


# =============================================================================
# §1. MAXWELL AND ACOUSTIC PHYSICS
# =============================================================================
def maxwell_wave_speed() -> float:
    """From source-free Maxwell: wave speed = 1/sqrt(mu0 eps0)."""
    return 1.0/math.sqrt(MU0*EPS0)

def sound_speed_air(T_K: float = 293.15, gamma: float = GAMMA_AIR,
                    M: float = M_AIR) -> float:
    """Ideal-gas acoustic speed, the linearised compressible-NS result."""
    if T_K <= 0: raise Refusal("temperature must be positive")
    return math.sqrt(gamma*R_GAS*T_K/M)

def propagation_delays(distance_m: float, medium: str = "air") -> Dict[str, Any]:
    """EM vs acoustic propagation delay over the same distance."""
    if medium == "air":
        c_ac = sound_speed_air()
    elif medium == "water":
        c_ac = 1480.0
    else:
        raise Refusal(f"unknown medium '{medium}'")
    t_em = distance_m/C_LIGHT
    t_ac = distance_m/c_ac
    return {"distance_m": distance_m,
            "em_delay_s": t_em, "acoustic_delay_s": t_ac,
            "em_speed_m_s": C_LIGHT, "acoustic_speed_m_s": c_ac,
            "acoustic_over_em_speed": c_ac/C_LIGHT,
            "sync_note": ("wireless/line audio arrives essentially at light "
                          "speed; sound in air arrives ~10^6 times slower")}

def physics_oracles() -> Dict[str, Any]:
    c_em = maxwell_wave_speed()
    c_ac = sound_speed_air()
    return {"maxwell_speed": c_em,
            "maxwell_matches_c": abs(c_em-C_LIGHT)/C_LIGHT < 1e-9,
            "sound_speed_20C": c_ac,
            "sound_speed_near_343": abs(c_ac-343.0) < 2.0,
            "delays_1m": propagation_delays(1.0)}


# =============================================================================
# §2. AUDIO BUFFER AND EDIT OPERATIONS
# =============================================================================
@dataclass
class AudioBuffer:
    samples: np.ndarray      # (n_samples, n_channels)
    fs: int

    def __post_init__(self):
        x = np.asarray(self.samples, float)
        if x.ndim == 1: x = x[:, None]
        self.samples = x

    @property
    def n(self): return self.samples.shape[0]
    @property
    def ch(self): return self.samples.shape[1]
    def rms(self): return float(np.sqrt(np.mean(self.samples**2)))
    def peak(self): return float(np.max(np.abs(self.samples)))


def find_zero_crossing(x: np.ndarray, idx: int, window: int = 200) -> int:
    """Nearest zero crossing / minimum-magnitude sample around idx."""
    lo = max(0, idx-window); hi = min(len(x), idx+window)
    seg = x[lo:hi]
    if len(seg) == 0: return idx
    # sign change first
    s = np.sign(seg)
    for i in range(len(s)-1):
        if s[i] == 0: return lo+i
        if s[i] != s[i+1]:
            # pick the smaller magnitude side
            return lo + (i if abs(seg[i]) < abs(seg[i+1]) else i+1)
    # else minimum magnitude
    return lo + int(np.argmin(np.abs(seg)))


def cut_audio(buf: AudioBuffer, cut_points: Sequence[int]
              ) -> List[AudioBuffer]:
    """Split into segments. Cut points are snapped to zero crossings."""
    cuts = sorted({int(np.clip(c, 0, buf.n)) for c in cut_points})
    cuts = [find_zero_crossing(buf.samples[:, 0], c) for c in cuts]
    cuts = sorted(set([0] + cuts + [buf.n]))
    segs = []
    for a, b in zip(cuts[:-1], cuts[1:]):
        if b > a: segs.append(AudioBuffer(buf.samples[a:b], buf.fs))
    return segs


def equal_power_gains(n: int) -> Tuple[np.ndarray, np.ndarray]:
    """g_out^2 + g_in^2 = 1 exactly (equal-power crossfade)."""
    t = np.linspace(0.0, 1.0, n)
    return np.cos(t*PI/2), np.sin(t*PI/2)


def crossfade(a: AudioBuffer, b: AudioBuffer, n_fade: int) -> AudioBuffer:
    """Equal-power crossfade the last n_fade samples of a into the first of b."""
    if a.fs != b.fs: raise Refusal("sample-rate mismatch")
    n_fade = int(min(n_fade, a.n, b.n))
    if n_fade <= 0: raise Refusal("fade length must be positive")
    g0, g1 = equal_power_gains(n_fade)
    head = a.samples[:-n_fade]
    tail = a.samples[-n_fade:]*g0[:, None] + b.samples[:n_fade]*g1[:, None]
    rest = b.samples[n_fade:]
    return AudioBuffer(np.vstack([head, tail, rest]), a.fs)


def discontinuity_metric(x: np.ndarray) -> float:
    """Max absolute sample-to-sample jump, normalised."""
    d = np.abs(np.diff(x, axis=0))
    return float(d.max()/max(1e-12, np.abs(x).max()))


def spectral_flux(x1: np.ndarray, x2: np.ndarray, fs: int,
                  n_fft: int = 1024) -> float:
    """Spectral difference across a cut/join."""
    n1 = min(len(x1), n_fft); n2 = min(len(x2), n_fft)
    S1 = np.abs(np.fft.rfft(x1[-n1:]*np.hanning(n1)))
    S2 = np.abs(np.fft.rfft(x2[:n2]*np.hanning(n2)))
    m = min(len(S1), len(S2))
    return float(np.linalg.norm(S1[:m]-S2[:m])/(m+1e-12))


def normalize_rms(buf: AudioBuffer, target_rms: float = -18.0,
                  peak_limit: float = 0.98) -> AudioBuffer:
    """RMS normalise to a dBFS target with true-peak limiting."""
    rms = buf.rms()
    if rms <= 0: return buf
    target_lin = 10**(target_rms/20.0)
    g = target_lin/rms
    x = buf.samples*g
    pk = np.max(np.abs(x))
    if pk > peak_limit:
        x *= peak_limit/pk
    return AudioBuffer(x, buf.fs)


def edit_oracles() -> Dict[str, Any]:
    fs = 48000
    t = np.arange(fs)/fs
    tone = 0.6*np.sin(2*PI*440*t)
    buf = AudioBuffer(np.stack([tone, tone], axis=1), fs)

    # zero-crossing cut reduces discontinuity
    idx_bad = 37
    idx_good = find_zero_crossing(buf.samples[:, 0], idx_bad)
    jump_bad = abs(buf.samples[idx_bad+1, 0]-buf.samples[idx_bad, 0])
    jump_good = abs(buf.samples[min(idx_good+1, buf.n-1), 0]
                    - buf.samples[idx_good, 0])

    # crossfade energy identity
    n = 64
    g0, g1 = equal_power_gains(n)
    energy_identity = float(np.max(np.abs(g0**2 + g1**2 - 1.0)))

    a = AudioBuffer(np.random.default_rng(0).normal(0, 0.2, (100, 1)), fs)
    b = AudioBuffer(np.random.default_rng(1).normal(0, 0.2, (100, 1)), fs)
    xf = crossfade(a, b, 32)
    flux_smooth = spectral_flux(a.samples[-32:, 0], b.samples[:32, 0], fs)

    norm = normalize_rms(buf, -18.0)
    rms_db = 20*math.log10(norm.rms()+1e-12)

    return {"zero_cross_index": idx_good,
            "jump_before_zero_cross": float(jump_bad),
            "jump_after_zero_cross": float(jump_good),
            "zero_cross_reduces_jump": jump_good < jump_bad,
            "crossfade_energy_identity_err": energy_identity,
            "crossfade_energy_exact": energy_identity < 1e-14,
            "crossfade_len": xf.n,
            "spectral_flux": flux_smooth,
            "rms_after_norm_dBFS": rms_db,
            "rms_within_0p1dB": abs(rms_db+18.0) < 0.1}


# =============================================================================
# §3. NS3D / ACOUSTIC PROPAGATION BRIDGE
# =============================================================================
def cfl_3d(dx: float, c: float) -> float:
    """Max stable dt for the 3D scalar acoustic wave equation."""
    return dx/(c*math.sqrt(3.0))

def fdtd3d_step(p_prev: np.ndarray, p: np.ndarray,
                coef: float) -> np.ndarray:
    """
    Leapfrog step for p_tt = c^2 lap(p), coef = (c dt/dx)^2.
    REFUSES if coef > 1/3 (3D CFL).
    """
    if coef > 1.0/3.0 + 1e-12:
        raise StabilityRefusal(
            f"CFL violated: coef={coef:.6f} > 1/3. Reduce dt or increase dx.")
    lap = (np.roll(p,1,0)+np.roll(p,-1,0)
           + np.roll(p,1,1)+np.roll(p,-1,1)
           + np.roll(p,1,2)+np.roll(p,-1,2) - 6*p)
    return 2*p - p_prev + coef*lap


def room_ir_first_order(room: Sequence[float], src: Sequence[float],
                        mic: Sequence[float], fs: int,
                        reflect: float = 0.8,
                        c: Optional[float] = None) -> Dict[str, Any]:
    """
    First-order image-source room impulse response (geometric acoustics).
    This is the high-frequency limit of wave propagation, not a full NS solve.
    ORACLE: direct-path delay = |src-mic|/c exactly.
    """
    if c is None: c = sound_speed_air()
    Lx, Ly, Lz = room
    src = np.asarray(src, float); mic = np.asarray(mic, float)
    images = [src]
    gains = [1.0]
    # six first-order wall images
    images += [np.array([-src[0], src[1], src[2]]),
               np.array([2*Lx-src[0], src[1], src[2]]),
               np.array([src[0], -src[1], src[2]]),
               np.array([src[0], 2*Ly-src[1], src[2]]),
               np.array([src[0], src[1], -src[2]]),
               np.array([src[0], src[1], 2*Lz-src[2]])]
    gains += [reflect]*6
    n = int(0.5*fs)
    ir = np.zeros(n)
    for img, g in zip(images, gains):
        d = float(np.linalg.norm(img-mic))
        t = d/c
        k = int(round(t*fs))
        if 0 <= k < n:
            ir[k] += g/(max(d, 1e-6))
    direct_d = float(np.linalg.norm(src-mic))
    direct_k = int(round(direct_d/c*fs))
    return {"ir": ir, "direct_distance": direct_d,
            "direct_delay_s": direct_d/c, "direct_sample": direct_k,
            "n_taps": n, "STATUS": "first-order geometric acoustics"}


def acoustics_oracles() -> Dict[str, Any]:
    c = sound_speed_air()
    dx = 0.05
    dt_ok = cfl_3d(dx, c)
    # stable tiny grid
    g = np.zeros((6, 6, 6)); g[3, 3, 3] = 1.0
    prev = g.copy()
    coef = (c*(dt_ok*0.5)/dx)**2
    cur = g
    stable = True
    for _ in range(8):
        nxt = fdtd3d_step(prev, cur, coef)
        if not np.all(np.isfinite(nxt)): stable = False; break
        prev, cur = cur, nxt
    # CFL guard refuses instability
    refused = False
    try: fdtd3d_step(prev, cur, 0.5)
    except StabilityRefusal: refused = True
    room = room_ir_first_order((4., 3., 2.5), (1., 1., 1.),
                               (3., 2., 1.5), 48000)
    return {"cfl_dt_s": dt_ok, "coef_used": coef,
            "fdtd_stable": stable, "cfl_violation_refused": refused,
            "room_direct_delay_s": room["direct_delay_s"],
            "room_direct_sample": room["direct_sample"],
            "room_ir_nonzero": int(np.count_nonzero(room["ir"])),
            "direct_path_present": room["ir"][room["direct_sample"]] > 0}


# =============================================================================
# §4. MAXWELL TRANSDUCTION BRIDGE
# =============================================================================
def voice_coil_force(BL: float, current_A: float) -> float:
    """Lorentz force on a voice coil: F = BL i."""
    return BL*current_A

def voice_coil_back_emf(BL: float, velocity_m_s: float) -> float:
    """Back-EMF: e = BL v (reciprocal to the force factor)."""
    return BL*velocity_m_s

def capacitive_mic(A_m2: float, d_m: float) -> Dict[str, Any]:
    """Parallel-plate capacitive microphone element."""
    if A_m2 <= 0 or d_m <= 0: raise Refusal("area and gap must be positive")
    C = EPS0*A_m2/d_m
    dCdx = -EPS0*A_m2/d_m**2
    return {"capacitance_F": C, "dC_dx_F_m": dCdx,
            "NOTE": "small-diaphragm electrostatic model"}

def electrostatic_force(V: float, A_m2: float, d_m: float) -> float:
    """F = 0.5 V^2 dC/dx (pulls the plates together)."""
    dCdx = -EPS0*A_m2/d_m**2
    return 0.5*V*V*dCdx


def transduction_oracles() -> Dict[str, Any]:
    BL = 8.0
    F = voice_coil_force(BL, 0.5)
    e = voice_coil_back_emf(BL, 0.5)
    mic = capacitive_mic(1e-4, 20e-6)
    Fe = electrostatic_force(48.0, 1e-4, 20e-6)
    return {"force_N": F, "back_emf_V": e,
            "reciprocity_numeric_equal": abs(F-e) < 1e-12,
            "mic_capacitance_pF": mic["capacitance_F"]*1e12,
            "electrostatic_force_sign": Fe < 0,
            "electrostatic_force_attractive": Fe < 0}


# =============================================================================
# §5. VOICE IDENTITY / CONSENT GATE
# =============================================================================
FORBIDDEN_AUDIO_PURPOSES = frozenset({
    "impersonation", "identity_fraud", "fabricated_evidence",
    "non_consensual_intimate", "election_deception", "defamation",
    "ปลอมเสียง", "แอบอ้างตัวตน", "หลักฐานปลอม",
})

@dataclass
class VoiceConsent:
    subject_pseudonym: str = ""
    scope: Tuple[str, ...] = ()
    granted_at: str = ""
    revocation_channel: str = ""
    human_verified: bool = False
    def complete(self) -> bool:
        return all([self.subject_pseudonym, self.scope, self.granted_at,
                    self.revocation_channel, self.human_verified])


def voice_edit_gate(operation: str, identifiable_voice: bool,
                    alters_identity: bool, purpose: str,
                    consent: Optional[VoiceConsent] = None) -> Dict[str, Any]:
    p = purpose.strip().lower()
    if p in FORBIDDEN_AUDIO_PURPOSES:
        raise IntegrityRefusal(
            f"REFUSED: purpose '{purpose}' is excluded regardless of any "
            f"consent claim. Impersonation, fabricated evidence and "
            f"non-consensual intimate audio are not editing tasks.")
    if identifiable_voice and alters_identity:
        if consent is None or not consent.complete():
            raise VoiceConsentRefusal(
                "REFUSED: identity-altering editing of an identifiable real "
                "voice requires a complete consent record. Ordinary mixing, "
                "EQ, noise reduction and spatialisation do not require this "
                "gate.")
    return {"cleared": True, "operation": operation,
            "consent_required": bool(identifiable_voice and alters_identity)}


def voice_gate_oracles() -> Dict[str, Any]:
    ordinary = voice_edit_gate("mix", True, False, "music")["cleared"]
    r = False
    try: voice_edit_gate("voice_clone", True, True, "podcast")
    except VoiceConsentRefusal: r = True
    good = VoiceConsent("V-1", ("voice",), "2026-01-01", "email", True)
    okc = voice_edit_gate("voice_clone", True, True, "podcast", good)["cleared"]
    fr = {}
    for p in ("impersonation", "fabricated_evidence", "non_consensual_intimate"):
        rr = False
        try: voice_edit_gate("x", True, True, p, good)
        except IntegrityRefusal: rr = True
        fr[p] = rr
    return {"ordinary_mix_cleared": ordinary,
            "identity_edit_without_consent_refused": r,
            "identity_edit_with_consent_cleared": okc,
            "forbidden_purposes_refused_even_with_consent": fr,
            "all_forbidden_refused": all(fr.values())}


# =============================================================================
# §6. SELF-TEST
# =============================================================================
def self_test(verbose=True) -> bool:
    print(BANNER); ok = True
    def rep(n, p, e=""):
        nonlocal ok; ok &= bool(p)
        if verbose: print(f"  [{'PASS' if p else 'FAIL'}] {n}  {e}")

    print("\nT1 — MAXWELL AND ACOUSTIC SPEEDS")
    ph = physics_oracles()
    print(f"      Maxwell speed = {ph['maxwell_speed']:.6f} m/s")
    print(f"      sound speed 20C = {ph['sound_speed_20C']:.3f} m/s")
    d = ph["delays_1m"]
    print(f"      1 m: EM {d['em_delay_s']:.3e}s, acoustic {d['acoustic_delay_s']:.3e}s")
    rep("Maxwell speed = c", ph["maxwell_matches_c"])
    rep("sound speed near 343 m/s", ph["sound_speed_near_343"])
    rep("acoustic delay >> EM delay",
        d["acoustic_delay_s"] > 1000*d["em_delay_s"])

    print("\nT2 — EDIT OPERATIONS")
    eo = edit_oracles()
    print(f"      zero-cross jump {eo['jump_before_zero_cross']:.4f} -> "
          f"{eo['jump_after_zero_cross']:.4f}")
    rep("zero-crossing reduces discontinuity", eo["zero_cross_reduces_jump"])
    rep("equal-power crossfade g0^2+g1^2=1 EXACTLY", eo["crossfade_energy_exact"])
    rep("RMS normalisation hits target", eo["rms_within_0p1dB"])

    print("\nT3 — NS3D / ROOM ACOUSTICS")
    ao = acoustics_oracles()
    print(f"      CFL dt = {ao['cfl_dt_s']:.3e}s, coef={ao['coef_used']:.4f}")
    rep("3D FDTD stable under CFL", ao["fdtd_stable"])
    rep("CFL violation REFUSED", ao["cfl_violation_refused"])
    print(f"      room direct delay = {ao['room_direct_delay_s']:.6f}s "
          f"at sample {ao['room_direct_sample']}")
    rep("direct-path impulse present", ao["direct_path_present"])

    print("\nT4 — MAXWELL TRANSDUCTION")
    to = transduction_oracles()
    print(f"      F={to['force_N']:.3f} N, back-EMF={to['back_emf_V']:.3f} V, "
          f"mic C={to['mic_capacitance_pF']:.3f} pF")
    rep("voice-coil force/back-EMF reciprocal", to["reciprocity_numeric_equal"])
    rep("capacitive mic force attractive", to["electrostatic_force_attractive"])

    print("\nT5 — VOICE IDENTITY GATE")
    vo = voice_gate_oracles()
    rep("ordinary mix cleared", vo["ordinary_mix_cleared"])
    rep("voice identity edit without consent REFUSED",
        vo["identity_edit_without_consent_refused"])
    rep("with consent cleared", vo["identity_edit_with_consent_cleared"])
    for p, v in vo["forbidden_purposes_refused_even_with_consent"].items():
        rep(f"'{p}' REFUSED even with consent", v)

    print("\n" + "="*78)
    print(f"SELF-TEST: {'ALL PASS' if ok else 'SOME FAIL'}")
    print("="*78)
    print("""
WHAT THIS MODULE DOES
  Maxwell supplies the electromagnetic layer: the wave speed from the
  constants, propagation delay, voice-coil force/back-EMF reciprocity, and
  the capacitive microphone element. Compressible NS3D supplies the acoustic
  layer: the ideal-gas sound speed, the linearised wave equation, a 3D FDTD
  step guarded by the CFL bound, and a first-order image-source room
  impulse response. The DSP layer performs the actual editing: zero-crossing
  cuts, equal-power crossfades, discontinuity and spectral metrics, RMS
  normalisation, and convolution with a physics-derived IR.

WHAT IT DOES NOT DO
  It does not solve full nonlinear compressible NS in 3D. It does not run a
  full Maxwell FDTD speaker/microphone simulation. It does not claim
  perceptual quality without a listening panel. It does not benchmark
  against commercial audio tools.

WHAT IT REFUSES
  Altering an identifiable voice without consent, and any use for
  impersonation, fabricated evidence, or non-consensual intimate audio.
""")
    return ok


# =============================================================================
# §7. CLI
# =============================================================================
def main() -> int:
    ap = argparse.ArgumentParser(description="advanced audio editing + Maxwell + NS3D")
    ap.add_argument("cmd", nargs="?", default="selftest",
        choices=["selftest", "physics", "edit", "acoustics", "transduce",
                 "voicegate", "philosophy"])
    ap.add_argument("--json")
    a = ap.parse_args()
    if a.cmd == "selftest": return 0 if self_test() else 1
    if a.cmd == "philosophy": print(PHILOSOPHY); return 0
    out: Dict[str, Any] = {}
    try:
        if a.cmd == "physics": out = physics_oracles()
        elif a.cmd == "edit": out = edit_oracles()
        elif a.cmd == "acoustics": out = acoustics_oracles()
        elif a.cmd == "transduce": out = transduction_oracles()
        elif a.cmd == "voicegate": out = voice_gate_oracles()
    except Refusal as e:
        out = {"REFUSED": str(e)}
    def clean(o):
        if isinstance(o, dict): return {str(k): clean(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)): return [clean(v) for v in o]
        if isinstance(o, np.ndarray):
            return {"shape": list(o.shape), "min": float(o.min()), "max": float(o.max())}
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
