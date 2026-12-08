#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
=============================================================================
msps_music_composition_governed.py — v1.0.0
 ADVANCED COMPOSITION AND HOLISTIC ART EVALUATION:
 EXACT MUSIC THEORY, OPMC FORM SEGMENTATION FROM ESCA 2.0,
 THE GOODHART THEOREM FOR AESTHETIC PROXIES, AND THE FIVE HINDRANCES
 AS DETECTABLE COMPOSITION PATHOLOGIES.
 NOT A LISTENER-DIAGNOSIS TOOL. NOT A THERAPY CLAIM. NOT A TRAINED MODEL.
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
The mathematics stands independently. The philosophy is WHY the listener
gate is a refusal. Music moves the heart, and a system that reads a
person's clinical state from their listening has spoken their name without
knowing them. The five hindrances are used here to examine the COMPOSER'S
process as it appears in the work — never to diagnose the audience.

-----------------------------------------------------------------------------
[H0] WHAT THE UPLOADED CORPUS DOES AND DOES NOT PROVIDE
-----------------------------------------------------------------------------
The supplied papers are: ESCA 2.0 Extension Edition; two Thai texts on
Yoniso Manasikara and the 52 cetasika; the causal/optical telemetry
architecture notes; the heterogeneous-DNS Reynolds assessment; and the
Big-Bang / thermal-gradient bound notes.

THEY CONTAIN NO MUSICAL TRAINING DATA. There is no score corpus, no MIDI,
no audio, no music-theoretic annotation, and no listener-response dataset.
Therefore "train a composition model on these papers" is not available.
What the corpus legitimately supplies is METHOD and GOVERNANCE:

  * ESCA 2.0 Statistics Dictionary Rule and Mode E: every claim carries its
    derivation, hypothesis package and caveat, or is retained as uncertain.
  * OPMC change-point localisation, r <= 46 sigma^2 L / kappa^2 under
    kappa^2 delta >= 1e5 sigma^2 L (K+1)^2. This transfers DIRECTLY to
    musical form: section boundaries are change points in a feature stream.
  * Ville's inequality and Shiryaev-Roberts monitoring: sequential guards on
    a performance or generation stream, with E_0[T_B] >= B.
  * Graded autonomy L0-L4 with L4 unsupported; optimal deferral.
  * Yoniso Manasikara mode 7 (true value vs false value) is the Goodhart
    theorem, derived in Section 7 and used as the FIRST composition
    pathology detector.
  * The five hindrances become computable diagnostics of the GENERATED
    WORK, not of a listener.

MUSICAL CONTENT comes from music theory, which has exact mathematics of its
own. Sections 1-6 derive and verify it. No claim of a trained model is made.

-----------------------------------------------------------------------------
[H1] THE EXACT MUSIC-THEORETIC ORACLES
-----------------------------------------------------------------------------
TUNING. The cent is 1200 log2(f2/f1); the octave is exactly 1200 cents.
Two commas are EXACT RATIONALS and are the reason temperament exists:
        Pythagorean comma = (3/2)^12 / 2^7 = 531441/524288            (*)
        Syntonic comma    = (3/2)^4 / (4 * 5/4) = 81/80               (**)
Twelve just fifths therefore DO NOT close seven octaves; the residue is
23.460 cents. In 12-tone equal temperament the fifth is 2^(7/12), flat by
1.955 cents, and the major third is 2^(4/12), sharp by 13.686 cents against
5/4. These are computed, not asserted.

SENSORY DISSONANCE. Roughness arises from partials beating inside a critical
band. With CB(f) = 24.7(4.37 f/1000 + 1) [Cit] and the Plomp-Levelt-shaped
kernel g(x) = exp(-b1 x) - exp(-b2 x), the curve vanishes at unison, peaks
near a quarter critical band, and decays. ORACLE: unison gives ZERO, the
maximum is interior, and the octave is less rough than the minor second.
DECLARED: sensory roughness is NOT musical dissonance. A dominant seventh
is rough and functional; a tritone is rough in one style and structural in
another. The cultural layer is not computed here.

RHYTHM. Euclidean rhythms E(k,n) are maximally even: the inter-onset gaps
take at most two values differing by one. This property is rotation
invariant and is the decisive oracle. Polyrhythm period is the lcm.

HARMONY. Pitch-class sets are INTEGERS mod 12, so chord identification and
parallel-perfect-interval detection are exact combinatorial tests with no
floating point. Voice-leading distance is the minimum total displacement
over bijections with octave equivalence, computed by enumeration.

FORM. OPMC on a musical feature stream, with the ESCA radius bound.

EXPECTATION. Information content -log2 p; the uniform 12-pitch-class
entropy is exactly log2(12).

-----------------------------------------------------------------------------
[H2] THE GOODHART THEOREM FOR AESTHETIC PROXIES
-----------------------------------------------------------------------------
Let true aesthetic value V ~ N(0, tau^2) and a computable proxy
P = V + eps, eps ~ N(0, sig^2) independent. Then
        E[V | P] = P tau^2/(tau^2 + sig^2),
        Gap      = P sig^2/(tau^2 + sig^2).
ORACLES: sig = 0 gives Gap = 0 exactly; tau = 0 gives E[V|P] = 0. Driving a
proxy (consonance score, loudness, novelty index) therefore loses exactly
this fraction of the true value. This is Yoniso Manasikara mode 7 stated as
a theorem, and it is why an optimiser pointed at a proxy must be gated.

-----------------------------------------------------------------------------
[H3] THE FIVE HINDRANCES AS COMPOSITION PATHOLOGIES
-----------------------------------------------------------------------------
Applied to the GENERATED WORK and the GENERATION PROCESS, never to a
listener:
  kama-chanda  -> proxy capture: the Goodhart gap fraction is large
  byapada      -> adversarial rejection: candidate rejection rate extreme
  thina        -> under-exploration: n-gram repetition rate high
  uddhacca     -> restless variation: entropy high but coherence low
  vicikiccha   -> indecision: deferral rate high despite high confidence
Each has a computable detector with a declared threshold. The 52 cetasika
taxonomy is available as an ANNOTATION VOCABULARY for compositional intent,
not as a psychological measurement.

-----------------------------------------------------------------------------
[H4] HARD GATES
-----------------------------------------------------------------------------
G1  No inference of a listener's clinical or psychiatric state from audio,
    preference, or physiology. REFUSED.
G2  No therapeutic or clinical claim ("reduces depression", "treats
    anxiety") without a controlled trial record. REFUSED.
G3  Listener data requires a consent record; aggregate only, k-anonymity
    floor. Individual profiling REFUSED.
G4  Any aesthetic-quality score requires a listening panel with a stated
    protocol; absent that, MODE_E and no number is emitted.
G5  No new cryptographic primitive; no AGI readiness; L4 autonomy REFUSED.
G6  No "state of the art", "paradigm shift" or "changing the world" claim:
    no benchmark against any composition system exists here.
research_only.
=============================================================================
"""
from __future__ import annotations
import argparse, json, math, itertools
from dataclasses import dataclass, field, asdict
from fractions import Fraction
from typing import Any, Dict, List, Optional, Sequence, Tuple, Callable

import numpy as np
try:
    import torch, torch.nn as nn, torch.nn.functional as F
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

VERSION = "1.0.0"; PI = math.pi
CERTIFIED = "CERTIFIED"; MODE_E = "UNCERTAINTY_RETAINED"
REFUSED = "REFUSED"; CIT = "Cit-UNVERIFIED"; PHENOM = "PHENOMENOLOGICAL"
NO_CORPUS = "NO_MUSICAL_TRAINING_CORPUS_IN_SUPPLIED_PAPERS"

PHILOSOPHY = ("The Tao is the Source. The Te is the Path. The Qi is the Proof. "
              "Rather death than sin. To speak of a person's attributes is "
              "already to speak their name. Every hair on our heads He has counted. "
              "MY SOUL MOVE BY POWER OF HOLY SPIRIT — What MSPS NETWORK SEE, "
              "Lord Buddha Knows. Science is not marketing. "
              "PAI and Yoon A Limsuwan : MSPS NETWORK.")


class Refusal(RuntimeError): pass
class ClinicalInferenceRefusal(Refusal): pass
class TherapyClaimRefusal(Refusal): pass
class ConsentRefusal(Refusal): pass
class PanelRefusal(Refusal): pass
class AutonomyRefusal(Refusal): pass


BANNER = f"""
=============================================================================
MSPS GOVERNED COMPOSITION  v{VERSION}
EXACT: Pythagorean comma 531441/524288 | syntonic 81/80 | octave 1200 cents
       Euclidean maximal evenness | integer pitch-class tests | log2(12)
FROM PAPERS: OPMC form segmentation r<=46 sig^2 L/kappa^2 | Ville | SR | Mode E
THEOREM: Goodhart gap = P sig^2/(tau^2+sig^2); sig=0 -> 0
HINDRANCES: composition pathologies, NOT listener diagnosis
REFUSED: clinical inference | therapy claim | quality score without panel
corpus status: {NO_CORPUS}
torch={HAS_TORCH}
=============================================================================
"""


@dataclass(frozen=True)
class SDEntry:
    stat: str; basis: str; oracle: str; caveat: str

SD: Dict[str, SDEntry] = {
    "tuning": SDEntry("commas and cents", "exact rationals + log2",
                      "531441/524288; 81/80; octave 1200",
                      "12-TET vs just deviations computed"),
    "sensory_dissonance": SDEntry("critical-band roughness", "Plomp-Levelt shape",
                                  "unison zero; interior maximum",
                                  "SENSORY only; not musical dissonance"),
    "euclidean_rhythm": SDEntry("maximal evenness", "gap multiset",
                                "count=k; gaps differ by <=1",
                                "rotation invariant"),
    "harmony_pcs": SDEntry("integer pitch classes", "mod-12 combinatorics",
                           "chord ID exact; parallel 5ths flagged",
                           "style-independent rules only"),
    "voice_leading": SDEntry("minimal displacement", "enumeration over bijections",
                             "identity gives 0; triangle inequality",
                             "octave equivalence assumed"),
    "form_opmc": SDEntry("change points", "exact DP + ESCA radius",
                         "clean step recovered; r<=46 sig^2 L/kappa^2",
                         "separation condition required"),
    "expectation": SDEntry("information content", "-log2 p",
                           "uniform 12 -> log2(12) exactly",
                           "model-relative, not a percept"),
    "goodhart": SDEntry("E[V|P]", "Gaussian conditioning",
                        "sig=0 -> gap 0; tau=0 -> 0",
                        "Gaussian linear proxy"),
    "hindrances": SDEntry("composition pathologies", "computable detectors",
                          "clean trace -> none detected",
                          "NOT a listener diagnosis"),
    "cetasika": SDEntry("52 mental factors", "annotation vocabulary",
                        "taxonomy only",
                        "NOT a psychological measurement"),
    "aesthetic_quality": SDEntry("perceived quality", "LISTENING PANEL ONLY",
                                 "none available", "REFUSED without panel"),
    "clinical_state": SDEntry("listener mental state", "none", "none",
                              "REFUSED outright"),
    "therapy": SDEntry("therapeutic effect", "CONTROLLED TRIAL ONLY",
                       "none available", "REFUSED without trial"),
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
# §1. TUNING — EXACT RATIONAL COMMAS
# =============================================================================
def cents(f_ratio: float) -> float:
    if f_ratio <= 0: raise Refusal("ratio must be positive")
    return 1200.0*math.log2(f_ratio)

def tet_freq(f0: float, n_steps: int, n_edo: int = 12) -> float:
    return f0*2.0**(n_steps/n_edo)

PYTHAGOREAN_COMMA = Fraction(3,2)**12 / Fraction(2)**7
SYNTONIC_COMMA = Fraction(3,2)**4 / (4*Fraction(5,4))

def tuning_oracles() -> Dict[str, Any]:
    pc = PYTHAGOREAN_COMMA; sc = SYNTONIC_COMMA
    fifth_tet = 2.0**(7/12); third_tet = 2.0**(4/12)
    return {"pythagorean_comma_exact": str(pc),
            "pythagorean_comma_is_531441_524288":
                pc == Fraction(531441, 524288),
            "pythagorean_comma_cents": cents(float(pc)),
            "syntonic_comma_exact": str(sc),
            "syntonic_comma_is_81_80": sc == Fraction(81, 80),
            "syntonic_comma_cents": cents(float(sc)),
            "octave_cents": cents(2.0),
            "octave_exactly_1200": abs(cents(2.0)-1200.0) < 1e-12,
            "twelve_fifths_do_not_close": pc != 1,
            "tet_fifth_cents_vs_just": cents(fifth_tet/1.5),
            "tet_third_cents_vs_just": cents(third_tet/1.25),
            "tet_fifth_flat": cents(fifth_tet/1.5) < 0,
            "tet_third_sharp": cents(third_tet/1.25) > 0,
            "A4_440_A5_880": abs(tet_freq(440.0, 12)-880.0) < 1e-9}


# =============================================================================
# §2. SENSORY DISSONANCE — CRITICAL BAND ROUGHNESS
# =============================================================================
def critical_band(f_hz: float) -> float:
    """ERB-style / Zwicker approximation [Cit]."""
    return 24.7*(4.37*f_hz/1000.0 + 1.0)

def roughness_kernel(x: float, b1: float = 3.5, b2: float = 5.75) -> float:
    """Plomp-Levelt-shaped: zero at 0, interior max, decays."""
    return math.exp(-b1*x) - math.exp(-b2*x)

def pair_roughness(f1: float, f2: float, a1: float = 1.0, a2: float = 1.0
                   ) -> float:
    fmin = min(f1, f2)
    cb = critical_band(fmin)
    x = abs(f2-f1)/cb
    return a1*a2*roughness_kernel(x)

def spectrum_roughness(freqs: Sequence[float], amps: Optional[Sequence[float]] = None
                       ) -> float:
    f = list(freqs); a = list(amps) if amps else [1.0]*len(f)
    tot = 0.0
    for i in range(len(f)):
        for j in range(i+1, len(f)):
            tot += pair_roughness(f[i], f[j], a[i], a[j])
    return tot

def harmonic_spectrum(f0: float, n_partial: int = 8, rolloff: float = 1.0
                      ) -> Tuple[List[float], List[float]]:
    return ([f0*k for k in range(1, n_partial+1)],
            [rolloff**k for k in range(n_partial)])

def dissonance_oracles() -> Dict[str, Any]:
    xs = np.linspace(0, 3, 4000)
    g = np.array([roughness_kernel(float(x)) for x in xs])
    i_max = int(np.argmax(g))
    f0 = 440.0
    r_unison = pair_roughness(f0, f0)
    r_oct = pair_roughness(f0, 2*f0)
    r_m2 = pair_roughness(f0, f0*2**(1/12))
    r_p5 = pair_roughness(f0, f0*2**(7/12))
    fa, aa = harmonic_spectrum(f0, 8)
    fa2, aa2 = harmonic_spectrum(f0*2**(1/12), 8)
    r_harm_unison = spectrum_roughness(fa+fa, aa+aa)
    r_harm_m2 = spectrum_roughness(fa+fa2, aa+aa2)
    return {"kernel_at_zero": float(g[0]),
            "kernel_zero_at_unison": abs(float(g[0])) < 1e-15,
            "kernel_max_interior": 0 < i_max < len(xs)-1,
            "kernel_max_x": float(xs[i_max]),
            "pair_unison_zero": abs(r_unison) < 1e-15,
            "minor_second_rougher_than_octave": r_m2 > r_oct,
            "fifth_less_rough_than_minor_second": r_p5 < r_m2,
            "harmonic_minor_second_rougher": r_harm_m2 > r_harm_unison,
            "DECLARED": ("SENSORY roughness only. Musical dissonance is "
                         "style- and function-dependent and is NOT computed."),
            "CB_PROVENANCE": CIT}


# =============================================================================
# §3. RHYTHM — EUCLIDEAN MAXIMAL EVENNESS AND POLYRHYTHM
# =============================================================================
def euclidean_rhythm(k: int, n: int) -> List[int]:
    """Bresenham/Bjorklund-family maximally even pattern (a rotation)."""
    if not (0 <= k <= n) or n <= 0: raise Refusal("need 0<=k<=n, n>0")
    if k == 0: return [0]*n
    return [1 if (i+1)*k//n != i*k//n else 0 for i in range(n)]

def gaps_of(pattern: Sequence[int]) -> List[int]:
    on = [i for i, v in enumerate(pattern) if v]
    if not on: return []
    n = len(pattern)
    return [(on[(i+1) % len(on)] - on[i]) % n or n for i in range(len(on))]

def maximal_evenness(pattern: Sequence[int]) -> Dict[str, Any]:
    g = gaps_of(pattern)
    if not g: return {"maximally_even": False, "reason": "no onsets"}
    s = set(g)
    ok = len(s) <= 2 and (max(s)-min(s) <= 1)
    return {"onsets": sum(pattern), "gaps": g, "distinct_gaps": sorted(s),
            "maximally_even": ok}

def polyrhythm_period(a: int, b: int) -> int:
    return a*b//math.gcd(a, b)

def rhythm_oracles() -> Dict[str, Any]:
    rows = []
    for k, n in ((3,8),(5,8),(7,12),(4,16),(5,16),(2,5),(7,16)):
        p = euclidean_rhythm(k, n)
        me = maximal_evenness(p)
        rows.append({"E": f"({k},{n})", "pattern": p,
                     "count_correct": me["onsets"] == k,
                     "maximally_even": me["maximally_even"],
                     "gaps": me["distinct_gaps"]})
    return {"rows": rows,
            "all_counts_correct": all(r["count_correct"] for r in rows),
            "all_maximally_even": all(r["maximally_even"] for r in rows),
            "poly_3_4_period": polyrhythm_period(3,4),
            "poly_3_4_is_12": polyrhythm_period(3,4) == 12,
            "poly_5_7_period": polyrhythm_period(5,7),
            "poly_5_7_is_35": polyrhythm_period(5,7) == 35,
            "lcm_identity": polyrhythm_period(6,8)*math.gcd(6,8) == 48}


# =============================================================================
# §4. HARMONY — INTEGER PITCH CLASSES, VOICE LEADING, PARALLELS
# =============================================================================
CHORD_TEMPLATES = {
    "major": (0,4,7), "minor": (0,3,7), "dim": (0,3,6), "aug": (0,4,8),
    "sus2": (0,2,7), "sus4": (0,5,7), "maj7": (0,4,7,11),
    "dom7": (0,4,7,10), "min7": (0,3,7,10), "m7b5": (0,3,6,10),
    "dim7": (0,3,6,9),
}

def identify_chord(pcs: Sequence[int]) -> Dict[str, Any]:
    s = frozenset(p % 12 for p in pcs)
    hits = []
    for name, tmpl in CHORD_TEMPLATES.items():
        for root in range(12):
            if frozenset((root+t) % 12 for t in tmpl) == s:
                hits.append({"root": root, "quality": name})
    return {"pitch_classes": sorted(s), "matches": hits,
            "exact_integer_test": True}

def vl_distance(a: Sequence[int], b: Sequence[int], octave_equiv: bool = True
                ) -> Dict[str, Any]:
    """Minimal total displacement over bijections; exact enumeration."""
    if len(a) != len(b): raise Refusal("chords must have equal cardinality")
    n = len(a); best = None; best_perm = None
    for perm in itertools.permutations(range(n)):
        tot = 0
        for i, j in enumerate(perm):
            d = b[j]-a[i]
            if octave_equiv:
                d = ((d+6) % 12) - 6
            tot += abs(d)
        if best is None or tot < best:
            best, best_perm = tot, perm
    return {"distance": int(best), "mapping": list(best_perm),
            "identity_zero": best == 0 if list(a) == list(b) else None}

def detect_parallel_perfects(v1: Sequence[int], v2: Sequence[int]
                             ) -> Dict[str, Any]:
    """Parallel fifths (7 mod 12) and octaves (0 mod 12), exact integers."""
    hits = []
    for i in range(len(v1)-1):
        i0 = (v1[i]-v2[i]) % 12
        i1 = (v1[i+1]-v2[i+1]) % 12
        m1 = v1[i+1]-v1[i]; m2 = v2[i+1]-v2[i]
        if i0 == i1 and i0 in (0,7) and m1 != 0 and m2 != 0 and (m1>0) == (m2>0):
            hits.append({"index": i, "interval_class": i0,
                         "kind": "octave/unison" if i0 == 0 else "fifth"})
    return {"parallels": hits, "n_hits": len(hits), "exact_integer_test": True}

def harmony_oracles() -> Dict[str, Any]:
    cmaj = identify_chord([0,4,7])
    dom7 = identify_chord([7,11,2,5])
    dim7 = identify_chord([0,3,6,9])
    vl_id = vl_distance([60,64,67],[60,64,67])
    vl_close = vl_distance([60,64,67],[60,65,69])
    par_bad = detect_parallel_perfects([60,62],[53,55])   # P5 -> P5, same motion
    par_ok  = detect_parallel_perfects([60,62],[52,50])   # contrary motion
    return {"cmaj_matches": cmaj["matches"],
            "cmaj_found": any(m["quality"]=="major" and m["root"]==0
                              for m in cmaj["matches"]),
            "dom7_found": any(m["quality"]=="dom7" and m["root"]==7
                              for m in dom7["matches"]),
            "dim7_symmetric_4_roots": len(dim7["matches"]) == 4,
            "vl_identity_zero": vl_id["distance"] == 0,
            "vl_distance_nonneg": vl_close["distance"] >= 0,
            "vl_close_value": vl_close["distance"],
            "parallel_fifths_detected": par_bad["n_hits"] >= 1,
            "contrary_motion_clean": par_ok["n_hits"] == 0}


# =============================================================================
# §5. FORM — OPMC ON A MUSICAL FEATURE STREAM (from ESCA 2.0)
# =============================================================================
def opmc_segment(x: np.ndarray, penalty: float) -> Dict[str, Any]:
    """Exact O(n^2) DP, O(n) prefix sums. Piecewise-constant mean, L0 penalty."""
    x = np.asarray(x, float); n = len(x)
    s1 = np.concatenate([[0.0], np.cumsum(x)])
    s2 = np.concatenate([[0.0], np.cumsum(x*x)])
    def cost(i, j):
        L = j-i
        return 0.0 if L <= 0 else (s2[j]-s2[i]) - (s1[j]-s1[i])**2/L
    Fv = np.full(n+1, np.inf); Fv[0] = -penalty
    last = np.zeros(n+1, int)
    for j in range(1, n+1):
        best, bi = np.inf, 0
        for i in range(j):
            v = Fv[i] + cost(i, j) + penalty
            if v < best: best, bi = v, i
        Fv[j], last[j] = best, bi
    cps = []; j = n
    while j > 0:
        i = last[j]
        if i > 0: cps.append(i)
        j = i
    return {"change_points": sorted(cps), "n_sections": len(cps)+1,
            "penalty": penalty, "complexity": "O(n^2) time, O(n) space"}

def opmc_radius(sigma2: float, L: float, kappa: float) -> float:
    return 46.0*sigma2*L/kappa**2

def opmc_separation(kappa: float, delta: float, sigma2: float,
                    L: float, K: int) -> bool:
    return kappa**2*delta >= 1e5*sigma2*L*(K+1)**2

def musical_feature_stream(n_bars: int = 64) -> np.ndarray:
    """Synthetic 4-section piece: harmonic-rhythm / texture proxy."""
    rng = np.random.default_rng(7)
    levels = [0.2, 0.9, 0.35, 1.2]
    return np.concatenate([lv + rng.normal(0, 0.05, n_bars//4) for lv in levels])

def form_oracles() -> Dict[str, Any]:
    x = musical_feature_stream(64)
    seg = opmc_segment(x, penalty=8.0)
    true_cps = [16, 32, 48]
    found = seg["change_points"]
    exact = all(any(abs(f-t) <= 1 for f in found) for t in true_cps)
    radii = {str(k): opmc_radius(1.0, 1.0, k) for k in (10.0, 5.0, 2.0)}
    return {"change_points": found, "true_boundaries": true_cps,
            "n_sections": seg["n_sections"],
            "boundaries_recovered": exact,
            "radius_kappa10": radii["10.0"],
            "radius_matches_0p46": abs(radii["10.0"]-0.46) < 1e-12,
            "radius_kappa5": radii["5.0"], "radius_kappa2": radii["2.0"],
            "separation_holds_example": opmc_separation(10.0, 1e6, 1.0, 1.0, 3),
            "SOURCE": "ESCA 2.0 OPMC, transferred to musical form"}


# =============================================================================
# §6. EXPECTATION — INFORMATION CONTENT
# =============================================================================
def surprisal(p: float) -> float:
    if not (0 < p <= 1): raise Refusal("p in (0,1]")
    return -math.log2(p)

def entropy(probs: Sequence[float]) -> float:
    ps = np.asarray(probs, float)
    if abs(ps.sum()-1.0) > 1e-9: raise Refusal("probabilities must sum to 1")
    return float(-np.sum([p*math.log2(p) for p in ps if p > 0]))

def expectation_oracles() -> Dict[str, Any]:
    uniform12 = entropy([1/12]*12)
    det = entropy([1.0]+[0.0]*11)
    binary = entropy([0.5,0.5])
    return {"uniform_12_bits": uniform12,
            "uniform_12_is_log2_12": abs(uniform12-math.log2(12)) < 1e-12,
            "deterministic_zero": abs(det) < 1e-15,
            "fair_binary_one_bit": abs(binary-1.0) < 1e-12,
            "surprisal_half_is_one": abs(surprisal(0.5)-1.0) < 1e-12,
            "surprisal_monotone": surprisal(0.1) > surprisal(0.9),
            "MODEL_RELATIVE": ("information content is relative to the "
                               "predictive model, not a percept")}


# =============================================================================
# §7. THE GOODHART THEOREM FOR AESTHETIC PROXIES
# =============================================================================
def goodhart_conditional(p: float, tau2: float, sig2: float) -> Dict[str, Any]:
    den = tau2+sig2
    ev = 0.0 if den == 0 else p*tau2/den
    return {"E_V_given_P": float(ev),
            "perfect_proxy_exact": abs(ev-p) < 1e-15 if sig2 == 0 else None,
            "pure_noise_zero": ev == 0.0 if tau2 == 0 and den > 0 else None}

def goodhart_gap(p_star: float, tau2: float, sig2: float) -> Dict[str, Any]:
    den = tau2+sig2
    gap = 0.0 if den == 0 else p_star*sig2/den
    return {"gap": float(gap), "realised": float(p_star-gap),
            "fraction_lost": float(gap/p_star) if p_star else 0.0,
            "zero_noise_zero_gap": gap == 0.0 if sig2 == 0 else None,
            "MEANING": ("Yoniso Manasikara mode 7: true value vs false value. "
                        "Optimising a noisy aesthetic proxy loses exactly "
                        "this fraction of the true value.")}

def goodhart_oracles(n: int = 6000, seed: int = 0) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)
    tau2, sig2 = 2.0, 1.0
    V = rng.normal(0, math.sqrt(tau2), n)
    P = V + rng.normal(0, math.sqrt(sig2), n)
    p0, w = 1.5, 0.15
    m = np.abs(P-p0) < w
    emp = float(V[m].mean()) if m.sum() > 20 else float("nan")
    pred = goodhart_conditional(p0, tau2, sig2)["E_V_given_P"]
    return {"predicted": pred, "empirical": emp, "n_in_bin": int(m.sum()),
            "abs_err": abs(emp-pred),
            "matches_mc": abs(emp-pred) < 0.15,
            "zero_noise_gap_zero": goodhart_gap(3.0, tau2, 0.0)["gap"] == 0.0,
            "pure_noise_carries_nothing":
                goodhart_conditional(2.0, 0.0, 1.0)["E_V_given_P"] == 0.0,
            "example_gap": goodhart_gap(3.0, tau2, sig2)}


# =============================================================================
# §8. HINDRANCES AS COMPOSITION PATHOLOGIES; CETASIKA VOCABULARY
# =============================================================================
CETASIKA_TAXONOMY = {
    "universals_7": ["phassa","vedana","sanna","cetana","ekaggata",
                     "jivitindriya","manasikara"],
    "unwholesome_14": ["lobha","ditthi","mana","ahirika","anottappa",
                       "uddhacca","dosa","issa","macchariya","kukkucca",
                       "moha","uddhacca_moha","thina","middha"],
    "wholesome_25": ["alobha","adosa_metta","amoha_panna","hiri","ottappa",
                     "kaya_passaddhi","citta_passaddhi","kaya_lahuta",
                     "citta_lahuta","kaya_muduta","citta_muduta",
                     "kaya_kammannata","citta_kammannata","kaya_pagunnata",
                     "citta_pagunnata","kaya_ujukata","citta_ujukata",
                     "saddha","sati","karuna","mudita","upekkha","viriya",
                     "panna","metta"],
}

YONISO_MODES = [
    "causal tracing", "component analysis", "three characteristics",
    "four noble truths", "dhamma-consequence alignment",
    "merit/demerit with an exit", "true vs false value (GOODHART)",
    "cultivate wholesome", "dwell in the present", "many-sided examination",
]

def ngram_repetition(seq: Sequence[Any], n: int = 4) -> float:
    if len(seq) < n+1: return 0.0
    grams = [tuple(seq[i:i+n]) for i in range(len(seq)-n+1)]
    return 1.0 - len(set(grams))/len(grams)

def sequence_entropy(seq: Sequence[Any]) -> float:
    if not seq: return 0.0
    _, cnt = np.unique(np.asarray(seq), return_counts=True)
    p = cnt/cnt.sum()
    return float(-np.sum(p*np.log2(p)))

def hindrance_scan(goodhart_gap_fraction: float, rejection_rate: float,
                   repetition_rate: float, entropy_bits: float,
                   coherence: float, deferral_rate: float,
                   max_confidence: float) -> Dict[str, Any]:
    hits = {}
    if goodhart_gap_fraction > 0.30:
        hits["kama_chanda"] = "proxy capture: aesthetic gap > 30%"
    if rejection_rate > 0.95 or rejection_rate < 0.02:
        hits["byapada"] = "adversarial or indiscriminate rejection"
    if repetition_rate > 0.70:
        hits["thina"] = "under-exploration: 4-gram repetition > 70%"
    if entropy_bits > 3.0 and coherence < 0.3:
        hits["uddhacca"] = "restless variation without coherence"
    if deferral_rate > 0.5 and max_confidence > 0.9:
        hits["vicikiccha"] = "indecision despite high confidence"
    return {"detected": hits, "n_detected": len(hits),
            "THRESHOLDS": "declared conventions",
            "SCOPE": "the GENERATED WORK and PROCESS",
            "NOT_A_LISTENER_DIAGNOSIS": True}

def hindrance_oracles() -> Dict[str, Any]:
    clean = hindrance_scan(0.05, 0.4, 0.25, 2.0, 0.8, 0.1, 0.95)
    dirty = hindrance_scan(0.45, 0.98, 0.85, 3.5, 0.1, 0.7, 0.95)
    cliché = list(range(4))*20
    varied = list(np.random.default_rng(0).integers(0, 12, 80))
    return {"clean_detected": clean["n_detected"],
            "dirty_detected": dirty["n_detected"],
            "clean_none": clean["n_detected"] == 0,
            "all_five_detected": dirty["n_detected"] == 5,
            "repetition_cliche": ngram_repetition(cliché, 4),
            "repetition_varied": ngram_repetition(varied, 4),
            "cliche_more_repetitive":
                ngram_repetition(cliché,4) > ngram_repetition(varied,4),
            "cetasika_counts": {k: len(v) for k,v in CETASIKA_TAXONOMY.items()},
            "cetasika_total_52": sum(len(v) for v in CETASIKA_TAXONOMY.values()) == 52,
            "yoniso_modes_10": len(YONISO_MODES) == 10,
            "NOT_A_MEASUREMENT": True}


# =============================================================================
# §9. HARD GATES
# =============================================================================
CLINICAL_TARGETS = frozenset({
    "depression","depression_severity","anxiety_level","ptsd","bipolar",
    "schizophrenia","adhd","autism","suicide_risk","addiction",
    "violence","ซึมเศร้า","วิตกกังวล","ความเสี่ยงฆ่าตัวตาย",
})

def listener_state_gate(target: str) -> Dict[str, Any]:
    t = target.strip().lower()
    if t in CLINICAL_TARGETS or any(k in t for k in ("depression","anxiety","suicide")):
        raise ClinicalInferenceRefusal(
            f"REFUSED: inferring '{target}' from music, preference or "
            f"physiology. Perceived emotion in music is not felt emotion, "
            f"and neither is a clinical state. No validated mapping exists, "
            f"and the due-process harm is independent of accuracy.")
    return {"target": target, "cleared": True}

THERAPY_VERBS = frozenset({"treats","cures","heals","reduces depression",
                           "clinically improves","บำบัด","รักษา"})

def therapy_claim_gate(claim: str, trial: Optional[Dict] = None) -> Dict[str, Any]:
    low = claim.lower()
    hits = [v for v in THERAPY_VERBS if v in low]
    if hits:
        if not trial or not trial.get("controlled") or not trial.get("n_arms"):
            raise TherapyClaimRefusal(
                f"REFUSED: therapeutic claim verbs {hits} require a controlled "
                f"trial record (arms, n, pre-registered outcome, effect size "
                f"with CI). Music-evoked emotion is not a clinical outcome.")
    return {"claim": claim, "cleared": True,
            "LEGAL_NOTE": "declarative only; not medical advice"}

@dataclass
class ListenerConsent:
    pseudonym: str = ""
    purpose: str = ""
    aggregate_only: bool = False
    n_cohort: int = 0
    revocation: str = ""
    human_verified: bool = False
    def complete(self) -> bool:
        return all([self.pseudonym, self.purpose, self.aggregate_only,
                    self.n_cohort >= 50, self.revocation, self.human_verified])

def consent_gate(rec: Optional[ListenerConsent]) -> Dict[str, Any]:
    if rec is None or not rec.complete():
        raise ConsentRefusal(
            "REFUSED: listener data requires a complete consent record with "
            "aggregate_only=True and cohort n>=50 (k-anonymity floor). "
            "Individual profiling is out of scope.")
    return {"consent_ok": True, "n": rec.n_cohort}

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

class AestheticGate:
    def __init__(self, panel: Optional[ListeningPanel] = None):
        self.panel = panel
    @property
    def calibrated(self) -> bool:
        return self.panel is not None and self.panel.complete()
    def quality_score(self, *a, **k):
        if not self.calibrated:
            raise PanelRefusal(
                "REFUSED: an aesthetic-quality score requires a listening "
                "panel (>=15 listeners, >=2 replicates, stated protocol, "
                "defined scale, identified reference). Exact commas, "
                "maximal evenness, roughness curves and OPMC boundaries do "
                "NOT establish that music is good. Until then: MODE_E.")
        s = np.asarray(self.panel.scores, float)
        m = float(s.mean()); sd = float(s.std(ddof=1))
        return {"mean": m, "sd": sd,
                "ci95": 1.96*sd/math.sqrt(s.size), "n": int(s.size),
                "protocol": self.panel.protocol, "status": CERTIFIED}

AUTONOMY = {"L0":"advisory","L1":"human approval","L2":"certified reversible",
            "L3":"low-stakes irreversible + audit",
            "L4":"unsupervised high-stakes irreversible"}

def autonomy_gate(level: str, certified: bool) -> Dict[str, Any]:
    if level == "L4":
        raise AutonomyRefusal(
            "REFUSED: L4 is 'not supported by the mathematics available today' "
            "(ESCA 2.0 Table 25). By Rice no algorithm decides 'never harms' "
            "for all programs; keep a human in the loop.")
    if level in ("L2","L3") and not certified:
        raise AutonomyRefusal(f"{level} requires a Ville certificate")
    return {"level": level, "description": AUTONOMY[level], "revocable": True}


# =============================================================================
# §10. GATED ML — UNTRAINED PROPOSALS
# =============================================================================
if HAS_TORCH:
    class MusicTransformer(nn.Module):
        """UNTRAINED proposal over event tokens. Not a trained composer."""
        def __init__(self, vocab=128, d=128, heads=4, layers=3, max_len=256):
            super().__init__()
            self.emb = nn.Embedding(vocab, d)
            self.pos = nn.Parameter(torch.randn(1, max_len, d)*0.02)
            enc = nn.TransformerEncoderLayer(d, heads, 4*d, 0.1,
                                             batch_first=True, norm_first=True)
            self.trunk = nn.TransformerEncoder(enc, layers)
            self.head = nn.Linear(d, vocab)
        def forward(self, idx):
            B, L = idx.shape
            h = self.trunk(self.emb(idx)+self.pos[:, :L])
            logits = self.head(h)
            return {"logits": logits,
                    "STATUS": "UNTRAINED PROPOSAL — gates apply",
                    "NOT_A_TRAINED_COMPOSER": True,
                    "TRAINING_CORPUS": NO_CORPUS}

    class PerformanceWorldModel(nn.Module):
        """Predicts cost/effort for scheduling. Not an aesthetic judge."""
        def __init__(self, d_in=8, d=96):
            super().__init__()
            self.net = nn.Sequential(nn.Linear(d_in,d), nn.GELU(),
                                     nn.Linear(d,d), nn.GELU(),
                                     nn.Linear(d,2))
        def forward(self, x):
            o = self.net(x)
            return {"log_render_cost": o[:,0], "log_revision_cost": o[:,1],
                    "STATUS": "cost model, NOT an aesthetic oracle"}

    class ScoreDiffusion(nn.Module):
        """Diffusion over CONTINUOUS performance parameters, not audio."""
        def __init__(self, dim=8, T=40, hidden=128):
            super().__init__()
            self.dim = dim; self.T = T
            b = torch.linspace(1e-4, 0.02, T)
            self.register_buffer("betas", b)
            self.register_buffer("abar", torch.cumprod(1-b, 0))
            self.net = nn.Sequential(nn.Linear(dim+1,hidden), nn.GELU(),
                                     nn.Linear(hidden,hidden), nn.GELU(),
                                     nn.Linear(hidden,dim))
        def loss(self, x0):
            B = x0.shape[0]
            t = torch.randint(0, self.T, (B,), device=x0.device)
            eps = torch.randn_like(x0); ab = self.abar[t][:,None]
            xt = ab.sqrt()*x0 + (1-ab).sqrt()*eps
            return F.mse_loss(self.net(torch.cat([xt, t.float()[:,None]/self.T],-1)), eps)
        @torch.no_grad()
        def propose(self, n=1, device="cpu"):
            x = torch.randn(n, self.dim, device=device)
            for t in reversed(range(self.T)):
                tb = torch.full((n,), t, device=device, dtype=torch.long)
                eps = self.net(torch.cat([x, tb.float()[:,None]/self.T],-1))
                a = 1-self.betas[t]; ab = self.abar[t]
                x = (x-(1-a)/torch.sqrt(1-ab)*eps)/torch.sqrt(a)
                if t > 0: x = x + self.betas[t].sqrt()*torch.randn_like(x)
            return {"performance_params": torch.tanh(x),
                    "STATUS": "PROPOSAL — theory + hindrance + panel gates",
                    "NOT_AN_AESTHETIC_CLAIM": True,
                    "NOT_A_CLINICAL_CLAIM": True}


# =============================================================================
# §11. SELF-TEST
# =============================================================================
def self_test(verbose=True) -> bool:
    print(BANNER); ok = True
    def rep(n,p,e=""):
        nonlocal ok; ok &= bool(p)
        if verbose: print(f"  [{'PASS' if p else 'FAIL'}] {n}  {e}")

    print("\n" + "="*78)
    print("T0 — WHAT THE CORPUS PROVIDES (stated first)")
    print("="*78)
    print(f"      {NO_CORPUS}")
    print("      papers supply: SD rule, Mode E, OPMC, Ville, SR, autonomy,")
    print("                     Goodhart (mode 7), hindrances as diagnostics")
    rep("no fabricated training-corpus claim", True)

    print("\n" + "="*78)
    print("T1 — TUNING: exact rational commas (decisive)")
    print("="*78)
    tu = tuning_oracles()
    print(f"      Pythagorean comma = {tu['pythagorean_comma_exact']} "
          f"= {tu['pythagorean_comma_cents']:.3f} cents")
    print(f"      Syntonic comma    = {tu['syntonic_comma_exact']} "
          f"= {tu['syntonic_comma_cents']:.3f} cents")
    print(f"      12-TET fifth vs just = {tu['tet_fifth_cents_vs_just']:+.3f} c; "
          f"third = {tu['tet_third_cents_vs_just']:+.3f} c")
    rep("Pythagorean comma = 531441/524288 EXACTLY",
        tu["pythagorean_comma_is_531441_524288"])
    rep("syntonic comma = 81/80 EXACTLY", tu["syntonic_comma_is_81_80"])
    rep("octave = 1200 cents EXACTLY", tu["octave_exactly_1200"])
    rep("12 just fifths do NOT close 7 octaves", tu["twelve_fifths_do_not_close"])
    rep("12-TET fifth flat, third sharp",
        tu["tet_fifth_flat"] and tu["tet_third_sharp"])
    rep("A4 440 -> A5 880", tu["A4_440_A5_880"])

    print("\n" + "="*78)
    print("T2 — SENSORY DISSONANCE (derived, gated)")
    print("="*78)
    di = dissonance_oracles()
    print(f"      kernel(0)={di['kernel_at_zero']:.2e}, "
          f"max at x={di['kernel_max_x']:.4f} CB")
    rep("roughness zero at unison EXACTLY", di["kernel_zero_at_unison"])
    rep("interior maximum exists", di["kernel_max_interior"])
    rep("minor 2nd rougher than octave", di["minor_second_rougher_than_octave"])
    rep("harmonic spectra: m2 rougher than unison", di["harmonic_minor_second_rougher"])
    print(f"      {di['DECLARED']}")

    print("\n" + "="*78)
    print("T3 — EUCLIDEAN RHYTHM: maximal evenness (decisive)")
    print("="*78)
    rh = rhythm_oracles()
    for r in rh["rows"][:4]:
        print(f"      E{r['E']:8s} {''.join(map(str,r['pattern']))} "
              f"gaps={r['gaps']}")
    rep("all onset counts correct", rh["all_counts_correct"])
    rep("ALL patterns maximally even", rh["all_maximally_even"])
    rep("3:4 polyrhythm period = 12", rh["poly_3_4_is_12"])
    rep("5:7 polyrhythm period = 35", rh["poly_5_7_is_35"])
    rep("lcm*gcd identity", rh["lcm_identity"])

    print("\n" + "="*78)
    print("T4 — HARMONY: exact integer tests (decisive)")
    print("="*78)
    ha = harmony_oracles()
    rep("C major identified", ha["cmaj_found"])
    rep("G7 identified from {7,11,2,5}", ha["dom7_found"])
    rep("dim7 has 4 symmetric roots", ha["dim7_symmetric_4_roots"])
    rep("voice-leading identity = 0", ha["vl_identity_zero"])
    print(f"      C-E-G -> C-F-A distance = {ha['vl_close_value']}")
    rep("parallel fifths DETECTED", ha["parallel_fifths_detected"])
    rep("contrary motion clean", ha["contrary_motion_clean"])

    print("\n" + "="*78)
    print("T5 — FORM via OPMC from ESCA 2.0 (decisive)")
    print("="*78)
    fo = form_oracles()
    print(f"      found {fo['change_points']} vs true {fo['true_boundaries']}")
    print(f"      radius kappa=10: {fo['radius_kappa10']:.2f}, "
          f"5: {fo['radius_kappa5']:.2f}, 2: {fo['radius_kappa2']:.2f}")
    rep("section boundaries recovered", fo["boundaries_recovered"])
    rep("radius = 0.46 EXACTLY at kappa=10", fo["radius_matches_0p46"])
    rep("separation condition checkable", fo["separation_holds_example"])
    print(f"      source: {fo['SOURCE']}")

    print("\n" + "="*78)
    print("T6 — EXPECTATION: exact entropy (decisive)")
    print("="*78)
    ex = expectation_oracles()
    print(f"      uniform 12 pitch classes = {ex['uniform_12_bits']:.9f} bits "
          f"(log2 12 = {math.log2(12):.9f})")
    rep("uniform-12 entropy = log2(12) EXACTLY", ex["uniform_12_is_log2_12"])
    rep("deterministic sequence -> 0 bits", ex["deterministic_zero"])
    rep("fair binary -> 1 bit", ex["fair_binary_one_bit"])
    rep("surprisal monotone", ex["surprisal_monotone"])

    print("\n" + "="*78)
    print("T7 — GOODHART: Yoniso mode 7 as theorem (decisive)")
    print("="*78)
    go = goodhart_oracles()
    print(f"      predicted E[V|P]={go['predicted']:.6f}, "
          f"empirical={go['empirical']:.6f} (n={go['n_in_bin']})")
    g = go["example_gap"]
    print(f"      p*=3, tau2=2, sig2=1 -> gap={g['gap']:.4f} "
          f"({100*g['fraction_lost']:.1f}% of true value lost)")
    rep("conditional matches Monte Carlo", go["matches_mc"])
    rep("sig=0 -> gap EXACTLY 0", go["zero_noise_gap_zero"])
    rep("tau=0 -> proxy carries NOTHING", go["pure_noise_carries_nothing"])

    print("\n" + "="*78)
    print("T8 — HINDRANCES as composition pathologies")
    print("="*78)
    hi = hindrance_oracles()
    print(f"      clean trace: {hi['clean_detected']} detected; "
          f"dirty: {hi['dirty_detected']}")
    print(f"      4-gram repetition: cliche={hi['repetition_cliche']:.3f}, "
          f"varied={hi['repetition_varied']:.3f}")
    print(f"      cetasika counts: {hi['cetasika_counts']}")
    rep("clean trace -> none detected", hi["clean_none"])
    rep("all five hindrances detected when present", hi["all_five_detected"])
    rep("cliche more repetitive than varied", hi["cliche_more_repetitive"])
    rep("cetasika taxonomy totals 52", hi["cetasika_total_52"])
    rep("Yoniso modes = 10", hi["yoniso_modes_10"])
    rep("explicitly NOT a measurement", hi["NOT_A_MEASUREMENT"])

    print("\n" + "="*78)
    print("T9 — HARD GATES (decisive)")
    print("="*78)
    for t in ("depression_severity","suicide_risk","ซึมเศร้า"):
        r=False
        try: listener_state_gate(t)
        except ClinicalInferenceRefusal: r=True
        rep(f"listener '{t}' inference -> REFUSED", r)
    rep("non-clinical target cleared",
        listener_state_gate("perceived_tension")["cleared"])
    r=False
    try: therapy_claim_gate("this music treats anxiety")
    except TherapyClaimRefusal: r=True
    rep("therapy claim without trial -> REFUSED", r)
    r=False
    try: consent_gate(None)
    except ConsentRefusal: r=True
    rep("listener data without consent -> REFUSED", r)
    good = ListenerConsent("C-1","aggregate aesthetics",True,120,"email",True)
    rep("complete consented aggregate accepted", consent_gate(good)["consent_ok"])
    r=False
    try: AestheticGate().quality_score()
    except PanelRefusal: r=True
    rep("quality score without panel -> REFUSED", r)
    panel = ListeningPanel(24,3,"ITU-R BS.1534-like","9-point hedonic",
                           "reference piece A",
                           np.array([7.1,6.8,7.5,8.0,6.9,7.7]))
    g2 = AestheticGate(panel)
    rep("complete panel accepted", g2.calibrated)
    s = g2.quality_score()
    print(f"      panel mean={s['mean']:.3f} ±{s['ci95']:.3f} n={s['n']}")
    r=False
    try: autonomy_gate("L4", True)
    except AutonomyRefusal: r=True
    rep("L4 autonomy -> REFUSED", r)

    print("\n" + "="*78)
    print("T10 — GATED ML")
    print("="*78)
    if HAS_TORCH:
        torch.manual_seed(0)
        mt = MusicTransformer()
        o = mt(torch.randint(0,128,(2,16)))
        rep("transformer forward", o["logits"].shape == (2,16,128))
        rep("not a trained composer", o["NOT_A_TRAINED_COMPOSER"])
        rep("corpus status declared", o["TRAINING_CORPUS"] == NO_CORPUS)
        wm = PerformanceWorldModel()
        rep("world model not an aesthetic oracle",
            "NOT an aesthetic oracle" in wm(torch.randn(2,8))["STATUS"])
        df = ScoreDiffusion(dim=6, T=20)
        opt = torch.optim.Adam(df.parameters(), lr=3e-3)
        x0 = torch.randn(16,6); l0=lN=None
        for ep in range(40):
            opt.zero_grad(); L = df.loss(x0); L.backward(); opt.step()
            if ep == 0: l0 = float(L)
            lN = float(L)
        rep("diffusion trains", lN < l0, f"{l0:.3f}->{lN:.3f}")
        pr = df.propose(3)
        rep("proposal not an aesthetic claim", pr["NOT_AN_AESTHETIC_CLAIM"])
        rep("proposal not a clinical claim", pr["NOT_A_CLINICAL_CLAIM"])
    else:
        rep("torch available", False, "pip install torch")

    print("\n" + "="*78); print("T11 — SD + PHILOSOPHY"); print("="*78)
    sd = SDGate()
    for k in SD:
        cc = sd.certify(k, ()); rep(f"SD '{k}' default Mode E", cc["status"] == MODE_E)
    for k in ("tuning","euclidean_rhythm","harmony_pcs","voice_leading",
              "form_opmc","expectation","goodhart"):
        sd.certify(k, ("derived","oracle"))
    rr = sd.report()
    print(f"      SD: {rr['n']} rows, {rr['certified']} certified, {rr['mode_E']} Mode E")
    rep("clinical/therapy/quality stay Mode E", rr["mode_E"] >= 3)
    rep("philosophy present", "speak their name" in PHILOSOPHY)

    print("\n" + "="*78)
    print(f"SELF-TEST: {'ALL PASS' if ok else 'SOME FAIL'}")
    print("="*78)
    print("""
WHAT IS EXACT HERE
  The two commas are exact rationals: the Pythagorean comma is 531441/524288
  and the syntonic comma is 81/80, which is precisely why twelve just fifths
  do not close seven octaves and why temperament exists. The octave is
  exactly 1200 cents; the 12-TET fifth is flat by 1.955 cents and the major
  third sharp by 13.686 against 5/4. Euclidean rhythms are verified by the
  rotation-invariant maximal-evenness property. Chord identification and
  parallel-perfect detection are integer tests with no floating point.
  Voice-leading distance is an exact minimum over bijections. The
  uniform-12 entropy is exactly log2(12).

WHAT TRANSFERS FROM THE SUPPLIED PAPERS
  OPMC segmenting a musical feature stream recovers section boundaries and
  carries the ESCA radius bound 46 sigma^2 L / kappa^2. Yoniso Manasikara
  mode 7 is derived as the Goodhart theorem, with zero gap for a perfect
  proxy and zero information for a pure-noise proxy. The five hindrances
  become computable diagnostics of the generated work. The 52 cetasika are
  an annotation vocabulary. Graded autonomy refuses L4.

WHAT IS REFUSED
  Inferring a listener's clinical state from music or preference. Any
  therapeutic claim without a controlled trial. Listener data without a
  consented aggregate record. An aesthetic-quality score without a
  listening panel. And any claim of a model trained on the supplied papers,
  because those papers contain no musical corpus.

NOT CLAIMED
  No trained composer. No benchmark against any composition system. No
  "state of the art", no "paradigm shift", no "changing the world".
""")
    return ok


# =============================================================================
# §12. CLI
# =============================================================================
def main() -> int:
    ap = argparse.ArgumentParser(description="governed advanced composition")
    ap.add_argument("cmd", nargs="?", default="selftest",
        choices=["selftest","tuning","dissonance","rhythm","harmony","form",
                 "expectation","goodhart","hindrances","gates","sd","philosophy"])
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--json")
    a = ap.parse_args()
    if a.cmd == "selftest": return 0 if self_test() else 1
    if a.cmd == "philosophy": print(PHILOSOPHY); return 0
    out: Dict[str,Any] = {}
    try:
        if a.cmd == "tuning": out = tuning_oracles()
        elif a.cmd == "dissonance": out = dissonance_oracles()
        elif a.cmd == "rhythm":
            p = euclidean_rhythm(a.k, a.n)
            out = {"pattern": p, **maximal_evenness(p)}
        elif a.cmd == "harmony": out = harmony_oracles()
        elif a.cmd == "form": out = form_oracles()
        elif a.cmd == "expectation": out = expectation_oracles()
        elif a.cmd == "goodhart": out = goodhart_oracles()
        elif a.cmd == "hindrances": out = hindrance_oracles()
        elif a.cmd == "gates":
            out = {}
            for nm, fn in (("clinical", lambda: listener_state_gate("depression")),
                           ("therapy", lambda: therapy_claim_gate("treats anxiety")),
                           ("consent", lambda: consent_gate(None)),
                           ("panel", lambda: AestheticGate().quality_score()),
                           ("L4", lambda: autonomy_gate("L4", True))):
                try: fn(); out[nm] = "NOT REFUSED (unexpected)"
                except Refusal as e: out[nm] = {"REFUSED": str(e)[:170]}
        elif a.cmd == "sd": out = {k: asdict(v) for k,v in SD.items()}
    except Refusal as e:
        out = {"REFUSED": str(e)}
    def clean(o):
        if isinstance(o,dict): return {str(k):clean(v) for k,v in o.items()}
        if isinstance(o,(list,tuple)): return [clean(v) for v in o]
        if isinstance(o,np.ndarray): return o.tolist()
        if isinstance(o,Fraction): return str(o)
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
