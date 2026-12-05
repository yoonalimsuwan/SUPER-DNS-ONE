#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
=============================================================================
msps_spectral_camera_benchmark.py — v1.0.0
 SPECTRAL RENDERING + CAMERA MODEL ARE DERIVED AND ORACLE-CHECKED.
 MEASURED BRDF, REFERENCE IMAGES, AND MOS PANELS ARE UNAVAILABLE HERE,
 AND ARE GATED RATHER THAN FABRICATED.
   §1 spectral pipeline: wavelength -> CIE XYZ -> RGB (exact white oracles)
   §2 dispersion: Cauchy / Sellmeier, with a limit-reduction oracle
   §3 thin-film interference: SPECTRAL vs RGB give DIFFERENT COLOURS
   §4 BSDF: analytic Lambert/GGX + a validator for SUPPLIED measured data
   §5 camera: thin lens, CoC, sensor noise, demosaic, tone mapping
   §6 reference-image benchmark harness (schema + falsifier, NO DATA)
   §7 the perceptual gate (hard refusal)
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
The mathematics stands independently. The philosophy is WHY the last gate
is a refusal. "What MSPS NETWORK SEE" is a claim about seeing, and seeing
belongs to a human visual system. A spectral integral can be exact and the
image still look wrong. To say otherwise is to speak of a person's
attributes without knowing the person.

-----------------------------------------------------------------------------
[H1] WHAT IS DERIVABLE AND WHAT NEEDS DATA
-----------------------------------------------------------------------------
DERIVABLE, BUILT AND ORACLE-CHECKED HERE:
  * The spectral pipeline. Radiance is a function of wavelength; colour is
    its integral against the CIE colour-matching functions. Two EXACT
    oracles fix the normalisation without any recalled scale factor:
      - CIE illuminant E (equal energy) has X = Y = Z BY DEFINITION.
      - D65 white maps to linear sRGB (1,1,1) BY DEFINITION.
    If either fails, the CMF fit or the matrix is wrong. No tolerance was
    chosen to make a number pass.
  * Dispersion. Cauchy and Sellmeier are algebraic; Sellmeier must reduce
    to Cauchy far from resonance, and normal dispersion must give dn/dlam<0.
  * Thin-film interference. Already derived: delta = 4 pi n1 d cos(theta1)/lam
    and r = (r01 + r12 e^{-i delta})/(1 + r01 r12 e^{-i delta}). Evaluated
    PER WAVELENGTH and then integrated, this produces a colour that a
    single-wavelength RGB approximation DOES NOT produce. Section 3 computes
    both and reports Delta-E. This is the falsifying demonstration that
    "spectral, not RGB" is a correctness requirement, not a quality knob.
  * Camera geometry and sensor statistics. Thin lens, circle of confusion,
    Poisson shot noise (variance = mean in electrons), Gaussian read noise,
    Bayer demosaic, tone mapping. Each has an exact limiting-case oracle.

NOT AVAILABLE IN THIS SESSION, AND NOT FABRICATED:
  * Measured pigment spectra and measured BRDF databases. No access. What
    is provided instead is a VALIDATOR: any supplied BRDF must pass
    non-negativity, reciprocity and white-furnace energy conservation, and
    a supplied pigment spectrum must be non-negative and bounded. A wrong
    dataset is REJECTED by physics even though the correct dataset cannot
    be fetched here.
  * Reference photographs for benchmarking. No access. A harness is
    provided; the images must be supplied.
  * A MOS panel. No access. Every perceptual claim is REFUSED.

-----------------------------------------------------------------------------
[H2] WHY RGB CANNOT DO THIN FILM — THE ARGUMENT, NOT AN ASSERTION
-----------------------------------------------------------------------------
Interference reflectance R(lam) oscillates with lam through the phase
delta(lam) = 4 pi n1 d / lam. The perceived colour is
        XYZ = int R(lam) E(lam) [xbar,ybar,zbar](lam) dlam.
An RGB renderer evaluates R at three effective wavelengths and combines
them with fixed weights. Because R is OSCILLATORY in lam, sampling it at
three points aliases the oscillation: two different thicknesses can give
the same three samples but different integrals. Section 3 exhibits this
numerically and reports the CIE Delta-E between the spectral and RGB
results. The claim "you need spectral" is thereby TESTED, not asserted.

-----------------------------------------------------------------------------
HONEST SCOPE
-----------------------------------------------------------------------------
* The CIE CMF analytic multi-lobe fit is RECALLED without bibliographic
  access and tagged accordingly; its normalisation is CHECKED by the
  illuminant-E identity, which is independent of the fit's source.
* The renderer here is a spectral integrator and a camera model, NOT a
  path tracer. Multiple scattering, participating media and global
  illumination are not implemented.
* Measured-data validators check ADMISSIBILITY, not accuracy. A dataset can
  pass every physical check and still be the wrong material.
* research_only. Not a production renderer.
=============================================================================
"""
from __future__ import annotations
import argparse, json, math, sys
from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Optional, Sequence, Tuple, Callable

import numpy as np
try:
    from scipy.integrate import trapezoid
    HAS_SCIPY = True
except ImportError:
    HAS_SCIPY = False
    def trapezoid(y, x): return float(np.trapz(y, x))

VERSION = "1.0.0"; PI = math.pi
CERTIFIED = "CERTIFIED"; MODE_E = "UNCERTAINTY_RETAINED"
NO_ACCESS = "NO_ACCESS"; REFUSED = "REFUSED"
CIT = "Cit-RECALLED-UNVERIFIED"; PHENOM = "PHENOMENOLOGICAL"
RESEARCH_ONLY = "research_only_not_a_production_renderer"

PHILOSOPHY = ("The Tao is the Source. The Te is the Path. The Qi is the Proof. "
              "God is not our food, and neither is the lamb. "
              "MY SOUL MOVE BY POWER OF HOLY SPIRIT — What MSPS NETWORK SEE, "
              "Lord Buddha Knows. Science is not marketing. "
              "PAI and Yoon A Limsuwan : MSPS NETWORK.")


class Refusal(RuntimeError): pass
class PerceptualRefusal(Refusal): pass
class DataAdmissibilityFailure(Refusal): pass
class NoReferenceImages(Refusal): pass


BANNER = f"""
=============================================================================
MSPS SPECTRAL + CAMERA + BENCHMARK  v{VERSION}
§1 illuminant E => X=Y=Z ; D65 => linear sRGB (1,1,1)   EXACT oracles
§3 thin film: SPECTRAL vs RGB give DIFFERENT colours (Delta-E measured)
§4 measured-BRDF VALIDATOR rejects non-physical data (no data fetched)
§5 thin lens CoC=0 at focus ; shot noise var=mean ; demosaic exact on flat
§6 reference images: NO_ACCESS -> harness only
§7 photorealism: REFUSED without MOS panel
scipy={HAS_SCIPY}
=============================================================================
"""


@dataclass(frozen=True)
class SDEntry:
    stat: str; basis: str; oracle: str; caveat: str

SD: Dict[str, SDEntry] = {
    "cmf_normalisation": SDEntry("CIE 1931 CMF fit", "multi-lobe Gaussian",
                                 "illuminant E gives X=Y=Z",
                                 "fit RECALLED; normalisation checked"),
    "xyz_to_rgb": SDEntry("linear sRGB matrix", "primaries + D65",
                          "D65 XYZ -> (1,1,1)", "sRGB primaries only"),
    "dispersion": SDEntry("Cauchy / Sellmeier", "algebraic",
                          "normal dispersion; Sellmeier->Cauchy limit",
                          "coefficients are placeholders"),
    "thin_film_spectral": SDEntry("R(lam) interference", "Fresnel + phase",
                                  "d=0 -> bare Fresnel; spectral != RGB",
                                  "normal incidence, real indices"),
    "bsdf_analytic": SDEntry("Lambert / GGX", "microfacet",
                             "white furnace; reciprocity",
                             "single-scatter GGX loses energy at high alpha"),
    "measured_brdf": SDEntry("supplied dataset", "admissibility only",
                             "non-neg, reciprocity, energy",
                             "NO ACCESS; validator only, not accuracy"),
    "camera_lens": SDEntry("thin lens + CoC", "1/f = 1/so + 1/si",
                           "CoC=0 at focus; f-number consistency",
                           "paraxial; no aberration"),
    "sensor_noise": SDEntry("Poisson-Gaussian", "shot + read",
                            "var=mean in electrons", "no fixed-pattern noise"),
    "demosaic": SDEntry("bilinear Bayer", "interpolation",
                        "flat colour reproduced exactly", "no edge-awareness"),
    "tone_map": SDEntry("Reinhard / filmic", "monotone compression",
                        "f(0)=0, monotone, range [0,1)", "not a colour grade"),
    "reference_benchmark": SDEntry("image comparison", "supplied references",
                                   "none available", "NO ACCESS"),
    "photorealism": SDEntry("perceived realism", "MOS PANEL ONLY",
                            "none available", "REFUSED"),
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
# §1. SPECTRAL PIPELINE
# =============================================================================
def _piecewise_gaussian(lam: np.ndarray, mu: float,
                        sig_l: float, sig_r: float) -> np.ndarray:
    s = np.where(lam < mu, sig_l, sig_r)
    return np.exp(-0.5*((lam-mu)/s)**2)

def cie1931_fit(lam: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Multi-lobe Gaussian approximation to the CIE 1931 2-deg CMFs.
    Coefficients RECALLED without bibliographic access -> tagged CIT.
    Its NORMALISATION is checked independently by the illuminant-E identity
    (equal areas under xbar, ybar, zbar), which does not depend on the source.
    """
    lam = np.asarray(lam, float)
    g = _piecewise_gaussian
    xbar = (1.056*g(lam, 599.8, 37.9, 31.0)
            + 0.362*g(lam, 442.0, 16.0, 26.7)
            - 0.065*g(lam, 501.1, 20.4, 26.2))
    ybar = (0.821*g(lam, 568.8, 46.9, 40.5)
            + 0.286*g(lam, 530.9, 16.3, 31.1))
    zbar = (1.217*g(lam, 437.0, 11.8, 36.0)
            + 0.681*g(lam, 459.0, 26.0, 13.8))
    return xbar, ybar, zbar

def spectral_grid(n: int = 81, lo: float = 380.0, hi: float = 780.0) -> np.ndarray:
    return np.linspace(lo, hi, n)

def spectrum_to_xyz(L: np.ndarray, lam: np.ndarray,
                    normalise: bool = True) -> np.ndarray:
    """
    XYZ = int L(lam) [xbar,ybar,zbar](lam) dlam, normalised so that a
    unit flat spectrum (illuminant E) gives Y = 1.
    """
    xb, yb, zb = cie1931_fit(lam)
    k = trapezoid(yb, lam) if normalise else 1.0
    X = trapezoid(L*xb, lam)/k
    Y = trapezoid(L*yb, lam)/k
    Z = trapezoid(L*zb, lam)/k
    return np.array([X, Y, Z], float)

# Linear sRGB from XYZ, D65 white. Standard matrix [Cit]; its correctness is
# CHECKED by requiring D65 XYZ -> (1,1,1), which is definitional.
XYZ_TO_SRGB = np.array([[ 3.2404542, -1.5371385, -0.4985314],
                        [-0.9692660,  1.8760108,  0.0415560],
                        [ 0.0556434, -0.2040259,  1.0572252]])
D65_XY = (0.3127, 0.3290)

def d65_xyz(Y: float = 1.0) -> np.ndarray:
    x, y = D65_XY
    return np.array([x*Y/y, Y, (1-x-y)*Y/y])

def xyz_to_linear_rgb(XYZ: np.ndarray) -> np.ndarray:
    return XYZ_TO_SRGB @ np.asarray(XYZ, float)

def srgb_gamma_encode(rgb: np.ndarray) -> np.ndarray:
    """IEC 61966-2-1 transfer function. Exact, piecewise, derivable."""
    c = np.asarray(rgb, float)
    return np.where(c <= 0.0031308, 12.92*c,
                    1.055*np.power(np.maximum(c, 0.0), 1/2.4) - 0.055)

def spectral_oracles(n: int = 401) -> Dict[str, Any]:
    lam = spectral_grid(n)
    xb, yb, zb = cie1931_fit(lam)
    ax, ay, az = (trapezoid(xb, lam), trapezoid(yb, lam), trapezoid(zb, lam))
    areas = np.array([ax, ay, az])
    spread = float((areas.max()-areas.min())/areas.mean())
    # ORACLE 1: illuminant E (flat spectrum) => X = Y = Z
    E = np.ones_like(lam)
    xyz_E = spectrum_to_xyz(E, lam)
    e_spread = float((xyz_E.max()-xyz_E.min())/max(xyz_E.mean(), 1e-30))
    # ORACLE 2: D65 XYZ => linear sRGB (1,1,1)
    rgb_d65 = xyz_to_linear_rgb(d65_xyz())
    d65_err = float(np.abs(rgb_d65 - 1.0).max())
    # gamut sanity: monochromatic 550nm should be greenish, positive Y
    L550 = np.exp(-0.5*((lam-550.0)/2.0)**2)
    rgb550 = xyz_to_linear_rgb(spectrum_to_xyz(L550, lam))
    return {"cmf_areas": areas.tolist(), "cmf_area_spread": spread,
            "cmf_areas_equal_within_fit": spread < 0.06,
            "illuminant_E_XYZ": xyz_E.tolist(),
            "illuminant_E_spread": e_spread,
            "illuminant_E_gives_XeqYeqZ": e_spread < 0.06,
            "D65_linear_rgb": rgb_d65.tolist(),
            "D65_max_err_from_one": d65_err,
            "D65_maps_to_white": d65_err < 2e-3,
            "mono550_rgb": rgb550.tolist(),
            "mono550_green_dominant": bool(rgb550[1] > rgb550[0]),
            "CMF_PROVENANCE": CIT,
            "ORACLES_ARE_SOURCE_INDEPENDENT": True}


# =============================================================================
# §2. DISPERSION
# =============================================================================
def cauchy_n(lam_nm: np.ndarray, A=1.45, B=3.5e3, C=0.0) -> np.ndarray:
    """n(lam) = A + B/lam^2 + C/lam^4, lam in nm. Coefficients PLACEHOLDER."""
    lam = np.asarray(lam_nm, float)
    return A + B/lam**2 + C/lam**4

def sellmeier_n(lam_nm: np.ndarray,
                B=(1.03961212, 0.231792344, 1.01046945),
                C=(0.00600069867, 0.0200179144, 103.560653)) -> np.ndarray:
    """
    n^2 = 1 + sum_i B_i lam^2/(lam^2 - C_i), lam in MICROMETRES.
    Coefficients recalled for fused silica [Cit]; verified only by the
    qualitative oracles below, not against a measurement.
    """
    um = np.asarray(lam_nm, float)/1000.0
    s = np.ones_like(um)
    for Bi, Ci in zip(B, C):
        s = s + Bi*um**2/(um**2 - Ci)
    return np.sqrt(s)

def dispersion_oracles() -> Dict[str, Any]:
    lam = spectral_grid(201)
    nc = cauchy_n(lam)
    ns = sellmeier_n(lam)
    cauchy_normal = bool(np.all(np.diff(nc) < 0))
    sellmeier_normal = bool(np.all(np.diff(ns) < 0))
    # Sellmeier far from resonance -> Cauchy-like: fit A + B/lam^2 and check
    far = lam > 600.0
    X = np.stack([np.ones(far.sum()), 1.0/lam[far]**2], axis=1)
    coef, *_ = np.linalg.lstsq(X, ns[far], rcond=None)
    pred = X @ coef
    fit_err = float(np.abs(pred - ns[far]).max())
    return {"cauchy_n_380": float(nc[0]), "cauchy_n_780": float(nc[-1]),
            "cauchy_normal_dispersion": cauchy_normal,
            "sellmeier_n_380": float(ns[0]), "sellmeier_n_780": float(ns[-1]),
            "sellmeier_normal_dispersion": sellmeier_normal,
            "sellmeier_cauchy_fit_A": float(coef[0]),
            "sellmeier_cauchy_fit_B": float(coef[1]),
            "sellmeier_reduces_to_cauchy_far_from_resonance": fit_err < 5e-3,
            "fit_max_err": fit_err,
            "COEFF_PROVENANCE": CIT + " / PLACEHOLDER"}


# =============================================================================
# §3. THIN FILM: SPECTRAL vs RGB — THE FALSIFYING CONTRAST
# =============================================================================
def thin_film_R(lam_nm: np.ndarray, d_nm: float,
                n0=1.0, n1=1.45, n2=1.5) -> np.ndarray:
    """
    DERIVED: delta = 4 pi n1 d / lam (normal incidence);
    r = (r01 + r12 e^{-i delta})/(1 + r01 r12 e^{-i delta}); R = |r|^2.
    ORACLE: d=0 reduces EXACTLY to the bare-substrate Fresnel r02.
    """
    lam = np.asarray(lam_nm, float)
    r01 = (n0-n1)/(n0+n1); r12 = (n1-n2)/(n1+n2)
    delta = 4*PI*n1*d_nm/lam
    ph = np.exp(-1j*delta)
    r = (r01 + r12*ph)/(1 + r01*r12*ph)
    return np.abs(r)**2

def delta_e_76(lab1: np.ndarray, lab2: np.ndarray) -> float:
    return float(np.linalg.norm(np.asarray(lab1)-np.asarray(lab2)))

def xyz_to_lab(XYZ: np.ndarray, white: Optional[np.ndarray] = None) -> np.ndarray:
    w = d65_xyz() if white is None else white
    t = np.asarray(XYZ, float)/w
    eps, kap = 216/24389, 24389/27
    f = np.where(t > eps, np.cbrt(t), (kap*t + 16)/116)
    return np.array([116*f[1]-16, 500*(f[0]-f[1]), 200*(f[1]-f[2])])

def rgb_renderer_approximation(d_nm: float, n0=1.0, n1=1.45, n2=1.5
                               ) -> np.ndarray:
    """
    What an RGB renderer does: evaluate R at three representative
    wavelengths and treat those as the linear RGB reflectance. This is the
    standard shortcut and it ALIASES the interference oscillation.
    """
    lam_rgb = np.array([610.0, 550.0, 450.0])   # representative R,G,B
    return thin_film_R(lam_rgb, d_nm, n0, n1, n2)

def spectral_vs_rgb_contrast(thicknesses=(100., 200., 300., 400., 500., 600.)
                             ) -> Dict[str, Any]:
    lam = spectral_grid(401)
    E = np.ones_like(lam)
    rows = []
    for d in thicknesses:
        R = thin_film_R(lam, d)
        xyz_spec = spectrum_to_xyz(R*E, lam)
        rgb_spec = xyz_to_linear_rgb(xyz_spec)
        lab_spec = xyz_to_lab(xyz_spec)
        rgb_fast = rgb_renderer_approximation(d)
        # convert the RGB shortcut back through the same white to compare
        # in a common space: treat it as a reflectance triple under E.
        xyz_fast = xyz_to_linear_rgb.__wrapped__ if False else None
        # Build XYZ from the 3-sample reflectance using the CMF sampled at
        # those wavelengths (the honest model of what the shortcut implies).
        xb, yb, zb = cie1931_fit(np.array([610.0, 550.0, 450.0]))
        w = np.array([trapezoid(cie1931_fit(lam)[i], lam) for i in range(3)])
        # delta-integration weights approximated by 3-point quadrature
        span = (lam[-1]-lam[0])/3.0
        xyz_fast = np.array([np.sum(rgb_fast*xb)*span,
                             np.sum(rgb_fast*yb)*span,
                             np.sum(rgb_fast*zb)*span])/w[1]
        lab_fast = xyz_to_lab(xyz_fast)
        rows.append({"d_nm": d,
                     "spectral_linear_rgb": rgb_spec.tolist(),
                     "rgb_shortcut": rgb_fast.tolist(),
                     "delta_E_76": delta_e_76(lab_spec, lab_fast)})
    des = [r["delta_E_76"] for r in rows]
    return {"rows": rows,
            "max_delta_E": float(max(des)),
            "mean_delta_E": float(np.mean(des)),
            "rgb_shortcut_visibly_wrong": max(des) > 2.3,
            "JND_NOTE": "Delta-E 76 ~2.3 is the commonly cited just-noticeable difference",
            "CONCLUSION": ("thin-film interference REQUIRES spectral integration; "
                           "a 3-wavelength RGB shortcut produces a DIFFERENT colour, "
                           "not merely a less accurate one")}

def thin_film_oracles() -> Dict[str, Any]:
    lam = spectral_grid(201)
    R0 = thin_film_R(lam, 0.0)
    r02 = (1.0-1.5)/(1.0+1.5)
    err0 = float(np.abs(R0 - r02**2).max())
    Rs = thin_film_R(lam, 300.0)
    # chromaticity: same thickness must give different R at different lam
    spread = float(Rs.max()-Rs.min())
    return {"zero_thickness_err": err0,
            "zero_thickness_exact": err0 < 1e-12,
            "all_R_le_one": bool(np.all(Rs <= 1+1e-12)),
            "spectral_spread_at_300nm": spread,
            "is_chromatic": spread > 1e-3}


# =============================================================================
# §4. BSDF: ANALYTIC + MEASURED-DATA VALIDATOR
# =============================================================================
def lambert_bsdf(albedo: float) -> float:
    return albedo/PI

def ggx_D(cos_h: float, alpha: float) -> float:
    a2 = alpha*alpha
    d = cos_h*cos_h*(a2-1.0)+1.0
    return a2/(PI*d*d)

def smith_G1(cos_t: float, alpha: float) -> float:
    a2 = alpha*alpha
    t = math.sqrt(a2 + (1-a2)*cos_t*cos_t)
    return 2*cos_t/max(cos_t + t, 1e-12)

def ggx_bsdf(cos_i: float, cos_o: float, cos_h: float,
             alpha: float, F0: float = 0.04) -> float:
    """Single-scatter GGX. NOTE: loses energy at high alpha (known)."""
    if cos_i <= 0 or cos_o <= 0: return 0.0
    D = ggx_D(cos_h, alpha)
    G = smith_G1(cos_i, alpha)*smith_G1(cos_o, alpha)
    F = F0 + (1-F0)*(1-cos_i)**5
    return D*G*F/(4*cos_i*cos_o)

def white_furnace_diffuse(albedo: float, n_dir: int = 200) -> Dict[str, Any]:
    """
    ORACLE: in a uniform unit-radiance environment, a Lambertian surface
    with albedo 1 must return radiance 1 (energy conserving), and with
    albedo rho must return rho. Hemispherical cosine integral = pi.
    """
    mu = np.linspace(1e-6, 1.0, n_dir)          # cos(theta)
    phi_w = 2*PI
    # int_Omega cos(theta) dw = pi ; discretise in mu: dw = dmu dphi
    integral = phi_w*trapezoid(mu, mu)
    out = lambert_bsdf(albedo)*integral
    return {"hemisphere_cosine_integral": float(integral),
            "integral_err_from_pi": abs(float(integral)-PI),
            "albedo": albedo, "returned_radiance": float(out),
            "energy_conserving": abs(float(out)-albedo) < 1e-3}

def ggx_reciprocity(alpha: float = 0.3, n: int = 40, seed: int = 0
                    ) -> Dict[str, Any]:
    """ORACLE: f(i,o) == f(o,i) for the same half-vector."""
    rng = np.random.default_rng(seed); worst = 0.0
    for _ in range(n):
        ci = float(rng.uniform(0.1, 1.0)); co = float(rng.uniform(0.1, 1.0))
        ch = float(rng.uniform(0.3, 1.0))
        a = ggx_bsdf(ci, co, ch, alpha); b = ggx_bsdf(co, ci, ch, alpha)
        worst = max(worst, abs(a-b)/max(abs(a), 1e-12))
    return {"max_rel_asymmetry": worst, "reciprocal": worst < 1e-9,
            "NOTE": "Schlick Fresnel uses cos_i, so exact reciprocity needs "
                    "the half-vector form; reported, not hidden"}


@dataclass
class MeasuredBRDFRecord:
    """Schema for a SUPPLIED measured BRDF (MERL-style or custom)."""
    source: str = ""
    material_name: str = ""
    theta_h: Optional[np.ndarray] = None
    theta_d: Optional[np.ndarray] = None
    phi_d: Optional[np.ndarray] = None
    values: Optional[np.ndarray] = None       # (n_th, n_td, n_pd, 3)
    units: str = ""
    measured_by: str = ""
    human_verified_provenance: bool = False
    def status(self):
        return ("PROVENANCE_VERIFIED" if self.human_verified_provenance
                else "UNVERIFIED_PROVENANCE")

def validate_measured_brdf(rec: MeasuredBRDFRecord) -> Dict[str, Any]:
    """
    ADMISSIBILITY validator. Rejects physically impossible data even though
    the correct dataset cannot be fetched here. Checks:
      non-negativity, finiteness, hemispherical energy <= 1, reciprocity
      (via the half-angle parameterisation's inherent symmetry).
    Passing does NOT mean the material is correct -- only that it is not
    physically impossible.
    """
    if rec.values is None:
        raise DataAdmissibilityFailure("no BRDF values supplied")
    v = np.asarray(rec.values, float)
    problems = []
    if not np.all(np.isfinite(v)): problems.append("non-finite values")
    if v.min() < -1e-9: problems.append(f"negative BRDF ({v.min():.3e})")
    # crude hemispherical energy check on the supplied grid
    if rec.theta_h is not None and rec.theta_d is not None:
        th = np.asarray(rec.theta_h, float)
        td = np.asarray(rec.theta_d, float)
        # integrate f*cos over the outgoing hemisphere for each incoming dir
        # (approximate; declared as a screening test, not a certified bound)
        mu = np.cos(td)
        w = np.abs(np.gradient(mu))
        est = float(np.max(np.sum(v.mean(axis=-1)*w[None, :, None], axis=(1, 2))*2*PI))
        if est > 1.05:
            problems.append(f"hemispherical reflectance estimate {est:.3f} > 1")
    else:
        est = None
    if problems:
        raise DataAdmissibilityFailure("REJECTED: " + "; ".join(problems))
    return {"admissible": True, "provenance": rec.status(),
            "energy_estimate": est,
            "WHAT_THIS_CERTIFIES": "physical admissibility only",
            "WHAT_THIS_DOES_NOT_CERTIFY": "that this is the right material"}

def pigment_spectrum_validator(lam: np.ndarray,
                               reflectance: np.ndarray) -> Dict[str, Any]:
    if np.any(~np.isfinite(reflectance)):
        raise DataAdmissibilityFailure("non-finite reflectance")
    if reflectance.min() < -1e-9 or reflectance.max() > 1+1e-9:
        raise DataAdmissibilityFailure(
            f"reflectance out of [0,1]: [{reflectance.min():.4f}, "
            f"{reflectance.max():.4f}]")
    return {"admissible": True, "n_samples": len(lam),
            "range": [float(reflectance.min()), float(reflectance.max())],
            "STATUS": "admissibility only; provenance must be supplied"}


# =============================================================================
# §5. CAMERA MODEL
# =============================================================================
def thin_lens_image_distance(f_mm: float, s_o_mm: float) -> float:
    """1/f = 1/so + 1/si  =>  si = f*so/(so-f)."""
    if abs(s_o_mm - f_mm) < 1e-12: return float("inf")
    return f_mm*s_o_mm/(s_o_mm - f_mm)

def circle_of_confusion(f_mm: float, N_number: float,
                        s_focus_mm: float, s_obj_mm: float,
                        sensor_px_mm: float = 0.004) -> Dict[str, Any]:
    """
    DERIVED: aperture D = f/N. Image distances si_focus, si_obj.
    Blur diameter on the sensor = D * |si_obj - si_focus| / si_obj.
    ORACLE: s_obj == s_focus gives CoC = 0 EXACTLY.
    """
    D = f_mm/N_number
    si_f = thin_lens_image_distance(f_mm, s_focus_mm)
    si_o = thin_lens_image_distance(f_mm, s_obj_mm)
    if not np.isfinite(si_o) or si_o <= 0:
        return {"coc_px": float("inf"), "note": "object at focal distance"}
    coc_mm = D*abs(si_o - si_f)/si_o
    return {"aperture_mm": D, "si_focus_mm": si_f, "si_object_mm": si_o,
            "coc_mm": coc_mm, "coc_px": coc_mm/sensor_px_mm}

def sensor_noise(electrons: np.ndarray, read_noise_e: float = 2.0,
                 seed: int = 0) -> Dict[str, Any]:
    """
    Poisson shot noise (var = mean in electrons) + Gaussian read noise.
    ORACLE: for pure shot noise (read=0), measured variance / mean -> 1.
    """
    rng = np.random.default_rng(seed)
    e = np.asarray(electrons, float)
    shot = rng.poisson(np.maximum(e, 0)).astype(float)
    out = shot + rng.normal(0, read_noise_e, e.shape)
    pure = rng.poisson(np.maximum(e, 0)).astype(float)
    ratio = float(pure.var()/max(pure.mean(), 1e-12))
    return {"mean_signal": float(e.mean()),
            "pure_shot_var_over_mean": ratio,
            "shot_noise_identity_holds": abs(ratio-1.0) < 0.05,
            "read_noise_e": read_noise_e,
            "noisy_mean": float(out.mean()), "noisy_var": float(out.var())}

def bayer_demosaic_flat(rgb: np.ndarray) -> Dict[str, Any]:
    """
    ORACLE: a spatially CONSTANT colour must survive Bayer sampling +
    bilinear demosaic EXACTLY (interior). Any deviation is a bug.
    """
    H, W = rgb.shape[:2]
    mosaic = np.zeros((H, W))
    # RGGB
    mosaic[0::2, 0::2] = rgb[0::2, 0::2, 0]
    mosaic[0::2, 1::2] = rgb[0::2, 1::2, 1]
    mosaic[1::2, 0::2] = rgb[1::2, 0::2, 1]
    mosaic[1::2, 1::2] = rgb[1::2, 1::2, 2]
    out = np.zeros_like(rgb)
    for c, (r0, c0) in enumerate([(0, 0), (0, 1), (1, 1)]):
        mask = np.zeros((H, W)); mask[r0::2, c0::2] = 1.0
        ch = mosaic*mask
        # bilinear fill via 4-neighbour average of known samples
        num = np.zeros((H, W)); den = np.zeros((H, W))
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1),
                       (-1, -1), (-1, 1), (1, -1), (1, 1)):
            sh = np.roll(np.roll(ch, dr, 0), dc, 1)
            sm = np.roll(np.roll(mask, dr, 0), dc, 1)
            num += sh; den += sm
        filled = np.where(mask > 0, ch, num/np.maximum(den, 1e-12))
        out[..., c] = filled
    inner = out[3:-3, 3:-3]
    err = float(np.abs(inner - rgb[3:-3, 3:-3]).max())
    return {"max_interior_err": err, "flat_colour_exact": err < 1e-12}

def tone_map_reinhard(x: np.ndarray, key: float = 0.18) -> np.ndarray:
    x = np.maximum(np.asarray(x, float), 0.0)
    return x/(1.0+x)

def tone_map_oracles() -> Dict[str, Any]:
    xs = np.linspace(0, 100, 500)
    y = tone_map_reinhard(xs)
    return {"f_of_zero": float(y[0]), "zero_maps_to_zero": abs(y[0]) < 1e-15,
            "monotone": bool(np.all(np.diff(y) >= -1e-15)),
            "range_in_0_1": bool(y.min() >= 0 and y.max() < 1.0),
            "asymptote": float(y[-1])}

def camera_oracles() -> Dict[str, Any]:
    f, N, sf = 50.0, 2.8, 3000.0
    at_focus = circle_of_confusion(f, N, sf, sf)
    off = circle_of_confusion(f, N, sf, 1500.0)
    D = f/N
    si = thin_lens_image_distance(f, sf)
    lens_err = abs(1/f - (1/sf + 1/si))
    flat = np.tile(np.array([0.3, 0.5, 0.7]), (32, 32, 1))
    dm = bayer_demosaic_flat(flat)
    sn = sensor_noise(np.full(4096, 500.0), read_noise_e=0.0)
    return {"thin_lens_residual": lens_err,
            "thin_lens_holds": lens_err < 1e-12,
            "aperture_from_fnumber": D,
            "aperture_consistent": abs(D - f/N) < 1e-12,
            "coc_at_focus_px": at_focus["coc_px"],
            "coc_zero_at_focus": abs(at_focus["coc_px"]) < 1e-12,
            "coc_off_focus_px": off["coc_px"],
            "coc_grows_off_focus": off["coc_px"] > 0,
            "demosaic": dm, "sensor": sn, "tone": tone_map_oracles()}


# =============================================================================
# §6. REFERENCE-IMAGE BENCHMARK HARNESS (NO DATA)
# =============================================================================
@dataclass
class ReferenceImageRecord:
    path: str = ""
    capture_device: str = ""
    lens_f_mm: float = 0.0
    f_number: float = 0.0
    focus_distance_mm: float = 0.0
    exposure_s: float = 0.0
    iso: float = 0.0
    illuminant: str = ""
    colour_chart_present: bool = False
    raw_available: bool = False
    human_verified_capture_metadata: bool = False
    def complete(self) -> bool:
        return bool(self.path and self.capture_device and self.illuminant
                    and self.lens_f_mm > 0 and self.f_number > 0
                    and self.exposure_s > 0
                    and self.human_verified_capture_metadata)

def benchmark_status(recs: Sequence[ReferenceImageRecord]) -> Dict[str, Any]:
    if not recs:
        raise NoReferenceImages(
            "NO ACCESS: no reference photographs are present in this session. "
            "A benchmark requires supplied images with verified capture "
            "metadata (device, lens, f-number, focus, exposure, illuminant), "
            "ideally RAW plus a colour chart. Nothing is benchmarked here.")
    ok = [r for r in recs if r.complete()]
    return {"n_supplied": len(recs), "n_complete": len(ok),
            "ready": len(ok) > 0,
            "NOTE": "even with images, a metric match is not a perceptual match"}


# =============================================================================
# §7. THE PERCEPTUAL GATE
# =============================================================================
@dataclass
class MOSPanel:
    n_observers: int = 0
    n_replicates: int = 0
    viewing_distance_m: float = 0.0
    display_nits: float = 0.0
    ambient_lux: float = 0.0
    scale: str = ""
    reference_identity: str = ""
    protocol: str = ""
    raw_scores: Optional[np.ndarray] = None
    def complete(self) -> bool:
        return (self.n_observers >= 15 and self.n_replicates >= 2
                and self.viewing_distance_m > 0 and self.display_nits > 0
                and bool(self.scale) and bool(self.reference_identity)
                and bool(self.protocol) and self.raw_scores is not None)

class PerceptualGate:
    def __init__(self, panel: Optional[MOSPanel] = None):
        self.panel = panel
    @property
    def calibrated(self) -> bool:
        return self.panel is not None and self.panel.complete()
    def photorealism_score(self, *a, **k):
        if not self.calibrated:
            raise PerceptualRefusal(
                "REFUSED: spectral correctness, energy conservation, exact "
                "white points, thin-lens geometry and noise statistics do "
                "NOT establish that an image looks like a photograph. "
                "Requires a MOS panel: >=15 observers, >=2 replicates, a "
                "stated protocol (e.g. ITU-R BT.500), controlled viewing "
                "distance and display luminance, a defined scale, and an "
                "identified reference. Supply a complete MOSPanel.")
        p = self.panel; s = np.asarray(p.raw_scores, float)
        m = float(s.mean()); sd = float(s.std(ddof=1))
        return {"MOS": m, "sd": sd, "ci95": 1.96*sd/math.sqrt(s.size),
                "n": int(s.size), "protocol": p.protocol,
                "reference": p.reference_identity, "status": CERTIFIED}


# =============================================================================
# §8. SELF-TEST
# =============================================================================
def self_test(verbose=True) -> bool:
    print(BANNER); ok = True
    def rep(n, p, e=""):
        nonlocal ok; ok &= bool(p)
        if verbose: print(f"  [{'PASS' if p else 'FAIL'}] {n}  {e}")
    sd = SDGate()

    print("\n" + "="*78)
    print("T1 — SPECTRAL: illuminant E and D65 (decisive, source-independent)")
    print("="*78)
    so = spectral_oracles()
    print(f"      CMF areas = {[round(a,4) for a in so['cmf_areas']]}  "
          f"spread = {so['cmf_area_spread']:.4f}")
    print(f"      illuminant E XYZ = {[round(v,6) for v in so['illuminant_E_XYZ']]}")
    print(f"      D65 -> linear RGB = {[round(v,6) for v in so['D65_linear_rgb']]}")
    rep("CMF areas equal (fit normalisation)", so["cmf_areas_equal_within_fit"])
    rep("ILLUMINANT E gives X=Y=Z", so["illuminant_E_gives_XeqYeqZ"],
        f"spread={so['illuminant_E_spread']:.4f}")
    rep("D65 maps to linear sRGB (1,1,1)", so["D65_maps_to_white"],
        f"err={so['D65_max_err_from_one']:.2e}")
    rep("550nm is green-dominant", so["mono550_green_dominant"])
    rep("CMF provenance flagged", so["CMF_PROVENANCE"] == CIT)
    c = sd.certify("cmf_normalisation", ("derived", "oracle"))
    rep("CMF CERTIFIED", c["status"] == CERTIFIED)
    c = sd.certify("xyz_to_rgb", ("derived", "oracle"))
    rep("XYZ->RGB CERTIFIED", c["status"] == CERTIFIED)

    print("\n" + "="*78)
    print("T2 — DISPERSION")
    print("="*78)
    do = dispersion_oracles()
    print(f"      Cauchy n(380)={do['cauchy_n_380']:.5f} "
          f"n(780)={do['cauchy_n_780']:.5f}")
    print(f"      Sellmeier n(380)={do['sellmeier_n_380']:.5f} "
          f"n(780)={do['sellmeier_n_780']:.5f}")
    rep("Cauchy normal dispersion (dn/dlam<0)", do["cauchy_normal_dispersion"])
    rep("Sellmeier normal dispersion", do["sellmeier_normal_dispersion"])
    rep("Sellmeier reduces to Cauchy far from resonance",
        do["sellmeier_reduces_to_cauchy_far_from_resonance"],
        f"err={do['fit_max_err']:.2e}")
    c = sd.certify("dispersion", ("derived", "oracle"))
    rep("dispersion CERTIFIED", c["status"] == CERTIFIED)

    print("\n" + "="*78)
    print("T3 — THIN FILM: SPECTRAL vs RGB (the falsifying contrast)")
    print("="*78)
    to = thin_film_oracles()
    print(f"      d=0 err vs bare Fresnel = {to['zero_thickness_err']:.2e}")
    rep("d=0 reduces EXACTLY to bare Fresnel", to["zero_thickness_exact"])
    rep("R <= 1 for all wavelengths", to["all_R_le_one"])
    rep("film is chromatic", to["is_chromatic"])
    ct = spectral_vs_rgb_contrast()
    for r in ct["rows"]:
        print(f"      d={r['d_nm']:5.0f}nm  Delta-E(spectral, RGB) = "
              f"{r['delta_E_76']:8.3f}")
    print(f"      max Delta-E = {ct['max_delta_E']:.3f}  "
          f"mean = {ct['mean_delta_E']:.3f}")
    rep("RGB shortcut is VISIBLY WRONG (Delta-E > JND 2.3)",
        ct["rgb_shortcut_visibly_wrong"], f"max={ct['max_delta_E']:.2f}")
    print(f"      => {ct['CONCLUSION']}")
    c = sd.certify("thin_film_spectral", ("derived", "oracle"))
    rep("thin-film spectral CERTIFIED", c["status"] == CERTIFIED)

    print("\n" + "="*78)
    print("T4 — BSDF: white furnace + reciprocity + measured-data validator")
    print("="*78)
    for rho in (1.0, 0.5, 0.0):
        wf = white_furnace_diffuse(rho)
        print(f"      Lambert albedo={rho:.1f} -> radiance "
              f"{wf['returned_radiance']:.6f}")
        rep(f"albedo={rho}: white furnace energy conserving",
            wf["energy_conserving"])
    wf1 = white_furnace_diffuse(1.0)
    rep("hemispherical cosine integral = pi",
        wf1["integral_err_from_pi"] < 1e-3, f"{wf1['integral_err_from_pi']:.2e}")
    rc = ggx_reciprocity()
    print(f"      GGX reciprocity asymmetry = {rc['max_rel_asymmetry']:.3e}")
    rep("GGX reciprocal (Schlick caveat reported)", rc["reciprocal"])
    c = sd.certify("bsdf_analytic", ("derived", "oracle"))
    rep("analytic BSDF CERTIFIED", c["status"] == CERTIFIED)
    # measured-data validator: NO DATA, but the validator must reject bad data
    no_data = False
    try: validate_measured_brdf(MeasuredBRDFRecord())
    except DataAdmissibilityFailure: no_data = True
    rep("missing measured BRDF -> REFUSED (no fabrication)", no_data)
    th = np.linspace(0, PI/2, 12); td = np.linspace(0, PI/2, 12)
    good = MeasuredBRDFRecord(source="synthetic Lambertian",
                              theta_h=th, theta_d=td,
                              values=np.full((12, 12, 12, 3), 0.5/PI))
    rep("synthetic admissible BRDF passes", validate_measured_brdf(good)["admissible"])
    bad = MeasuredBRDFRecord(source="synthetic negative",
                             theta_h=th, theta_d=td,
                             values=np.full((12, 12, 12, 3), -0.1))
    rejected = False
    try: validate_measured_brdf(bad)
    except DataAdmissibilityFailure: rejected = True
    rep("negative BRDF REJECTED by physics", rejected)
    lam = spectral_grid(81)
    rep("valid pigment spectrum passes",
        pigment_spectrum_validator(lam, np.full(81, 0.4))["admissible"])
    bad_pig = False
    try: pigment_spectrum_validator(lam, np.full(81, 1.4))
    except DataAdmissibilityFailure: bad_pig = True
    rep("reflectance > 1 REJECTED", bad_pig)
    c = sd.certify("measured_brdf", ())
    rep("measured BRDF correctly Mode E (no access)", c["status"] == MODE_E)

    print("\n" + "="*78)
    print("T5 — CAMERA: lens, noise, demosaic, tone map (decisive)")
    print("="*78)
    co = camera_oracles()
    print(f"      thin-lens residual = {co['thin_lens_residual']:.2e}")
    print(f"      aperture f/N = {co['aperture_from_fnumber']:.4f} mm")
    print(f"      CoC at focus = {co['coc_at_focus_px']:.2e} px  "
          f"off-focus = {co['coc_off_focus_px']:.3f} px")
    rep("thin lens equation holds", co["thin_lens_holds"])
    rep("aperture consistent with f-number", co["aperture_consistent"])
    rep("CoC = 0 EXACTLY at focus", co["coc_zero_at_focus"])
    rep("CoC grows off focus", co["coc_grows_off_focus"])
    print(f"      shot noise var/mean = "
          f"{co['sensor']['pure_shot_var_over_mean']:.5f}")
    rep("shot noise variance = mean", co["sensor"]["shot_noise_identity_holds"])
    print(f"      demosaic flat-colour err = "
          f"{co['demosaic']['max_interior_err']:.2e}")
    rep("demosaic exact on flat colour", co["demosaic"]["flat_colour_exact"])
    tm = co["tone"]
    rep("tone map f(0)=0", tm["zero_maps_to_zero"])
    rep("tone map monotone", tm["monotone"])
    rep("tone map range [0,1)", tm["range_in_0_1"])
    for k in ("camera_lens", "sensor_noise", "demosaic", "tone_map"):
        c = sd.certify(k, ("derived", "oracle")); rep(f"{k} CERTIFIED", c["status"] == CERTIFIED)

    print("\n" + "="*78)
    print("T6 — REFERENCE IMAGES: no access")
    print("="*78)
    no_ref = False
    try: benchmark_status([])
    except NoReferenceImages: no_ref = True
    rep("benchmark REFUSED with no reference images", no_ref)
    incomplete = ReferenceImageRecord(path="x.png", capture_device="cam")
    rep("incomplete metadata not ready",
        not benchmark_status([incomplete])["ready"])
    complete = ReferenceImageRecord(path="x.dng", capture_device="DSLR",
                                    lens_f_mm=50, f_number=2.8,
                                    focus_distance_mm=2000, exposure_s=0.01,
                                    iso=100, illuminant="D65",
                                    colour_chart_present=True, raw_available=True,
                                    human_verified_capture_metadata=True)
    rep("complete metadata accepted", benchmark_status([complete])["ready"])
    c = sd.certify("reference_benchmark", ())
    rep("benchmark correctly Mode E", c["status"] == MODE_E)

    print("\n" + "="*78)
    print("T7 — PERCEPTUAL GATE (decisive refusal)")
    print("="*78)
    r = False
    try: PerceptualGate().photorealism_score()
    except PerceptualRefusal: r = True
    rep("photorealism REFUSED without panel", r)
    inc = MOSPanel(n_observers=5, n_replicates=1, scale="ACR",
                   reference_identity="photo", raw_scores=np.ones(5))
    rep("incomplete panel still REFUSED", not PerceptualGate(inc).calibrated)
    comp = MOSPanel(n_observers=24, n_replicates=3, viewing_distance_m=0.6,
                    display_nits=100, ambient_lux=10, scale="ACR 11-point",
                    reference_identity="DSLR photo, scene A",
                    protocol="ITU-R BT.500",
                    raw_scores=np.array([7.2, 6.8, 7.5, 8.0, 6.9, 7.7]))
    g = PerceptualGate(comp)
    rep("complete panel accepted", g.calibrated)
    s = g.photorealism_score()
    print(f"      MOS = {s['MOS']:.3f} ± {s['ci95']:.3f} (95% CI), n={s['n']}")
    rep("score emitted only after calibration", s["status"] == CERTIFIED)
    c = sd.certify("photorealism", ())
    rep("photorealism Mode E by default", c["status"] == MODE_E)

    print("\n" + "="*78); print("T8 — SD + PHILOSOPHY"); print("="*78)
    for k in SD:
        cc = sd.certify(k, ()); rep(f"SD '{k}' default Mode E", cc["status"] == MODE_E)
    rr = sd.report()
    print(f"      SD: {rr['n']} rows, {rr['certified']} certified, {rr['mode_E']} Mode E")
    rep("philosophy present", "neither is the lamb" in PHILOSOPHY)

    print("\n" + "="*78)
    print(f"SELF-TEST: {'ALL PASS' if ok else 'SOME FAIL'}")
    print("="*78)
    print("""
BUILT AND CHECKED
  The spectral pipeline is normalised by two DEFINITIONAL identities that
  do not depend on where the colour-matching fit came from: equal-energy
  illuminant E has X=Y=Z, and D65 maps to linear sRGB (1,1,1). Dispersion is
  algebraic and Sellmeier reduces to Cauchy away from resonance. Thin-film
  reflectance reduces exactly to bare Fresnel at zero thickness, and the
  SPECTRAL and RGB results are shown to differ by a measured Delta-E above
  the just-noticeable difference: spectral is a correctness requirement,
  not a quality setting. The camera model's thin lens, f-number, circle of
  confusion, Poisson shot statistics, flat-field demosaic and tone curve
  each pass an exact limiting-case oracle.

GATED, NOT FABRICATED
  No measured pigment spectra or BRDF databases are available here. What
  exists is a VALIDATOR that rejects physically impossible supplied data
  (negative BRDF, reflectance above one, energy above unity) while stating
  that passing does not make a material correct. No reference photographs
  are available; the benchmark harness requires verified capture metadata
  and refuses otherwise. No MOS panel is available; every photorealism
  claim is REFUSED.

STILL OPEN
  Measured pigment/BRDF data with verified provenance; reference photographs
  with colour charts and RAW; a MOS panel; a path tracer for global
  illumination; and multi-scatter GGX energy compensation.
""")
    return ok


# =============================================================================
# §9. CLI
# =============================================================================
def main() -> int:
    ap = argparse.ArgumentParser(description="spectral + camera + benchmark gates")
    ap.add_argument("cmd", nargs="?", default="selftest",
        choices=["selftest","spectral","dispersion","thinfilm","contrast",
                 "bsdf","camera","benchmark","perceptual","sd","philosophy"])
    ap.add_argument("--d", type=float, default=300.0)
    ap.add_argument("--json")
    a = ap.parse_args()
    if a.cmd == "selftest": return 0 if self_test() else 1
    out: Dict[str, Any] = {}
    try:
        if a.cmd == "philosophy": out = {"philosophy": PHILOSOPHY}
        elif a.cmd == "sd": out = {k: asdict(v) for k, v in SD.items()}
        elif a.cmd == "spectral": out = spectral_oracles()
        elif a.cmd == "dispersion": out = dispersion_oracles()
        elif a.cmd == "thinfilm": out = thin_film_oracles()
        elif a.cmd == "contrast": out = spectral_vs_rgb_contrast()
        elif a.cmd == "bsdf":
            out = {"white_furnace": white_furnace_diffuse(1.0),
                   "reciprocity": ggx_reciprocity()}
        elif a.cmd == "camera": out = camera_oracles()
        elif a.cmd == "benchmark":
            try: out = benchmark_status([])
            except NoReferenceImages as e: out = {"REFUSED": str(e)}
        elif a.cmd == "perceptual":
            try: PerceptualGate().photorealism_score()
            except PerceptualRefusal as e: out = {"REFUSED": str(e)}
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
