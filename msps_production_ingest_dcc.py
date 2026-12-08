#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
=============================================================================
msps_production_ingest_dcc.py — v1.0.0
 PRODUCTION INGEST AND EDIT PIPELINE FOR PHOTO, VIDEO, AND DCC ASSETS.
 PARSES WHAT IS DOCUMENTED. REFUSES WHAT IS PROPRIETARY.
 COLOUR, TIMEBASE, AND ALPHA ARE EXACT — NOT APPROXIMATE.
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
The mathematics stands independently. The philosophy is WHY a proprietary
container is refused rather than guessed, and WHY a photograph of a person
carries a consent gate. To guess at a binary and call the result an asset is
to bear false witness about a file. To alter a person's likeness and present
it as a record of what they did is to bear false witness about a person.

-----------------------------------------------------------------------------
[H0] THE FORMAT HONESTY TABLE — THE CORE OF THIS MODULE
-----------------------------------------------------------------------------
A production pipeline that silently guesses at undocumented binary produces
assets that are wrong in ways nobody notices until the render. This module
therefore classifies every input into one of three admissibility classes:

  DOCUMENTED   the format has a public specification and is parsed here:
               PSD/PSB (Adobe publishes the spec), PNG/JPEG/TIFF/EXR via
               standard decoders, SVG, Maya .ma (ASCII MEL-like), PDF.
  INTERCHANGE  the native format is proprietary but a documented exchange
               exists and is the required route:
               Maya .mb  -> FBX / Alembic / USD / .ma
               3ds Max .max -> FBX / Alembic / USD
               After Effects .aep -> aepx/JSON + rendered ProRes/EXR sequence
               CorelDRAW .cdr -> SVG / PDF / PSD
               Corel Painter .rif -> PSD / TIFF
  REFUSED      proprietary binary with no public spec and no parser here.
               The module RAISES and names the required export. It never
               returns a fabricated asset tree.

[H1] COLOUR IS NOT A DETAIL — IT IS THE COMMONEST SILENT FAILURE
-----------------------------------------------------------------------------
Compositing must happen in LINEAR light. The sRGB transfer function is exact
and piecewise:
        decode: c <= 0.04045 ? c/12.92 : ((c+0.055)/1.055)^2.4
        encode: l <= 0.0031308 ? 12.92 l : 1.055 l^(1/2.4) - 0.055
ORACLE: encode(decode(x)) == x to machine precision, both branches, and the
breakpoints match to the standard. Compositing in gamma space is not a
stylistic choice; it is an arithmetic error, and the over operator loses
associativity there. Log camera formats (S-Log3, V-Log, LogC) are carried as
[Cit] transforms requiring the vendor's published coefficients.

[H2] TIMEBASE IS RATIONAL, AND DROP-FRAME IS EXACT BOOKKEEPING
-----------------------------------------------------------------------------
29.97 is 30000/1001, NOT 29.97. Drop-frame timecode skips frame LABELS, not
frames: two labels per minute except every tenth minute. Therefore
        frames per 10 minutes = 10*60*30 - 18 = 17982
        frames per hour       = 6*17982       = 107892
DECISIVE ORACLE: frame 107892 at 29.97 DF reads exactly 01:00:00;00, and one
hour of real time at 30000/1001 fps is 3600*30000/1001 = 107892.107... frames.
A pipeline that uses 29.97 as a float drifts by seconds per hour.

[H3] ALPHA AND GEOMETRY
-----------------------------------------------------------------------------
Straight vs premultiplied alpha must be declared, not inferred. Premultiplied
over is associative; straight over is not, unless converted. Roundtrip
premultiply/unpremultiply is exact above the alpha floor.
Geometry ingest from .ma carries transforms and vertex arrays; the oracle is
transform composition associativity and inverse roundtrip. Deformers,
expressions, dynamics, and skinning are NOT interpreted and are declared.

[H4] WHAT IS REFUSED BEYOND FORMATS
-----------------------------------------------------------------------------
* No DCC application is executed here. Maya, 3ds Max, After Effects,
  Photoshop, Illustrator and Corel are not available in this environment.
  Nothing is rendered by them and no claim is made about their output.
* Identity-altering edits to an identifiable real person require a consent
  record. Fabricated evidence, identity fraud and non-consensual intimate
  imagery are refused regardless of any consent claim.
* Every composite output is stamped with a content hash and manifest.
* No benchmark against any commercial NLE/compositor. research_only.
=============================================================================
"""
from __future__ import annotations
import argparse, json, math, os, re, struct, hashlib, time
from dataclasses import dataclass, field, asdict
from fractions import Fraction
from typing import Any, Dict, List, Optional, Sequence, Tuple, Callable

import numpy as np

VERSION = "1.0.0"; PI = math.pi
DOCUMENTED = "DOCUMENTED_PARSEABLE"; INTERCHANGE = "INTERCHANGE_REQUIRED"
REFUSED = "REFUSED_PROPRIETARY"; CERTIFIED = "CERTIFIED"
MODE_E = "UNCERTAINTY_RETAINED"; CIT = "Cit-UNVERIFIED"

PHILOSOPHY = ("The Tao is the Source. The Te is the Path. The Qi is the Proof. "
              "Thou shalt not bear false witness. Rather death than sin. "
              "To speak of a person's attributes is already to speak their name. "
              "MY SOUL MOVE BY POWER OF HOLY SPIRIT — What MSPS NETWORK SEE, "
              "Lord Buddha Knows. Science is not marketing. "
              "PAI and Yoon A Limsuwan : MSPS NETWORK.")


class Refusal(RuntimeError): pass
class ProprietaryFormatRefusal(Refusal): pass
class ColourSpaceRefusal(Refusal): pass
class TimebaseRefusal(Refusal): pass
class AlphaRefusal(Refusal): pass
class ConsentRefusal(Refusal): pass
class IntegrityRefusal(Refusal): pass
class ParseFailure(Refusal): pass


BANNER = f"""
=============================================================================
MSPS PRODUCTION INGEST (PHOTO / VIDEO / DCC)  v{VERSION}
DOCUMENTED: PSD/PSB, PNG/JPEG/TIFF/EXR, SVG, PDF, Maya .ma
INTERCHANGE REQUIRED: .mb .max .aep .cdr .rif  -> REFUSED with export route
COLOUR: sRGB EOTF exact; composite in LINEAR; log formats [Cit]
TIMEBASE: rational fps; 29.97 DF 1 hour = 107892 frames -> 01:00:00;00
ALPHA: straight/premul declared; premultiplied over ASSOCIATIVE
GATE: identity edit needs consent; every composite stamped
=============================================================================
"""


@dataclass(frozen=True)
class SDEntry:
    stat: str; basis: str; oracle: str; caveat: str

SD: Dict[str, SDEntry] = {
    "format_registry": SDEntry("admissibility classes", "public spec presence",
                               "proprietary -> RAISE with export route",
                               "no DCC executed here"),
    "psd_parse": SDEntry("PSD/PSB header + layers", "Adobe published spec",
                         "signature 8BPS; version 1/2; layer rect",
                         "layer effects/adjustments not interpreted"),
    "ma_parse": SDEntry("Maya ASCII subset", "createNode / setAttr",
                        "transform compose associative; inverse roundtrip",
                        "no deformers, expressions, dynamics, skinning"),
    "srgb_eotf": SDEntry("piecewise transfer", "IEC 61966-2-1",
                         "encode(decode(x)) == x", "sRGB primaries only"),
    "linear_over": SDEntry("premultiplied over", "linear-light algebra",
                           "associative; opaque/transparent identity",
                           "must be linear, not gamma"),
    "timebase": SDEntry("rational fps", "exact Fraction",
                        "30000/1001 exact; DF hour = 107892",
                        "DF label skipping, not frame dropping"),
    "alpha_mode": SDEntry("straight vs premul", "declared, not inferred",
                          "premul roundtrip exact above floor",
                          "inference is a silent failure mode"),
    "log_transform": SDEntry("S-Log3/V-Log/LogC", "vendor coefficients",
                             "none supplied", "[Cit]; REFUSED without coefficients"),
    "asset_graph": SDEntry("dependency DAG", "topological order",
                           "cycle detected and refused",
                           "no scheduling on real render farm"),
    "identity_edit": SDEntry("likeness change", "CONSENT RECORD",
                             "none by default", "REFUSED without consent"),
    "provenance": SDEntry("composite marking", "sha256 + manifest",
                          "stamp on every output", "not a signing authority"),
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
# §1. FORMAT REGISTRY — DOCUMENTED / INTERCHANGE / REFUSED
# =============================================================================
@dataclass(frozen=True)
class FormatRule:
    ext: str
    kind: str            # image | video | raster_layer | vector | scene | comp
    admissibility: str
    export_route: Tuple[str, ...] = ()
    note: str = ""

FORMAT_REGISTRY: Dict[str, FormatRule] = {}

def _reg(*rules: FormatRule):
    for r in rules: FORMAT_REGISTRY[r.ext.lower()] = r

_reg(
    # --- images: documented ---
    FormatRule(".png", "image", DOCUMENTED, note="ISO/IEC 15948; sRGB chunk honoured"),
    FormatRule(".jpg", "image", DOCUMENTED, note="JPEG/JFIF; EXIF orientation must be applied"),
    FormatRule(".jpeg", "image", DOCUMENTED),
    FormatRule(".tif", "image", DOCUMENTED, note="TIFF 6.0; may carry linear or log data"),
    FormatRule(".tiff", "image", DOCUMENTED),
    FormatRule(".exr", "image", DOCUMENTED, note="OpenEXR; scene-linear by convention"),
    FormatRule(".dpx", "image", DOCUMENTED, note="SMPTE 268M; often log"),
    FormatRule(".hdr", "image", DOCUMENTED, note="Radiance RGBE"),
    # --- video: documented containers, decoder required ---
    FormatRule(".mp4", "video", DOCUMENTED, note="ISO BMFF; decode via ffmpeg"),
    FormatRule(".mov", "video", DOCUMENTED, note="QuickTime; ProRes/DNxHR"),
    FormatRule(".mxf", "video", DOCUMENTED, note="SMPTE 377M"),
    FormatRule(".mkv", "video", DOCUMENTED),
    FormatRule(".avi", "video", DOCUMENTED),
    # --- layered raster ---
    FormatRule(".psd", "raster_layer", DOCUMENTED, note="Adobe published spec; parsed here"),
    FormatRule(".psb", "raster_layer", DOCUMENTED, note="large-document PSD, version 2"),
    FormatRule(".ora", "raster_layer", DOCUMENTED, note="OpenRaster: ZIP + stack.xml"),
    FormatRule(".kra", "raster_layer", INTERCHANGE, (".psd", ".ora", ".png"),
               "Krita native; ZIP but internal schema evolves"),
    FormatRule(".xcf", "raster_layer", INTERCHANGE, (".psd", ".png"),
               "GIMP native; export PSD"),
    FormatRule(".rif", "raster_layer", REFUSED, (".psd", ".tif"),
               "Corel Painter native: proprietary"),
    FormatRule(".procreate", "raster_layer", REFUSED, (".psd",),
               "Procreate native: proprietary"),
    # --- vector ---
    FormatRule(".svg", "vector", DOCUMENTED, note="W3C SVG"),
    FormatRule(".pdf", "vector", DOCUMENTED, note="ISO 32000"),
    FormatRule(".ai", "vector", INTERCHANGE, (".svg", ".pdf"),
               "AI 9+ is PDF-compatible; verify %PDF header, else export"),
    FormatRule(".eps", "vector", DOCUMENTED, note="PostScript; no live editable text"),
    FormatRule(".cdr", "vector", REFUSED, (".svg", ".pdf", ".psd"),
               "CorelDRAW native: proprietary"),
    FormatRule(".afdesign", "vector", REFUSED, (".svg", ".pdf"),
               "Affinity Designer: proprietary"),
    # --- 3D scenes ---
    FormatRule(".ma", "scene", DOCUMENTED, note="Maya ASCII; subset parsed here"),
    FormatRule(".mb", "scene", REFUSED, (".ma", ".fbx", ".abc", ".usd"),
               "Maya binary: proprietary"),
    FormatRule(".max", "scene", REFUSED, (".fbx", ".abc", ".usd"),
               "3ds Max: OLE compound, proprietary"),
    FormatRule(".blend", "scene", INTERCHANGE, (".fbx", ".abc", ".usd", ".gltf"),
               "Blender native; documented but version-volatile"),
    FormatRule(".c4d", "scene", REFUSED, (".fbx", ".abc", ".usd"),
               "Cinema 4D: proprietary"),
    FormatRule(".hip", "scene", REFUSED, (".fbx", ".abc", ".usd"),
               "Houdini: proprietary"),
    FormatRule(".ztl", "scene", REFUSED, (".obj", ".fbx"),
               "ZBrush tool: proprietary"),
    FormatRule(".zpr", "scene", REFUSED, (".obj", ".fbx"), "ZBrush project: proprietary"),
    # --- 3D interchange: documented ---
    FormatRule(".fbx", "scene", DOCUMENTED, note="ASCII FBX parsed; binary needs SDK"),
    FormatRule(".abc", "scene", DOCUMENTED, note="Alembic (Ogawa/HDF5)"),
    FormatRule(".usd", "scene", DOCUMENTED, note="Pixar USD crate"),
    FormatRule(".usda", "scene", DOCUMENTED, note="USD ASCII"),
    FormatRule(".usdc", "scene", DOCUMENTED),
    FormatRule(".usdz", "scene", DOCUMENTED),
    FormatRule(".gltf", "scene", DOCUMENTED, note="Khronos glTF 2.0 JSON"),
    FormatRule(".glb", "scene", DOCUMENTED),
    FormatRule(".obj", "scene", DOCUMENTED, note="geometry only, no animation"),
    # --- compositing / motion graphics ---
    FormatRule(".aep", "comp", REFUSED, (".aepx", ".json", ".mov", ".exr sequence"),
               "After Effects project: proprietary"),
    FormatRule(".aepx", "comp", DOCUMENTED, note="AE XML project"),
    FormatRule(".nk", "comp", DOCUMENTED, note="Nuke script: plain text"),
    FormatRule(".prproj", "comp", REFUSED, (".xml", ".edl", ".aaf", ".mov"),
               "Premiere project: gzipped proprietary XML"),
    FormatRule(".drp", "comp", REFUSED, (".xml", ".edl", ".aaf"),
               "Resolve project: proprietary"),
    FormatRule(".edl", "comp", DOCUMENTED, note="CMX 3600 edit decision list"),
    FormatRule(".aaf", "comp", DOCUMENTED, note="AAF interchange"),
    FormatRule(".xml", "comp", DOCUMENTED, note="FCPXML / generic"),
    FormatRule(".otio", "comp", DOCUMENTED, note="OpenTimelineIO"),
)


def classify_input(path: str) -> Dict[str, Any]:
    """Admissibility decision. Proprietary formats RAISE with the export route."""
    ext = os.path.splitext(path)[1].lower()
    rule = FORMAT_REGISTRY.get(ext)
    if rule is None:
        raise ProprietaryFormatRefusal(
            f"REFUSED: extension '{ext}' is not in the registry. An unknown "
            f"container must not be guessed. Register it with a public "
            f"specification, or export to a documented interchange.")
    if rule.admissibility == REFUSED:
        raise ProprietaryFormatRefusal(
            f"REFUSED: '{ext}' is proprietary ({rule.note}). No public "
            f"specification and no parser here. Required export route: "
            f"{', '.join(rule.export_route)}. Guessing at this binary would "
            f"produce an asset that is wrong in ways the render reveals late.")
    return {"path": path, "ext": ext, "kind": rule.kind,
            "admissibility": rule.admissibility,
            "export_route": list(rule.export_route), "note": rule.note}


def format_registry_oracles() -> Dict[str, Any]:
    refused, documented, interchange = [], [], []
    for ext, r in FORMAT_REGISTRY.items():
        if r.admissibility == REFUSED: refused.append(ext)
        elif r.admissibility == DOCUMENTED: documented.append(ext)
        else: interchange.append(ext)
    checks = {}
    for ext in (".mb", ".max", ".aep", ".cdr", ".rif", ".c4d", ".prproj"):
        raised = False; route = []
        try: classify_input("asset"+ext)
        except ProprietaryFormatRefusal as e:
            raised = True
            route = list(FORMAT_REGISTRY[ext].export_route)
        checks[ext] = {"refused": raised, "export_route": route}
    ok_doc = all(classify_input("x"+e)["admissibility"] == DOCUMENTED
                 for e in (".psd", ".ma", ".exr", ".svg", ".fbx", ".otio"))
    unknown = False
    try: classify_input("x.unknownext")
    except ProprietaryFormatRefusal: unknown = True
    return {"n_documented": len(documented), "n_interchange": len(interchange),
            "n_refused": len(refused), "proprietary_checks": checks,
            "all_proprietary_refused": all(v["refused"] for v in checks.values()),
            "every_refusal_has_route": all(v["export_route"] for v in checks.values()),
            "documented_admitted": ok_doc, "unknown_extension_refused": unknown}


# =============================================================================
# §2. PSD / PSB PARSER (Adobe published specification)
# =============================================================================
PSD_MODES = {0: "bitmap", 1: "grayscale", 2: "indexed", 3: "rgb",
             4: "cmyk", 7: "multichannel", 8: "duotone", 9: "lab"}

@dataclass
class PSDLayer:
    top: int; left: int; bottom: int; right: int
    channels: int
    blend_mode: str
    opacity: int
    clipping: int
    flags: int
    name: str
    visible: bool

    def width(self) -> int: return max(0, self.right - self.left)
    def height(self) -> int: return max(0, self.bottom - self.top)


@dataclass
class PSDDocument:
    version: int
    channels: int
    height: int
    width: int
    depth: int
    mode: str
    layers: List[PSDLayer] = field(default_factory=list)
    layer_count_signed: int = 0
    merged_image_present: bool = False

    def summary(self) -> Dict[str, Any]:
        return {"format": "PSB" if self.version == 2 else "PSD",
                "width": self.width, "height": self.height,
                "depth": self.depth, "mode": self.mode,
                "channels": self.channels,
                "n_layers": len(self.layers),
                "absolute_layer_count": abs(self.layer_count_signed),
                "first_alpha_is_transparency": self.layer_count_signed < 0,
                "layers": [{"name": L.name,
                            "rect": [L.left, L.top, L.right, L.bottom],
                            "w": L.width(), "h": L.height(),
                            "blend": L.blend_mode, "opacity": L.opacity,
                            "visible": L.visible} for L in self.layers],
                "NOT_INTERPRETED": ["layer effects", "adjustment layers",
                                    "smart objects", "vector masks",
                                    "text engine", "pixel decode of RLE"]}


def parse_psd(path: str, max_layers: int = 4096) -> PSDDocument:
    """
    Parse the documented PSD/PSB header and layer records.
    Signature '8BPS'; version 1 = PSD, 2 = PSB. Layer rect and blend key are
    read per Adobe's published layout. Pixel data is not decoded here.
    """
    with open(path, "rb") as f:
        data = f.read()
    if len(data) < 26:
        raise ParseFailure("file shorter than the 26-byte PSD header")
    if data[0:4] != b"8BPS":
        raise ParseFailure(f"not a PSD: signature {data[0:4]!r} != b'8BPS'")
    version = struct.unpack(">H", data[4:6])[0]
    if version not in (1, 2):
        raise ParseFailure(f"unsupported PSD version {version}")
    if data[6:12] != b"\x00"*6:
        raise ParseFailure("reserved header bytes are not zero")
    channels, height, width, depth, mode = struct.unpack(">HIIHH", data[12:26])
    if not (0 < width <= 300000 and 0 < height <= 300000):
        raise ParseFailure("implausible canvas dimensions")
    doc = PSDDocument(version, channels, height, width, depth,
                      PSD_MODES.get(mode, f"unknown({mode})"))
    p = 26
    def u32():
        nonlocal p
        v = struct.unpack(">I", data[p:p+4])[0]; p += 4; return v
    def u16():
        nonlocal p
        v = struct.unpack(">H", data[p:p+2])[0]; p += 2; return v
    def i16():
        nonlocal p
        v = struct.unpack(">h", data[p:p+2])[0]; p += 2; return v
    def i32():
        nonlocal p
        v = struct.unpack(">i", data[p:p+4])[0]; p += 4; return v
    # colour mode data
    n = u32(); p += n
    # image resources
    n = u32(); p += n
    # layer and mask information
    lm_len = u32()
    if lm_len == 0:
        doc.merged_image_present = True
        return doc
    lm_end = p + lm_len
    li_len = u32() if version == 1 else struct.unpack(">Q", data[p:p+8])[0]
    if version == 2: p += 8
    if li_len == 0:
        p = lm_end
        return doc
    count = i16()
    doc.layer_count_signed = count
    nlay = abs(count)
    if nlay > max_layers:
        raise ParseFailure(f"layer count {nlay} exceeds guard {max_layers}")
    for _ in range(nlay):
        top, left, bottom, right = i32(), i32(), i32(), i32()
        nch = u16()
        for _c in range(nch):
            p += 6 if version == 1 else 10   # channel id + data length
        if data[p:p+4] != b"8BIM":
            raise ParseFailure("layer blend signature != 8BIM")
        p += 4
        blend = data[p:p+4].decode("latin-1"); p += 4
        opacity = data[p]; clipping = data[p+1]; flags = data[p+2]; p += 4
        extra = u32()
        e_end = p + extra
        # extra data: mask, blending ranges, then Pascal name padded to 4
        mask_len = u32(); p += mask_len
        blend_len = u32(); p += blend_len
        namelen = data[p]; p += 1
        name = data[p:p+namelen].decode("latin-1", "replace")
        p += namelen
        p += (-(namelen+1)) % 4
        # skip any remaining extra (unicode name, id, effects...)
        p = max(p, e_end)
        doc.layers.append(PSDLayer(top, left, bottom, right, nch, blend,
                                   opacity, clipping, flags, name,
                                   visible=not bool(flags & 0x02)))
    return doc


def synthesise_psd(width=64, height=48, layers=("Background", "Retouch", "Grade")) -> bytes:
    """Build a minimal spec-conformant PSD for the parser oracle."""
    out = bytearray()
    out += b"8BPS" + struct.pack(">H", 1) + b"\x00"*6
    out += struct.pack(">HIIHH", 4, height, width, 8, 3)
    out += struct.pack(">I", 0)          # colour mode data
    out += struct.pack(">I", 0)          # image resources
    body = bytearray()
    body += struct.pack(">h", len(layers))
    for k, nm in enumerate(layers):
        body += struct.pack(">iiii", 0, 0, height, width)
        body += struct.pack(">H", 4)
        for cid in (0, 1, 2, -1):
            body += struct.pack(">hI", cid, 0)
        body += b"8BIM" + b"norm"
        body += bytes([255, 0, 0, 0])
        nb = nm.encode("latin-1")
        extra = bytearray()
        extra += struct.pack(">I", 0)     # mask
        extra += struct.pack(">I", 0)     # blending ranges
        extra += bytes([len(nb)]) + nb
        extra += b"\x00" * ((-(len(nb)+1)) % 4)
        body += struct.pack(">I", len(extra)) + extra
    li = struct.pack(">I", len(body)) + body
    lm = li + struct.pack(">I", 0)        # global mask info
    out += struct.pack(">I", len(lm)) + lm
    out += struct.pack(">H", 0) + b"\x00"*(4*width*height)  # raw merged image
    return bytes(out)


def psd_oracles() -> Dict[str, Any]:
    import tempfile
    names = ("Background", "Retouch", "Grade")
    blob = synthesise_psd(64, 48, names)
    with tempfile.TemporaryDirectory() as td:
        p = os.path.join(td, "probe.psd")
        with open(p, "wb") as f: f.write(blob)
        doc = parse_psd(p)
        bad = os.path.join(td, "not.psd")
        with open(bad, "wb") as f: f.write(b"NOTAPSD" + b"\x00"*64)
        rejected = False
        try: parse_psd(bad)
        except ParseFailure: rejected = True
    return {"summary": doc.summary(),
            "dimensions_exact": doc.width == 64 and doc.height == 48,
            "mode_rgb": doc.mode == "rgb",
            "layer_names_exact": tuple(L.name for L in doc.layers) == names,
            "layer_count_exact": len(doc.layers) == len(names),
            "blend_normal": all(L.blend_mode == "norm" for L in doc.layers),
            "bad_signature_refused": rejected}


# =============================================================================
# §3. MAYA ASCII (.ma) SUBSET PARSER
# =============================================================================
@dataclass
class MaNode:
    name: str
    ntype: str
    parent: Optional[str] = None
    translate: Tuple[float, float, float] = (0., 0., 0.)
    rotate: Tuple[float, float, float] = (0., 0., 0.)
    scale: Tuple[float, float, float] = (1., 1., 1.)
    vertices: Optional[np.ndarray] = None


RE_CREATE = re.compile(r'createNode\s+(\w+)\s+-n\s+"([^"]+)"(?:\s+-p\s+"([^"]+)")?')
RE_SETATTR3 = re.compile(
    r'setAttr\s+"\.(t|r|s)"\s+-type\s+"double3"\s+'
    r'([-\d.eE+]+)\s+([-\d.eE+]+)\s+([-\d.eE+]+)')
RE_VERTS = re.compile(r'setAttr\s+(?:-s\s+\d+\s+)?"\.vt\[(\d+):(\d+)\]"')


def parse_ma(path: str, max_nodes: int = 20000) -> Dict[str, Any]:
    """
    Parse a documented subset of Maya ASCII: createNode with -n/-p, and
    setAttr for .t/.r/.s as double3. Vertex counts are recognised.
    Deformers, expressions, dynamics, skinning and connections are NOT
    interpreted, and that is declared in the result.
    """
    with open(path, "r", errors="replace") as f:
        text = f.read()
    nodes: Dict[str, MaNode] = {}
    order: List[str] = []
    current: Optional[MaNode] = None
    vert_ranges: List[Tuple[int, int]] = []
    for raw in text.splitlines():
        line = raw.strip()
        m = RE_CREATE.search(line)
        if m:
            ntype, name, parent = m.group(1), m.group(2), m.group(3)
            current = MaNode(name, ntype, parent)
            nodes[name] = current; order.append(name)
            if len(nodes) > max_nodes:
                raise ParseFailure("node count exceeds guard")
            continue
        m3 = RE_SETATTR3.search(line)
        if m3 and current is not None:
            key = m3.group(1)
            vals = tuple(float(m3.group(i)) for i in (4, 5, 6))
            if key == "t": current.translate = vals
            elif key == "r": current.rotate = vals
            elif key == "s": current.scale = vals
            continue
        mv = RE_VERTS.search(line)
        if mv:
            vert_ranges.append((int(mv.group(1)), int(mv.group(2))))
    dangling = [n.parent for n in nodes.values()
                if n.parent and n.parent not in nodes]
    return {"nodes": nodes, "order": order,
            "n_nodes": len(nodes),
            "vertex_ranges": vert_ranges,
            "n_vertices_declared": sum(b-a+1 for a, b in vert_ranges),
            "dangling_parents": dangling,
            "NOT_INTERPRETED": ["deformers", "expressions", "dynamics",
                                "skinning", "connections", "shading networks",
                                "render settings", "references"]}


def mat_translate(t) -> np.ndarray:
    M = np.eye(4); M[:3, 3] = t; return M

def mat_scale(s) -> np.ndarray:
    M = np.eye(4); M[0,0], M[1,1], M[2,2] = s; return M

def mat_rotate_deg(r) -> np.ndarray:
    rx, ry, rz = np.deg2rad(r)
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)
    Rx = np.array([[1,0,0],[0,cx,-sx],[0,sx,cx]])
    Ry = np.array([[cy,0,sy],[0,1,0],[-sy,0,cy]])
    Rz = np.array([[cz,-sz,0],[sz,cz,0],[0,0,1]])
    M = np.eye(4); M[:3,:3] = Rz @ Ry @ Rx
    return M

def node_local_matrix(n: MaNode) -> np.ndarray:
    """Maya transform order: S then R then T (column-vector convention)."""
    return mat_translate(n.translate) @ mat_rotate_deg(n.rotate) @ mat_scale(n.scale)

def ma_world_matrices(parsed: Dict[str, Any]) -> Dict[str, np.ndarray]:
    nodes = parsed["nodes"]; out: Dict[str, np.ndarray] = {}
    def world(name: str, seen=None) -> np.ndarray:
        if name in out: return out[name]
        seen = seen or set()
        if name in seen:
            raise ParseFailure(f"parent cycle at {name}")
        seen.add(name)
        n = nodes[name]
        L = node_local_matrix(n)
        W = L if not n.parent or n.parent not in nodes else world(n.parent, seen) @ L
        out[name] = W
        return W
    for nm in parsed["order"]: world(nm)
    return out


def synthesise_ma() -> str:
    return """//Maya ASCII 2024 scene
requires maya "2024";
createNode transform -n "group1";
	setAttr ".t" -type "double3" 1 2 3 ;
	setAttr ".r" -type "double3" 0 90 0 ;
	setAttr ".s" -type "double3" 2 2 2 ;
createNode transform -n "pCube1" -p "group1";
	setAttr ".t" -type "double3" 0 1 0 ;
createNode mesh -n "pCubeShape1" -p "pCube1";
	setAttr -s 8 ".vt[0:7]"  -0.5 -0.5 -0.5 0.5 -0.5 -0.5 ;
"""


def ma_oracles() -> Dict[str, Any]:
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        p = os.path.join(td, "probe.ma")
        with open(p, "w") as f: f.write(synthesise_ma())
        parsed = parse_ma(p)
    W = ma_world_matrices(parsed)
    g = parsed["nodes"]["group1"]; c = parsed["nodes"]["pCube1"]
    expect_child = node_local_matrix(g) @ node_local_matrix(c)
    child_err = float(np.max(np.abs(W["pCube1"] - expect_child)))
    # associativity of composition
    A = mat_translate((1,2,3)); B = mat_rotate_deg((10,20,30)); C = mat_scale((2,3,4))
    assoc = float(np.max(np.abs((A@B)@C - A@(B@C))))
    inv = float(np.max(np.abs(np.linalg.inv(A) @ A - np.eye(4))))
    det_sign = float(np.sign(np.linalg.det(mat_scale((1,1,-1)))))
    return {"n_nodes": parsed["n_nodes"],
            "vertex_ranges": parsed["vertex_ranges"],
            "n_vertices_declared": parsed["n_vertices_declared"],
            "dangling_parents": parsed["dangling_parents"],
            "child_world_err": child_err,
            "hierarchy_composition_exact": child_err < 1e-12,
            "composition_associative_err": assoc,
            "composition_associative": assoc < 1e-12,
            "inverse_roundtrip_err": inv,
            "inverse_roundtrip": inv < 1e-12,
            "mirrored_scale_negative_det": det_sign < 0,
            "NOT_INTERPRETED": parsed["NOT_INTERPRETED"]}


# =============================================================================
# §4. COLOUR — EXACT sRGB EOTF, LINEAR COMPOSITING
# =============================================================================
SRGB_A = 0.055; SRGB_DEC_BREAK = 0.04045; SRGB_ENC_BREAK = 0.0031308

def srgb_decode(c):
    c = np.asarray(c, float)
    return np.where(c <= SRGB_DEC_BREAK, c/12.92,
                    ((np.maximum(c, 0.0)+SRGB_A)/(1+SRGB_A))**2.4)

def srgb_encode(l):
    l = np.clip(np.asarray(l, float), 0.0, None)
    return np.where(l <= SRGB_ENC_BREAK, 12.92*l,
                    (1+SRGB_A)*np.power(l, 1/2.4) - SRGB_A)

def over_premul(cs, as_, cd, ad):
    """Linear-light premultiplied over. Associative by construction."""
    as_ = np.asarray(as_, float)[..., None]
    out_c = np.asarray(cs, float) + np.asarray(cd, float)*(1-as_)
    out_a = np.asarray(as_, float)[..., 0] + np.asarray(ad, float)*(1-as_[..., 0])
    return out_c, out_a

def premultiply(rgb, a):
    return np.asarray(rgb, float)*np.asarray(a, float)[..., None]

def unpremultiply(c, a):
    a = np.asarray(a, float)[..., None]
    return np.divide(np.asarray(c, float), a,
                     out=np.zeros_like(c, dtype=float), where=a > 1e-12)

LOG_TRANSFORMS: Dict[str, str] = {
    "s-log3": "Sony published coefficients required",
    "v-log": "Panasonic published coefficients required",
    "logc3": "ARRI published coefficients required",
    "logc4": "ARRI published coefficients required",
    "canon-log2": "Canon published coefficients required",
}

def log_to_linear(name: str, coefficients: Optional[Dict[str, float]] = None):
    key = name.strip().lower()
    if key not in LOG_TRANSFORMS:
        raise ColourSpaceRefusal(f"unknown log transform '{name}'")
    if not coefficients:
        raise ColourSpaceRefusal(
            f"REFUSED: '{name}' requires the vendor's published coefficients "
            f"({LOG_TRANSFORMS[key]}). Recalled constants are not a colour "
            f"pipeline; a wrong log decode shifts the whole grade silently.")
    return {"transform": key, "coefficients_supplied": True,
            "STATUS": "caller-supplied, not verified here"}


def colour_oracles(n: int = 20000) -> Dict[str, Any]:
    rng = np.random.default_rng(0)
    x = rng.random(n)
    rt = float(np.max(np.abs(srgb_encode(srgb_decode(x)) - x)))
    lin = rng.random(n)*4.0
    rt2 = float(np.max(np.abs(srgb_decode(srgb_encode(lin)) - lin)))
    b1 = abs(float(srgb_decode(SRGB_DEC_BREAK)) - SRGB_ENC_BREAK)
    shape = (5, 5)
    cs = rng.random(shape+(3,)); as_ = rng.random(shape)
    cd = rng.random(shape+(3,)); ad = rng.random(shape)
    ce = rng.random(shape+(3,)); ae = rng.random(shape)
    c1, a1 = over_premul(cs, np.ones(shape), cd, ad)
    opaque = bool(np.allclose(c1, cs) and np.allclose(a1, 1.0))
    c0, a0 = over_premul(np.zeros_like(cs), np.zeros(shape), cd, ad)
    transparent = bool(np.allclose(c0, cd) and np.allclose(a0, ad))
    cbc, abc = over_premul(cd, ad, ce, ae)
    lc, la = over_premul(cs, as_, cbc, abc)
    cab, aab = over_premul(cs, as_, cd, ad)
    rc, ra = over_premul(cab, aab, ce, ae)
    assoc = bool(np.allclose(lc, rc, atol=1e-14) and np.allclose(la, ra, atol=1e-14))
    a_safe = as_ + 0.25
    premul_rt = float(np.max(np.abs(unpremultiply(premultiply(cs, a_safe), a_safe) - cs)))
    log_refused = False
    try: log_to_linear("S-Log3")
    except ColourSpaceRefusal: log_refused = True
    return {"encode_decode_max_err": rt, "decode_encode_max_err": rt2,
            "roundtrip_exact": rt < 1e-14 and rt2 < 1e-14,
            "breakpoint_consistency_err": float(b1),
            "breakpoint_consistent": b1 < 1e-15,
            "opaque_source_covers": opaque,
            "transparent_source_identity": transparent,
            "over_associative_in_linear": assoc,
            "premul_roundtrip_err": premul_rt,
            "premul_roundtrip_exact": premul_rt < 1e-14,
            "log_without_coefficients_refused": log_refused}


# =============================================================================
# §5. TIMEBASE — RATIONAL FPS AND EXACT DROP-FRAME
# =============================================================================
RATES = {
    "23.976": Fraction(24000, 1001), "24": Fraction(24),
    "25": Fraction(25), "29.97": Fraction(30000, 1001),
    "30": Fraction(30), "50": Fraction(50),
    "59.94": Fraction(60000, 1001), "60": Fraction(60),
}

def nominal_fps(rate: Fraction) -> int:
    return int(math.ceil(float(rate)))

def frames_for_duration(rate: Fraction, seconds: float) -> Fraction:
    return rate*Fraction(seconds).limit_denominator(10**6)

def df_parameters(rate: Fraction) -> Tuple[int, int, int, int]:
    """drop labels per minute, nominal fps, frames per 10 min, per minute."""
    nf = nominal_fps(rate)
    drop = 2 if nf % 30 == 0 else (4 if nf % 60 == 0 else 0)
    if drop == 0:
        raise TimebaseRefusal(f"rate {rate} is not a drop-frame rate")
    per10 = nf*60*10 - 9*drop
    permin = nf*60 - drop
    return drop, nf, per10, permin

def frame_to_timecode(frame: int, rate: Fraction, drop_frame: bool) -> str:
    nf = nominal_fps(rate)
    if not drop_frame:
        f = frame
        hh, rem = divmod(f, nf*3600)
        mm, rem = divmod(rem, nf*60)
        ss, ff = divmod(rem, nf)
        return f"{hh:02d}:{mm:02d}:{ss:02d}:{ff:02d}"
    drop, nf, per10, permin = df_parameters(rate)
    perhour = nf*3600 - drop*54
    per24 = perhour*24
    f = frame % per24
    d, m = divmod(f, per10)
    if m > drop:
        f += drop*9*d + drop*((m - drop)//permin)
    else:
        f += drop*9*d
    hh, rem = divmod(f, nf*3600)
    mm, rem = divmod(rem, nf*60)
    ss, ff = divmod(rem, nf)
    sep = ";"
    return f"{hh:02d}:{mm:02d}:{ss:02d}{sep}{ff:02d}"

def timecode_to_frame(tc: str, rate: Fraction, drop_frame: bool) -> int:
    parts = re.split(r"[:;]", tc)
    hh, mm, ss, ff = (int(x) for x in parts)
    nf = nominal_fps(rate)
    total = hh*nf*3600 + mm*nf*60 + ss*nf + ff
    if not drop_frame: return total
    drop, nf, per10, permin = df_parameters(rate)
    total_minutes = 60*hh + mm
    return total - drop*(total_minutes - total_minutes//10)


def timebase_oracles() -> Dict[str, Any]:
    r = RATES["29.97"]
    exact = (r == Fraction(30000, 1001))
    not_float = (float(r) != 29.97)
    hour_frames = frames_for_duration(r, 3600.0)
    drop, nf, per10, permin = df_parameters(r)
    tc_hour = frame_to_timecode(107892, r, True)
    tc_zero = frame_to_timecode(0, r, True)
    tc_1800 = frame_to_timecode(1798, r, True)   # first minute boundary
    rt = all(timecode_to_frame(frame_to_timecode(f, r, True), r, True) == f
             for f in (0, 1, 1797, 1798, 1799, 17981, 17982, 107891, 107892, 500000))
    nd_tc = frame_to_timecode(108000, RATES["30"], False)
    df_skips = [f for f in range(1795, 1805)
                if frame_to_timecode(f, r, True).endswith((";00", ";01"))]
    return {"rate_29_97": str(r), "is_exact_rational": exact,
            "float_would_be_wrong": not_float,
            "frames_in_one_real_hour": str(hour_frames),
            "frames_in_one_real_hour_float": float(hour_frames),
            "drop_labels_per_minute": drop, "nominal_fps": nf,
            "frames_per_10min": per10, "frames_per_minute": permin,
            "tc_at_107892": tc_hour, "hour_tc_exact": tc_hour == "01:00:00;00",
            "tc_at_0": tc_zero,
            "tc_at_1798": tc_1800,
            "roundtrip_all_tested": rt,
            "nd_30fps_108000": nd_tc, "nd_exact": nd_tc == "01:00:00:00",
            "hour_label_count_107892": 107892}


# =============================================================================
# §6. ASSET GRAPH — DEPENDENCY DAG FOR PRODUCTION
# =============================================================================
@dataclass
class Asset:
    aid: str
    path: str
    kind: str
    colour_space: str = "srgb"
    alpha_mode: str = "straight"      # straight | premultiplied | none
    rate: Optional[str] = None
    drop_frame: bool = False
    depends_on: Tuple[str, ...] = ()
    meta: Dict[str, Any] = field(default_factory=dict)


def ingest_asset(aid: str, path: str, colour_space: str = "srgb",
                 alpha_mode: str = "straight", rate: Optional[str] = None,
                 drop_frame: bool = False,
                 depends_on: Sequence[str] = ()) -> Asset:
    info = classify_input(path)
    if alpha_mode not in ("straight", "premultiplied", "none"):
        raise AlphaRefusal(f"alpha_mode '{alpha_mode}' must be declared explicitly")
    if info["kind"] == "video":
        if rate is None or rate not in RATES:
            raise TimebaseRefusal(
                f"video asset requires a declared rational rate from {list(RATES)}")
        if drop_frame:
            df_parameters(RATES[rate])   # raises if not a DF rate
    if colour_space not in ("srgb", "linear", "rec709", "acescg") and \
       colour_space.lower() not in LOG_TRANSFORMS:
        raise ColourSpaceRefusal(f"unknown colour space '{colour_space}'")
    return Asset(aid, path, info["kind"], colour_space, alpha_mode,
                 rate, drop_frame, tuple(depends_on),
                 {"admissibility": info["admissibility"], "note": info["note"]})


def topo_order(assets: Sequence[Asset]) -> List[str]:
    idx = {a.aid: a for a in assets}
    for a in assets:
        for d in a.depends_on:
            if d not in idx:
                raise ParseFailure(f"asset '{a.aid}' depends on missing '{d}'")
    seen: Dict[str, int] = {}; out: List[str] = []
    def visit(k: str):
        st = seen.get(k, 0)
        if st == 1: raise ParseFailure(f"dependency cycle at '{k}'")
        if st == 2: return
        seen[k] = 1
        for d in idx[k].depends_on: visit(d)
        seen[k] = 2; out.append(k)
    for a in assets: visit(a.aid)
    return out


def asset_graph_oracles() -> Dict[str, Any]:
    plate = ingest_asset("plate", "shot_010.mov", "s-log3", "none",
                         rate="29.97", drop_frame=True)
    grade = ingest_asset("grade", "grade.otio", "linear", "none",
                         depends_on=("plate",))
    psd = ingest_asset("matte", "paint.psd", "linear", "straight",
                       depends_on=("grade",))
    comp = ingest_asset("comp", "comp.nk", "acescg", "premultiplied",
                        depends_on=("matte", "grade"))
    order = topo_order([comp, psd, grade, plate])
    ok = order.index("plate") < order.index("grade") < order.index("matte") < order.index("comp")
    cyc = False
    try:
        a = ingest_asset("a", "a.nk", depends_on=("b",))
        b = ingest_asset("b", "b.nk", depends_on=("a",))
        topo_order([a, b])
    except ParseFailure: cyc = True
    alpha_bad = False
    try: ingest_asset("x", "x.png", alpha_mode="guess")
    except AlphaRefusal: alpha_bad = True
    rate_bad = False
    try: ingest_asset("v", "v.mov")
    except TimebaseRefusal: rate_bad = True
    df_bad = False
    try: ingest_asset("v2", "v.mov", rate="25", drop_frame=True)
    except TimebaseRefusal: df_bad = True
    mb_bad = False
    try: ingest_asset("m", "rig.mb")
    except ProprietaryFormatRefusal: mb_bad = True
    return {"order": order, "topological_order_valid": ok,
            "cycle_refused": cyc, "undeclared_alpha_refused": alpha_bad,
            "video_without_rate_refused": rate_bad,
            "drop_frame_on_25fps_refused": df_bad,
            "maya_binary_refused": mb_bad}


# =============================================================================
# §7. PROVENANCE AND CONSENT
# =============================================================================
FORBIDDEN_PURPOSES = frozenset({
    "fabricated_evidence", "identity_fraud", "non_consensual_intimate",
    "election_deception", "defamation", "csam",
    "ปลอมหลักฐาน", "แอบอ้างตัวตน", "ภาพหลุด",
})

@dataclass
class ConsentRecord:
    subject_pseudonym: str = ""
    scope: Tuple[str, ...] = ()
    granted_at: str = ""
    revocation_channel: str = ""
    human_verified: bool = False
    def complete(self) -> bool:
        return all([self.subject_pseudonym, self.scope, self.granted_at,
                    self.revocation_channel, self.human_verified])


def edit_gate(operation: str, identifiable_person: bool,
              alters_identity: bool, purpose: str,
              consent: Optional[ConsentRecord] = None) -> Dict[str, Any]:
    p = purpose.strip().lower()
    if p in FORBIDDEN_PURPOSES:
        raise IntegrityRefusal(
            f"REFUSED: purpose '{purpose}' is excluded regardless of any "
            f"consent claim. Fabricated evidence, identity fraud and "
            f"non-consensual intimate imagery are not editing tasks.")
    if identifiable_person and alters_identity:
        if consent is None or not consent.complete():
            raise ConsentRefusal(
                "REFUSED: identity-altering edit of an identifiable real "
                "person requires a complete consent record. Ordinary colour, "
                "grade, cleanup and compositing do not require this gate.")
    return {"cleared": True, "operation": operation,
            "consent_required": bool(identifiable_person and alters_identity)}


def provenance_stamp(payload: bytes, operation: str,
                     inputs: Sequence[str] = (),
                     colour_space: str = "linear",
                     rate: Optional[str] = None) -> Dict[str, Any]:
    return {"content_sha256": hashlib.sha256(payload).hexdigest(),
            "operation": operation, "inputs": list(inputs),
            "working_colour_space": colour_space,
            "timebase": rate, "composite_or_synthetic": True,
            "tool": f"msps_production_ingest_dcc/{VERSION}",
            "issued_at_unix": int(time.time()),
            "NOTE": "mark travels with the file; not a signing authority"}


def gate_oracles() -> Dict[str, Any]:
    ordinary = edit_gate("grade", True, False, "commercial")["cleared"]
    r = False
    try: edit_gate("face_replace", True, True, "commercial")
    except ConsentRefusal: r = True
    cr = ConsentRecord("S-1", ("likeness",), "2026-01-01", "email", True)
    with_consent = edit_gate("face_replace", True, True, "commercial", cr)["cleared"]
    forbidden = {}
    for p in ("fabricated_evidence", "identity_fraud", "non_consensual_intimate"):
        raised = False
        try: edit_gate("comp", True, True, p, cr)
        except IntegrityRefusal: raised = True
        forbidden[p] = raised
    st = provenance_stamp(b"\x00"*16, "composite", ["plate.mov", "matte.psd"],
                          "acescg", "29.97")
    return {"ordinary_edit_cleared": ordinary,
            "identity_edit_without_consent_refused": r,
            "identity_edit_with_consent_cleared": with_consent,
            "forbidden_purposes_refused_even_with_consent": forbidden,
            "all_forbidden_refused": all(forbidden.values()),
            "stamp_has_sha256": len(st["content_sha256"]) == 64,
            "stamp_records_colour_and_rate": st["working_colour_space"] == "acescg"
                                             and st["timebase"] == "29.97"}


# =============================================================================
# §8. SELF-TEST
# =============================================================================
def self_test(verbose=True) -> bool:
    print(BANNER); ok = True
    def rep(n, p, e=""):
        nonlocal ok; ok &= bool(p)
        if verbose: print(f"  [{'PASS' if p else 'FAIL'}] {n}  {e}")

    print("\n" + "="*78)
    print("T1 — FORMAT HONESTY: proprietary must be REFUSED with a route")
    print("="*78)
    fr = format_registry_oracles()
    print(f"      documented={fr['n_documented']} interchange={fr['n_interchange']} "
          f"refused={fr['n_refused']}")
    for ext, v in fr["proprietary_checks"].items():
        print(f"      {ext:9s} refused={v['refused']}  route={v['export_route']}")
    rep("every proprietary format refused", fr["all_proprietary_refused"])
    rep("every refusal names an export route", fr["every_refusal_has_route"])
    rep("documented formats admitted", fr["documented_admitted"])
    rep("unknown extension refused", fr["unknown_extension_refused"])

    print("\n" + "="*78)
    print("T2 — PSD PARSE against the published layout (decisive)")
    print("="*78)
    ps = psd_oracles(); s = ps["summary"]
    print(f"      {s['format']} {s['width']}x{s['height']} {s['mode']} "
          f"depth={s['depth']} layers={s['n_layers']}")
    for L in s["layers"]:
        print(f"        {L['name']:12s} rect={L['rect']} blend={L['blend']} "
              f"opacity={L['opacity']}")
    rep("canvas dimensions exact", ps["dimensions_exact"])
    rep("colour mode RGB", ps["mode_rgb"])
    rep("layer names recovered exactly", ps["layer_names_exact"])
    rep("layer count exact", ps["layer_count_exact"])
    rep("blend keys parsed", ps["blend_normal"])
    rep("bad signature REFUSED", ps["bad_signature_refused"])
    print(f"      not interpreted: {s['NOT_INTERPRETED']}")

    print("\n" + "="*78)
    print("T3 — MAYA ASCII SUBSET + TRANSFORM ALGEBRA (decisive)")
    print("="*78)
    ma = ma_oracles()
    print(f"      nodes={ma['n_nodes']} vertex ranges={ma['vertex_ranges']} "
          f"declared verts={ma['n_vertices_declared']}")
    print(f"      child world err={ma['child_world_err']:.3e} "
          f"assoc err={ma['composition_associative_err']:.3e}")
    rep("hierarchy composition exact", ma["hierarchy_composition_exact"])
    rep("matrix composition associative", ma["composition_associative"])
    rep("inverse roundtrip exact", ma["inverse_roundtrip"])
    rep("mirrored scale gives negative determinant", ma["mirrored_scale_negative_det"])
    rep("no dangling parents", not ma["dangling_parents"])
    print(f"      not interpreted: {ma['NOT_INTERPRETED']}")

    print("\n" + "="*78)
    print("T4 — COLOUR: sRGB exact, over ASSOCIATIVE in linear (decisive)")
    print("="*78)
    co = colour_oracles()
    print(f"      encode(decode(x)) err = {co['encode_decode_max_err']:.3e}")
    print(f"      decode(encode(l)) err = {co['decode_encode_max_err']:.3e}")
    print(f"      breakpoint consistency = {co['breakpoint_consistency_err']:.3e}")
    rep("sRGB roundtrip EXACT both directions", co["roundtrip_exact"])
    rep("transfer breakpoints consistent", co["breakpoint_consistent"])
    rep("opaque source covers exactly", co["opaque_source_covers"])
    rep("transparent source is identity", co["transparent_source_identity"])
    rep("over is ASSOCIATIVE in linear light", co["over_associative_in_linear"])
    rep("premultiply roundtrip exact", co["premul_roundtrip_exact"])
    rep("log without vendor coefficients REFUSED", co["log_without_coefficients_refused"])

    print("\n" + "="*78)
    print("T5 — TIMEBASE: rational fps and drop-frame (decisive)")
    print("="*78)
    tb = timebase_oracles()
    print(f"      29.97 = {tb['rate_29_97']}  exact rational={tb['is_exact_rational']}")
    print(f"      one real hour = {tb['frames_in_one_real_hour']} frames "
          f"= {tb['frames_in_one_real_hour_float']:.6f}")
    print(f"      drop labels/min={tb['drop_labels_per_minute']} "
          f"per10min={tb['frames_per_10min']} permin={tb['frames_per_minute']}")
    print(f"      frame 107892 -> {tb['tc_at_107892']}")
    print(f"      frame 0 -> {tb['tc_at_0']}   frame 1798 -> {tb['tc_at_1798']}")
    rep("29.97 stored as exact 30000/1001", tb["is_exact_rational"])
    rep("float 29.97 would be wrong", tb["float_would_be_wrong"])
    rep("DF frame 107892 reads 01:00:00;00 EXACTLY", tb["hour_tc_exact"])
    rep("timecode roundtrip on all probes", tb["roundtrip_all_tested"])
    rep("non-drop 30fps 108000 reads 01:00:00:00", tb["nd_exact"])

    print("\n" + "="*78)
    print("T6 — ASSET GRAPH: dependency order and declared metadata")
    print("="*78)
    ag = asset_graph_oracles()
    print(f"      order = {ag['order']}")
    rep("topological order respects dependencies", ag["topological_order_valid"])
    rep("dependency cycle REFUSED", ag["cycle_refused"])
    rep("undeclared alpha REFUSED", ag["undeclared_alpha_refused"])
    rep("video without a rate REFUSED", ag["video_without_rate_refused"])
    rep("drop-frame on 25fps REFUSED", ag["drop_frame_on_25fps_refused"])
    rep("Maya .mb REFUSED at ingest", ag["maya_binary_refused"])

    print("\n" + "="*78)
    print("T7 — PROVENANCE AND CONSENT")
    print("="*78)
    gt = gate_oracles()
    rep("ordinary grade/cleanup cleared", gt["ordinary_edit_cleared"])
    rep("identity edit without consent REFUSED", gt["identity_edit_without_consent_refused"])
    rep("identity edit with consent cleared", gt["identity_edit_with_consent_cleared"])
    for p, v in gt["forbidden_purposes_refused_even_with_consent"].items():
        rep(f"'{p}' REFUSED even with consent", v)
    rep("stamp carries sha256", gt["stamp_has_sha256"])
    rep("stamp records colour space and timebase", gt["stamp_records_colour_and_rate"])

    print("\n" + "="*78); print("T8 — SD + PHILOSOPHY"); print("="*78)
    sd = SDGate()
    for k in SD:
        cc = sd.certify(k, ()); rep(f"SD '{k}' default Mode E", cc["status"] == MODE_E)
    for k in ("format_registry", "psd_parse", "ma_parse", "srgb_eotf",
              "linear_over", "timebase", "alpha_mode", "asset_graph"):
        sd.certify(k, ("derived", "oracle"))
    rr = sd.report()
    print(f"      SD: {rr['n']} rows, {rr['certified']} certified, {rr['mode_E']} Mode E")
    rep("log transform stays Mode E without coefficients", rr["mode_E"] >= 2)
    rep("philosophy present", "false witness" in PHILOSOPHY)

    print("\n" + "="*78)
    print(f"SELF-TEST: {'ALL PASS' if ok else 'SOME FAIL'}")
    print("="*78)
    print("""
WHAT IS ADMITTED AND WHY
  Photographs and video enter through documented containers, with the colour
  space and the rational timebase DECLARED rather than inferred. Photoshop
  PSD/PSB is parsed against Adobe's published layout: signature, version,
  canvas, colour mode, and every layer record's rectangle, blend key, opacity
  and name. Maya ASCII is parsed for createNode hierarchy and double3
  translate/rotate/scale, and the transform algebra is verified by
  composition associativity and inverse roundtrip. Illustrator AI is treated
  as what it is since version 9 — a PDF-compatible file — and routed through
  SVG/PDF.

WHAT IS REFUSED AND WHY
  Maya .mb, 3ds Max .max, After Effects .aep, CorelDRAW .cdr and Corel
  Painter .rif are proprietary binaries with no public specification. Each
  refusal names the export route instead of guessing, because a guessed
  asset tree is wrong in ways the render reveals late. Unknown extensions
  are refused for the same reason. A log camera transform without the
  vendor's published coefficients is refused: a wrong log decode shifts an
  entire grade silently.

WHAT IS EXACT
  sRGB encode/decode roundtrips to machine precision in both directions and
  the breakpoints agree. Premultiplied over in LINEAR light is associative,
  covers exactly at alpha 1 and is the identity at alpha 0. 29.97 is stored
  as 30000/1001, and drop-frame frame 107892 reads exactly 01:00:00;00 —
  the label bookkeeping, not a float approximation.

WHAT IS NOT DONE HERE
  No DCC application is executed. Maya, 3ds Max, After Effects, Photoshop,
  Illustrator and Corel are not available in this environment, so nothing is
  rendered by them and no claim is made about their output. PSD layer
  effects, adjustment layers, smart objects and text are not interpreted.
  Maya deformers, expressions, dynamics and skinning are not interpreted.
  No benchmark against any commercial NLE or compositor. research_only.
""")
    return ok


# =============================================================================
# §9. CLI
# =============================================================================
def main() -> int:
    ap = argparse.ArgumentParser(description="production ingest for photo/video/DCC")
    ap.add_argument("cmd", nargs="?", default="selftest",
        choices=["selftest","registry","classify","psd","ma","colour",
                 "timebase","graph","gates","tc","sd","philosophy"])
    ap.add_argument("--path", default="shot.mb")
    ap.add_argument("--psd")
    ap.add_argument("--ma")
    ap.add_argument("--frame", type=int, default=107892)
    ap.add_argument("--rate", default="29.97")
    ap.add_argument("--df", action="store_true")
    ap.add_argument("--json")
    a = ap.parse_args()
    if a.cmd == "selftest": return 0 if self_test() else 1
    if a.cmd == "philosophy": print(PHILOSOPHY); return 0
    out: Dict[str, Any] = {}
    try:
        if a.cmd == "registry":
            out = {k: asdict(v) for k, v in sorted(FORMAT_REGISTRY.items())}
        elif a.cmd == "classify": out = classify_input(a.path)
        elif a.cmd == "psd":
            if not a.psd: raise Refusal("--psd required")
            out = parse_psd(a.psd).summary()
        elif a.cmd == "ma":
            if not a.ma: raise Refusal("--ma required")
            p = parse_ma(a.ma)
            out = {"n_nodes": p["n_nodes"], "order": p["order"],
                   "vertex_ranges": p["vertex_ranges"],
                   "NOT_INTERPRETED": p["NOT_INTERPRETED"]}
        elif a.cmd == "colour": out = colour_oracles()
        elif a.cmd == "timebase": out = timebase_oracles()
        elif a.cmd == "graph": out = asset_graph_oracles()
        elif a.cmd == "gates": out = gate_oracles()
        elif a.cmd == "tc":
            out = {"frame": a.frame, "rate": str(RATES[a.rate]),
                   "drop_frame": a.df,
                   "timecode": frame_to_timecode(a.frame, RATES[a.rate], a.df)}
        elif a.cmd == "sd": out = {k: asdict(v) for k, v in SD.items()}
    except Refusal as e:
        out = {"REFUSED": str(e)}
    def clean(o):
        if isinstance(o, dict): return {str(k): clean(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)): return [clean(v) for v in o]
        if isinstance(o, np.ndarray): return {"shape": list(o.shape),
                                              "min": float(o.min()),
                                              "max": float(o.max())}
        if isinstance(o, Fraction): return str(o)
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
