#!/usr/bin/env python3
"""
pix_osint.py — Photo intelligence for OSINT investigation.

One image in, a structured intelligence report out — built from four layers,
none of which invents facts:

  1. EXIF (local)      — device make/model, GPS, dates, software, lens. When present.
  2. Encoding print    — when EXIF is gone, read the JPEG structure (quantization
                         tables, app markers, quality) to tell an original camera
                         file from one re-encoded by social media / an editor.
  3. AI scene analysis — optional: distinctive elements, location and time clues,
                         each tied to the evidence for it, with what to verify.
                         Works with ANY OpenAI-compatible provider (Gemini,
                         OpenAI, Anthropic, DeepSeek, Mistral, local Ollama…).
                         OFF until you provide a key.
  4. Reverse-search    — pre-filled links + a perceptual hash, to find where else
                         the image appears.

Philosophy: every inference is a LEAD TO VERIFY, never a verdict. AI vision is
confidently wrong often enough that this tool shows the evidence behind each
claim and never presents a guess as a fact. Use it for verification, authorized
investigation, or auditing your own images — not to locate or profile a private
individual. See the README.

Usage:
  python pix_osint.py photo.jpg
  python pix_osint.py photo.jpg --ai                       # scene analysis (default provider)
  python pix_osint.py photo.jpg --ai --provider openai     # pick a provider
  python pix_osint.py photo.jpg --ai --base-url http://localhost:11434/v1 --model llava
  python pix_osint.py photo.jpg --url https://...          # pre-fill reverse-search by URL
  python pix_osint.py --setup                              # choose provider + store key
  python pix_osint.py --list-models --provider mistral     # list a provider's models
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import os
import struct
import sys
import zlib
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Any, Optional

from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich import box

try:
    from PIL import Image, ExifTags
except ImportError:
    print("Pillow is required:  python -m pip install pillow", file=sys.stderr)
    raise

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

console = Console()
HERE = os.path.dirname(os.path.abspath(__file__))

# Any OpenAI-compatible endpoint works (that is nearly every provider today,
# plus local runners). These presets just fill in the base URL, key env vars and
# a default model. Model names change often — set a current VISION-capable model
# with --model, PIXSCOPE_MODEL, or via --list-models. For anything not listed,
# pass --base-url and --model directly.
DEFAULT_PROVIDER = "gemini"
PROVIDERS: dict[str, dict] = {
    "gemini":    {"base": "https://generativelanguage.googleapis.com/v1beta/openai",
                  "keys": ["GEMINI_API_KEY", "GOOGLE_API_KEY"], "model": "gemini-2.5-flash"},
    "openai":    {"base": "https://api.openai.com/v1",
                  "keys": ["OPENAI_API_KEY"], "model": "gpt-4o-mini"},
    "anthropic": {"base": "https://api.anthropic.com/v1",
                  "keys": ["ANTHROPIC_API_KEY"], "model": "claude-3-5-sonnet-latest"},
    "deepseek":  {"base": "https://api.deepseek.com/v1",
                  "keys": ["DEEPSEEK_API_KEY"], "model": "deepseek-chat"},
    "mistral":   {"base": "https://api.mistral.ai/v1",
                  "keys": ["MISTRAL_API_KEY"], "model": "pixtral-12b-2409"},
    "ollama":    {"base": "http://localhost:11434/v1",
                  "keys": ["OLLAMA_API_KEY"], "model": "llama3.2-vision"},
}


# --------------------------------------------------------------------------- #
# 1. EXIF
# --------------------------------------------------------------------------- #
@dataclass
class ExifResult:
    present: bool = False
    make: str = ""
    model: str = ""
    software: str = ""
    lens: str = ""
    datetime: str = ""
    datetime_original: str = ""
    gps: Optional[tuple[float, float]] = None
    gps_altitude: str = ""
    raw: dict[str, Any] = field(default_factory=dict)


def _ratio(v) -> float:
    try:
        if isinstance(v, tuple):
            return v[0] / v[1] if v[1] else 0.0
        return float(v)
    except (TypeError, ZeroDivisionError, ValueError):
        return 0.0


def _gps_decimal(coord, ref) -> Optional[float]:
    try:
        d = _ratio(coord[0]); m = _ratio(coord[1]); s = _ratio(coord[2])
        dec = d + m / 60 + s / 3600
        if ref in ("S", "W"):
            dec = -dec
        return round(dec, 6)
    except (TypeError, IndexError, ValueError):
        return None


def read_exif(path: str) -> ExifResult:
    r = ExifResult()
    try:
        img = Image.open(path)
        exif = img._getexif() if hasattr(img, "_getexif") else None
    except Exception:
        return r
    if not exif:
        return r
    tagmap = {ExifTags.TAGS.get(k, k): v for k, v in exif.items()}
    r.present = True
    r.make = str(tagmap.get("Make", "")).strip("\x00 ").strip()
    r.model = str(tagmap.get("Model", "")).strip("\x00 ").strip()
    r.software = str(tagmap.get("Software", "")).strip("\x00 ").strip()
    r.lens = str(tagmap.get("LensModel", "")).strip("\x00 ").strip()
    r.datetime = str(tagmap.get("DateTime", "")).strip()
    r.datetime_original = str(tagmap.get("DateTimeOriginal", "")).strip()

    gps = tagmap.get("GPSInfo")
    if gps:
        g = {ExifTags.GPSTAGS.get(k, k): v for k, v in gps.items()}
        lat = _gps_decimal(g.get("GPSLatitude"), g.get("GPSLatitudeRef"))
        lon = _gps_decimal(g.get("GPSLongitude"), g.get("GPSLongitudeRef"))
        if lat is not None and lon is not None:
            r.gps = (lat, lon)
        if "GPSAltitude" in g:
            r.gps_altitude = f"{_ratio(g.get('GPSAltitude')):.0f} m"
    r.raw = {k: str(v)[:120] for k, v in tagmap.items()
             if k in ("Make", "Model", "Software", "LensModel", "DateTime",
                      "DateTimeOriginal", "ExposureTime", "FNumber", "ISOSpeedRatings",
                      "FocalLength", "Orientation")}
    return r


# --------------------------------------------------------------------------- #
# 2. Encoding fingerprint (JPEG structure)
# --------------------------------------------------------------------------- #
@dataclass
class FingerprintResult:
    is_jpeg: bool = False
    markers: list[str] = field(default_factory=list)
    quality_estimate: Optional[int] = None
    assessment: str = ""
    confidence: str = ""
    notes: list[str] = field(default_factory=list)


# Standard JPEG (IJG) luminance quantization table — used to estimate quality.
_STD_LUM = [
    16, 11, 10, 16, 24, 40, 51, 61, 12, 12, 14, 19, 26, 58, 60, 55,
    14, 13, 16, 24, 40, 57, 69, 56, 14, 17, 22, 29, 51, 87, 80, 62,
    18, 22, 37, 56, 68, 109, 103, 77, 24, 35, 55, 64, 81, 104, 113, 92,
    49, 64, 78, 87, 103, 121, 120, 101, 72, 92, 95, 98, 112, 100, 103, 99,
]


def _estimate_quality(qtable: list[int]) -> Optional[int]:
    if not qtable or len(qtable) < 64:
        return None
    # Average scaling factor relative to the standard table.
    ratios = [q / s for q, s in zip(qtable[:64], _STD_LUM) if s]
    if not ratios:
        return None
    avg = sum(ratios) / len(ratios)
    # Inverse of the IJG quality->scale mapping (S = avg*100).
    if avg <= 0:
        return 100
    scale = avg * 100
    q = (200 - scale) / 2 if scale <= 100 else 5000 / scale
    return max(1, min(100, round(q)))


_PNG_COLOR = {0: "niveaux de gris", 2: "RGB", 3: "palette", 4: "gris+alpha", 6: "RGBA"}
_COMMON_SCREEN = {(1920, 1080), (1366, 768), (2560, 1440), (3840, 2160), (1536, 864),
                  (1440, 900), (1280, 720), (1600, 900), (2880, 1800), (2560, 1600),
                  (3024, 1964), (3456, 2234), (1170, 2532), (1179, 2556), (1290, 2796)}
# Text-chunk keywords that name a creating tool.
_PNG_TOOL_HINTS = ("greenshot", "sharex", "snipaste", "flameshot", "lightshot",
                   "gnome-screenshot", "spectacle", "snagit", "photoshop", "gimp",
                   "figma", "canva", "screenshot", "snipping", "skitch", "preview")


def _png_fingerprint(data: bytes) -> FingerprintResult:
    r = FingerprintResult()
    r.markers.append("PNG")
    i = 8
    n = len(data)
    w = h = bitdepth = colortype = interlace = None
    texts: dict[str, str] = {}
    dpi = None
    mtime = ""
    while i + 8 <= n:
        length = struct.unpack(">I", data[i:i + 4])[0]
        ctype = data[i + 4:i + 8].decode("latin-1", "replace")
        chunk = data[i + 8:i + 8 + length]
        if ctype == "IHDR" and length >= 13:
            w, h, bitdepth, colortype, _, _, interlace = struct.unpack(">IIBBBBB", chunk[:13])
        elif ctype == "pHYs" and length >= 9:
            ppux, ppuy, unit = struct.unpack(">IIB", chunk[:9])
            if unit == 1 and ppux:
                dpi = round(ppux * 0.0254)
        elif ctype == "tIME" and length >= 7:
            y, mo, d, hh, mm, ss = struct.unpack(">HBBBBB", chunk[:7])
            mtime = f"{y:04d}-{mo:02d}-{d:02d} {hh:02d}:{mm:02d}:{ss:02d}"
        elif ctype == "tEXt":
            kw, _, val = chunk.partition(b"\x00")
            texts[kw.decode("latin-1", "replace")] = val.decode("latin-1", "replace")[:200]
        elif ctype == "iTXt":
            kw, _, rest = chunk.partition(b"\x00")
            try:
                comp_flag = rest[0]
                body = rest[3:].split(b"\x00", 2)[-1]
                val = (zlib.decompress(body) if comp_flag == 1 else body).decode("utf-8", "replace")
                texts[kw.decode("latin-1", "replace")] = val[:200]
            except Exception:
                pass
        elif ctype == "zTXt":
            kw, _, rest = chunk.partition(b"\x00")
            try:
                val = zlib.decompress(rest[1:]).decode("latin-1", "replace")
                texts[kw.decode("latin-1", "replace")] = val[:200]
            except Exception:
                pass
        elif ctype == "IDAT" or ctype == "IEND":
            break
        i += 12 + length

    # Look for a tool signature in text chunks.
    tool = ""
    blob = " ".join(f"{k} {v}" for k, v in texts.items()).lower()
    for hint in _PNG_TOOL_HINTS:
        if hint in blob:
            tool = hint
            break

    if tool:
        r.assessment = f"PNG produit/édité avec un outil identifié (« {tool} » dans les métadonnées)."
        r.confidence = "moyenne"
    elif texts:
        r.assessment = "PNG avec métadonnées textuelles (voir ci-dessous)."
        r.confidence = "faible"
    else:
        r.assessment = ("PNG sans métadonnée — probablement une capture d'écran ou un export « propre ». "
                        "Aucune trace d'appareil : ce format n'en porte pas.")
        r.confidence = "faible"

    if w and h:
        r.notes.append(f"Dimensions : {w}×{h} px · {_PNG_COLOR.get(colortype, '?')} · {bitdepth} bits"
                       + (" · entrelacé" if interlace else ""))
        if (w, h) in _COMMON_SCREEN or (h, w) in _COMMON_SCREEN:
            r.notes.append("Ces dimensions correspondent à une résolution d'écran courante → "
                           "capture d'écran probable.")
    if dpi:
        r.notes.append(f"Résolution déclarée : {dpi} DPI.")
    if mtime:
        r.notes.append(f"Dernière modification (chunk tIME) : {mtime}.")
    for k, v in texts.items():
        r.notes.append(f"Texte PNG « {k} » : {v}")
    r.notes.append("Un PNG ne porte pas d'empreinte d'appareil. Pour une capture d'écran, "
                   "EXIF et empreinte JPEG de la photo d'origine sont perdus — c'est l'analyse "
                   "IA (--ai) qui apporte l'essentiel du renseignement.")
    return r


def fingerprint(path: str, exif: ExifResult) -> FingerprintResult:
    r = FingerprintResult()
    try:
        with open(path, "rb") as fh:
            data = fh.read()
    except OSError:
        return r
    if data[:8] == b"\x89PNG\r\n\x1a\n":
        return _png_fingerprint(data)
    if data[:2] != b"\xff\xd8":
        r.assessment = "Fichier non-JPEG — l'empreinte d'encodage JPEG ne s'applique pas."
        if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
            r.markers.append("WEBP")
        elif data[4:12] in (b"ftypheic", b"ftypheix", b"ftypmif1"):
            r.markers.append("HEIC/HEIF")
        return r
    r.is_jpeg = True

    qtables: list[list[int]] = []
    i = 2
    n = len(data)
    app_markers = set()
    while i < n - 1:
        if data[i] != 0xFF:
            i += 1
            continue
        marker = data[i + 1]
        if marker in (0xD8, 0xD9) or 0xD0 <= marker <= 0xD7:
            i += 2
            continue
        if i + 4 > n:
            break
        seglen = struct.unpack(">H", data[i + 2:i + 4])[0]
        seg = data[i + 4:i + 2 + seglen]
        if marker == 0xE0:
            app_markers.add("JFIF (APP0)")
        elif marker == 0xE1:
            app_markers.add("EXIF/XMP (APP1)")
        elif marker == 0xED:
            app_markers.add("Photoshop IRB (APP13)")
        elif marker == 0xEE:
            app_markers.add("Adobe (APP14)")
        elif 0xE2 <= marker <= 0xEF:
            app_markers.add(f"APP{marker - 0xE0}")
        elif marker == 0xDB:  # DQT
            p = 0
            while p < len(seg):
                pq_tq = seg[p]; p += 1
                prec = pq_tq >> 4
                tbl = []
                for _ in range(64):
                    if prec:
                        tbl.append(struct.unpack(">H", seg[p:p + 2])[0]); p += 2
                    else:
                        tbl.append(seg[p]); p += 1
                qtables.append(tbl)
        elif marker == 0xDA:  # start of scan — stop
            break
        i += 2 + seglen

    r.markers = sorted(app_markers)
    if qtables:
        r.quality_estimate = _estimate_quality(qtables[0])

    # Assessment — honest, evidence-based, probabilistic.
    sw = exif.software.lower()
    known_editors = {"photoshop": "Adobe Photoshop", "lightroom": "Adobe Lightroom",
                     "gimp": "GIMP", "snapseed": "Snapseed", "whatsapp": "WhatsApp",
                     "instagram": "Instagram", "facebook": "Facebook", "picsart": "PicsArt",
                     "ffmpeg": "FFmpeg (frame export)"}
    editor_hit = next((name for key, name in known_editors.items() if key in sw), "")

    if editor_hit:
        r.assessment = f"Traité / ré-enregistré par {editor_hit} (d'après le tag Software)."
        r.confidence = "élevée"
    elif "Adobe (APP14)" in r.markers or "Photoshop IRB (APP13)" in r.markers:
        r.assessment = "Édité ou ré-enregistré dans un logiciel Adobe (marqueurs Adobe présents)."
        r.confidence = "moyenne"
    elif exif.present and (exif.make or exif.model):
        r.assessment = "Probablement un fichier d'origine — make/model EXIF intacts."
        r.confidence = "moyenne"
        r.notes.append(f"Appareil déclaré en EXIF : {exif.make} {exif.model}".strip())
    elif not exif.present and "JFIF (APP0)" in r.markers and "EXIF/XMP (APP1)" not in r.markers:
        r.assessment = ("Ré-encodé, métadonnées strippées — typique des réseaux sociaux ou "
                        "de la messagerie (WhatsApp, Instagram, Facebook, Telegram…).")
        r.confidence = "moyenne"
        r.notes.append("Pas d'EXIF + JFIF seul = la signature habituelle d'un ré-encodage par une plateforme.")
    else:
        r.assessment = "Origine indéterminée à partir du seul encodage."
        r.confidence = "faible"

    # Honnêteté sur la marque depuis les pixels.
    if not (exif.make or exif.model):
        r.notes.append("La MARQUE de l'appareil n'est pas récupérable de façon fiable à partir des "
                       "seuls pixels sans EXIF ; les signaux ci-dessus décrivent le traitement du "
                       "fichier, pas l'appareil.")
    if r.quality_estimate is not None:
        r.notes.append(f"Qualité JPEG estimée ≈ {r.quality_estimate}/100.")
    return r


# --------------------------------------------------------------------------- #
# 3. AI scene analysis (Google Gemini) — optional
# --------------------------------------------------------------------------- #
_AI_PROMPT = (
    "Tu es un analyste OSINT d'image. Analyse cette photo pour une enquête de "
    "VÉRIFICATION. Règles strictes :\n"
    "- Sépare OBSERVATIONS (ce qui est visible) et INFÉRENCES (ce qu'on peut en déduire).\n"
    "- Pour CHAQUE inférence, cite l'indice visuel qui la justifie et donne un niveau de "
    "confiance (faible/moyen/élevé).\n"
    "- N'invente jamais un lieu, une date ou une identité précise. En cas de doute, dis-le.\n"
    "- Termine par 'À VÉRIFIER' : les pistes concrètes à confirmer ailleurs.\n\n"
    "Structure ta réponse :\n"
    "1. ÉLÉMENTS DISTINCTIFS (enseignes, texte, plaques, architecture, véhicules, végétation, objets)\n"
    "2. INDICES DE LIEU (pays/région probable + pourquoi, confiance)\n"
    "3. INDICES DE TEMPS (heure/saison via ombres, lumière, tenues ; confiance)\n"
    "4. AUTRES SIGNAUX (marque d'appareil visible, reflets, etc.)\n"
    "5. À VÉRIFIER\n"
    "Réponds en français, de façon concise et factuelle."
)


@dataclass
class Provider:
    name: str
    base: str
    model: str
    key: str


def resolve_provider(args) -> Provider:
    name = (getattr(args, "provider", None) or os.getenv("PIXSCOPE_PROVIDER")
            or DEFAULT_PROVIDER).lower()
    cfg = PROVIDERS.get(name, {})
    base = (getattr(args, "base_url", None) or os.getenv("PIXSCOPE_BASE_URL")
            or cfg.get("base", "")).rstrip("/")
    model = (getattr(args, "model", None) or os.getenv("PIXSCOPE_MODEL")
             or cfg.get("model", ""))
    key = ""
    for env in cfg.get("keys", []):
        if os.getenv(env):
            key = os.getenv(env); break
    key = key or os.getenv("PIXSCOPE_API_KEY", "")
    return Provider(name=name, base=base, model=model, key=key)


def _image_data_url(path: str) -> Optional[str]:
    """Downscale and encode as a JPEG data URL (keeps token cost low)."""
    try:
        img = Image.open(path).convert("RGB")
        img.thumbnail((1536, 1536))
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=88)
        return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()
    except Exception:
        return None


def ai_scene(path: str, prov: Provider) -> tuple[bool, str]:
    if not prov.base:
        return False, f"fournisseur '{prov.name}' inconnu — utilise --provider ou --base-url"
    if not prov.key and prov.name != "ollama":
        return False, (f"ignorée — pas de clé API pour « {prov.name} » "
                       "(configure-la avec --setup)")
    try:
        import requests
    except ImportError:
        return False, "requests non installé (python -m pip install requests)"
    data_url = _image_data_url(path)
    if not data_url:
        return False, "image illisible"

    url = f"{prov.base}/chat/completions"
    headers = {"Content-Type": "application/json"}
    if prov.key:
        headers["Authorization"] = f"Bearer {prov.key}"
    payload = {
        "model": prov.model,
        "messages": [{"role": "user", "content": [
            {"type": "text", "text": _AI_PROMPT},
            {"type": "image_url", "image_url": {"url": data_url}},
        ]}],
        "temperature": 0.2, "max_tokens": 1200,
    }
    try:
        resp = requests.post(url, json=payload, headers=headers, timeout=90)
        if resp.status_code in (401, 403):
            return False, f"clé API refusée (HTTP {resp.status_code})"
        if resp.status_code == 404:
            return False, (f"modèle '{prov.model}' introuvable chez « {prov.name} » — "
                           "lance --list-models et choisis-en un avec --model")
        resp.raise_for_status()
        data = resp.json()
        msg = (data.get("choices") or [{}])[0].get("message", {})
        content = msg.get("content", "")
        if isinstance(content, list):  # some providers return parts
            content = "".join(p.get("text", "") for p in content if isinstance(p, dict))
        content = (content or "").strip()
        return (True, content) if content else (False, "réponse vide du modèle")
    except requests.RequestException as e:
        return False, f"erreur requête : {e.__class__.__name__}"
    except ValueError:
        return False, "JSON invalide dans la réponse"


def list_models(prov: Provider) -> int:
    if not prov.base:
        console.print(f"[red]Fournisseur '{prov.name}' inconnu.[/red] Utilise --provider ou --base-url.")
        return 1
    if not prov.key and prov.name != "ollama":
        console.print(f"[red]Pas de clé pour « {prov.name} ».[/red] python pix_osint.py --setup")
        return 1
    try:
        import requests
        headers = {"Authorization": f"Bearer {prov.key}"} if prov.key else {}
        resp = requests.get(f"{prov.base}/models", headers=headers, timeout=30)
        resp.raise_for_status()
        models = resp.json().get("data", [])
    except Exception as e:
        console.print(f"[red]Liste indisponible : {e.__class__.__name__}[/red] "
                      "(ce fournisseur n'expose peut-être pas /models — vois sa doc)")
        return 1
    t = Table(box=box.SIMPLE_HEAD, title=f"Modèles disponibles — {prov.name}",
              title_style="bold cyan")
    t.add_column("Modèle (à passer avec --model)", style="cyan")
    for m in models:
        mid = m.get("id") if isinstance(m, dict) else str(m)
        if mid:
            t.add_row(mid)
    console.print(t)
    console.print("[dim]Choisis un modèle qui accepte les IMAGES (vision/multimodal).[/dim]")
    return 0


# --------------------------------------------------------------------------- #
# 4. Reverse-search pivot + perceptual hash
# --------------------------------------------------------------------------- #
def dhash(path: str, size: int = 8) -> str:
    try:
        img = Image.open(path).convert("L").resize((size + 1, size), Image.LANCZOS)
    except Exception:
        return ""
    px = img.tobytes()  # mode "L" → one byte per pixel, row-major
    bits = []
    for row in range(size):
        for col in range(size):
            left = px[row * (size + 1) + col]
            right = px[row * (size + 1) + col + 1]
            bits.append("1" if left > right else "0")
    return f"{int(''.join(bits), 2):0{size * size // 4}x}"


def reverse_links(image_url: Optional[str]) -> dict[str, str]:
    if image_url:
        from urllib.parse import quote
        u = quote(image_url, safe="")
        return {
            "Google Lens": f"https://lens.google.com/uploadbyurl?url={u}",
            "Yandex": f"https://yandex.com/images/search?rpt=imageview&url={u}",
            "Bing": f"https://www.bing.com/images/search?view=detailv2&iss=sbi&q=imgurl:{u}",
            "TinEye": f"https://tineye.com/search?url={u}",
        }
    return {
        "Google Lens": "https://lens.google.com/  (glisser l'image)",
        "Yandex": "https://yandex.com/images/  (icône appareil photo)",
        "Bing Visual": "https://www.bing.com/visualsearch",
        "TinEye": "https://tineye.com/  (déposer le fichier)",
    }


# --------------------------------------------------------------------------- #
# Rendering
# --------------------------------------------------------------------------- #
def render(path: str, exif: ExifResult, fp: FingerprintResult,
           ai_ok: bool, ai_text: str, ai_status: str,
           links: dict[str, str], phash: str, image_url: Optional[str]) -> None:
    console.print()
    console.print(Panel.fit(f"[bold]Pix_Osint — photo intelligence[/bold]\n[dim]{os.path.basename(path)}[/dim]",
                            border_style="cyan"))

    # EXIF
    if exif.present:
        rows = [("Appareil", f"{exif.make} {exif.model}".strip() or "—"),
                ("Objectif", exif.lens or "—"),
                ("Logiciel", exif.software or "—"),
                ("Prise de vue", exif.datetime_original or exif.datetime or "—")]
        if exif.gps:
            lat, lon = exif.gps
            rows.append(("GPS", f"[bold red]{lat}, {lon}[/bold red]  "
                                f"(maps.google.com/?q={lat},{lon})"))
            if exif.gps_altitude:
                rows.append(("Altitude", exif.gps_altitude))
        else:
            rows.append(("GPS", "[dim]aucun[/dim]"))
        t = Table(box=box.SIMPLE_HEAD, title="1 · Métadonnées EXIF", title_style="bold green",
                  show_header=False, expand=True)
        t.add_column("k", style="dim", no_wrap=True); t.add_column("v")
        for k, v in rows:
            t.add_row(k, str(v))
        console.print(t)
    else:
        console.print(Panel("Aucune métadonnée EXIF — strippée, ou jamais présente. "
                            "C'est le cas normal des images venant des réseaux sociaux.",
                            title="1 · Métadonnées EXIF", border_style="yellow", title_align="left"))

    # Fingerprint
    body = f"[bold]{fp.assessment}[/bold]"
    if fp.confidence:
        body += f"   [dim](confiance : {fp.confidence})[/dim]"
    if fp.markers:
        body += f"\n\nMarqueurs : {', '.join(fp.markers)}"
    for note in fp.notes:
        body += f"\n• {note}"
    console.print(Panel(body, title="2 · Empreinte d'encodage", border_style="blue", title_align="left"))

    # AI
    if ai_ok:
        console.print(Panel(ai_text, title="3 · Analyse de scène (IA — pistes à vérifier)",
                            border_style="magenta", title_align="left"))
    else:
        console.print(Panel(f"[dim]{ai_status}[/dim]", title="3 · Analyse de scène (IA)",
                            border_style="dim", title_align="left"))

    # Reverse search
    lines = [f"[dim]{name:<14}[/dim]{dest}" for name, dest in links.items()]
    extra = ("" if image_url else
             "\n[dim]Image locale : dépose le fichier sur ces moteurs. "
             "Passe --url <lien public> pour des liens pré-remplis.[/dim]")
    console.print(Panel("\n".join(lines) + f"\n\n[dim]Empreinte perceptuelle (dHash) : {phash}[/dim]" + extra,
                        title="4 · Recherche inversée", border_style="blue", title_align="left"))
    console.print()


# --------------------------------------------------------------------------- #
# Setup / main
# --------------------------------------------------------------------------- #
def run_setup() -> int:
    path = os.path.join(HERE, ".env")
    existing = {}
    if os.path.exists(path):
        try:
            for line in open(path, encoding="utf-8"):
                if "=" in line and not line.strip().startswith("#"):
                    k, _, v = line.strip().partition("=")
                    existing[k.strip()] = v.strip()
        except OSError:
            pass
    console.print(Panel.fit(
        "[bold]Pix_Osint — fournisseur d'IA (optionnel)[/bold]\n"
        "Nécessaire seulement pour l'analyse de scène (--ai). Entrée pour ignorer.\n"
        f"Fournisseurs : [cyan]{', '.join(PROVIDERS)}[/cyan] (ou un autre via --base-url).",
        border_style="cyan"))
    cur_prov = existing.get("PIXSCOPE_PROVIDER", DEFAULT_PROVIDER)
    console.print(f"Fournisseur [dim]({cur_prov})[/dim] : ", end="")
    try:
        prov = (input().strip() or cur_prov).lower()
        cfg = PROVIDERS.get(prov, {})
        key_env = (cfg.get("keys") or ["PIXSCOPE_API_KEY"])[0]
        cur_key = existing.get(key_env, "")
        shown = (cur_key[:4] + "…") if cur_key else "vide"
        console.print(f"Clé API ({key_env}) [dim]({shown})[/dim] : ", end="")
        key = input().strip()
        default_model = cfg.get("model", "")
        cur_model = existing.get("PIXSCOPE_MODEL", default_model)
        console.print(f"Modèle [dim]({cur_model or 'défaut du fournisseur'})[/dim] : ", end="")
        model = input().strip()
    except (EOFError, KeyboardInterrupt):
        console.print("\n[dim]annulé[/dim]"); return 130

    existing["PIXSCOPE_PROVIDER"] = prov
    if key:
        existing[key_env] = key
    if model:
        existing["PIXSCOPE_MODEL"] = model
    try:
        with open(path, "w", encoding="utf-8") as fh:
            fh.write("# Pix_Osint — local only, never commit.\n")
            for k, v in existing.items():
                fh.write(f"{k}={v}\n")
        os.chmod(path, 0o600)
    except OSError as e:
        console.print(f"[red]Écriture .env impossible : {e}[/red]"); return 1
    console.print(f"[green]✓ Enregistré[/green] (fournisseur : {prov})")
    return 0


def main() -> int:
    p = argparse.ArgumentParser(
        prog="pix_osint.py",
        description="Pix_Osint — photo intelligence pour l'OSINT (EXIF, empreinte, IA, recherche inversée).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__.split("Usage:")[-1])
    p.add_argument("image", nargs="?", help="chemin de l'image à analyser")
    p.add_argument("--ai", action="store_true", help="analyse de scène IA")
    p.add_argument("--provider", help=f"fournisseur d'IA : {', '.join(PROVIDERS)} (défaut {DEFAULT_PROVIDER})")
    p.add_argument("--base-url", help="URL d'un endpoint compatible OpenAI (tout autre fournisseur)")
    p.add_argument("--model", help="modèle (vision) à utiliser ; voir --list-models")
    p.add_argument("--url", help="URL publique de l'image (liens recherche inversée pré-remplis)")
    p.add_argument("--json", metavar="FICHIER", help="exporter le rapport en JSON")
    p.add_argument("--setup", action="store_true", help="configurer le fournisseur et la clé IA")
    p.add_argument("--list-models", action="store_true", help="lister les modèles du fournisseur")
    args = p.parse_args()

    if args.setup:
        return run_setup()
    if args.list_models:
        return list_models(resolve_provider(args))
    if not args.image:
        p.print_help(); return 0
    if not os.path.isfile(args.image):
        console.print(f"[red]Fichier introuvable : {args.image}[/red]"); return 2

    exif = read_exif(args.image)
    fp = fingerprint(args.image, exif)
    phash = dhash(args.image)
    links = reverse_links(args.url)

    ai_ok, ai_payload = (False, "")
    ai_status = "non demandée (ajoute --ai)"
    if args.ai:
        prov = resolve_provider(args)
        ai_ok, ai_payload = ai_scene(args.image, prov)
        ai_status = ai_payload if not ai_ok else ""

    render(args.image, exif, fp, ai_ok, ai_payload if ai_ok else "", ai_status,
           links, phash, args.url)

    if args.json:
        out = {
            "file": os.path.basename(args.image),
            "exif": {"present": exif.present, "make": exif.make, "model": exif.model,
                     "software": exif.software, "lens": exif.lens,
                     "datetime": exif.datetime_original or exif.datetime,
                     "gps": exif.gps, "raw": exif.raw},
            "fingerprint": {"is_jpeg": fp.is_jpeg, "markers": fp.markers,
                            "quality_estimate": fp.quality_estimate,
                            "assessment": fp.assessment, "confidence": fp.confidence,
                            "notes": fp.notes},
            "ai_scene": {"ok": ai_ok, "text": ai_payload if ai_ok else None,
                         "status": None if ai_ok else ai_status},
            "reverse_search": links, "dhash": phash,
        }
        try:
            with open(args.json, "w", encoding="utf-8") as fh:
                json.dump(out, fh, indent=2, ensure_ascii=False, default=str)
            console.print(f"[green]JSON écrit :[/green] {args.json}")
        except OSError as e:
            console.print(f"[yellow]Export JSON impossible : {e}[/yellow]")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        console.print("\n[dim]interrompu[/dim]")
        sys.exit(130)
