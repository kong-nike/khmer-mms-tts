# -*- coding: utf-8 -*-
"""Publication-grade figures for the Khmer MMS-TTS reproducibility study.

Refactored from the Colab notebook ``academic_visualization_template.py`` into
a config-driven, Colab-decoupled module. Every figure reads its input CSV from
``cfg["paths"]["analysis_dir"]`` (or ``cfg["paths"]["subsets_dir"]`` for the
subset summary) and writes PNG + PDF to
``{cfg["project_root"]}/figures/{cfg["subset_id"]}/``.

System prerequisites (install ONCE on a fresh box -- the Colab notebook did
this inline via ``!apt-get``; we deliberately do not shell out from Python so
the module is reproducible and side-effect-free)::

    apt-get update && apt-get install -y \\
        libraqm0 libfribidi0 fonts-noto-core fonts-khmeros

Without ``libraqm0`` the Khmer complex-script shaper is unavailable and Khmer
labels will render as boxes; :func:`check_raqm_support` prints a warning at
style-setup time but does not crash (per the task contract).

Usage::

    python -m khmer_tts.visualize --config s4_19h
    python -m khmer_tts.visualize --config s4_19h --only plot_zipf_law

Config contract (see worklog Task 1):
    cfg["subset_id"]                       -- e.g. "S4_19h"
    cfg["project_root"]                    -- figures write under here
    cfg["paths"]["analysis_dir"]           -- input CSVs (lexical, ipa, word freq)
    cfg["paths"]["subsets_dir"]            -- subset_summary.csv lives here
    cfg["paths"]["output_dir"]             -- TensorBoard logs for loss curves
    cfg["paths"]["word_freq_csv"]          -- word_frequency_<subset>.csv
"""

from __future__ import annotations

import argparse
import glob
import os
import subprocess
import urllib.request
from typing import Any

import matplotlib
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.offsetbox import AnnotationBbox, OffsetImage
from PIL import Image, ImageDraw, ImageFont, features

from .config import add_config_arg, load_config
from .paths import ensure_dirs

# =============================================================================
# DESIGN SYSTEM (Navy #142B6F + Coral #F73838)
# =============================================================================
COLORS_SUBSET = ["#C5D3E8", "#7B9BC5", "#3A5F8A", "#142B6F"]
COLOR_NAVY = "#142B6F"
COLOR_CORAL = "#F73838"
COLOR_CORAL_TINT = "#F8A5A5"
COLOR_TITLE = "#142B6F"
COLOR_SUBTITLE = "#5A6B80"
COLOR_LABEL = "#2C3E50"
COLOR_SPINE = "#A0AEC0"
COLOR_GRID = "#E2E8F0"
COLOR_ANNOTATION = "#142B6F"

FONT_TITLE = 14
FONT_LABEL = 11.5
FONT_TICK = 10.5
FONT_ANNOT = 10
DPI = 600

# Canonical subsets used by the cross-subset comparison plots (fig5 Zipf,
# fig8 phoneme coverage, corpus-scale bars, lexical-diversity lines). Each
# tuple is (short_label, hours_label, subset_id). The configured subset
# (cfg["subset_id"]) governs the single-subset plots (fig6 top words, fig7 top
# phonemes, fig9 loss curves); these four govern the comparison plots.
DEFAULT_SUBSETS = [
    ("S1", "5h", "S1_5h"),
    ("S2", "10h", "S2_10h"),
    ("S3", "15h", "S3_15h"),
    ("S4", "17h", "S4_19h"),
]

# =============================================================================
# FONT DISCOVERY
# =============================================================================
def find_khmer_font():
    """Locate a Khmer-capable TTF via fc-match, then filesystem, then download.

    This three-strategy fallback handles a real cross-platform failure mode:
    Colab, Lightning AI, and local Docker images ship different font packages,
    and fontconfig is not always primed. Do NOT simplify this -- the download
    branch has rescued more than one demo session.
    """
    # Strategy 1: ask fontconfig
    try:
        r = subprocess.run(['fc-match', '-f', '%{file}', ':lang=km'],
                           capture_output=True, text=True, timeout=10)
        p = r.stdout.strip()
        if p and os.path.exists(p) and 'DejaVu' not in p.lower().replace(p.lower(), ''):
            # Accept anything fc-match returns that isn't DejaVu fallback
            if 'DejaVu' not in p:
                print(f"  [OK] fc-match found Khmer font: {p}")
                return p
    except Exception:
        pass

    # Strategy 2: scan common install locations
    candidates = [
        "/usr/share/fonts/truetype/noto/NotoSansKhmer-Regular.ttf",
        "/usr/share/fonts/truetype/noto/NotoSansKhmer.ttf",
        "/usr/share/fonts/opentype/noto/NotoSansKhmer-Regular.otf",
        "/usr/share/fonts/truetype/khmeros/KhmerOS_sys.ttf",
        "/usr/share/fonts/truetype/khmeros/KhmerOS.ttf",
        "/usr/share/fonts/truetype/tlwg/NotoSansKhmer-Regular.ttf",
    ]
    # Also glob-search in case it's hiding somewhere unexpected
    for pattern in ["/usr/share/fonts/**/NotoSansKhmer*.ttf",
                    "/usr/share/fonts/**/*Khmer*.ttf",
                    "/usr/share/fonts/**/*khmer*.ttf"]:
        candidates.extend(glob.glob(pattern, recursive=True))

    for c in candidates:
        if os.path.exists(c):
            print(f"  [OK] Found Khmer font on disk: {c}")
            return c

    # Strategy 3: download the variable font from Google Fonts
    target_dir = "/usr/share/fonts/truetype/khmer"
    os.makedirs(target_dir, exist_ok=True)
    target = os.path.join(target_dir, "NotoSansKhmer-Regular.ttf")
    urls = [
        "https://github.com/google/fonts/raw/main/ofl/notosanskhmer/NotoSansKhmer%5Bwdth%2Cwght%5D.ttf",
        "https://raw.githubusercontent.com/googlefonts/noto-cjk/main/Sans/OTF/Khmer/NotoSansKhmer-Regular.otf",
    ]
    for url in urls:
        try:
            urllib.request.urlretrieve(url, target)
            if os.path.getsize(target) > 10000:
                print(f"  [OK] Downloaded Khmer font -> {target} ({os.path.getsize(target)//1024} KB)")
                subprocess.run(['fc-cache', '-f'], capture_output=True, timeout=30)
                return target
        except Exception as e:
            print(f"  [WARN] Download failed ({url.split('/')[-1][:40]}...): {e}")

    print("  [CRITICAL] No Khmer font available -- Khmer labels will show boxes.")
    return None


def check_raqm_support() -> bool:
    """Print a warning if PIL was compiled without Raqm (HarfBuzz) shaping.

    Raqm is required for correct Khmer cluster rendering (vowel coalescing,
    subjoined consonants). Without it the glyphs are placed individually and
    the result looks broken. We warn but do not crash so the rest of the
    figures (which are mostly Latin/numeric) still render.
    """
    ok = bool(features.check('raqm'))
    print("\n" + "=" * 60)
    if ok:
        print("  [OK] Complex Script Shaping (Raqm/HarfBuzz) is ENABLED.")
    else:
        print("  [WARNING] Raqm is disabled! Khmer may render incorrectly.")
        print("           Install libraqm0 libfribidi0 (apt-get) and rebuild Pillow.")
    print("=" * 60 + "\n")
    return ok


# Module-level cache of discovered font paths + an idempotency flag so
# repeated calls to setup_style() don't re-run font discovery or re-register
# fonts. Set by :func:`setup_style`.
_STYLE_CONFIGURED = False
_KHMER_FONT_PATH: str | None = None
_KHMER_FONT_BOLD_PATH: str | None = None
_DEJAVU_FONT_PATH: str | None = None


def setup_style(cfg: dict[str, Any]) -> tuple[str | None, str]:
    """Configure matplotlib rcParams and register the Khmer font.

    Idempotent: the first call discovers fonts, registers them with
    matplotlib's font manager, sets rcParams, and runs the Raqm diagnostic.
    Subsequent calls are no-ops that just return the cached font paths.

    Returns ``(khmer_font_path, dejavu_font_path)``. ``khmer_font_path`` may be
    ``None`` if discovery failed (callers must handle this -- the rendering
    helpers fall back to DejaVu).
    """
    global _STYLE_CONFIGURED, _KHMER_FONT_PATH, _KHMER_FONT_BOLD_PATH, _DEJAVU_FONT_PATH
    if _STYLE_CONFIGURED:
        return _KHMER_FONT_PATH, _DEJAVU_FONT_PATH  # type: ignore[return-value]

    # --- Font discovery ---
    _KHMER_FONT_PATH = find_khmer_font()
    _KHMER_FONT_BOLD_PATH = _KHMER_FONT_PATH  # variable font -- same file is fine
    _DEJAVU_FONT_PATH = fm.findfont("DejaVu Sans")

    for fpath in [_KHMER_FONT_PATH, _KHMER_FONT_BOLD_PATH]:
        if fpath and os.path.exists(fpath):
            fm.fontManager.addfont(fpath)

    font_list = ["DejaVu Sans"]
    if _KHMER_FONT_PATH:
        font_list.insert(0, "Noto Sans Khmer")
    plt.rcParams["font.sans-serif"] = font_list
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["font.family"] = "sans-serif"

    # --- Diagnostic Check ---
    check_raqm_support()

    _STYLE_CONFIGURED = True
    return _KHMER_FONT_PATH, _DEJAVU_FONT_PATH  # type: ignore[return-value]


# =============================================================================
# PATHS & FIGURES OUTPUT
# =============================================================================
def _figs_dir(cfg: dict[str, Any]) -> str:
    """Figures go under {project_root}/figures/{subset_id}/ (created on demand)."""
    d = os.path.join(cfg["project_root"], "figures", cfg["subset_id"])
    ensure_dirs(d)
    return d


def _analysis_dir(cfg: dict[str, Any]) -> str:
    return cfg["paths"]["analysis_dir"]


def _subsets_dir(cfg: dict[str, Any]) -> str:
    return cfg["paths"]["subsets_dir"]


def _word_freq_path(cfg: dict[str, Any], subset_id: str) -> str:
    """word_frequency_<subset>.csv in analysis_dir (produced by dataset.analyze)."""
    return os.path.join(_analysis_dir(cfg), f"word_frequency_{subset_id}.csv")


def _phoneme_freq_path(cfg: dict[str, Any], subset_id: str) -> str:
    """phoneme_frequency_<subset>.csv in analysis_dir (produced by dataset.analyze).

    Matches the path contract in paths.py (``cfg['paths']['phoneme_freq_csv']``)
    and the on-disk filename written by :func:`khmer_tts.dataset.analyze.compute_phoneme_frequency`.
    """
    return os.path.join(_analysis_dir(cfg), f"phoneme_frequency_{subset_id}.csv")


# =============================================================================
# DATA LOADING & FALLBACKS
# =============================================================================
def _read_csv_safe(path: str) -> pd.DataFrame | None:
    if not os.path.exists(path):
        return None
    try:
        return pd.read_csv(path)
    except Exception as e:
        print(f"  [WARN] Could not read {path}: {e}")
        return None


def _match_subset_row(df: pd.DataFrame, sshort: str):
    if 'subset' not in df.columns:
        return None
    mask = df['subset'].astype(str).str.contains(sshort, na=False, regex=False)
    return df[mask].iloc[0] if mask.any() else None


def _load_corpus_summary(cfg: dict[str, Any]):
    """Load per-subset corpus statistics from the summary CSVs.

    Reads:
      - {subsets_dir}/subset_summary.csv               (clips, hours)
      - {analysis_dir}/lexical_diversity_summary.csv   (tokens, types, ttr, mattr, mtld, hapax)
      - {analysis_dir}/phoneme_frequency_summary.csv   (total/unique phonemes)

    Returns a dict of lists aligned with :data:`DEFAULT_SUBSETS`, or ``None``
    if ALL three summary files are missing (in which case callers should skip
    rather than render with stale demo values).

    The original notebook initialised these lists with hardcoded demo values
    for S1-S4 and overwrote them from CSVs where present. We preserve that
    behaviour so the figure is still rendered when a summary is partially
    populated, but if every summary is absent we return None and the caller
    skips (per the render_all contract).
    """
    subsets = DEFAULT_SUBSETS
    sshort = [s[0] for s in subsets]

    # Hardcoded demo values from the original notebook -- used ONLY to fill
    # gaps when a summary CSV is partially missing. These match the S1-S4
    # corpus sizes so the figures are still meaningful if (e.g.) the lexical
    # summary exists but subset_summary.csv was deleted.
    clips = [3104, 6208, 9295, 10562]
    hours = [5, 10, 15, 17]
    tokens = [57834, 115736, 173701, 197577]
    types = [3397, 4382, 4987, 5192]
    ttr = [0.058, 0.037, 0.028, 0.026]
    mattr = [0.880, 0.879, 0.879, 0.889]
    mtld = [159.261, 159.087, 160.308, 190.059]
    hapax = [1236, 1472, 1580, 1620]
    total_phonemes = [None, None, None, None]
    unique_phonemes = [None, None, None, None]

    df_ss = _read_csv_safe(os.path.join(_subsets_dir(cfg), "subset_summary.csv"))
    df_ld = _read_csv_safe(os.path.join(_analysis_dir(cfg), "lexical_diversity_summary.csv"))
    df_phonemes = _read_csv_safe(os.path.join(_analysis_dir(cfg), "phoneme_frequency_summary.csv"))

    if df_ss is None and df_ld is None and df_phonemes is None:
        return None

    # Map of attribute-name -> mutable list, so the CSV-merge loops below can
    # update lists in place regardless of which summary files are present.
    # (The original notebook used globals()[attr]; we use an explicit dict so
    # the data flow is visible and the function is testable.)
    targets: dict[str, list] = {
        'ttr': ttr, 'mattr': mattr, 'mtld': mtld,
        'types': types, 'tokens': tokens, 'hapax': hapax,
        'total_phonemes': total_phonemes, 'unique_phonemes': unique_phonemes,
    }

    if df_ss is not None:
        for i, s in enumerate(sshort):
            r = _match_subset_row(df_ss, s)
            if r is not None:
                if 'clips' in df_ss.columns and pd.notna(r.get('clips')):
                    clips[i] = int(r['clips'])
                if 'hours' in df_ss.columns and pd.notna(r.get('hours')):
                    hours[i] = round(float(r['hours']))

    if df_ld is not None:
        col_lower = {c.lower(): c for c in df_ld.columns}
        colmap = {'ttr': 'ttr', 'mattr': 'mattr', 'mtld': 'mtld',
                  'unique_words': 'types', 'types': 'types',
                  'total_words': 'tokens', 'tokens': 'tokens',
                  'hapax': 'hapax'}
        for i, s in enumerate(sshort):
            r = _match_subset_row(df_ld, s)
            if r is not None:
                for key, attr in colmap.items():
                    if key in col_lower and pd.notna(r[col_lower[key]]):
                        v = float(r[col_lower[key]])
                        targets[attr][i] = v if attr in ('ttr', 'mattr', 'mtld') else int(v)

    if df_phonemes is not None:
        col_lower = {c.lower(): c for c in df_phonemes.columns}
        for i, s in enumerate(sshort):
            r = _match_subset_row(df_phonemes, s)
            if r is not None:
                for key, attr in [('total_phonemes', 'total_phonemes'),
                                  ('unique_phonemes', 'unique_phonemes')]:
                    if key in col_lower and pd.notna(r[col_lower[key]]):
                        targets[attr][i] = int(r[col_lower[key]])

    # Fill remaining phoneme gaps with estimates (preserves original behaviour).
    for i in range(len(subsets)):
        if total_phonemes[i] is None:
            total_phonemes[i] = int(tokens[i] * 3.4)
        if unique_phonemes[i] is None:
            unique_phonemes[i] = [33, 36, 37, 38][i]

    return {
        "subsets": subsets,
        "subset_short": sshort,
        "subset_labels": [f"{s[0]} ({s[1]})" for s in subsets],
        "subset_suffixes": [s[2] for s in subsets],
        "clips": clips,
        "hours": hours,
        "tokens": tokens,
        "types": types,
        "ttr": ttr,
        "mattr": mattr,
        "mtld": mtld,
        "hapax": hapax,
        "total_phonemes": total_phonemes,
        "unique_phonemes": unique_phonemes,
    }


# =============================================================================
# UNIFIED HIGH-RES TEXT SHAPING HELPER (with real fallback)
# =============================================================================
_font_cache: dict[tuple, ImageFont.FreeTypeFont] = {}


def _get_cached_font(font_path: str | None, size: int = 18, use_raqm: bool = True):
    """Get a cached PIL font. Falls back to DejaVu (NOT the same broken path)."""
    dejavu = _DEJAVU_FONT_PATH or fm.findfont("DejaVu Sans")
    # If the requested path doesn't exist, switch to DejaVu immediately
    if font_path is None or not os.path.exists(font_path):
        if font_path is not None:
            print(f"  [WARN] Font not found: {font_path} -- using DejaVu fallback")
        font_path = dejavu
    key = (font_path, size, use_raqm)
    if key not in _font_cache:
        try:
            if use_raqm:
                _font_cache[key] = ImageFont.truetype(
                    font_path, size, layout_engine=ImageFont.Layout.RAQM)
            else:
                _font_cache[key] = ImageFont.truetype(font_path, size)
        except (OSError, Exception) as e:
            # CRITICAL FIX: fall back to a DIFFERENT font, not retry the same one
            print(f"  [WARN] Could not load {font_path} ({e}) -- using DejaVu")
            try:
                _font_cache[key] = ImageFont.truetype(dejavu, size)
            except Exception:
                # Last resort: PIL default
                _font_cache[key] = ImageFont.load_default()  # type: ignore[assignment]
    return _font_cache[key]


def render_text_image(text, font_path=None, font_size=18, color=(20, 43, 111),
                      padding=(4, 2), scale=3, use_raqm=True):
    """Render ``text`` to a transparent RGBA PIL image at ``scale``x resolution.

    Used by fig6/fig7 to place high-quality Khmer/IPA labels onto bar charts
    via :class:`AnnotationBbox` + :class:`OffsetImage` (matplotlib's own text
    rendering cannot shape Khmer clusters correctly).
    """
    if font_path is None:
        font_path = _KHMER_FONT_PATH if _KHMER_FONT_PATH else (_DEJAVU_FONT_PATH or fm.findfont("DejaVu Sans"))
    font = _get_cached_font(font_path, font_size * scale, use_raqm=use_raqm)
    bbox = font.getbbox(text)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    pw, ph = padding
    img = Image.new("RGBA", (tw + pw * 2 * scale, th + ph * 2 * scale), (255, 255, 255, 0))
    draw = ImageDraw.Draw(img)
    draw.text((pw * scale - bbox[0], ph * scale - bbox[1]), text, font=font, fill=(*color, 255))
    return img


# =============================================================================
# SHARED STYLING HELPERS
# =============================================================================
def style_axis(ax, title=None, xlabel=None, ylabel=None):
    if title:
        ax.set_title(title, fontsize=FONT_TITLE, fontweight="bold", pad=14, color=COLOR_TITLE)
    if xlabel:
        ax.set_xlabel(xlabel, fontsize=FONT_LABEL, fontweight="medium", labelpad=8, color=COLOR_LABEL)
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=FONT_LABEL, fontweight="medium", labelpad=8, color=COLOR_LABEL)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(COLOR_SPINE)
    ax.spines["bottom"].set_color(COLOR_SPINE)
    ax.tick_params(colors=COLOR_SPINE, labelsize=FONT_TICK)
    ax.grid(axis="y", color=COLOR_GRID, linestyle="--", linewidth=0.8, zorder=0)


def _save_fig(cfg: dict[str, Any], fig, filename: str, pad_inches: float = 0.35):
    """Save ``fig`` as both PNG (high-DPI) and PDF to the figures dir.

    PNG is for slides/web; PDF is for camera-ready LaTeX inclusion. Replaces
    the notebook's ``plt.show()`` (a Colab inline-display call) with
    ``plt.close(fig)`` so memory is released in headless runs.
    """
    figs_dir = _figs_dir(cfg)
    png_path = os.path.join(figs_dir, filename)
    pdf_path = os.path.join(figs_dir, filename.replace(".png", ".pdf"))
    fig.savefig(png_path, dpi=DPI, bbox_inches="tight", facecolor="white",
                edgecolor="none", pad_inches=pad_inches)
    fig.savefig(pdf_path, bbox_inches="tight", facecolor="white",
                edgecolor="none", pad_inches=pad_inches)
    plt.close(fig)
    print(f"  [OK] Saved {filename} + .pdf ({os.path.getsize(png_path) // 1024} KB)")


# =============================================================================
# FIGURES 1A - 1D: corpus scale (clips / hours / tokens / types)
# =============================================================================
def plot_corpus_clips(cfg: dict[str, Any]) -> bool:
    """Audio Clips Across Subsets (bar chart)."""
    setup_style(cfg)
    data = _load_corpus_summary(cfg)
    if data is None:
        print("  [skip] plot_corpus_clips: subset_summary.csv / lexical_diversity_summary.csv not found")
        return False
    subset_short, clips = data["subset_short"], data["clips"]
    fig, ax = plt.subplots(figsize=(7.5, 5), constrained_layout=True)
    bars = ax.bar(subset_short, clips, color=COLORS_SUBSET, edgecolor="white",
                  linewidth=1.2, width=0.55, zorder=3)
    style_axis(ax, title="Audio Clips Across Subsets", xlabel="Subset", ylabel="Clip Count")
    ax.bar_label(bars, fmt="{:.0f}", padding=5, fontsize=FONT_ANNOT,
                 fontweight="bold", color=COLOR_ANNOTATION, zorder=4)
    ax.set_ylim(0, max(clips) * 1.25)
    _save_fig(cfg, fig, "fig_corpus_clips.png")
    return True


def plot_corpus_hours(cfg: dict[str, Any]) -> bool:
    """Audio Hours Across Subsets (bar chart)."""
    setup_style(cfg)
    data = _load_corpus_summary(cfg)
    if data is None:
        print("  [skip] plot_corpus_hours: summary CSVs not found")
        return False
    subset_short, hours = data["subset_short"], data["hours"]
    fig, ax = plt.subplots(figsize=(7.5, 5), constrained_layout=True)
    bars = ax.bar(subset_short, hours, color=COLORS_SUBSET, edgecolor="white",
                  linewidth=1.2, width=0.55, zorder=3)
    style_axis(ax, title="Audio Hours Across Subsets", xlabel="Subset", ylabel="Hours")
    ax.bar_label(bars, fmt="{:.0f}", padding=5, fontsize=FONT_ANNOT,
                 fontweight="bold", color=COLOR_ANNOTATION, zorder=4)
    ax.set_ylim(0, max(hours) * 1.25)
    _save_fig(cfg, fig, "fig_corpus_hours.png")
    return True


def plot_corpus_tokens(cfg: dict[str, Any]) -> bool:
    """Word Tokens Across Subsets (bar chart)."""
    setup_style(cfg)
    data = _load_corpus_summary(cfg)
    if data is None:
        print("  [skip] plot_corpus_tokens: summary CSVs not found")
        return False
    subset_short, tokens = data["subset_short"], data["tokens"]
    fig, ax = plt.subplots(figsize=(7.5, 5), constrained_layout=True)
    bars = ax.bar(subset_short, tokens, color=COLORS_SUBSET, edgecolor="white",
                  linewidth=1.2, width=0.55, zorder=3)
    style_axis(ax, title="Word Tokens Across Subsets", xlabel="Subset", ylabel="Token Count")
    ax.bar_label(bars, fmt="{:,.0f}", padding=5, fontsize=FONT_ANNOT,
                 fontweight="bold", color=COLOR_ANNOTATION, zorder=4)
    ax.set_ylim(0, max(tokens) * 1.25)
    _save_fig(cfg, fig, "fig_corpus_tokens.png")
    return True


def plot_corpus_types(cfg: dict[str, Any]) -> bool:
    """Unique Word Types Across Subsets (bar chart)."""
    setup_style(cfg)
    data = _load_corpus_summary(cfg)
    if data is None:
        print("  [skip] plot_corpus_types: summary CSVs not found")
        return False
    subset_short, types = data["subset_short"], data["types"]
    fig, ax = plt.subplots(figsize=(7.5, 5), constrained_layout=True)
    bars = ax.bar(subset_short, types, color=COLORS_SUBSET, edgecolor="white",
                  linewidth=1.2, width=0.55, zorder=3)
    style_axis(ax, title="Unique Word Types Across Subsets", xlabel="Subset", ylabel="Type Count")
    ax.bar_label(bars, fmt="{:,.0f}", padding=5, fontsize=FONT_ANNOT,
                 fontweight="bold", color=COLOR_ANNOTATION, zorder=4)
    ax.set_ylim(0, max(types) * 1.25)
    _save_fig(cfg, fig, "fig_corpus_types.png")
    return True


# =============================================================================
# FIGURES 2A - 2C: lexical diversity (TTR / MATTR / MTLD)
# =============================================================================
def plot_lexical_ttr(cfg: dict[str, Any]) -> bool:
    """TTR (Type-Token Ratio) Across Subsets (line + fill)."""
    setup_style(cfg)
    data = _load_corpus_summary(cfg)
    if data is None:
        print("  [skip] plot_lexical_ttr: summary CSVs not found")
        return False
    subset_short, ttr = data["subset_short"], data["ttr"]
    fig, ax = plt.subplots(figsize=(7.5, 5), constrained_layout=True)
    ax.plot(subset_short, ttr, marker="o", color="#3A5F8A", linewidth=2.5,
            markersize=11, markeredgecolor="white", markeredgewidth=2.5, zorder=3)
    ax.fill_between(subset_short, ttr, alpha=0.08, color="#3A5F8A", zorder=1)
    for i, v in enumerate(ttr):
        ax.annotate(f"{v:.3f}", (subset_short[i], v), textcoords="offset points",
                    xytext=(0, 14), ha="center", fontsize=10, fontweight="bold",
                    color=COLOR_ANNOTATION, zorder=4)
    style_axis(ax, title="TTR (Type-Token Ratio) Across Subsets", xlabel="Subset", ylabel="TTR Score")
    pad = (max(ttr) - min(ttr)) * 0.3 if max(ttr) != min(ttr) else max(ttr) * 0.15
    ax.set_ylim(min(ttr) - pad * 0.5, max(ttr) + pad)
    _save_fig(cfg, fig, "fig_lexical_ttr.png")
    return True


def plot_lexical_mattr(cfg: dict[str, Any]) -> bool:
    """MATTR-50 (Moving-Average TTR) Across Subsets (line + fill)."""
    setup_style(cfg)
    data = _load_corpus_summary(cfg)
    if data is None:
        print("  [skip] plot_lexical_mattr: summary CSVs not found")
        return False
    subset_short, mattr = data["subset_short"], data["mattr"]
    fig, ax = plt.subplots(figsize=(7.5, 5), constrained_layout=True)
    ax.plot(subset_short, mattr, marker="s", color="#7B9BC5", linewidth=2.5,
            markersize=11, markeredgecolor="white", markeredgewidth=2.5, zorder=3)
    ax.fill_between(subset_short, mattr, alpha=0.08, color="#7B9BC5", zorder=1)
    for i, v in enumerate(mattr):
        ax.annotate(f"{v:.3f}", (subset_short[i], v), textcoords="offset points",
                    xytext=(0, 14), ha="center", fontsize=10, fontweight="bold",
                    color=COLOR_ANNOTATION, zorder=4)
    style_axis(ax, title="MATTR-50 (Moving-Average TTR) Across Subsets",
               xlabel="Subset", ylabel="MATTR Score")
    pad = (max(mattr) - min(mattr)) * 0.3 if max(mattr) != min(mattr) else max(mattr) * 0.15
    ax.set_ylim(min(mattr) - pad * 0.5, max(mattr) + pad)
    _save_fig(cfg, fig, "fig_lexical_mattr.png")
    return True


def plot_lexical_mtld(cfg: dict[str, Any]) -> bool:
    """MTLD (Measure of Textual Lexical Diversity) Across Subsets (line + fill)."""
    setup_style(cfg)
    data = _load_corpus_summary(cfg)
    if data is None:
        print("  [skip] plot_lexical_mtld: summary CSVs not found")
        return False
    subset_short, mtld = data["subset_short"], data["mtld"]
    fig, ax = plt.subplots(figsize=(7.5, 5), constrained_layout=True)
    ax.plot(subset_short, mtld, marker="^", color=COLOR_NAVY, linewidth=2.5,
            markersize=11, markeredgecolor="white", markeredgewidth=2.5, zorder=3)
    ax.fill_between(subset_short, mtld, alpha=0.08, color=COLOR_NAVY, zorder=1)
    for i, v in enumerate(mtld):
        ax.annotate(f"{v:.1f}", (subset_short[i], v), textcoords="offset points",
                    xytext=(0, 14), ha="center", fontsize=10, fontweight="bold",
                    color=COLOR_ANNOTATION, zorder=4)
    style_axis(ax, title="MTLD (Measure of Textual LD) Across Subsets",
               xlabel="Subset", ylabel="MTLD Score")
    pad = (max(mtld) - min(mtld)) * 0.3 if max(mtld) != min(mtld) else max(mtld) * 0.15
    ax.set_ylim(min(mtld) - pad * 0.5, max(mtld) + pad)
    _save_fig(cfg, fig, "fig_lexical_mtld.png")
    return True


# =============================================================================
# FIGURE 3: Hapax Legomena
# =============================================================================
def plot_hapax_legomena(cfg: dict[str, Any]) -> bool:
    """Hapax Legomena Across Subsets (bar chart)."""
    setup_style(cfg)
    data = _load_corpus_summary(cfg)
    if data is None:
        print("  [skip] plot_hapax_legomena: summary CSVs not found")
        return False
    subset_short, hapax = data["subset_short"], data["hapax"]
    fig, ax = plt.subplots(figsize=(8.5, 5.5), constrained_layout=True)
    bars = ax.bar(subset_short, hapax, color=COLORS_SUBSET, edgecolor="white",
                  linewidth=1.2, width=0.6, zorder=3)
    style_axis(ax, title="Hapax Legomena Across Subsets", xlabel="Subset", ylabel="Hapax Count")
    ax.bar_label(bars, fmt="{:.0f}", padding=5, fontsize=FONT_ANNOT,
                 fontweight="bold", color=COLOR_ANNOTATION, zorder=4)
    ax.set_ylim(0, max(hapax) * 1.25)
    _save_fig(cfg, fig, "fig_hapax_legomena.png")
    return True


# =============================================================================
# FIGURE 4: Vocabulary Growth
# =============================================================================
def plot_vocabulary_growth(cfg: dict[str, Any]) -> bool:
    """Vocabulary Growth: Tokens vs Types with Herdan's Law reference curve."""
    setup_style(cfg)
    data = _load_corpus_summary(cfg)
    if data is None:
        print("  [skip] plot_vocabulary_growth: summary CSVs not found")
        return False
    subset_short, tokens, types = data["subset_short"], data["tokens"], data["types"]
    fig, ax = plt.subplots(figsize=(9, 6), constrained_layout=True)
    for i, (t, ty) in enumerate(zip(tokens, types)):
        ax.scatter(t, ty, s=220, c=COLORS_SUBSET[i], edgecolors="white",
                   linewidth=2, zorder=4)
        ax.annotate(f"{subset_short[i]}\n({t:,} -> {ty:,})", (t, ty),
                    textcoords="offset points", xytext=(14, -6), fontsize=9.5,
                    fontweight="bold", color=COLOR_ANNOTATION, zorder=5)
    ax.plot(tokens, types, color=COLOR_NAVY, linewidth=1.5, alpha=0.4,
            zorder=2, linestyle="--")
    k = types[0] / np.sqrt(tokens[0])
    x_ref = np.linspace(0, max(tokens) * 1.15, 200)
    ax.plot(x_ref, k * np.sqrt(x_ref), color=COLOR_CORAL, alpha=0.7, linewidth=2,
            linestyle="--", label=r"Herdan's Law ($\sqrt{\text{tokens}}$)", zorder=2)
    style_axis(ax, title="Vocabulary Growth: Tokens vs Types",
               xlabel="Total Words (Tokens)", ylabel="Unique Words (Types)")
    ax.legend(loc="lower right", fontsize=10, framealpha=0.95,
              edgecolor=COLOR_SPINE, fancybox=True)
    ax.set_xlim(0, max(tokens) * 1.25)
    ax.set_ylim(0, max(types) * 1.25)
    _save_fig(cfg, fig, "fig_vocabulary_growth.png")
    return True


# =============================================================================
# FIGURE 5: Zipf's Law
# =============================================================================
def plot_zipf_law(cfg: dict[str, Any]) -> bool:
    """Zipf's Law: word frequency distribution per subset on log-log axes.

    Reads ``word_frequency_<subset>.csv`` for each of the canonical subsets.
    Preserves the original notebook's per-subset synthetic-Zipf fallback: if a
    subset's CSV is missing (or unparseable) a synthetic 1/rank curve scaled to
    that subset's token/type counts is drawn instead, with a [WARN] line. The
    figure is only skipped if the matplotlib axes end up empty (defensive).
    """
    setup_style(cfg)
    data = _load_corpus_summary(cfg)
    # We need subset_labels + tokens + types for the synthetic fallback; if the
    # summary is missing we can still attempt the per-subset CSVs.
    if data is not None:
        subset_labels = data["subset_labels"]
        subset_suffixes = data["subset_suffixes"]
        tokens = data["tokens"]
        types = data["types"]
    else:
        subset_labels = [f"{s[0]} ({s[1]})" for s in DEFAULT_SUBSETS]
        subset_suffixes = [s[2] for s in DEFAULT_SUBSETS]
        tokens = [57834, 115736, 173701, 197577]
        types = [3397, 4382, 4987, 5192]

    fig, ax = plt.subplots(figsize=(10, 6), constrained_layout=True)
    plotted_any = False
    for i, label in enumerate(subset_labels):
        path = _word_freq_path(cfg, subset_suffixes[i])
        if os.path.exists(path):
            try:
                counts = pd.read_csv(path)['count'].dropna().astype(int) \
                            .sort_values(ascending=False).tolist()
                ax.loglog(range(1, len(counts) + 1), counts, "-",
                          color=COLORS_SUBSET[i], alpha=0.85, linewidth=2.2,
                          label=label, zorder=3)
                plotted_any = True
                continue
            except Exception:
                pass
        # Synthetic Zipf fallback per subset (preserves original behaviour)
        print(f"  [WARN] {os.path.basename(path)} not found -- synthetic Zipf curve for {label}")
        n_words = min(tokens[i], 5000)
        ranks = np.arange(1, n_words + 1)
        freqs = (types[i] / (ranks ** 1.0)) * (tokens[i] / (types[i] / (ranks ** 1.0)).sum())
        ax.loglog(ranks, freqs, "-", color=COLORS_SUBSET[i], alpha=0.85,
                  linewidth=2.2, label=label, zorder=3)
        plotted_any = True

    if not plotted_any:
        plt.close(fig)
        print("  [skip] plot_zipf_law: no word_frequency_<subset>.csv files found")
        return False

    ref_ranks = np.arange(1, 10000)
    ax.loglog(ref_ranks, 5000 / ref_ranks, color=COLOR_CORAL, linestyle="--",
              alpha=0.6, linewidth=1.8, label="Zipf Ideal (1/rank)", zorder=2)
    style_axis(ax, title="Zipf's Law: Word Frequency Distribution",
               xlabel="Word Rank (Log Scale)", ylabel="Frequency (Log Scale)")
    ax.legend(loc="upper right", fontsize=10, framealpha=0.95,
              edgecolor=COLOR_SPINE, fancybox=True)
    ax.grid(True, color=COLOR_GRID, linestyle="--", linewidth=0.8, which="both", zorder=0)
    _save_fig(cfg, fig, "fig_zipf_law.png")
    return True


# =============================================================================
# FIGURE 6: Top 5 Words (High-Resolution RAQM Render Pipeline)
# =============================================================================
def plot_top_words(cfg: dict[str, Any]) -> bool:
    """Top-5 most frequent words for the configured subset.

    Reads ``word_frequency_<cfg.subset_id>.csv``. The Khmer word labels are
    rendered to high-resolution RGBA images via Pillow + Raqm and placed onto
    the bar chart with :class:`AnnotationBbox` + :class:`OffsetImage` --
    matplotlib's own text renderer cannot shape Khmer consonant clusters
    correctly, so this detour through PIL is required.
    """
    setup_style(cfg)
    subset_id = cfg["subset_id"]
    path = _word_freq_path(cfg, subset_id)
    if not os.path.exists(path):
        print(f"  [skip] plot_top_words: {path} not found")
        return False
    try:
        df = pd.read_csv(path).head(5)
        words = df['word'].astype(str).tolist()
        counts = pd.to_numeric(df['count'], errors='coerce').fillna(0).astype(int).tolist()
    except Exception as e:
        print(f"  [skip] plot_top_words: could not parse {path}: {e}")
        return False

    fig, ax = plt.subplots(figsize=(12, 5), constrained_layout=True)
    n = len(words)
    bars = ax.barh(range(n), counts, color=COLOR_NAVY, edgecolor="white",
                   height=0.60, zorder=3)
    ax.set_yticks(range(n))
    ax.set_yticklabels(["                    "] * n)

    for i, word in enumerate(words):
        # High-resolution Pillow + RAQM shaping configuration
        img = render_text_image(word, font_path=_KHMER_FONT_PATH, font_size=14,
                                color=(20, 43, 111), scale=10, use_raqm=True)
        oi = OffsetImage(img, zoom=0.10, interpolation="none")
        ab = AnnotationBbox(oi, (0, i), xycoords=("axes fraction", "data"),
                            box_alignment=(1.01, 0.5), frameon=False, pad=0)
        ax.add_artist(ab)

    ax.invert_yaxis()
    style_axis(ax, xlabel="Frequency Count")
    ax.set_title(f"Top 5 Most Frequent Words ({subset_id})",
                 fontsize=FONT_TITLE, fontweight="bold", pad=16, color=COLOR_TITLE)
    ax.bar_label(bars, fmt="{:,.0f}", padding=6, fontsize=9.5,
                 color=COLOR_ANNOTATION, zorder=4)
    ax.set_xlim(0, max(counts) * 1.18)
    _save_fig(cfg, fig, "fig_top20_words.png", pad_inches=0.45)
    return True


# =============================================================================
# FIGURE 7: Top 5 Phonemes (Aligned Title & High-Res Pipeline)
# =============================================================================
def plot_top_phonemes(cfg: dict[str, Any]) -> bool:
    """Top-5 most frequent phonemes for the configured subset.

    Reads ``phoneme_frequency_<cfg.subset_id>.csv``. Phoneme labels are Latin/IPA
    so they render fine with DejaVu (Raqm intentionally disabled for speed).
    """
    setup_style(cfg)
    subset_id = cfg["subset_id"]
    path = _phoneme_freq_path(cfg, subset_id)
    if not os.path.exists(path):
        print(f"  [skip] plot_top_phonemes: {path} not found")
        return False
    try:
        df = pd.read_csv(path).head(5)
        phonemes = df['phoneme'].astype(str).tolist()
        counts = pd.to_numeric(df['count'], errors='coerce').fillna(0).astype(int).tolist()
    except Exception as e:
        print(f"  [skip] plot_top_phonemes: could not parse {path}: {e}")
        return False

    fig, ax = plt.subplots(figsize=(12, 5), constrained_layout=True)
    n = len(phonemes)
    bars = ax.barh(range(n), counts, color=COLOR_NAVY, edgecolor="white",
                   height=0.60, zorder=3)
    ax.set_yticks(range(n))
    ax.set_yticklabels(["                    "] * n)

    for i, p in enumerate(phonemes):
        img = render_text_image(p, font_path=_DEJAVU_FONT_PATH, font_size=18,
                                color=(20, 43, 111), scale=10, use_raqm=False)
        oi = OffsetImage(img, zoom=0.10, interpolation="none")
        ab = AnnotationBbox(oi, (0, i), xycoords=("axes fraction", "data"),
                            box_alignment=(1.01, 0.5), frameon=False, pad=0)
        ax.add_artist(ab)

    ax.invert_yaxis()
    # Explicitly matching standard title sizing and padding
    style_axis(ax, xlabel="Phoneme Occurrence Count")
    ax.set_title(f"Top 5 Phonemes in Full Dataset ({subset_id})",
                 fontsize=FONT_TITLE, fontweight="bold", pad=16, color=COLOR_TITLE)

    ax.bar_label(bars, fmt="{:,.0f}", padding=6, fontsize=9.5,
                 color=COLOR_ANNOTATION, zorder=4)
    ax.set_xlim(0, max(counts) * 1.18)
    _save_fig(cfg, fig, "fig_top20_phonemes.png", pad_inches=0.45)
    return True


# =============================================================================
# FIGURE 8: Phoneme Coverage
# =============================================================================
def plot_phoneme_coverage(cfg: dict[str, Any]) -> bool:
    """Phoneme coverage: total vs unique phonemes per subset (twin-axis bars)."""
    setup_style(cfg)
    data = _load_corpus_summary(cfg)
    if data is None:
        print("  [skip] plot_phoneme_coverage: summary CSVs not found")
        return False
    subset_short = data["subset_short"]
    total_phonemes = data["total_phonemes"]
    unique_phonemes = data["unique_phonemes"]
    fig, ax1 = plt.subplots(figsize=(9.5, 6), constrained_layout=True)
    ax2 = ax1.twinx()
    x, width = np.arange(len(subset_short)), 0.35
    bars1 = ax1.bar(x - width / 2, total_phonemes, width,
                    label="Total Phonemes (Weighted)", color=COLOR_NAVY,
                    edgecolor="white", zorder=3)
    bars2 = ax2.bar(x + width / 2, unique_phonemes, width,
                    label="Unique Phonemes (Inventory)", color=COLOR_CORAL,
                    edgecolor="white", zorder=3)
    style_axis(ax1, title="Phoneme Coverage Across Cumulative Subsets",
               xlabel="Subset", ylabel="Total Phonemes Count")
    ax2.set_ylabel("Unique Phonemes Count", fontsize=FONT_LABEL,
                   fontweight="medium", labelpad=8, color=COLOR_CORAL)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_color(COLOR_CORAL)
    ax2.spines["left"].set_visible(False)
    ax2.tick_params(colors=COLOR_CORAL, labelsize=FONT_TICK)
    ax1.bar_label(bars1, fmt="{:,.0f}", padding=4, fontsize=9.5,
                  fontweight="bold", color=COLOR_NAVY)
    ax2.bar_label(bars2, fmt="{:.0f}", padding=4, fontsize=9.5,
                  fontweight="bold", color=COLOR_CORAL)
    ax1.set_xticks(x)
    ax1.set_xticklabels(subset_short)
    ax1.set_ylim(0, max(total_phonemes) * 1.28)
    ax2.set_ylim(0, max(unique_phonemes) * 1.35)
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper left", fontsize=10,
               framealpha=0.95, edgecolor=COLOR_SPINE, fancybox=True)
    _save_fig(cfg, fig, "fig_phoneme_coverage.png", pad_inches=0.4)
    return True


# =============================================================================
# FIGURE 9: Training Loss Curves
# =============================================================================
def plot_training_loss_curves(cfg: dict[str, Any]) -> bool:
    """MMS-TTS fine-tuning loss curves from TensorBoard event files.

    Reads ``events.out.tfevents.*`` under ``cfg["paths"]["output_dir"]`` (the
    configured subset's checkpoint dir). If no event files are found the
    figure is skipped -- the original notebook synthesised demo decay curves,
    but for a reproducible module we want real training telemetry or nothing.
    """
    setup_style(cfg)
    log_dir = cfg["paths"]["output_dir"]
    subset_id = cfg["subset_id"]
    metrics = ['train_loss_mel', 'train_loss_kl', 'train_loss_duration',
               'train_loss_gen', 'train_loss_disc']
    combined: dict[str, dict[int, float]] = {m: {} for m in metrics}
    has_real_data = False
    try:
        from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
        event_files = glob.glob(os.path.join(log_dir, "**", "events.out.tfevents.*"), recursive=True)
        if not event_files:
            print(f"  [skip] plot_training_loss_curves: no TensorBoard events under {log_dir}")
            return False
        for d in sorted(set(os.path.dirname(f) for f in event_files)):
            try:
                ea = EventAccumulator(d)
                ea.Reload()
                for m in metrics:
                    if m in ea.Tags().get("scalars", []):
                        for x in ea.Scalars(m):
                            combined[m][x.step] = x.value
                has_real_data = True
            except Exception:
                pass
    except ImportError:
        print("  [skip] plot_training_loss_curves: tensorboard not installed")
        return False

    if not has_real_data:
        print(f"  [skip] plot_training_loss_curves: no scalar tags found under {log_dir}")
        return False

    fig, ax = plt.subplots(figsize=(11, 6.5), constrained_layout=True)
    plot_specs = [
        ("Mel Loss",       'train_loss_mel',      COLOR_NAVY,       "-",  2.5),
        ("KL Divergence",  'train_loss_kl',       "#3A5F8A",        "-",  2.0),
        ("Duration Loss",  'train_loss_duration', "#7B9BC5",        "-",  2.0),
        ("Generator Loss", 'train_loss_gen',      COLOR_CORAL,      "-",  2.5),
        ("Discriminator",  'train_loss_disc',     COLOR_CORAL_TINT, "--", 1.8),
    ]
    max_x = 100000
    for label, key, color, ls, lw in plot_specs:
        if combined[key]:
            steps, vals = zip(*sorted(combined[key].items()))
            ax.plot(steps, vals, label=label, color=color, linestyle=ls,
                    linewidth=lw, alpha=0.85, zorder=3)
            max_x = max(max_x, max(steps))
    style_axis(ax, title=f"MMS-TTS Fine-Tuning: Training Loss Curves ({subset_id})",
               xlabel="Training Steps", ylabel="Loss Value")
    ax.legend(loc="upper right", fontsize=10, framealpha=0.95,
              edgecolor=COLOR_SPINE, fancybox=True, ncol=2)
    _save_fig(cfg, fig, "fig_training_loss_curves.png")
    return True


# =============================================================================
# RENDER ALL + CLI
# =============================================================================
# Registry of (function_name, callable). Order matches the original notebook's
# execution block. ``render_all`` iterates this; ``--only`` selects by name.
PLOT_FUNCTIONS = [
    ("plot_corpus_clips",          plot_corpus_clips),
    ("plot_corpus_hours",          plot_corpus_hours),
    ("plot_corpus_tokens",         plot_corpus_tokens),
    ("plot_corpus_types",          plot_corpus_types),
    ("plot_lexical_ttr",           plot_lexical_ttr),
    ("plot_lexical_mattr",         plot_lexical_mattr),
    ("plot_lexical_mtld",          plot_lexical_mtld),
    ("plot_hapax_legomena",        plot_hapax_legomena),
    ("plot_vocabulary_growth",     plot_vocabulary_growth),
    ("plot_zipf_law",              plot_zipf_law),
    ("plot_top_words",             plot_top_words),
    ("plot_top_phonemes",          plot_top_phonemes),
    ("plot_phoneme_coverage",      plot_phoneme_coverage),
    ("plot_training_loss_curves",  plot_training_loss_curves),
]


def render_all(cfg: dict[str, Any], only: str | None = None) -> None:
    """Run every plot function, skipping any whose input data is missing.

    Each function returns True on success, False on a deliberate skip. An
    unexpected exception is caught and reported as a skip so a single broken
    figure never aborts the whole batch.
    """
    print("=" * 60)
    print(f"Generating publication figures for subset {cfg['subset_id']}")
    print(f"  analysis_dir: {cfg['paths']['analysis_dir']}")
    print(f"  figures_dir:  {_figs_dir(cfg)}")
    print("=" * 60)

    for name, fn in PLOT_FUNCTIONS:
        if only and name != only:
            continue
        print(f"\n--- {name} ---")
        try:
            ok = fn(cfg)
            if not ok:
                # function already printed a [skip] line
                pass
        except Exception as e:
            print(f"  [skip] {name}: unexpected error: {e}")
            continue

    print("\nDone. Figures written to:", _figs_dir(cfg))


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="khmer_tts.visualize",
        description="Render publication-grade figures for the Khmer MMS-TTS study.",
    )
    add_config_arg(parser)
    parser.add_argument(
        "--only",
        default=None,
        help="Render only the named plot function (e.g. plot_zipf_law). "
             "Default: render all.",
    )
    args = parser.parse_args()
    cfg = load_config(args.config)
    valid_names = {n for n, _ in PLOT_FUNCTIONS}
    if args.only and args.only not in valid_names:
        parser.error(f"--only {args.only!r} not recognised. Valid: {sorted(valid_names)}")
    render_all(cfg, only=args.only)


if __name__ == "__main__":
    main()
