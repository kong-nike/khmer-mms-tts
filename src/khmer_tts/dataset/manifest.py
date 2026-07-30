"""Shared low-level helpers for the Khmer TTS dataset pipeline.

This module is the dependency-free foundation imported by both
:mod:`khmer_tts.dataset.prepare` and :mod:`khmer_tts.dataset.analyze`.
It contains:

  - ``STORY_CODE_MAP``   -- short codes for the 10 story folders in the corpus.
  - ``SUBSET_ORDER``     -- the four cumulative subset ids (S1_5h .. S4_19h).
  - ``MANIFEST_FIELDNAMES`` -- column schema shared by the unified manifest and
    every per-subset CSV (matches Cell 0 / Cell 1 / Cell 2 of the original
    Colab notebook).
  - :func:`get_wav_duration` -- header-only WAV duration reader (no full audio
    load). Faithfully copied from Cell 1.
  - :func:`read_csv_rows`, :func:`write_csv_rows`, :func:`write_dict_csv`,
    :func:`append_summary_row` -- small CSV helpers used by the higher-level
    pipeline stages. These are pure utilities; no domain logic lives here.

Nothing in this module touches Colab, Google Drive, or the filesystem layout
beyond what the caller passes in. All paths come from ``cfg["paths"]`` in the
calling stage.

Reference (prior work in same lab):
  Channa, M. (2025). End-to-End Khmer Text-to-Speech (TTS) Model.
  CADT / IDRI Internship Report. Supervisor: Mr. Pov Phannet.
  Advisor: Ms. Lay Puthineath. Defense: 20 Aug 2025.
"""

from __future__ import annotations

import csv
import os
import struct
from typing import Any, Iterable


# -- STORY CODE MAP (used by all cells) --
# Short codes for the 10 story folders under raw_corpus. Copied verbatim from
# Cell 0 of data_khmer.ipynb. The manifest's `story_code` column uses these.
STORY_CODE_MAP: dict[str, str] = {
    '1-Bopha Cheangmai': 'BC',
    '2-Phuong Mealea': 'PM',
    '3-Snau Chapey 3 Sach': 'SC',
    '4-Purple Doll': 'PD',
    '5-Rolork Boak Ksach': 'RBK',
    '6-Kroypel Tver AThakheat': 'KTA',
    '7-Sarika Somleng Meas': 'SSM',
    '8-Soben Kmean Thnai Bagnchob': 'SB',
    '9-Khe Ronuch': 'KR',
    '11-Koulka 80-20': 'KK',
}

# -- SUBSET ORDER (used by all downstream cells) --
# Only cumulative scale tiers now; the low-diversity axis was removed during
# the methodology review (see alignment review - one independent variable,
# scale, only).
SUBSET_ORDER: list[str] = ['S1_5h', 'S2_10h', 'S3_15h', 'S4_19h']

# -- MANIFEST COLUMN SCHEMA --
# Shared by unified_manifest.csv, shared_val.csv, shared_test.csv, and every
# subset_*.csv. Must stay in sync with Cell 1 / Cell 2 of the original notebook.
MANIFEST_FIELDNAMES: list[str] = [
    'audio_path', 'story_code', 'chapter', 'sub_batch',
    'audio_filename', 'raw_text', 'normalized_text', 'duration_sec',
]


def get_wav_duration(filepath: str) -> float:
    """Return WAV duration in seconds by parsing the header only (no full
    audio load). Returns ``-1.0`` on any parse error or missing ``data``
    chunk.

    Faithfully copied from Cell 1 of data_khmer.ipynb. The original walks the
    RIFF chunk list looking for ``fmt `` (to read ``byte_rate``) and then
    ``data`` (to compute ``chunk_size / byte_rate``). This is dramatically
    cheaper than loading the full waveform through :mod:`librosa` or
    :mod:`soundfile`, which matters when scanning ~10k clips.
    """
    try:
        with open(filepath, 'rb') as f:
            if f.read(4) != b'RIFF':
                return -1.0
            f.read(4)  # overall size (unused)
            if f.read(4) != b'WAVE':
                return -1.0
            # Walk chunks until we find the format chunk.
            while True:
                chunk_id = f.read(4)
                chunk_size = struct.unpack('<I', f.read(4))[0]
                if chunk_id == b'fmt ':
                    fmt_data = f.read(chunk_size)
                    byte_rate = struct.unpack('<I', fmt_data[8:12])[0]
                    break
                else:
                    f.read(chunk_size)
            # Walk chunks until we find the data chunk.
            while True:
                chunk_id = f.read(4)
                chunk_size = struct.unpack('<I', f.read(4))[0]
                if chunk_id == b'data':
                    return round(chunk_size / byte_rate, 3) if byte_rate > 0 else -1.0
                else:
                    f.read(chunk_size)
    except Exception:
        return -1.0


# ---------------------------------------------------------------------------
# Small CSV helpers. These are pure utilities, free of domain logic.
# ---------------------------------------------------------------------------

def read_csv_rows(path: str) -> list[dict[str, str]]:
    """Read a CSV with a header row into a list of dicts.

    Returns an empty list if the file does not exist (callers rely on this
    for the "skip if missing" idempotency guards).
    """
    if not os.path.exists(path):
        return []
    with open(path, 'r', encoding='utf-8', newline='') as f:
        return list(csv.DictReader(f))


def read_csv_rows_strict(path: str) -> list[dict[str, str]]:
    """Read a CSV, raising FileNotFoundError if missing.

    Use this when the caller has already checked existence and wants a hard
    failure if the file vanished between the check and the read.
    """
    with open(path, 'r', encoding='utf-8', newline='') as f:
        return list(csv.DictReader(f))


def write_dict_csv(path: str, fieldnames: list[str],
                   rows: Iterable[dict[str, Any]]) -> int:
    """Write rows (dicts) to ``path`` with the given header. Returns the
    number of data rows written. Creates parent directories as needed.
    """
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    n = 0
    with open(path, 'w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
            n += 1
    return n


def write_rows_csv(path: str, fieldnames: list[str],
                   rows: Iterable[Iterable[Any]]) -> int:
    """Write rows (tuples/lists) to ``path`` with the given header.

    Used for the simple ``metric,value`` style summary CSVs.
    """
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    n = 0
    with open(path, 'w', encoding='utf-8', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(fieldnames)
        for row in rows:
            writer.writerow(row)
            n += 1
    return n


def upsert_summary_row(path: str, fieldnames: list[str],
                       key_field: str, row: dict[str, Any]) -> None:
    """Idempotent merge for cross-subset summary CSVs.

    Reads the existing summary (if any), replaces the single row whose
    ``key_field`` matches ``row[key_field]`` (or appends if absent), and
    writes the file back. This lets a per-subset analyze.py run update the
    shared summary without reprocessing every other subset.

    Rows are persisted in the order: existing rows (with the matching one
    replaced in place), then the new row appended if its key was not found.
    This keeps the file stable across re-runs of the same subset.
    """
    existing = read_csv_rows(path)
    out: list[dict[str, Any]] = []
    replaced = False
    for r in existing:
        if r.get(key_field) == str(row[key_field]):
            out.append({k: row.get(k, '') for k in fieldnames})
            replaced = True
        else:
            # Preserve the existing row's columns, padded to fieldnames.
            out.append({k: r.get(k, '') for k in fieldnames})
    if not replaced:
        out.append({k: row.get(k, '') for k in fieldnames})
    write_dict_csv(path, fieldnames, out)


__all__ = [
    'STORY_CODE_MAP',
    'SUBSET_ORDER',
    'MANIFEST_FIELDNAMES',
    'get_wav_duration',
    'read_csv_rows',
    'read_csv_rows_strict',
    'write_dict_csv',
    'write_rows_csv',
    'upsert_summary_row',
]
