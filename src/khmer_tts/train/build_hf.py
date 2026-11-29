"""Build HuggingFace datasets on disk from the dataset.prepare CSVs.

This module replaces the original reference raw-audio-walking dataset builder
with a thin layer over the CSVs that :mod:`khmer_tts.dataset.prepare` already
produced:

* ``subset_<SUBSET_ID>.csv`` -> training data (read via ``cfg["paths"]["train_csv"]``)
* ``shared_val.csv`` -> validation data (read via ``cfg["paths"]["val_csv"]``)

Both CSVs have columns::

    audio_path, story_code, chapter, sub_batch, audio_filename,
    raw_text, normalized_text, duration_sec

We rename to the column names the training script expects (``audio``, ``text``),
add ``speaker_id=0`` (single-speaker), cast the audio column to HF
``Audio(sampling_rate=16000)``, and save to disk via ``Dataset.save_to_disk``.

IMPORTANT: the training-time validation set is ``shared_val.csv`` (592
utterances), shared across all four subset runs (S1-S4, 5h/10h/15h/17h) for
fair validation-based checkpoint selection, while ``shared_test.csv`` (592
utterances) remains strictly held out for final objective evaluation
(MCD, DTW-aligned STOI, and ECAPA-TDNN SIM).

The validation path is exposed to the patched training script via the
``KHMER_EVAL_PATH`` environment variable (see :mod:`khmer_tts.train.patches`).

CLI::

    python -m khmer_tts.train.build_hf --config s4

:func:`build_datasets` is also called from :mod:`khmer_tts.train.run` when the
train or eval cache is missing, matching the upstream pipeline flow.
"""

from __future__ import annotations

import argparse
import os
from typing import Any

import pandas as pd
from datasets import Audio, Dataset

from khmer_tts.config import add_config_arg, load_config


def csv_to_hf_dataset(csv_path: str, cache_path: str, label: str) -> None:
    """Read a data_khmer.py CSV, build a HF Dataset, save to disk.

    Pipeline (preserved verbatim from the original reference ):

    1. Skip if ``cache_path`` already exists (idempotent).
    2. Raise FileNotFoundError if ``csv_path`` is missing (data_khmer not run).
    3. Load CSV into a DataFrame.
    4. Rename ``audio_path`` -> ``audio``, ``normalized_text`` -> ``text``.
    5. Fill NaN text from ``raw_text`` (defensive fallback).
    6. Drop rows whose text is empty.
    7. Add ``speaker_id = 0`` (single-speaker dataset).
    8. Build HF ``Dataset.from_pandas`` (preserve_index=False).
    9. Cast the ``audio`` column to ``Audio(sampling_rate=16000)``.
    10. ``save_to_disk(cache_path)``.
    """
    if os.path.exists(cache_path):
        print(f" [{label}] cache exists: {cache_path}")
        return
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"{csv_path} not found. Run `make prepare` first.")

    df = pd.read_csv(csv_path)
    print(f" [{label}] loaded {len(df)} rows from {csv_path}")

    # Rename columns to what the training script expects
    df = df.rename(columns={
        "audio_path": "audio",
        "normalized_text": "text",
    })
    # Prefer normalized_text; fall back to raw_text if normalized is empty
    df["text"] = df["text"].fillna(df.get("raw_text", ""))
    df = df[df["text"].str.len() > 0] # drop empty-text rows

    # Single-speaker dataset: all speaker_id = 0
    df["speaker_id"] = 0
    df["audio"] = df["audio"].apply(
        lambda x: {"path": x}
    )
    # Build HF Dataset and cast audio
    # Build HF Dataset with Audio feature
    from datasets import Features, Value

    features = Features({
        "audio": Audio(sampling_rate=16000),
        "story_code": Value("string"),
        "chapter": Value("string"),
        "sub_batch": Value("string"),
        "audio_filename": Value("string"),
        "raw_text": Value("string"),
        "text": Value("string"),
        "duration_sec": Value("float64"),
        "speaker_id": Value("int64"),
    })

    ds = Dataset.from_pandas(
        df,
        features=features,
        preserve_index=False,
    )
    ds.save_to_disk(cache_path)
    print(f" [{label}] saved {len(ds)} samples to {cache_path}")


def build_datasets(cfg: dict[str, Any]) -> None:
    """Build both the train and validation HF datasets and expose the eval path
    to the patched training script via ``$KHMER_EVAL_PATH``.

    Idempotent: each cache is skipped if it already exists.
    """
    subset_id = cfg["subset_id"]
    train_csv = cfg["paths"]["train_csv"]
    val_csv = cfg["paths"]["val_csv"]
    local_train = cfg["paths"]["local_train"]
    local_eval = cfg["paths"]["local_eval"]

    print(f"Building datasets for subset {subset_id}...")
    csv_to_hf_dataset(train_csv, local_train, "train")
    csv_to_hf_dataset(val_csv, local_eval, "eval")

    # Expose validation path to the patched training script (Patch B in
    # patches.py reads this env var so every subset uses the same shared_val
    # split for checkpoint selection while shared_test stays held out).
    os.environ["KHMER_EVAL_PATH"] = local_eval

    # Print subset stats (best-effort -- don't fail if reload hiccups).
    try:
        from datasets import load_from_disk
        train_ds = load_from_disk(local_train)
        eval_ds = load_from_disk(local_eval)
        print(f"\nTrain: {len(train_ds)} samples")
        print(f"Eval: {len(eval_ds)} samples (shared across all subset runs)")
    except Exception as e:
        print(f"[warn] couldn't reload datasets for stats print: {e}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build HuggingFace datasets on disk from data_khmer CSVs.",
    )
    add_config_arg(parser)
    args = parser.parse_args()
    cfg = load_config(args.config)
    build_datasets(cfg)


if __name__ == "__main__":
    main()
