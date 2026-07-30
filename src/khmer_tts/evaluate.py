"""Mel Cepstral Distortion (MCD) evaluation.

Synthesises the shared test set with the exported model, writes per-utterance
ground-truth + synthesised wavs into
``mcd_eval_dir(step)/{ground_truth,synthesized}/``, then runs
:class:`pymcd.mcd.Calculate_MCD` (DTW mode) over each pair and reports
mean / median / std MCD in dB.

This preserves the methodology from the original Colab MCD cell:

* 16 kHz mono wavs (``librosa.load`` at ``sr=cfg["sample_rate"]`` for ground
  truth -- the notebook hard-coded 16000; we use the config value which is
  16000 by default).
* Identical filenames across ``ground_truth/`` and ``synthesized/``
  (``utt_NNNN.wav``), so the MCD pairing is filename-driven.
* ``Calculate_MCD(MCD_mode="dtw")`` instantiated once and reused per pair.
* Per-utterance ``try/except`` so one bad synthesis does not abort the run.

Additions vs. the notebook:

* The notebook only printed the mean; we also emit median and std (cheap to
  compute, and std is the diagnostic for "is one or two utterances dragging
  the mean around").
* The notebook sampled 20 rows with ``random_state=42``; we keep that
  behaviour for comparability, but skip the sample when the test set is
  already <= 20 rows.
"""

from __future__ import annotations

import argparse
import glob
import os
from typing import Any

import librosa
import numpy as np
import pandas as pd
import soundfile as sf
from transformers import pipeline

from khmer_tts.config import add_config_arg, load_config
from khmer_tts.paths import ensure_dirs


def _load_exported_pipeline(export_dir: str):
    """Load the exported model as a ``text-to-speech`` pipeline.

    Using the pipeline (rather than raw ``VitsModel.from_pretrained``) mirrors
    the notebook's MCD cell exactly. The pipeline returns a dict with
    ``"audio"`` and ``"sampling_rate"`` keys.
    """
    print(f"⏳ Loading exported model from {export_dir} ...")
    # device=0 was conditional in the notebook ("remove if using CPU"); we
    # leave the pipeline's default device selection alone.
    synthesiser = pipeline("text-to-speech", model=export_dir)
    print("✅ Model loaded.")
    return synthesiser


def calculate_mcd(cfg: dict[str, Any], step: int) -> dict[str, float | int | None]:
    """Synthesise the shared test set and compute MCD against ground truth.

    Returns a dict with ``mean``, ``median``, ``std``, ``count`` (count is
    the number of utterance pairs that produced a valid MCD value).
    """
    export_dir = cfg["paths"]["final_model_dir"](step)
    eval_dir = cfg["paths"]["mcd_eval_dir"](step)
    gt_dir = os.path.join(eval_dir, "ground_truth")
    syn_dir = os.path.join(eval_dir, "synthesized")
    ensure_dirs(gt_dir, syn_dir)

    test_csv = cfg["paths"]["test_csv"]
    sample_rate = cfg["sample_rate"]

    # --- load exported model ---
    synthesiser = _load_exported_pipeline(export_dir)

    # --- load test set ---
    print(f"📖 Reading {test_csv} ...")
    test_df = pd.read_csv(test_csv)
    # Use the same 20-row sample as the notebook for comparability across runs.
    if len(test_df) > 20:
        test_df = test_df.sample(n=20, random_state=42).reset_index(drop=True)
    test_df["normalized_text"] = test_df["normalized_text"].fillna("").astype(str)
    print(f"   {len(test_df)} utterances.")

    # --- synthesise + write GT + synth wavs ---
    for i, row in test_df.iterrows():
        fname = f"utt_{i:04d}.wav"
        text = row["normalized_text"]
        audio_path = row.get("audio_path", "")

        # Ground truth (resampled to cfg["sample_rate"], mono via librosa.load)
        try:
            gt_audio, _ = librosa.load(audio_path, sr=sample_rate)
            sf.write(os.path.join(gt_dir, fname), gt_audio, sample_rate)
        except Exception as e:
            print(f"  ⚠️ GT load failed for {fname} ({audio_path}): {e}")
            continue

        # Synthesised
        try:
            speech = synthesiser(text)
            audio = speech["audio"]
            # The pipeline may return shape (1, N) or (N,); collapse to 1-D.
            if audio.ndim == 2:
                audio = audio[0]
            if not np.isfinite(audio).all():
                print(f"  ❌ {fname}: NaN in synthesis, skipping")
                continue
            peak = float(np.max(np.abs(audio)))
            if peak > 0:
                audio = audio / peak * 0.95
            syn_rate = int(speech.get("sampling_rate", sample_rate))
            sf.write(os.path.join(syn_dir, fname), audio, syn_rate)
        except Exception as e:
            # Keep the per-utterance skip pattern from the notebook.
            print(f"  ❌ {fname}: synthesis error: {e}")
            continue

    # --- MCD calculation (DTW mode) ---
    # Imported lazily so the rest of the module imports cleanly without pymcd.
    from pymcd.mcd import Calculate_MCD

    mcd_toolbox = Calculate_MCD(MCD_mode="dtw")
    gt_files = sorted(glob.glob(os.path.join(gt_dir, "*.wav")))
    if not gt_files:
        print(f"No WAV files in {gt_dir}")
        return {"mean": None, "median": None, "std": None, "count": 0}

    per_utt_mcds: list[float] = []
    for gt_path in gt_files:
        fname = os.path.basename(gt_path)
        synth_path = os.path.join(syn_dir, fname)
        if not os.path.exists(synth_path):
            print(f"  {fname}: no matching synthesized file, skipped")
            continue
        try:
            mcd_value = mcd_toolbox.calculate_mcd(gt_path, synth_path)
            per_utt_mcds.append(float(mcd_value))
            print(f"  {fname}: MCD = {mcd_value:.2f} dB")
        except Exception as e:
            # Per-utterance skip: one bad pair must not abort the whole eval.
            print(f"  {fname}: ERROR - {e}")

    if not per_utt_mcds:
        print("\n>> No valid MCD pairs computed.")
        return {"mean": None, "median": None, "std": None, "count": 0}

    arr = np.asarray(per_utt_mcds)
    summary: dict[str, float | int | None] = {
        "mean": float(arr.mean()),
        "median": float(np.median(arr)),
        "std": float(arr.std()),
        "count": int(arr.size),
    }
    print("\n" + "=" * 60)
    print(f">> {cfg['subset_id']} step={step} MCD (pymcd, DTW mode):")
    print(f"   mean   = {summary['mean']:.2f} dB")
    print(f"   median = {summary['median']:.2f} dB")
    print(f"   std    = {summary['std']:.2f} dB")
    print(f"   count  = {summary['count']}")
    print("=" * 60)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Compute Mel Cepstral Distortion of an exported model on the "
            "shared test set (DTW mode)."
        )
    )
    add_config_arg(parser)
    parser.add_argument(
        "--step",
        type=int,
        required=True,
        help="Exported checkpoint step to evaluate.",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    calculate_mcd(cfg, args.step)


if __name__ == "__main__":
    main()
