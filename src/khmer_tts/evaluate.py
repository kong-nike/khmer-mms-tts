"""Objective TTS evaluation: MCD, DTW-aligned STOI, and ECAPA-TDNN SIM.

Implements the evaluation protocol from Section 3.6 and Table 4 of
*The Impact of Lexical Diversity and Data Scale on Fine-Tuning Khmer MMS-TTS*:

* **MCD (Mel-Cepstral Distortion, dB, lower is better):**
  Computed via ``pymcd.mcd.Calculate_MCD(MCD_mode="dtw")`` on 16 kHz mono WAV
  pairs (with an optional built-in librosa MFCC+DTW fallback if ``pymcd`` is
  unavailable).
* **DTW-aligned STOI (higher is better):**
  Time-aligns synthesized speech to the reference using an MFCC DTW path
  (``n_mfcc=25, n_fft=1024, hop_length=256, n_mels=80, fmax=8000``) by
  concatenating 256-sample synthesized segments along the alignment path, then
  computes standard non-extended STOI (``pystoi.stoi(..., extended=False)``).
* **ECAPA-TDNN Speaker Similarity (SIM, higher is better):**
  Cosine similarity between 192-D speaker embeddings extracted with SpeechBrain
  ``speechbrain/spkrec-ecapa-voxceleb``.
* **Multi-seed synthesis:**
  Synthesizes each test utterance with multiple random seeds (default
  ``0,1,2``) and averages per-utterance metrics across seeds to reduce
  single-draw stochastic VITS variance.

IMPORTANT (Bug 4.4 guard):
    Synthesized waveforms are NEVER peak-normalized before evaluation.
    Normalizing synthesized audio while leaving reference recordings at their
    natural level introduces a loudness mismatch that inflates DTW-MCD by ~2x.

CLI::

    # Full paper evaluation (3 seeds: 0,1,2; MCD + DTW-STOI + ECAPA-SIM)
    python -m khmer_tts.evaluate --config configs/s4.yaml --step 100000

    # Quick smoke test (20 utterances, 1 seed, MCD only)
    python -m khmer_tts.evaluate --config configs/s4.yaml --step 100000 \\
        --limit 20 --seeds 0 --no-stoi --no-sim
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import tempfile
from typing import Any, Callable

import librosa
import numpy as np
import pandas as pd
import soundfile as sf
import torch
import torch.nn.functional as F
from tqdm.auto import tqdm
from transformers import VitsModel, VitsTokenizer

from khmer_tts.config import add_config_arg, load_config
from khmer_tts.export import fold_weight_norm
from khmer_tts.paths import ensure_dirs
from khmer_tts.stats import bootstrap_ci

# MFCC / DTW constants matching Section 3.6 of the paper.
_HOP_LENGTH = 256
_N_FFT = 1024
_N_MFCC = 25
_N_MELS = 80
_FMAX = 8000.0


def _select_device() -> str:
    """Return ``'cuda'`` if a CUDA GPU is available, else ``'cpu'``."""
    return "cuda" if torch.cuda.is_available() else "cpu"


def _extract_mfcc(waveform: np.ndarray, sr: int = 16000) -> np.ndarray:
    return librosa.feature.mfcc(
        y=waveform,
        sr=sr,
        n_mfcc=_N_MFCC,
        n_fft=_N_FFT,
        hop_length=_HOP_LENGTH,
        n_mels=_N_MELS,
        fmax=_FMAX,
    )


def warp_to_ref(ref: np.ndarray, syn: np.ndarray, sr: int = 16000) -> np.ndarray:
    """Time-align ``syn`` to ``ref`` via MFCC DTW, concatenating 256-sample segments."""
    mfcc_ref = _extract_mfcc(ref, sr=sr)
    mfcc_syn = _extract_mfcc(syn, sr=sr)

    _, wp = librosa.sequence.dtw(X=mfcc_ref, Y=mfcc_syn, metric="euclidean")
    wp = wp[::-1]

    first_match: dict[int, int] = {}
    for i, j in wp:
        first_match.setdefault(int(i), int(j))

    chunks: list[np.ndarray] = []
    for i in range(mfcc_ref.shape[1]):
        j = first_match.get(i, min(i, mfcc_syn.shape[1] - 1))
        start = max(0, j * _HOP_LENGTH - _HOP_LENGTH // 2)
        seg = syn[start : start + _HOP_LENGTH]
        if len(seg) < _HOP_LENGTH:
            seg = np.pad(seg, (0, _HOP_LENGTH - len(seg)))
        chunks.append(seg)

    aligned = np.concatenate(chunks)[: len(ref)]
    if len(aligned) < len(ref):
        aligned = np.pad(aligned, (0, len(ref) - len(aligned)))
    return aligned.astype(np.float32)


def _librosa_dtw_mcd(ref: np.ndarray, syn: np.ndarray, sr: int = 16000) -> float:
    """Built-in fallback DTW-MCD using librosa MFCCs (omitting c0)."""
    mfcc_ref = _extract_mfcc(ref, sr=sr)[1:]
    mfcc_syn = _extract_mfcc(syn, sr=sr)[1:]
    _, wp = librosa.sequence.dtw(X=mfcc_ref, Y=mfcc_syn, metric="euclidean")
    diff = mfcc_ref[:, wp[:, 0]] - mfcc_syn[:, wp[:, 1]]
    return float((10.0 / np.log(10.0)) * np.mean(np.sqrt(2.0 * (diff**2).sum(axis=0))))


def _build_mcd_fn(
    sr: int = 16000,
    mcd_mode: str = "dtw",
    tmp_dir: str | None = None,
) -> tuple[Callable[[np.ndarray, np.ndarray], float], str]:
    """Build the MCD callable using ``pymcd`` (preferred) or librosa fallback."""
    try:
        from pymcd.mcd import Calculate_MCD

        mcd_tool = Calculate_MCD(MCD_mode=mcd_mode)
        work_dir = tmp_dir or tempfile.gettempdir()
        ref_tmp = os.path.join(work_dir, "_eval_ref.wav")
        syn_tmp = os.path.join(work_dir, "_eval_syn.wav")

        def _pymcd_fn(ref: np.ndarray, syn: np.ndarray) -> float:
            # IMPORTANT (Bug 4.4): write both signals at their natural level;
            # do NOT peak-normalize synthesized audio.
            sf.write(ref_tmp, ref, sr)
            sf.write(syn_tmp, syn, sr)
            return float(mcd_tool.calculate_mcd(ref_tmp, syn_tmp))

        return _pymcd_fn, f"pymcd ({mcd_mode})"
    except Exception as exc:
        print(f"[warn] pymcd unavailable ({exc}); falling back to librosa DTW-MCD.")
        return (lambda ref, syn: _librosa_dtw_mcd(ref, syn, sr=sr)), "librosa_dtw_mcd"


def _load_model_and_tokenizer(
    cfg: dict[str, Any],
    step: int,
    device: str,
    from_checkpoint: bool = False,
) -> tuple[VitsModel, VitsTokenizer, str]:
    """Load either an exported inference directory or a raw training checkpoint."""
    if not from_checkpoint:
        export_dir = cfg["paths"]["final_model_dir"](step)
        if os.path.isdir(export_dir):
            print(f"Loading exported model from {export_dir} ...")
            model = VitsModel.from_pretrained(export_dir).to(device).eval()
            tokenizer = VitsTokenizer.from_pretrained(export_dir)
            return model, tokenizer, export_dir
        print(f"[info] Exported model not found at {export_dir}; trying raw checkpoint.")

    ckpt_dir = os.path.join(cfg["paths"]["output_dir"], f"checkpoint-{step}")
    if not os.path.isdir(ckpt_dir):
        raise FileNotFoundError(
            f"Neither exported model nor checkpoint-{step} found for {cfg['subset_id']}."
        )

    from safetensors.torch import load_file

    base_model_id = cfg["base_model_id"]
    print(f"Loading raw checkpoint {ckpt_dir} onto base {base_model_id} ...")
    model = VitsModel.from_pretrained(base_model_id).to(device).eval()
    tokenizer = VitsTokenizer.from_pretrained(base_model_id)

    safetensors_path = os.path.join(ckpt_dir, "model.safetensors")
    bin_path = os.path.join(ckpt_dir, "pytorch_model.bin")
    sd = (
        load_file(safetensors_path)
        if os.path.isfile(safetensors_path)
        else torch.load(bin_path, map_location="cpu")
    )
    with contextlib.redirect_stdout(io.StringIO()):
        sd = fold_weight_norm(sd, model.state_dict())

    missing, _ = model.load_state_dict(sd, strict=False)
    real_missing = [k for k in missing if "discriminator" not in k]
    if real_missing:
        raise RuntimeError(
            f"Checkpoint {ckpt_dir} is missing {len(real_missing)} non-discriminator keys: "
            f"{real_missing[:5]}"
        )
    model.eval()
    return model, tokenizer, ckpt_dir


def _load_ecapa_encoder(device: str, cache_dir: str):
    """Load SpeechBrain ECAPA-TDNN speaker encoder."""
    try:
        from speechbrain.inference.speaker import EncoderClassifier
    except ImportError:
        from speechbrain.pretrained import EncoderClassifier

    return EncoderClassifier.from_hparams(
        source="speechbrain/spkrec-ecapa-voxceleb",
        savedir=cache_dir,
        run_opts={"device": device},
    )


def evaluate_model(
    cfg: dict[str, Any],
    step: int,
    seeds: tuple[int, ...] = (0, 1, 2),
    limit: int = 0,
    eval_csv: str | None = None,
    from_checkpoint: bool = False,
    compute_stoi: bool = True,
    compute_sim: bool = True,
    mcd_mode: str = "dtw",
    save_samples: int = 5,
    force: bool = False,
) -> pd.DataFrame:
    """Evaluate a fine-tuned model on the shared test set and save per-utterance CSV.

    Returns the per-utterance DataFrame with columns:
    ``utt, audio_filename, mcd, stoi_aligned, stoi_raw, sim, dur_ratio, n_seeds``.
    """
    subset_id = cfg["subset_id"]
    sr = int(cfg.get("sample_rate", 16000))
    out_dir = cfg["paths"]["mcd_eval_dir"](step)
    ensure_dirs(out_dir)

    results_csv = os.path.join(out_dir, f"eval_{subset_id}_{step}.csv")
    summary_json = os.path.join(out_dir, f"eval_summary_{subset_id}_{step}.json")
    if os.path.isfile(results_csv) and not force:
        print(f"[skip] Reusing cached evaluation results: {results_csv}")
        return pd.read_csv(results_csv)

    csv_path = eval_csv or cfg["paths"]["test_csv"]
    if not os.path.isfile(csv_path):
        raise FileNotFoundError(
            f"Evaluation CSV not found: {csv_path}. Run `make prepare` first."
        )

    test_df = pd.read_csv(csv_path)
    text_col = next(
        (c for c in ("normalized_text", "raw_text", "text") if c in test_df.columns),
        None,
    )
    if text_col is None:
        raise KeyError(f"No text column found in {csv_path}: {list(test_df.columns)}")

    if limit and limit > 0:
        test_df = test_df.head(limit).copy()

    device = _select_device()
    print(f"Device: {device} | Subset: {subset_id} | Step: {step} | Seeds: {list(seeds)}")
    print(f"Eval CSV: {csv_path} ({len(test_df)} utterances)")

    # Optional metric dependencies
    stoi_fn = None
    if compute_stoi:
        try:
            from pystoi import stoi as _pystoi

            stoi_fn = _pystoi
        except ImportError:
            print("[warn] pystoi not installed; skipping STOI. Install with: pip install pystoi")

    ecapa = None
    if compute_sim:
        try:
            ecapa_dir = os.path.join(cfg["work_dir"], "ecapa_cache")
            ensure_dirs(ecapa_dir)
            ecapa = _load_ecapa_encoder(device=device, cache_dir=ecapa_dir)
        except Exception as exc:
            print(f"[warn] SpeechBrain ECAPA-TDNN unavailable ({exc}); skipping SIM.")

    mcd_fn, mcd_backend = _build_mcd_fn(sr=sr, mcd_mode=mcd_mode, tmp_dir=out_dir)
    print(f"MCD backend: {mcd_backend}")

    model, tokenizer, model_source = _load_model_and_tokenizer(
        cfg, step=step, device=device, from_checkpoint=from_checkpoint
    )

    # Load reference audio once (16 kHz mono, natural level).
    valid_rows: list[tuple[int, str, str, np.ndarray]] = []
    skipped_refs = 0
    for idx, row in test_df.iterrows():
        text = str(row.get(text_col, "")).strip()
        audio_path = str(row.get("audio_path", "")).strip()
        audio_fn = str(row.get("audio_filename", "")).strip() or os.path.basename(audio_path)
        if not text or text.lower() == "nan" or not os.path.isfile(audio_path):
            skipped_refs += 1
            continue
        ref_wav, _ = librosa.load(audio_path, sr=sr, mono=True)
        valid_rows.append((int(idx), audio_fn, text, ref_wav.astype(np.float32)))

    if not valid_rows:
        raise RuntimeError(f"No usable utterances found in {csv_path}.")
    print(f"Loaded {len(valid_rows)} reference utterances (skipped {skipped_refs}).")

    # Pre-compute reference ECAPA embeddings & reference-to-reference ceiling.
    ref_embs: dict[int, torch.Tensor] = {}
    sim_ceiling: float | None = None
    if ecapa is not None:
        print("Computing reference ECAPA-TDNN embeddings...")
        for utt_idx, _, _, ref_wav in tqdm(valid_rows, desc="Ref ECAPA", leave=False):
            x = torch.from_numpy(ref_wav).float().unsqueeze(0).to(device)
            with torch.no_grad():
                ref_embs[utt_idx] = ecapa.encode_batch(x).squeeze()
        if len(valid_rows) > 1:
            utt_ids = [r[0] for r in valid_rows]
            perm = np.random.default_rng(0).permutation(utt_ids)
            ceil_vals = [
                float(F.cosine_similarity(ref_embs[i], ref_embs[int(j)], dim=0))
                for i, j in zip(utt_ids, perm)
                if i != int(j)
            ]
            sim_ceiling = float(np.mean(ceil_vals)) if ceil_vals else None
            if sim_ceiling is not None:
                print(f"ECAPA reference ceiling (ref vs. different ref): {sim_ceiling:.3f}")

    samples_dir = os.path.join(out_dir, "samples")
    if save_samples > 0:
        ensure_dirs(samples_dir)

    # Synthesize & score across seeds.
    per_utt: dict[int, list[dict[str, float]]] = {r[0]: [] for r in valid_rows}
    n_failed = 0

    for seed in seeds:
        torch.manual_seed(seed)
        if device == "cuda":
            torch.cuda.manual_seed_all(seed)

        for pos, (utt_idx, audio_fn, text, ref_wav) in enumerate(
            tqdm(valid_rows, desc=f"{subset_id}-{step} seed {seed}", leave=False)
        ):
            try:
                inputs = tokenizer(text, return_tensors="pt").to(device)
                inputs["input_ids"] = inputs["input_ids"].long()
                with torch.no_grad():
                    syn_wav = (
                        model(**inputs)
                        .waveform.squeeze()
                        .detach()
                        .cpu()
                        .numpy()
                        .astype(np.float32)
                    )
                if syn_wav.ndim != 1 or len(syn_wav) == 0 or not np.all(np.isfinite(syn_wav)):
                    raise ValueError("Invalid or non-finite synthesized waveform")

                if seed == seeds[0] and pos < save_samples:
                    sf.write(os.path.join(samples_dir, f"utt_{utt_idx:04d}.wav"), syn_wav, sr)

                rec: dict[str, float] = {
                    "mcd": mcd_fn(ref_wav, syn_wav),
                    "dur_ratio": len(syn_wav) / max(1, len(ref_wav)),
                }

                if stoi_fn is not None:
                    n_min = min(len(ref_wav), len(syn_wav))
                    rec["stoi_raw"] = (
                        float(stoi_fn(ref_wav[:n_min], syn_wav[:n_min], sr, extended=False))
                        if n_min >= int(0.25 * sr)
                        else float("nan")
                    )
                    aligned = warp_to_ref(ref_wav, syn_wav, sr=sr)
                    rec["stoi_aligned"] = float(stoi_fn(ref_wav, aligned, sr, extended=False))
                else:
                    rec["stoi_raw"] = float("nan")
                    rec["stoi_aligned"] = float("nan")

                if ecapa is not None and len(syn_wav) >= int(0.1 * sr):
                    x_syn = torch.from_numpy(syn_wav).float().unsqueeze(0).to(device)
                    with torch.no_grad():
                        syn_emb = ecapa.encode_batch(x_syn).squeeze()
                    rec["sim"] = float(F.cosine_similarity(ref_embs[utt_idx], syn_emb, dim=0))
                else:
                    rec["sim"] = float("nan")

                per_utt[utt_idx].append(rec)
            except Exception as exc:
                n_failed += 1
                print(f"[warn] utt {utt_idx} ({audio_fn}, seed={seed}) failed: {exc}")

    # Average across seeds per utterance.
    out_rows: list[dict[str, Any]] = []
    for utt_idx, audio_fn, _, _ in valid_rows:
        recs = per_utt[utt_idx]
        if not recs:
            continue
        df_u = pd.DataFrame(recs)
        out_rows.append(
            {
                "utt": utt_idx,
                "audio_filename": audio_fn,
                "mcd": float(df_u["mcd"].mean(skipna=True)),
                "stoi_aligned": float(df_u["stoi_aligned"].mean(skipna=True)),
                "stoi_raw": float(df_u["stoi_raw"].mean(skipna=True)),
                "sim": float(df_u["sim"].mean(skipna=True)),
                "dur_ratio": float(df_u["dur_ratio"].mean(skipna=True)),
                "n_seeds": len(recs),
            }
        )

    results_df = pd.DataFrame(out_rows)
    results_df.to_csv(results_csv, index=False)

    # Compute summary with 95% bootstrap CIs.
    summary: dict[str, Any] = {
        "subset_id": subset_id,
        "step": step,
        "model_source": model_source,
        "eval_csv": csv_path,
        "seeds": list(seeds),
        "mcd_backend": mcd_backend,
        "n_utterances": int(len(results_df)),
        "n_failed_draws": int(n_failed),
        "sim_ceiling": sim_ceiling,
        "metrics": {},
    }

    print("\n" + "=" * 64)
    print(f"EVALUATION SUMMARY — {subset_id} @ step {step} (n={len(results_df)})")
    print("=" * 64)
    for col, label in (
        ("mcd", "MCD (dB, lower=better)"),
        ("stoi_aligned", "DTW-STOI (higher=better)"),
        ("sim", "ECAPA SIM (higher=better)"),
        ("stoi_raw", "STOI raw"),
        ("dur_ratio", "Duration ratio"),
    ):
        vals = results_df[col].dropna().to_numpy(dtype=float)
        if vals.size == 0:
            continue
        lo, hi = bootstrap_ci(vals, n_resamples=10000, seed=0)
        summary["metrics"][col] = {
            "mean": float(vals.mean()),
            "median": float(np.median(vals)),
            "std": float(vals.std()),
            "ci95_low": lo,
            "ci95_high": hi,
        }
        print(
            f"  {label:<26}: {vals.mean():.3f}  "
            f"(median {np.median(vals):.3f}, 95% CI [{lo:.3f}, {hi:.3f}])"
        )
    print("=" * 64)

    with open(summary_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"Saved per-utterance CSV -> {results_csv}")
    print(f"Saved summary JSON      -> {summary_json}")

    return results_df


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate a fine-tuned Khmer MMS-TTS model on the shared test set "
            "(MCD, DTW-aligned STOI, ECAPA-TDNN SIM, multi-seed averaging)."
        )
    )
    add_config_arg(parser)
    parser.add_argument(
        "--step",
        type=int,
        required=True,
        help="Checkpoint step to evaluate (e.g. 30000, 48000, 86000, 100000).",
    )
    parser.add_argument(
        "--seeds",
        type=str,
        default="0,1,2",
        help="Comma-separated synthesis seeds to average per utterance (default: 0,1,2).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Evaluate only the first N utterances (0 = full test set; useful for smoke tests).",
    )
    parser.add_argument(
        "--eval-csv",
        type=str,
        default=None,
        help="Optional override path for evaluation CSV (defaults to cfg['paths']['test_csv']).",
    )
    parser.add_argument(
        "--from-checkpoint",
        action="store_true",
        help="Load directly from raw training checkpoint (folds weight_norm in memory).",
    )
    parser.add_argument(
        "--mcd-mode",
        choices=["plain", "dtw", "dtw_sl"],
        default="dtw",
        help="pymcd alignment mode (default: dtw).",
    )
    parser.add_argument(
        "--no-stoi",
        action="store_true",
        help="Skip DTW-aligned STOI computation.",
    )
    parser.add_argument(
        "--no-sim",
        action="store_true",
        help="Skip ECAPA-TDNN speaker similarity computation.",
    )
    parser.add_argument(
        "--save-samples",
        type=int,
        default=5,
        help="Number of synthesized listening samples to save for seed 0 (default: 5).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Recompute even if cached per-utterance CSV already exists.",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    seeds = tuple(int(s.strip()) for s in args.seeds.split(",") if s.strip())
    if not seeds:
        parser.error("--seeds must contain at least one integer.")

    evaluate_model(
        cfg=cfg,
        step=args.step,
        seeds=seeds,
        limit=args.limit,
        eval_csv=args.eval_csv,
        from_checkpoint=args.from_checkpoint,
        compute_stoi=not args.no_stoi,
        compute_sim=not args.no_sim,
        mcd_mode=args.mcd_mode,
        save_samples=args.save_samples,
        force=args.force,
    )


if __name__ == "__main__":
    main()
