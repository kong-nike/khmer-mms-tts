"""Derive every path in the project from five storage roots.

Instead of hardcoding paths all over the codebase, each module reads from
the config and this module turns those roots into the full set of paths the
pipeline needs (subsets, checkpoints, exported models, eval outputs, ...).
Change the five roots in the config and every derived path follows. This
keeps the code portable across machines without source edits.

The five roots (set in configs/local.yaml):

    raw_corpus - source audio + transcripts (read-only)
    processed_dir - manifests, subsets, analysis CSVs (read/write)
    project_root - checkpoints, exported models, eval outputs (read/write)
    repo_dir - upstream finetune-hf-vits clone (read/write)
    work_dir - local scratch: HF dataset cache, training json (read/write)

Directory layout produced by the pipeline:

    {processed_dir}/
        unified_manifest.csv
        analysis/
            dataset_statistics.csv
            word_frequency_<subset>.csv
            lexical_diversity_<subset>.csv
            ...
        subsets/
            shared_val.csv
            shared_test.csv
            subset_S1.csv # 4 cumulative data-scale subsets
            subset_S2.csv # S2 includes everything in S1, etc.
            subset_S3.csv
            subset_S4.csv

    {project_root}/
        models/mms-khm-train/ # converted base model
        checkpoints/vits-female_<sid>/ # training checkpoints
        final_model/vits-female_<sid>_<step>/ # exported inference model
        mcd_eval_<sid>_<step>/{ground_truth,synthesized}/
"""

from __future__ import annotations

import os
from typing import Any


def resolve_paths(cfg: dict[str, Any]) -> dict[str, str]:
    """Compute every derived path from the config's storage roots.

    Returns a flat dict. Callers do ``cfg["paths"]["train_csv"]`` etc.
    Does *not* create directories -- stage scripts create what they need
    so a read-only ``--help`` or dry-run never has side effects.
    """
    subset = cfg["subset_id"]
    processed = cfg["processed_dir"]
    project = cfg["project_root"]
    work = cfg["work_dir"]

    subsets_dir = os.path.join(processed, "subsets")
    analysis_dir = os.path.join(processed, "analysis")

    return {
        # --- Dataset artefacts ---
        "subsets_dir": subsets_dir,
        "analysis_dir": analysis_dir,
        "manifest_csv": os.path.join(processed, "unified_manifest.csv"),
        "train_csv": os.path.join(subsets_dir, f"subset_{subset}.csv"),
        "val_csv": os.path.join(subsets_dir, "shared_val.csv"),
        "test_csv": os.path.join(subsets_dir, "shared_test.csv"),
        # Per-subset analysis outputs
        "tokens_csv": os.path.join(analysis_dir, f"tokens_{subset}.csv"),
        "word_freq_csv": os.path.join(analysis_dir, f"word_frequency_{subset}.csv"),
        "lexical_csv": os.path.join(analysis_dir, f"lexical_diversity_{subset}.csv"),
        "ipa_csv": os.path.join(analysis_dir, f"ipa_{subset}.csv"),
        "phoneme_freq_csv": os.path.join(analysis_dir, f"phoneme_frequency_{subset}.csv"),

        # --- Model artefacts ---
        "model_dir": os.path.join(project, "models", "mms-khm-train"),
        "output_dir": os.path.join(project, "checkpoints", f"vits-female_{subset}"),
        # Exported (weight-norm-folded) inference model
        "final_model_dir": lambda step: os.path.join(
            project, "final_model", f"vits-female_{subset}_{step}"
        ),
        # MCD eval working dir
        "mcd_eval_dir": lambda step: os.path.join(
            project, f"mcd_eval_{subset}_{step}"
        ),

        # --- Local scratch ---
        "local_train": os.path.join(work, f"train_{subset}"),
        "local_eval": os.path.join(work, "eval_shared"),
        "train_config_json": os.path.join(
            work, f"finetune_khm_female_{subset}.json"
        ),
    }


def ensure_dirs(*paths: str) -> None:
    """mkdir -p for each path, ignoring existing dirs. Convenience wrapper."""
    for p in paths:
        os.makedirs(p, exist_ok=True)


__all__ = ["resolve_paths", "ensure_dirs"]
