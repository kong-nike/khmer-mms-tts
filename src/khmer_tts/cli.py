"""Unified command-line interface for the Khmer MMS-TTS pipeline.

Provides the ``khmer-tts`` console script as a lightweight dispatcher over all
pipeline stages without importing heavy ML dependencies at startup.

Usage::

    khmer-tts --help
    khmer-tts prepare  --config configs/s4.yaml
    khmer-tts analyze  --config configs/s4.yaml
    khmer-tts env      --config configs/s4.yaml
    khmer-tts build-hf --config configs/s4.yaml
    khmer-tts train    --config configs/s4.yaml
    khmer-tts monitor  --config configs/s4.yaml
    khmer-tts export   --config configs/s4.yaml --step 100000
    khmer-tts infer    --config configs/s4.yaml --step 100000 --text "..."
    khmer-tts evaluate --config configs/s4.yaml --step 100000
    khmer-tts stats    --inputs S1:eval_S1.csv S4:eval_S4.csv
    khmer-tts viz      --config configs/s4.yaml
"""

from __future__ import annotations

import runpy
import sys

COMMANDS: dict[str, tuple[str, str]] = {
    "prepare": ("khmer_tts.dataset.prepare", "Build manifest, shared val/test, and S1-S4 subsets"),
    "analyze": ("khmer_tts.dataset.analyze", "Run word segmentation, lexical diversity, IPA, phoneme freq"),
    "env": ("khmer_tts.train.environment", "Clone upstream, build MAS, convert discriminator, apply patches"),
    "build-hf": ("khmer_tts.train.build_hf", "Build local HuggingFace train/val datasets from CSVs"),
    "train": ("khmer_tts.train.run", "Launch resume-aware VITS fine-tuning via accelerate"),
    "monitor": ("khmer_tts.monitor", "Parse TensorBoard logs and rank checkpoints by val_loss_mel"),
    "export": ("khmer_tts.export", "Fold weight_norm and strip discriminator into clean VitsModel"),
    "infer": ("khmer_tts.infer", "Synthesize demo speech from Khmer text"),
    "evaluate": ("khmer_tts.evaluate", "Evaluate multi-seed MCD, DTW-aligned STOI, and ECAPA-TDNN SIM"),
    "stats": ("khmer_tts.stats", "Compute paired bootstrap 95% CIs across subset evaluations"),
    "viz": ("khmer_tts.visualize", "Render publication-grade figures (600 DPI)"),
}


def _print_help() -> None:
    print("Usage: khmer-tts <command> [args...]\n")
    print("Available commands:")
    for name, (_, desc) in COMMANDS.items():
        print(f"  {name:<10} {desc}")
    print("\nRun `khmer-tts <command> --help` for stage-specific options.")


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if not args or args[0] in ("-h", "--help"):
        _print_help()
        return 0

    cmd = args[0]
    if cmd not in COMMANDS:
        print(f"Error: unknown command {cmd!r}.\n", file=sys.stderr)
        _print_help()
        return 2

    module_name = COMMANDS[cmd][0]
    old_argv = sys.argv
    try:
        sys.argv = [f"khmer-tts {cmd}", *args[1:]]
        runpy.run_module(module_name, run_name="__main__", alter_sys=True)
    finally:
        sys.argv = old_argv
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
