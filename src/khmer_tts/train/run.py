"""Build the training JSON config and launch ``accelerate launch``.

This module is the ``make train`` stage. It:

1. Runs a lightweight pre-flight: asserts the repo dir, MAS ``.so``, base
   model ``model.safetensors`` and ``local_train`` HF dataset all exist. If
   ``local_train`` is missing, :func:`build_hf.build_datasets` is called
   automatically (idempotent -- matches the upstream pipeline flow). If
   repo/MAS/model are missing, it prints guidance to run ``make env`` first
   and exits.

2. Scans ``cfg["paths"]["output_dir"]`` for resumable checkpoints. CRITICAL:
   the scanner checks for ``optimizer.pt`` *OR* ``optimizer.bin`` plus
   ``model.safetensors`` *OR* ``pytorch_model.bin`` -- HuggingFace Trainer
   writes ``optimizer.pt``, but ``run_vits_finetuning.py`` uses
   ``accelerator.save_state()`` which writes ``optimizer.bin``. Checking only
   ``.pt`` was the bug that caused an unwanted fresh restart after a
   disconnect.

3. Builds the training config dict (the upstream training script) and
   writes it to ``cfg["paths"]["train_config_json"]``.

4. Launches ``accelerate launch --num_processes 1 --mixed_precision <prec>
   run_vits_finetuning.py <config_json>`` with ``cwd=cfg["repo_dir"]`` and
   streams stdout to the console.

CLI::

    python -m khmer_tts.train.run --config s4

This module does **not** re-run environment setup. It assumes ``make env``
was already run.

GPU-specific batch/precision branching
--------------------------------------
The original script auto-detected A100 vs non-A100 at runtime::

    gpu_name = torch.cuda.get_device_name(0)
    if "A100" in gpu_name:
        BATCH, PREC, TF32 = 64, "bf16", True
    else:
        BATCH, PREC, TF32 = 16, "fp16", False

With config-driven knobs (``cfg["batch_size"]``, ``cfg["precision"]``), this
is now the user's responsibility -- set the right values in
``configs/base.yaml`` (or the per-subset override) for the target machine.
``tf32`` is set True iff ``precision == "bf16"`` (Ampere+ bf16 implies TF32
support), preserving the spirit of the original A100 branch.

----------------------------------------------------------------------------
LOSS BALANCE NOTES (read before touching weight_* values)
----------------------------------------------------------------------------
VITS trains as a GAN with five loss terms on different numeric scales:

    mel_loss (w=35) L1 on mel-spectrogram. Raw ~10-40. Most stable signal.
    kl_loss (w=1.5) KL divergence. Raw ~1-5. Prevents posterior collapse.
    duration (w=1) MAE on phoneme durations vs MAS. Raw ~1-3.
    disc_loss (w=3) discriminator real/fake. Raw ~1-3.
    gen_loss (w=1) generator "fool disc". Raw ~3-10.
    fmaps (w=1) feature-matching L1. Raw ~5-15. Stabilizes GAN.

MODE COLLAPSE RED FLAGS (watch in TensorBoard):
    1. gen_loss -> 0, disc_loss spikes: generator winning -> buzzy audio.
    2. disc_loss -> 0, gen_loss spikes: disc winning -> no improvement.
    3. mel_loss spikes after stability: GAN collapse. Stop, resume, drop LR.
    4. kl_loss -> 0: posterior collapse. Decoder ignores text. Incr weight_kl.
    5. duration_loss not decreasing: MAS not compiled (recheck env stage).

Healthy: mel drops 25->12, KL steady 1-5, disc+gen OSCILLATE (not decrease).
Best checkpoint is usually 60k-90k, not 100k. Trust eval, not final step.
----------------------------------------------------------------------------

Notes on the non-obvious config choices (carried from the upstream training script):

* ``learning_rate=2e-5``: upstream's recipe. 2e-4 collapses the GAN ~25k.
* ``save_total_limit=100``: keep ALL checkpoints (you have 2TB storage). This
  is actually better for the eval cell -- more candidates = better best-ckpt
  selection. Each checkpoint is ~450MB, 100 checkpoints = ~45GB.
* ``max_steps=100000``: ~25 epochs at batch 16 on 19h. Best ckpt usually
  60k-90k.
* ``weight_mel=35``: mel loss is on a different scale than GAN losses;
  weighted up to make gradients comparable. See LOSS BALANCE NOTES above.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from typing import Any

from khmer_tts.config import add_config_arg, load_config

from . import build_hf


def _mas_compiled(repo_dir: str) -> bool:
    """True iff a compiled extension (``.so`` or ``.pyd``) exists under
    ``{repo_dir}/monotonic_align/monotonic_align/``."""
    mas_inner = os.path.join(repo_dir, "monotonic_align", "monotonic_align")
    return (
        os.path.isdir(mas_inner)
        and any(f.endswith((".so", ".pyd")) for f in os.listdir(mas_inner))
    )


def preflight(cfg: dict[str, Any]) -> bool:
    """Lightweight pre-flight. Returns True if training can proceed.

    * If ``local_train`` or ``local_eval`` is missing, builds both
      automatically (idempotent -- matches the upstream pipeline flow).
    * If repo / MAS / base-model are missing, prints guidance to run
      ``make env`` first and returns False.
    """
    repo_dir = cfg["repo_dir"]
    model_dir = cfg["paths"]["model_dir"]
    local_train = cfg["paths"]["local_train"]
    local_eval = cfg["paths"]["local_eval"]

    if not os.path.isdir(repo_dir) or not os.path.exists(
        os.path.join(repo_dir, "run_vits_finetuning.py")
    ):
        print(f"[MISSING] Upstream repo not found: {repo_dir}")
        print(" Run `make env` first.")
        return False
    if not _mas_compiled(repo_dir):
        print(f"[MISSING] MAS extension not found under "
              f"{repo_dir}/monotonic_align/monotonic_align/")
        print(" Run `make env` first.")
        return False
    if not os.path.exists(os.path.join(model_dir, "model.safetensors")):
        print(f"[MISSING] Base model not found: {model_dir}/model.safetensors")
        print(" Run `make env` first (convert_discriminator step).")
        return False
    if not os.path.isdir(local_train) or not os.path.isdir(local_eval):
        print(f"[info] HF dataset cache missing (train={os.path.isdir(local_train)}, "
              f"eval={os.path.isdir(local_eval)})")
        print(" Building HF datasets automatically (idempotent)...")
        build_hf.build_datasets(cfg)
        if not os.path.isdir(local_train):
            print(f"[MISSING] local_train still missing after build: {local_train}")
            return False
        if not os.path.isdir(local_eval):
            print(f"[MISSING] local_eval still missing after build: {local_eval}")
            return False
    return True


def detect_resume(output_dir: str) -> str | None:
    """Scan ``output_dir`` for the newest resumable checkpoint.

    CRITICAL: HuggingFace Trainer writes ``optimizer.pt``, but
    ``run_vits_finetuning.py`` uses ``accelerator.save_state()`` which
    writes ``optimizer.bin``. If you only check ``.pt``, the scanner finds
    nothing and starts fresh -- overwriting hours of progress. This was the
    bug that caused the unwanted fresh restart.

    A checkpoint is resumable iff it contains both:

    * an optimizer file in EITHER format (``optimizer.pt`` from HF Trainer
      OR ``optimizer.bin`` from accelerate)
    * a model weights file (``model.safetensors`` OR ``pytorch_model.bin``)

    Returns the absolute path to the newest resumable checkpoint, or None.
    """
    if not os.path.isdir(output_dir):
        return None
    ckpts = sorted(
        [d for d in os.listdir(output_dir) if d.startswith("checkpoint-")],
        key=lambda x: int(x.split("-")[1]),
    )
    for ckpt in reversed(ckpts):
        cp = os.path.join(output_dir, ckpt)
        files = os.listdir(cp)
        # Check optimizer in EITHER format
        # (.pt from HF Trainer, .bin from accelerate)
        has_opt = any(
            f.startswith("optimizer")
            and (f.endswith(".pt") or f.endswith(".bin"))
            for f in files
        )
        has_weights = ("model.safetensors" in files) \
            or ("pytorch_model.bin" in files)
        if has_opt and has_weights:
            print(f"Will resume from {ckpt} (opt+model found)")
            return cp
        else:
            print(f" skip {ckpt}: has_opt={has_opt} has_weights={has_weights}")
    return None


def build_training_config(
    cfg: dict[str, Any],
) -> tuple[dict[str, Any], str | None]:
    """Build the training config dict () and return ``(config, resume_from)``.

    The config dict mirrors the original script exactly; all knobs come from
    ``cfg`` so per-subset overrides flow through. The returned ``resume_from``
    is the absolute checkpoint path to resume from, or None for a fresh run.
    """
    subset_id = cfg["subset_id"]
    output_dir = cfg["paths"]["output_dir"]
    model_dir = cfg["paths"]["model_dir"]
    local_train = cfg["paths"]["local_train"]

    # === Resume detection (FIXED -- checks .pt AND .bin) ===
    # See detect_resume() for the full bug story.
    resume_from = detect_resume(output_dir)

    # GPU-specific branching note: the upstream pipeline auto-detected A100
    # and set BATCH=64/PREC=bf16/TF32=True (else 16/fp16/False). With
    # config-driven knobs, batch_size and precision come from cfg; tf32
    # follows precision (bf16 -> True) -- see module docstring.
    tf32 = cfg["precision"] == "bf16"

    config: dict[str, Any] = {
        "project_name": f"khmer-vits-tts-female-{subset_id}",
        "model_name_or_path": model_dir,

        "dataset_name": local_train,
        "dataset_config_name": None,
        "audio_column_name": "audio",
        "text_column_name": "text",
        "train_split_name": "train",
        "eval_split_name": "test",

        # single-speaker: replace MMS's random speaker embedding with a fresh one
        "speaker_id_column_name": "speaker_id",
        "override_speaker_embeddings": True,

        "do_train": True,
        "do_eval": True,

        # Khmer sample text for generation during eval
        "full_generation_sample_text": cfg["full_generation_sample_text"],

        "max_duration_in_seconds": cfg["max_duration_in_seconds"],
        "min_duration_in_seconds": cfg["min_duration_in_seconds"],

        "output_dir": output_dir,
        "overwrite_output_dir": resume_from is None, # False when resuming
        "push_to_hub": False,
        "report_to": ["tensorboard"],

        # training
        "max_steps": cfg["max_steps"],
        "learning_rate": cfg["learning_rate"],
        "warmup_ratio": cfg["warmup_ratio"],
        "lr_scheduler_type": cfg["lr_scheduler_type"],
        "per_device_train_batch_size": cfg["batch_size"],
        "per_device_eval_batch_size": cfg["per_device_eval_batch_size"],
        "gradient_accumulation_steps": cfg["gradient_accumulation_steps"],
        "bf16": cfg["precision"] == "bf16",
        "fp16": cfg["precision"] == "fp16",
        "tf32": tf32,

        "eval_strategy": "steps",
        "eval_steps": cfg["eval_steps"],
        "eval_accumulation_steps": cfg["eval_accumulation_steps"],
        "save_steps": cfg["save_steps"],
        "save_total_limit": cfg["save_total_limit"], # keep ALL -- 2TB storage
        "logging_steps": cfg["logging_steps"],
        "seed": cfg["seed"],

        # VITS loss weights -- see LOSS BALANCE NOTES in module docstring
        "weight_disc": cfg["weight_disc"],
        "weight_fmaps": cfg["weight_fmaps"],
        "weight_gen": cfg["weight_gen"],
        "weight_kl": cfg["weight_kl"],
        "weight_duration": cfg["weight_duration"],
        "weight_mel": cfg["weight_mel"],
    }

    if resume_from:
        config["resume_from_checkpoint"] = resume_from

    return config, resume_from


def write_config_json(cfg: dict[str, Any], config: dict[str, Any]) -> str:
    """Write the training config dict to ``cfg["paths"]["train_config_json"]``.

    Returns the path written. The parent directory is created if missing.
    """
    config_path = cfg["paths"]["train_config_json"]
    parent = os.path.dirname(config_path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(config_path, "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2, ensure_ascii=False)
    return config_path


def launch_training(cfg: dict[str, Any], config_path: str) -> int:
    """Launch ``accelerate launch run_vits_finetuning.py <config_path>``.

    Uses ``cwd=cfg["repo_dir"]``, ``--num_processes 1`` and
    ``--mixed_precision cfg["precision"]``. Always exports ``KHMER_EVAL_PATH``
    into the subprocess environment so Patch B loads the shared validation
    split even on resumed runs where ``build_hf`` was skipped.
    Streams stdout/stderr to the console line-by-line. Returns the process exit code.

    If the host disconnects, rerun ``make train`` -- the resume scanner will
    pick up the most recent checkpoint automatically.
    """
    cmd = [
        "accelerate", "launch",
        "--num_processes", "1",
        "--mixed_precision", cfg["precision"],
        "run_vits_finetuning.py",
        config_path,
    ]
    env = os.environ.copy()
    env["KHMER_EVAL_PATH"] = cfg["paths"]["local_eval"]

    print(f"KHMER_EVAL_PATH={env['KHMER_EVAL_PATH']}")
    print(" ".join(cmd))

    process = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        universal_newlines=True,
        bufsize=1,
        cwd=cfg["repo_dir"],
        env=env,
    )
    try:
        assert process.stdout is not None
        for line in process.stdout:
            print(line, end="", flush=True)
    except KeyboardInterrupt:
        print("\nInterrupted. Checkpoint saved; rerun `make train` to resume.")
        process.terminate()
    process.wait()
    print(f"\nTraining exited with code {process.returncode}")
    return process.returncode


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Build the training JSON config and launch "
            "`accelerate launch run_vits_finetuning.py`. Assumes `make env` "
            "was already run."
        ),
    )
    add_config_arg(parser)
    args = parser.parse_args()
    cfg = load_config(args.config)

    if not preflight(cfg):
        sys.exit(1)

    config, resume_from = build_training_config(cfg)
    config_path = write_config_json(cfg, config)

    subset_id = cfg["subset_id"]
    print(f"\nConfig: {config_path}")
    print(f" subset={subset_id} batch={cfg['batch_size']} "
          f"prec={cfg['precision']} lr={config['learning_rate']}")
    print(f" output_dir={cfg['paths']['output_dir']}")
    print(f" save_total_limit={config['save_total_limit']} "
          f"(keeping all checkpoints)")
    print(f" resume_from={resume_from or 'fresh'}")

    exit_code = launch_training(cfg, config_path)
    sys.exit(exit_code)


if __name__ == "__main__":
    main()
