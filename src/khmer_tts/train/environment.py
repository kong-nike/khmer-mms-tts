"""Environment setup: clone upstream repo, build MAS, convert discriminator.

This module is the ``make env`` stage. It is idempotent -- every step skips
itself if its output already exists, so re-running after a failure resumes
from where it left off.

Pipeline (in order):

    preflight(cfg)               -- print-only sanity checks (GPU, free space,
                                     data CSVs, base model, uroman, MAS).
                                     Never raises -- matches the notebook's
                                     [ok] / [MISSING] / [WARN] style.
    clone_repo(cfg)              -- git clone ylacombe/finetune-hf-vits,
                                     install the repo's requirements.txt,
                                     optionally checkout cfg["upstream_commit"].
    build_mas(cfg)               -- Cython build monotonic_align/monotonic_align/*.so
                                     (the pure-Python fallback is ~50x slower
                                     and would dominate step time).
    convert_discriminator(cfg)   -- run the upstream's converter that remaps
                                     facebook/mms-tts's D_100000.pth
                                     discriminator onto the MMS generator,
                                     producing {model_dir}/model.safetensors.
                                     Run once per language; skipped if
                                     model.safetensors already exists.
    patches.apply_all(repo_dir)  -- apply the three upstream patches
                                     (speaker_id, load_from_disk, buffer_rgba).
                                     Idempotent via git checkout of the two
                                     patched files first.

The preflight block ports Cell 1 of the original Colab notebook, decoupled
from Google Drive: the free-space check now stats ``cfg["project_root"]``
via :func:`os.statvfs` instead of ``/content/drive``.

CLI::

    python -m khmer_tts.train.environment --config s4_19h
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from typing import Any

from khmer_tts.config import add_config_arg, load_config
from khmer_tts.paths import ensure_dirs

from . import patches


def preflight(cfg: dict[str, Any]) -> None:
    """Print-only sanity checks. Never raises -- matches the notebook's
    ``[ok]`` / ``[MISSING]`` / ``[WARN]`` style.

    A 34h run that dies at hour 2 because the base model is missing a
    discriminator is a bad day; this function catches the cheap issues
    up-front. Optional items (MAS not built, base model not yet converted)
    are reported as ``[info]`` because the subsequent ``clone_repo`` /
    ``build_mas`` / ``convert_discriminator`` steps will handle them.
    """
    print("\n=== Pre-flight checklist ===")

    # -- 1. GPU -----------------------------------------------------------------
    try:
        import torch  # noqa: F401  (import for availability check)
        if not torch.cuda.is_available():
            print("[MISSING] GPU: torch.cuda.is_available() == False")
        else:
            gpu_name = torch.cuda.get_device_name(0)
            gpu_mem = torch.cuda.get_device_properties(0).total_memory / 1e9
            print(f"[ok] GPU: {gpu_name}  ({gpu_mem:.1f} GB)")
    except ImportError:
        print("[MISSING] torch not installed -- run `pip install -r requirements.txt` first.")

    # -- 2. project_root free space (was: Drive free space) ---------------------
    # The original notebook checked /content/drive free space; we now check the
    # project_root (which holds checkpoints, exported models, eval outputs --
    # the bulky artefacts). 8 GB is the soft floor before training is likely
    # to die mid-run.
    project_root = cfg["project_root"]
    try:
        if os.path.isdir(project_root):
            stat = os.statvfs(project_root)
            free_gb = (stat.f_frsize * stat.f_bavail) / 1e9
            print(f"[ok] Free space on {project_root}: {free_gb:.1f} GB")
            if free_gb < 8:
                print("  [WARN] Low disk space. Training will likely fail mid-run.")
        else:
            print(f"[MISSING] project_root does not exist yet: {project_root}")
    except Exception as e:
        print(f"[skip] Couldn't check disk space: {e}")

    # -- 3. data_khmer.py outputs exist ----------------------------------------
    # This is the key check that v2 didn't have. If data_khmer.py hasn't been
    # run, the training CSVs won't exist and we fail here instead of 5
    # minutes into the env stage.
    required = [
        ("Training subset", cfg["paths"]["train_csv"]),
        ("Shared test set", cfg["paths"]["test_csv"]),
        ("Unified manifest", cfg["paths"]["manifest_csv"]),
        ("Dataset stats",
         os.path.join(cfg["paths"]["analysis_dir"], "dataset_statistics.csv")),
    ]
    for label, path in required:
        if os.path.exists(path):
            print(f"[ok] {label}: {path}")
        else:
            print(f"[MISSING] {label}: {path}")
            print("         Run `make prepare` first.")

    # -- 4. Base model + discriminator -----------------------------------------
    model_dir = cfg["paths"]["model_dir"]
    has_model = (os.path.exists(os.path.join(model_dir, "model.safetensors"))
                 or os.path.exists(os.path.join(model_dir, "pytorch_model.bin")))
    has_config = os.path.exists(os.path.join(model_dir, "config.json"))
    if has_model and has_config:
        print(f"[ok] Base model present: {model_dir}")
    elif has_model and not has_config:
        print(f"[WARN] Weights found but no config.json in {model_dir}")
        print("       convert_discriminator() will handle this.")
    else:
        print(f"[info] Base model not yet converted. convert_discriminator() will handle this.")

    # -- 5. uroman check --------------------------------------------------------
    # mms-tts-khm should NOT need uroman, but verify from the tokenizer config.
    try:
        from transformers import VitsTokenizer
        tok = VitsTokenizer.from_pretrained(cfg["base_model_id"])
        if getattr(tok, "is_uroman", False):
            print("[ACTION] mms-tts-khm needs uroman. Clone it and set uroman_path in config.")
        else:
            print(f"[ok] {cfg['base_model_id']} does not need uroman (is_uroman=False)")
    except Exception as e:
        print(f"[skip] Couldn't verify uroman yet: {e}")

    # -- 6. MAS compiled? -------------------------------------------------------
    mas_inner = os.path.join(cfg["repo_dir"], "monotonic_align", "monotonic_align")
    mas_built = (
        os.path.isdir(mas_inner)
        and any(f.endswith(".so") for f in os.listdir(mas_inner))
    )
    if mas_built:
        print("[ok] Monotonic align already compiled")
    else:
        print("[info] MAS not built yet -- build_mas() will compile it")

    print("=== Pre-flight done. Address any [ACTION]/[WARN]/[MISSING] items. ===\n")


def clone_repo(cfg: dict[str, Any]) -> None:
    """Clone ``ylacombe/finetune-hf-vits`` into ``cfg["repo_dir"]``.

    If ``cfg["upstream_commit"]`` is non-empty, the repo is fully cloned and
    that SHA is checked out (overrides HEAD) so re-clones are byte-identical.
    Otherwise a shallow ``--depth 1`` clone is performed.

    Idempotent: skipped if ``run_vits_finetuning.py`` already exists in the
    target directory. The upstream repo's own ``requirements.txt`` is
    pip-installed (separate from our top-level requirements.txt -- it pulls
    Cython and other build deps needed by MAS).
    """
    repo_dir = cfg["repo_dir"]
    if os.path.exists(os.path.join(repo_dir, "run_vits_finetuning.py")):
        print(f"[skip] Repo already cloned: {repo_dir}")
        return
    if os.path.exists(repo_dir):
        shutil.rmtree(repo_dir)

    upstream_url = cfg["upstream_url"]
    upstream_commit = (cfg.get("upstream_commit") or "").strip()
    if upstream_commit:
        # Full clone so the specific SHA is reachable.
        subprocess.check_call(["git", "clone", upstream_url, repo_dir])
        subprocess.check_call(
            ["git", "checkout", upstream_commit], cwd=repo_dir,
        )
        print(f"Checked out upstream commit {upstream_commit[:12]}")
    else:
        subprocess.check_call(
            ["git", "clone", "--depth", "1", upstream_url, repo_dir],
        )

    # Install the upstream repo's own requirements (Cython, etc.) -- separate
    # from our top-level requirements.txt.
    repo_reqs = os.path.join(repo_dir, "requirements.txt")
    if os.path.exists(repo_reqs):
        subprocess.check_call(
            [sys.executable, "-m", "pip", "install", "-q", "-r", repo_reqs],
        )
    assert os.path.exists(os.path.join(repo_dir, "run_vits_finetuning.py")), \
        "clone succeeded but run_vits_finetuning.py missing"
    print(f"Repo ready: {repo_dir}")


def build_mas(cfg: dict[str, Any]) -> None:
    """Cython-build ``monotonic_align``.

    MAS finds the optimal text<->audio alignment matrix. Pure-Python fallback
    is ~50x slower and would dominate step time.

    Idempotent: skipped if a ``.so`` is already present under
    ``{repo_dir}/monotonic_align/monotonic_align/``.
    """
    repo_dir = cfg["repo_dir"]
    mas_dir = os.path.join(repo_dir, "monotonic_align")
    inner = os.path.join(mas_dir, "monotonic_align")
    if os.path.isdir(inner):
        so_files = [f for f in os.listdir(inner) if f.endswith(".so")]
        if so_files:
            print(f"[skip] MAS already built: {so_files}")
            return
    os.makedirs(inner, exist_ok=True)

    result = subprocess.run(
        [sys.executable, "setup.py", "build_ext", "--inplace"],
        cwd=mas_dir, capture_output=True, text=True,
    )
    if result.returncode != 0:
        print(result.stderr)
        raise SystemExit("MAS build failed.")
    so_files = [f for f in os.listdir(inner) if f.endswith(".so")]
    assert so_files, "build reported success but no .so produced"
    print(f"MAS built: {so_files}")


def convert_discriminator(cfg: dict[str, Any]) -> None:
    """Convert the upstream MMS discriminator onto the local model dir.

    ``facebook/mms-tts-khm`` ships a generator only. VITS fine-tuning needs a
    discriminator too (it's a GAN). The repo's converter script downloads
    ``facebook/mms-tts``'s ``D_100000.pth``, remaps keys, and saves a unified
    checkpoint at ``cfg["paths"]["model_dir"]``.

    Idempotent: skipped if ``{model_dir}/model.safetensors`` already exists.
    """
    repo_dir = cfg["repo_dir"]
    model_dir = cfg["paths"]["model_dir"]
    if os.path.exists(os.path.join(model_dir, "model.safetensors")):
        print(f"[skip] Discriminator already converted: {model_dir}")
        return
    ensure_dirs(model_dir)
    print("Converting discriminator for mms-tts-khm (one-time)...")
    subprocess.check_call([
        sys.executable,
        os.path.join(repo_dir, "convert_original_discriminator_checkpoint.py"),
        "--language_code", "khm",
        "--pytorch_dump_folder_path", model_dir,
    ])
    print(f"Done. Converted checkpoint at {model_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Clone upstream, build MAS, convert discriminator, apply patches. "
            "Idempotent: each step skips itself if its output already exists."
        ),
    )
    add_config_arg(parser)
    args = parser.parse_args()
    cfg = load_config(args.config)

    preflight(cfg)
    clone_repo(cfg)
    build_mas(cfg)
    convert_discriminator(cfg)
    patches.apply_all(cfg["repo_dir"])
    print("\nEnvironment ready. Next: `make train`.")


if __name__ == "__main__":
    main()
