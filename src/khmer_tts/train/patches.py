"""Programmatic patches for the upstream ``finetune-hf-vits`` repo.

Three small, surgical edits are applied to ``ylacombe/finetune-hf-vits`` before
each training run:

* **Patch A** -- make ``speaker_id`` optional in the data collator.
* **Patch B** -- swap ``load_dataset(...)`` for ``load_from_disk(...)`` so we
  can use the locally-built HF datasets from :mod:`khmer_tts.train.build_hf`
  (and read the eval split from ``$KHMER_EVAL_PATH`` so all four subset runs
  share one held-out eval set).
* **Patch C** -- replace the removed matplotlib ``tostring_rgb()`` call with
  ``buffer_rgba()`` so the inline TensorBoard sample image keeps rendering on
  matplotlib >= 3.10.

Each patch function follows the same defensive pattern: read the file, assert
the *old* pattern is present (loud failure if upstream changed), apply the
replacement, re-read the file, assert the *new* pattern landed, print. The
:func:`apply_all` entry point first runs ``git checkout`` on the two patched
files so the patches are re-applicable across runs (a previous run's edits are
reset to upstream before re-patching).

Preserved from the upstream pipeline:

    Three patches to the upstream script. Each asserts the pattern matched --
    a silent no-op here = a confusing KeyError 4 hours into training.

CLI: this module has no CLI; it is invoked by
:mod:`khmer_tts.train.environment` after the clone step.
"""

from __future__ import annotations

import os
import re
import subprocess


def _run_script(repo_dir: str) -> str:
    """Absolute path to ``run_vits_finetuning.py`` inside the upstream repo."""
    return os.path.join(repo_dir, "run_vits_finetuning.py")


def _plot_file(repo_dir: str) -> str:
    """Absolute path to ``utils/plot.py`` inside the upstream repo."""
    return os.path.join(repo_dir, "utils", "plot.py")


def patch_speaker_id(repo_dir: str) -> None:
    """Patch A: make ``speaker_id`` optional in the data collator.

    Before: ``speaker_id=batch["speaker_id"],``
    After: ``speaker_id=batch.get("speaker_id", None),``

    Single-speaker datasets set ``speaker_id=0``, but the upstream collator
    hard-indexes ``batch["speaker_id"]``. Our HF datasets include the column,
    so this patch is defensive -- it lets training proceed even if a future
    dataset variant omits the column.
    """
    path = _run_script(repo_dir)
    with open(path, encoding="utf-8") as f:
        src = f.read()

    old = 'speaker_id=batch["speaker_id"],'
    new = 'speaker_id=batch.get("speaker_id", None),'
    assert old in src, "Patch A: pattern not found in run_vits_finetuning.py"
    src = src.replace(old, new)

    with open(path, "w", encoding="utf-8") as f:
        f.write(src)

    # Verify
    with open(path, encoding="utf-8") as f:
        verify = f.read()
    assert 'batch.get("speaker_id", None)' in verify, "Patch A verification failed"
    print("Patched run_vits_finetuning.py: A (speaker_id optional) -- verified")


def patch_load_from_disk(repo_dir: str) -> None:
    """Patch B: swap ``load_dataset(...)`` -> ``load_from_disk(...)`` for local datasets.

    Train: ``raw_datasets["train"] = load_from_disk(data_args.dataset_name)``
    Eval: ``raw_datasets["eval"] = load_from_disk(os.environ.get("KHMER_EVAL_PATH", data_args.dataset_name))``

    The shared eval set is what makes the S1-S4 data-scale comparison
    meaningful -- every subset is scored against the *same* held-out
    utterances.
    """
    path = _run_script(repo_dir)
    with open(path, encoding="utf-8") as f:
        src = f.read()

    if "from datasets import load_from_disk" not in src:
        src = "from datasets import load_from_disk\n" + src

    train_re = r'raw_datasets\["train"\]\s*=\s*load_dataset\([^)]*\)'
    eval_re = r'raw_datasets\["eval"\]\s*=\s*load_dataset\([^)]*\)'
    assert re.search(train_re, src, re.DOTALL), "Patch B (train): pattern not found"
    assert re.search(eval_re, src, re.DOTALL), "Patch B (eval): pattern not found"

    src = re.sub(
        train_re,
        'raw_datasets["train"] = load_from_disk(data_args.dataset_name)',
        src, flags=re.DOTALL,
    )
    src = re.sub(
        eval_re,
        'raw_datasets["eval"] = load_from_disk(os.environ.get("KHMER_EVAL_PATH", data_args.dataset_name))',
        src, flags=re.DOTALL,
    )
    # `import os` is already present upstream (lines 7 and 17).

    with open(path, "w", encoding="utf-8") as f:
        f.write(src)

    with open(path, encoding="utf-8") as f:
        verify = f.read()
    assert 'load_from_disk(data_args.dataset_name)' in verify, \
        "Patch B (train) verification failed"
    assert 'KHMER_EVAL_PATH' in verify, "Patch B (eval) verification failed"
    print("Patched run_vits_finetuning.py: B (load_from_disk) -- verified")


def patch_matplotlib_buffer(repo_dir: str) -> None:
    """Patch C: replace matplotlib's removed ``tostring_rgb()`` with ``buffer_rgba()``.

    Before:
        data = np.frombuffer(fig.canvas.tostring_rgb(), dtype=np.uint8)
        data = data.reshape(fig.canvas.get_width_height()[::-1] + (3,))
    After:
        buf = np.frombuffer(fig.canvas.buffer_rgba(), dtype=np.uint8)
        width, height = fig.canvas.get_width_height()
        data = buf.reshape((height, width, 4))[:, :, :3]

    Only affects the inline sample image logged to TensorBoard during eval,
    not training itself.
    """
    path = _plot_file(repo_dir)
    with open(path, encoding="utf-8") as f:
        src = f.read()

    assert "tostring_rgb" in src, "Patch C: tostring_rgb not found in utils/plot.py"
    src = src.replace(
        "data = np.frombuffer(fig.canvas.tostring_rgb(), dtype=np.uint8)",
        "buf = np.frombuffer(fig.canvas.buffer_rgba(), dtype=np.uint8)",
    )
    src = src.replace(
        "data = data.reshape(fig.canvas.get_width_height()[::-1] + (3,))",
        "width, height = fig.canvas.get_width_height()\n"
        " data = buf.reshape((height, width, 4))[:, :, :3]",
    )

    with open(path, "w", encoding="utf-8") as f:
        f.write(src)

    with open(path, encoding="utf-8") as f:
        verify = f.read()
    assert "buffer_rgba()" in verify, "Patch C verification failed"
    assert "tostring_rgb" not in verify, \
        "Patch C: tostring_rgb still present after patch"
    print("Patched utils/plot.py: C (matplotlib buffer_rgba) -- verified")


def apply_all(repo_dir: str) -> None:
    """Apply all three upstream patches to ``repo_dir``.

    Runs ``git checkout`` on the two patched files first so the patches are
    re-applicable across runs (a previous run's edits are reset to upstream
    HEAD before re-patching, which is what the upstream pipeline did).
    """
    run_script = _run_script(repo_dir)
    plot_file = _plot_file(repo_dir)
    # Reset both files to upstream HEAD so patches are re-applicable.
    subprocess.run(
        ["git", "checkout", run_script, plot_file],
        cwd=repo_dir, capture_output=True,
    )
    patch_speaker_id(repo_dir)
    patch_load_from_disk(repo_dir)
    patch_matplotlib_buffer(repo_dir)


__all__ = [
    "patch_speaker_id",
    "patch_load_from_disk",
    "patch_matplotlib_buffer",
    "apply_all",
]
