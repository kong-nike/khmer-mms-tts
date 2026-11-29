"""Unit tests for training resume detection and verified upstream patches."""

from __future__ import annotations

from pathlib import Path

from khmer_tts.train.patches import (
    patch_load_from_disk,
    patch_matplotlib_buffer,
    patch_speaker_id,
)
from khmer_tts.train.run import detect_resume


def test_detect_resume_finds_newest_valid_checkpoint(tmp_path: Path):
    # Valid accelerate checkpoint (.bin + safetensors)
    c2000 = tmp_path / "checkpoint-2000"
    c2000.mkdir()
    (c2000 / "optimizer.bin").write_bytes(b"opt")
    (c2000 / "model.safetensors").write_bytes(b"weights")

    # Valid HF Trainer checkpoint (.pt + pytorch_model.bin)
    c4000 = tmp_path / "checkpoint-4000"
    c4000.mkdir()
    (c4000 / "optimizer.pt").write_bytes(b"opt")
    (c4000 / "pytorch_model.bin").write_bytes(b"weights")

    # Incomplete newer checkpoint (missing optimizer -> must be skipped!)
    c6000 = tmp_path / "checkpoint-6000"
    c6000.mkdir()
    (c6000 / "model.safetensors").write_bytes(b"weights")

    resumed = detect_resume(str(tmp_path))
    assert resumed == str(c4000)


def test_detect_resume_returns_none_when_empty(tmp_path: Path):
    assert detect_resume(str(tmp_path)) is None
    assert detect_resume(str(tmp_path / "missing")) is None


def test_upstream_patches_apply_and_verify(tmp_path: Path):
    run_py = tmp_path / "run_vits_finetuning.py"
    run_py.write_text(
        'import os\n'
        'raw_datasets["train"] = load_dataset("foo", split="train")\n'
        'raw_datasets["eval"] = load_dataset("foo", split="test")\n'
        'x = dict(speaker_id=batch["speaker_id"],)\n',
        encoding="utf-8",
    )

    utils_dir = tmp_path / "utils"
    utils_dir.mkdir()
    plot_py = utils_dir / "plot.py"
    plot_py.write_text(
        "data = np.frombuffer(fig.canvas.tostring_rgb(), dtype=np.uint8)\n"
        "data = data.reshape(fig.canvas.get_width_height()[::-1] + (3,))\n",
        encoding="utf-8",
    )

    patch_speaker_id(str(tmp_path))
    patch_load_from_disk(str(tmp_path))
    patch_matplotlib_buffer(str(tmp_path))

    patched_run = run_py.read_text(encoding="utf-8")
    assert 'batch.get("speaker_id", None)' in patched_run
    assert 'load_from_disk(data_args.dataset_name)' in patched_run
    assert 'KHMER_EVAL_PATH' in patched_run

    patched_plot = plot_py.read_text(encoding="utf-8")
    assert "buffer_rgba()" in patched_plot
    assert "tostring_rgb" not in patched_plot
