"""Unit tests for YAML configuration loading, merge precedence, and paths."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

import khmer_tts.config as cfg_mod


def _write_yaml(path: Path, data: dict) -> None:
    path.write_text(yaml.safe_dump(data), encoding="utf-8")


def test_merge_precedence_local_overrides_subset(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """base <- subset <- local: machine-local overrides (e.g. smoke-test max_steps) win."""
    _write_yaml(
        tmp_path / "base.yaml",
        {
            "subset_id": "S4",
            "batch_size": 16,
            "precision": "fp16",
            "max_steps": 100000,
            "learning_rate": 2e-5,
        },
    )
    _write_yaml(
        tmp_path / "s1.yaml",
        {
            "subset_id": "S1",
            "max_steps": 30000,
        },
    )
    _write_yaml(
        tmp_path / "local.yaml",
        {
            "raw_corpus": str(tmp_path / "raw"),
            "processed_dir": str(tmp_path / "processed"),
            "project_root": str(tmp_path / "out"),
            "repo_dir": str(tmp_path / "repo"),
            "work_dir": str(tmp_path / "work"),
            "max_steps": 1000,
            "batch_size": 8,
        },
    )

    monkeypatch.setattr(cfg_mod, "_CONFIGS_DIR", tmp_path)
    cfg = cfg_mod.load_config("s1")

    assert cfg["subset_id"] == "S1"
    assert cfg["max_steps"] == 1000
    assert cfg["batch_size"] == 8
    assert cfg["paths"]["train_csv"].endswith("subset_S1.csv")
    assert cfg["paths"]["val_csv"].endswith("shared_val.csv")
    assert cfg["paths"]["test_csv"].endswith("shared_test.csv")


def test_missing_storage_roots_raises_helpful_keyerror(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    _write_yaml(
        tmp_path / "base.yaml",
        {"batch_size": 16, "precision": "fp16", "max_steps": 100000, "learning_rate": 2e-5},
    )
    _write_yaml(tmp_path / "s4.yaml", {"subset_id": "S4"})

    monkeypatch.setattr(cfg_mod, "_CONFIGS_DIR", tmp_path)
    with pytest.raises(KeyError, match="local.yaml"):
        cfg_mod.load_config("s4")


def test_shipped_subset_configs_parse_cleanly():
    """All committed configs in configs/ must parse without merge conflicts."""
    repo_configs = Path(__file__).resolve().parent.parent / "configs"
    expected = {"s1": ("S1", 30000), "s2": ("S2", 60000), "s3": ("S3", 88000), "s4": ("S4", 100000)}
    for name, (sid, steps) in expected.items():
        data = yaml.safe_load((repo_configs / f"{name}.yaml").read_text(encoding="utf-8"))
        assert data["subset_id"] == sid
        assert data["max_steps"] == steps
