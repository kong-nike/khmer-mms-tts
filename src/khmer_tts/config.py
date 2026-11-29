"""Load and merge YAML configs in three layers.

Configs are YAML, merged last-writer-wins:

    base.yaml   (committed, shared defaults -- no machine-specific paths)
       ▼  overridden by
    sN.yaml     (committed, per-subset -- subset_id + experiment knobs)
       ▼  overridden by
    local.yaml  (git-ignored, machine-specific -- storage roots + local overrides)

This split lets the same git repo run on different machines without editing
tracked files. base.yaml and sN.yaml are shared and committed; local.yaml
is per-machine and git-ignored (so machine-local overrides such as a shorter
smoke-test ``max_steps`` or GPU-specific ``batch_size``/``precision`` take
precedence over subset defaults). Copy configs/local.yaml.example to
configs/local.yaml on each machine and fill in your paths.

Derived paths (subsets_dir, train_csv, output_dir, model_dir, ...) are not
stored in YAML -- they are computed from the five storage roots (raw_corpus,
processed_dir, project_root, repo_dir, work_dir) by paths.resolve_paths.
This keeps one source of truth: change a root and every derived path follows.

~ and ${ENV_VAR} are expanded in the five storage roots, so you can also use
env vars instead of (or alongside) local.yaml if you prefer.

Usage:

    from khmer_tts.config import load_config
    cfg = load_config("configs/s4.yaml")
    # cfg is a plain dict; derived paths are under cfg["paths"]
"""

from __future__ import annotations

import argparse
import copy
import os
from pathlib import Path
from typing import Any

import yaml

from .paths import resolve_paths

# Directory holding the shipped base + subset configs.
_CONFIGS_DIR = Path(__file__).resolve().parent.parent.parent / "configs"

# Keys that must be present after merging. Fails fast with a clear message
# rather than a KeyError 4 hours into training.
_REQUIRED_KEYS = (
    "subset_id",
    "raw_corpus",
    "processed_dir",
    "project_root",
    "repo_dir",
    "work_dir",
    "batch_size",
    "precision",
    "max_steps",
    "learning_rate",
)


def _deep_merge(base: dict, override: dict) -> dict:
    """Shallow-with-override merge. Top-level keys in ``override`` replace
    those in ``base``; we do not recurse because every config key is a
    scalar. Kept as a separate function in case nested keys are added later.
    """
    out = copy.deepcopy(base)
    out.update(override)
    return out


def _load_yaml(path: str | Path) -> dict[str, Any]:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Config file not found: {path}")
    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Config {path} did not parse to a mapping (got {type(data)}).")
    return data


def load_config(config_path: str | Path) -> dict[str, Any]:
    """Load a subset config, merge over base.yaml, compute derived paths.

    The subset file may be an absolute path or a bare name like ``s4``;
    in the latter case it is resolved against the packaged ``configs/`` dir.
    """
    config_path = Path(config_path)
    # Allow ``--config s4`` as shorthand.
    if not config_path.suffix and not config_path.is_absolute():
        candidate = _CONFIGS_DIR / f"{config_path}.yaml"
        if candidate.is_file():
            config_path = candidate
        else:
            # Maybe they passed the subset_id directly.
            candidate = _CONFIGS_DIR / f"{config_path}"
            if candidate.is_file():
                config_path = candidate

    subset_cfg = _load_yaml(config_path)
    base_path = _CONFIGS_DIR / "base.yaml"
    base_cfg = _load_yaml(base_path) if base_path.is_file() else {}

    # Machine-specific override (git-ignored). This is what lets the same repo
    # run on a laptop and on Lightning AI without editing tracked files: put
    # the 5 storage roots (and any optional local overrides like batch_size or
    # max_steps for smoke tests) here. See configs/local.yaml.example.
    local_path = _CONFIGS_DIR / "local.yaml"
    local_cfg = _load_yaml(local_path) if local_path.is_file() else {}

    # Merge order: base <- subset <- local. Last writer wins (shallow override)
    # so machine-local overrides (e.g., max_steps: 1000 on laptop) take effect.
    cfg = _deep_merge(base_cfg, subset_cfg)
    cfg = _deep_merge(cfg, local_cfg)

    # Record which config files were loaded, so a run can be traced back.
    cfg["_config_path"] = str(config_path)
    cfg["_base_config_path"] = str(base_path)
    cfg["_local_config_path"] = str(local_path) if local_path.is_file() else None

    # Validate required keys.
    missing = [k for k in _REQUIRED_KEYS if k not in cfg]
    if missing:
        # The storage roots are the most likely missing keys -- they live in
        # local.yaml, not base.yaml. Give a targeted message.
        root_keys = {"raw_corpus", "processed_dir", "project_root", "repo_dir", "work_dir"}
        if root_keys & set(missing):
            raise KeyError(
                f"Config missing storage roots: {sorted(root_keys & set(missing))}.\n"
                f"These belong in configs/local.yaml (git-ignored, per-machine).\n"
                f"Fix: copy configs/local.yaml.example -> configs/local.yaml "
                f"and fill in your paths.\n"
                f"  cp configs/local.yaml.example configs/local.yaml\n"
                f"  $EDITOR configs/local.yaml"
            )
        raise KeyError(
            f"Config missing required keys: {missing}. "
            f"Check {config_path} and {base_path}."
        )

    # Expand ~ and ${ENV_VAR} in storage roots so the same config works
    # across machines without edits.
    for key in ("raw_corpus", "processed_dir", "project_root", "repo_dir", "work_dir"):
        if key in cfg and isinstance(cfg[key], str):
            cfg[key] = os.path.expandvars(os.path.expanduser(cfg[key]))

    # Compute derived paths once, attach under cfg["paths"].
    cfg["paths"] = resolve_paths(cfg)

    return cfg


def add_config_arg(parser: argparse.ArgumentParser) -> None:
    """Register the ``--config`` argument on a subcommand's parser.

    Centralised so every stage accepts the same flag and help text.
    """
    parser.add_argument(
        "--config",
        required=True,
        help=(
            "Path to a subset config (configs/s4.yaml) or a bare subset "
            "name (s4). Merged over configs/base.yaml."
        ),
    )


__all__ = ["load_config", "add_config_arg"]
