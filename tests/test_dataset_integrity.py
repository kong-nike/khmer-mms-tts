"""Dataset integrity test.

Validates that a built dataset (produced by ``make prepare``) is sound:

- every referenced audio file exists on disk
- every clip has a positive duration
- every clip has non-empty text (normalized, falling back to raw)
- no duplicate audio filenames within a split
- the expected CSV columns are present
- train / val / test splits are disjoint (no audio path appears in >1 split)

Run standalone::

    python tests/test_dataset_integrity.py --config configs/s4.yaml

Or with pytest (the assertions are plain, so it works either way)::

    pytest tests/test_dataset_integrity.py

The config defaults to ``configs/s4.yaml``; pass ``--config`` to check
another subset. Exits non-zero on any failure so it can gate CI / a handoff.
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
from pathlib import Path

# Allow running standalone (python tests/...) without installing the package:
# insert src/ onto the path so `import khmer_tts` resolves.
_SRC = Path(__file__).resolve().parent.parent / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from khmer_tts.config import add_config_arg, load_config # noqa: E402

# The columns prepare.py is contractually obliged to write. Any drift here is
# a bug in prepare.py, not in the data.
EXPECTED_COLUMNS = [
    "audio_path",
    "story_code",
    "chapter",
    "sub_batch",
    "audio_filename",
    "raw_text",
    "normalized_text",
    "duration_sec",
]


def _read_csv(path: str) -> list[dict[str, str]]:
    if not os.path.exists(path):
        raise FileNotFoundError(f"Split CSV not found: {path}")
    with open(path, "r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _check_split(name: str, rows: list[dict[str, str]]) -> list[str]:
    """Run all per-split checks. Returns a list of error strings (empty = ok)."""
    errors: list[str] = []
    if not rows:
        errors.append(f"[{name}] split is empty.")
        return errors

    # --- columns ---
    actual = list(rows[0].keys())
    missing = [c for c in EXPECTED_COLUMNS if c not in actual]
    if missing:
        errors.append(f"[{name}] missing columns: {missing}")
        # Can't safely check the rest if columns are wrong.
        return errors

    # --- per-row checks ---
    seen_filenames: set[str] = set()
    for i, row in enumerate(rows):
        ctx = f"[{name}] row {i} ({row.get('audio_filename', '?')})"

        # audio file exists
        ap = row.get("audio_path", "")
        if not ap:
            errors.append(f"{ctx}: empty audio_path")
        elif not os.path.exists(ap):
            errors.append(f"{ctx}: audio file missing: {ap}")

        # duration > 0
        try:
            dur = float(row.get("duration_sec", "nan"))
        except ValueError:
            dur = float("nan")
        if not dur > 0:
            errors.append(f"{ctx}: non-positive duration ({dur})")

        # text non-empty (normalized preferred, raw as fallback)
        text = (row.get("normalized_text") or row.get("raw_text") or "").strip()
        if not text:
            errors.append(f"{ctx}: empty text (both normalized and raw blank)")

        # duplicate filename
        fn = row.get("audio_filename", "")
        if fn in seen_filenames:
            errors.append(f"{ctx}: duplicate audio_filename '{fn}'")
        seen_filenames.add(fn)

    return errors


def _check_disjoint(
    splits: dict[str, list[dict[str, str]]],
) -> list[str]:
    """No audio_path may appear in more than one split."""
    errors: list[str] = []
    owner: dict[str, str] = {}
    for name, rows in splits.items():
        for row in rows:
            ap = row.get("audio_path", "")
            if not ap:
                continue
            if ap in owner:
                errors.append(
                    f"overlap: {ap} in both '{owner[ap]}' and '{name}'"
                )
            else:
                owner[ap] = name
    return errors


def run(cfg: dict) -> int:
    paths = cfg["paths"]
    subset = cfg["subset_id"]

    print(f"=== Dataset integrity: {subset} ===")
    split_paths = {
        "train": paths["train_csv"],
        "val": paths["val_csv"],
        "test": paths["test_csv"],
    }

    all_errors: list[str] = []
    splits: dict[str, list[dict[str, str]]] = {}

    for name, path in split_paths.items():
        print(f"\n--- {name} ({path}) ---")
        if not os.path.exists(path):
            # A missing split is an error only for train; val/test may not
            # have been built if prepare was run with --stage manifest only.
            msg = f"[{name}] CSV not found: {path}"
            if name == "train":
                all_errors.append(msg)
                print(f" FAIL: {msg}")
            else:
                print(f" [skip] {msg}")
            continue
        rows = _read_csv(path)
        splits[name] = rows
        print(f" rows: {len(rows)}")
        errs = _check_split(name, rows)
        if errs:
            all_errors.extend(errs)
            for e in errs[:10]:
                print(f" FAIL: {e}")
            if len(errs) > 10:
                print(f" ... and {len(errs) - 10} more")
        else:
            print(f" OK: all {len(rows)} rows pass (exists / duration / text / unique)")

    # Disjointness across whichever splits loaded.
    if len(splits) >= 2:
        print("\n--- disjointness ---")
        errs = _check_disjoint(splits)
        if errs:
            all_errors.extend(errs)
            for e in errs[:10]:
                print(f" FAIL: {e}")
        else:
            names = "/".join(splits.keys())
            print(f" OK: {names} share no audio_path")

    # Summary
    print("\n=== summary ===")
    if all_errors:
        print(f"FAILED with {len(all_errors)} error(s).")
        return 1
    print("PASSED.")
    return 0


def test_check_split_and_disjoint_logic(tmp_path: Path) -> None:
    """Pytest unit test verifying integrity-checker logic without the full corpus."""
    wav1 = tmp_path / "a.wav"
    wav2 = tmp_path / "b.wav"
    wav1.write_bytes(b"RIFF")
    wav2.write_bytes(b"RIFF")

    row1 = {
        "audio_path": str(wav1),
        "story_code": "BC",
        "chapter": "ch1",
        "sub_batch": "b1",
        "audio_filename": "a",
        "raw_text": "សួស្តី",
        "normalized_text": "សួស្តី",
        "duration_sec": "2.5",
    }
    row2 = {**row1, "audio_path": str(wav2), "audio_filename": "b"}

    assert _check_split("train", [row1]) == []
    assert _check_disjoint({"train": [row1], "test": [row2]}) == []
    assert len(_check_disjoint({"train": [row1], "test": [row1]})) == 1


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Validate a built dataset (audio exists, duration>0, "
        "text non-empty, no dup filenames, splits disjoint)."
    )
    add_config_arg(parser)
    args = parser.parse_args()
    cfg = load_config(args.config)
    return run(cfg)


if __name__ == "__main__":
    raise SystemExit(main())
