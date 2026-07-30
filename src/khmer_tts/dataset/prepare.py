"""Phase 1 + Phase 9-prep: dataset verification and subset construction.

This module ports Cell 1 (dataset scanner + unified manifest +
dataset_statistics.csv) and Cell 2 (stratified train/val/test split + the
cumulative S1_5h / S2_10h / S3_15h / S4_19h chunk design) of
``data_khmer.ipynb`` into Colab-decoupled Python.

Two public entry points:

  - :func:`build_manifest` -- scan ``cfg["raw_corpus"]`` for story folders,
    read every ``transcript.csv``, parse WAV headers for per-clip duration,
    write ``cfg["paths"]["manifest_csv"]`` and
    ``{analysis_dir}/dataset_statistics.csv``.

  - :func:`build_subsets` -- read the manifest, build the shared val/test
    split (stratified by story+chapter), carve the training pool into three
    non-overlapping 5h chunks, and write the four cumulative subset CSVs
    (plus ``shared_val.csv`` / ``shared_test.csv`` / ``subset_summary.csv``)
    into ``cfg["paths"]["subsets_dir"]``.

Design notes (copied from the original Cell 2 docstring so the methodology
chapter stays auditable):

  - Shared val/test split (5%/5%) stratified by (story, chapter).
  - Training pool is shuffled (SEED=42) to interleave clips across stories.
  - For each story, the story's pool is independently shuffled, then carved
    into N=3 consecutive non-overlapping segments sized proportionally to
    that story's share of the overall pool.
  - Subset S1_5h  = chunk A
  - Subset S2_10h = chunk A + chunk B
  - Subset S3_15h = chunk A + chunk B + chunk C
  - Subset S4_19h = full training pool

Low-diversity axis REMOVED (was present in the original notebook).
Rationale: see alignment review -- one independent variable (scale) only.

Reference (prior work in same lab):
  Channa, M. (2025). End-to-End Khmer Text-to-Speech (TTS) Model.
  CADT / IDRI Internship Report. Supervisor: Mr. Pov Phannet.
  Advisor: Ms. Lay Puthineath. Defense: 20 Aug 2025.
"""

from __future__ import annotations

import csv
import os
import random
from collections import defaultdict
from pathlib import Path
from typing import Any

from tqdm.auto import tqdm

from khmer_tts.config import add_config_arg, load_config
from khmer_tts.paths import ensure_dirs

from .manifest import (
    MANIFEST_FIELDNAMES,
    STORY_CODE_MAP,
    get_wav_duration,
    read_csv_rows,
    write_dict_csv,
    write_rows_csv,
)


# ---------------------------------------------------------------------------
# Cell 1 -- Phase 1: Dataset Scanner & Unified Manifest + dataset_statistics.csv
# ---------------------------------------------------------------------------

def build_manifest(cfg: dict[str, Any]) -> None:
    """Scan ``cfg["raw_corpus"]`` and build the unified manifest.

    Walks ``raw_corpus`` for story folders (mapped to short codes via
    :data:`STORY_CODE_MAP`), then ``chapter`` folders, then ``sub_batch``
    folders, reading each ``transcript.csv``. For every clip the WAV header
    is parsed (no full audio load) to compute duration.

    Outputs:

      - ``cfg["paths"]["manifest_csv"]`` -- per-clip records with columns
        :data:`MANIFEST_FIELDNAMES`.
      - ``{cfg["paths"]["analysis_dir"]}/dataset_statistics.csv`` -- corpus
        level summary (total utterances, hours, average duration, etc.).

    Idempotency: this function always overwrites both outputs. The scan is
    cheap enough (header-only WAV reads) that guarding with "skip if exists"
    was judged unnecessary in the original notebook; we preserve that
    behaviour.
    """
    scan_dir = cfg["raw_corpus"]
    manifest_output = cfg["paths"]["manifest_csv"]
    analysis_dir = cfg["paths"]["analysis_dir"]
    stats_output = os.path.join(analysis_dir, "dataset_statistics.csv")
    ensure_dirs(analysis_dir, os.path.dirname(manifest_output))

    # -- MAIN SCAN --
    all_records: list[dict[str, Any]] = []
    story_stats: dict[str, dict[str, Any]] = defaultdict(
        lambda: {'clips': 0, 'duration': 0.0}
    )

    base = Path(scan_dir)
    story_folders = sorted([
        d for d in base.iterdir() if d.is_dir() and not d.name.startswith('.')
    ])

    # First pass: count total items for accurate progress bars.
    total_estimated = 0
    folder_info: list[tuple] = []
    for story_folder in story_folders:
        story_code = STORY_CODE_MAP.get(story_folder.name, 'UNKNOWN')
        chapter_folders = sorted([c for c in story_folder.iterdir() if c.is_dir()])
        for chapter_folder in chapter_folders:
            sub_folders = sorted([s for s in chapter_folder.iterdir() if s.is_dir()])
            for sub_folder in sub_folders:
                transcript_file = sub_folder / 'transcript.csv'
                if transcript_file.exists():
                    with open(transcript_file, 'r', encoding='utf-8') as f:
                        # Original note: the +1 accounts for the header row
                        # that DictReader consumes. This is a rough estimate
                        # used only for the progress bar.
                        num_rows = sum(1 for _ in csv.DictReader(f)) + 1
                    total_estimated += num_rows
                    folder_info.append(
                        (story_folder, story_code, chapter_folder, sub_folder, num_rows)
                    )

    print(f"  Scanning dataset from: {scan_dir}")
    print(f"   Found {len(story_folders)} story folders, "
          f"~{total_estimated:,} estimated rows\n")

    story_pbar = tqdm(
        story_folders, desc="  Stories", unit="story",
        bar_format='{desc} {n_fmt}/{total_fmt} [{bar:30}] {percentage:3.0f}% | {elapsed}<{remaining}',
    )

    for story_folder in story_pbar:
        story_code = STORY_CODE_MAP.get(story_folder.name, 'UNKNOWN')
        story_pbar.set_postfix_str(f"Processing: {story_folder.name[:30]}")

        this_story_folders = [
            (sf, sc, cf, subf, nr)
            for sf, sc, cf, subf, nr in folder_info
            if sf == story_folder
        ]
        sub_pbar = tqdm(
            this_story_folders, desc="     Sub-folders", unit="folder",
            leave=False,
            bar_format='{desc} {n_fmt}/{total_fmt} [{bar:20}] {percentage:3.0f}%',
        )

        for story_folder_item, story_code, chapter_folder, sub_folder, num_rows in sub_pbar:
            sub_pbar.set_postfix_str(sub_folder.name[:20])
            transcript_file = sub_folder / 'transcript.csv'
            if not transcript_file.exists():
                continue
            with open(transcript_file, 'r', encoding='utf-8') as f:
                rows = list(csv.DictReader(f))
            row_pbar = tqdm(
                rows, desc="        Rows", unit="clip", leave=False,
                bar_format='{desc} {n_fmt}/{total_fmt} [{bar:15}] {percentage:3.0f}% | {elapsed}',
            )

            for row in row_pbar:
                audio_filename = row.get('audio_filename', '').strip()
                raw_text = row.get('raw_text', '').strip()
                norm_text = row.get('normalized_text', '').strip()
                audio_path = str(sub_folder / f"{audio_filename}.wav")
                duration = -1.0
                if os.path.exists(audio_path):
                    duration = get_wav_duration(audio_path)
                all_records.append({
                    'audio_path': audio_path,
                    'story_code': story_code,
                    'chapter': chapter_folder.name,
                    'sub_batch': sub_folder.name,
                    'audio_filename': audio_filename,
                    'raw_text': raw_text,
                    'normalized_text': norm_text,
                    'duration_sec': duration,
                })
                if duration > 0:
                    story_stats[story_code]['clips'] += 1
                    story_stats[story_code]['duration'] += duration

        clips = story_stats[story_code]['clips']
        hrs = story_stats[story_code]['duration'] / 3600
        story_pbar.set_postfix_str(f"  {story_code}: {clips:>5} clips, {hrs:>5.2f}h")

    # -- WRITE MANIFEST --
    write_dict_csv(manifest_output, MANIFEST_FIELDNAMES, all_records)

    # -- WRITE dataset_statistics.csv (Phase 1 deliverable) --
    total_clips = sum(s['clips'] for s in story_stats.values())
    total_sec = sum(s['duration'] for s in story_stats.values())
    total_hrs = total_sec / 3600
    avg_dur = total_sec / total_clips if total_clips > 0 else 0
    invalid = sum(1 for r in all_records if float(r['duration_sec']) < 0)
    total_chars = sum(len(r.get('normalized_text', '')) for r in all_records)
    # Pre-segmentation word count: split on whitespace (rough estimate; the
    # true word count comes from Phase 2 segmentation). Useful as a sanity
    # check.
    total_words_approx = sum(
        len(r.get('normalized_text', '').split()) for r in all_records
    )
    num_stories = len(story_stats)
    num_chapters = len(set(
        (r['story_code'], r['chapter']) for r in all_records
    ))

    stats_rows = [
        ('total_utterances', total_clips),
        ('total_duration_hours', round(total_hrs, 4)),
        ('total_duration_seconds', round(total_sec, 2)),
        ('average_duration_sec', round(avg_dur, 4)),
        ('female_speakers', 1),  # single-speaker dataset by design
        ('total_characters', total_chars),
        ('total_words_approx', total_words_approx),  # whitespace split, pre-segmentation
        ('num_stories', num_stories),
        ('num_chapters', num_chapters),
        ('invalid_durations', invalid),
    ]
    write_rows_csv(stats_output, ['metric', 'value'], stats_rows)

    # -- SUMMARY --
    print(f"\n{'=' * 60}")
    print(f"  MANIFEST SAVED:      {manifest_output}")
    print(f"  STATISTICS SAVED:    {stats_output}")
    print(f"  Total clips:         {total_clips:,}")
    print(f"  Total duration:      {total_hrs:.2f} hours")
    print(f"  Average duration:    {avg_dur:.2f} s")
    print(f"  Total characters:    {total_chars:,}")
    print(f"  Total words (approx):{total_words_approx:,}")
    print(f"  Stories:             {num_stories}")
    print(f"  Chapters:            {num_chapters}")
    print(f"  Invalid durations:   {invalid}")


# ---------------------------------------------------------------------------
# Cell 2 -- Phase 9-prep: Stratified Subset Extraction
# ---------------------------------------------------------------------------

# Subset split constants (copied verbatim from Cell 2).
SEED = 42
VAL_FRACTION = 0.05
TEST_FRACTION = 0.05
CHUNK_HOURS = 5.0
N_CHUNKS = 3  # produces 5h, 10h, 15h cumulative + Full


def build_stratified_chunks(
    pool_by_story: dict[str, list[dict[str, str]]],
    pool_total_hours: float,
    chunk_hours: float,
    n_chunks: int,
    rng: random.Random,
) -> list[list[dict[str, str]]]:
    """Stratified non-overlapping chunk builder.

    For each story, shuffle its pool independently, then carve off
    ``n_chunks`` consecutive, non-overlapping segments sized proportionally
    to that story's share of the overall pool. ``chunk[i]`` across all
    stories forms one clean ``chunk_hours``-sized, story-proportional block.

    Faithfully copied from Cell 2.
    """
    chunks: list[list[dict[str, str]]] = [[] for _ in range(n_chunks)]
    for story, story_records in pool_by_story.items():
        recs = list(story_records)
        rng.shuffle(recs)
        story_total_sec = sum(float(r['duration_sec']) for r in recs)
        story_fraction = story_total_sec / (pool_total_hours * 3600)
        idx = 0
        for i in range(n_chunks):
            target_sec = chunk_hours * 3600 * story_fraction
            acc = 0.0
            while idx < len(recs) and acc < target_sec:
                r = recs[idx]
                chunks[i].append(r)
                acc += float(r['duration_sec'])
                idx += 1
    return chunks


def build_subsets(cfg: dict[str, Any]) -> None:
    """Build shared val/test + the four cumulative training subsets.

    Reads ``cfg["paths"]["manifest_csv"]``, applies the SEED=42 shuffle +
    stratified 5%/5% val/test split, carves the training pool into three
    5h chunks, and writes:

      - ``cfg["paths"]["val_csv"]``   (shared_val.csv)
      - ``cfg["paths"]["test_csv"]``  (shared_test.csv)
      - ``cfg["paths"]["subsets_dir"]/subset_S1_5h.csv``
      - ``cfg["paths"]["subsets_dir"]/subset_S2_10h.csv``
      - ``cfg["paths"]["subsets_dir"]/subset_S3_15h.csv``
      - ``cfg["paths"]["subsets_dir"]/subset_S4_19h.csv``
      - ``cfg["paths"]["subsets_dir"]/subset_summary.csv``

    All four subset CSVs are written regardless of ``cfg["subset_id"]``:
    they share the same val/test pool and are cumulative, so building one
    requires building all. Downstream stages select the configured subset
    via ``cfg["paths"]["train_csv"]``.

    Idempotency: always overwrites. Re-running with the same SEED produces
    byte-identical output.
    """
    manifest_path = cfg["paths"]["manifest_csv"]
    subsets_dir = cfg["paths"]["subsets_dir"]
    ensure_dirs(subsets_dir)

    records = read_csv_rows(manifest_path)
    if not records:
        raise FileNotFoundError(
            f"Manifest not found or empty: {manifest_path}. "
            f"Run `python -m khmer_tts.dataset.prepare --config <cfg> --stage manifest` first."
        )
    valid_records = [r for r in records if float(r.get('duration_sec', -1)) > 0]
    print(f"  Total rows: {len(records)}, Valid: {len(valid_records)}")

    # -- SHUFFLE MANIFEST BEFORE ANY SEPARATION --
    rng_manifest = random.Random(SEED)
    rng_manifest.shuffle(valid_records)
    print("  Manifest shuffled (SEED=42) - clips from different stories are now interleaved")

    # -- CREATE SHARED VAL + TEST (stratified by story+chapter) --
    rng = random.Random(SEED)
    chapter_groups: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
    for r in valid_records:
        key = (r['story_code'], r.get('chapter', 'unknown'))
        chapter_groups[key].append(r)

    val_records: list[dict[str, str]] = []
    test_records: list[dict[str, str]] = []
    train_pool_records: list[dict[str, str]] = []
    for (code, chapter), group in sorted(chapter_groups.items()):
        rng.shuffle(group)
        n = len(group)
        n_val = max(1, round(n * VAL_FRACTION))
        n_test = max(1, round(n * TEST_FRACTION))
        if n_val + n_test >= n:
            n_val, n_test = max(1, n // 10), max(1, n // 10)
        val_records.extend(group[:n_val])
        test_records.extend(group[n_val:n_val + n_test])
        train_pool_records.extend(group[n_val + n_test:])

    # -- SHUFFLE TRAIN POOL AGAIN (mixes stories thoroughly) --
    rng_pool = random.Random(SEED + 50)
    rng_pool.shuffle(train_pool_records)

    val_dur = sum(float(r['duration_sec']) for r in val_records) / 3600
    test_dur = sum(float(r['duration_sec']) for r in test_records) / 3600
    train_dur = sum(float(r['duration_sec']) for r in train_pool_records) / 3600
    total_all = val_dur + test_dur + train_dur

    print(f"\n  Split summary (after shuffle):")
    print(f"   Val:    {len(val_records):>5} clips, {val_dur:.2f}h ({val_dur / total_all * 100:.1f}%)")
    print(f"   Test:   {len(test_records):>5} clips, {test_dur:.2f}h ({test_dur / total_all * 100:.1f}%)")
    print(f"   Train:  {len(train_pool_records):>5} clips, {train_dur:.2f}h ({train_dur / total_all * 100:.1f}%)")

    for recs, path in [
        (val_records, cfg["paths"]["val_csv"]),
        (test_records, cfg["paths"]["test_csv"]),
    ]:
        write_dict_csv(path, MANIFEST_FIELDNAMES, recs)

    # -- POOL BY STORY --
    pool_by_story: dict[str, list[dict[str, str]]] = defaultdict(list)
    for r in train_pool_records:
        pool_by_story[r['story_code']].append(r)

    pool_story_counts = {code: len(g) for code, g in sorted(pool_by_story.items())}
    pool_total_clips = len(train_pool_records)
    pool_total_dur = train_dur

    print(f"\n  Training pool story distribution:")
    for code, count in sorted(pool_story_counts.items()):
        dur = sum(float(r['duration_sec']) for r in pool_by_story[code]) / 3600
        print(f"     {code}: {count:>5} clips ({count / pool_total_clips * 100:.1f}%), {dur:.2f}h")

    # -- 3x5h NON-OVERLAPPING CHUNK DESIGN --
    rng_chunks = random.Random(SEED + 300)
    chunk_A, chunk_B, chunk_C = build_stratified_chunks(
        pool_by_story, pool_total_dur, CHUNK_HOURS, N_CHUNKS, rng_chunks
    )

    # Cumulative subsets (low-diversity axis removed)
    subsets = {
        'S1_5h': chunk_A,
        'S2_10h': chunk_A + chunk_B,
        'S3_15h': chunk_A + chunk_B + chunk_C,
        'S4_19h': list(train_pool_records),
    }

    # -- SAVE ALL SUBSETS --
    summary_rows = []
    for subset_id, subset in subsets.items():
        out_path = os.path.join(subsets_dir, f"subset_{subset_id}.csv")
        write_dict_csv(out_path, MANIFEST_FIELDNAMES, subset)
        dur = sum(float(r['duration_sec']) for r in subset) / 3600
        stories = len(set(r['story_code'] for r in subset))
        summary_rows.append({
            'subset': subset_id, 'clips': len(subset),
            'hours': round(dur, 2), 'stories': stories,
        })

    # -- PRINT COMPARISON TABLE --
    print(f"\n{'=' * 60}")
    print("SUBSET COMPARISON - 3x5h CUMULATIVE CHUNK DESIGN")
    print(f"{'=' * 60}")
    print(f"{'Subset':<12} {'Clips':>7} {'Hours':>7} {'Stories':>8}")
    print(f"{'-' * 40}")
    for s in summary_rows:
        print(f"{s['subset']:<12} {s['clips']:>7,} {s['hours']:>7.2f} {s['stories']:>8}")

    # Save subset summary.
    subset_summary_path = os.path.join(subsets_dir, "subset_summary.csv")
    write_dict_csv(
        subset_summary_path,
        ['subset', 'clips', 'hours', 'stories'],
        summary_rows,
    )
    print(f"\n  Saved: {subset_summary_path}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _run_stage(cfg: dict[str, Any], stage: str) -> None:
    if stage in ("manifest", "all"):
        build_manifest(cfg)
    if stage in ("subsets", "all"):
        build_subsets(cfg)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Build unified manifest + S1-S4 subsets + splits."
    )
    add_config_arg(parser)
    parser.add_argument(
        "--stage",
        choices=["manifest", "subsets", "all"],
        default="all",
        help=(
            "Which stage to run. 'manifest' scans raw_corpus and writes "
            "unified_manifest.csv + dataset_statistics.csv. 'subsets' reads "
            "the manifest and writes shared_val/test + the four subset CSVs. "
            "'all' runs both, in order."
        ),
    )
    args = parser.parse_args()
    cfg = load_config(args.config)
    _run_stage(cfg, args.stage)
