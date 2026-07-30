# Upstream patches

This directory documents the three modifications applied to
`ylacombe/finetune-hf-vits` before each training run. The patches are applied
**programmatically** by `khmer_tts/train/patches.py` (not as `.patch` files,
because the upstream has no tagged releases to diff against -- applying
`.patch` would silently no-op on any upstream change, which is worse than a
loud assertion failure).

Each patch function in `patches.py`:

1. Reads the upstream source file.
2. Asserts the expected pattern is present (fails loudly if upstream changed).
3. Applies the replacement.
4. Re-reads the file and asserts the replacement landed.

## Patch A -- `speaker_id` optional in the collator

**File:** `run_vits_finetuning.py`

```python
# before
speaker_id=batch["speaker_id"],
# after
speaker_id=batch.get("speaker_id", None),
```

**Why:** Single-speaker datasets set `speaker_id=0`, but the upstream collator
hard-indexes `batch["speaker_id"]`. Our HF datasets include the column, so this
patch is defensive -- it lets training proceed even if a future dataset variant
omits the column.

## Patch B -- `load_from_disk` for local pre-built datasets

**File:** `run_vits_finetuning.py`

The upstream calls `load_dataset(...)` to fetch from the Hub. We build HF
datasets locally from CSVs (see `khmer_tts/train/build_hf.py`) and load them
with `datasets.load_from_disk`. The eval path is read from the
`KHMER_EVAL_PATH` environment variable so all four subset runs share one eval
set.

```python
# train
raw_datasets["train"] = load_from_disk(data_args.dataset_name)
# eval
raw_datasets["eval"] = load_from_disk(os.environ.get("KHMER_EVAL_PATH", data_args.dataset_name))
```

**Why:** The shared eval set is what makes the S1-S4 data-scale comparison
meaningful -- every subset is scored against the *same* held-out utterances.

## Patch C -- matplotlib `buffer_rgba` compatibility

**File:** `utils/plot.py`

```python
# before
data = np.frombuffer(fig.canvas.tostring_rgb(), dtype=np.uint8)
data = data.reshape(fig.canvas.get_width_height()[::-1] + (3,))
# after
buf = np.frombuffer(fig.canvas.buffer_rgba(), dtype=np.uint8)
width, height = fig.canvas.get_width_height()
data = buf.reshape((height, width, 4))[:, :, :3]
```

**Why:** `tostring_rgb()` was removed in newer matplotlib; `buffer_rgba()` is
the supported replacement. This only affects the inline sample-image logged to
TensorBoard during eval, not training itself.

## Reproducibility note

`configs/base.yaml` has an `upstream_commit` key. Set it to the SHA you patched
against so a future re-clone is byte-identical. Empty means "latest HEAD",
which is fine for development but **not** for a thesis-grade reproduction.
