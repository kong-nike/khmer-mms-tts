# Patches to the upstream repository

This directory documents three modifications that `khmer_tts/train/patches.py`
applies to `ylacombe/finetune-hf-vits` before each training run.

The patches are applied in Python (not as `.patch` files), because the
upstream repo has no tagged releases to diff against. A `.patch` file would
silently no-op if upstream changed; the Python version asserts the expected
pattern is present, so an upstream change fails loudly instead of being
ignored.

Each patch function in `patches.py`:

1. Reads the upstream source file.
2. Asserts the expected pattern is present (fails loudly if upstream changed).
3. Applies the replacement.
4. Re-reads the file and asserts the replacement landed.

## Patch A -- make `speaker_id` optional in the collator

**File:** `run_vits_finetuning.py`

```python
# before
speaker_id=batch["speaker_id"],
# after
speaker_id=batch.get("speaker_id", None),
```

**Why:** The upstream collator reads `batch["speaker_id"]` directly, which
crashes if the column is missing. Single-speaker datasets set `speaker_id=0`,
and the datasets this pipeline builds do include the column -- but using
`.get(..., None)` is safer. It lets training proceed even if a future dataset
variant omits the column.

## Patch B -- load local datasets with `load_from_disk`

**File:** `run_vits_finetuning.py`

The upstream calls `load_dataset(...)` to fetch a dataset from the Hugging
Face Hub. This pipeline builds datasets locally from CSVs (see
`khmer_tts/train/build_hf.py`) and loads them with `datasets.load_from_disk`
instead. The eval path is read from the `KHMER_EVAL_PATH` environment
variable so every subset run shares one eval set.

```python
# train
raw_datasets["train"] = load_from_disk(data_args.dataset_name)
# eval
raw_datasets["eval"] = load_from_disk(os.environ.get("KHMER_EVAL_PATH", data_args.dataset_name))
```

**Why:** The shared eval set is what makes the S1-S4 data-scale comparison
meaningful. Every subset is scored against the same held-out utterances, so
the only variable between runs is training-set size.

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

**Why:** `tostring_rgb()` was removed in newer matplotlib versions;
`buffer_rgba()` is the supported replacement. This only affects the inline
sample image logged to TensorBoard during eval -- it does not affect training
itself.

## Reproducibility

`configs/base.yaml` has an `upstream_commit` key. Set it to the commit SHA you
patched against so a future re-clone is byte-identical. Empty means "latest
HEAD", which is fine for development but not reproducible enough for a
thesis-grade result.
