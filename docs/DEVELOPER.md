# Developer Guide

This document explains how the pipeline is engineered: what comes from the
upstream repository, what we added, how the stages connect, and how to
reproduce the S1-S4 experiments. Read this alongside `patches/README.md`.

## 1. What is inherited from upstream `finetune-hf-vits`?

The upstream repository is
[`ylacombe/finetune-hf-vits`](https://github.com/ylacombe/finetune-hf-vits),
cloned into `cfg["repo_dir"]` by `train.environment.clone_repo`. We use four
pieces of it directly:

| Upstream artefact | Used by | Notes |
|---|---|---|
| `run_vits_finetuning.py` | `train.run` (launched via `accelerate`) | The training loop. We patch it (see below) but do not rewrite it. |
| `monotonic_align/` (Cython) | compiled in `train.environment.build_mas` | Monotonic Alignment Search finds optimal text-audio alignment. Pure-Python fallback is ~50x slower. |
| `convert_original_discriminator_checkpoint.py` | `train.environment.convert_discriminator` | `facebook/mms-tts-khm` ships a generator only; VITS fine-tuning needs a discriminator (it's a GAN). This script downloads `D_100000.pth`, remaps keys, saves a unified checkpoint. |
| VITS model + loss recipe | implicit (via the script) | The five-term GAN loss (mel / KL / duration / disc / gen / fmaps) and the `weight_*` values in `configs/base.yaml` are upstream's recipe, not ours. |

We do **not** vendor the upstream code into our repo. It is cloned at runtime.
`configs/base.yaml` has an `upstream_commit` key set it to pin a SHA for
thesis-grade reproducibility.

## 2. What modifications did we make?

Four things, all in our codebase (the upstream files are patched in-place at
runtime by `train.patches.apply_all`, never committed):

### 2a. Three upstream patches (`src/khmer_tts/train/patches.py`, `patches/README.md`)

- **Patch A** `speaker_id` optional in the data collator. Single-speaker
  datasets set `speaker_id=0`, but upstream hard-indexes `batch["speaker_id"]`.
  Defensive: lets training proceed if a future dataset variant omits the column.
- **Patch B** `load_from_disk` instead of `load_dataset`. Upstream fetches
  from the Hub; we build HF datasets locally from CSVs. The validation path is
  read from the `KHMER_EVAL_PATH` env var so **all four subset runs share one
  validation set** (`shared_val.csv`), keeping `shared_test.csv` strictly held
  out for final objective evaluation.
- **Patch C** matplotlib `buffer_rgba()` replaces the removed `tostring_rgb()`.
  Affects only the inline TensorBoard sample image, not training.

Each patch asserts its pattern is present before replacing, then re-reads and
asserts the replacement landed. A silent no-op is impossible upstream changes
fail loudly.

### 2b. CSV -> HuggingFace dataset bridge (`src/khmer_tts/train/build_hf.py`)

`dataset.prepare` writes plain CSVs (`subset_S4.csv`, `shared_val.csv`,
`shared_test.csv`). `build_hf.csv_to_hf_dataset` reads a CSV, renames
`audio_path -> audio` and `normalized_text -> text`, adds `speaker_id=0`,
casts the audio column to `Audio(sampling_rate=16000)`, and `save_to_disk`s
the result. Training uses `subset_<S>.csv` + `shared_val.csv` via
`load_from_disk` (Patch B).

### 2c. Resume-scanner (`src/khmer_tts/train/run.py` `detect_resume`)

This fixed a real bug. HuggingFace `Trainer` writes `optimizer.pt`, but
`run_vits_finetuning.py` uses `accelerator.save_state()` which writes
`optimizer.bin`. A scanner that only checks `.pt` finds nothing and starts
fresh, overwriting hours of progress. Our scanner checks for
`optimizer.pt` **OR** `optimizer.bin` plus `model.safetensors` **OR**
`pytorch_model.bin`. This matters on ephemeral cloud runtimes (frequent
disconnects) and on Lightning AI (paid uptime you don't want to restart).

### 2d. Dataset preparation + analysis (`src/khmer_tts/dataset/`)

Entirely ours. `prepare.py` walks the raw corpus, parses WAV headers for
duration (no librosa needed fast), builds a unified manifest, splits
train/val/test **by chapter** (so no speaker leakage), and carves cumulative
S1S4 subsets via a 35h non-overlapping chunk design. `analyze.py` runs word
segmentation, word frequency, lexical diversity (TTR/MATTR/MTLD via
`lexicalrichness`), IPA generation (KhmerPhonemizer + an aspiration-restoration
patch), and phoneme frequency.

## 3. How do the stages fit together?

```
raw_corpus (WAV + transcript.csv per sub-batch)
   
    dataset.prepare.build_manifest
   
unified_manifest.csv per-clip: audio_path, story_code, chapter, sub_batch,
    audio_filename, raw_text, normalized_text, duration_sec
    dataset.prepare.build_subsets (split by chapter; 5%/5% val/test; cumulative chunks)
   
subsets/{shared_val.csv, shared_test.csv, subset_S1.csv subset_S4.csv}
    
    shared across ALL subset runs
    train.build_hf.csv_to_hf_dataset (the linchpin of the data-scale comparison)
   
local_train/ + local_eval/ (HF datasets on disk, 16kHz Audio)
   
    train.run (accelerate launch run_vits_finetuning.py)
   
checkpoints/vits-female_S4/checkpoint-{2000,4000,,100000}/
   
    export.export_model (fold weight_norm, strip discriminator)
   
final_model/vits-female_S4_100000/ (clean VitsModel + tokenizer)
   
    infer.generate outputs/{subset}_{step}_demo.wav
    evaluate.calculate_mcd mcd_eval_{subset}_{step}/{ground_truth,synthesized}/ MCD dB
    monitor.plot_* monitoring/{subset}/{loss,lr,best_ckpt}.{png,pdf}
```

The **shared test set** (`shared_test.csv`) is identical across S1S4 runs.
When you compare MCD(S1) vs MCD(S4), you are comparing four models on the *same*
utterances the only variable is training-set size. Without this, the
data-scale claim is invalid.

## 4. How to reproduce S1S4?

```bash
# One-time environment setup
pip install -r requirements.txt && pip install -e .

# For each subset (S1, S2, S3, S4):
for S in s1 s2 s3 s4; do
  make prepare S=$S
  make analyze S=$S
  make env S=$S # idempotent only differs in patches per clone
  make train S=$S # ~6h (S1) to ~34h (S4) on a T4; ~3x faster on A100
  make export S=$S STEP=100000
  make evaluate S=$S STEP=100000
done

# Cross-subset figures + monitoring
make monitor S=s4
make viz S=s4 # reads all four subsets' summary CSVs
```

Expected disk per subset: ~45 GB of checkpoints (100 ~450 MB, `save_total_limit=100`).
The exported model is ~450 MB. MCD eval writes ~1 GB of temp WAVs (cleanable).

See `docs/REPRODUCE.md` for the fully annotated recipe.

## 5. Loss-balance red flags

VITS trains as a GAN with five loss terms on different numeric scales. The
`weight_*` values in `configs/base.yaml` keep their gradients comparable. **Do
not change them without watching TensorBoard.**

| Loss | Weight | Raw range | Role |
|---|---|---|---|
| `mel_loss` | 35 | ~10-40 | L1 on mel-spectrogram. Most stable signal. |
| `kl_loss` | 1.5 | ~1-5 | KL divergence. Prevents posterior collapse. |
| `duration` | 1 | ~1-3 | MAE on phoneme durations vs MAS. |
| `disc_loss` | 3 | ~1-3 | Discriminator real/fake. |
| `gen_loss` | 1 | ~3-10 | Generator "fool disc". |
| `fmaps` | 1 | ~5-15 | Feature-matching L1. Stabilises GAN. |

**Mode-collapse red flags (watch in TensorBoard):**

1. `gen_loss -> 0`, `disc_loss` spikes -- generator winning -> buzzy audio.
2. `disc_loss -> 0`, `gen_loss` spikes -- discriminator winning -> no improvement.
3. `mel_loss` spikes after stability -- GAN collapse. Stop, resume, drop LR.
4. `kl_loss -> 0` -- posterior collapse. Decoder ignores text. Increase `weight_kl`.
5. `duration_loss` not decreasing -- MAS not compiled (re-run `make env`).

Healthy run: `mel` drops 25 -> 12, `kl` steady 1-5, `disc`+`gen` **oscillate**
(not decrease). Checkpoint selection should use **`val_loss_mel`** (not
`val_loss_mel_kl`, where KL dominates and biases toward undertrained steps).
Use `make monitor` to rank checkpoints by `val_loss_mel`.

## 6. Known limitations

- **Uroman is an optional stub.** `mms-tts-khm` does not need uroman
  (`is_uroman=False`), but `analyze.py` exposes a `romanize_words` phase opt-in
  via `--phases` for completeness. It is not on the critical path.
- **Aspiration restoration is a documented G2P limitation.** `khmer-nlp-kcc`
  drops aspiration on certain consonants; `analyze.generate_ipa` applies a
  post-hoc `restore_aspiration` patch (`ASPIRATED_MAP`). This is a workaround,
  not a fix flagged in the thesis as a known limitation of the G2P toolchain.
- **MOS / CMOS are out of scope for the automatic pipeline.** They require
  native Khmer listeners (20+ for a publishable study). The pipeline provides
  **MCD** (Mel Cepstral Distortion, automatic) as the objective metric.
  Subjective evaluation must be run separately with human raters; see
  `evaluate.py` for the automatic proxy and document any subjective study
  separately.
- **Single speaker only.** All datasets set `speaker_id=0`. Multi-speaker
  extension would require re-introducing speaker embeddings (currently
  overridden via `override_speaker_embeddings: true`).

## 7. Bugs found and fixed during the migration

This section records four bugs that were found while moving the pipeline from
Colab to Lightning AI, and one non-bug that was investigated and dismissed.
All four bugs are fixed in the committed code. The section exists so the
fixes are auditable -- read it for context, but you don't need to do anything
differently; the code already behaves correctly.

### 7.1 `analyze.py` `writerow` called with a list instead of a dict

`segment_words()` built a `csv.DictWriter` but passed a positional list to
`writerow()`. DictWriter matches values to columns by key, so it needs a dict;
a list has no keys and raises `AttributeError` on the first call.

**Fix:** pass a dict keyed to the declared field names
(`subset`, `utterance_idx`, `token_idx`, `token`). See `analyze.py`,
function `segment_words`.

### 7.2 `evaluate.py` Evaluation used only 20 utterances instead of the full test set

`evaluate.py` hardcoded `test_df.sample(n=20, random_state=42)`, so every
MCD score was computed from 20 utterances out of the 592-row shared test set.
A 20-utterance sample is too small to be representative the score swings
with which 20 rows happened to be picked.

**Fix:** the default is now the full shared test set. A `--limit N` flag is
kept for quick smoke tests (default 0 = all). See `evaluate.py`, function
`calculate_mcd`.

### 7.3 `evaluate.py` Synthesis silently ran on CPU even when a GPU was present

`pipeline("text-to-speech", ...)` was called without a `device=` argument.
Without an explicit device, the pipeline may default to CPU even when a GPU
is available, and synthesis is dramatically slower on CPU. On a hosted GPU
instance this can mean an evaluation that should take minutes instead takes
hours and may get killed by an idle timeout before it finishes.

**Fix:** `_select_device()` checks `torch.cuda.is_available()` and passes
`device=0` (GPU) or `device=-1` (CPU) explicitly to the pipeline. See
`evaluate.py`, function `_select_device`.

### 7.4 `evaluate.py` Peak-normalizing synthesized audio inflated MCD scores

This was the most significant finding. `evaluate.py` peak-normalized the
synthesized audio (`audio / peak * 0.95`) before writing it to disk, while
the ground-truth audio was written at its natural recording level. MCD
measures the distance between two signals' mel-cepstral features; rescaling
one signal to a fixed peak but not the other introduces a loudness gap that
MCD reads as extra distance, so the score is inflated.

The inflation is not subtle. With this project's S1 model and test set:

| Model | MCD (with normalization) | MCD (without normalization) |
|----------|--------------------------|-----------------------------|
| S1 | 10.41 dB | 5.075 dB (mean), 4.993 dB (median) |
| S4 | 4.720 dB (never normalized) | 4.720 dB (confirmed) |

The corrected S1 figure (5.075 dB) is in the same range as S4 (4.720 dB),
which is what you'd expect -- the two models were trained on different amounts
of the same corpus, so their quality shouldn't differ by a factor of 2.

**Fix:** the normalization block is removed. Both signals are now written at
their natural level. A guard comment in `evaluate.py` (where the synth wav is
written) explains why, so the normalization is not re-added by mistake.

**Outstanding for this project:** S2 and S3 were evaluated with the
flawed (normalizing) script. Their MCD scores (10.17 and 10.21 dB) are not
valid for cross-subset comparison and must be re-evaluated with the corrected
script before the data-scale comparison can be reported.

### 7.5 Data-split integrity (investigated, no fix needed)

A concern was raised that the S4 model (trained on Colab) and the S1-S3 models
(trained on Lightning AI) might have been trained on different train/val/test
splits. Both environments use random seed 42, but if the file listing order
differs between machines, the pre-shuffle ordering differs and the split could
come out different.

This was checked directly. Comparing the splits on a machine-independent
composite key (`story_code`, `chapter`, `audio_filename`) showed 100% overlap
across all files: the unified manifest (11,746/11,746), the shared test set
(592/592), and the S4 subset (10,562/10,562) all match exactly. The split
is identical in content between environments; only the `audio_path` prefix
differs (`/content/drive/...` vs. Lightning `/teamspace/...`), which is
just a storage location, not a data selection. No fix was needed.

## 8. File map

```
src/khmer_tts/
  config.py load + merge YAML configs, expand env vars
  paths.py derive every path from the 5 storage roots
  dataset/
    manifest.py STORY_CODE_MAP, get_wav_duration, CSV helpers
    prepare.py build_manifest + build_subsets (S1-S4, train/val/test)
    analyze.py segmentation, word freq, lexical diversity, IPA, phoneme freq
  train/
    environment.py clone, build MAS, convert discriminator, preflight
    patches.py the 3 upstream patches (asserted, re-applicable)
    build_hf.py CSV -> HF dataset (save_to_disk)
    run.py resume-scan + training config json + accelerate launch
  export.py fold weight_norm, strip discriminator, save_pretrained
  infer.py text -> speech (demo)
  evaluate.py MCD vs shared test set
  monitor.py parse TensorBoard, plot loss/LR, best-checkpoint table
  visualize.py 14 publication figures (Khmer font discovery included)
```
