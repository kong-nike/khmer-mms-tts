# Reproduction Recipe

Exact steps from a fresh clone to a finished S4 run with an MCD score.
The dev/test work happens on your laptop; the long training runs on Lightning
AI. Both use the same git repo — only `configs/local.yaml` differs per machine
(and it's git-ignored).

## 0. Laptop environment (one-time)

```bash
git clone <your-repo> khmer-mms-tts
cd khmer-mms-tts

# Isolated venv (don't pollute your system Python — pinned deps will clash)
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip wheel

# Install the CUDA-matched torch wheel FIRST (example: CUDA 12.1)
pip install torch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1 \
    --index-url https://download.pytorch.org/whl/cu121

# Then the rest
pip install -r requirements.txt
pip install -e .          # makes `khmer_tts` importable

# Set your laptop's paths (git-ignored, never pushed)
cp configs/local.yaml.example configs/local.yaml
$EDITOR configs/local.yaml   # uncomment the LAPTOP block, fill in paths
```

## 1. Place the raw corpus (on your laptop)

Put the `sabay-corpus/Female` tree (story folders → chapter folders →
sub-batch folders, each with `transcript.csv` + `.wav` files) at the path
you set as `raw_corpus` in `configs/local.yaml`.

Verify:
```bash
python -c "from khmer_tts.config import load_config; c=load_config('s4_19h'); import os; print(os.path.isdir(c['raw_corpus']))"
# → True
```

## 2. Prepare the dataset (on your laptop — this is portable)

```bash
make prepare S=s4_19h
```
- **What it does**: walks `raw_corpus`, parses WAV headers for duration, builds
  `unified_manifest.csv`, splits train/val/test by chapter (5%/5%), carves
  cumulative S1–S4 subsets.
- **Runtime**: ~2–5 min (I/O-bound).
- **Disk**: ~5 MB of CSVs.
- **Output**: `{processed_dir}/unified_manifest.csv`, `{processed_dir}/subsets/subset_S{1..4}_*.csv`, `shared_val.csv`, `shared_test.csv`, `{processed_dir}/analysis/dataset_statistics.csv`.

Validate:
```bash
python tests/test_dataset_integrity.py --config configs/s4_19h.yaml
```

## 3. Analyze (on your laptop)

```bash
make analyze S=s4_19h
```
- **What it does**: word segmentation, word frequency, lexical diversity
  (TTR/MATTR/MTLD), IPA generation + aspiration restoration, phoneme frequency.
- **Runtime**: ~10–20 min (CPU-bound on the NLP toolchain).
- **Output**: `{processed_dir}/analysis/{tokens,word_frequency,lexical_diversity,ipa,phoneme_frequency}_S4_19h.csv` + cross-subset summary CSVs.

## 4. Commit + push to git

```bash
git add -A
git status      # confirm configs/local.yaml is NOT staged (it's git-ignored)
git commit -m "dataset prepared + analyzed for S4"
git push
```

The CSVs under `processed_dir` are on your laptop's disk, not in git (they're
in `.gitignore`). You'll regenerate them on Lightning, OR upload them to
Lightning Data. Either works — `make prepare` is idempotent and fast.

## 5. Switch to Lightning AI Studio (for the long training run)

```bash
# On Lightning:
git clone <your-repo> khmer-mms-tts
cd khmer-mms-tts
pip install -r requirements.txt    # Studio env is already isolated -- no venv
pip install -e .

# Lightning-specific paths (also git-ignored here)
cp configs/local.yaml.example configs/local.yaml
$EDITOR configs/local.yaml          # uncomment the LIGHTNING block

# (one-time) system fonts for figures
sudo apt-get install -y libraqm0 libfribidi0 fonts-noto-core fonts-khmeros

# Either re-run prepare on Lightning, OR copy the CSVs from your laptop:
#   scp -r laptop:/home/USER/data/processed/Female /teamspace/datasets/processed/
make prepare S=s4_19h    # fast; safe to re-run
```

## 6. Set up the training environment (on Lightning)

```bash
make env S=s4_19h
```
- **What it does**: clones `ylacombe/finetune-hf-vits` into `repo_dir`, compiles
  the Monotonic Alignment Cython extension, runs the discriminator-conversion
  script, applies the three patches.
- **Runtime**: ~5 min.
- **Disk**: ~1 GB (repo + converted base model ~450 MB).
- **Idempotent**: re-running skips work already done.

## 7. Train (on Lightning)

```bash
make train S=s4_19h
```
- **What it does**: builds the HF dataset cache from `subset_S4_19h.csv` +
  `shared_test.csv`, writes the training JSON config, scans for a resumable
  checkpoint, then `accelerate launch run_vits_finetuning.py`.
- **Runtime**: ~20–34 h on T4 (batch 16, fp16); ~7–12 h on A100 (batch 64, bf16).
  Set `batch_size`/`precision` in `configs/local.yaml` for your GPU.
- **Disk**: ~45 GB of checkpoints (100 × ~450 MB; `save_total_limit=100`).
- **Resume**: if interrupted, re-run `make train S=s4_19h`. The scanner finds
  the last checkpoint with optimizer + weights and continues.
- **Monitor concurrently** (second Studio terminal, read-only):
  `make monitor S=s4_19h`.

The best checkpoint is typically at 60k–90k steps, **not** 100k. Use
`make monitor` to find the lowest eval-loss checkpoint.

## 8. Export the clean model (on Lightning)

```bash
make export S=s4_19h STEP=100000
```
- **What it does**: loads `facebook/mms-tts-khm`, loads the checkpoint weights,
  folds `weight_norm`, strips discriminator keys, `save_pretrained` to
  `final_model/`.
- **Runtime**: ~1 min. **Disk**: ~450 MB.
- **Output**: `{project_root}/final_model/vits-female_S4_19h_100000/`.

Pick `STEP` from the best-checkpoint table produced by `make monitor`.

## 9. Evaluate MCD (on Lightning)

```bash
make evaluate S=s4_19h STEP=100000
```
- **What it does**: loads the exported model via `pipeline("text-to-speech")`,
  synthesises every utterance in `shared_test.csv`, computes Mel Cepstral
  Distortion (DTW mode) per pair, prints mean/median/std.
- **Runtime**: ~10–30 min. **Disk**: ~1 GB of temp WAVs (deletable after).
- **Output**: printed MCD score (dB); WAVs under `{project_root}/mcd_eval_S4_19h_100000/`.

## 10. Pull results back to laptop (optional)

```bash
# On your laptop, after the Lightning run finishes:
scp lightning:/teamspace/saved_models/khmer-tts/final_model/vits-female_S4_19h_100000 ./
scp lightning:/teamspace/saved_models/khmer-tts/mcd_eval_S4_19h_100000/mcd_scores.txt ./
```
Or archive to Lightning Data and download via the browser UI.

## 11. Visualize (on your laptop — CPU-only, safe)

```bash
# Pull any new figures/monitoring data from Lightning if needed, then:
make viz S=s4_19h
```
- **What it does**: renders 14 publication figures (corpus scale, lexical
  diversity, Zipf, top words/phonemes, training loss curves) reading the
  analysis CSVs + TensorBoard logs.
- **Output**: `{project_root}/figures/S4_19h/*.{png,pdf}` (600 DPI).

## Reproducing all four subsets

The data-scale study runs all four. `make prepare` builds all four subset CSVs
in one go; the per-subset loop is only for train/export/evaluate:

```bash
# On laptop:
make prepare S=s4_19h       # builds S1-S4 + val/test in one run
make analyze S=s4_19h       # analyzes the configured subset; run 4x with S=s1..s4
for S in s1_5h s2_10h s3_15h s4_19h; do make analyze S=$S; done
git add -A && git commit -m "all subsets analyzed" && git push

# On Lightning:
git pull
for S in s1_5h s2_10h s3_15h s4_19h; do
  make env      S=$S        # idempotent (patches re-applied each time)
  make train    S=$S
  make export   S=$S STEP=100000
  make evaluate S=$S STEP=100000
done
make monitor S=s4_19h
```

Total wall-clock (T4): ~4 days. Total disk: ~180 GB (4 × 45 GB checkpoints;
archive the exported models + delete checkpoints after eval to reclaim space).
