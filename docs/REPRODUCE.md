# Reproduction recipe

Exact steps from a fresh clone to a finished S4 run with an MCD score.
The dev/test work happens on your laptop; the long training run happens on a
GPU machine. Both use the same git repo only `configs/local.yaml` differs
per machine (and it's git-ignored).

## 0. Laptop environment (one-time)

```bash
git clone <your-repo> khmer-mms-tts
cd khmer-mms-tts

# Isolated venv (don't pollute your system Python pinned deps will clash)
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip wheel

# Install the CUDA-matched torch wheel FIRST (example: CUDA 12.1)
pip install torch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1 \
    --index-url https://download.pytorch.org/whl/cu121

# Then the rest
pip install -r requirements.txt
pip install -e . # makes `khmer_tts` importable

# Set your laptop's paths (git-ignored, never pushed)
cp configs/local.yaml.example configs/local.yaml
$EDITOR configs/local.yaml # uncomment the LAPTOP block, fill in paths
```

## 1. Place the raw corpus (on your laptop)

Put the `sabay-corpus/Female` tree (story folders > chapter folders >
sub-batch folders, each with `transcript.csv` + `.wav` files) at the path
you set as `raw_corpus` in `configs/local.yaml`.

Verify:
```bash
python -c "from khmer_tts.config import load_config; c=load_config('s4'); import os; print(os.path.isdir(c['raw_corpus']))"
# -> True
```

## 2. Prepare the dataset (on your laptop)

```bash
make prepare S=s4
```
- **What it does**: walks `raw_corpus`, parses WAV headers for duration, builds
  `unified_manifest.csv`, splits train/val/test by chapter (5%/5%), carves
  cumulative S1-S4 subsets.
- **Runtime**: about 2-5 min (I/O-bound).
- **Disk**: about 5 MB of CSVs.
- **Output**: `{processed_dir}/unified_manifest.csv`,
  `{processed_dir}/subsets/subset_S{1..4}.csv`, `shared_val.csv`,
  `shared_test.csv`, `{processed_dir}/analysis/dataset_statistics.csv`.

Validate:
```bash
python tests/test_dataset_integrity.py --config configs/s4.yaml
```

## 3. Analyze (on your laptop)

```bash
make analyze S=s4
```
- **What it does**: word segmentation, word frequency, lexical diversity
  (TTR/MATTR/MTLD), IPA generation + aspiration restoration, phoneme frequency.
- **Runtime**: about 10-20 min (CPU-bound on the NLP toolchain).
- **Output**: `{processed_dir}/analysis/{tokens,word_frequency,lexical_diversity,ipa,phoneme_frequency}_S4.csv`
  + cross-subset summary CSVs.

## 4. Commit + push to git

```bash
git add -A
git status # confirm configs/local.yaml is NOT staged (it's git-ignored)
git commit -m "dataset prepared + analyzed for S4"
git push
```

The CSVs under `processed_dir` are on your laptop's disk, not in git (they're
in `.gitignore`). You'll regenerate them on the GPU machine, or copy them
over. Either works `make prepare` is idempotent and fast.

## 5. Switch to the GPU machine (for the long training run)

```bash
# On the GPU machine:
git clone <your-repo> khmer-mms-tts
cd khmer-mms-tts
pip install -r requirements.txt # hosted instances are usually already isolated
pip install -e .

# Machine-specific paths (also git-ignored here)
cp configs/local.yaml.example configs/local.yaml
$EDITOR configs/local.yaml # uncomment the block for this machine

# (one-time on Linux) system fonts for figures
sudo apt-get install -y libraqm0 libfribidi0 fonts-noto-core fonts-khmeros

# Either re-run prepare on the GPU machine, OR copy the CSVs from your laptop:
# scp -r laptop:/home/USER/data/processed/Female /teamspace/datasets/processed/
make prepare S=s4 # fast; safe to re-run
```

## 6. Set up the training environment (on the GPU machine)

```bash
make env S=s4
```
- **What it does**: clones `ylacombe/finetune-hf-vits` into `repo_dir`, compiles
  the Monotonic Alignment Cython extension, runs the discriminator-conversion
  script, applies the three patches.
- **Runtime**: about 5 min.
- **Disk**: about 1 GB (repo + converted base model ~450 MB).
- **Idempotent**: re-running skips work already done.

## 7. Train (on the GPU machine)

```bash
make train S=s4
```
- **What it does**: builds the HF dataset cache from `subset_S4.csv` +
  `shared_val.csv` (training-time validation; `shared_test.csv` stays held out
  for final evaluation), writes the training JSON config, scans for a resumable
  checkpoint, then runs `accelerate launch run_vits_finetuning.py`.
- **Runtime**: about 20-34 h on T4 (batch 16, fp16); about 7-12 h on A100
  (batch 64, bf16). Set `batch_size`/`precision` in `configs/local.yaml` for
  your GPU.
- **Disk**: about 45 GB of checkpoints (100 x ~450 MB; `save_total_limit=100`).
- **Resume**: if interrupted, re-run `make train S=s4`. The scanner finds
  the last checkpoint with optimizer + weights and continues.
- **Monitor concurrently** (second terminal, read-only): `make monitor S=s4`.

The best checkpoint is typically at 60k-90k steps, not 100k. Use
`make monitor` to find the lowest eval-loss checkpoint.

## 8. Export the clean model (on the GPU machine)

```bash
make export S=s4 STEP=100000
```
- **What it does**: loads `facebook/mms-tts-khm`, loads the checkpoint weights,
  folds `weight_norm`, strips discriminator keys, `save_pretrained` to
  `final_model/`.
- **Runtime**: about 1 min. **Disk**: about 450 MB.
- **Output**: `{project_root}/final_model/vits-female_S4_100000/`.

Pick `STEP` from the best-checkpoint table produced by `make monitor`.

## 9. Evaluate Objective Metrics (on the GPU machine)

```bash
make evaluate S=s4 STEP=100000
```
- **What it does**: loads the exported model (or raw checkpoint with
  `--from-checkpoint`), synthesizes every utterance in `shared_test.csv` across
  three seeds (`0, 1, 2`), and computes **MCD** (DTW mode), **DTW-aligned STOI**,
  and **ECAPA-TDNN Speaker Similarity (SIM)** with 95% bootstrap CIs.
- **Runtime**: about 15-45 min (GPU recommended).
- **Output**: `{project_root}/mcd_eval_S4_100000/eval_S4_100000.csv` and
  `eval_summary_S4_100000.json`.

To compute paired bootstrap 95% CIs across subsets (Table 5 of the paper):

```bash
python -m khmer_tts.stats \
  --inputs S1:<path>/eval_S1_30000.csv S2:<path>/eval_S2_48000.csv \
           S3:<path>/eval_S3_86000.csv S4:<path>/eval_S4_100000.csv \
  --output paired_bootstrap.csv
```

## 10. Pull results back to laptop (optional)

```bash
# On your laptop, after the GPU run finishes:
scp gpu-machine:/path/to/project_root/final_model/vits-female_S4_100000 ./
scp gpu-machine:/path/to/project_root/mcd_eval_S4_100000/mcd_scores.txt ./
```
Or archive to durable storage (Lightning Data, S3) and download via the
browser UI.

## 11. Visualize (on your laptop CPU-only, safe)

```bash
# Pull any new figures/monitoring data from the GPU machine if needed, then:
make viz S=s4
```
- **What it does**: renders 14 publication figures (corpus scale, lexical
  diversity, Zipf, top words/phonemes, training loss curves) reading the
  analysis CSVs + TensorBoard logs.
- **Output**: `{project_root}/figures/S4/*.{png,pdf}` (600 DPI).

## Reproducing all four subsets

The data-scale study runs all four. `make prepare` builds all four subset CSVs
in one go; the per-subset loop is only for train/export/evaluate:

```bash
# On laptop:
make prepare S=s4 # builds S1-S4 + val/test in one run
for S in s1 s2 s3 s4; do make analyze S=$S; done
git add -A && git commit -m "all subsets analyzed" && git push

# On the GPU machine:
git pull
for S in s1 s2 s3 s4; do
  make env S=$S # idempotent (patches re-applied each time)
  make train S=$S
  make export S=$S STEP=100000
  make evaluate S=$S STEP=100000
done
make monitor S=s4
```

Total wall-clock (T4): about 4 days. Total disk: about 180 GB (4 x 45 GB
checkpoints; archive the exported models + delete checkpoints after eval to
reclaim space).
