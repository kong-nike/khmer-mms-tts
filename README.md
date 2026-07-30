# Khmer MMS-TTS Fine-Tuning Pipeline

A reproducible research pipeline for fine-tuning Facebook's
[MMS-TTS](https://huggingface.co/facebook/mms-tts-khm) (a VITS model) on Khmer
speech. Originally developed across four Google Colab notebooks; refactored into
a single config-driven Python package so the same code runs on Colab, a local
GPU box, or Lightning AI Studios with **no code changes** — only config edits.

## Pipeline

```
raw audio + transcripts
        │  make prepare   (dataset.prepare)
        ▼
unified manifest  →  S1-S4 cumulative subsets  →  shared train/val/test split
        │  make analyze   (dataset.analyze)
        ▼
statistics · word frequency · lexical diversity · IPA · phoneme frequency
        │  make env       (train.environment)
        ▼
upstream repo cloned · MAS compiled · discriminator converted · patches applied
        │  make train     (train.run)
        ▼
VITS checkpoints  (every 2000 steps, all kept)
        │  make export     (export)
        ▼
clean inference model  (weight_norm folded, discriminator stripped)
        │
        ├── make infer     (infer)      →  demo .wav
        ├── make evaluate  (evaluate)   →  MCD score vs shared test set
        ├── make monitor   (monitor)    →  loss / LR curves, best-checkpoint table
        └── make viz       (visualize)  →  publication figures
```

The **shared test set** is the lynchpin of the data-scale study: all four
subsets (S1_5h, S2_10h, S3_15h, S4_19h) are scored against the *same* held-out
utterances, so MCD numbers are directly comparable across subset sizes.

## Quickstart

### On your laptop (development)

#### Windows (PowerShell) — if you're on Windows, follow THIS section

```powershell
# 0. Check your Python version FIRST. torch==2.5.1 needs Python 3.9-3.12.
#    If `python --version` says 3.13, torch will NOT install. Fix:
#    Use conda to create a 3.11 env (easiest if you have Anaconda/Miniconda):
conda create -n khmer-tts python=3.11 -y
conda activate khmer-tts
#    (The `(base)` prefix will change to `(khmer-tts)`.)

# 1. Clone + enter the repo. AVOID OneDrive paths (cloud sync corrupts
#    venvs + checkpoints). Use C:\dev\ or similar local path.
cd C:\dev
git clone <your-repo-url> khmer-mms-tts
cd khmer-mms-tts

# 2. Create + activate a venv (Windows PowerShell syntax — NOT `source ...`)
python -m venv .venv
.venv\Scripts\Activate.ps1
# If activation fails with "running scripts is disabled", run once as admin:
#   Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser

# 3. Upgrade pip (Windows requires `python -m pip`, not just `pip`)
python -m pip install --upgrade pip wheel

# 4. Install torch. Two options -- pick based on whether you have an NVIDIA GPU:
#    4a. NO NVIDIA GPU (CPU-only, ~200 MB, fine for prepare/analyze/testing):
pip install torch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cpu
#    4b. WITH NVIDIA GPU (CUDA 12.1, ~2.5 GB):
pip install torch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cu121

# 5. Then the rest
pip install -r requirements.txt
pip install -e .

# 6. Set YOUR machine's paths in local.yaml (git-ignored, never pushed)
Copy-Item configs/local.yaml.example configs/local.yaml
notepad configs/local.yaml      # or: code configs/local.yaml  (VS Code)
# Fill in the WINDOWS block at the top (C:/dev/... paths, forward slashes).
```

#### Mac / Linux (bash)

```bash
# 1. Clone + enter the repo
git clone <your-repo-url> khmer-mms-tts
cd khmer-mms-tts

# 2. Create an isolated venv (don't install globally — pinned deps will clash)
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip wheel

# 3. Install torch FIRST (match your CUDA version; cu121 shown)
pip install torch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1 \
    --index-url https://download.pytorch.org/whl/cu121
# Then the rest
pip install -r requirements.txt
pip install -e .

# 4. Set YOUR machine's paths in local.yaml (git-ignored, never pushed)
cp configs/local.yaml.example configs/local.yaml
$EDITOR configs/local.yaml     # fill in the MAC/LINUX block
```

#### Run the pipeline (both platforms)

```bash
make prepare   S=s4_19h
make analyze   S=s4_19h
make env       S=s4_19h
make train     S=s4_19h
make export    S=s4_19h STEP=100000
make evaluate  S=s4_19h STEP=100000
make monitor   S=s4_19h
make viz       S=s4_19h
```

**Laptop testing tip:** set `max_steps: 1000` in `configs/local.yaml` for a
quick smoke test of training (takes ~10 min instead of 30 hours). Reset to
`100000` (or delete the override) for the real run on Lightning.

### Push to git

```bash
# local.yaml is git-ignored, so your machine-specific paths stay local.
git add -A
git status              # confirm configs/local.yaml is NOT in the staged list
git commit -m "pipeline ready for Lightning"
git push
```

### On Lightning AI Studio (training)

```bash
# 1. Pull the repo
git clone <your-repo-url> khmer-mms-tts
cd khmer-mms-tts

# 2. Install (no venv needed -- the Studio is already isolated)
pip install -r requirements.txt
pip install -e .

# 3. Create local.yaml with LIGHTNING paths (also git-ignored here)
cp configs/local.yaml.example configs/local.yaml
$EDITOR configs/local.yaml     # uncomment the /teamspace/... block

# 4. Run the same commands -- nothing else changes
make env       S=s4_19h
make train     S=s4_19h
```

`S` defaults to `s4_19h`; `STEP` defaults to `100000`. See `Makefile` for all
targets (`make help`).

## Configuration

Three config layers, merged last-writer-wins:

```
configs/base.yaml   (committed, shared -- hyperparams, loss weights, NO paths)
configs/local.yaml  (git-ignored, per-machine -- the 5 storage roots go HERE)
configs/sN_*.yaml   (committed, per-subset -- subset_id only)
```

The **five storage roots** go in `configs/local.yaml` (never in git):

| Key             | What                              |
|-----------------|-----------------------------------|
| `raw_corpus`    | immutable source audio+transcripts|
| `processed_dir` | manifests, subsets, analysis      |
| `project_root`  | checkpoints, exported models      |
| `repo_dir`      | upstream finetune-hf-vits clone   |
| `work_dir`      | local scratch (HF cache, json)    |

Copy `configs/local.yaml.example` (which has laptop / Lightning / Colab path
templates) to `configs/local.yaml` on each machine. Every other path
(subsets_dir, train_csv, output_dir, model_dir, …) is derived in
`src/khmer_tts/paths.py`. To switch machines, edit only `local.yaml`; nothing
else changes. See `docs/LIGHTNING_MIGRATION.md`.

## Subsets

| Subset  | Hours | Purpose                          |
|---------|-------|----------------------------------|
| S1_5h   | 5     | Smallest data-scale data point   |
| S2_10h  | 10    |                                  |
| S3_15h  | 15    |                                  |
| S4_19h  | 19    | Full female corpus               |

Subsets are **cumulative**: S2 ⊃ S1, S3 ⊃ S2, S4 = full training pool.

## Documentation

- `docs/DEVELOPER.md` — what's inherited vs. added; loss-balance red flags; known limitations.
- `docs/LIGHTNING_MIGRATION.md` — the lift-and-shift checklist for Lightning AI.
- `docs/REPRODUCE.md` — exact reproduction recipe, start to finish.
- `patches/README.md` — the three modifications to upstream `finetune-hf-vits`.

## Requirements

Python ≥ 3.10, a CUDA GPU (T4 minimum, A100 recommended). Install the
torch/torchvision/torchaudio wheels matching your CUDA version **before**
`pip install -r requirements.txt` (see the header of `requirements.txt`).

## License

MIT (placeholder — confirm with supervisor before publication).
