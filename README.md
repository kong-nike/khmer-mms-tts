# Khmer MMS-TTS Fine-Tuning Pipeline

Fine-tune Facebook's [MMS-TTS](https://huggingface.co/facebook/mms-tts-khm)
(a VITS model) on Khmer speech. The pipeline is config-driven: all file paths
live in one git-ignored config file, so the same code runs on a laptop, a
local GPU box, or a hosted GPU instance (Lightning AI, Colab, etc.) without
source edits.

## Pipeline

```
raw audio + transcripts
        |  make prepare   (dataset.prepare)
        v
unified manifest  ->  S1-S4 cumulative subsets  ->  shared train/val/test split
        |  make analyze   (dataset.analyze)
        v
statistics - word frequency - lexical diversity - IPA - phoneme frequency
        |  make env       (train.environment)
        v
upstream repo cloned - MAS compiled - discriminator converted - patches applied
        |  make train     (train.run)
        v
VITS checkpoints  (every 2000 steps, all kept)
        |  make export     (export)
        v
clean inference model  (weight_norm folded, discriminator stripped)
        |
        +-- make infer     (infer)      ->  demo .wav
        +-- make evaluate  (evaluate)   ->  MCD score vs shared test set
        +-- make monitor   (monitor)    ->  loss / LR curves, best-checkpoint table
        +-- make viz       (visualize)  ->  publication figures
```

The **shared test set** is what makes the data-scale study valid: all four
subsets (S1, S2, S3, S4) are scored against the *same* held-out utterances,
so MCD numbers are directly comparable across subset sizes.

## Quickstart

### On your laptop (development)

#### Windows (PowerShell)

If you're on Windows, follow this section. The key gotchas: use `python`
(not `python3`), activate the venv with `.venv\Scripts\Activate.ps1` (not
`source ...`), and keep the repo out of OneDrive (cloud sync corrupts venvs
and checkpoints).

```powershell
# 0. Check your Python version FIRST. torch==2.5.1 needs Python 3.9-3.12.
#    If `python --version` says 3.13, torch won't install. The easiest fix
#    is to create a 3.11 env with conda:
conda create -n khmer-tts python=3.11 -y
conda activate khmer-tts

# 1. Clone the repo. Use a local path like C:\dev\, NOT OneDrive.
cd C:\dev
git clone https://github.com/kong-nike/khmer-mms-tts.git khmer-mms-tts
cd khmer-mms-tts

# 2. Create + activate a venv
python -m venv .venv
.venv\Scripts\Activate.ps1
# If activation fails with "running scripts is disabled", run once as admin:
#   Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser

# 3. Upgrade pip (use `python -m pip`, not just `pip`, on Windows)
python -m pip install --upgrade pip wheel

# 4. Install torch. Pick one:
#    4a. No NVIDIA GPU (CPU-only, ~200 MB; fine for prepare/analyze/testing):
pip install torch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cpu
#    4b. With NVIDIA GPU (CUDA 12.1, ~2.5 GB):
pip install torch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cu121

# 5. Install the rest
pip install -r requirements.txt
pip install -e .

# 6. Set your machine's paths in local.yaml (git-ignored, never pushed)
Copy-Item configs/local.yaml.example configs/local.yaml
notepad configs/local.yaml      # or: code configs/local.yaml  (VS Code)
# Fill in the WINDOWS block at the top (C:/dev/... paths, forward slashes).
```

#### Mac / Linux (bash)

```bash
# 1. Clone + enter the repo
git clone https://github.com/kong-nike/khmer-mms-tts.git khmer-mms-tts
cd khmer-mms-tts

# 2. Create an isolated venv (don't install globally; pinned deps will clash)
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

Make sure your venv is active first (`.venv\Scripts\Activate.ps1` on
Windows, `source .venv/bin/activate` on Mac/Linux), then:

```bash
make prepare   S=s4
make analyze   S=s4
make env       S=s4
make train     S=s4
make export    S=s4 STEP=100000
make evaluate  S=s4 STEP=100000
make monitor   S=s4
make viz       S=s4
```

`S` selects the subset config (`s1`, `s2`, `s3`, or `s4`); it defaults to
`s4`. `STEP` selects the checkpoint step for export/infer/evaluate; it
defaults to `100000`. See `Makefile` for all targets (`make help`).

After `make prepare`, validate the dataset (requires `pip install -e .`
from the install step above):

```bash
python tests/test_dataset_integrity.py --config configs/s4.yaml
```

This checks that every referenced audio file exists, every clip has a
positive duration and non-empty text, there are no duplicate filenames, and
the train/val/test splits are disjoint.

**Laptop testing tip:** set `max_steps: 1000` in `configs/local.yaml` for a
quick smoke test of training (about 10 minutes instead of 30 hours). Reset
to `100000` (or delete the override) for the real run.

### Push to git

```bash
# local.yaml is git-ignored, so your machine-specific paths stay local.
git add -A
git status              # confirm configs/local.yaml is NOT in the staged list
git commit -m "pipeline ready"
git push
```

### On a hosted GPU instance (e.g. Lightning AI Studio)

```bash
# 1. Clone the repo
git clone https://github.com/kong-nike/khmer-mms-tts.git khmer-mms-tts
cd khmer-mms-tts

# 2. Install (no venv needed on Lightning -- the Studio is already isolated)
pip install -r requirements.txt
pip install -e .

# 3. Create local.yaml with the instance's paths (also git-ignored here)
cp configs/local.yaml.example configs/local.yaml
$EDITOR configs/local.yaml     # uncomment the /teamspace/... block on Lightning

# 4. Run the same commands -- nothing else changes
make prepare S=s4     # builds the dataset CSVs (run once)
make env       S=s4
make train     S=s4
```

See `docs/REPRODUCE.md` for the full sequence (analyze, export, evaluate,
monitor, viz).

## Configuration

Three config layers, merged last-writer-wins:

```
configs/base.yaml   (committed, shared -- hyperparams, loss weights, NO paths)
configs/local.yaml  (git-ignored, per-machine -- the 5 storage roots go HERE)
configs/sN.yaml     (committed, per-subset -- subset_id only)
```

The **five storage roots** go in `configs/local.yaml` (never in git):

| Key             | What                              |
|-----------------|-----------------------------------|
| `raw_corpus`    | source audio + transcripts        |
| `processed_dir` | manifests, subsets, analysis      |
| `project_root`  | checkpoints, exported models      |
| `repo_dir`      | upstream finetune-hf-vits clone   |
| `work_dir`      | local scratch (HF cache, json)    |

Copy `configs/local.yaml.example` to `configs/local.yaml` on each machine and
fill in the paths. Every other path (subsets_dir, train_csv, output_dir,
model_dir, ...) is derived in `src/khmer_tts/paths.py`. To switch machines,
edit only `local.yaml`; nothing else changes. See `docs/LIGHTNING_MIGRATION.md`
for a worked example.

## Subsets

The pipeline builds four cumulative data-scale subsets in one `make prepare`
run. Each subset adds more data to the previous one, so S2 contains
everything in S1 plus 5 more hours, S3 contains S2 plus 5 more, and S4 is the
full training pool.

| Subset | Hours | Purpose                          |
|--------|-------|----------------------------------|
| S1     | ~5    | Smallest data-scale data point   |
| S2     | ~10   | Adds 5h to S1                    |
| S3     | ~15   | Adds 5h to S2                    |
| S4     | ~17   | Full training pool (female corpus) |

Hours are approximate (after the 5%/5% val/test split). Because every
subset is scored against the same shared test set, MCD scores are directly
comparable across subset sizes.

## Documentation

- `docs/DEVELOPER.md` -- what's inherited vs. added; loss-balance red flags; known limitations; bugs found and fixed during the migration.
- `docs/LIGHTNING_MIGRATION.md` -- how to move the pipeline from one machine to another (with Lightning AI as the worked example).
- `docs/REPRODUCE.md` -- exact reproduction recipe, start to finish.
- `patches/README.md` -- the three modifications to upstream `finetune-hf-vits`.

## Requirements

- **Python** 3.9 to 3.12 (torch 2.5.1 has no wheel for 3.13).
- **GPU**: required only for training and evaluation. `make prepare`,
  `make analyze`, `make monitor`, and `make viz` run on CPU. For training, a
  CUDA GPU is needed (T4 minimum, A100 recommended).
- **torch**: install the CUDA-matched torch wheel **before**
  `pip install -r requirements.txt` (see the header of `requirements.txt`).

## License

MIT (placeholder; confirm with supervisor before publication).
