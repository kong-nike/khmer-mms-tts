# Khmer MMS-TTS Fine-Tuning & Evaluation Pipeline

[![Python 3.10-3.12](https://img.shields.io/badge/python-3.10--3.12-blue.svg)](https://www.python.org/downloads/)
[![PyTorch 2.5.1](https://img.shields.io/badge/PyTorch-2.5.1-ee4c2c.svg)](https://pytorch.org/)
[![Base Model](https://img.shields.io/badge/HuggingFace-facebook%2Fmms--tts--khm-yellow.svg)](https://huggingface.co/facebook/mms-tts-khm)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

Official code repository for:

> **The Impact of Lexical Diversity and Data Scale on Fine-Tuning Khmer MMS-TTS**  
> Sokkong Lean¹ and Soklong Him²  
> ¹Department of Computer Science, Institute of Digital Technology (IDT), CADT, Phnom Penh, Cambodia  
> ²Institute of Digital Research and Innovation (IDRI), CADT, Phnom Penh, Cambodia

This repository provides a reproducible, configuration-driven pipeline for fine-tuning Meta's [MMS-TTS Khmer](https://huggingface.co/facebook/mms-tts-khm) (VITS) checkpoint across four cumulative data-scale subsets (**S1–S4**, 5h to 17h), characterizing Khmer lexical diversity, and evaluating synthesis quality with **MCD**, **DTW-aligned STOI**, **ECAPA-TDNN Speaker Similarity (SIM)**, and **paired bootstrap 95% confidence intervals**.

All machine-specific paths live in one git-ignored file (`configs/local.yaml`), so the exact same codebase runs on a Windows/Mac/Linux laptop, a local GPU workstation, or a hosted GPU instance (Lightning AI, Google Colab, etc.) without source edits.

---

## Pipeline Overview

```text
raw audio + transcripts (Sabay Digital single-speaker Khmer female corpus)
        |  make prepare   (khmer_tts.dataset.prepare)
        v
unified manifest -> S1-S4 cumulative subsets -> shared val (5%) & shared test (5%)
        |  make analyze   (khmer_tts.dataset.analyze)
        v
statistics · word frequency · shuffled TTR/MATTR/MTLD · IPA · phoneme frequency
        |  make env       (khmer_tts.train.environment)
        v
upstream finetune-hf-vits cloned · MAS compiled · discriminator converted · 3 verified patches
        |  make train     (khmer_tts.train.run)
        v
VITS checkpoints every 2,000 steps (validated on shared_val.csv, resume-safe)
        |  make monitor   (khmer_tts.monitor)   -> loss/LR curves + best checkpoint by val_loss_mel
        |  make export    (khmer_tts.export)    -> weight_norm folded, discriminator stripped
        v
clean HuggingFace VitsModel
        |
        +-- make infer     (khmer_tts.infer)     -> demo .wav
        +-- make evaluate  (khmer_tts.evaluate)  -> multi-seed MCD, DTW-STOI, ECAPA-SIM on shared_test.csv
        +-- python -m khmer_tts.stats            -> paired bootstrap 95% CIs across S1-S4
        +-- make viz       (khmer_tts.visualize) -> 600 DPI publication figures
```

---

## Dataset & Experimental Results

### Corpus Summary (Table 1)

| Property | Value |
| :--- | :--- |
| Speaker / Format | 1 (Female) / WAV (10 audiobook stories) |
| Sample Rate (orig. / train) | 48 kHz / 16 kHz |
| Bit Depth / Channels | 24-bit / Mono |
| Total Utterances / Duration | 11,746 / 19.03 h |
| Word Tokens (avg./utt.) | 219,930 (18.72) |
| Shared Validation / Test (5% / 5%) | 592 / 592 utterances |
| Training Pool | 10,562 utterances (17.09 h) |

### Validation-Selected Objective Results on Shared Test Set (n = 592, 3 Seeds; Table 4)

| Subset | Hours | Max Steps | Optimal Checkpoint (`val_loss_mel`) | MCD ↓ (dB) | DTW-STOI ↑ | ECAPA SIM ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **S1** | 5 | 30,000 | 30,000 | 5.130 | 0.608 | 0.802 |
| **S2** | 10 | 60,000 | 48,000 | 4.914 | 0.617 | 0.811 |
| **S3** | 15 | 88,000 | 86,000 | 4.867 | 0.622 | 0.826 |
| **S4** | 17 | 100,000 | 100,000 | **4.726** | **0.633** | **0.835** |

### Pairwise Paired-Bootstrap Differences (10,000 Resamples; Table 5)

Asterisks (`*`) indicate 95% confidence intervals that exclude zero.

| Comparison | MCD Δ (95% CI) | DTW-STOI Δ (95% CI) | SIM Δ (95% CI) |
| :--- | :---: | :---: | :---: |
| **S2 vs. S1** | −0.216 [−0.261, −0.170]* | +0.009 [+0.007, +0.012]* | +0.009 [+0.006, +0.011]* |
| **S3 vs. S2** | −0.047 [−0.087, −0.006]* | +0.004 [+0.002, +0.006]* | +0.015 [+0.012, +0.017]* |
| **S4 vs. S3** | −0.142 [−0.186, −0.098]* | +0.011 [+0.009, +0.014]* | +0.009 [+0.007, +0.012]* |
| **S4 vs. S1** | **−0.405 [−0.461, −0.349]*** | **+0.025 [+0.022, +0.028]*** | **+0.033 [+0.030, +0.036]*** |

---

## Quickstart

### Requirements
- **Python:** 3.10 to 3.12 (`torch==2.5.1` has no wheel for 3.13).
- **GPU:** Required only for training and full multi-seed evaluation (T4 minimum, A100 recommended). `make prepare`, `make analyze`, `make monitor`, and `make viz` run on CPU.
- **PyTorch:** Install the CUDA-matched `torch` wheel **before** `pip install -r requirements.txt`.

### Windows (PowerShell)

Keep the repository outside OneDrive (cloud sync corrupts virtual environments and checkpoints):

```powershell
# 1. Clone into a local directory
cd C:\dev
git clone https://github.com/kong-nike/khmer-mms-tts.git khmer-mms-tts
cd khmer-mms-tts

# 2. Create and activate a Python 3.10-3.12 virtual environment
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip wheel

# 3. Install PyTorch (pick CPU-only or CUDA 12.1)
# CPU-only:
pip install torch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cpu
# CUDA 12.1:
# pip install torch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cu121

# 4. Install remaining dependencies + editable package
pip install -r requirements.txt
pip install -e .

# 5. Create your machine-specific config (git-ignored)
Copy-Item configs/local.yaml.example configs/local.yaml
code configs/local.yaml
```

### macOS / Linux (bash)

```bash
git clone https://github.com/kong-nike/khmer-mms-tts.git khmer-mms-tts
cd khmer-mms-tts

python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip wheel

# Install CUDA-matched PyTorch first (cu121 shown)
pip install torch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1 \
    --index-url https://download.pytorch.org/whl/cu121

pip install -r requirements.txt
pip install -e .

cp configs/local.yaml.example configs/local.yaml
$EDITOR configs/local.yaml
```

### Hosted GPU Instance (e.g., Lightning AI Studio)

```bash
git clone https://github.com/kong-nike/khmer-mms-tts.git khmer-mms-tts
cd khmer-mms-tts
pip install -r requirements.txt
pip install -e .
cp configs/local.yaml.example configs/local.yaml
$EDITOR configs/local.yaml   # uncomment the /teamspace/... block
```

---

## Running the Pipeline

With your virtual environment active:

```bash
make prepare   S=s4                  # Build manifest, shared val/test, and S1-S4 subsets
make analyze   S=s4                  # Word segmentation, shuffled MATTR/MTLD, IPA, phoneme freq
make env       S=s4                  # Clone upstream, build MAS, convert discriminator, apply patches
make train     S=s4                  # Fine-tune VITS (resume-safe)
make monitor   S=s4                  # Parse TensorBoard logs, rank checkpoints by val_loss_mel
make export    S=s4 STEP=100000      # Fold weight_norm + strip discriminator
make infer     S=s4 STEP=100000      # Synthesize demo .wav
make evaluate  S=s4 STEP=100000      # Multi-seed MCD, DTW-STOI, ECAPA-SIM on shared_test.csv
make viz       S=s4                  # Render 600 DPI publication figures
```

To run paired bootstrap comparisons across subsets (Table 5):

```bash
python -m khmer_tts.stats \
  --inputs S1:<dir>/eval_S1_30000.csv S2:<dir>/eval_S2_48000.csv \
           S3:<dir>/eval_S3_86000.csv S4:<dir>/eval_S4_100000.csv \
  --output paired_bootstrap.csv
```

To validate dataset integrity after `make prepare`:

```bash
python tests/test_dataset_integrity.py --config configs/s4.yaml
```

> **Laptop smoke-testing tip:** Set `max_steps: 1000` in `configs/local.yaml` for a short local test run. Because `local.yaml` is merged last (`base <- subset <- local`), your local override automatically takes precedence over `configs/sN.yaml`.

---

## Configuration

Three YAML layers, merged last-writer-wins:

```text
configs/base.yaml   (committed -- shared hyperparameters, loss weights, NO paths)
configs/sN.yaml     (committed -- per-subset subset_id and max_steps)
configs/local.yaml  (git-ignored -- machine-specific 5 storage roots + optional local overrides)
```

| Key in `local.yaml` | Purpose |
| :--- | :--- |
| `raw_corpus` | Source audio + transcripts (read-only) |
| `processed_dir` | Unified manifest, S1–S4 subsets, analysis CSVs |
| `project_root` | Checkpoints, exported models, evaluation outputs, figures |
| `repo_dir` | Local clone of `ylacombe/finetune-hf-vits` |
| `work_dir` | Local scratch (HF dataset caches, training JSON, ECAPA cache) |

Every derived path is computed centrally in [src/khmer_tts/paths.py](src/khmer_tts/paths.py).

---

## Data Licensing & Availability

The Khmer female audiobook corpus used in this study was generously provided by **Sabay Digital Corporation** for research at the **Cambodia Academy of Digital Technology (CADT)**. Raw audio recordings and proprietary transcripts are **not** redistributed in this repository; this repository contains only the reproducible code, configurations, and evaluation tools.

---

## Documentation

- [docs/DEVELOPER.md](docs/DEVELOPER.md) — Architecture, upstream vs. custom code, VITS GAN loss-balance red flags, and bug-fix audit trail.
- [docs/REPRODUCE.md](docs/REPRODUCE.md) — Full end-to-end reproduction recipe for S1–S4.
- [docs/LIGHTNING_MIGRATION.md](docs/LIGHTNING_MIGRATION.md) — Moving the pipeline between laptop, Colab, and Lightning AI.
- [docs/MODEL_CARD.md](docs/MODEL_CARD.md) — Hugging Face Model Card template for publishing exported checkpoints.
- [patches/README.md](patches/README.md) — Documentation of the three verified upstream patches.

## Interactive Demo

Launch a local Gradio interface with any exported checkpoint (or the base `facebook/mms-tts-khm` model):

```bash
pip install -e ".[demo]"
python demo/app.py --model-dir /path/to/final_model/vits-female_S4_100000
```

---

## Citation

If you use this pipeline or reference these findings, please cite:

```bibtex
@article{lean2026khmer_mms_tts,
  title   = {The Impact of Lexical Diversity and Data Scale on Fine-Tuning Khmer MMS-TTS},
  author  = {Lean, Sokkong and Him, Soklong},
  journal = {Cambodia Academy of Digital Technology (CADT)},
  year    = {2026},
  url     = {https://github.com/kong-nike/khmer-mms-tts}
}
```

See also [CITATION.cff](CITATION.cff).

---

## License

This code is released under the [MIT License](LICENSE). Dataset usage remains subject to Sabay Digital Corporation's dataset licensing terms.
