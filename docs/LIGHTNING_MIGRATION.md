# Lightning AI Migration Guide

This is the document the original proposal omitted. It covers the actual work
of moving the pipeline from your laptop to Lightning AI Studios — which is
**path remapping via `local.yaml`**, not framework learning.

## The workflow: laptop → git → Lightning

You develop on your laptop, push to git, pull on Lightning. The critical
design choice that makes this work: **machine-specific paths never enter git**.

```
configs/base.yaml   ── committed, shared (hyperparams, loss weights, NO paths)
configs/local.yaml  ── git-ignored, per-machine (the 5 storage roots go HERE)
configs/sN_*.yaml   ── committed, per-subset (subset_id only)
```

`local.yaml` is listed in `.gitignore`. Each machine (laptop, Lightning) has
its own `local.yaml` that never gets pushed. The same git repo runs on both
with zero code changes and zero tracked-file edits.

## The one change that matters on each machine

Create `configs/local.yaml` from the template and fill in the five storage
roots for THAT machine:

```bash
cp configs/local.yaml.example configs/local.yaml
$EDITOR configs/local.yaml
```

### Path values per environment

| Key | Laptop | Lightning AI Studios | Colab (legacy) |
|---|---|---|---|
| `raw_corpus` | `/home/USER/data/sabay-corpus/Female` | `/teamspace/datasets/sabay-corpus/Female` | `/content/drive/MyDrive/AI Sound Record/sabay-corpus/Female` |
| `processed_dir` | `/home/USER/data/processed/Female` | `/teamspace/datasets/processed/Female` | `/content/drive/MyDrive/dataset/Trainable/Female` |
| `project_root` | `/home/USER/khmer-tts-out` | `/teamspace/saved_models/khmer-tts` | `/content/drive/MyDrive/khmer-tts` |
| `repo_dir` | `/home/USER/khmer-mms-tts/finetune-hf-vits` | `/teamspace/studios/<studio>/finetune-hf-vits` | `/content/finetune-hf-vits` |
| `work_dir` | `/home/USER/khmer-tts-out/work` | `/teamspace/studios/<studio>/work` | `/content` |

`configs/local.yaml.example` has all three blocks pre-written — uncomment the
one for your machine.

Every derived path (`subsets_dir`, `train_csv`, `output_dir`, `model_dir`,
`local_train`, `local_eval`, `train_config_json`, `final_model_dir`,
`mcd_eval_dir`) is computed from these five in `src/khmer_tts/paths.py`.

## What was removed (and why you don't need to think about it)

| Colab coupling | Where it was | Now |
|---|---|---|
| `from google.colab import drive` + `drive.mount(...)` | top of every notebook | deleted. Lightning Studios have persistent filesystems — no mount step. |
| `!pip install <pkg>` inline | install cells | deleted. Install once: `pip install -r requirements.txt`. |
| `!apt-get install libraqm0 ...` | viz notebook | deleted. Run once on a fresh Studio: `sudo apt-get install -y libraqm0 libfribidi0 fonts-noto-core fonts-khmeros`. |
| `/content/drive/MyDrive/...` literals | every notebook | gone. All paths via `cfg`, sourced from `local.yaml`. |
| Cell-based globals (`SUBSET_ID`, `DRIVE_ROOT`, …) | every notebook | function parameters from the config dict. |

## GPU persistence: the real difference

**Your laptop** is for development: `make prepare`, `make analyze`, short
test runs (`max_steps: 1000` in `local.yaml`). Not for the 30-hour S4 training
run.

**Colab** disconnects freely (12h timeout, idle timeout, quota). Your
`detect_resume` scanner in `train/run.py` is what saves a 30-hour run — it
finds the last checkpoint with both optimizer state and weights, in either
`.pt` or `.bin` format, and resumes. On Colab this is survival-critical.

**Lightning Studios** persist across sessions — the filesystem and the running
process survive a browser close. But you pay for GPU uptime. Implications:

- You can leave training running overnight without re-mounting or re-resuming.
- But a crashed run still needs the resume scanner (Lightning instances can be
  preempted too). Keep it.
- **Stop the Studio when not training** to avoid idle GPU charges. The
  filesystem persists after stop; only compute is billed.

## Storage strategy (~45 GB of checkpoints)

`save_total_limit: 100` keeps every checkpoint (100 × ~450 MB ≈ 45 GB per
subset). On Colab this lives on Drive (15 GB free tier — you needed the paid
tier). On Lightning:

| Tier | Recommendation |
|---|---|
| **Active training** | Write checkpoints to fast **local SSD** (`/teamspace/studios/<studio>/…` or `/root/`). Lightning local storage is fastest. |
| **Archive** | After a run, copy the best 3–5 checkpoints + the exported model to **Lightning Data** (`/teamspace/datasets/…`) for cross-Studio access and durability. Delete the rest. |
| **Raw corpus** | Put on **Lightning Data** once (`/teamspace/datasets/sabay-corpus/`). It's read-only and shared. |

S3 is also an option but adds latency; prefer Lightning Data for reads and
local SSD for writes.

## Lift-and-shift checklist (laptop → Lightning)

### On your laptop (one-time setup)
1. Clone the repo, create the venv, install deps (see README §Quickstart).
2. `cp configs/local.yaml.example configs/local.yaml` and fill in your laptop paths.
3. Smoke-test: `make prepare S=s1_5h` runs end-to-end.
4. `git add -A && git status` — confirm `configs/local.yaml` is NOT staged.
5. `git commit -m "pipeline ready" && git push`.

### On Lightning AI Studio (first pull)
1. **Create a Studio** with a GPU (T4 for dev, A100 for the full S4 run). Use
   the `cuda12.1` image or similar.
2. **Pull the repo**: `git clone <your-repo> khmer-mms-tts && cd khmer-mms-tts`.
3. **Install deps**: `pip install -r requirements.txt && pip install -e .`
   (the Studio's environment is already isolated — no venv needed).
4. **Create local.yaml with Lightning paths**:
   `cp configs/local.yaml.example configs/local.yaml`, then uncomment the
   `/teamspace/...` block.
5. **Upload the raw corpus** to Lightning Data at
   `/teamspace/datasets/sabay-corpus/Female` (one-time; use
   `lightning data upload` or `aws s3 cp`).
6. **Install system fonts** (for `make viz`):
   `sudo apt-get install -y libraqm0 libfribidi0 fonts-noto-core fonts-khmeros`.
7. **Smoke-test**: `make prepare S=s1_5h` — confirm
   `subsets/subset_S1_5h.csv` appears under your `processed_dir`.
8. **Launch the full run**: `make train S=s4_19h`. Detach with the Studio's
   persistent session. Monitor with `make monitor S=s4_19h` from a second
   Studio terminal (read-only — safe to run concurrently).

### Ongoing sync (after the first pull)
- Code changes on laptop → `git push` → on Lightning: `git pull`. Your
  `local.yaml` on each machine is untouched (git-ignored).
- **Never** edit `base.yaml` or `sN_*.yaml` with machine-specific paths —
  they're shared. If you need a per-machine override, put it in `local.yaml`.
- If you want to sync Lightning-produced checkpoints back to your laptop,
  use `scp`/`rsync`/Lightning Data — don't commit them (they're in
  `.gitignore` anyway, at ~450 MB each).

No code changes are needed for any of the above. If you find yourself editing
`src/` to make Lightning work, something is wrong — the path should be in
`configs/local.yaml` instead.
