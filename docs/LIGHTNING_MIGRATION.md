# Moving the pipeline to another machine

How to run the same pipeline on a different machine your laptop, a hosted
GPU instance, or anywhere else. The short version: **edit one config file,
run the same commands**. No code changes.

## The design that makes this work

Machine-specific paths never enter git. The config is split into three
layers:

```
configs/base.yaml  -- committed, shared (hyperparams, loss weights, no paths)
configs/sN.yaml    -- committed, per-subset (subset_id + max_steps)
configs/local.yaml -- git-ignored, per-machine (the 5 storage roots + optional local overrides)
```

`local.yaml` is in `.gitignore`. Each machine has its own `local.yaml` that
never gets pushed. The same git repo runs on every machine with no tracked-file
edits.

## The one change to make on each machine

Create `configs/local.yaml` from the template and fill in the five storage
roots for that machine:

```bash
cp configs/local.yaml.example configs/local.yaml
$EDITOR configs/local.yaml
```

### Path values by environment

| Key | Laptop | Lightning AI Studio | Google Colab |
|---|---|---|---|
| `raw_corpus` | `/home/USER/data/sabay-corpus/Female` | `/teamspace/datasets/sabay-corpus/Female` | `/content/drive/MyDrive/AI Sound Record/sabay-corpus/Female` |
| `processed_dir` | `/home/USER/data/processed/Female` | `/teamspace/datasets/processed/Female` | `/content/drive/MyDrive/dataset/Trainable/Female` |
| `project_root` | `/home/USER/khmer-tts-out` | `/teamspace/saved_models/khmer-tts` | `/content/drive/MyDrive/khmer-tts` |
| `repo_dir` | `/home/USER/khmer-mms-tts/finetune-hf-vits` | `/teamspace/studios/<studio>/finetune-hf-vits` | `/content/finetune-hf-vits` |
| `work_dir` | `/home/USER/khmer-tts-out/work` | `/teamspace/studios/<studio>/work` | `/content` |

`configs/local.yaml.example` has all three blocks pre-written. Uncomment the
one for your machine.

Every derived path (`subsets_dir`, `train_csv`, `output_dir`, `model_dir`,
`local_train`, `local_eval`, `train_config_json`, `final_model_dir`,
`mcd_eval_dir`) is computed from these five in `src/khmer_tts/paths.py`.

## What "no code changes" means in practice

The pipeline has no hardcoded paths and no environment-specific imports.
There is no `google.colab` import to remove, no `!pip install` inline cell to
delete, no `/content/drive/...` literal to find-and-replace. Everything goes
through the config dict, which reads from `local.yaml`.

If you ever find yourself editing `src/` to make the pipeline work on a new
machine, something is wrong the path belongs in `configs/local.yaml` instead.

## GPU persistence: what changes between environments

**Laptop** good for development: `make prepare`, `make analyze`, short
test runs (set `max_steps: 1000` in `local.yaml`). Not for a 30-hour training
run.

**Ephemeral cloud runtimes (e.g., Colab)** disconnect freely (12h timeout, idle timeout, quota). The
`detect_resume` scanner in `train/run.py` is what saves a long run here: it
finds the last checkpoint with both optimizer state and weights, in either
`.pt` or `.bin` format, and resumes from it. On ephemeral runtimes this is
survival-critical.

**Hosted GPU instances (Lightning, etc.)** the filesystem and the running
process survive a browser close, so you can leave training running overnight
without re-mounting or re-resuming. But you pay for GPU uptime, so:

- Stop the instance when you're not training the filesystem persists after
  stop; only compute is billed.
- Keep the resume scanner anyway. Instances can still be preempted, crash,
  or hit a credit limit mid-run.

## Storage strategy

`save_total_limit: 100` keeps every checkpoint (100 x ~450 MB = ~45 GB per
subset). Where to put them depends on the environment:

| Tier | Recommendation |
|---|---|
| **Active training** | Write checkpoints to fast local SSD. Local storage is fastest; network mounts add latency on every save. |
| **Archive** | After a run, copy the best 3-5 checkpoints and the exported model to durable storage (Lightning Data, S3, an external drive). Delete the rest to reclaim space. |
| **Raw corpus** | Put on shared durable storage once. It's read-only and large you don't want to re-upload it. |

On Lightning specifically: local SSD under `/teamspace/studios/<studio>/...`
for active training, Lightning Data under `/teamspace/datasets/...` for the
raw corpus and for archiving.

## Checklist: laptop to hosted GPU

### On your laptop (one-time)
1. Clone the repo, create the venv, install deps (see README > Quickstart).
2. `cp configs/local.yaml.example configs/local.yaml` and fill in your laptop paths.
3. Smoke-test: `make prepare S=s1` runs end-to-end.
4. `git add -A && git status` confirm `configs/local.yaml` is NOT staged.
5. `git commit -m "pipeline ready" && git push`.

### On the hosted instance (first pull)
1. **Create the instance** with a GPU (T4 for dev, A100 for the full S4 run).
   Use a CUDA 12.1 image or similar.
2. **Clone the repo**: `git clone <your-repo> khmer-mms-tts && cd khmer-mms-tts`.
3. **Install deps**: `pip install -r requirements.txt && pip install -e .`
   (on Lightning the Studio is already isolated no venv needed).
4. **Create local.yaml with the instance's paths**:
   `cp configs/local.yaml.example configs/local.yaml`, then uncomment the
   block for your environment.
5. **Upload the raw corpus** to durable storage (one-time; on Lightning use
   `lightning data upload` or `aws s3 cp`).
6. **Install system fonts** if you plan to run `make viz`:
   `sudo apt-get install -y libraqm0 libfribidi0 fonts-noto-core fonts-khmeros`.
7. **Smoke-test**: `make prepare S=s1` confirm `subsets/subset_S1.csv`
   appears under your `processed_dir`.
8. **Launch the full run**: `make train S=s4`. On Lightning, detach with
   the Studio's persistent session. Monitor with `make monitor S=s4` from
   a second terminal (read-only safe to run concurrently).

### Ongoing sync (after the first pull)
- Code changes on laptop -> `git push` -> on the instance: `git pull`. Your
  `local.yaml` on each machine is untouched (git-ignored).
- Never edit `base.yaml` or `sN.yaml` with machine-specific paths -- they're
  shared. If you need a per-machine override, put it in `local.yaml`.
- To sync produced checkpoints back to your laptop, use `scp`/`rsync`/durable
  storage. Don't commit them (they're in `.gitignore` anyway, at ~450 MB each).
