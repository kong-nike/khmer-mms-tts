"""TensorBoard monitoring: parse event files, plot loss curves + LR, find the
best checkpoint by eval loss.

This is the descendant of the earlier monitoring script that
was kept intentionally separate from training -- it only *reads* from the
checkpoint dir, never writes.

It finds every ``events.out.tfevents.*`` file under
``cfg["paths"]["output_dir"]`` (recursively), merges them by step (later files
win on duplicate steps), and produces:

* ``loss_curves.png`` -- train + eval loss curves (summed + per-term:
                                mel, kl, duration, disc, gen, fmaps) on shared
                                axes. LR is excluded (different scale).
* ``learning_rate.png`` -- learning-rate schedule on its own axis.
* ``val_loss_breakdown.png`` -- two-panel: train-vs-val mel loss, and val KL
                                loss. Mirrors the reference two-panel layout.
* ``best_checkpoints.txt`` -- table of checkpoints ranked by
                                ``val_loss_mel_kl`` (falls back to
                                ``val_summed_losses`` / ``val_loss_mel`` /
                                ``val_loss_kl`` if absent).

All artefacts land under ``{project_root}/monitoring/{subset_id}/``.

The ``EventAccumulator.Reload()`` pattern from the reference script is preserved
verbatim: each event-file parent directory is loaded into its own
accumulator, reloaded, and its scalars merged into per-tag ``step -> value``
dicts. This handles the common case where training was resumed and logs were
split across multiple event files.
"""

from __future__ import annotations

import argparse
import glob
import os
from typing import Any

import matplotlib

# Headless backend: no display server on the training host.
matplotlib.use("Agg")
import matplotlib.pyplot as plt # noqa: E402 (must follow matplotlib.use)
from tensorboard.backend.event_processing.event_accumulator import ( # noqa: E402
    EventAccumulator,
)

from khmer_tts.config import add_config_arg, load_config # noqa: E402
from khmer_tts.paths import ensure_dirs # noqa: E402


# The full set of scalar tags we care about (union of train + val + lr).
# Kept identical to the reference script so the produced figures match what the
# earlier monitoring script drew; the val_* tags are appended so the
# validation-loss panel has something to plot.
_TAGS: tuple[str, ...] = (
    "train_summed_losses",
    "train_loss_disc",
    "train_loss_real_disc",
    "train_loss_fake_disc",
    "train_loss_duration",
    "train_loss_mel",
    "train_loss_kl",
    "train_loss_fmaps",
    "train_loss_gen",
    "lr",
    "val_loss_mel",
    "val_loss_kl",
    "val_loss_mel_kl",
    "val_summed_losses",
)


def _find_event_dirs(log_dir: str) -> list[str]:
    """Return the sorted set of directories that contain TensorBoard event files.

    TensorBoard event files are named ``events.out.tfevents.*`` and may live
    in nested subfolders (the Trainer writes one per resume). We use the
    parent directory of each as the unit of EventAccumulator loading, exactly
    as the reference script does.
    """
    event_files = glob.glob(
        os.path.join(log_dir, "**", "events.out.tfevents.*"), recursive=True
    )
    event_dirs = sorted(set(os.path.dirname(f) for f in event_files))
    return event_dirs


def load_metrics(log_dir: str) -> dict[str, dict[int, float]]:
    """Merge every event file under ``log_dir`` into ``{tag: {step: value}}``.

    Later event files overwrite duplicate ``(tag, step)`` entries, matching
    the reference behaviour when training is resumed across multiple
    sessions.
    """
    event_dirs = _find_event_dirs(log_dir)
    print(f"Found {len(event_dirs)} directories containing event files:")
    for d in event_dirs:
        print(" ", d)

    combined: dict[str, dict[int, float]] = {}
    for d in event_dirs:
        try:
            ea = EventAccumulator(d)
            ea.Reload()
            available = ea.Tags().get("scalars", [])
            for tag in available:
                combined.setdefault(tag, {})
                for x in ea.Scalars(tag):
                    # Later files overwrite dupes at the same step.
                    combined[tag][x.step] = x.value
        except Exception as e:
            print(f" Skipped {d}: {e}")
    return combined


def _steps_values(metric: dict[int, float]) -> tuple[list[int], list[float]]:
    """Sort a ``{step: value}`` dict into parallel (steps, values) lists."""
    steps = sorted(metric.keys())
    return steps, [metric[s] for s in steps]


def plot_loss_curves(combined: dict[str, dict[int, float]], out_path: str) -> None:
    """Plot every train + val loss tag on shared axes.

    LR is excluded -- it lives on a very different scale (1e-5 vs 1e+1) and
    would crush the loss curves. See :func:`plot_learning_rate`.
    """
    plt.figure(figsize=(12, 7))
    for tag in _TAGS:
        if tag == "lr":
            continue
        metric = combined.get(tag)
        if not metric:
            continue
        steps, values = _steps_values(metric)
        plt.plot(steps, values, label=tag, alpha=0.7)
    plt.xlabel("Training Steps")
    plt.ylabel("Loss Value")
    plt.title("MMS-TTS Fine-tuning Loss Curves (train + validation)")
    plt.legend()
    plt.grid(True)
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f" Wrote {out_path}")


def plot_learning_rate(combined: dict[str, dict[int, float]], out_path: str) -> None:
    """Plot the learning-rate schedule on its own axis."""
    metric = combined.get("lr")
    if not metric:
        print("No 'lr' tag found; skipping learning-rate plot.")
        return
    steps, values = _steps_values(metric)
    plt.figure(figsize=(12, 5))
    plt.plot(steps, values, color="tab:green", linewidth=2)
    plt.xlabel("Training Steps")
    plt.ylabel("Learning Rate")
    plt.title("Learning-Rate Schedule")
    plt.grid(True)
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f" Wrote {out_path}")


def plot_val_breakdown(combined: dict[str, dict[int, float]], out_path: str) -> None:
    """Two-panel: (left) train vs val mel loss, (right) val KL loss.

    Mirrors the reference two separate figures -- collapsed into a single
    side-by-side image for compactness.
    """
    fig, axes = plt.subplots(1, 2, figsize=(16, 5))

    train_mel = combined.get("train_loss_mel")
    val_mel = combined.get("val_loss_mel")
    if train_mel or val_mel:
        if train_mel:
            s, v = _steps_values(train_mel)
            axes[0].plot(s, v, label="Train Mel Loss", alpha=0.7)
        if val_mel:
            s, v = _steps_values(val_mel)
            axes[0].plot(s, v, label="Validation Mel Loss", linewidth=2)
        axes[0].set_xlabel("Training Steps")
        axes[0].set_ylabel("Loss Value")
        axes[0].set_title("Mel-Spectrogram Loss: Train vs Validation")
        axes[0].legend()
        axes[0].grid(True)

    val_kl = combined.get("val_loss_kl")
    if val_kl:
        s, v = _steps_values(val_kl)
        axes[1].plot(s, v, label="Validation KL Loss", color="orange", linewidth=2)
        axes[1].set_xlabel("Training Steps")
        axes[1].set_ylabel("KL Loss Value")
        axes[1].set_title("Validation KL Divergence Trend")
        axes[1].legend()
        axes[1].grid(True)

    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f" Wrote {out_path}")


def best_checkpoint_table(
    combined: dict[str, dict[int, float]], out_path: str
) -> str:
    """Rank checkpoints by validation loss (lower = better) and write a text table.

    Prefers ``val_loss_mel`` (L1 mel-spectrogram reconstruction loss, the
    closest proxy to MCD; avoids ``val_loss_mel_kl`` where KL dominates and
    biases toward undertrained checkpoints). Falls back to ``val_loss_mel_kl``,
    ``val_summed_losses``, then ``val_loss_kl`` if absent.
    """
    rank_tag = None
    for tag in ("val_loss_mel", "val_loss_mel_kl", "val_summed_losses", "val_loss_kl"):
        if combined.get(tag):
            rank_tag = tag
            break
    if rank_tag is None:
        msg = "No validation loss tags found; cannot rank checkpoints."
        print(msg)
        with open(out_path, "w", encoding="utf-8") as f:
            f.write(msg + "\n")
        return msg

    metric = combined[rank_tag]
    ranked = sorted(metric.items(), key=lambda kv: kv[1]) # ascending loss
    lines = [f"Best checkpoints by {rank_tag} (lower = better):", "-" * 50]
    for rank, (step, loss) in enumerate(ranked[:20], 1):
        marker = " <-- BEST" if rank == 1 else ""
        lines.append(
            f" {rank:2d}. step={step:>7d} {rank_tag}={loss:.6f}{marker}"
        )
    lines.append("-" * 50)
    lines.append(f"Total eval points: {len(ranked)}")
    table = "\n".join(lines)
    print(table)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(table + "\n")
    print(f" Wrote {out_path}")
    return table


def monitor(cfg: dict[str, Any]) -> None:
    """Parse TensorBoard logs under ``cfg["paths"]["output_dir"]`` and emit plots + table."""
    log_dir = cfg["paths"]["output_dir"]
    out_dir = os.path.join(cfg["project_root"], "monitoring", cfg["subset_id"])
    ensure_dirs(out_dir)
    print(f" Monitoring {log_dir}")
    print(f" Writing artefacts to {out_dir}")

    combined = load_metrics(log_dir)

    print("\n=== Real step ranges (merged, deduped) ===")
    for tag in _TAGS:
        metric = combined.get(tag)
        if metric:
            steps = sorted(metric.keys())
            print(
                f" {tag}: {len(steps)} unique steps, range {steps[0]} {steps[-1]}"
            )
        else:
            print(f" {tag}: NO DATA")

    plot_loss_curves(combined, os.path.join(out_dir, "loss_curves.png"))
    plot_learning_rate(combined, os.path.join(out_dir, "learning_rate.png"))
    plot_val_breakdown(combined, os.path.join(out_dir, "val_loss_breakdown.png"))
    best_checkpoint_table(combined, os.path.join(out_dir, "best_checkpoints.txt"))


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Parse TensorBoard logs and plot loss/LR curves + a "
            "best-checkpoint-by-eval-loss table."
        )
    )
    add_config_arg(parser)
    args = parser.parse_args()

    cfg = load_config(args.config)
    monitor(cfg)


if __name__ == "__main__":
    main()
