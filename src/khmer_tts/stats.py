"""Bootstrap confidence intervals and paired subset comparisons.

Implements the statistical evaluation protocol from Section 3.6 and Table 5 of
*The Impact of Lexical Diversity and Data Scale on Fine-Tuning Khmer MMS-TTS*:

* 95% bootstrap confidence intervals (10,000 resamples, ``seed=0``) for single
  subset summaries.
* Paired bootstrap differences across matched utterances (joined on ``utt``)
  for all pairwise subset comparisons (S2 vs. S1, S3 vs. S2, S4 vs. S3, etc.),
  flagging intervals that exclude zero with ``*``.

CLI::

    python -m khmer_tts.stats \\
        --inputs S1:eval_S1.csv S2:eval_S2.csv S3:eval_S3.csv S4:eval_S4.csv \\
        --output paired_differences.csv
"""

from __future__ import annotations

import argparse
from typing import Iterable

import numpy as np
import pandas as pd

DEFAULT_METRICS: tuple[str, ...] = ("mcd", "stoi_aligned", "sim")


def bootstrap_ci(
    values: Iterable[float],
    n_resamples: int = 10000,
    seed: int = 0,
    alpha: float = 0.05,
) -> tuple[float, float]:
    """Return ``(ci_low, ci_high)`` percentile bootstrap CI for the mean.

    Non-finite values (NaN / Inf) are filtered out before resampling.
    """
    arr = np.asarray(list(values), dtype=float)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return (float("nan"), float("nan"))

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_resamples, arr.size))
    means = arr[idx].mean(axis=1)
    lo, hi = np.percentile(means, [100.0 * alpha / 2.0, 100.0 * (1.0 - alpha / 2.0)])
    return (float(lo), float(hi))


def paired_bootstrap_diff(
    df_a: pd.DataFrame,
    df_b: pd.DataFrame,
    metric: str,
    n_resamples: int = 10000,
    seed: int = 0,
    join_col: str = "utt",
) -> dict[str, float | int | bool | str]:
    """Compute paired bootstrap difference ``(df_a[metric] - df_b[metric])``.

    Utterances are matched strictly on ``join_col`` (default ``"utt"``).
    Returns a dict with ``n_paired``, ``mean_diff``, ``ci_low``, ``ci_high``,
    and ``excludes_zero``.
    """
    if metric not in df_a.columns or metric not in df_b.columns:
        return {
            "metric": metric,
            "n_paired": 0,
            "mean_diff": float("nan"),
            "ci_low": float("nan"),
            "ci_high": float("nan"),
            "excludes_zero": False,
        }

    merged = df_a[[join_col, metric]].merge(
        df_b[[join_col, metric]],
        on=join_col,
        how="inner",
        suffixes=("_a", "_b"),
    )
    diff = (
        merged[f"{metric}_a"].to_numpy(dtype=float)
        - merged[f"{metric}_b"].to_numpy(dtype=float)
    )
    diff = diff[np.isfinite(diff)]
    if diff.size == 0:
        return {
            "metric": metric,
            "n_paired": 0,
            "mean_diff": float("nan"),
            "ci_low": float("nan"),
            "ci_high": float("nan"),
            "excludes_zero": False,
        }

    lo, hi = bootstrap_ci(diff, n_resamples=n_resamples, seed=seed)
    return {
        "metric": metric,
        "n_paired": int(diff.size),
        "mean_diff": float(diff.mean()),
        "ci_low": lo,
        "ci_high": hi,
        "excludes_zero": bool(lo > 0.0 or hi < 0.0),
    }


def compare_subsets(
    subset_dfs: dict[str, pd.DataFrame],
    metrics: tuple[str, ...] = DEFAULT_METRICS,
    n_resamples: int = 10000,
    seed: int = 0,
) -> pd.DataFrame:
    """Compute pairwise paired-bootstrap comparisons for all ``(later vs earlier)`` pairs.

    Preserves the order of ``subset_dfs``: for indices ``i < j``, computes
    ``subset[j] - subset[i]`` (e.g., ``S2 - S1``, ``S3 - S2``, ``S4 - S3``).
    """
    names = list(subset_dfs.keys())
    rows: list[dict] = []
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            earlier, later = names[i], names[j]
            for metric in metrics:
                res = paired_bootstrap_diff(
                    subset_dfs[later],
                    subset_dfs[earlier],
                    metric=metric,
                    n_resamples=n_resamples,
                    seed=seed,
                )
                if res["n_paired"] == 0:
                    continue
                rows.append(
                    {
                        "comparison": f"{later} vs. {earlier}",
                        "subset_later": later,
                        "subset_earlier": earlier,
                        **res,
                    }
                )
    return pd.DataFrame(rows)


def _parse_input_spec(spec: str) -> tuple[str, str]:
    if ":" not in spec:
        raise argparse.ArgumentTypeError(
            f"Expected LABEL:PATH (e.g. S1:eval_S1.csv), got {spec!r}"
        )
    label, path = spec.split(":", 1)
    return label.strip(), path.strip()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run paired bootstrap comparisons across subset evaluation CSVs."
    )
    parser.add_argument(
        "--inputs",
        nargs="+",
        required=True,
        help="Ordered LABEL:CSV pairs (e.g. S1:eval_S1.csv S2:eval_S2.csv ...).",
    )
    parser.add_argument(
        "--metrics",
        default=",".join(DEFAULT_METRICS),
        help=f"Comma-separated metric columns (default: {','.join(DEFAULT_METRICS)}).",
    )
    parser.add_argument(
        "--resamples",
        type=int,
        default=10000,
        help="Number of bootstrap resamples (default: 10000).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Random seed for bootstrap resampling (default: 0).",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Optional path to save pairwise comparison CSV.",
    )
    args = parser.parse_args()

    subset_dfs: dict[str, pd.DataFrame] = {}
    for spec in args.inputs:
        label, path = _parse_input_spec(spec)
        subset_dfs[label] = pd.read_csv(path)

    metrics = tuple(m.strip() for m in args.metrics.split(",") if m.strip())

    print("=== Per-subset summary (mean [95% bootstrap CI]) ===")
    for label, df in subset_dfs.items():
        parts = [f"{label:<6} (n={len(df)})"]
        for m in metrics:
            if m in df.columns:
                vals = df[m].dropna().to_numpy(dtype=float)
                lo, hi = bootstrap_ci(vals, n_resamples=args.resamples, seed=args.seed)
                parts.append(f"{m}={vals.mean():.3f} [{lo:.3f}, {hi:.3f}]")
        print("  " + " | ".join(parts))

    paired = compare_subsets(
        subset_dfs,
        metrics=metrics,
        n_resamples=args.resamples,
        seed=args.seed,
    )
    print("\n=== Paired bootstrap differences (later - earlier; * = 95% CI excludes 0) ===")
    for _, r in paired.iterrows():
        star = " *" if r["excludes_zero"] else ""
        print(
            f"  {r['metric']:<13} {r['comparison']:<12} "
            f"{r['mean_diff']:+.3f} [{r['ci_low']:+.3f}, {r['ci_high']:+.3f}]{star} "
            f"(n={r['n_paired']})"
        )

    if args.output:
        paired.to_csv(args.output, index=False)
        print(f"\nSaved -> {args.output}")


if __name__ == "__main__":
    main()
