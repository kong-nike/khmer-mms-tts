"""Unit tests for bootstrap confidence intervals and paired subset comparisons."""

from __future__ import annotations

import math

import pandas as pd

from khmer_tts.stats import bootstrap_ci, compare_subsets, paired_bootstrap_diff


def test_bootstrap_ci_bounds_and_nan_filtering():
    lo, hi = bootstrap_ci([5.0, 5.1, 4.9, 5.2, float("nan")], n_resamples=2000, seed=0)
    assert 4.9 <= lo <= hi <= 5.2


def test_bootstrap_ci_empty_returns_nan():
    lo, hi = bootstrap_ci([float("nan")], n_resamples=100, seed=0)
    assert math.isnan(lo) and math.isnan(hi)


def test_paired_bootstrap_detects_significant_improvement():
    df_s1 = pd.DataFrame(
        {
            "utt": [0, 1, 2, 3, 4],
            "mcd": [5.10, 5.20, 5.05, 5.15, 5.18],
            "stoi_aligned": [0.60, 0.61, 0.59, 0.62, 0.60],
            "sim": [0.80, 0.81, 0.79, 0.80, 0.81],
        }
    )
    df_s4 = pd.DataFrame(
        {
            "utt": [0, 1, 2, 3, 4],
            "mcd": [4.70, 4.80, 4.65, 4.75, 4.78],
            "stoi_aligned": [0.63, 0.64, 0.62, 0.65, 0.63],
            "sim": [0.83, 0.84, 0.82, 0.84, 0.84],
        }
    )

    diff = paired_bootstrap_diff(df_s4, df_s1, metric="mcd", n_resamples=2000, seed=0)
    assert diff["n_paired"] == 5
    assert diff["mean_diff"] < -0.35
    assert diff["excludes_zero"] is True

    table = compare_subsets({"S1": df_s1, "S4": df_s4}, n_resamples=2000, seed=0)
    assert list(table["metric"]) == ["mcd", "stoi_aligned", "sim"]
    assert table["excludes_zero"].all()
