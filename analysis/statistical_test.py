#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Baseline (Phase 1) vs. proposed (Phase 2) on the per-subject LOSO predictions.

* paired t-test on the per-subject correctness (0/1)
* exact McNemar test on the discordant subjects (the usual test for paired binary outcomes)

Usage (from the repository root):
    python analysis/statistical_test.py
"""

import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import pandas as pd
from scipy import stats

from analysis.registry import baseline_and_proposed


def load_aligned(base_dir: Path, prop_dir: Path):
    df_b = pd.read_csv(base_dir / "fold_results.csv").sort_values("test_subject").reset_index(drop=True)
    df_p = pd.read_csv(prop_dir / "fold_results.csv").sort_values("test_subject").reset_index(drop=True)
    if not df_b["test_subject"].equals(df_p["test_subject"]):
        raise ValueError("The two runs do not contain the same test subjects.")
    if not df_b["y_true"].equals(df_p["y_true"]):
        raise ValueError("The two runs disagree on the true labels.")
    return df_b, df_p


def main():
    base_dir, prop_dir = baseline_and_proposed()
    print(f"Baseline : {base_dir}")
    print(f"Proposed : {prop_dir}")

    df_b, df_p = load_aligned(base_dir, prop_dir)
    b_correct = (df_b["y_true"] == df_b["y_pred"]).astype(int)
    p_correct = (df_p["y_true"] == df_p["y_pred"]).astype(int)

    print("-" * 50)
    print(f"Baseline correct : {b_correct.sum()} / {len(b_correct)} (acc {b_correct.mean():.4f})")
    print(f"Proposed correct : {p_correct.sum()} / {len(p_correct)} (acc {p_correct.mean():.4f})")

    print("-" * 50)
    if (b_correct == p_correct).all():
        print("Paired t-test   : not defined (identical correctness for every subject)")
    else:
        t_stat, p_val = stats.ttest_rel(b_correct, p_correct)
        print(f"Paired t-test   : t = {t_stat:.4f}, p = {p_val:.5f}")

    n01 = int(((b_correct == 0) & (p_correct == 1)).sum())  # only the proposed model is correct
    n10 = int(((b_correct == 1) & (p_correct == 0)).sum())  # only the baseline is correct
    if n01 + n10 == 0:
        print("McNemar (exact) : not defined (no discordant subjects)")
    else:
        p_mcnemar = stats.binomtest(n01, n01 + n10, 0.5, alternative="two-sided").pvalue
        print(f"McNemar (exact) : discordant baseline-only={n10}, proposed-only={n01}, p = {p_mcnemar:.5f}")
    print("-" * 50)


if __name__ == "__main__":
    main()
