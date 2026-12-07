#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Paired permutation test, baseline (Phase 1) vs. proposed (Phase 2), for every metric.

For each permutation the two models' predictions are swapped for a random half of the
subjects; the p-value is the fraction of permutations whose absolute metric difference is
at least the observed one, with the +1 correction: p = (count + 1) / (N + 1).

Usage (from the repository root):
    python analysis/statistical_test_all.py
"""

import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import numpy as np
from tqdm import tqdm

from analysis.registry import baseline_and_proposed
from analysis.statistical_test import load_aligned
from reve_pipeline.common.metrics import compute_metrics

N_PERMUTATIONS = 10_000
SEED = 42
METRIC_KEYS = ["acc", "bal_acc", "mcc", "macro_f1", "sens", "spec"]


def main():
    base_dir, prop_dir = baseline_and_proposed()
    df_b, df_p = load_aligned(base_dir, prop_dir)

    y_true = df_b["y_true"].to_numpy()
    y_pred_b = df_b["y_pred"].to_numpy()
    y_pred_p = df_p["y_pred"].to_numpy()
    n_classes = int(max(y_true.max(), y_pred_b.max(), y_pred_p.max())) + 1

    metrics_b = compute_metrics(y_true, y_pred_b, n_classes)
    metrics_p = compute_metrics(y_true, y_pred_p, n_classes)
    keys = [k for k in METRIC_KEYS if k in metrics_b]
    delta_obs = {k: abs(metrics_p[k] - metrics_b[k]) for k in keys}
    count = {k: 0 for k in keys}

    rng = np.random.default_rng(SEED)
    print(f"Permutation test ({N_PERMUTATIONS:,} permutations) ...")
    for _ in tqdm(range(N_PERMUTATIONS)):
        swap = rng.random(len(y_true)) < 0.5
        pm_b = compute_metrics(y_true, np.where(swap, y_pred_p, y_pred_b), n_classes)
        pm_p = compute_metrics(y_true, np.where(swap, y_pred_b, y_pred_p), n_classes)
        for k in keys:
            if abs(pm_p[k] - pm_b[k]) >= delta_obs[k] - 1e-12:
                count[k] += 1

    print("\n" + "=" * 70)
    print(f"{'Metric':<12} | {'Baseline':>9} | {'Proposed':>9} | {'p-value':>8} | p < 0.05")
    print("-" * 70)
    for k in keys:
        p = (count[k] + 1) / (N_PERMUTATIONS + 1)
        print(f"{k:<12} | {metrics_b[k]:>9.4f} | {metrics_p[k]:>9.4f} | {p:>8.4f} | {'yes' if p < 0.05 else 'no'}")
    print("=" * 70)


if __name__ == "__main__":
    main()
