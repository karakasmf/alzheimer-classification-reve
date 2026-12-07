#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Grouped bar chart of all models over the main metrics (error bars = bootstrap SD).

Output: $REVE_RESULTS_DIR/grouped_metrics_barplot.png

Usage (from the repository root):
    python analysis/plot_grouped_bar.py
"""

import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from analysis.registry import load_run_meta, model_runs
from reve_pipeline.common.paths import RESULTS_ROOT

METRICS = ["acc", "mcc", "macro_f1", "sens", "spec"]
METRIC_LABELS = ["Accuracy", "MCC", "Macro F1", "Sensitivity", "Specificity"]


def main():
    runs = []
    for name, run_dir in model_runs():
        obj = load_run_meta(run_dir)
        if obj is None or not obj.get("global_metrics"):
            print(f"[skip] {name}: no results")
            continue
        runs.append((name, obj["global_metrics"], obj.get("global_metrics_std", {})))

    if not runs:
        print("No results found.")
        return

    x = np.arange(len(METRICS))
    width = 0.8 / len(runs)
    cmap = plt.get_cmap("tab10")
    fig, ax = plt.subplots(figsize=(15, 8))

    for i, (name, g, g_std) in enumerate(runs):
        means = [g.get(m, 0) for m in METRICS]
        stds = [g_std.get(m, 0) for m in METRICS]
        offset = (i - len(runs) / 2) * width + width / 2
        rects = ax.bar(x + offset, means, width, label=name, yerr=stds, capsize=4,
                       color=cmap(i % 10), alpha=0.9, edgecolor="black")
        for j, rect in enumerate(rects):
            h = rect.get_height()
            if h > 0:
                ax.annotate(f"{h:.3f}", xy=(rect.get_x() + rect.get_width() / 2, h + stds[j]),
                            xytext=(0, 8), textcoords="offset points", ha="center", va="bottom",
                            rotation=90, fontsize=9, fontweight="bold")

    ax.set_ylabel("Score", fontsize=12, fontweight="bold")
    ax.set_title("Model comparison (Alzheimer's disease vs. healthy controls)", fontsize=14, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(METRIC_LABELS, fontsize=11, fontweight="bold")
    ax.set_ylim(0, 1.22)
    ax.grid(axis="y", linestyle="--", alpha=0.7)
    ax.legend(title="Models", bbox_to_anchor=(1.01, 1), loc="upper left", fontsize=10)
    fig.tight_layout()

    out = Path(RESULTS_ROOT) / "grouped_metrics_barplot.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved -> {out}")


if __name__ == "__main__":
    main()
