#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Summary table of all models (latest run of each).

Output: $REVE_RESULTS_DIR/summary_table.csv

Usage (from the repository root):
    python analysis/analyze.py
"""

import csv
import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from analysis.registry import load_run_meta, model_runs
from reve_pipeline.common.paths import RESULTS_ROOT

METRICS_KEYS = ["acc", "bal_acc", "mcc", "macro_f1", "weighted_f1", "sens", "spec"]


def main():
    rows = []
    for name, run_dir in model_runs():
        obj = load_run_meta(run_dir)
        if obj is None:
            print(f"[skip] {name}: no run_meta.json ({run_dir})")
            continue
        meta = obj.get("meta", {})
        g = obj.get("global_metrics", {})
        g_std = obj.get("global_metrics_std", {})
        row = {"model": name, "run_dir": str(run_dir), "created_at": meta.get("created_at", ""),
               "n_subjects": meta.get("n_subjects", "")}
        for k in METRICS_KEYS:
            row[k] = g.get(k, "")
            row[f"{k}_std"] = g_std.get(k, "")
        rows.append(row)
        acc, mcc = g.get("acc"), g.get("mcc")
        acc_s = f"{acc:.4f}" if isinstance(acc, (int, float)) else "?"
        mcc_s = f"{mcc:.4f}" if isinstance(mcc, (int, float)) else "?"
        print(f"[ok] {name:15s} acc={acc_s} mcc={mcc_s}")

    if not rows:
        print("No results found.")
        return

    out_csv = Path(RESULTS_ROOT) / "summary_table.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Summary table -> {out_csv} ({len(rows)} models)")


if __name__ == "__main__":
    main()
