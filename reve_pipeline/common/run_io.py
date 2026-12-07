import csv
import json
from pathlib import Path
from typing import Dict, List

import numpy as np

from reve_pipeline.common.metrics import compute_confusion_matrix


def save_run(
    run_dir,
    fold_rows: List[Dict],
    y_true: np.ndarray,
    y_pred: np.ndarray,
    n_classes: int,
    id_to_label: Dict[int, str],
    run_meta: Dict,
    plot_confusion: bool = False,
) -> None:
    """Write fold_results.csv, confusion_matrix.{npy,csv[,png]} and run_meta.json to run_dir."""
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    labels = [id_to_label[i] for i in range(n_classes)]

    with open(run_dir / "fold_results.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(fold_rows[0].keys()))
        writer.writeheader()
        writer.writerows(fold_rows)

    cm = compute_confusion_matrix(y_true, y_pred, n_classes=n_classes)
    np.save(run_dir / "confusion_matrix.npy", cm)
    with open(run_dir / "confusion_matrix.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow([""] + labels)
        for i in range(n_classes):
            w.writerow([labels[i]] + cm[i].tolist())

    if plot_confusion:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import seaborn as sns

        plt.figure(figsize=(7, 5))
        ax = sns.heatmap(
            cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=labels, yticklabels=labels, cbar=True, annot_kws={"size": 16},
        )
        plt.ylabel("True Label", fontsize=14)
        plt.xlabel("Predicted Label", fontsize=14)
        ax.tick_params(left=False, bottom=False)
        plt.yticks(rotation=0, va="center")
        plt.tight_layout()
        plt.savefig(run_dir / "confusion_matrix.png", dpi=300)
        plt.close()

    with open(run_dir / "run_meta.json", "w", encoding="utf-8") as f:
        json.dump(run_meta, f, indent=2, ensure_ascii=False)

    print(f"Results saved -> {run_dir}")


def format_metrics(metrics: Dict[str, float], metrics_std: Dict[str, float]) -> Dict[str, str]:
    return {k: f"{metrics[k]:.4f} ± {metrics_std[k]:.4f}" for k in metrics}
