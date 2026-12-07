from typing import Dict

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    matthews_corrcoef,
    precision_recall_fscore_support,
)


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int) -> Dict[str, float]:
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    out = {
        "acc": float(accuracy_score(y_true, y_pred)),
        "bal_acc": float(balanced_accuracy_score(y_true, y_pred)),
        "mcc": float(matthews_corrcoef(y_true, y_pred)),
    }

    _prec, _rec, f1, sup = precision_recall_fscore_support(
        y_true, y_pred, labels=list(range(n_classes)), zero_division=0
    )
    out["macro_f1"] = float(np.mean(f1))
    out["weighted_f1"] = float(np.average(f1, weights=sup)) if sup.sum() > 0 else 0.0

    if n_classes == 2:
        # Class 0 (the first entry of TARGET_LABELS, "A" = Alzheimer's disease) is the positive class.
        # sensitivity = recall of class 0, specificity = recall of class 1.
        tp_pos = int(((y_true == 0) & (y_pred == 0)).sum())
        fn_pos = int(((y_true == 0) & (y_pred == 1)).sum())
        tn_neg = int(((y_true == 1) & (y_pred == 1)).sum())
        fp_neg = int(((y_true == 1) & (y_pred == 0)).sum())
        out["sens"] = 0.0 if (tp_pos + fn_pos) == 0 else float(tp_pos / (tp_pos + fn_pos))
        out["spec"] = 0.0 if (tn_neg + fp_neg) == 0 else float(tn_neg / (tn_neg + fp_neg))

    return out


def bootstrap_std(
    y_true: np.ndarray, y_pred: np.ndarray, n_classes: int, seed: int, n_iterations: int = 1000
) -> Dict[str, float]:
    """Bootstrap standard deviation of every metric returned by compute_metrics."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    rng = np.random.default_rng(seed + 555)
    n = len(y_true)
    samples = []
    for _ in range(n_iterations):
        idx = rng.choice(n, n, replace=True)
        samples.append(compute_metrics(y_true[idx], y_pred[idx], n_classes))
    return {k: float(np.std([s[k] for s in samples])) for k in samples[0]}


def compute_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int) -> np.ndarray:
    return confusion_matrix(y_true, y_pred, labels=list(range(n_classes))).astype(int)
