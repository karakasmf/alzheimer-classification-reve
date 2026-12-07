#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Shared utilities for the linear-probing benchmarks (BIOT, LaBraM, LEAD).

Protocol (identical for every foundation model):
  1. the pre-trained backbone is frozen;
  2. every window of a subject is embedded and the window embeddings are averaged
     into one subject embedding;
  3. leave-one-subject-out classification with StandardScaler + SVC;
  4. metrics with bootstrap standard deviation (1000 resamples).
"""

import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Callable, Dict, List

import numpy as np
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

# benchmark/common/benchmark_utils.py -> parents[2] = repository root
_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from reve_pipeline.common.cache_io import load_window_pkl
from reve_pipeline.common.metrics import bootstrap_std, compute_metrics
from reve_pipeline.common.run_io import format_metrics, save_run
from reve_pipeline.common.subjects import cache_layout, check_shape, collect_subjects


def add_to_sys_path(path: Path, what: str) -> None:
    """Make a cloned upstream repository importable, or stop with a clear message."""
    path = Path(path)
    if not path.exists():
        raise SystemExit(
            f"[setup] {what} repository not found at {path}. "
            f"Run scripts/fetch_benchmarks.(sh|ps1) or set the corresponding *_REPO_DIR variable."
        )
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))


def check_file(path: Path, what: str) -> Path:
    path = Path(path)
    if not path.exists():
        raise SystemExit(f"[setup] {what} not found at {path}.")
    return path


def load_subjects(target_labels: List[str]):
    """
    Returns
    -------
    subjects    : list of dict {sid, pkl, label}, sorted by subject id
    id_to_label : {class_id: label}
    ch_names    : channel names in the order stored in the window cache
    """
    subj_items, id_to_label = collect_subjects(target_labels)
    ch_names, _n_ch, _win = cache_layout(subj_items)
    subjects = [{"sid": sid, "pkl": pkl, "label": y} for (sid, pkl, y) in subj_items]
    return subjects, id_to_label, ch_names


def extract_subject_embeddings(subjects: List[Dict], embed_fn: Callable[[np.ndarray], np.ndarray]):
    """Apply embed_fn ((N, C, T) windows -> (D,) subject embedding) to every subject."""
    _, X0, _ = load_window_pkl(subjects[0]["pkl"])
    n_ch, win_samp = X0.shape[1], X0.shape[2]

    X, y = [], []
    for subj in subjects:
        _, X_win, _ = load_window_pkl(subj["pkl"])
        check_shape(subj["sid"], X_win, n_ch, win_samp)
        h = embed_fn(X_win)
        X.append(h)
        y.append(subj["label"])
        print(f"  embedded {subj['sid']}  shape={tuple(h.shape)}", flush=True)
    return np.stack(X, axis=0), np.asarray(y, dtype=int)


def run_loso_svm(X: np.ndarray, y: np.ndarray, subjects: List[Dict], id_to_label: Dict[int, str], seed: int):
    """Leave-one-subject-out classification with StandardScaler + SVC (RBF)."""
    y_true_all, y_pred_all, fold_rows = [], [], []

    for i, subj in enumerate(subjects):
        X_train = np.delete(X, i, axis=0)
        y_train = np.delete(y, i, axis=0)

        clf = make_pipeline(StandardScaler(), SVC(probability=True, random_state=seed))
        t0 = time.time()
        clf.fit(X_train, y_train)
        pred = int(clf.predict(X[i:i + 1])[0])
        prob = clf.predict_proba(X[i:i + 1])[0]
        dt = time.time() - t0

        y_true_all.append(int(y[i]))
        y_pred_all.append(pred)
        row = {
            "fold_idx": i + 1,
            "test_subject": subj["sid"],
            "y_true": int(y[i]),
            "y_pred": pred,
            "y_true_label": id_to_label[int(y[i])],
            "y_pred_label": id_to_label[pred],
            "runtime_sec": dt,
        }
        for cls_pos, cls in enumerate(clf.classes_):
            row[f"prob_{id_to_label[int(cls)]}"] = float(prob[cls_pos])
        fold_rows.append(row)
        print(f"  [Fold {i + 1}/{len(subjects)}] test={subj['sid']} "
              f"true={id_to_label[int(y[i])]} pred={id_to_label[pred]}")

    return np.asarray(y_true_all), np.asarray(y_pred_all), fold_rows


def evaluate_and_save(model_name: str, results_dir: Path, X: np.ndarray, y: np.ndarray, subjects: List[Dict],
                      id_to_label: Dict[int, str], seed: int, extra_meta: Dict) -> None:
    print("Running LOSO SVM ...")
    y_true, y_pred, fold_rows = run_loso_svm(X, y, subjects, id_to_label, seed)
    n_classes = len(id_to_label)
    metrics = compute_metrics(y_true, y_pred, n_classes)
    metrics_std = bootstrap_std(y_true, y_pred, n_classes, seed)
    formatted = format_metrics(metrics, metrics_std)

    meta = {
        "run_id": f"{model_name}_linear_probe",
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "phase": "linear_probe_benchmark",
        "model": model_name,
        "n_subjects": len(subjects),
        "embed_dim": int(X.shape[1]),
        "seed": seed,
    }
    meta.update(extra_meta)
    save_run(
        results_dir, fold_rows, y_true, y_pred, n_classes, id_to_label,
        {"meta": meta, "global_metrics": metrics,
         "global_metrics_std": metrics_std, "global_metrics_formatted": formatted},
        plot_confusion=True,
    )

    print("=" * 78)
    print(f"{model_name} linear probing DONE -> {results_dir}")
    for k, v in formatted.items():
        print(f"  {k}: {v}")
    print("=" * 78)
