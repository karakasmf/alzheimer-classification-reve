#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Phase 1 - Baseline: frozen REVE + subject-level mean pooling + linear probe (PyTorch).

Protocol: leave-one-subject-out (LOSO). In every fold the frozen REVE encoder embeds the
windows of each training subject, the window embeddings are mean-pooled into one subject
embedding, and a single linear layer is trained on the subject embeddings (80/20 internal
train/validation split, early stopping on validation loss). The held-out subject is
classified from its pooled embedding.

Usage (from the repository root):
    python -m reve_pipeline.runner.phase1_baseline_torchprobe_loso
"""

import csv
import os
import random
import sys
import time
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from reve_pipeline.common.cache_io import load_window_pkl, subsample
from reve_pipeline.common.metrics import bootstrap_std, compute_metrics
from reve_pipeline.common.paths import RESULTS_ROOT, WINDOW_DIR
from reve_pipeline.common.pooling import pool_subject
from reve_pipeline.common.reve_embed import extract_window_embeddings, load_reve, make_pos
from reve_pipeline.common.run_io import format_metrics, save_run
from reve_pipeline.common.subjects import cache_layout, check_shape, collect_subjects

# =========================
# CONFIG
# =========================
TARGET_LABELS = ["A", "C"]
SEED = 42

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

REVE_MODEL_NAME = "brain-bzh/reve-base"
REVE_POS_NAME = "brain-bzh/reve-positions"

BATCH_SIZE = 256
MAX_TRAIN_WINDOWS_PER_SUBJ = 300
MAX_TEST_WINDOWS_PER_SUBJ = None

POOLING = "mean"          # mean | trimmed_mean
TRIM_RATIO = 0.1

# Linear probe
EPOCHS = 30
LR = 1e-3
WEIGHT_DECAY = 0.0
PATIENCE = 8
VAL_FRACTION = 0.2


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class TorchLinearProbe(nn.Module):
    def __init__(self, d: int, n_classes: int):
        super().__init__()
        self.fc = nn.Linear(d, n_classes)

    def forward(self, x):
        return self.fc(x)


def train_probe(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: Optional[np.ndarray],
    y_val: Optional[np.ndarray],
    n_classes: int,
    log_csv_path: str,
) -> TorchLinearProbe:
    """Full-batch training of a linear layer with early stopping on validation loss."""
    X_train_t = torch.from_numpy(X_train).to(DEVICE, dtype=torch.float32)
    y_train_t = torch.from_numpy(y_train).to(DEVICE, dtype=torch.long)

    has_val = X_val is not None and y_val is not None and len(y_val) > 0
    if has_val:
        X_val_t = torch.from_numpy(X_val).to(DEVICE, dtype=torch.float32)
        y_val_t = torch.from_numpy(y_val).to(DEVICE, dtype=torch.long)

    model = TorchLinearProbe(X_train.shape[1], n_classes).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)

    best_val, best_state, bad = None, None, 0

    with open(log_csv_path, "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow(["epoch", "train_loss", "train_acc", "val_loss", "val_acc", "lr"])

    for epoch in range(1, EPOCHS + 1):
        model.train()
        opt.zero_grad()
        logits = model(X_train_t)
        loss = F.cross_entropy(logits, y_train_t)
        loss.backward()
        opt.step()

        with torch.no_grad():
            train_acc = (torch.argmax(logits, dim=1) == y_train_t).float().mean().item()
            train_loss = float(loss.item())
            val_loss, val_acc = "", ""
            if has_val:
                model.eval()
                v_logits = model(X_val_t)
                val_loss = float(F.cross_entropy(v_logits, y_val_t).item())
                val_acc = float((torch.argmax(v_logits, dim=1) == y_val_t).float().mean().item())

        with open(log_csv_path, "a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow([epoch, train_loss, train_acc, val_loss, val_acc, opt.param_groups[0]["lr"]])

        if has_val:
            if best_val is None or val_loss < best_val:
                best_val = val_loss
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                bad = 0
            else:
                bad += 1
                if bad >= PATIENCE:
                    break

    if best_state is not None:
        model.load_state_dict(best_state)
    return model


@dataclass
class RunMeta:
    run_id: str
    created_at: str
    phase: str
    probe_type: str
    target_labels: List[str]
    class_order_used: List[str]
    seed: int
    device: str
    reve_model_name: str
    reve_pos_name: str
    batch_size: int
    max_train_windows_per_subj: Optional[int]
    max_test_windows_per_subj: Optional[int]
    pooling: str
    trim_ratio: float
    epochs: int
    lr: float
    weight_decay: float
    patience: int
    n_subjects: int
    n_channels: int
    win_samp: int


def main():
    set_seed(SEED)

    tag = "-".join(TARGET_LABELS)
    run_id = datetime.now().strftime("run_%Y%m%d-%H%M%S")
    run_dir = Path(RESULTS_ROOT) / tag / f"phase1_baseline_{run_id}"
    os.makedirs(run_dir, exist_ok=True)

    subj_items, id_to_label = collect_subjects(TARGET_LABELS)
    ch_names, n_ch, win_samp = cache_layout(subj_items)
    n_classes = len(id_to_label)

    print("=" * 78)
    print(f"[{tag}] PHASE-1 BASELINE (frozen REVE + linear probe) | DEVICE: {DEVICE}")
    print(f"[{tag}] WINDOW_DIR: {WINDOW_DIR}")
    print(f"[{tag}] Subjects: {len(subj_items)} | class order: {[id_to_label[i] for i in range(n_classes)]}")
    print("=" * 78, flush=True)

    reve, pos_bank = load_reve(REVE_MODEL_NAME, REVE_POS_NAME, DEVICE)
    pos = make_pos(pos_bank, ch_names, DEVICE)

    fold_rows: List[Dict] = []
    y_true_all, y_pred_all = [], []

    for fold_idx, (test_sid, test_pkl, y_test) in enumerate(subj_items, start=1):
        t0 = time.time()
        print(f"[{tag}] Fold {fold_idx:03d}/{len(subj_items)} test={test_sid} y_true={id_to_label[y_test]}", flush=True)

        train_items = [(sid, pkl, y) for (sid, pkl, y) in subj_items if sid != test_sid]

        X_train_subj, y_train_subj = [], []
        for sid, pkl, y in train_items:
            _, X, _ = load_window_pkl(pkl)
            check_shape(sid, X, n_ch, win_samp)
            X = subsample(X, MAX_TRAIN_WINDOWS_PER_SUBJ, SEED + fold_idx)
            w_emb = extract_window_embeddings(reve, pos, X, batch_size=BATCH_SIZE, device=DEVICE)
            X_train_subj.append(pool_subject(w_emb, method=POOLING, trim_ratio=TRIM_RATIO))
            y_train_subj.append(int(y))

        X_train_subj = np.stack(X_train_subj, axis=0).astype(np.float32)
        y_train_subj = np.asarray(y_train_subj, dtype=int)

        # internal train / validation split for early stopping
        rng = np.random.default_rng(SEED + fold_idx)
        idx = np.arange(len(y_train_subj))
        rng.shuffle(idx)
        split = max(1, int((1.0 - VAL_FRACTION) * len(idx)))
        tr_idx, va_idx = idx[:split], idx[split:]
        X_va, y_va = (X_train_subj[va_idx], y_train_subj[va_idx]) if len(va_idx) > 0 else (None, None)

        log_path = os.path.join(run_dir, f"training_log_fold{fold_idx:03d}.csv")
        probe = train_probe(X_train_subj[tr_idx], y_train_subj[tr_idx], X_va, y_va, n_classes, log_path)

        _, X_test, _ = load_window_pkl(test_pkl)
        check_shape(test_sid, X_test, n_ch, win_samp)
        X_test = subsample(X_test, MAX_TEST_WINDOWS_PER_SUBJ, SEED + 1000 + fold_idx)
        w_emb_test = extract_window_embeddings(reve, pos, X_test, batch_size=BATCH_SIZE, device=DEVICE)
        s_emb_test = pool_subject(w_emb_test, method=POOLING, trim_ratio=TRIM_RATIO).reshape(1, -1).astype(np.float32)

        probe.eval()
        with torch.no_grad():
            logits = probe(torch.from_numpy(s_emb_test).to(DEVICE, dtype=torch.float32))
            prob = torch.softmax(logits, dim=1).cpu().numpy()[0]
        pred = int(np.argmax(prob))
        dt = time.time() - t0

        prob_str = ", ".join(f"{id_to_label[i]}={prob[i]:.4f}" for i in range(len(prob)))
        print(f"[{tag}]   y_pred={id_to_label[pred]} prob=[{prob_str}] runtime={dt:.1f}s", flush=True)

        y_true_all.append(int(y_test))
        y_pred_all.append(pred)
        row = {
            "fold_idx": fold_idx,
            "test_subject": test_sid,
            "y_true": int(y_test),
            "y_pred": pred,
            "y_true_label": id_to_label[int(y_test)],
            "y_pred_label": id_to_label[pred],
            "runtime_sec": float(dt),
            "n_train_subjects": len(train_items),
            "n_test_windows": int(X_test.shape[0]),
        }
        for i in range(len(prob)):
            row[f"prob_{id_to_label[i]}"] = float(prob[i])
        fold_rows.append(row)

    y_true_all = np.asarray(y_true_all, dtype=int)
    y_pred_all = np.asarray(y_pred_all, dtype=int)
    metrics = compute_metrics(y_true_all, y_pred_all, n_classes)
    metrics_std = bootstrap_std(y_true_all, y_pred_all, n_classes, SEED)
    formatted = format_metrics(metrics, metrics_std)

    meta = RunMeta(
        run_id=run_id,
        created_at=datetime.now().isoformat(timespec="seconds"),
        phase="phase1_baseline",
        probe_type="torch_linear",
        target_labels=TARGET_LABELS,
        class_order_used=[id_to_label[i] for i in range(n_classes)],
        seed=SEED,
        device=DEVICE,
        reve_model_name=REVE_MODEL_NAME,
        reve_pos_name=REVE_POS_NAME,
        batch_size=BATCH_SIZE,
        max_train_windows_per_subj=MAX_TRAIN_WINDOWS_PER_SUBJ,
        max_test_windows_per_subj=MAX_TEST_WINDOWS_PER_SUBJ,
        pooling=POOLING,
        trim_ratio=TRIM_RATIO,
        epochs=EPOCHS,
        lr=LR,
        weight_decay=WEIGHT_DECAY,
        patience=PATIENCE,
        n_subjects=len(subj_items),
        n_channels=n_ch,
        win_samp=win_samp,
    )
    save_run(
        run_dir, fold_rows, y_true_all, y_pred_all, n_classes, id_to_label,
        {"meta": asdict(meta), "global_metrics": metrics,
         "global_metrics_std": metrics_std, "global_metrics_formatted": formatted},
    )

    print("=" * 78)
    print(f"[{tag}] PHASE-1 BASELINE DONE -> {run_dir}")
    for k, v in formatted.items():
        print(f"  {k}: {v}")
    print("=" * 78, flush=True)


if __name__ == "__main__":
    main()
