#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Phase 2 - Proposed: trainable C2C attention -> frozen REVE -> subject mean pooling
-> LayerNorm -> linear head, trained end-to-end in every LOSO fold.

The REVE parameters are frozen (requires_grad=False) but gradients flow through the
encoder to the C2C module. Training is subject-batched: every step draws SUBJECT_BATCH
training subjects and WINDOWS_PER_SUBJECT_STEP windows per subject; the loss is computed
on the pooled subject embeddings (class-balanced cross-entropy). 10% of the training
subjects are held out for early stopping on validation loss.

Usage (from the repository root):
    python -m reve_pipeline.runner.phase2_c2c_end2end_loso
"""

import csv
import os
import random
import sys
import time
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import numpy as np
import torch
import torch.nn as nn

from reve_pipeline.common.c2c_attention import C2CAttention
from reve_pipeline.common.cache_io import load_window_pkl, subsample
from reve_pipeline.common.metrics import bootstrap_std, compute_metrics
from reve_pipeline.common.paths import RESULTS_ROOT, WINDOW_DIR
from reve_pipeline.common.reve_embed import load_reve, make_pos
from reve_pipeline.common.run_io import format_metrics, save_run
from reve_pipeline.common.subjects import cache_layout, check_shape, collect_subjects

# =========================================================
# CONFIG
# =========================================================
TARGET_LABELS = ["A", "C"]
SEED = 42

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

REVE_MODEL_NAME = "brain-bzh/reve-base"
REVE_POS_NAME = "brain-bzh/reve-positions"

# Cache sampling
MAX_TRAIN_WINDOWS_PER_SUBJ = 300     # windows kept per training subject
MAX_TEST_WINDOWS_PER_SUBJ = None     # None = all windows of the test subject
TEST_BATCH_SIZE = 256                # inference chunk size (memory only, does not change results)

# End-to-end training
EPOCHS = 30
LR = 1e-3
WEIGHT_DECAY = 1e-4
PATIENCE = 6
VAL_FRACTION = 0.1

# Subject-batched training
SUBJECT_BATCH = 6                    # subjects per step
WINDOWS_PER_SUBJECT_STEP = 32        # windows sampled per subject per step
STEPS_PER_EPOCH = None               # None = one pass over all training subjects

# C2C
C2C_D = 64
C2C_DROPOUT = 0.1

PRINT_EVERY = 5


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _expand_pos(pos: torch.Tensor, batch_size: int) -> torch.Tensor:
    if pos.dim() == 2:
        pos = pos.unsqueeze(0)
    if pos.size(0) != batch_size:
        pos = pos[:1].expand(batch_size, -1, -1)
    return pos


class End2EndPhase2Model(nn.Module):
    """Trainable parts: C2C + LayerNorm + linear head. REVE is passed in frozen."""

    def __init__(self, n_channels: int, n_classes: int, c2c_d: int, c2c_dropout: float, emb_dim: int):
        super().__init__()
        self.c2c = C2CAttention(n_channels=n_channels, d=c2c_d, dropout=c2c_dropout)
        self.norm = nn.LayerNorm(emb_dim)
        self.fc = nn.Linear(emb_dim, n_classes)

    def embed_windows(self, reve, pos: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        """x: (N, C, T) -> window embeddings (N, D)."""
        x = self.c2c(x)
        feats = reve(x, _expand_pos(pos, x.shape[0]))
        return feats.reshape(feats.shape[0], -1)

    def head(self, subj_emb: torch.Tensor) -> torch.Tensor:
        return self.fc(self.norm(subj_emb))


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
    max_train_windows_per_subj: Optional[int]
    max_test_windows_per_subj: Optional[int]
    epochs: int
    lr: float
    weight_decay: float
    patience: int
    subject_batch: int
    windows_per_subject_step: int
    c2c_d: int
    c2c_dropout: float
    n_subjects: int
    n_channels: int
    win_samp: int
    emb_dim: int


def _prepare_subject_cache(subj_items, seed: int, max_train_windows: Optional[int], n_ch: int, win_samp: int):
    """sid -> (n_win, C, T) float32, sub-sampled once to max_train_windows."""
    cache = {}
    for sid, pkl, _y in subj_items:
        _sid, X, _meta = load_window_pkl(pkl)
        check_shape(sid, X, n_ch, win_samp)
        cache[sid] = subsample(X, max_train_windows, seed=seed).astype(np.float32, copy=False)
    return cache


def _iter_subject_batches(subjects: List[Tuple[str, int]], subject_batch: int, rng: np.random.Generator):
    idx = np.arange(len(subjects))
    rng.shuffle(idx)
    for i in range(0, len(idx), subject_batch):
        yield [subjects[j] for j in idx[i:i + subject_batch]]


def train_one_fold(
    fold_idx: int,
    tag: str,
    reve,
    pos: torch.Tensor,
    model: End2EndPhase2Model,
    train_subjects: List[Tuple[str, int]],
    train_cache: Dict[str, np.ndarray],
    n_classes: int,
    train_log_path: Optional[str] = None,
):
    """Train C2C + head end-to-end for one LOSO fold (weights updated in place)."""
    ys = np.array([y for (_sid, y) in train_subjects], dtype=int)
    counts = np.bincount(ys, minlength=n_classes).astype(np.float32)
    class_w = torch.tensor(counts.sum() / (n_classes * np.clip(counts, 1, None)), device=DEVICE)
    crit = nn.CrossEntropyLoss(weight=class_w)
    opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)

    # internal validation subjects (deterministic per fold)
    rng_split = np.random.default_rng(SEED + 10000 + fold_idx)
    idx = np.arange(len(train_subjects))
    rng_split.shuffle(idx)
    n_val = max(2, int(VAL_FRACTION * len(train_subjects)))
    val_idx = set(idx[:n_val].tolist())
    val_subjects = [s for i, s in enumerate(train_subjects) if i in val_idx]
    tr_subjects = [s for i, s in enumerate(train_subjects) if i not in val_idx]

    # Training generator: created once per fold so batches and windows change every epoch.
    rng_train = np.random.default_rng(SEED + fold_idx)

    def _run_epoch(subjects: List[Tuple[str, int]], train_mode: bool):
        model.train(train_mode)
        if train_mode:
            rng = rng_train
        else:
            # fixed validation draw -> comparable validation loss across epochs
            rng = np.random.default_rng(SEED + fold_idx + 777)

        batches = list(_iter_subject_batches(subjects, SUBJECT_BATCH, rng))
        if STEPS_PER_EPOCH is not None:
            batches = batches[:STEPS_PER_EPOCH]

        total_loss, total_correct, total_n = 0.0, 0, 0
        with torch.set_grad_enabled(train_mode):
            for batch in batches:
                X_list, y_list = [], []
                for sid, y in batch:
                    Xs = train_cache[sid]
                    nwin = Xs.shape[0]
                    k = min(WINDOWS_PER_SUBJECT_STEP, nwin)
                    win_idx = rng.choice(nwin, size=k, replace=False) if nwin > k else np.arange(nwin)
                    X_list.append(Xs[win_idx])
                    y_list.append(y)

                # pad to a common K and keep a mask for the masked mean
                B = len(X_list)
                max_k = max(x.shape[0] for x in X_list)
                X_bkct = np.zeros((B, max_k) + X_list[0].shape[1:], dtype=np.float32)
                mask = np.zeros((B, max_k), dtype=np.float32)
                for i, Xi in enumerate(X_list):
                    X_bkct[i, :Xi.shape[0]] = Xi
                    mask[i, :Xi.shape[0]] = 1.0

                x = torch.from_numpy(X_bkct).to(DEVICE)
                y = torch.tensor(y_list, device=DEVICE, dtype=torch.long)
                _, K, C, T = x.shape

                emb = model.embed_windows(reve, pos, x.reshape(B * K, C, T)).reshape(B, K, -1)
                m = torch.from_numpy(mask).to(DEVICE).unsqueeze(-1)
                subj_emb = (emb * m).sum(dim=1) / m.sum(dim=1).clamp_min(1.0)
                logits = model.head(subj_emb)
                loss = crit(logits, y)

                if train_mode:
                    opt.zero_grad()
                    loss.backward()
                    opt.step()

                total_correct += int((torch.argmax(logits, dim=1) == y).sum().item())
                total_n += B
                total_loss += float(loss.item()) * B

        return total_loss / max(1, total_n), total_correct / max(1, total_n)

    best_val, best_state, bad = None, None, 0
    for epoch in range(1, EPOCHS + 1):
        tr_loss, tr_acc = _run_epoch(tr_subjects, train_mode=True)
        va_loss, va_acc = _run_epoch(val_subjects, train_mode=False)

        if train_log_path:
            with open(train_log_path, "a", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow([fold_idx, epoch, tr_loss, tr_acc, va_loss, va_acc, LR])

        if epoch % PRINT_EVERY == 0 or epoch == 1:
            print(f"[{tag}] Fold {fold_idx:03d} | epoch {epoch:03d} | tr_loss={tr_loss:.4f} tr_acc={tr_acc:.3f} "
                  f"| va_loss={va_loss:.4f} va_acc={va_acc:.3f}", flush=True)

        if best_val is None or va_loss < best_val:
            best_val = va_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            bad = 0
        else:
            bad += 1
            if bad >= PATIENCE:
                break

    if best_state is not None:
        model.load_state_dict(best_state)


@torch.no_grad()
def infer_subject(reve, pos: torch.Tensor, model: End2EndPhase2Model, X: np.ndarray,
                  max_test_windows: Optional[int]):
    model.eval()
    X = subsample(X.astype(np.float32, copy=False), max_test_windows, seed=SEED + 999)
    embs = [
        model.embed_windows(reve, pos, torch.from_numpy(X[i:i + TEST_BATCH_SIZE]).to(DEVICE))
        for i in range(0, X.shape[0], TEST_BATCH_SIZE)
    ]
    subj_emb = torch.cat(embs, dim=0).mean(dim=0, keepdim=True)
    prob = torch.softmax(model.head(subj_emb), dim=1).cpu().numpy()[0]
    return int(np.argmax(prob)), prob


def main():
    set_seed(SEED)

    tag = "-".join(TARGET_LABELS)
    run_id = datetime.now().strftime("run_%Y%m%d-%H%M%S")
    run_dir = Path(RESULTS_ROOT) / tag / f"phase2_c2c_{run_id}"
    os.makedirs(run_dir, exist_ok=True)

    subj_items, id_to_label = collect_subjects(TARGET_LABELS)
    ch_names, n_ch, win_samp = cache_layout(subj_items)
    n_classes = len(id_to_label)

    print("=" * 78)
    print(f"[{tag}] PHASE-2 C2C END-TO-END | DEVICE: {DEVICE}")
    print(f"[{tag}] WINDOW_DIR: {WINDOW_DIR}")
    print(f"[{tag}] Subjects: {len(subj_items)} | class order: {[id_to_label[i] for i in range(n_classes)]}")
    print(f"[{tag}] subj_batch={SUBJECT_BATCH} win_per_subj_step={WINDOWS_PER_SUBJECT_STEP} epochs={EPOCHS} "
          f"patience={PATIENCE} | C2C d={C2C_D} dropout={C2C_DROPOUT}")
    print("=" * 78, flush=True)

    reve, pos_bank = load_reve(REVE_MODEL_NAME, REVE_POS_NAME, DEVICE)
    pos = make_pos(pos_bank, ch_names, DEVICE)
    reve.eval()

    # embedding size from one forward pass
    _, X0, _ = load_window_pkl(subj_items[0][1])
    with torch.no_grad():
        f_tmp = reve(torch.from_numpy(X0[:2].astype(np.float32)).to(DEVICE), _expand_pos(pos, 2))
        emb_dim = int(f_tmp.reshape(f_tmp.shape[0], -1).shape[1])

    train_log = os.path.join(run_dir, "training_log.csv")
    with open(train_log, "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow(["fold_idx", "epoch", "train_loss", "train_acc", "val_loss", "val_acc", "lr"])

    all_cache = _prepare_subject_cache(subj_items, SEED, MAX_TRAIN_WINDOWS_PER_SUBJ, n_ch, win_samp)

    fold_rows: List[Dict] = []
    y_true_all, y_pred_all = [], []

    for fold_idx, (test_sid, test_pkl, y_test) in enumerate(subj_items, start=1):
        t0 = time.time()
        print(f"[{tag}] Fold {fold_idx:03d}/{len(subj_items)} test={test_sid} y_true={id_to_label[y_test]}", flush=True)

        train_subjects = [(sid, y) for (sid, _p, y) in subj_items if sid != test_sid]
        train_cache = {sid: all_cache[sid] for (sid, _y) in train_subjects}

        model =End2EndPhase2Model(n_ch, n_classes, C2C_D, C2C_DROPOUT, emb_dim).to(DEVICE)

        train_one_fold(fold_idx, tag, reve, pos, model, train_subjects, train_cache, n_classes, train_log)

        _sid, X_test, _m = load_window_pkl(test_pkl)
        check_shape(test_sid, X_test, n_ch, win_samp)
        pred, prob = infer_subject(reve, pos, model, X_test, MAX_TEST_WINDOWS_PER_SUBJ)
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
            "n_train_subjects": len(train_subjects),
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
        phase="phase2_c2c_end2end",
        probe_type="torch_end2end",
        target_labels=TARGET_LABELS,
        class_order_used=[id_to_label[i] for i in range(n_classes)],
        seed=SEED,
        device=DEVICE,
        reve_model_name=REVE_MODEL_NAME,
        reve_pos_name=REVE_POS_NAME,
        max_train_windows_per_subj=MAX_TRAIN_WINDOWS_PER_SUBJ,
        max_test_windows_per_subj=MAX_TEST_WINDOWS_PER_SUBJ,
        epochs=EPOCHS,
        lr=LR,
        weight_decay=WEIGHT_DECAY,
        patience=PATIENCE,
        subject_batch=SUBJECT_BATCH,
        windows_per_subject_step=WINDOWS_PER_SUBJECT_STEP,
        c2c_d=C2C_D,
        c2c_dropout=C2C_DROPOUT,
        n_subjects=len(subj_items),
        n_channels=n_ch,
        win_samp=win_samp,
        emb_dim=emb_dim,
    )
    save_run(
        run_dir, fold_rows, y_true_all, y_pred_all, n_classes, id_to_label,
        {"meta": asdict(meta), "global_metrics": metrics,
         "global_metrics_std": metrics_std, "global_metrics_formatted": formatted},
    )

    print("=" * 78)
    print(f"[{tag}] PHASE-2 DONE -> {run_dir}")
    for k, v in formatted.items():
        print(f"  {k}: {v}")
    print("=" * 78, flush=True)


if __name__ == "__main__":
    main()
