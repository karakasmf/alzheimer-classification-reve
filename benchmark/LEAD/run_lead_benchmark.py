#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
LEAD (LEADv2 P-Base) linear-probing benchmark (frozen LEAD + LOSO SVM).

The pre-trained checkpoint is a LEADv2 model trained with the ``pretrain_lead`` objective
(12 layers, d_model=128, d_ff=256, patch length 50). The window representation is the
average of the per-channel CLS tokens returned by ``pretrain_lead`` (the representation
LEAD uses for linear probing). LEAD encodes every channel with the 3-D coordinates of its
electrode, so the channel names are taken from the window cache in the stored order.

Usage (from the repository root):
    python benchmark/LEAD/run_lead_benchmark.py
"""

import random
import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import numpy as np
import torch

from benchmark.common.benchmark_utils import (
    add_to_sys_path, check_file, evaluate_and_save, extract_subject_embeddings, load_subjects,
)
from reve_pipeline.common.cache_io import load_window_pkl
from reve_pipeline.common.paths import LEAD_CKPT, LEAD_REPO_DIR, RESULTS_ROOT

add_to_sys_path(LEAD_REPO_DIR, "LEAD")
from models.LEADv2 import Model as LEADv2Model  # noqa: E402  (from the LEAD repository)

# =========================
# CONFIG
# =========================
TARGET_LABELS = ["A", "C"]
SEED = 42
SAMPLING_RATE = 200       # Hz, must be one of LEAD's sampling-rate embeddings (200/100/50)
BATCH_SIZE = 128
RESULTS_DIR = Path(RESULTS_ROOT) / "-".join(TARGET_LABELS) / "benchmark_LEAD"

# LEADv2 P-Base architecture (must match the checkpoint)
LEAD_ARCH = dict(
    task_name="pretrain_lead",
    output_attention=False,
    patch_len=50,
    stride=50,
    d_model=128,
    n_heads=8,
    e_layers=12,
    d_ff=256,
    dropout=0.1,
    activation="gelu",
    montage_name="standard_1005",
    augmentations="none",
)


class _Config:
    def __init__(self, **kw):
        self.__dict__.update(kw)


def load_frozen_lead(ckpt_path: Path, ch_names, seq_len: int, device: str):
    cfg = _Config(**LEAD_ARCH, seq_len=seq_len, enc_in=len(ch_names), channel_names=",".join(ch_names))
    model = LEADv2Model(cfg).to(device)

    print(f"Loading LEAD checkpoint: {ckpt_path}")
    ckpt = torch.load(str(ckpt_path), map_location=device, weights_only=False)
    state_dict = ckpt.get("model", ckpt) if isinstance(ckpt, dict) else ckpt
    cleaned = {
        k.replace("module.module.", "").replace("module.", ""): v
        for k, v in state_dict.items()
        if k != "n_averaged"  # bookkeeping entry of the averaged (EMA) checkpoint
    }

    missing, unexpected = model.load_state_dict(cleaned, strict=False)
    if missing or unexpected:
        raise RuntimeError(
            f"LEAD checkpoint does not match the model. missing={missing[:10]} unexpected={unexpected[:10]}"
        )
    print(f"  loaded {len(cleaned)} tensors (exact match)")

    model.eval()
    for p in model.parameters():
        p.requires_grad = False
    return model


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"LEAD linear probing | device: {device}")
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)

    subjects, id_to_label, ch_names = load_subjects(TARGET_LABELS)
    _, X0, meta0 = load_window_pkl(subjects[0]["pkl"])
    cache_sfreq = int(round(float(meta0.get("target_sfreq", meta0.get("sfreq", SAMPLING_RATE)))))
    if cache_sfreq != SAMPLING_RATE:
        raise ValueError(f"Cache sampling rate {cache_sfreq} Hz != SAMPLING_RATE {SAMPLING_RATE} Hz")
    seq_len = int(X0.shape[2])
    print(f"{len(subjects)} subjects | channels (cache order): {ch_names} | seq_len={seq_len}")

    model = load_frozen_lead(check_file(LEAD_CKPT, "LEAD checkpoint"), ch_names, seq_len, device)

    @torch.no_grad()
    def embed(X_win: np.ndarray) -> np.ndarray:
        embs = []
        for s in range(0, X_win.shape[0], BATCH_SIZE):
            x = torch.from_numpy(X_win[s:s + BATCH_SIZE].astype(np.float32)).to(device)
            x = x.transpose(1, 2)                       # (B, T, C) as expected by LEAD
            reprs_h, _ = model.pretrain_lead(x, None, [SAMPLING_RATE] * x.shape[0])  # (B, d_model)
            embs.append(reprs_h.cpu().numpy())
        return np.concatenate(embs, axis=0).mean(axis=0)

    X, y = extract_subject_embeddings(subjects, embed)
    evaluate_and_save(
        "LEAD", RESULTS_DIR, X, y, subjects, id_to_label, SEED,
        {"checkpoint": Path(LEAD_CKPT).name, "architecture": LEAD_ARCH,
         "target_labels": TARGET_LABELS, "channels": ch_names},
    )


if __name__ == "__main__":
    main()
