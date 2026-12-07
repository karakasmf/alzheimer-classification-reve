#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
LaBraM-Base linear-probing benchmark (frozen LaBraM + LOSO SVM).

Each 2 s window (200 Hz) is split into 1 s patches. LaBraM's spatial position embedding is
indexed by electrode name; the indices are built from the channel order stored in the
window cache, so every channel receives the embedding of its own electrode.

Usage (from the repository root):
    python benchmark/LaBraM/run_labram_benchmark.py
"""

import random
import sys
from functools import partial
from pathlib import Path
from typing import List

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import numpy as np
import torch
import torch.nn as nn

from benchmark.common.benchmark_utils import (
    add_to_sys_path, check_file, evaluate_and_save, extract_subject_embeddings, load_subjects,
)
from reve_pipeline.common.paths import LABRAM_CKPT, LABRAM_REPO_DIR, RESULTS_ROOT

add_to_sys_path(LABRAM_REPO_DIR, "LaBraM")
from modeling_finetune import NeuralTransformer  # noqa: E402  (from the LaBraM repository)

# Electrode list of LaBraM (``standard_1020`` in LaBraM's utils.py, commit c431221). Copied here
# because importing LaBraM's utils.py pulls in training-only dependencies (h5py, tensorboardX, pyhealth).
standard_1020 = [
    'FP1', 'FPZ', 'FP2',
    'AF9', 'AF7', 'AF5', 'AF3', 'AF1', 'AFZ', 'AF2', 'AF4', 'AF6', 'AF8', 'AF10',
    'F9', 'F7', 'F5', 'F3', 'F1', 'FZ', 'F2', 'F4', 'F6', 'F8', 'F10',
    'FT9', 'FT7', 'FC5', 'FC3', 'FC1', 'FCZ', 'FC2', 'FC4', 'FC6', 'FT8', 'FT10',
    'T9', 'T7', 'C5', 'C3', 'C1', 'CZ', 'C2', 'C4', 'C6', 'T8', 'T10',
    'TP9', 'TP7', 'CP5', 'CP3', 'CP1', 'CPZ', 'CP2', 'CP4', 'CP6', 'TP8', 'TP10',
    'P9', 'P7', 'P5', 'P3', 'P1', 'PZ', 'P2', 'P4', 'P6', 'P8', 'P10',
    'PO9', 'PO7', 'PO5', 'PO3', 'PO1', 'POZ', 'PO2', 'PO4', 'PO6', 'PO8', 'PO10',
    'O1', 'OZ', 'O2', 'O9', 'CB1', 'CB2',
    'IZ', 'O10', 'T3', 'T5', 'T4', 'T6', 'M1', 'M2', 'A1', 'A2',
    'CFC1', 'CFC2', 'CFC3', 'CFC4', 'CFC5', 'CFC6', 'CFC7', 'CFC8',
    'CCP1', 'CCP2', 'CCP3', 'CCP4', 'CCP5', 'CCP6', 'CCP7', 'CCP8',
    'T1', 'T2', 'FTT9h', 'TTP7h', 'TPP9h', 'FTT10h', 'TPP8h', 'TPP10h',
    'FP1-F7', 'F7-T7', 'T7-P7', 'P7-O1', 'FP2-F8', 'F8-T8', 'T8-P8', 'P8-O2',
    'FP1-F3', 'F3-C3', 'C3-P3', 'P3-O1', 'FP2-F4', 'F4-C4', 'C4-P4', 'P4-O2',
]

# =========================
# CONFIG
# =========================
TARGET_LABELS = ["A", "C"]
SEED = 42
PATCH_SIZE = 200          # samples per patch (1 s at 200 Hz)
BATCH_SIZE = 64
RESULTS_DIR = Path(RESULTS_ROOT) / "-".join(TARGET_LABELS) / "benchmark_LaBraM"


def build_input_chans(ch_names: List[str]) -> List[int]:
    """Map cache channel names (in cache order) to LaBraM position-embedding indices (0 = CLS)."""
    input_chans = [0]
    missing = []
    for ch in ch_names:
        name = ch.strip().upper()
        if name in standard_1020:
            input_chans.append(standard_1020.index(name) + 1)
        else:
            missing.append(ch)
    if missing:
        raise ValueError(f"Channels not in LaBraM's standard_1020 list: {missing}")
    return input_chans


def load_frozen_labram(ckpt_path: Path, device: str):
    model = NeuralTransformer(
        EEG_size=PATCH_SIZE, patch_size=PATCH_SIZE,
        in_chans=1, out_chans=8, num_classes=0,
        embed_dim=200, depth=12, num_heads=10, mlp_ratio=4.0,
        qk_norm=partial(nn.LayerNorm, eps=1e-6),
        norm_layer=partial(nn.LayerNorm, eps=1e-6),
        use_abs_pos_emb=True, use_rel_pos_bias=False,
        use_mean_pooling=True, init_values=0,
    ).to(device)

    print(f"Loading LaBraM-Base checkpoint: {ckpt_path}")
    ckpt = torch.load(str(ckpt_path), map_location=device, weights_only=False)
    state_dict = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt

    cleaned = {}
    for k, v in state_dict.items():
        new_k = k.replace("module.module.", "").replace("module.", "")
        if new_k.startswith("teacher."):
            continue
        if new_k.startswith("student."):
            new_k = new_k[len("student."):]
        if new_k == "logit_scale":
            continue
        cleaned[new_k] = v

    missing, unexpected = model.load_state_dict(cleaned, strict=False)
    # The pre-training checkpoint has no classification head and no final pooling norm:
    # ``head`` is an Identity (num_classes=0) and ``fc_norm`` keeps the default LayerNorm
    # initialisation (weight=1, bias=0), as in LaBraM's own fine-tuning. Every other encoder
    # weight must come from the checkpoint.
    missing_encoder = [k for k in missing if not k.startswith(("head.", "fc_norm."))]
    if missing_encoder:
        raise RuntimeError(f"LaBraM encoder weights missing from checkpoint: {missing_encoder[:10]}")
    print(f"  not in checkpoint (default init): {missing}")
    print(f"  checkpoint entries not used: {len(unexpected)} (e.g. {unexpected[:3]})")

    model.eval()
    for p in model.parameters():
        p.requires_grad = False
    return model


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"LaBraM linear probing | device: {device}")
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)

    subjects, id_to_label, ch_names = load_subjects(TARGET_LABELS)
    input_chans = build_input_chans(ch_names)
    print(f"{len(subjects)} subjects | channels (cache order): {ch_names}")
    print(f"input_chans: {input_chans}")

    model = load_frozen_labram(check_file(LABRAM_CKPT, "LaBraM checkpoint"), device)

    @torch.no_grad()
    def embed(X_win: np.ndarray) -> np.ndarray:
        n_win, n_ch, n_samp = X_win.shape
        if n_samp % PATCH_SIZE != 0:
            raise ValueError(f"Window length {n_samp} is not a multiple of PATCH_SIZE={PATCH_SIZE}")
        n_patches = n_samp // PATCH_SIZE
        embs = []
        for s in range(0, n_win, BATCH_SIZE):
            batch = X_win[s:s + BATCH_SIZE].astype(np.float32)
            x = torch.from_numpy(batch.reshape(batch.shape[0], n_ch, n_patches, PATCH_SIZE)).to(device)
            embs.append(model.forward_features(x, input_chans=input_chans).cpu().numpy())
        return np.concatenate(embs, axis=0).mean(axis=0)

    X, y = extract_subject_embeddings(subjects, embed)
    evaluate_and_save(
        "LaBraM-Base", RESULTS_DIR, X, y, subjects, id_to_label, SEED,
        {"patch_size": PATCH_SIZE, "target_labels": TARGET_LABELS,
         "channels": ch_names, "input_chans": input_chans},
    )


if __name__ == "__main__":
    main()
