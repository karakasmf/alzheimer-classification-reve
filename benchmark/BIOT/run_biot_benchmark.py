#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
BIOT linear-probing benchmark (frozen BIOT encoder + LOSO SVM).

Checkpoint: EEG-six-datasets-18-channels.ckpt from the BIOT repository. It was pre-trained
with 18 bipolar channels; the encoder is built for the 19 unipolar channels of ds004504,
all weights are loaded, and ``channel_tokens`` is copied for the first 18 rows while the
19th row keeps its (seeded) random initialisation.

Usage (from the repository root):
    python benchmark/BIOT/run_biot_benchmark.py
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
from reve_pipeline.common.paths import BIOT_CKPT, BIOT_REPO_DIR, RESULTS_ROOT

add_to_sys_path(BIOT_REPO_DIR, "BIOT")
from model.biot import BIOTEncoder  # noqa: E402  (from the BIOT repository)

# =========================
# CONFIG
# =========================
TARGET_LABELS = ["A", "C"]
SEED = 42
RESULTS_DIR = Path(RESULTS_ROOT) / "-".join(TARGET_LABELS) / "benchmark_BIOT"

EMB_SIZE = 256
N_HEADS = 8
DEPTH = 4
N_FFT = 200
HOP_LENGTH = 100
BATCH_SIZE = 64


def load_frozen_biot(ckpt_path: Path, n_channels: int, device: str) -> BIOTEncoder:
    model = BIOTEncoder(
        emb_size=EMB_SIZE, heads=N_HEADS, depth=DEPTH,
        n_channels=n_channels, n_fft=N_FFT, hop_length=HOP_LENGTH,
    ).to(device)

    print(f"Loading BIOT checkpoint: {ckpt_path}")
    state_dict = torch.load(str(ckpt_path), map_location=device, weights_only=False)
    own_state = model.state_dict()

    loaded, skipped = [], []
    for k, v in state_dict.items():
        if k not in own_state:
            skipped.append(k)
        elif v.shape == own_state[k].shape:
            own_state[k] = v
            loaded.append(k)
        elif k == "channel_tokens.weight":
            n_ckpt = v.shape[0]
            own_state[k][:n_ckpt, :] = v
            loaded.append(f"{k} [rows 0..{n_ckpt - 1} of {own_state[k].shape[0]}]")
        elif k == "index":
            skipped.append(f"{k} (rebuilt for {n_channels} channels)")
        else:
            skipped.append(f"{k} shape {tuple(v.shape)} vs {tuple(own_state[k].shape)}")

    unexpected = [s for s in skipped if not s.startswith("index")]
    if unexpected:
        raise RuntimeError(f"BIOT checkpoint does not match the encoder: {unexpected}")

    model.load_state_dict(own_state)
    print(f"  loaded {len(loaded)} tensors; skipped: {skipped}")
    model.eval()
    for p in model.parameters():
        p.requires_grad = False
    return model


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"BIOT linear probing | device: {device}")
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)

    subjects, id_to_label, ch_names = load_subjects(TARGET_LABELS)
    print(f"{len(subjects)} subjects, {len(ch_names)} channels: {ch_names}")

    model = load_frozen_biot(check_file(BIOT_CKPT, "BIOT checkpoint"), len(ch_names), device)

    @torch.no_grad()
    def embed(X_win: np.ndarray) -> np.ndarray:
        embs = [
            model(torch.from_numpy(X_win[s:s + BATCH_SIZE].astype(np.float32)).to(device)).cpu().numpy()
            for s in range(0, X_win.shape[0], BATCH_SIZE)
        ]
        return np.concatenate(embs, axis=0).mean(axis=0)

    X, y = extract_subject_embeddings(subjects, embed)
    evaluate_and_save(
        "BIOT", RESULTS_DIR, X, y, subjects, id_to_label, SEED,
        {"checkpoint": Path(BIOT_CKPT).name, "n_fft": N_FFT, "hop_length": HOP_LENGTH,
         "target_labels": TARGET_LABELS, "channels": ch_names},
    )


if __name__ == "__main__":
    main()
