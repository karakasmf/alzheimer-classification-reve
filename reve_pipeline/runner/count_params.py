#!/usr/bin/env python3
"""
Count frozen (REVE) and trainable (C2C + head) parameters of the Phase-2 model.

Usage (from the repository root):
    python -m reve_pipeline.runner.count_params
"""

import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from reve_pipeline.common.reve_embed import load_reve
from reve_pipeline.runner.phase2_c2c_end2end_loso import (
    C2C_D, C2C_DROPOUT, REVE_MODEL_NAME, REVE_POS_NAME, End2EndPhase2Model,
)

# Configuration of the A-vs-C experiment: 19 channels, 2 classes and the flattened REVE-base
# embedding size for 2 s windows at 200 Hz (reported as emb_dim in the Phase-2 run_meta.json).
N_CHANNELS = 19
N_CLASSES = 2
EMB_DIM = 19456


def count_parameters():
    reve, _ = load_reve(REVE_MODEL_NAME, REVE_POS_NAME, "cpu")
    frozen = sum(p.numel() for p in reve.parameters())

    model = End2EndPhase2Model(N_CHANNELS, N_CLASSES, C2C_D, C2C_DROPOUT, EMB_DIM)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)

    print("-" * 50)
    print(f"REVE-base (frozen) parameters : {frozen:,}")
    print(f"C2C + head (trainable)        : {trainable:,}")
    print(f"Total                         : {frozen + trainable:,}")
    print("-" * 50)
    for name, param in model.named_parameters():
        if param.requires_grad:
            print(f"  {name}: {param.numel():,}")


if __name__ == "__main__":
    count_parameters()
