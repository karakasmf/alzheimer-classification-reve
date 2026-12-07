"""Central path configuration.

Every location can be overridden with an environment variable, so nothing
machine-specific has to be edited in the code.

    DS004504_ROOT      root of the OpenNeuro ds004504 dataset (required for
                       building the window cache and for the labels)
    PARTICIPANTS_FILE  label file; default: <DS004504_ROOT>/participants.tsv
    REVE_WINDOW_DIR    window cache;  default: <repo>/cache/windows
    REVE_RESULTS_DIR   run outputs;   default: <repo>/results

    BIOT_REPO_DIR      clone of github.com/ycq091044/BIOT
    LABRAM_REPO_DIR    clone of github.com/935963004/LaBraM
    LEAD_REPO_DIR      clone of github.com/DL4mHealth/LEAD
    BIOT_CKPT          default: <BIOT_REPO_DIR>/pretrained-models/EEG-six-datasets-18-channels.ckpt
    LABRAM_CKPT        default: <LABRAM_REPO_DIR>/checkpoints/labram-base.pth
    LEAD_CKPT          default: <repo>/benchmark/LEAD/checkpoints/checkpoint.pth
"""

import os
from pathlib import Path
from typing import Optional

# Repository root (this file lives at reve_pipeline/common/paths.py)
REPO_ROOT = Path(__file__).resolve().parents[2]


def _env_path(name: str, default: Optional[Path]) -> Optional[Path]:
    value = os.environ.get(name, "").strip()
    if value:
        return Path(value).expanduser()
    return default


def require(path: Optional[Path], env_name: str) -> Path:
    """Return *path* or stop with a clear message if it is not configured / missing."""
    if path is None:
        raise SystemExit(f"[config] {env_name} is not set. Set the environment variable {env_name}.")
    if not Path(path).exists():
        raise SystemExit(f"[config] Path does not exist: {path} (from {env_name}).")
    return Path(path)


DS004504_ROOT = _env_path("DS004504_ROOT", None)
DERIVATIVES_ROOT = DS004504_ROOT / "derivatives" if DS004504_ROOT else None
PARTICIPANTS_FILE = _env_path(
    "PARTICIPANTS_FILE",
    DS004504_ROOT / "participants.tsv" if DS004504_ROOT else None,
)

WINDOW_DIR = _env_path("REVE_WINDOW_DIR", REPO_ROOT / "cache" / "windows")
RESULTS_ROOT = _env_path("REVE_RESULTS_DIR", REPO_ROOT / "results")

BENCHMARK_DIR = REPO_ROOT / "benchmark"
BIOT_REPO_DIR = _env_path("BIOT_REPO_DIR", BENCHMARK_DIR / "BIOT" / "repo")
LABRAM_REPO_DIR = _env_path("LABRAM_REPO_DIR", BENCHMARK_DIR / "LaBraM" / "repo")
LEAD_REPO_DIR = _env_path("LEAD_REPO_DIR", BENCHMARK_DIR / "LEAD" / "repo")

BIOT_CKPT = _env_path(
    "BIOT_CKPT", BIOT_REPO_DIR / "pretrained-models" / "EEG-six-datasets-18-channels.ckpt"
)
LABRAM_CKPT = _env_path("LABRAM_CKPT", LABRAM_REPO_DIR / "checkpoints" / "labram-base.pth")
LEAD_CKPT = _env_path("LEAD_CKPT", BENCHMARK_DIR / "LEAD" / "checkpoints" / "checkpoint.pth")
