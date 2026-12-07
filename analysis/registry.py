"""Where every model writes its run outputs (shared by the analysis scripts)."""

import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from reve_pipeline.common.paths import RESULTS_ROOT

TAG = "A-C"


def _latest(parent: Path, pattern: str) -> Optional[Path]:
    runs = sorted(p for p in Path(parent).glob(pattern) if p.is_dir())
    return runs[-1] if runs else None


def model_runs() -> List[Tuple[str, Optional[Path]]]:
    """(display name, run directory or None) for every model, latest run where applicable."""
    return [
        ("REVE baseline", _latest(Path(RESULTS_ROOT) / TAG, "phase1_baseline_*")),
        ("REVE + C2C", _latest(Path(RESULTS_ROOT) / TAG, "phase2_c2c_*")),
        ("LEAD", Path(RESULTS_ROOT) / TAG / "benchmark_LEAD"),
        ("LaBraM", Path(RESULTS_ROOT) / TAG / "benchmark_LaBraM"),
        ("BIOT", Path(RESULTS_ROOT) / TAG / "benchmark_BIOT"),
    ]


def baseline_and_proposed() -> Tuple[Path, Path]:
    base = _latest(Path(RESULTS_ROOT) / TAG, "phase1_baseline_*")
    prop = _latest(Path(RESULTS_ROOT) / TAG, "phase2_c2c_*")
    if base is None or prop is None:
        raise SystemExit("Run both Phase-1 (baseline) and Phase-2 (C2C) first.")
    return base, prop


def load_run_meta(run_dir: Optional[Path]) -> Optional[Dict]:
    if run_dir is None:
        return None
    p = Path(run_dir) / "run_meta.json"
    if not p.exists():
        return None
    with open(p, encoding="utf-8") as f:
        return json.load(f)
