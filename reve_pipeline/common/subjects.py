import os
from typing import Dict, List, Tuple

import numpy as np

from reve_pipeline.common.cache_io import list_pkls, load_window_pkl
from reve_pipeline.common.labels import load_labels
from reve_pipeline.common.paths import PARTICIPANTS_FILE, WINDOW_DIR, require


def collect_subjects(target_labels: List[str]) -> Tuple[List[Tuple[str, str, int]], Dict[int, str]]:
    """
    Match cached subjects with their labels.

    Returns
    -------
    subj_items  : sorted list of (subject_id, pkl_path, class_id)
    id_to_label : {class_id: label_str}
    """
    participants = require(PARTICIPANTS_FILE, "PARTICIPANTS_FILE (or DS004504_ROOT)")
    label_dict, _label_map, id_to_label = load_labels(str(participants), target_labels=target_labels)

    subj_items: List[Tuple[str, str, int]] = []
    for p in list_pkls(WINDOW_DIR):
        sid = os.path.basename(p).split("_windows.pkl")[0]
        if sid in label_dict:
            subj_items.append((sid, p, int(label_dict[sid])))
    subj_items.sort(key=lambda x: x[0])

    if not subj_items:
        raise ValueError(
            f"No cached subjects match {target_labels}. Check REVE_WINDOW_DIR and the participants file."
        )
    return subj_items, id_to_label


def cache_layout(subj_items: List[Tuple[str, str, int]]) -> Tuple[List[str], int, int]:
    """Channel names, number of channels and window length from the first cached subject."""
    _, X0, meta0 = load_window_pkl(subj_items[0][1])
    ch_names = meta0.get("ch_names")
    if not ch_names:
        raise ValueError("Cache meta['ch_names'] missing. Rebuild the cache with build_window_cache.py.")
    return list(ch_names), int(X0.shape[1]), int(X0.shape[2])


def check_shape(sid: str, X: np.ndarray, n_ch: int, win_samp: int) -> None:
    if X.shape[1] != n_ch or X.shape[2] != win_samp:
        raise ValueError(f"Shape mismatch for {sid}: {X.shape}, expected (*, {n_ch}, {win_samp})")
