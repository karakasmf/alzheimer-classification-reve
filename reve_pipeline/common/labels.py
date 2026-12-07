import csv
from pathlib import Path
from typing import Dict, List, Optional, Tuple


def _read_label_file(path: str) -> Dict[str, str]:
    """Read subject -> group label.

    Two formats are accepted:
      * ds004504 ``participants.tsv`` (tab-separated, columns ``participant_id`` and ``Group``)
      * a plain text file with two whitespace-separated columns: ``<subject_id> <label>``
    """
    path = Path(path)
    mapping: Dict[str, str] = {}

    with open(path, "r", encoding="utf-8") as f:
        first = f.readline()
        f.seek(0)
        header = [h.strip() for h in first.rstrip("\n").split("\t")]

        if "participant_id" in header and "Group" in header:
            reader = csv.DictReader(f, delimiter="\t")
            for row in reader:
                sid = (row.get("participant_id") or "").strip()
                lab = (row.get("Group") or "").strip()
                if sid and lab:
                    mapping[sid] = lab
            return mapping

        for line in f:
            parts = line.split()
            if len(parts) < 2:
                continue
            mapping[parts[0]] = parts[1]
    return mapping


def load_labels(
    participants_file: str, target_labels: Optional[List[str]] = None
) -> Tuple[Dict[str, int], Dict[str, int], Dict[int, str]]:
    """
    Returns:
      label_dict:  {subject_id: class_id}
      label_map:   {label_str: class_id}
      id_to_label: {class_id: label_str}

    If target_labels is given, class ids follow that order (restricted to labels present).
    """
    mapping_raw = _read_label_file(participants_file)

    if target_labels is not None:
        target_labels = list(target_labels)
        mapping_raw = {sid: lab for sid, lab in mapping_raw.items() if lab in target_labels}

    if not mapping_raw:
        raise ValueError(
            "No subjects remain after filtering TARGET_LABELS. Check the participants file and TARGET_LABELS."
        )

    present = set(mapping_raw.values())
    if target_labels is not None:
        uniq = [lab for lab in target_labels if lab in present]
    else:
        uniq = sorted(present)

    if len(uniq) < 2:
        raise ValueError(f"Need at least 2 classes. Remaining unique labels: {uniq}")

    label_map = {lab: i for i, lab in enumerate(uniq)}
    id_to_label = {i: lab for lab, i in label_map.items()}
    label_dict = {sid: label_map[lab] for sid, lab in mapping_raw.items()}
    return label_dict, label_map, id_to_label
