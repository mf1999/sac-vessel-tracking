"""
dataset_splits.py
------------------
Shared reader for the train/val/test manifest,
results/dataset_splits/difficulty_split_v12.csv: the 89 sequences of MOTdataset/,
47 / 19 / 23 sequences in train / val / test. The parameter searches name
difficulty_split_v11.csv (``boxmot_lib.py``, ``tune_unlocked.py``): its train and val
roles are the same. Every sequence that shares a vessel with the training or
validation part of the ReID dataset is a train sequence.

MOTdataset/ is one physical directory holding two logical sub-datasets
distinguished by sequence-name prefix (prefixes never collide):
  "MOTdataset"         -- vid* sequences.
  "MOTdataset_overlap" -- ovl* sequences.
The manifest has a ``role`` column (train / val / test); val and test both have
``split == "held_out"``, so load_held_out() returns val + test and load_roles()
tells them apart.

Used by the tracker runners, the tuners and the analysis scripts.
"""

from __future__ import annotations

import csv
from pathlib import Path

ROOT           = Path(__file__).resolve().parent.parent
SPLIT_MANIFEST = ROOT / "results" / "dataset_splits" / "difficulty_split_v12.csv"

PREFIX_FOR_LABEL = {"MOTdataset": "vid", "MOTdataset_overlap": "ovl"}


def dataset_label(seq_name: str) -> str:
    """Classify a merged-root sequence name into its logical dataset."""
    return "MOTdataset_overlap" if seq_name.startswith("ovl") else "MOTdataset"


def load_held_out(dataset_name: str | None = None) -> set[str]:
    """
    Return held-out sequence names. If ``dataset_name`` is given ("MOTdataset"
    or "MOTdataset_overlap"), scope to that logical dataset's rows; if
    omitted, return the held-out set across the whole manifest (safe to use
    directly against the single MOTdataset/ root, since vid*/ovl* names never
    collide).

    Raises FileNotFoundError if the manifest is missing. An empty set would
    read as "nothing is held out": every caller either filters the held-out
    set out of a run or tags rows with it, so a missing manifest would put
    held-out sequences into a tuning study without an error. The manifest is
    committed to the repo, so its absence means a broken checkout.
    """
    if not SPLIT_MANIFEST.exists():
        raise FileNotFoundError(
            f"{SPLIT_MANIFEST} not found — the train/held-out manifest is "
            f"committed to the repo, so this checkout is incomplete. "
            f"Restore it with: git checkout -- {SPLIT_MANIFEST.relative_to(ROOT)}"
        )
    with SPLIT_MANIFEST.open(newline="") as f:
        return {
            row["seq_name"] for row in csv.DictReader(f)
            if row["split"] == "held_out"
            and (dataset_name is None or row["dataset"] == dataset_name)
        }


def load_roles(manifest: Path = SPLIT_MANIFEST) -> dict[str, str]:
    """
    Return {seq_name: role} from a manifest with a ``role`` column (``train``, ``val`` or ``test``; val and test both have
    ``split == "held_out"``, so load_held_out() returns val + test).

    Raises FileNotFoundError if the manifest is missing, as load_held_out()
    does. Raises ValueError if the manifest has no ``role`` column (an older manifest),
    because a missing role must not read as "every sequence is train".
    """
    manifest = Path(manifest)
    if not manifest.exists():
        raise FileNotFoundError(
            f"{manifest} not found — the split manifest is committed to the "
            f"repo, so this checkout is incomplete. Restore it with: "
            f"git checkout -- {manifest}"
        )
    with manifest.open(newline="") as f:
        reader = csv.DictReader(f)
        if "role" not in (reader.fieldnames or []):
            raise ValueError(f"{manifest} has no 'role' column (role manifests only)")
        return {row["seq_name"]: row["role"] for row in reader}
