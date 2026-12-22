"""
reid_staging.py
---------------
Stage a ReID weight file under a name that BoxMOT recognizes.

BoxMOT's ReidAutoBackend identifies the backbone by substring-matching the
weight filename against known model names (clip, osnet, …). Our checkpoints
are saved as ``ViT-B-16_<epoch>.pth`` and would not be recognised. The helper
hard-links (or copies) the file under ``weights/reid_staged/<stem>.pth`` where
``<stem>`` contains the string ``clip`` so the CLIP ViT-B/16 backbone is
selected.

The live model loader is ``reid_embedding_cache.load_reid``. It builds a checkpoint with an
entry in ``REID_MODEL_SPECS`` with its own backbone, input size and normalization.
"""

from __future__ import annotations

import os
import shutil
from pathlib import Path

from tracker_params import STAGED_WEIGHTS_DIR


def stage_reid_weights(src: Path, stem: str) -> Path:
    """
    Ensure a weight file exists at ``weights/reid_staged/<stem>.pth`` as a
    hard-link (preferred) or copy of ``src``. Returns the staged path.

    The staged filename must contain ``clip`` so BoxMOT selects the correct
    backbone.
    """
    STAGED_WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
    dst = STAGED_WEIGHTS_DIR / f"{stem}.pth"

    if dst.exists() and dst.stat().st_size == src.stat().st_size:
        return dst

    if dst.exists():
        dst.unlink()

    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)

    return dst
