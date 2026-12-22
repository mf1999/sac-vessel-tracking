"""
botsort_lib.py
--------------
BoT-SORT of BoxMOT, with ReID. ``SPACE`` is its search space (docs/trackers.md), and the shared code
is in ``boxmot_lib.py``. Fixed: ``use_cmc`` and ``use_embeddings``.
BoT-SORT does not read ``det_thresh``, ``max_age``, ``min_hits`` and ``iou_threshold``, so they are not in the space.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import boxmot_lib as bl  # noqa: E402
from boxmot_lib import C, F, I  # noqa: E402

NAME = "botsort"
USES_REID = True

FIXED = {"use_cmc": False, "use_embeddings": True}

# ── Search space ─────────────────────────────────────────────────────────────
SPACE = [
    F("track_high_thresh", 0.3, 0.8),
    F("track_low_thresh", 0.05, 0.3),
    F("new_track_thresh", 0.1, 0.95),
    I("max_lost_frames", 10, 750, log=True),
    F("match_thresh", 0.1, 0.95),
    F("second_match_thresh", 0.1, 0.9),
    F("unconfirmed_match_thresh", 0.1, 0.9),
    C("fuse_first_associate", (False, True)),
    C("fuse_unconfirmed_associate", (False, True)),
    C("fuse_second_associate", (False, True)),
    F("proximity_thresh", 0.25, 0.95),
    F("appearance_thresh", 0.1, 0.8),
    F("alpha_fixed_emb", 0.5, 0.99),
    F("unconfirmed_emb_scale", 1.0, 4.0, log=True),
    C("fuse_iou", (False, True)),
    *bl.motion_fusion_block(lam=(0.5, 1.0), gate=(0.25, 4.0)),
    F("duplicate_distance_thresh", 0.0, 0.3),
    *bl.asso_block(0.005, 0.1),
    *bl.kalman_block(bl.KALMAN_TYPES, pos=(0.1, 10), vel=(0.1, 10), meas=(0.1, 10),
                     ipos=(0.1, 10), ivel=(0.1, 10)),
]
DEFAULTS = bl.defaults(NAME, SPACE, FIXED)


def _valid(p: dict) -> bool:
    return p["track_low_thresh"] < p["track_high_thresh"]


def suggest(trial) -> dict | None:
    return bl.sample(SPACE, DEFAULTS, trial, FIXED, _valid)


def enqueue() -> dict:
    return bl.default_trial(SPACE, DEFAULTS, FIXED)

