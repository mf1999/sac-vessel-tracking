"""
bytetrack_lib.py
----------------
ByteTrack of BoxMOT, without ReID. ``SPACE`` is its search space (docs/trackers.md), and the shared code
is in ``boxmot_lib.py``. Fixed: ``use_cmc``.
The match thresholds have two ranges: IoU and hmiou give a cost in [0, 1], and giou, diou and ciou give a cost in [0, 2].
Each range has its own Optuna name, because the range of a name cannot change. ``new_track_thresh`` is sampled as an
offset above ``track_thresh`` (offset 0: the upstream value ``None``).
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import boxmot_lib as bl  # noqa: E402
from boxmot_lib import C, F, I  # noqa: E402,F401

NAME = "bytetrack"
USES_REID = False

FIXED = {"use_cmc": False}

_IOU = lambda p: p["asso_func"] in ("iou", "hmiou")                       # noqa: E731
_GIOU = lambda p: p["asso_func"] in ("giou", "diou", "ciou")              # noqa: E731

# ── Search space ─────────────────────────────────────────────────────────────
SPACE = [
    F("track_thresh", 0.3, 0.8),
    F("min_conf", 0.01, 0.4),
    F("new_track_thresh", 0.0, 0.3, name="new_track_thresh_offset", dsample=0.0,
      make=lambda d, p: None if d == 0 else min(1.0, p["track_thresh"] + d)),
    *bl.asso_block(0.005, 0.2),
    F("match_thresh", 0.5, 0.99, when=_IOU),
    F("match_thresh", 0.4, 1.2, name="match_thresh_giou", when=_GIOU),
    F("second_match_thresh", 0.1, 0.95, when=_IOU),
    F("second_match_thresh", 0.05, 1.0, name="second_match_thresh_giou", when=_GIOU),
    F("unconfirmed_match_thresh", 0.3, 0.95, when=_IOU),
    F("unconfirmed_match_thresh", 0.3, 1.2, name="unconfirmed_match_thresh_giou", when=_GIOU),
    I("max_lost_frames", 10, 750, log=True),
    C("fuse_first_associate", (False, True)),
    C("fuse_second_associate", (False, True)),
    C("fuse_unconfirmed_associate", (False, True)),
    F("duplicate_distance_thresh", 0.0, 0.5),
    *bl.motion_fusion_block(lam=(0.5, 1.0), gate=(0.25, 4.0)),
    *bl.kalman_block(bl.KALMAN_TYPES, pos=(0.05, 20), vel=(0.05, 20), meas=(0.05, 20),
                     ipos=(0.1, 10), ivel=(0.1, 10)),
]
DEFAULTS = bl.defaults(NAME, SPACE, FIXED, {"kalman.type": "xyah"})


def _valid(p: dict) -> bool:
    return p["min_conf"] < p["track_thresh"]


def suggest(trial) -> dict | None:
    return bl.sample(SPACE, DEFAULTS, trial, FIXED, _valid)


def enqueue() -> dict:
    return bl.default_trial(SPACE, DEFAULTS, FIXED)
