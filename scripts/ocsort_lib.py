"""
ocsort_lib.py
-------------
OC-SORT of BoxMOT, without ReID. ``SPACE`` is its search space (docs/trackers.md), and the shared code
is in ``boxmot_lib.py``. Fixed: ``use_cmc`` and
``kalman.type = xysr``. ``byte_iou_threshold`` and ``ocr_iou_threshold`` are off by default (upstream ``None``:
``iou_threshold``). The three IoU gates have no effect with ``centroid``.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import boxmot_lib as bl  # noqa: E402
from boxmot_lib import C, F, I  # noqa: E402

NAME = "ocsort"
USES_REID = False

FIXED = {"use_cmc": False, "kalman.type": "xysr"}

# ── Search space ─────────────────────────────────────────────────────────────
SPACE = [
    F("det_thresh", 0.2, 0.8),
    C("use_byte", (False, True)),
    F("min_conf", 0.1, 0.5, when=lambda p: p["use_byte"]),
    *bl.asso_block(0.005, 0.2),
    F("byte_iou_threshold", 0.05, 0.7, off=None, when=lambda p: p["use_byte"] and bl.not_centroid(p)),
    I("max_age", 10, 600, log=True),
    I("min_hits", 1, 10),
    F("iou_threshold", 0.05, 0.7, when=bl.not_centroid),
    F("ocr_iou_threshold", 0.05, 0.7, off=None, when=bl.not_centroid),
    I("delta_t", 1, 15),
    F("inertia", 0.0, 0.6),
    *bl.motion_fusion_block(lam=(0.0, 1.0), gate=(0.5, 20)),
    C("fuse_detection_score", (False, True)),
    C("oru", (False, True)),
    *bl.kalman_block(None, pos=(0.05, 20), vel=(0.05, 20), meas=(0.05, 20),
                     ipos=(0.1, 10), ivel=(0.1, 10)),
]
DEFAULTS = bl.defaults(NAME, SPACE, FIXED)


def _valid(p: dict) -> bool:
    return (not p["use_byte"]) or p["min_conf"] < p["det_thresh"]


def suggest(trial) -> dict | None:
    return bl.sample(SPACE, DEFAULTS, trial, FIXED, _valid)


def enqueue() -> dict:
    return bl.default_trial(SPACE, DEFAULTS, FIXED)

