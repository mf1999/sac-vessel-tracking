"""
hybridsort_lib.py
-----------------
Hybrid-SORT of BoxMOT, with ReID. ``SPACE`` is its search space (docs/trackers.md), and the shared code
is in ``boxmot_lib.py``. Fixed: ``use_cmc``, ``use_embeddings``,
``tcm_first_step = True`` (False skips the whole first association) and ``kalman.type = xyscr``. The two diagonals of the
Kalman noise are off by default (upstream ``()``). When on, they have the form (1, 1, d, d, d) and (1, 1, v, v) with one
sampled value.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import boxmot_lib as bl  # noqa: E402
from boxmot_lib import C, F, I  # noqa: E402

NAME = "hybridsort"
USES_REID = True

FIXED = {"use_cmc": False, "use_embeddings": True, "tcm_first_step": True, "kalman.type": "xyscr"}

_BYTE = lambda p: p["use_byte"]  # noqa: E731

# ── Search space ─────────────────────────────────────────────────────────────
SPACE = [
    F("det_thresh", 0.1, 0.8),
    I("max_age", 20, 750, step=10),
    I("min_hits", 1, 5),
    *bl.asso_block(0.005, 0.1),
    F("iou_threshold", 0.0, 0.6, when=bl.not_centroid),
    I("delta_t", 1, 10),
    F("inertia", 0.0, 0.4),
    C("use_byte", (False, True)),
    F("low_thresh", 0.01, 0.5, when=_BYTE),
    C("tcm_byte_step", (False, True), when=_BYTE),
    F("tcm_byte_step_weight", 0.1, 3.0, log=True, when=lambda p: p["use_byte"] and p["tcm_byte_step"]),
    F("eg_weight_low_score", 0.0, 3.0, when=_BYTE),
    F("track_thresh", 0.1, 0.9),
    F("confidence_floor", 0.0, 0.3),
    I("longterm_bank_length", 10, 600, log=True),
    F("alpha", 0.5, 0.99),
    C("adapfs", (False, True)),
    F("eg_weight_high_score", 0.25, 10, log=True),
    C("with_longterm_reid", (False, True)),
    F("longterm_reid_weight", 0.0, 4.0, when=lambda p: p["with_longterm_reid"]),
    C("with_longterm_reid_correction", (False, True)),
    F("longterm_reid_correction_thresh", 0.02, 0.8, log=True,
      when=lambda p: p["with_longterm_reid_correction"]),
    F("longterm_reid_correction_thresh_low", 0.05, 0.8,
      when=lambda p: p["use_byte"] and p["with_longterm_reid_correction"]),
    *bl.motion_fusion_block(lam=(0.0, 1.0), gate=(0.25, 16)),
    C("fuse_detection_score", (False, True)),
    C("fuse_iou", (False, True)),
    F("tcm_first_step_weight", 0.0, 3.0),
    F("ocr_iou_threshold", 0.0, 0.6, off=None, when=bl.not_centroid),
    C("oru", (False, True)),
    *bl.kalman_block(None, pos=(0.01, 10), vel=(0.01, 100), meas=(0.1, 10),
                     ipos=(0.1, 10), ivel=(0.01, 10)),
    F("kalman.noise.measurement_noise_diagonal", 0.1, 10, log=True, off=(),
      make=lambda d, p: (1.0, 1.0, d, d, d)),
    F("kalman.noise.process_velocity_diagonal", 0.1, 100, log=True, off=(),
      make=lambda v, p: (1.0, 1.0, v, v)),
]
# The two diagonals are empty tuples upstream (not in the YAML defaults).
DEFAULTS = bl.defaults(NAME, SPACE, FIXED, {"kalman.noise.measurement_noise_diagonal": (),
                                             "kalman.noise.process_velocity_diagonal": ()})


def _valid(p: dict) -> bool:
    if p["confidence_floor"] > p["track_thresh"]:
        return False
    return (not p["use_byte"]) or p["low_thresh"] < p["det_thresh"]


def suggest(trial) -> dict | None:
    return bl.sample(SPACE, DEFAULTS, trial, FIXED, _valid)


def enqueue() -> dict:
    return bl.default_trial(SPACE, DEFAULTS, FIXED)

