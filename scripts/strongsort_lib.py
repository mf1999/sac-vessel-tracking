"""
strongsort_lib.py
-----------------
StrongSORT of BoxMOT, with ReID. ``SPACE`` is its search space (docs/trackers.md), and the shared code
is in ``boxmot_lib.py``. Fixed: ``use_cmc`` and
``output_coast_frames = 0`` (the objective of the first study does not count FP, so it cannot price an output row for a
track with no box). ``measurement_confidence_floor`` is off by default (upstream ``()``); when on, one value is repeated
for each measured coordinate. BoxMOT confirms each new StrongSORT track at once when ``GITHUB_ACTIONS`` is set, so
``boxmot_lib.build_tracker`` refuses to run then.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import boxmot_lib as bl  # noqa: E402
from boxmot_lib import C, F, I  # noqa: E402

NAME = "strongsort"
USES_REID = True

FIXED = {"use_cmc": False, "output_coast_frames": 0}

_FUSED = lambda p: p["motion_fusion"] != "off"  # noqa: E731

# ── Search space ─────────────────────────────────────────────────────────────
SPACE = [
    F("min_conf", 0.1, 0.8),
    F("max_cos_dist", 0.1, 0.6),
    F("max_iou_dist", 0.3, 0.95, when=bl.not_centroid),
    I("max_age", 10, 750, log=True),
    I("n_init", 1, 10),
    I("nn_budget", 1, 500, log=True),
    C("motion_fusion", ("off", "gate", "blend")),
    F("mc_lambda", 0.90, 0.999, when=lambda p: p["motion_fusion"] == "blend"),
    C("fuse_iou", (False, True)),
    C("fuse_detection_score", (False, True)),
    F("ema_alpha", 0.5, 0.99),
    C("gating_only_position", (False, True), when=_FUSED),
    I("geometric_recovery_max_age", 1, 25),
    *bl.asso_block(0.005, 0.1, log=False),
    F("motion_fusion_gate_scale", 0.25, 16, log=True, when=_FUSED),
    *bl.kalman_block(bl.KALMAN_TYPES, pos=(0.1, 10), vel=(0.1, 10), meas=(0.1, 10),
                     ipos=(0.1, 10), ivel=(0.1, 10)),
    F("kalman.noise.measurement_confidence_floor", 0.0, 1.0, off=(),
      make=lambda f, p: (f,) * (5 if p["kalman.type"] == "xyscr" else 4)),
]
DEFAULTS = bl.defaults(NAME, SPACE, FIXED, {"kalman.noise.measurement_confidence_floor": ()})


def _valid(p: dict) -> bool:
    return True


def suggest(trial) -> dict | None:
    return bl.sample(SPACE, DEFAULTS, trial, FIXED, _valid)


def enqueue() -> dict:
    return bl.default_trial(SPACE, DEFAULTS, FIXED)

