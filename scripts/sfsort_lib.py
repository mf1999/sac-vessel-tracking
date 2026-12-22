"""
sfsort_lib.py
-------------
SFSORT of BoxMOT, without ReID and without a Kalman filter. ``SPACE`` is its search space (docs/trackers.md), and the shared code
is in ``boxmot_lib.py``.
``match_th_first_max`` is the cap of ``match_th_first``: 1.34 in each sampled trial, and the upstream value 0.67 in
trial 0, the upstream defaults. The margins act only when the two timeouts differ. Invalid: ``low_th >= high_th``,
``new_track_th < high_th``, and with ``dynamic_tuning`` also ``cth < low_th``.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import boxmot_lib as bl  # noqa: E402
from boxmot_lib import C, F, I  # noqa: E402

NAME = "sfsort"
USES_REID = False

FIXED: dict = {}
_CAP_SAMPLED = 1.34

_DYN = lambda p: p["dynamic_tuning"]  # noqa: E731

# ── Search space ─────────────────────────────────────────────────────────────
SPACE = [
    F("high_th", 0.3, 0.9),
    F("low_th", 0.01, 0.5),
    F("new_track_th", 0.5, 0.95),
    F("match_th_first", 0.3, 1.0, when=bl.not_centroid),
    F("match_th_second", 0.1, 0.9, when=bl.not_centroid),
    C("fuse_detection_score", (False, True)),
    *bl.asso_block(0.005, 0.1),
    C("dynamic_tuning", (False, True)),
    F("cth", 0.2, 0.8, when=_DYN),
    F("high_th_m", 0.02, 0.1, when=_DYN),
    F("new_track_th_m", 0.02, 0.08, when=_DYN),
    F("match_th_first_m", 0.02, 0.08, when=lambda p: p["dynamic_tuning"] and bl.not_centroid(p)),
    I("central_timeout", 0, 1000),
    I("marginal_timeout", 0, 500),
    I("horizontal_margin", 0, 640, step=10, when=lambda p: p["central_timeout"] != p["marginal_timeout"]),
    I("vertical_margin", 0, 640, step=10, when=lambda p: p["central_timeout"] != p["marginal_timeout"]),
    C("first_iou_only", (False, True)),
    C("second_iou_only", (False, True)),
    F("bbsi_shape_weight", 0.0, 2.0, when=lambda p: not (p["first_iou_only"] and p["second_iou_only"])),
    F("bbsi_center_weight", 0.0, 3.0, when=lambda p: not (p["first_iou_only"] and p["second_iou_only"])),
    C("fuse_second_associate", (False, True)),
]
DEFAULTS = bl.defaults(NAME, SPACE, {"match_th_first_max": 0.67})


def _fixed(trial) -> dict:
    return {"match_th_first_max": DEFAULTS["match_th_first_max"] if trial.number == 0 else _CAP_SAMPLED}


def _valid(p: dict) -> bool:
    if p["low_th"] >= p["high_th"] or p["new_track_th"] < p["high_th"]:
        return False
    return (not p["dynamic_tuning"]) or p["cth"] >= p["low_th"]


def suggest(trial) -> dict | None:
    return bl.sample(SPACE, DEFAULTS, trial, _fixed(trial), _valid)


def enqueue() -> dict:
    return bl.default_trial(SPACE, DEFAULTS)
