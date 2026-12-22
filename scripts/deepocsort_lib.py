"""
deepocsort_lib.py
-----------------
Deep OC-SORT of BoxMOT, with ReID. ``SPACE`` is its search space (docs/trackers.md), and the shared code
is in ``boxmot_lib.py``. Fixed: ``use_cmc`` and ``use_embeddings``.
The Kalman keys ``oru_max_obs``, ``r_size_scale`` and ``q_area_velocity`` apply only to ``kalman.type = xysr``, and
``oru_max_obs`` also needs ``oru``. ``ocr_iou_threshold`` is off by default (upstream ``None``: ``iou_threshold``).
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import boxmot_lib as bl  # noqa: E402
from boxmot_lib import C, F, I  # noqa: E402

NAME = "deepocsort"
USES_REID = True

FIXED = {"use_cmc": False, "use_embeddings": True}

_XYSR = lambda p: p["kalman.type"] == "xysr"  # noqa: E731

# ── Search space ─────────────────────────────────────────────────────────────
SPACE = [
    F("det_thresh", 0.1, 0.8),
    I("max_age", 10, 600, log=True),
    I("min_hits", 1, 10),
    *bl.asso_block(0.005, 0.1, log=False),
    F("iou_threshold", 0.05, 0.6, when=bl.not_centroid),
    F("ocr_iou_threshold", 0.05, 0.6, off=None, when=bl.not_centroid),
    I("delta_t", 1, 10),
    F("inertia", 0.0, 1.0),
    F("w_association_emb", 0.0, 1.5),
    F("alpha_fixed_emb", 0.5, 0.999),
    C("aw_off", (False, True)),
    F("aw_param", 0.0, 0.95, when=lambda p: not p["aw_off"]),
    C("fuse_iou", (False, True)),
    C("fuse_detection_score", (False, True)),
    *bl.motion_fusion_block(lam=(0.0, 1.0), gate=(0.25, 20)),
    F("emb_geometry_gate", 0.0, 0.5),
    C("oru", (False, True)),
    *bl.kalman_block(bl.KALMAN_TYPES, pos=(0.05, 20), vel=(0.05, 20), meas=(0.05, 20),
                     ipos=(0.05, 20), ivel=(0.05, 20)),
    I("oru_max_obs", 10, 800, log=True, when=lambda p: p["oru"] and _XYSR(p)),
    F("r_size_scale", 0.5, 100, log=True, when=_XYSR),
    F("q_area_velocity", 1e-6, 1e-2, log=True, when=_XYSR),
]
DEFAULTS = bl.defaults(NAME, SPACE, FIXED)


def _valid(p: dict) -> bool:
    return p["det_thresh"] < 1.0 and (p["aw_off"] or p["aw_param"] < 1.0)


def suggest(trial) -> dict | None:
    return bl.sample(SPACE, DEFAULTS, trial, FIXED, _valid)


def enqueue() -> dict:
    return bl.default_trial(SPACE, DEFAULTS, FIXED)

