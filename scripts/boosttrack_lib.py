"""
boosttrack_lib.py
-----------------
BoostTrack of BoxMOT, with ReID. ``SPACE`` is its search space (docs/trackers.md), and the shared code
is in ``boxmot_lib.py``. Fixed: ``use_cmc`` and ``use_embeddings``.

``aspect_ratio_thresh`` is an output filter for pedestrians: the upstream value 1.6 removes each box with
width / height > 1.6, and most vessels are wider. The search samples it in [1, 100] on a log scale.

Invalid: ``dlo_threshold_end > dlo_threshold_start``. The DLO, DUO and appearance keys are active only under their switches.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import boxmot_lib as bl  # noqa: E402
from boxmot_lib import C, F, I  # noqa: E402

NAME = "boosttrack"
USES_REID = True

FIXED = {"use_cmc": False, "use_embeddings": True}

_DLO = lambda p: p["use_dlo_boost"]  # noqa: E731

# ── Search space ─────────────────────────────────────────────────────────────
SPACE = [
    I("max_age", 15, 750, log=True),
    I("min_hits", 1, 10),
    F("det_thresh", 0.1, 0.9),
    *bl.asso_block(0.005, 0.2),
    F("iou_threshold", 0.05, 0.7, when=bl.not_centroid),
    I("min_box_area", 0, 100),
    F("aspect_ratio_thresh", 1.0, 100, log=True),
    F("lambda_iou", 0.0, 2.0),
    F("lambda_mhd", 0.0, 2.0),
    F("lambda_shape", 0.0, 2.0),
    C("s_sim_corr", (False, True)),
    F("track_confidence_decay", 0.7, 0.995),
    I("track_confidence_warmup", 1, 25),
    C("use_dlo_boost", (False, True)),
    C("use_rich_s", (False, True)),
    C("use_sb", (False, True)),
    C("use_vt", (False, True)),
    C("use_duo_boost", (False, True)),
    F("dlo_boost_coef", 0.3, 2.0, when=lambda p: _DLO(p) and not p["use_sb"] and not p["use_vt"]),
    F("dlo_soft_alpha", 0.3, 0.95, when=lambda p: _DLO(p) and p["use_sb"]),
    F("dlo_soft_power", 0.5, 3.0, when=lambda p: _DLO(p) and p["use_sb"]),
    F("dlo_threshold_start", 0.5, 1.0, when=lambda p: _DLO(p) and p["use_vt"]),
    F("dlo_threshold_end", 0.3, 0.95, when=lambda p: _DLO(p) and p["use_vt"]),
    F("dlo_threshold_slope", 0.001, 1.0, log=True, when=lambda p: _DLO(p) and p["use_vt"]),
    F("duo_mahalanobis_thresh", 3.0, 50.0, log=True, when=lambda p: p["use_duo_boost"]),
    F("duo_iou_thresh", 0.1, 0.7, when=lambda p: p["use_duo_boost"]),
    F("mhd_softmax_temp", 0.1, 10.0, log=True),
    F("mhd_limit", 3.0, 50.0, log=True),
    F("soft_biou_det_scale", 0.0, 1.0, when=lambda p: _DLO(p) and p["use_rich_s"]),
    F("soft_biou_track_scale", 0.0, 2.0, when=lambda p: _DLO(p) and p["use_rich_s"]),
    F("lambda_emb_multiplier", 0.1, 8.0, log=True),
    F("alpha_fixed_emb", 0.5, 1.0),
    F("appearance_thresh", 0.3, 0.95, when=bl.not_centroid),
    F("appearance_iou_fraction", 0.0, 1.0, when=bl.not_centroid),
    C("fuse_iou", (False, True)),
    C("fuse_detection_score", (False, True)),
    *bl.motion_fusion_block(lam=(0.0, 1.0), gate=(0.25, 4.0)),
    *bl.kalman_block(bl.KALMAN_TYPES, pos=(0.1, 10), vel=(0.1, 10), meas=(0.1, 10),
                     ipos=(0.1, 10), ivel=(0.1, 10)),
    # adaptive_kf needs the xyhr filter (BoxMOT raises otherwise).
    C("kalman.adaptive_kf", (False, True), when=lambda p: p["kalman.type"] == "xyhr"),
]
DEFAULTS = bl.defaults(NAME, SPACE, FIXED)

# Budget of the first study: 1000 trials or 24 hours.
N_TRIALS, TIMEOUT = 1000, 86400

# FN baseline of the first study. The upstream output filters ``aspect_ratio_thresh`` and ``min_box_area`` remove real
# vessels, which would make the FN baseline high and lost boxes almost free. So the baseline is the FN of the upstream
# defaults with both filters off. Trial 0 is the plain upstream defaults.
FN_BASELINE_HOW = "upstream defaults with aspect_ratio_thresh=1e9 and min_box_area=0 (filters off)"


def fn_baseline_params() -> dict:
    return {**DEFAULTS, "aspect_ratio_thresh": 1e9, "min_box_area": 0}


def _valid(p: dict) -> bool:
    return p["dlo_threshold_end"] <= p["dlo_threshold_start"]


def suggest(trial) -> dict | None:
    return bl.sample(SPACE, DEFAULTS, trial, FIXED, _valid)


def enqueue() -> dict:
    return bl.default_trial(SPACE, DEFAULTS, FIXED)
