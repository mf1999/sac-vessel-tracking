"""
occluboost_lib.py
-----------------
OccluBoost of BoxMOT, with ReID. ``SPACE`` is its search space (docs/trackers.md), and the shared code
is in ``boxmot_lib.py``. Fixed: ``use_cmc``, ``use_embeddings``,
``asso_func = iou`` and ``kalman.adaptive_kf = False``. The defaults are the YAML values of BoxMOT (``create_tracker``).

``recovery_max_age`` and ``second_pass_max_age`` above ``max_age`` have no effect, so a sampled value is clipped to
``max_age``. ``aspect_ratio_thresh`` (upstream 1.489) is an output filter, as in ``boosttrack_lib.py``.

Invalid: ``dlo_threshold_end > dlo_threshold_start``, and ``track_low_thresh >= det_thresh`` with the second pass on (it is
then empty).
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import boxmot_lib as bl  # noqa: E402
from boxmot_lib import C, F, I  # noqa: E402

NAME = "occluboost"
USES_REID = True

FIXED = {"use_cmc": False, "use_embeddings": True, "asso_func": "iou", "kalman.adaptive_kf": False}

_DLO = lambda p: p["use_dlo_boost"]  # noqa: E731
_SECOND = lambda p: p["use_second_pass"]  # noqa: E731
_AMS = lambda p: p["kalman.ams.enabled"]  # noqa: E731
_clip_age = lambda v, p: min(v, p["max_age"])  # noqa: E731

# ── Search space ─────────────────────────────────────────────────────────────
SPACE = [
    I("max_age", 30, 750, log=True),
    I("min_hits", 1, 5),
    F("iou_threshold", 0.05, 0.7),
    F("det_thresh", 0.1, 0.9),
    F("new_track_thresh", 0.1, 0.95),
    F("track_low_thresh", 0.01, 0.5, when=_SECOND),
    F("instant_confirm_thresh", 0.1, 0.99),
    I("confirm_hits", 1, 8),
    I("tentative_max_age", 0, 10),
    F("duplicate_iou_thresh", 0.5, 1.0),
    F("lambda_iou", 0.0, 3.0),
    F("lambda_mhd", 0.0, 3.0),
    F("lambda_shape", 0.0, 3.0),
    F("lambda_emb_multiplier", 0.1, 8.0),
    F("alpha_fixed_emb", 0.7, 1.0),
    F("appearance_thresh", 0.3, 0.95),
    F("appearance_iou_fraction", 0.0, 1.0),
    F("recovery_appearance_thresh", 0.2, 0.99),
    F("recovery_iou_thresh", 0.0, 0.5),
    I("recovery_max_age", 1, 750, log=True, make=_clip_age),
    F("feat_alpha", 0.5, 1.0),
    C("use_second_pass", (False, True)),
    F("second_iou_thresh", 0.05, 0.95, when=_SECOND),
    F("second_appearance_thresh", 0.0, 0.9, when=_SECOND),
    I("second_pass_max_age", 1, 60, when=_SECOND, make=_clip_age),
    I("second_pass_min_hits", 0, 30, when=_SECOND),
    C("use_dlo_boost", (False, True)),
    C("use_sb", (False, True), when=_DLO),
    C("use_vt", (False, True), when=_DLO),
    C("use_rich_s", (False, True), when=_DLO),
    F("dlo_boost_coef", 0.3, 2.0, when=lambda p: _DLO(p) and not p["use_sb"] and not p["use_vt"]),
    F("dlo_soft_alpha", 0.3, 0.95, when=lambda p: _DLO(p) and p["use_sb"]),
    F("dlo_soft_power", 0.5, 3.0, when=lambda p: _DLO(p) and p["use_sb"]),
    F("dlo_threshold_start", 0.6, 1.0, when=lambda p: _DLO(p) and p["use_vt"]),
    F("dlo_threshold_end", 0.3, 0.95, when=lambda p: _DLO(p) and p["use_vt"]),
    F("dlo_threshold_slope", 0.001, 1.0, log=True, when=lambda p: _DLO(p) and p["use_vt"]),
    F("mhd_softmax_temp", 0.1, 10.0, log=True),
    F("mhd_limit", 4.0, 30.0),
    F("soft_biou_det_scale", 0.0, 1.0, when=lambda p: _DLO(p) and p["use_rich_s"]),
    F("soft_biou_track_scale", 0.0, 2.0, when=lambda p: _DLO(p) and p["use_rich_s"]),
    C("use_duo_boost", (False, True)),
    F("duo_mahalanobis_thresh", 5.0, 25.0, when=lambda p: p["use_duo_boost"]),
    F("duo_iou_thresh", 0.1, 0.7, when=lambda p: p["use_duo_boost"]),
    C("s_sim_corr", (False, True)),
    F("track_confidence_decay", 0.7, 0.99),
    I("track_confidence_warmup", 1, 15),
    *bl.motion_fusion_block(lam=(0.0, 1.0), gate=(0.25, 4.0)),
    C("fuse_iou", (False, True)),
    C("fuse_detection_score", (False, True)),
    I("min_box_area", 0, 200),
    F("aspect_ratio_thresh", 1.0, 100, log=True),
    *bl.kalman_block(bl.KALMAN_TYPES, pos=(0.1, 10), vel=(0.1, 10), meas=(0.1, 10),
                     ipos=(0.1, 10), ivel=(0.1, 10)),
    F("r_size_scale", 0.1, 10, log=True, when=lambda p: p["kalman.type"] == "xyhr"),
    C("kalman.ams.enabled", (False, True)),
    F("kalman.ams.alpha0", 0.0, 1.0, when=_AMS),
    F("kalman.ams.threshold", 0.0, 3.0, when=_AMS),
    I("kalman.ams.buffer_size", 3, 120, when=_AMS),
    F("kalman.ams.shrink_ratio", 0.3, 1.0, when=_AMS),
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
    return p["dlo_threshold_end"] <= p["dlo_threshold_start"] and (
        not p["use_second_pass"] or p["track_low_thresh"] < p["det_thresh"])


def suggest(trial) -> dict | None:
    return bl.sample(SPACE, DEFAULTS, trial, FIXED, _valid)


def enqueue() -> dict:
    return bl.default_trial(SPACE, DEFAULTS, FIXED)
