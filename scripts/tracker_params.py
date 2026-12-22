"""
tracker_params.py
-----------------
The tuned parameters of every run, and the ReID weight paths.

``BOXMOT26_PARAMS`` holds the tuned parameters of the nine BoxMOT trackers, and the resolvers
``<name>_params_for()`` return them. ``tracktrack_unlocked_params_for()`` returns an entry of
``results/optuna/tracktrack_unlocked_entries.json``, the 24 TrackTrack configurations. A resolver refuses an input that
has no search of its own (``UntunedConfigError``): it never falls back to the values of another input or to the
upstream defaults.
"""

from __future__ import annotations

import json
from pathlib import Path

from seq_io import LOCAL_DATA

ROOT = Path(__file__).resolve().parent.parent


class UntunedConfigError(RuntimeError):
    """A tracker configuration has no parameter search of its own. The message names the search to run."""


# ── ReID weights ─────────────────────────────────────────────────────────────
# Both checkpoints have a CLIP ViT-B/16 image encoder. They are not in this repository (README.md, "Models").
REID_WEIGHTS: dict[str, Path] = {
    # The appearance model of every tracker that uses ReID: CLIP-ReID, trained on Saint Anthony's Channel ReID, 192 x 384 (h x w).
    "clipreid_sibenikreid418": ROOT / "weights" / "reid" / "clipreid_sibenikreid418.pth",
    # The second appearance model of the uncert modification: D2InterNet (the ShipReID-2400 code), trained on
    # Saint Anthony's Channel ReID, 256 x 256. Only its global image encoder is used.
    "shipreid2400_sibenikreid418": ROOT / "weights" / "reid" / "shipreid2400_sibenikreid418.pth",
}
# The file name under which a checkpoint is staged (reid_staging.py). It contains "clip", the name of the loader.
REID_STAGE_STEMS: dict[str, str] = {
    "clipreid_sibenikreid418":  "clip_reid_clipreid_sibenikreid418",
    "shipreid2400_sibenikreid418": "clip_reid_shipreid2400_sibenikreid418",
}
# Backbone, input size (height, width) and normalization of each checkpoint, from its training configuration.
# Key: the staged file name.
REID_MODEL_SPECS: dict[str, dict] = {
    "clip_reid_clipreid_sibenikreid418": dict(name="ViT-B-16", size=(192, 384), mean=(0.5, 0.5, 0.5),
                                              std=(0.5, 0.5, 0.5), neck_feat="before"),
    "clip_reid_shipreid2400_sibenikreid418": dict(name="ViT-B-16", size=(256, 256), mean=(0.5, 0.5, 0.5),
                                                  std=(0.5, 0.5, 0.5), neck_feat="before"),
}
STAGED_WEIGHTS_DIR: Path = ROOT / "weights" / "reid_staged"


# ── TrackTrack ───────────────────────────────────────────────────────────────
# One entry for each search (scripts/tuning/tune_unlocked.py, select_unlocked.py). Key: "<detector>|<reid>|<mods>".
UNLOCKED_ENTRIES_FILE = ROOT / "results" / "optuna" / "tracktrack_unlocked_entries.json"
# The data root of each input (scripts/tuning/build_study_root.py): the boxes and the embeddings that its search reads.
STUDY_ROOTS = LOCAL_DATA / "shadow"
STUDY_ROOT_OF: dict[tuple[str, str], str] = {
    ("GT", "oracle"): "GT__oracle", ("GT", "clipreid_sibenikreid418"): "GT__real",
    ("RFDETRLargeVesselMega", "oracle"): "RFDETR__oracle", ("RFDETRLargeVesselMega", "clipreid_sibenikreid418"): "RFDETR__real",
    **{(f"GTerr{n}", "oracle"): f"GTerr{n}__oracle" for n in ("025", "050", "100", "200")}}


def tracktrack_unlocked_params_for(detector: str, reid: str, mods: str = "edge-uncert-unlocked") -> dict:
    """The selected parameters of one TrackTrack search. ``detector``: RFDETRLargeVesselMega, GT or
    GTerr025/050/100/200. ``reid``: clipreid_sibenikreid418 or oracle. ``mods``: unlocked (TrackTrack),
    edge-uncert-unlocked (with both modifications), uncert-unlocked or edge-unlocked (with one of them)."""
    key = f"{detector}|{reid}|{mods}"
    table = json.loads(UNLOCKED_ENTRIES_FILE.read_text())
    if key not in table:
        raise UntunedConfigError(
            f"No search for {key}. Run scripts/tuning/tune_unlocked.py and select_unlocked.py. Entries: {sorted(table)}.")
    return dict(table[key]["params"])


# ── BoxMOT trackers (boxmot_lib.py) ──────────────────────────────────────────
# One table for each tracker: {(detector, reid): params}; "none" for a tracker with no ReID axis. The comment at a
# value gives the upstream default. An entry is printed by scripts/analysis/boxmot26_results.py --print-entry <name>.
BOXMOT26_PARAMS: dict[str, dict[tuple[str, str], dict]] = {
    "bytetrack": {
        # results/optuna/bytetrack_boxmot26_difficulty_split_v11_RFDETRLargeVesselMega_*: 288 trials, trial 178 selected on val.
        # Train: J 26.84, IDSW 16, ID reuse 11, FN 3432, FP 1707 (occlusion-aware).
        ("RFDETRLargeVesselMega", "none"): {
            "asso_func":                             'giou',                   # 'iou'
            "centroid_max_distance":                 0.05,                     # 0.05
            "duplicate_distance_thresh":             0.048450869736484686,     # 0.15
            "fuse_first_associate":                  True,                     # True
            "fuse_second_associate":                 False,                    # False
            "fuse_unconfirmed_associate":            True,                     # True
            "kalman.noise.initial_position_scale":   0.21171900265255397,      # 1.0
            "kalman.noise.initial_velocity_scale":   0.4867448315168688,       # 1.0
            "kalman.noise.measurement_noise_scale":  15.079625253135832,       # 1.0
            "kalman.noise.process_position_scale":   19.994290379208135,       # 1.0
            "kalman.noise.process_velocity_scale":   4.630635366512007,        # 1.0
            "kalman.type":                           'xysr',                   # 'xyah'
            "match_thresh":                          0.7568181910117986,       # 0.9
            "max_lost_frames":                       248,                      # 30
            "min_conf":                              0.12223566843019018,      # 0.1
            "motion_fusion":                         'off',                    # 'off'
            "motion_fusion_gate_scale":              1.0,                      # 1.0
            "motion_fusion_lambda":                  0.98,                     # 0.98
            "motion_fusion_only_position":           False,                    # False
            "new_track_thresh":                      0.7529620964731316,       # None
            "second_match_thresh":                   0.5956339247360504,       # 0.5
            "track_thresh":                          0.7169642636607203,       # 0.6
            "unconfirmed_match_thresh":              0.8551710878307163,       # 0.7
            "use_cmc":                               False,                    # False
        },
    },
    "sfsort": {
        # results/optuna/sfsort_boxmot26_difficulty_split_v11_RFDETRLargeVesselMega_*: 447 trials, trial 346 selected on val.
        # Train: J 53.58, IDSW 32, ID reuse 15, FN 3442, FP 1418 (occlusion-aware).
        ("RFDETRLargeVesselMega", "none"): {
            "asso_func":                             'iou',                    # 'iou'
            "bbsi_center_weight":                    1.575981361217773,        # 1.0
            "bbsi_shape_weight":                     1.3119525900724895,       # 1.0
            "central_timeout":                       151,                      # 0
            "centroid_max_distance":                 0.05,                     # 0.05
            "cth":                                   0.5,                      # 0.5
            "dynamic_tuning":                        False,                    # False
            "first_iou_only":                        False,                    # False
            "fuse_detection_score":                  False,                    # False
            "fuse_second_associate":                 False,                    # False
            "high_th":                               0.7772358999726737,       # 0.6
            "high_th_m":                             0.0,                      # 0.0
            "horizontal_margin":                     460,                      # 0
            "low_th":                                0.17781702997513418,      # 0.1
            "marginal_timeout":                      108,                      # 0
            "match_th_first":                        0.9601677326101447,       # 0.67
            "match_th_first_m":                      0.0,                      # 0.0
            "match_th_first_max":                    1.34,                     # 0.67
            "match_th_second":                       0.2774243947876625,       # 0.3
            "new_track_th":                          0.7877091549507409,       # 0.7
            "new_track_th_m":                        0.0,                      # 0.0
            "second_iou_only":                       True,                     # True
            "vertical_margin":                       550,                      # 0
        },
    },
    "ocsort": {
        # results/optuna/ocsort_boxmot26_difficulty_split_v11_RFDETRLargeVesselMega_*: 101 trials, trial 0 selected on val.
        # Train: J 43.00, IDSW 36, ID reuse 7, FN 4695, FP 804 (occlusion-aware).
        ("RFDETRLargeVesselMega", "none"): {
            "asso_func":                             'iou',                    # 'iou'
            "byte_iou_threshold":                    None,                     # None
            "centroid_max_distance":                 0.05,                     # 0.05
            "delta_t":                               10,                       # 3
            "det_thresh":                            0.6468496336218424,       # 0.6
            "fuse_detection_score":                  False,                    # False
            "inertia":                               0.5639703040993784,       # 0.1
            "iou_threshold":                         0.08793787906821476,      # 0.3
            "kalman.noise.initial_position_scale":   4.977829285540452,        # 1.0
            "kalman.noise.initial_velocity_scale":   0.14227122051482605,      # 1.0
            "kalman.noise.measurement_noise_scale":  0.11018064606700641,      # 1.0
            "kalman.noise.process_position_scale":   6.549323717409213,        # 1.0
            "kalman.noise.process_velocity_scale":   9.340232791827294,        # 1.0
            "kalman.type":                           'xysr',                   # 'xysr'
            "max_age":                               78,                       # 30
            "min_conf":                              0.1,                      # 0.1
            "min_hits":                              2,                        # 3
            "motion_fusion":                         'off',                    # 'off'
            "motion_fusion_gate_scale":              1.0,                      # 1.0
            "motion_fusion_lambda":                  0.98,                     # 0.98
            "motion_fusion_only_position":           False,                    # False
            "ocr_iou_threshold":                     0.28682206777930985,      # None
            "oru":                                   True,                     # True
            "use_byte":                              False,                    # False
            "use_cmc":                               False,                    # False
        },
    },
    "botsort": {
        # results/optuna/botsort_boxmot26_difficulty_split_v11_RFDETRLargeVesselMega_clipreid_sibenikreid418_*: 101 trials, trial 0 selected on val.
        # Train: J 31.00, IDSW 18, ID reuse 13, FN 3197, FP 1760 (occlusion-aware).
        ("RFDETRLargeVesselMega", "clipreid_sibenikreid418"): {
            "alpha_fixed_emb":                       0.5088306497378985,       # 0.9
            "appearance_thresh":                     0.10683796323722256,      # 0.6188818853936099
            "asso_func":                             'giou',                   # 'iou'
            "centroid_max_distance":                 0.05,                     # 0.05
            "duplicate_distance_thresh":             0.0625747963516058,       # 0.15
            "fuse_first_associate":                  False,                    # True
            "fuse_iou":                              False,                    # False
            "fuse_second_associate":                 False,                    # False
            "fuse_unconfirmed_associate":            False,                    # True
            "kalman.noise.initial_position_scale":   0.6291266248139585,       # 1.0
            "kalman.noise.initial_velocity_scale":   6.291863890979978,        # 1.0
            "kalman.noise.measurement_noise_scale":  0.44372612662551913,      # 1.0
            "kalman.noise.process_position_scale":   0.6080853392450697,       # 1.0
            "kalman.noise.process_velocity_scale":   0.1568857946425449,       # 1.0
            "kalman.type":                           'xyscr',                  # 'xywh'
            "match_thresh":                          0.7991963560233946,       # 0.7722224024589055
            "max_lost_frames":                       109,                      # 40
            "motion_fusion":                         'off',                    # 'off'
            "motion_fusion_gate_scale":              1.0,                      # 1.0
            "motion_fusion_lambda":                  0.98,                     # 0.98
            "motion_fusion_only_position":           False,                    # False
            "new_track_thresh":                      0.1216577893970073,       # 0.6246494191492591
            "proximity_thresh":                      0.700372897771985,        # 0.6084297894561342
            "second_match_thresh":                   0.8350795173738963,       # 0.28795081514328974
            "track_high_thresh":                     0.6510977199146384,       # 0.6296854875023994
            "track_low_thresh":                      0.2799055336341428,       # 0.1014392537025336
            "unconfirmed_emb_scale":                 1.5510934366966338,       # 2.5445206391993294
            "unconfirmed_match_thresh":              0.16353171067612016,      # 0.41148010638233784
            "use_cmc":                               False,                    # False
            "use_embeddings":                        True,                     # True
        },
    },
    "deepocsort": {
        # results/optuna/deepocsort_boxmot26_difficulty_split_v11_RFDETRLargeVesselMega_clipreid_sibenikreid418_*: 206 trials, trial 105 selected on val.
        # Train: J 52.85, IDSW 32, ID reuse 14, FN 4446, FP 908 (occlusion-aware).
        ("RFDETRLargeVesselMega", "clipreid_sibenikreid418"): {
            "alpha_fixed_emb":                       0.9638961899858479,       # 0.95
            "asso_func":                             'diou',                   # 'iou'
            "aw_off":                                True,                     # False
            "aw_param":                              0.5,                      # 0.5
            "centroid_max_distance":                 0.05,                     # 0.05
            "delta_t":                               8,                        # 3
            "det_thresh":                            0.681458684803553,        # 0.5
            "emb_geometry_gate":                     0.388880566380274,        # 0.0
            "fuse_detection_score":                  False,                    # False
            "fuse_iou":                              False,                    # False
            "inertia":                               0.18042205801327008,      # 0.2
            "iou_threshold":                         0.14475220599704225,      # 0.3
            "kalman.noise.initial_position_scale":   15.541423800717679,       # 1.0
            "kalman.noise.initial_velocity_scale":   0.8133602379544022,       # 1.0
            "kalman.noise.measurement_noise_scale":  2.4501590954131793,       # 1.0
            "kalman.noise.process_position_scale":   0.42630909386705473,      # 1.0
            "kalman.noise.process_velocity_scale":   2.738853737837578,        # 1.0
            "kalman.type":                           'xyah',                   # 'xysr'
            "max_age":                               73,                       # 30
            "min_hits":                              1,                        # 3
            "motion_fusion":                         'off',                    # 'off'
            "motion_fusion_gate_scale":              1.0,                      # 1.0
            "motion_fusion_lambda":                  0.98,                     # 0.98
            "motion_fusion_only_position":           False,                    # False
            "ocr_iou_threshold":                     0.40118233970036676,      # None
            "oru":                                   True,                     # True
            "oru_max_obs":                           50,                       # 50
            "q_area_velocity":                       0.0001,                   # 0.0001
            "r_size_scale":                          10.0,                     # 10.0
            "use_cmc":                               False,                    # False
            "use_embeddings":                        True,                     # True
            "w_association_emb":                     0.4436712869735385,       # 0.75
        },
    },
    "hybridsort": {
        # results/optuna/hybridsort_boxmot26_difficulty_split_v11_RFDETRLargeVesselMega_clipreid_sibenikreid418_*: 273 trials, trial 267 selected on val.
        # Train: J 46.08, IDSW 26, ID reuse 14, FN 2929, FP 1705 (occlusion-aware).
        ("RFDETRLargeVesselMega", "clipreid_sibenikreid418"): {
            "adapfs":                                True,                     # True
            "alpha":                                 0.8320632046149579,       # 0.9189916764734039
            "asso_func":                             'giou',                   # 'diou'
            "centroid_max_distance":                 0.05,                     # 0.05
            "confidence_floor":                      0.027882922473420186,     # 0.1
            "delta_t":                               5,                        # 4
            "det_thresh":                            0.689223481435333,        # 0.38633684113126876
            "eg_weight_high_score":                  3.052259012797158,        # 3.8961609177336562
            "eg_weight_low_score":                   1.626616000284506,        # 0.5096125821683565
            "fuse_detection_score":                  True,                     # False
            "fuse_iou":                              False,                    # False
            "inertia":                               0.1405401610454769,       # 0.07385224556640951
            "iou_threshold":                         0.23948757862726808,      # 0.24623615333496582
            "kalman.noise.initial_position_scale":   0.1588460602411473,       # 1.0
            "kalman.noise.initial_velocity_scale":   0.9801304409804277,       # 1.0
            "kalman.noise.measurement_noise_diagonal":[1.0, 1.0, 1.7234439567066682, 1.7234439567066682, 1.7234439567066682],# upstream ()
            "kalman.noise.measurement_noise_scale":  2.103725584209917,        # 1.0
            "kalman.noise.process_position_scale":   4.579931706629564,        # 1.0
            "kalman.noise.process_velocity_diagonal":[],                       # ()
            "kalman.noise.process_velocity_scale":   27.496429845313617,       # 1.0
            "kalman.type":                           'xyscr',                  # 'xyscr'
            "longterm_bank_length":                  11,                       # 270
            "longterm_reid_correction_thresh":       0.08583923014060452,      # 0.11310432273756706
            "longterm_reid_correction_thresh_low":   0.06390534575355004,      # 0.3479740001301599
            "longterm_reid_weight":                  1.2232181424208366,       # 1.9752492019041523
            "low_thresh":                            0.07128451414531509,      # 0.1
            "max_age":                               110,                      # 230
            "min_hits":                              1,                        # 1
            "motion_fusion":                         'off',                    # 'off'
            "motion_fusion_gate_scale":              1.0,                      # 1.0
            "motion_fusion_lambda":                  0.98,                     # 0.98
            "motion_fusion_only_position":           False,                    # False
            "ocr_iou_threshold":                     None,                     # None
            "oru":                                   False,                    # True
            "tcm_byte_step":                         False,                    # True
            "tcm_byte_step_weight":                  1.0,                      # 1.0
            "tcm_first_step":                        True,                     # True
            "tcm_first_step_weight":                 0.6897118569209597,       # 1.0
            "track_thresh":                          0.14180487361014854,      # 0.3190991353484191
            "use_byte":                              True,                     # False
            "use_cmc":                               False,                    # False
            "use_embeddings":                        True,                     # True
            "with_longterm_reid":                    True,                     # True
            "with_longterm_reid_correction":         True,                     # True
        },
    },
    "strongsort": {
        # results/optuna/strongsort_boxmot26_difficulty_split_v11_RFDETRLargeVesselMega_clipreid_sibenikreid418_*: 311 trials, trial 299 selected on val.
        # Train: J 32.88, IDSW 20, ID reuse 13, FN 4284, FP 1258 (occlusion-aware).
        ("RFDETRLargeVesselMega", "clipreid_sibenikreid418"): {
            "asso_func":                             'ciou',                   # 'iou'
            "centroid_max_distance":                 0.05,                     # 0.05
            "ema_alpha":                             0.8505133044760147,       # 0.9
            "fuse_detection_score":                  False,                    # False
            "fuse_iou":                              False,                    # False
            "gating_only_position":                  True,                     # False
            "geometric_recovery_max_age":            17,                       # 1
            "kalman.noise.initial_position_scale":   0.16039353707451537,      # 1.0
            "kalman.noise.initial_velocity_scale":   3.442497696685709,        # 1.0
            "kalman.noise.measurement_confidence_floor":[],                       # ()
            "kalman.noise.measurement_noise_scale":  6.576767488896383,        # 1.0
            "kalman.noise.process_position_scale":   0.40061131294657754,      # 1.0
            "kalman.noise.process_velocity_scale":   0.27457870564513714,      # 1.0
            "kalman.type":                           'xywh',                   # 'xyah'
            "max_age":                               70,                       # 30
            "max_cos_dist":                          0.5901172199286038,       # 0.4
            "max_iou_dist":                          0.3884874143773258,       # 0.7
            "mc_lambda":                             0.98,                     # 0.98
            "min_conf":                              0.4523249007758726,       # 0.6
            "motion_fusion":                         'gate',                   # 'blend'
            "motion_fusion_gate_scale":              8.821110710955805,        # 1.0
            "n_init":                                10,                       # 3
            "nn_budget":                             444,                      # 100
            "output_coast_frames":                   0,                        # 0
            "use_cmc":                               False,                    # False
        },
    },
    "boosttrack": {
        # results/optuna/boosttrack_boxmot26_difficulty_split_v11_RFDETRLargeVesselMega_clipreid_sibenikreid418_*: 359 trials, trial 161 selected on val.
        # Train: J 40.39, IDSW 26, ID reuse 12, FN 3696, FP 1080 (occlusion-aware).
        ("RFDETRLargeVesselMega", "clipreid_sibenikreid418"): {
            "alpha_fixed_emb":                       0.77705039780057,         # 0.95
            "appearance_iou_fraction":               0.5809921803455964,       # 0.5
            "appearance_thresh":                     0.8564948639148108,       # 0.75
            "aspect_ratio_thresh":                   70.16079871653616,        # 1.6
            "asso_func":                             'ciou',                   # 'iou'
            "centroid_max_distance":                 0.05,                     # 0.05
            "det_thresh":                            0.5874468738971601,       # 0.6
            "dlo_boost_coef":                        0.65,                     # 0.65
            "dlo_soft_alpha":                        0.65,                     # 0.65
            "dlo_soft_power":                        1.5,                      # 1.5
            "dlo_threshold_end":                     0.8,                      # 0.8
            "dlo_threshold_slope":                   1.0,                      # 1.0
            "dlo_threshold_start":                   0.95,                     # 0.95
            "duo_iou_thresh":                        0.3,                      # 0.3
            "duo_mahalanobis_thresh":                13.2767,                  # 13.2767
            "fuse_detection_score":                  False,                    # False
            "fuse_iou":                              False,                    # False
            "iou_threshold":                         0.15757017521547598,      # 0.3
            "kalman.adaptive_kf":                    False,                    # False
            "kalman.noise.initial_position_scale":   0.887276445893481,        # 1.0
            "kalman.noise.initial_velocity_scale":   0.13297579050508032,      # 1.0
            "kalman.noise.measurement_noise_scale":  6.356278218308355,        # 1.0
            "kalman.noise.process_position_scale":   9.400205330657885,        # 1.0
            "kalman.noise.process_velocity_scale":   0.1259035847041807,       # 1.0
            "kalman.type":                           'xywh',                   # 'xyhr'
            "lambda_emb_multiplier":                 0.14573027214511006,      # 1.5
            "lambda_iou":                            1.5797224031613595,       # 0.5
            "lambda_mhd":                            0.22285332941930994,      # 0.25
            "lambda_shape":                          0.005135410866256773,     # 0.25
            "max_age":                               60,                       # 60
            "mhd_limit":                             34.036084837924285,       # 13.2767
            "mhd_softmax_temp":                      4.426306885325757,        # 1.0
            "min_box_area":                          23,                       # 10
            "min_hits":                              1,                        # 3
            "motion_fusion":                         'off',                    # 'off'
            "motion_fusion_gate_scale":              1.0,                      # 1.0
            "motion_fusion_lambda":                  0.98,                     # 0.98
            "motion_fusion_only_position":           False,                    # False
            "s_sim_corr":                            False,                    # False
            "soft_biou_det_scale":                   0.25,                     # 0.25
            "soft_biou_track_scale":                 0.5,                      # 0.5
            "track_confidence_decay":                0.8214610362630499,       # 0.9
            "track_confidence_warmup":               18,                       # 7
            "use_cmc":                               False,                    # False
            "use_dlo_boost":                         False,                    # True
            "use_duo_boost":                         False,                    # True
            "use_embeddings":                        True,                     # True
            "use_rich_s":                            False,                    # True
            "use_sb":                                True,                     # True
            "use_vt":                                True,                     # True
        },
    },
    "occluboost": {
        # results/optuna/occluboost_boxmot26_difficulty_split_v11_RFDETRLargeVesselMega_clipreid_sibenikreid418_*: 101 trials, trial 0 selected on val.
        # Train: J 39.00, IDSW 29, ID reuse 10, FN 3491, FP 1588 (occlusion-aware).
        ("RFDETRLargeVesselMega", "clipreid_sibenikreid418"): {
            "alpha_fixed_emb":                       0.7211215713288471,       # 0.95
            "appearance_iou_fraction":               0.06514494832479945,      # 0.5
            "appearance_thresh":                     0.3291396757789772,       # 0.75
            "aspect_ratio_thresh":                   37.824390263570464,       # 1.4888137942764672
            "asso_func":                             'iou',                    # 'iou'
            "confirm_hits":                          2,                        # 2
            "det_thresh":                            0.5532626697298145,       # 0.5678626013369781
            "dlo_boost_coef":                        1.2061962091907352,       # 1.2061962091907352
            "dlo_soft_alpha":                        0.65,                     # 0.65
            "dlo_soft_power":                        1.5,                      # 1.5
            "dlo_threshold_end":                     0.8,                      # 0.8
            "dlo_threshold_slope":                   1.0,                      # 1.0
            "dlo_threshold_start":                   0.95,                     # 0.95
            "duo_iou_thresh":                        0.3,                      # 0.3
            "duo_mahalanobis_thresh":                13.2767,                  # 13.2767
            "duplicate_iou_thresh":                  0.9769151721213958,       # 0.9571823233925608
            "feat_alpha":                            0.5686223296596351,       # 0.8324072665785186
            "fuse_detection_score":                  True,                     # False
            "fuse_iou":                              False,                    # False
            "instant_confirm_thresh":                0.14529365561955218,      # 0.6783889178413256
            "iou_threshold":                         0.24691317899819024,      # 0.2957128153631725
            "kalman.adaptive_kf":                    False,                    # False
            "kalman.ams.alpha0":                     0.8732388616784778,       # 0.8732388616784778
            "kalman.ams.buffer_size":                57,                       # 57
            "kalman.ams.enabled":                    False,                    # True
            "kalman.ams.shrink_ratio":               0.6934881647679682,       # 0.6934881647679682
            "kalman.ams.threshold":                  0.9206232808452425,       # 0.9206232808452425
            "kalman.noise.initial_position_scale":   0.21272030899266128,      # 1.0
            "kalman.noise.initial_velocity_scale":   2.0208554563493135,       # 1.0
            "kalman.noise.measurement_noise_scale":  0.15741347119260266,      # 1.0
            "kalman.noise.process_position_scale":   0.36660237640514376,      # 1.0
            "kalman.noise.process_velocity_scale":   0.15360540263630476,      # 1.0
            "kalman.type":                           'xyscr',                  # 'xyhr'
            "lambda_emb_multiplier":                 0.24565882418899965,      # 2.9476295884842885
            "lambda_iou":                            2.228053900504414,        # 1.0784558316374715
            "lambda_mhd":                            2.094364166127864,        # 0.304435887183232
            "lambda_shape":                          1.9833472739834501,       # 1.6709449476805447
            "max_age":                               70,                       # 146
            "mhd_limit":                             11.933051959620304,       # 13.2767
            "mhd_softmax_temp":                      8.740242088984491,        # 1.0
            "min_box_area":                          192,                      # 73
            "min_hits":                              2,                        # 1
            "motion_fusion":                         'off',                    # 'off'
            "motion_fusion_gate_scale":              1.0,                      # 1.0
            "motion_fusion_lambda":                  0.98,                     # 0.98
            "motion_fusion_only_position":           False,                    # False
            "new_track_thresh":                      0.6707445974040721,       # 0.7128242784621849
            "r_size_scale":                          1.0,                      # 1.0
            "recovery_appearance_thresh":            0.6965033125623478,       # 0.6732855110134396
            "recovery_iou_thresh":                   0.252918617320478,        # 0.24380051350243462
            "recovery_max_age":                      4,                        # 113
            "s_sim_corr":                            False,                    # False
            "second_appearance_thresh":              0.4567941918229176,       # 0.364089272226479
            "second_iou_thresh":                     0.45213098341468205,      # 0.8131671757478834
            "second_pass_max_age":                   22,                       # 8
            "second_pass_min_hits":                  8,                        # 7
            "soft_biou_det_scale":                   0.25,                     # 0.25
            "soft_biou_track_scale":                 0.5,                      # 0.5
            "tentative_max_age":                     4,                        # 3
            "track_confidence_decay":                0.9117373506259795,       # 0.9
            "track_confidence_warmup":               13,                       # 7
            "track_low_thresh":                      0.21602207381123317,      # 0.04473431588067598
            "use_cmc":                               False,                    # False
            "use_dlo_boost":                         False,                    # True
            "use_duo_boost":                         False,                    # False
            "use_embeddings":                        True,                     # True
            "use_rich_s":                            False,                    # False
            "use_sb":                                True,                     # True
            "use_second_pass":                       True,                     # True
            "use_vt":                                True,                     # True
        },
    },
}


def _boxmot26_params_for(name: str, detector: str | None, reid: str, strict: bool) -> dict:
    """Best-tuned params of one BoxMOT 26 tracker. Strict: a complete entry is required."""
    import importlib
    lib = importlib.import_module(f"{name}_lib")
    entry = BOXMOT26_PARAMS[name].get((detector, reid if lib.USES_REID else "none"))
    arg = f" --reid {reid}" if lib.USES_REID else ""
    cmd = f"python scripts/tuning/tune_{name}.py --detector {detector}{arg}"
    if strict:
        if entry is None:
            raise UntunedConfigError(
                f"No {name} (BoxMOT 26) study for detector={detector!r} reid={reid!r}.\n"
                f"  Refusing to use the untuned upstream defaults.\n"
                f"  Tune it first:\n    {cmd}")
        missing = sorted(set(lib.DEFAULTS) - set(entry))
        if missing:
            raise UntunedConfigError(
                f"The {name} study entry for detector={detector!r} does not cover {missing}.\n"
                f"  Run the study again:\n    {cmd} --fresh")
    return {**lib.DEFAULTS, **(entry or {})}


def bytetrack_params_for(detector: str | None = None, strict: bool = True) -> dict:
    return _boxmot26_params_for("bytetrack", detector, "none", strict)


def ocsort_params_for(detector: str | None = None, strict: bool = True) -> dict:
    return _boxmot26_params_for("ocsort", detector, "none", strict)


def sfsort_params_for(detector: str | None = None, strict: bool = True) -> dict:
    return _boxmot26_params_for("sfsort", detector, "none", strict)


def botsort_params_for(detector: str | None = None, reid: str = "none", strict: bool = True) -> dict:
    return _boxmot26_params_for("botsort", detector, reid, strict)


def deepocsort_params_for(detector: str | None = None, reid: str = "none", strict: bool = True) -> dict:
    return _boxmot26_params_for("deepocsort", detector, reid, strict)


def hybridsort_params_for(detector: str | None = None, reid: str = "none", strict: bool = True) -> dict:
    return _boxmot26_params_for("hybridsort", detector, reid, strict)


def strongsort_params_for(detector: str | None = None, reid: str = "none", strict: bool = True) -> dict:
    return _boxmot26_params_for("strongsort", detector, reid, strict)


def boosttrack_params_for(detector: str | None = None, reid: str = "none", strict: bool = True) -> dict:
    return _boxmot26_params_for("boosttrack", detector, reid, strict)


def occluboost_params_for(detector: str | None = None, reid: str = "none", strict: bool = True) -> dict:
    return _boxmot26_params_for("occluboost", detector, reid, strict)
