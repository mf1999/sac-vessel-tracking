# Trackers, rules and parameters

## Names of the runs

The name of a track file is the identity of a run:

`results/<sequence>/tracks/<tracker>__<detector>[__<reid>][__<label>].txt`

| Part | Values |
|---|---|
| tracker | `tracktrack`, `botsort`, `bytetrack`, `ocsort`, `sfsort`, `deepocsort`, `hybridsort`, `strongsort`, `boosttrack`, `occluboost` |
| detector | `RFDETRLargeVesselMega` (RF-DETR boxes), `GT` (GT boxes), `GTerr025`, `GTerr050`, `GTerr100`, `GTerr200` (GT boxes with simulated detector errors at level 0.25, 0.5, 1 and 2) |
| reid | `clipreid_sibenikreid418` (real ReID), `oracle` (one fixed random vector for each GT track); left out for ByteTrack, OC-SORT and SFSORT, which use no appearance |
| label | TrackTrack only: `unlocked` (TrackTrack), `edge-uncert-unlocked` (with both modifications), `uncert-unlocked`, `edge-unlocked` (with one) |

`unlocked` means that the search could change every parameter. The rows of a file have the MOTChallenge format: `frame,id,x,y,w,h,conf,-1,-1,-1`. `scripts/track_naming.py` holds the grammar.

`scripts/tracker_params.py` returns the selected parameters of each run. It raises an error for a run that has no search of its own.

## TrackTrack

`scripts/tracktrack_lib.py` runs the submodule `TrackTrack/`, a fork of the [public implementation](https://github.com/kamkyu94/TrackTrack). Its docstring and the appendix of the paper ("TrackTrack as run here") list the differences from the published tracker. The fork makes the tracker importable, reads nine fixed constants from the parameters, and has a switch for camera-motion compensation, which is off here. The default of each constant is the published value.

The parameters of a run are one entry of `results/optuna/tracktrack_unlocked_entries.json`, with the key `<detector>|<reid>|<label>`. An entry also has the study, the selected trial and the metrics on train, val and test.

## Rules of the modifications

The docstrings of the two libraries define each rule. This table gives the name of a rule in the paper (Table 2) and its parameters in the entries file.

| Rule | Parameters |
|---|---|
| **`uncert`** (`detector_uncertainty_lib.py`), switch `uncert_enable` | |
| Uncertainty cost | `unc_w_u` |
| Uncertainty veto | `unc_wu_le` |
| Uncertain Kalman update | `unc_kR` |
| Appearance freeze | `unc_u_g` |
| Narrow-box hold | `unc_u_a`, `unc_a_q`, `unc_a_hold`, `unc_a_keep`, `unc_a_vy0` |
| Shape reset | `unc_sr_*` |
| Fragment merge | `unc_fm_*` |
| Lost-track block | `unc_u_react` |
| Start block | `unc_u_birth` |
| Direction block | `unc_dir_*` |
| Bottom-edge block | `unc_y2_dn`, `unc_y2_dn_lost` |
| Penalty relief | `unc_nb_u` |
| Hidden corridor | `unc_hid_*` |
| Lost-track output | `unc_mode`, `unc_b_max` |
| Overlap re-check | `unc_chk_*` |
| Duplicate end | `unc_dup_*` |
| **`edge`** (`edge_reuse_lib.py`), switch `edge_enable` | |
| Take-over guard | `edge_to_vmin`, `edge_to_rup`, `edge_to_von`, `edge_to_ydn`, `edge_to_yup` |
| Inner-edge test | `edge_ij_fr` |
| Exit memory | `edge_to_gmem_n` |
| End rule | constant `END_VIS` |
| Front hold | `edge_fh_*` |
| Reverse hold | `edge_rh_nmax` |

Each rule has an off value. With all rules off, the tracks equal those of TrackTrack byte by byte, and no rule reads a later frame:

```bash
python scripts/analysis/check_modifications.py --off --causal
```

`uncert` needs ReID embeddings. The guard of the shape reset and the overlap re-check also read the embeddings of the second appearance model.

**Another camera.** The rules use the image border, the history of the tracks and the boxes, and no fact of this scene. They assume a static camera that looks across a channel. The limits in pixels per frame hold for a width of 1920 pixels and 25 frames per second, and the code scales them to the sequence. The parameter values are tuned on this camera.

## BoxMOT trackers

`scripts/boxmot_lib.py` runs nine trackers of [BoxMOT](https://github.com/mikel-brostrom/boxmot) from the submodule `boxmot/`, a fork of `v26.0.0`. Each tracker has a file `scripts/<tracker>_lib.py` with its default values (`DEFAULTS`) and its search space (`SPACE`, `suggest`), a runner `scripts/tracking/run_<tracker>.py` and a tuner `scripts/tuning/tune_<tracker>.py`. `BOXMOT26_PARAMS` in `scripts/tracker_params.py` holds the selected values, each with the default of BoxMOT beside it.

The fork restores the CLIP-ReID backbone and turns fixed values into parameters, so that the search can change them. Each new parameter has the original value as its default.

| Tracker | ReID | New parameters of the fork |
|---|---|---|
| ByteTrack | no | `new_track_thresh`, `fuse_second_associate`, `motion_fusion_gate_scale` |
| OC-SORT | no | `byte_iou_threshold`, `ocr_iou_threshold`, `motion_fusion_gate_scale`, `oru` |
| SFSORT | no | `match_th_first_max`, `bbsi_shape_weight`, `bbsi_center_weight`, `first_iou_only`, `second_iou_only`, `fuse_second_associate` |
| BoT-SORT | yes | `fuse_second_associate`, `motion_fusion_gate_scale` |
| Deep OC-SORT | yes | `motion_fusion_gate_scale`, `ocr_iou_threshold`, `emb_geometry_gate`, `oru`, `oru_max_obs`, `r_size_scale`, `q_area_velocity` |
| Hybrid-SORT | yes | `tcm_first_step_weight`, `ocr_iou_threshold`, `motion_fusion_gate_scale`, `oru` |
| StrongSORT | yes | `motion_fusion_gate_scale`, `output_coast_frames` |
| BoostTrack | yes | `dlo_threshold_slope`, `mhd_softmax_temp`, `mhd_limit`, `soft_biou_det_scale`, `soft_biou_track_scale`, `motion_fusion_gate_scale` |
| OccluBoost | yes | `r_size_scale` and those of BoostTrack |

Camera-motion compensation is off in all nine trackers. BoostTrack and OccluBoost drop output boxes that are wider than 1.6 times their height, a filter for pedestrians; the search can raise this limit to 100.
