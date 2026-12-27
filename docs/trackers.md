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

`scripts/tracktrack_lib.py` runs the submodule `TrackTrack/`, a fork of the [public implementation](https://github.com/kamkyu94/TrackTrack). Its docstring and Appendix D.1 of the paper list the differences from the published tracker. The fork makes the tracker importable, reads nine fixed constants from the parameters, and has a switch for camera-motion compensation, which is off here. The default of each constant is the published value.

The parameters of a run are one entry of `results/optuna/tracktrack_unlocked_entries.json`, with the key `<detector>|<reid>|<label>`. An entry also has the study, the selected trial and the metrics on train, val and test.

Section 4.1 of the paper describes the tracker. Three points in full:

- **Overlap distance.** It is 1 minus the product of the IoU and the IoU of the vertical extents of the box and the prediction (the length in y that they share, divided by the length that they cover together).
- **Start of a track.** A high-confidence box that no track took starts a New track when its score is above `init_thr`, unless its IoU is above `tai_thr` with a track that is New or Tracked in this frame, or with a free box of higher score that this test has not already excluded.
- **Output.** A box of 100 square pixels or less writes no row (`min_box_area`, as in the public implementation).

**Table S.1: parameters, TrackTrack.**

Ours: with both modifications. Base: without them. Both on RF-DETR boxes with real ReID.

| Symbol | Code key | Meaning | Ours | Base |
|---|---|---|---:|---:|
| τ_d | `det_thr` | Score above which a box is a high-confidence box (score). | 0.6625 | 0.6381 |
| -- | `w_iou` | Weight of the overlap distance in the cost. | 0.2154 | 0.2629 |
| -- | `w_cos` | Weight of the appearance distance in the cost. | 0.7846 | 0.7371 |
| -- | `w_conf` | Weight of the score-trend distance in the cost. | 0.0818 | 0.2666 |
| -- | `w_angle` | Weight of the direction-of-motion distance in the cost. | 0.2269 | 0.3865 |
| τ_p | `penalty_p` | Cost added for a low-confidence box (cost units). | 0.4996 | 0.5995 |
| τ_g | `iou_gate` | A pair whose IoU with the predicted box is at or below this has cost 1 (IoU). | 0.0309 | 0.0301 |
| τ_m | `match_thr` | Match limit of the first round (cost units). | 0.9256 | 0.9324 |
| -- | `reduce_step` | Decrease of the match limit after each round (cost units). | 0.1855 | 0.0495 |
| α | `feat_alpha` | Base rate of the appearance memory. | 0.5574 | 0.9556 |
| n_min | `min_len` | Number of boxes after which a New track becomes Tracked (boxes). | 3 | 2 |
| n_lost | `max_time_lost` | Frames for which a Lost track is kept before it ends (frames). | 83 | 149 |
| -- | `tai_thr` | Overlap limit of the track start (IoU). | 0.7419 | 0.3059 |
| -- | `init_thr` | Score above which a box can start a track; below τ_d in both runs, so it excludes no box (score). | 0.4370 | 0.3242 |
| -- | `delta_t` | Look-back of the direction of motion (frames). | 4 | 6 |
| -- | `kf_std_pos` | Noise factor of the Kalman filter for position and size (share of the box size). | 0.2682 | 0.1136 |
| -- | `kf_std_vel` | Noise factor of the Kalman filter for the speeds (share of the box size per frame). | 0.0016 | 0.0015 |

## Rules of the modifications

This section is the supplementary material of the paper: the full form of each rule, all parameters and the fixed constants. The names of the rules are those of Table 2 of the paper. The rules of `uncert` are in `scripts/detector_uncertainty_lib.py`, those of `edge` in `scripts/edge_reuse_lib.py`, and `UncertTracker` in `scripts/tracktrack_lib.py` calls them. The values in the text are those of the run of the paper with both modifications on RF-DETR boxes with real ReID (label `edge-uncert-unlocked`). Another input has other values, and a rule can be off there.

**Terms**

- The **prediction** of a track is the box that its Kalman filter predicts for the frame. Predicted width, height, center and speed belong to it.
- **u** is the uncertainty of a box: 1 minus the IoU with its GT box that the estimator predicts.
- A **high box** is a high-confidence box (score above `det_thr`), and a **low box** is any other box. A **free** box is one that no track took.
- The **overlap limit** is `iou_gate`, and the **match limit** is `match_thr`. The first stage matches the Tracked and Lost tracks with all boxes, and the second stage matches the New tracks with the high boxes that are left.
- To **block** a pair is to set its cost to 1, so that it cannot match in the first stage.
- A track **moves** when its predicted horizontal speed is at least `DIR_VMIN` = 0.5 pixels per frame. Its **front edge** is then the side of a box in the direction of motion.
- A **nearer** track has a lower bottom edge in the image.

**Order in a frame.** (1) u of each box. (2) Kalman prediction. (3) Fragment merge. (4) First stage: the shape reset changes the overlap of its pairs, the uncertainty cost and the penalty relief change the cost, the Lost-track, direction and bottom-edge blocks block pairs, the hidden corridor opens pairs, the front hold blocks every pair of a track whose exit frame is reached, and then the take-over guard, the inner-edge test and the exit memory block pairs that can still match. (5) Uncertainty veto. (6) Front hold (its other steps), then reverse hold. (7) Overlap re-check. (8) For each match: the narrow-box hold; without a hold, the Kalman update and the appearance freeze, and then the shape reset. (9) For each track without a box: mark of the hidden corridor, end rule. (10) Second stage, with the uncertainty cost. (11) Duplicate end and the end of old Lost tracks. (12) Start of new tracks, with the start block. (13) Output, with the Lost-track output.

**A frame without any box.** There is no matching. Every Tracked track becomes Lost, also a track that a rule held, and the New tracks end. The Lost-track output and the end of old Lost tracks act as in other frames. The front hold and the reverse hold do not act, and such a frame neither stops them nor counts for their length. The stored memories of the overlap re-check are deleted.

### `uncert`: the uncertainty

The estimator reads 32 features of a box. Ten describe the box in its frame, and 22 compare it with a history of the output rows that the tracker wrote from a box in earlier frames. The docstring of `detector_uncertainty_lib.py` lists them. No feature reads the pixels of the image; four compare the ReID embedding of the box with the stored appearance of tracks. None reads a later frame. The history features count in frames (constants `ALIVE` to `KEEP` of Table S.5); one feature, the speed of the history, is per second and uses the frame rate of the sequence. The model is gradient-boosted trees (300 trees of depth 4, learning rate 0.05), and [`estimator_reid_report.md`](../results/uncert/models/estimator_reid_report.md) compares the eleven candidates.

### `uncert`: less weight for a doubtful box

**Uncertainty cost** (`unc_w_u`). `unc_w_u` · u is added to the cost of each pair, in both stages, before the cost is limited to 1.

**Uncertainty veto** (`unc_wu_le`). The first stage runs a second time without the term `unc_w_u` · u. The pairs that `edge` blocked in the first run stay blocked. The veto looks at each Tracked track that moves and that takes a different box in the two runs. The error of a box is the distance of its front edge from that of the prediction, in predicted widths. When the error of the box with the term is larger than that of the box without it by more than `unc_wu_le` for at least one track, all matches of the first stage come from the run without the term.

**Kalman update** (`unc_kR`). The measurement noise of a matched box is (1 − score) · (1 + `unc_kR` · u) · R₀, in place of (1 − score) · R₀ (Eq. 2 of the paper).

**Appearance freeze** (`unc_u_g`). When u ≤ `unc_u_g`, the appearance memory e becomes β · e + (1 − β) · f, normalized, with β = `feat_alpha` + (1 − `feat_alpha`) · u, where f is the embedding of the box (Eq. 3). When u is higher, the memory does not change. Each track has a second memory for the second appearance model, with the same update.

### `uncert`: a box whose shape does not fit the track

**Narrow-box hold** (`unc_a_q`, `unc_u_a`, `unc_a_hold`, `unc_a_keep`, `unc_a_vy0`). A box is narrow when its width is below `unc_a_q` times the predicted width. The hold acts when a Tracked track matches a narrow box with u > `unc_u_a`. The track does not take the box: it gets no Kalman update, keeps its predicted box with a constant size, stays Tracked, and writes the predicted box, clipped to the image. There are two cases. The first frame of the hold decides between them:

- *First case.* The hold goes on while the matched box is narrow and has u > `unc_u_a`. After `unc_a_hold` held frames in a row, the track takes the box. The refused box counts as taken: it matches no New track and starts no track.
- *Second case.* When the hold starts, another box of the frame is not narrow, has u ≤ `unc_u_a`, and has an IoU of at least `unc_a_keep` with the prediction. The hold then goes on for as long as the matched box is narrow, whatever its u, with no limit on the number of frames. The refused box is free, so a high box can match a New track or start a track. With `unc_a_vy0`, the vertical speed of the track is set to 0 in each held frame.

A matched pair of the shape reset is never held, and it ends a hold that is on.

**Shape reset** (`unc_sr_u`, `unc_sr_x`, `unc_sr_h`, `unc_sr_reid_m2`). It acts on the pair of a Tracked or Lost track and a box when all of these hold:

- u < `unc_sr_u`;
- the overlap in x is at least `unc_sr_x`: the length that the box and the prediction share, divided by the length that they cover together;
- the smaller height is below `unc_sr_h` times the larger one;
- the bottom edges differ by at most `SR_BOTTOM` = 0.15 of the smaller height.

For such a pair, the overlap in x takes the place of the IoU in the overlap limit, and the overlap distance is 1 minus the overlap in x, without the factor of the vertical extents. When the pair matches, the track gets the normal update, and then its height and vertical center are set to those of the box and the speed of its height to 0. A *guard* on the second appearance model takes a pair out of the rule, so that it is an ordinary pair: it does so when the similarity of the box to the second memory of another Tracked or Lost track is higher than that to the track of the pair by more than `unc_sr_reid_m2`.

**Fragment merge** (`unc_fm_fit`, `unc_fm_margin`, `unc_fm_low`). Before the first stage, two boxes become their union box when all of these hold for a Tracked track:

- at least one of the two is a high box (with `unc_fm_low` off: both);
- their rows overlap by at least `FM_ROWS` = 0.7 of the smaller height, and the horizontal gap between them is at most `FM_GAP` = 0.1 of the width of the union;
- the IoU of the union with the prediction is at least `unc_fm_fit`, and at least `unc_fm_margin` higher than that of the better part;
- neither part has an IoU above the overlap limit with the prediction of another track (Tracked, Lost or New).

A track takes the pair whose union has the highest IoU, and a pair of two high boxes comes before a pair with a low box. A box is part of one pair at most. The part with the higher score gets the union box and keeps its score, u and embedding. The other part leaves the frame.

### `uncert`: a box for the wrong track

**Lost-track block** (`unc_u_react`). Blocks the pair of a Lost track and a box with u > `unc_u_react`.

**Start block** (`unc_u_birth`). A box with u > `unc_u_birth` starts no track when at least `BIRTH_INSIDE` = 0.8 of its area lies inside the box of one Tracked or Lost track.

**Direction block** (`unc_dir_dc`, `unc_dir_le`). A box lies behind a track that moves when its center is on the side opposite to the motion, at least `unc_dir_dc` predicted widths from the predicted center.

- *Low box.* The rule blocks the pair of a Tracked or Lost track that moves and a low box behind it.
- *High box.* The rule blocks the pair of a Tracked track that moves and a high box j behind it when another high box k exists that has an IoU above the overlap limit with the prediction, is not wider than the prediction, has no IoU above the overlap limit with another track (a hidden Lost track does not count), and fits the front edge about as well or better: the front-edge error of j minus that of k, in predicted widths, is above `unc_dir_le`. The selected value is negative, so j is blocked unless its error is smaller than that of each such k by at least 0.135 predicted widths.

**Bottom-edge block** (`unc_y2_dn`, `unc_y2_dn_lost`). Blocks a pair when the bottom edge of the box is lower than the predicted one by at least `unc_y2_dn` (Tracked track) or `unc_y2_dn_lost` (Lost track) predicted heights.

**Penalty relief** (`unc_nb_u`). A low box with u < `unc_nb_u` does not pay `penalty_p` for a Tracked track when both of these hold:

- at least one high box has an IoU above the overlap limit with the prediction, and each such box has a higher IoU with the prediction of another Tracked track;
- the low box fits the prediction better than every high box of the frame. The measure is the largest distance of its four sides from those of the prediction, in predicted widths (left, right) or predicted heights (top, bottom).

### `uncert`: no box, a hidden vessel

**Hidden corridor** (`unc_hid_kv`, `unc_hid_cover`, `unc_hid_life`).

- *Mark.* When a Tracked track finds no box in the first stage, it becomes Lost. It is marked as hidden when the box of a nearer Tracked track overlaps its prediction, or when the matched box of any other Tracked track covers at least `unc_hid_cover` of the area of its prediction. The box of a nearer Tracked track is the box that it matched in this frame, also a narrow box that it refused, or its prediction when it matched none. A track that the front hold or the reverse hold holds does not become Lost and gets no mark. A frame without any box sets no mark. The mark stays until the track matches.
- *Corridor.* A box lies in the corridor of a hidden Lost track when its center is at most (`HID_BASE` + `unc_hid_kv` · Δt) · w from the predicted center in x (Eq. 4), its rows overlap those of the prediction by at least `HID_ROWS` = 0.5 of the smaller height, and it has no IoU above the overlap limit with the prediction of another track (Tracked, Lost or New). `HID_BASE` is 0.5, Δt is the number of frames since the track was last matched or held, and w is the width of its box then. Such a pair passes the overlap limit. Its cost does not change, so it must still be below the match limit, and the blocks still apply.
- *Life.* A hidden Lost track ends after more than `unc_hid_life` · `max_time_lost` frames (237 here), another Lost track after more than `max_time_lost` (83).

**Lost-track output** (`unc_mode` = "b", `unc_b_max`). A Lost track writes its predicted box in the first `unc_b_max` frames after its last match or hold, when this box lies fully inside the image.

### `uncert`: mixed or doubled tracks

**Overlap re-check** (`unc_chk_iou`, `unc_chk_n`, `unc_chk_m`, `unc_chk_live`, `unc_chk_m2`). It acts on two tracks whose matched boxes have an IoU of at least `unc_chk_iou`. In the first frame of the overlap, the rule stores the appearance memories of both tracks, for both appearance models. The *margin* of an exchange is the sum of the two similarities (memory and box) with the boxes exchanged, minus the same sum with the boxes as matched. A frame counts when one of these holds:

- with the stored memories of the first model, the margin is above `unc_chk_m`, and with its present memories, the margin is at least −`unc_chk_live`;
- the mean of the margins of the two models, both with the stored memories, is above `unc_chk_m2`.

After `unc_chk_n` such frames in a row, the two tracks exchange their boxes of this frame, and the count starts again. Earlier output rows do not change. The exchange does not test the overlap limit, the match limit or a block. When the two tracks are not both matched, or the IoU of their boxes falls below `unc_chk_iou`, the stored memories are deleted.

**Duplicate end** (`unc_dup_n`, `unc_dup_win`, `unc_dup_in`, `unc_dup_side`, `unc_dup_hr`, `unc_dup_edge`). It acts on two Tracked tracks that both took a box or were held in this frame. The boxes compared are those of their Kalman filters after this frame, not the boxes of the detector. They are nested when at least `unc_dup_in` of the area of the smaller box lies inside the larger one, the left, right and bottom edges differ by at most `unc_dup_side` of the width or height of the larger box, the smaller box is at most `unc_dup_hr` as high as the larger one, and neither box is within `unc_dup_edge` of the image width of the left or right border. When the boxes are nested in this frame and in at least `unc_dup_n` of the last `unc_dup_win` frames, this one included, the younger track ends.

**Table S.2: parameters, `uncert`, rules that read the uncertainty.**

| Symbol | Code key | Meaning | Value |
|---|---|---|---|
| λ_u | `unc_w_u` | Weight of the uncertainty in the cost. | 0.2241 |
| -- | `unc_wu_le` | Margin of the uncertainty veto (predicted widths). | 0.1100 |
| κ | `unc_kR` | Gain of the uncertainty in the Kalman update. | 12.0299 |
| θ_mem | `unc_u_g` | Uncertainty above which the appearance memory stays unchanged (uncertainty in [0, 1]). | 0.2694 |
| θ_lost | `unc_u_react` | Uncertainty above which a Lost track cannot take the box (uncertainty in [0, 1]). | 0.8418 |
| θ_start | `unc_u_birth` | Uncertainty above which a box inside a track starts no track (uncertainty in [0, 1]). | 0.6259 |
| θ_nar | `unc_u_a` | Uncertainty above which a narrow box is refused (uncertainty in [0, 1]). | 0.2665 |
| q_nar | `unc_a_q` | A box is narrow when its width is below this share of the predicted width (share). | 0.8730 |
| n_nar | `unc_a_hold` | Frames after which a held track takes the narrow box, first case of the hold (frames). | 5 |
| -- | `unc_a_keep` | Narrow-box hold, second case: least IoU of another box with the predicted box (IoU). | 0.4188 |
| -- | `unc_a_vy0` | Narrow-box hold, second case: sets the vertical speed of the track to zero (switch). | on |
| -- | `unc_sr_u` | Uncertainty below which a shape reset is allowed (uncertainty in [0, 1]). | 0.3642 |
| -- | `unc_sr_x` | Shape reset: least horizontal overlap of the box and the predicted box (share of their joint extent). | 0.6787 |
| -- | `unc_sr_h` | Shape reset: ratio of the smaller to the larger height below which the heights differ (ratio). | 0.5215 |
| -- | `unc_sr_reid_m2` | Shape reset: margin of its guard on the similarity of the second appearance model (cosine similarity). | 0.2800 |
| θ_rel | `unc_nb_u` | Uncertainty below which the penalty relief is allowed (uncertainty in [0, 1]). | 0.5484 |

**Table S.3: parameters, `uncert`, rules that do not read the uncertainty.**

| Symbol | Code key | Meaning | Value |
|---|---|---|---|
| -- | `unc_fm_fit` | Least IoU of the merged box with the predicted box (IoU). | 0.9168 |
| -- | `unc_fm_margin` | Least IoU gain of the merged box over each of its parts (IoU). | 0.2500 |
| -- | `unc_dir_dc` | Least center offset against the motion for the direction block (predicted widths). | 0.0503 |
| -- | `unc_fm_low` | Fragment merge: the second part box may be a low-confidence box (switch). | on |
| -- | `unc_dir_le` | Direction block: limit on the front-edge error of a high box behind the track minus that of another high box, which overlaps this prediction and no other track (predicted widths). | -0.1354 |
| -- | `unc_y2_dn` | Least drop of the bottom edge below the prediction, Tracked track (predicted heights). | 0.5500 |
| -- | `unc_y2_dn_lost` | Least drop of the bottom edge below the prediction, Lost track (predicted heights). | 0.5500 |
| k_v | `unc_hid_kv` | Growth of the hidden corridor per frame (box widths per frame). | 0.0383 |
| c_hid | `unc_hid_cover` | Share of the predicted box that a box of another track must cover to mark the track hidden (area share). | 0.2749 |
| ℓ_hid | `unc_hid_life` | Factor on the maximum lost time of a hidden track. | 2.8580 |
| -- | `unc_chk_iou` | Least IoU of two matched boxes for the overlap re-check (IoU). | 0.3000 |
| -- | `unc_chk_n` | Frames in a row after which two tracks exchange their boxes (frames). | 5 |
| -- | `unc_chk_m` | Overlap re-check: least appearance margin of an exchange, first appearance model (cosine similarity). | 0.0120 |
| -- | `unc_chk_live` | Overlap re-check: tolerance on the same margin with the present appearance memories (cosine similarity). | 0.0200 |
| -- | `unc_chk_m2` | Overlap re-check: least mean margin of both appearance models (cosine similarity). | 0.2000 |
| -- | `unc_dup_n` | Frames, within the window, in which a nested pair of tracks counts as a duplicate (frames). | 18 |
| -- | `unc_dup_win` | Length of the window of the duplicate end (frames). | 231 |
| -- | `unc_dup_in` | Duplicate end: least share of the smaller box inside the larger box (area share). | 0.5102 |
| -- | `unc_dup_side` | Duplicate end: largest difference of the side edges and of the bottom edges (share of the larger box). | 0.1446 |
| -- | `unc_dup_hr` | Duplicate end: largest height of the smaller box (share of the height of the larger box). | 0.8593 |
| -- | `unc_dup_edge` | Duplicate end: least distance of both boxes from the left and right image border (share of the image width). | 0.0387 |
| n_out | `unc_b_max` | Frames for which a Lost track writes its predicted box (frames). | 2 |

### `edge`: the state of an exit

Each track has a record of the last `NLONG` = 30 boxes that it took. A union box of the fragment merge enters the record, and a predicted box of a hold does not. A separate list holds the widths of the last `NWU` = 50 boxes that it took and that touch no border, so it can reach further back than the record. A box touches the left border when its left side is at most `CUT_PX` = 2 pixels from it, and the right border in the same way. In a frame, the record holds earlier frames only, and each rule needs at least `MIN_REC` = 3 boxes in it. For the border that a box touches:

- **Inner edge**: the side away from the border. A least-squares line through the inner edges of the last `NREF` = 10 boxes gives its position in the frame.
- **Exit speed**: the slope of this line toward the border, in pixels per frame. A track **exits** at the border when the exit speed is at least `edge_to_vmin`.
- **Full width**: the median of the widths in this list.
- **Visible share**: the distance of the inner edge from the border, divided by the full width.
- **Height ratio**: the height of the box divided by the 90th percentile of the heights in the record.
- **Bottom-edge jump**: the bottom edge of the box minus the value of a least-squares line through all bottom edges in the record, divided by the median height of the last `NREF` boxes. It is positive when the box is lower in the image.

A track that took no box clear of the borders has no full width and no visible share. Only the height test acts on it, in the take-over guard and in the exit memory.

The take-over guard, the inner-edge test and the exit memory act in the first stage on a Tracked or Lost track and a box that touches a border. They block only a pair that could match: it passes the overlap limit, its cost is below the match limit, and no other rule blocks it. Another track can take the blocked box in the first stage. When none does, a high box can match a New track or start a track.

### `edge`: the rules

**Take-over guard** (`edge_to_vmin`, `edge_to_rup`, `edge_to_von`, `edge_to_ydn`, `edge_to_yup`). Blocks the pair of a track that exits at the border of the box when one of two tests holds (Eq. 5):

- *Height test*: the height ratio is at least `edge_to_rup`.
- *Bottom-edge test*: the visible share is at most `edge_to_von`, and the bottom-edge jump is at least `edge_to_ydn` or at most −`edge_to_yup`.

**Inner-edge test** (`edge_ij_fr`). Acts on a pair that the guard does not select, of a track that exits at the border of the box, with a visible share of at most 1. Blocks the pair when the inner edge of the box lies farther inside the image by at least `edge_ij_fr` full widths, both from the inner edge of the track in this frame (the line) and from the one inner edge of its last `NREF` boxes that lies nearest to the border.

**Exit memory** (`edge_to_gmem_n`). Acts on a track whose exit speed is now below `edge_to_vmin`, for example after it took a merged box. Blocks the pair when the height ratio is at least `edge_to_rup` and the exit speed was at least `edge_to_vmin` in some run of `NREF` consecutive boxes among the last `edge_to_gmem_n` boxes of the record.

**End rule** (constant `END_VIS`). When the bottom-edge test blocks a pair of a track with a visible share between 0 and `END_VIS` = 0.3, the track is marked for this frame. A marked track that takes no box ends, in place of becoming or staying Lost. The height test, the inner-edge test and the exit memory set no mark.

**Holds of `edge`.** The two rules below hold a track in the same way. The track keeps its state and its predicted box, with the speed of its size (the narrow-box hold keeps the size constant), and gets no Kalman update. A held Tracked track writes its predicted box, clipped to the image. A held Lost track writes a row only through the Lost-track output.

**Front hold** (`edge_fh_vmax`, `edge_fh_cov`, `edge_fh_nmax`). One box can cover an exiting vessel and a nearer vessel in front of it. A hold starts when

- track i takes a box at a border, exits there, has a visible share of at most `edge_fh_vmax`, and is not already the exiting track of a front hold;
- track k takes no box, is Tracked, and took a box or was held in the previous frame;
- the box covers at least `edge_fh_cov` of the area of the prediction of k, and the predicted bottom edge of k is lower than the bottom-edge line of i.

Track k is then held. The *exit frame* of i is set once: the present frame plus max(visible share, 0) · full width / exit speed. The hold stops when k takes a box, when i takes none, when one of the two tracks is gone, or after `edge_fh_nmax` frames. After such a stop at `edge_fh_nmax`, a new hold of the same two tracks can start in the same frame, with a new exit frame, when the conditions still hold. So `edge_fh_nmax` limits one hold and not the total time. In the first frame at or after the exit frame, every pair of i is blocked, i ends, and the hold stops. So k can take the box in this frame.

**Reverse hold** (`edge_rh_nmax`). When the track of an entering vessel takes the common box of both vessels, the end rule can end the exiting track while its vessel is still visible. The end rule therefore waits: a marked track that takes no box is held when another track took a box in this frame that meets the bottom-edge test for it, and its exit speed is above 0. The exit frame of the track is computed as in the front hold, but no pair of the track is blocked at that frame. In each later frame, the track can take a box: the hold then stops, the track goes on, and a later hold is possible. When it takes none, it is held again, or it ends when its exit frame is reached or when it was held for `edge_rh_nmax` frames. A track that ends through a front hold gets no reverse hold.

**Table S.4: parameters, `edge`.**

| Symbol | Code key | Meaning | Value |
|---|---|---|---:|
| v_min | `edge_to_vmin` | Least exit speed of an exiting track (pixels per frame). | 1.5000 |
| ρ_max | `edge_to_rup` | Height-ratio limit of the guard (ratio to the 90th-percentile box height). | 1.6200 |
| φ_late | `edge_to_von` | Visible share at or below which the bottom-edge test acts (full widths). | 0.3000 |
| δ_dn | `edge_to_ydn` | Limit of the bottom-edge jump downward (median box heights). | 0.1000 |
| δ_up | `edge_to_yup` | Limit of the bottom-edge jump upward (median box heights). | 0.1100 |
| -- | `edge_ij_fr` | Limit of the inner-edge test (full widths). | 0.2000 |
| -- | `edge_to_gmem_n` | Number of recent boxes that the exit memory searches (boxes). | 22 |
| φ_end | `END_VIS` | Visible share at or below which the end rule ends a track (full widths); fixed, not searched. | 0.3000 |
| -- | `edge_fh_vmax` | Visible share of the exiting track at or below which a front hold can start (full widths). | 0.3000 |
| -- | `edge_fh_cov` | Share of the predicted box of the nearer track that the box must cover (area share). | 0.9000 |
| -- | `edge_fh_nmax` | Maximum length of one front hold (frames). | 60 |
| -- | `edge_rh_nmax` | Maximum length of one reverse hold (frames). | 2 |

### Fixed constants

No search varies these values.

**Table S.5: fixed constants of the two modifications.**

| Code name | Meaning | Value |
|---|---|---:|
| `ALIVE` | uncert, estimator: a track of the history is a candidate while fewer frames than this have passed since its last output row. | 100 |
| `VEL_WIN` | uncert, estimator: frames used for the speed of a track of the history. | 10 |
| `SIZE_WIN` | uncert, estimator: frames used for the size and score features. | 50 |
| `KEEP` | uncert, estimator: output rows kept for each track of the history. | 100 |
| `MATCH_IOU` | uncert, estimator: least IoU at which an output row is assigned to a box of its frame. | 0.5000 |
| `GALLERY_ALPHA` | uncert, estimator: rate of the appearance that the history keeps for each track. | 0.9000 |
| `BIRTH_INSIDE` | Start block: least share of the box that lies inside the box of a track. | 0.8000 |
| `SR_BOTTOM` | Shape reset: largest difference of the bottom edges (share of the smaller height). | 0.1500 |
| `HID_ROWS` | Hidden corridor: least vertical overlap of the box and the predicted box (share of the smaller height). | 0.5000 |
| `HID_BASE` | Hidden corridor: half-width at the loss (share of the width of the last box). | 0.5000 |
| `FM_ROWS` | Fragment merge: least vertical overlap of the two part boxes (share of the smaller height). | 0.7000 |
| `FM_GAP` | Fragment merge: largest horizontal gap of the two part boxes (share of the width of the union box). | 0.1000 |
| `DIR_VMIN` | Direction block and uncertainty veto: least horizontal speed of a moving track (pixels per frame). | 0.5000 |
| `CUT_PX` | edge: distance from the left or right image border within which a box touches it (pixels). | 2.0000 |
| `NLONG` | edge: boxes in the record of a track. | 30 |
| `NREF` | edge: recent boxes for the inner-edge line, the median height, the second reference of the inner-edge test and each run of the exit memory. | 10 |
| `NWU` | edge: boxes that touch no border, kept for the full width. | 50 |
| `MIN_REC` | edge: boxes that a record needs before a rule reads it. | 3 |
| `END_VIS` | edge: visible share φ_end of the end rule (full widths). | 0.3000 |

### Switches, and rules that are off

`uncert_enable` and `edge_enable` switch the modifications on. The search space of both modifications has 98 variables: the 16 parameters of TrackTrack (`w_iou` is 1 − `w_cos`), 49 parameters of `uncert` and `edge` in Tables S.2 to S.4, and 33 more, which are the switches and the parameters of the rules that are off:

- **On in the selected configuration**: `uncert_enable`, `unc_mode` = "b" (Lost-track output), `unc_sr_enable`, `unc_sr_reid_m2_on`, `unc_dir_on`, `unc_dir_le_on`, `unc_nb_on`, `unc_y2_dn_on`, `unc_y2_dn_lost_on`, `unc_fm_enable`, `unc_chk_enable`, `unc_chk_live_on`, `unc_chk_m2_on`, `unc_wu_le_on`, `unc_a_keep_on`, `unc_hid_enable`, `unc_hid_cover_on`, `unc_hid_life_on`, `unc_dup_on`, `edge_enable`, `edge_to_yup_on`, `edge_fh_on`, `edge_ij_fr_on`, `edge_rh_on`, `edge_to_gmem_on`. A name that ends with `_on` exists only in the search: the entries file then has the parameter, or not.
- **On without effect**: `unc_sr_reid_guard`, a guard of the shape reset on the first appearance model. The guard on the second model (`unc_sr_reid_m2`) replaces it.
- **Off**: `unc_w_u_gate`, a variant of the uncertainty cost that adds the term only to the cost that the match limit tests, not to the choice of the best pair. It leaves the penalty relief out of that choice too. `unc_am_enable` (`unc_am_q`, `unc_am_n`, `unc_am_u`), the state reset at a loss: a track that becomes Lost gets its Kalman state from its last reliable boxes. `unc_exit_enable` (`unc_exit_frac`), the exit end: a Lost or held track ends when more than `unc_exit_frac` of the width of its predicted box is outside the left or right border.

Not searched: `unc_source` = "est" (u from the estimator), `unc_gal_enable` = on (appearance freeze) and `unc_hid_ymin` = 0 (the least difference of the bottom edges that makes a track nearer). The docstring of `scripts/tuning/tune_unlocked.py` lists the search space. The ranges are in `OWN_RANGES` there, in `UNCERT_SEARCH`, `UNCERT_V3_SEARCH` and `EDGE_SEARCH` of the two libraries, and in `SEARCH_SPACE` of `tracktrack_lib.py`.

With all rules off, the tracks equal those of TrackTrack byte by byte, and no rule reads a later frame:

```bash
python scripts/analysis/check_modifications.py --off --causal
```

`uncert` needs ReID embeddings. The guard of the shape reset and the overlap re-check also read the embeddings of the second appearance model. `python scripts/analysis/rule_counts.py` counts how often each rule acts (Table 2 of the paper).

**Another camera.** The rules use the image border, the history of the tracks and the boxes, and no fact of this scene. They assume a static camera that looks across a channel. The two limits in pixels per frame, `edge_to_vmin` and `DIR_VMIN`, hold for a width of 1920 pixels and 25 frames per second, and the code scales them to the sequence. The border margin of 2 pixels and all limits in frames or boxes are not scaled. The parameter values are tuned on this camera.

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
