"""
tracktrack_lib.py
-----------------
Runs TrackTrack (Shim et al., "Focusing on Tracks for Online Multi-Object Tracking", CVPR 2025,
https://github.com/kamkyu94/TrackTrack) on the cached detections of one sequence, with or without the two modifications of
the paper. The tracker is the ``TrackTrack`` submodule, a fork that reads its fixed constants from the parameters.

Differences from the published tracker
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
* The compensation of camera motion is off (``cmc_enabled``), because the camera is static.
* The output filter for wide boxes (width/height > 1.6) is off: it is made for pedestrians, and vessels are wide.
* The appearance embeddings come from the cache of ``reid_embedding_cache.py``, normalized to unit length, and not from
  the FastReID model of the authors. Without ReID (``reid`` "none"), the appearance term is off and its weight goes to the
  IoU term.
* The third detection group of TrackTrack holds the boxes that a non-maximum suppression removed. RF-DETR has no such
  step, so the group is empty here. ``det_superset_file`` gives these boxes for a detector that has them.
* The offline steps of the authors (AFLink, interpolation) are not used: each tracker of the paper runs online.

The fork reads nine constants from the parameters that the published code fixes: the weights of the four cost terms
(``w_iou``, ``w_cos``, ``w_conf``, ``w_angle``), the IoU gate (``iou_gate``), the number of frames for the corner velocity
(``delta_t``), the rate of the track appearance (``feat_alpha``), and the two noise weights of the Kalman filter
(``kf_std_pos``, ``kf_std_vel``). ``DEFAULT_PARAMS`` holds the published values, and the searched values are in
``results/optuna/tracktrack_unlocked_entries.json``.

The two modifications
~~~~~~~~~~~~~~~~~~~~~
``UncertTracker`` adds the rules of ``uncert`` (``detector_uncertainty_lib.py``) and of ``edge`` (``edge_reuse_lib.py``) to the
published ``Tracker.update``, ``init_tracks`` and ``update_without_detections``. The two libraries hold the rules, and this
module calls them at these points of a frame:

  1. the uncertainty u of each detection (``UncertCore.frame_u``),
  2. after the Kalman prediction: the fragment merge,
  3. before the first association stage: the pairs of the shape reset, the added cost (uncertainty cost, penalty relief),
     the blocked pairs (Lost-track block, direction block, bottom-edge block, and the tests of ``edge``), and the pairs of
     the hidden corridor,
  4. in the assignment (``_uncert_assignment``): these inputs change the cost matrix,
  5. after the first stage: the uncertainty veto, the front hold and the reverse hold, and the overlap re-check,
  6. for each match: the Kalman update with u, the appearance freeze, the shape reset and the narrow-box hold,
  7. for each unmatched track: the mark of the hidden corridor, the end rule and the state reset at a loss,
  8. at the end: the exit end, the duplicate end, the start block and the Lost-track output.

``uncert_enable`` and ``edge_enable`` in the parameters switch the modifications on. ``edge`` alone runs with the neutral
configuration of ``uncert``. With each rule off, the tracks equal those of the published tracker byte by byte
(``analysis/check_modifications.py --off``). ``uncert`` needs the embeddings, and its rules that use the second ReID model
(``unc_chk_m2``, ``unc_sr_reid_m2``) need ``second_embeddings``.

Other cameras: the limits in pixels per frame hold for 1920 px and 25 frames per second, and the modifications scale them to
the width and the frame rate of the sequence. ``max_time_lost`` counts frames. The optional key ``max_time_lost_s`` gives it
in seconds instead.

The output has the MOT format, "frame,id,x,y,w,h,conf,-1,-1,-1".
"""

from __future__ import annotations

import copy
import sys
from collections import deque
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from seq_io import load_detections  # noqa: E402

# The vendored tree keeps its tracker under "3. Tracker/", which also vendors a
# copy of TrackEval. Putting that directory on sys.path permanently would shadow
# the installed ``trackeval`` that scripts/evaluate.py depends on, so the path is
# added only for the duration of the import.
_TT_TRACKER_DIR = str(ROOT / "TrackTrack" / "3. Tracker")
sys.path.insert(0, _TT_TRACKER_DIR)
try:
    import trackers.tracker as _tt                # noqa: E402
    from trackers.tracker import Tracker          # noqa: E402
except ImportError as exc:                        # pragma: no cover
    raise ImportError(
        "TrackTrack submodule not initialized — run "
        "`git submodule update --init TrackTrack` from the repo root."
    ) from exc
finally:
    sys.path.remove(_TT_TRACKER_DIR)

from edge_reuse_lib import EdgeGuard, EdgeRecord, edge_config           # noqa: E402
from detector_uncertainty_lib import (  # noqa: E402
    HID_EPS, UNCERT_NEUTRAL, TrackMemory, UncertCore, birth_blocked, clip_box, corridor_mask,
    direction_block, dup_nested, fragment_merge, inside_image, iou_matrix, is_hidden, max_cover, mode_a_hit, outside_frac,
    own_box, penalty_relief, recheck, y2_block,
    sr_margin_mask, wu_veto,
    reliable_state, shape_pairs, uncert_config, width_trigger,
)


# ── Defaults ────────────────────────────────────────────────────────────────
# The published values, not tuned for this dataset: the thresholds are those of the
# published code (utils/etc.py::set_parameters), and the rest are the
# defaults of its run.py. The searched values are in tracker_params.py
# (tracktrack_unlocked_params_for).
DEFAULT_PARAMS: dict = {
    # Detection tiers / association
    "det_thr":      0.60,   # high- vs low-confidence detection split
    "init_thr":     0.70,   # minimum confidence to spawn a new track
    "match_thr":    0.70,   # starting cost threshold for iterative assignment
    "reduce_step":  0.05,   # per-iteration decrement of match_thr
    "penalty_p":    0.20,   # cost penalty on low-confidence detections
    "penalty_q":    0.40,   # cost penalty on NMS-suppressed detections
    "tai_thr":      0.55,   # track-aware NMS IoU threshold at initiation

    # Track lifecycle
    "min_len":      3,      # frames of history before a track counts as Tracked
    "min_box_area": 100,    # output filter, px^2
    "max_time_lost": None,  # None -> frame_rate * 2, as in the published code

    # Weights of the four cost terms. Without ReID, w_cos is 0 and w_iou takes its
    # weight, so the cost keeps its range.
    "w_iou":        0.50,
    "w_cos":        0.50,
    "w_conf":       0.10,
    "w_angle":      0.05,

    # Five constants that the published code fixes inside the tracker.
    "iou_gate":     0.10,      # utils.py: a pair with a lower IoU cannot match
    "delta_t":      3,         # track.py, utils.py: frames for the corner velocity
    "feat_alpha":   0.95,      # track.py: rate of the track appearance
    "kf_std_pos":   1. / 20.,  # kalman_filter.py: process/measurement noise, position
    "kf_std_vel":   1. / 160., # kalman_filter.py: process noise, velocity

    # The camera is static: keep it off.
    "cmc_enabled":  False,
    # The published code has an option that sets the size velocity of a Lost track to
    # 0. Vessels change their size in the image as they approach, so it is off.
    "zero_wh_vel_when_lost": False,
}


def _build_args(params: dict, seq_info: dict) -> SimpleNamespace:
    """The ``args`` namespace that TrackTrack reads."""
    p = {**DEFAULT_PARAMS, **(params or {})}
    max_time_lost = p["max_time_lost"]
    if p.get("max_time_lost_s") is not None:        # optional key (seconds), not in DEFAULT_PARAMS: frames = round(s * fps)
        if max_time_lost is not None:
            raise ValueError("give max_time_lost or max_time_lost_s, not both")
        max_time_lost = int(round(float(p["max_time_lost_s"]) * int(seq_info.get("frame_rate", 25))))
    if max_time_lost is None:
        max_time_lost = int(seq_info.get("frame_rate", 25)) * 2
    return SimpleNamespace(
        det_thr=float(p["det_thr"]),
        init_thr=float(p["init_thr"]),
        match_thr=float(p["match_thr"]),
        reduce_step=float(p["reduce_step"]),
        penalty_p=float(p["penalty_p"]),
        penalty_q=float(p["penalty_q"]),
        tai_thr=float(p["tai_thr"]),
        min_len=int(p["min_len"]),
        min_box_area=float(p["min_box_area"]),
        max_time_lost=int(max_time_lost),
        w_iou=float(p["w_iou"]),
        w_cos=float(p["w_cos"]),
        w_conf=float(p["w_conf"]),
        w_angle=float(p["w_angle"]),
        iou_gate=float(p["iou_gate"]),
        delta_t=int(p["delta_t"]),
        feat_alpha=float(p["feat_alpha"]),
        kf_std_pos=float(p["kf_std_pos"]),
        kf_std_vel=float(p["kf_std_vel"]),
        cmc_enabled=bool(p["cmc_enabled"]),
        zero_wh_vel_when_lost=bool(p["zero_wh_vel_when_lost"]),
        img_w=int(seq_info.get("im_width", 1920)),
        img_h=int(seq_info.get("im_height", 1080)),
        fps=float(seq_info.get("frame_rate", 25)),
        data_path="",
    )


def params_for(reid: str, overrides: dict | None = None) -> dict:
    """The parameters for one ReID setting. With ``reid == "none"`` the appearance term is off and its weight goes to the
    IoU term, so the cost keeps the scale of ``match_thr``."""
    params = dict(DEFAULT_PARAMS)
    if reid == "none":
        params["w_iou"] = DEFAULT_PARAMS["w_iou"] + DEFAULT_PARAMS["w_cos"]
        params["w_cos"] = 0.0
    params.update(overrides or {})
    return params


# ── Search space and Optuna helpers (tuning/tune_unlocked.py) ───────────────
# Ranges are (low, high). max_time_lost counts frames, and each sequence of the
# dataset has 25 frames per second; for data with mixed frame rates, use
# max_time_lost_s (seconds). The two noise weights of the Kalman filter are sampled
# on a log scale, a factor of 10 on either side of the published 1/20 and 1/160.
SEARCH_SPACE: dict[str, tuple] = {
    "det_thr":        (0.25, 0.95),
    "init_thr":       (0.25, 0.95),
    "match_thr":      (0.30, 1.00),
    "reduce_step":    (0.01, 0.20),
    "penalty_p":      (0.00, 0.60),
    "tai_thr":        (0.10, 0.90),
    "min_len":        (1,    5),
    "max_time_lost":  (25,   250),
    "w_conf":         (0.00, 0.40),
    "w_angle":        (0.00, 0.40),
    "iou_gate":       (0.00, 0.50),
    "delta_t":        (1,    8),
    "kf_std_pos":     (5e-3, 5e-1),
    "kf_std_vel":     (5e-4, 5e-2),
    # ReID-on branch only.
    "w_cos":          (0.00, 1.00),
    "feat_alpha":     (0.50, 0.995),
}
INT_KEYS    = ("min_len", "max_time_lost", "delta_t")
LOG_KEYS    = ("kf_std_pos", "kf_std_vel")
REID_KEYS   = ("w_cos", "feat_alpha")
MOTION_KEYS = tuple(k for k in SEARCH_SPACE if k not in REID_KEYS)


def suggest(trial, key: str):
    """Sample one key of ``SEARCH_SPACE``."""
    lo, hi = SEARCH_SPACE[key]
    if key in INT_KEYS:
        return trial.suggest_int(key, lo, hi)
    return trial.suggest_float(key, lo, hi, log=key in LOG_KEYS)


def format_eta(seconds: float) -> str:
    seconds = max(0, int(seconds))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    if h:
        return f"{h}h{m:02d}m{s:02d}s"
    if m:
        return f"{m}m{s:02d}s"
    return f"{s}s"


def patience_callback(patience: int):
    """Optuna callback: stop once ``patience`` trials pass with no improvement over the best."""
    def callback(study, trial) -> None:
        best_trial = study.best_trial
        if trial.number - best_trial.number >= patience:
            print(f"\n  [EARLY STOP] no improvement in {patience} trials "
                  f"since best trial #{best_trial.number} — stopping at "
                  f"trial {trial.number}.", flush=True)
            study.stop()
    return callback


# ── The two modifications (see the module docstring) ─────────────────────────
# UncertTracker.update, init_tracks, update_without_detections and
# _uncert_assignment follow trackers/tracker.py and trackers/utils.py of the
# published code line by line. Each addition is marked "uncert" or "edge".

class StageRecorder:
    """An optional record of every stage of ``UncertTracker`` (``run_tracktrack(recorder=...)``), for example for the count
    of the acts of each rule (``analysis/rule_counts.py``). ``frames[frame_id]`` is a dict of one frame (from 1).
    The calls only read the tracker: each value is a deep copy, so the record never shares an array with it.
    Tracks are row indexes of the ``pred`` list, detections are indexes of the frame's detection array."""

    def __init__(self):
        self.frames: dict = {}
        self.cur: dict = {}
        self._di: dict = {}

    def begin(self, frame_id: int, dets=()) -> None:
        self.cur = self.frames[frame_id] = {}
        self._di = {id(d): i for i, d in enumerate(dets)}
        self.put("dets", [dict(box=d.box, score=float(d.score), u=float(d.u)) for d in dets])

    def di(self, objs) -> list:
        """The detection-array indexes of detection objects."""
        return [self._di[id(o)] for o in objs]

    def put(self, key: str, val) -> None:
        self.cur[key] = copy.deepcopy(val)

    def add(self, key: str, val) -> None:
        self.cur.setdefault(key, []).append(copy.deepcopy(val))


def _rec_tracks(tracks) -> list:
    """Recorder: the state of each track (the box is the box of the Kalman mean)."""
    return [dict(id=int(t.track_id), state=int(t.state), box=t.x1y1x2y2, mean=t.mean, var=np.diag(t.covariance),
                 end=int(t.end_frame_id), made=bool(getattr(t, "made", False)), hid=getattr(t, "hid", None),
                 a_run=int(getattr(getattr(t, "mem", None), "a_run", 0)),
                 a_kept=bool(getattr(getattr(t, "mem", None), "a_kept", False))) for t in tracks]


class UncertTrack(_tt.Track):
    """A TrackTrack track (or detection) with a ``u`` and a TrackMemory."""
    u = 0.0
    mem = None
    edge = None         # the EdgeRecord, when edge is on
    made = False        # the box of this frame is a predicted box of a hold, not a detection
    hid = None          # hidden corridor: the frame of the loss under a nearer track

    def initiate(self, frame_id, counter):
        super().initiate(frame_id, counter)
        self.mem = TrackMemory(self.args.img_w)
        self.mem.add(frame_id, self.box, self.u)
        if self.args.edge is not None:                   # edge
            self.edge = EdgeRecord()
            self.edge.add(frame_id, self.box, self.args.img_w)

    def update(self, frame_id, detection):
        # The published Track.update with the Kalman update of ``uncert`` and the appearance freeze.
        cfg = self.args.unc
        conf = detection.score
        if cfg.kR > 0:
            conf = 1.0 - (1.0 - detection.score) * (1.0 + cfg.kR * detection.u)
        self.mean, self.covariance = self.kalman_filter.update(self.mean, self.covariance,
                                                               detection.cxcywh.copy(), conf)
        if not cfg.gal_enable:
            self.update_features(detection.feat.copy(), detection.score)
            self._update_feat2(detection, detection.score)
        elif detection.u <= cfg.u_g:
            self.update_features(detection.feat.copy(), 1.0 - detection.u)
            self._update_feat2(detection, 1.0 - detection.u)

        self.history[frame_id] = [detection.box.copy(), detection.score, self.mean.copy(),
                                  self.covariance.copy(), self.feat.copy()]
        self._set_velocity(frame_id, detection.x1y1x2y2)
        self.box = detection.box.copy()
        self.score = detection.score
        self.end_frame_id = frame_id
        self.state = _tt.TrackState.Tracked if len(self.history.keys()) >= self.args.min_len else _tt.TrackState.New
        # uncert: record the box, end a narrow-box hold
        self.mem.add(frame_id, detection.box, detection.u)
        self.mem.a_run = 0
        self.made = False
        self.hid = None                                  # hidden corridor: a match clears the mark
        if self.edge is not None:                        # edge: a detection box only
            self.edge.add(frame_id, detection.box, self.args.img_w)

    def _update_feat2(self, detection, score):
        """The appearance of the second ReID model, with the update weight of ``update_features``."""
        f2 = getattr(detection, "feat2", None)
        if f2 is None:
            return
        if getattr(self, "feat2", None) is None:
            self.feat2 = f2.copy()
            return
        beta = self.alpha + (1 - self.alpha) * (1 - score)
        self.feat2 = beta * self.feat2 + (1 - beta) * f2
        self.feat2 /= np.linalg.norm(self.feat2)

    def _set_velocity(self, frame_id, box):
        self.velocity = np.zeros((4, 2))
        for d_t in range(1, self.delta_t + 1):
            prev_box = _tt.get_prev_box(self.history, frame_id, d_t).copy()
            self.velocity += _tt.get_vel(prev_box, box) / d_t
        self.velocity /= self.delta_t

    def coast(self, frame_id):
        """Narrow-box hold: keep the predicted box with a constant size and skip the detection."""
        self.mean[6] = self.mean[7] = 0.0
        box = self.x1y1x2y2
        self.history[frame_id] = [box.copy(), self.score, self.mean.copy(),
                                  self.covariance.copy(), self.feat.copy()]
        self._set_velocity(frame_id, box)
        self.box = box.copy()
        self.end_frame_id = frame_id
        self.mem.a_run += 1
        self.made = True

    def hold(self, frame_id):
        """Front hold and reverse hold: write the predicted box. The size velocity stays."""
        box = self.x1y1x2y2
        self.history[frame_id] = [box.copy(), self.score, self.mean.copy(),
                                  self.covariance.copy(), self.feat.copy()]
        self._set_velocity(frame_id, box)
        self.box = box.copy()
        self.end_frame_id = frame_id
        self.made = True

    def shape_reset(self, frame_id, detection):
        """Shape reset, after the update: the height of the Kalman state and the size history start again."""
        self.mean[1], self.mean[3] = detection.cxcywh[1], detection.cxcywh[3]
        self.mean[7] = 0.0
        self.mem.reset()
        self.mem.add(frame_id, detection.box, detection.u)

    def amodal(self, frame_id):
        """State reset at a loss: the Kalman state from the reliable boxes."""
        st = reliable_state(self.mem, self.args.unc, frame_id)
        if st is not None:
            cx, cy, w, h, vx, vy = st
            self.mean[:8] = [cx, cy, w, h, vx, vy, 0.0, 0.0]


def _uncert_assignment(tracks, dets_high, dets_low, dets_del_high, match_thr, penalty_p, penalty_q,
                       reduce_step, frame_id, d_t=3, iou_gate=0.10,
                       w_iou=0.50, w_cos=0.50, w_conf=0.10, w_angle=0.05,
                       sr=None, extra=None, block=None, gate=False, edge=None, open_=None, eb_out=None,
                       rec=None, tag="s1"):
    """The published iterative_assignment with optional inputs. ``sr``: (mask, overlap in x) of the shape-reset pairs.
    ``extra``: an added cost (uncertainty cost, penalty relief). ``block``: pairs that cannot match. ``open_``: the pairs of
    the hidden corridor, which pass the IoU gate with an unchanged IoU term. With ``gate`` (``unc_w_u_gate``), ``extra``
    counts only in the test against ``match_thr``, not in the minimums. ``edge``: an ``EdgeGuard`` that has run ``prepare``;
    it blocks its pairs among those that can match here (they pass the IoU gate, ``block`` does not hold them, and their
    cost is below ``match_thr``). ``eb_out``: a list that receives a copy of the pairs that ``edge`` blocked. ``rec``: a
    ``StageRecorder`` that receives the matrices and the rounds under the key ``tag``."""
    matches = []
    dets = dets_high + dets_low + dets_del_high
    iou_sim, iou_dist = _tt.iou_distance(tracks, dets)
    if sr is not None:                                   # uncert
        iou_sim = np.where(sr[0], sr[1], iou_sim)
        iou_dist = np.where(sr[0], 1.0 - sr[1], iou_dist)
    if open_ is not None:                                # uncert: hidden corridor
        iou_sim = np.where(open_ & (iou_sim <= iou_gate), iou_gate + HID_EPS, iou_sim)
    cost = w_iou * iou_dist
    if w_cos > 0:
        cost = cost + w_cos * _tt.cos_distance(tracks, dets)
    cost += w_conf * _tt.conf_distance(tracks, dets) + w_angle * _tt.angle_distance(tracks, dets, frame_id, d_t)
    cost[:, len(dets_high):len(dets_high + dets_low)] += penalty_p
    cost[:, len(dets_high + dets_low):] += penalty_q
    base = cost.copy() if gate and extra is not None else None    # uncert: w_u_gate
    if extra is not None:                                # uncert
        cost += extra
    for c in (cost,) if base is None else (cost, base):
        c[iou_sim <= iou_gate] = 1.
        if block is not None:                            # uncert
            c[block] = 1.
    cost = np.clip(cost, 0, 1)
    if base is not None:
        base = np.clip(base, 0, 1)
    if rec is not None:
        rec.put(tag, dict(iou=iou_sim, cos=_tt.cos_distance(tracks, dets) if w_cos > 0 else None,
                          conf=_tt.conf_distance(tracks, dets), angle=_tt.angle_distance(tracks, dets, frame_id, d_t),
                          n=(len(dets_high), len(dets_low), len(dets_del_high)), extra=extra, block=block, open=open_,
                          sr=None if sr is None else sr[0], cost=cost, base=base, match_thr=match_thr,
                          w=dict(w_iou=w_iou, w_cos=w_cos, w_conf=w_conf, w_angle=w_angle, penalty_p=penalty_p,
                                 penalty_q=penalty_q, iou_gate=iou_gate, reduce_step=reduce_step)))
    if edge is not None:                                 # edge: only a pair that can match
        cand = (iou_sim > iou_gate) & (cost < match_thr)
        if block is not None:
            cand &= ~block
        eb = edge.filter(cand)
        if rec is not None:
            rec.put(tag + "_edge", dict(pairs=list(edge._pairs), cand=cand, blocked=eb, end=edge.end))
        if eb_out is not None:
            eb_out.append(eb.copy())
        cost[eb] = 1.
        if base is not None:
            base[eb] = 1.
    while True:
        if base is None:
            matches_ = _tt.associate(cost, match_thr)
        else:                                            # uncert: minimums without w_u
            matches_ = [[t, d] for t, d in _tt.associate(base, 2.0) if cost[t, d] < match_thr]
        if rec is not None:
            rec.add(tag + "_rounds", (match_thr, matches_))
        match_thr -= reduce_step
        if len(matches_) == 0:
            break
        matches += matches_
        for t, d in matches:
            cost[t, :] = 1.
            cost[:, d] = 1.
            if base is not None:
                base[t, :] = 1.
                base[:, d] = 1.
    m_tracks = [t for t, _ in matches]
    u_tracks = [t for t in range(len(tracks)) if t not in m_tracks]
    m_dets = [d for _, d in matches]
    u_dets = [d for d in range(len(dets)) if d not in m_dets]
    return matches, u_tracks, u_dets


def _feat2_matrix(objs) -> np.ndarray:
    """The (n, D) features of the second ReID model of tracks or detections (zeros for an object without one)."""
    D = next((o.feat2.shape[-1] for o in objs if getattr(o, "feat2", None) is not None), 1280)
    return np.concatenate([o.feat2 if getattr(o, "feat2", None) is not None else np.zeros((1, D)) for o in objs])


class _MadeRow:
    """An output row the tracker made itself, clipped to the image (what
    run_tracktrack reads from a track: track_id, x1y1wh, score)."""

    def __init__(self, track, im_w, im_h):
        b = clip_box(track.x1y1x2y2, im_w, im_h)
        self.track_id, self.score = track.track_id, track.score
        self.x1y1wh = np.array([b[0], b[1], b[2] - b[0], b[3] - b[1]])


class UncertTracker(Tracker):
    """TrackTrack with the rules of ``uncert`` (``cfg``) and of ``edge`` (an ``EdgeGuard``, or None)."""

    def __init__(self, args, vid_name, cfg, edge: EdgeGuard | None = None):
        super().__init__(args, vid_name)
        args.unc = cfg
        args.edge = edge
        self.edge = edge
        self.cfg = cfg
        self.W, self.H = float(args.img_w), float(args.img_h)
        self.fps = float(getattr(args, "fps", 25.0))
        self.core = UncertCore(cfg, self.W, self.H, self.fps)
        self.chk = {}                                    # overlap re-check: state of each pair of track ids
        self._dup = {}                                   # duplicate end: pair of track ids -> frames with nested boxes
        self.feat2_next = None                           # (n, D) features of the second ReID model for the next frame
        self.rec = None                                  # a StageRecorder, or None (run_tracktrack sets it)

    def _corridor(self, tracked_lost, new, dets):
        """Hidden corridor: the (tracks, dets) mask of the pairs of the hidden Lost tracks, or None. A pair
        stays closed when the box has an IoU above ``iou_gate`` with the prediction of another track."""
        hid = [i for i, t in enumerate(tracked_lost) if t.state == _tt.TrackState.Lost and t.hid is not None]
        if not hid or not dets:
            return None
        D = np.array([d.x1y1x2y2 for d in dets])
        busy = iou_matrix(np.array([t.x1y1x2y2 for t in tracked_lost + new]), D) > self.assoc_w["iou_gate"]
        others = busy.sum(axis=0)
        open_ = np.zeros((len(tracked_lost), len(dets)), dtype=bool)
        for i in hid:
            t = tracked_lost[i]
            why = {} if self.rec is not None else None
            open_[i] = (corridor_mask(t.x1y1x2y2, float(t.box[2] - t.box[0]), self.frame_id - t.end_frame_id,
                                      D, self.cfg.hid_kv, why=why)
                        & (others - busy[i] == 0))
            if why is not None:
                self.rec.add("why_hid", (i, why, others - busy[i] == 0))
        return open_ if open_.any() else None

    def _mark_hidden(self, tracked_lost, matches, dets, u_tracks):
        """Hidden corridor: mark each Tracked track that goes Lost in this frame when the box of a nearer track covers
        its prediction. The occluders are the tracks of the first stage that are Tracked after the matches
        (matched: the detection box, unmatched: the prediction). Frames with no detection set no mark.
        A Lost track that a match makes Tracked in this frame is also an occluder."""
        mt = dict(matches)
        occ = {i: dets[mt[i]].x1y1x2y2 if i in mt else t.x1y1x2y2
               for i, t in enumerate(tracked_lost) if t.state == _tt.TrackState.Tracked}
        for i in u_tracks:
            t = tracked_lost[i]
            if t.state == _tt.TrackState.Tracked:
                t.hid = self.frame_id if is_hidden(t.x1y1x2y2, np.array([b for k, b in occ.items() if k != i]),
                                                   self.cfg.hid_ymin) else None
                if self.rec is not None:
                    self.rec.add("why_mark", (i, t.hid is not None, max_cover(
                        t.x1y1x2y2, [dets[mt[k]].x1y1x2y2 for k in mt
                                     if k != i and tracked_lost[k].state == _tt.TrackState.Tracked])))
                if (t.hid is None and np.isfinite(self.cfg.hid_cover)     # a matched box covers it
                        and max_cover(t.x1y1x2y2, [dets[mt[k]].x1y1x2y2 for k in mt
                                                   if k != i and tracked_lost[k].state == _tt.TrackState.Tracked])
                        >= self.cfg.hid_cover):
                    t.hid = self.frame_id

    def _fragment_merge(self, tracks, dets_high, dets_low):
        """Fragment merge: each merged pair becomes one detection: the box of the part with the higher score becomes the
        union box (its score, group, u and feature stay), and the other part leaves the frame."""
        dets = dets_high + dets_low
        pairs = fragment_merge(self.cfg, np.array([t.x1y1x2y2 for t in tracks]).reshape(-1, 4),
                               np.array([t.state == _tt.TrackState.Tracked for t in tracks], dtype=bool),
                               np.array([d.x1y1x2y2 for d in dets]), len(dets_high), self.assoc_w["iou_gate"],
                               why=None if self.rec is None else self.rec.cur.setdefault("why_fm", []))
        drop = set()
        for a, b, box in pairs:
            keep, out = (a, b) if dets[a].score >= dets[b].score else (b, a)
            dets[keep].box = box
            drop.add(out)
        n = len(dets_high)
        return ([d for j, d in enumerate(dets_high) if j not in drop],
                [d for j, d in enumerate(dets_low) if j + n not in drop])

    def init_tracks(self, dets):
        tracks = [t for t in self.tracks if t.state == _tt.TrackState.Tracked or t.state == _tt.TrackState.New]
        iou_sim = _tt.iou_distance(tracks + dets, tracks + dets)[0]
        scores = np.array([d.score for d in dets])
        allow_indices = _tt.track_aware_nms(iou_sim, scores, len(tracks), self.args.tai_thr, self.args.init_thr)
        rec = self.rec
        if rec is not None:
            rec.put("birth", dict(dets=rec.di(dets), allow=[bool(f) for f in allow_indices], blocked=[], born=[],
                                  near=[int(t.track_id) for t in tracks]))
        guard = None
        if self.cfg.u_birth < 1.0:                       # uncert: start block
            guard = np.array([t.x1y1x2y2 for t in self.tracks
                              if t.state in (_tt.TrackState.Tracked, _tt.TrackState.Lost)]).reshape(-1, 4)
        for idx, flag in enumerate(allow_indices):
            if flag:
                why = {} if rec is not None else None
                if guard is not None and birth_blocked(self.cfg, dets[idx].x1y1x2y2, dets[idx].u, guard, why=why):
                    if rec is not None:
                        rec.cur["birth"]["blocked"].append((idx, why))
                    continue
                dets[idx].initiate(self.frame_id, self.counter)
                self.tracks.append(dets[idx])
                if rec is not None:
                    rec.cur["birth"]["born"].append((idx, int(dets[idx].track_id)))

    def _exit(self):
        """Exit end (a Lost or held track mostly outside the left or right border), then the duplicate end."""
        if self.cfg.exit_enable:
            for t in self.tracks:
                if ((t.state == _tt.TrackState.Lost or (t.state == _tt.TrackState.Tracked and t.made))
                        and outside_frac(t.x1y1x2y2, self.W) > self.cfg.exit_frac):
                    t.mark_removed()
                    if self.rec is not None:
                        self.rec.add("why_exit", (int(t.track_id), outside_frac(t.x1y1x2y2, self.W)))
        if self.cfg.dup_n > 0:
            self._dup_end()

    def _dup_end(self):
        """Duplicate end: the younger of two Tracked tracks that are matched in this frame ends when their boxes were
        nested (``dup_nested``) in ``dup_n`` of the last ``dup_win`` frames."""
        cfg, f = self.cfg, self.frame_id
        live = [t for t in self.tracks
                if t.state == _tt.TrackState.Tracked and t.end_frame_id == f and t.track_id > 0]
        for p, a in enumerate(live):
            for b in live[p + 1:]:
                if dup_nested(cfg, a.x1y1x2y2, b.x1y1x2y2, self.W) is None:
                    continue
                key = (min(a.track_id, b.track_id), max(a.track_id, b.track_id))
                q = self._dup.setdefault(key, deque())
                q.append(f)
                while q and q[0] <= f - cfg.dup_win:
                    q.popleft()
                if len(q) >= cfg.dup_n:
                    young = a if a.track_id > b.track_id else b
                    if young.state != _tt.TrackState.Removed:
                        young.mark_removed()
                        if self.rec is not None:
                            self.rec.add("why_dup", (int(young.track_id), int(key[0] + key[1] - young.track_id), len(q)))

    def _output(self, tracked):
        """The rows of the Tracked tracks (a predicted box is clipped) and of the Lost-track output, and the record."""
        out, rows = [], []
        for t in tracked:
            if t.made:
                out.append(_MadeRow(t, self.W, self.H))
                continue
            out.append(t)
            x1y1wh = t.x1y1wh
            if t.track_id > 0 and x1y1wh[2] * x1y1wh[3] > self.args.min_box_area:
                rows.append((t.track_id, *x1y1wh))
        if self.cfg.mode == "b":
            for t in self.tracks:
                if (t.state == _tt.TrackState.Lost and self.frame_id - t.end_frame_id <= self.cfg.b_max
                        and inside_image(t.x1y1x2y2, self.W, self.H)):
                    out.append(t)
        self.core.observe(self.frame_id, rows)
        return out

    def update(self, dets, dets_95):
        self.frame_id += 1
        cfg = self.cfg

        # uncert: u of every detection of the frame, from the rows before t only
        u_all = self.core.frame_u(self.frame_id, dets[:, :4], dets[:, 4],
                                  dets[:, 6:] if dets.shape[1] > 6 else None)

        dets_del = _tt.find_deleted_detections(dets, dets_95)
        if len(dets_del):
            raise NotImplementedError("uncert: the deleted-detection tier has no u")
        dets = [UncertTrack(self.args, d) for d in dets]
        for d, u in zip(dets, u_all):
            d.u = float(u)
        if self.feat2_next is not None:                  # uncert: second ReID model
            for d, f2 in zip(dets, self.feat2_next):
                d.feat2 = f2[None, :].copy()
        dets_del = [UncertTrack(self.args, d) for d in dets_del]
        rec = self.rec
        if rec is not None:
            rec.begin(self.frame_id, dets)

        dets_high = [d for d in dets if d.score > self.args.det_thr]
        dets_low = [d for d in dets if d.score <= self.args.det_thr]
        dets_del_high = [d for d in dets_del if d.score > self.args.det_thr]

        tracked_lost = [t for t in self.tracks if t.state == _tt.TrackState.Tracked or t.state == _tt.TrackState.Lost]
        new = [t for t in self.tracks if t.state == _tt.TrackState.New]

        warp_matrix = self.cmc.get_warp_matrix()
        _tt.apply_cmc(tracked_lost, warp_matrix)
        _tt.apply_cmc(new, warp_matrix)

        if rec is not None:
            rec.put("split", dict(high=rec.di(dets_high), low=rec.di(dets_low), det_thr=self.args.det_thr))
            rec.put("post", _rec_tracks(tracked_lost + new))     # before predict: the state of the last frame
        [t.predict() for t in tracked_lost]
        [t.predict() for t in new]
        if rec is not None:
            rec.put("pred", _rec_tracks(tracked_lost))
            rec.put("pred_new", _rec_tracks(new))

        if cfg.fm_enable and dets_high and len(dets_high) + len(dets_low) > 1:   # uncert: fragment merge
            dets_high, dets_low = self._fragment_merge(tracked_lost + new, dets_high, dets_low)
        dets = dets_high + dets_low + dets_del_high
        u = np.array([d.u for d in dets])
        why = {k: {} for k in ("sr", "dir", "y2", "nb")} if rec is not None else {}
        sr = shape_pairs(cfg, np.array([t.x1y1x2y2 for t in tracked_lost]),
                         np.array([d.x1y1x2y2 for d in dets]), u, why=why.get("sr"))
        if rec is not None:                              # the columns of every first-stage matrix
            rec.put("cols", dict(det=rec.di(dets), box=[d.x1y1x2y2 for d in dets], n_high=len(dets_high), u=u))
            rec.put("sr_raw", None if sr is None else sr[0])
        if np.isfinite(cfg.sr_reid_m2):                  # uncert: shape reset, guard on the second ReID model
            if self.feat2_next is None:
                raise ValueError("uncert: unc_sr_reid_m2 is on, but no second-model embeddings were given")
            if sr is not None and len(tracked_lost) > 1 and tracked_lost[0].feat.shape[-1] > 0:
                sr = (sr[0] & ~sr_margin_mask(_feat2_matrix(tracked_lost) @ _feat2_matrix(dets).T, cfg.sr_reid_m2), sr[1])
        elif cfg.sr_reid_guard and sr is not None and len(tracked_lost) > 1 and tracked_lost[0].feat.shape[-1] > 0:
            # uncert: shape reset, guard on the first ReID model (the similarity of the association cost)
            S = (np.concatenate([t.feat for t in tracked_lost]) @ np.concatenate([d.feat for d in dets]).T)
            other = np.stack([np.delete(S, i, axis=0).max(axis=0) for i in range(len(S))])
            sr = (sr[0] & ~(other > S), sr[1])
        extra = cfg.w_u * u[None, :] if cfg.w_u > 0 else None
        block = None
        if cfg.u_react < 1.0:
            lost = np.array([t.state == _tt.TrackState.Lost for t in tracked_lost], dtype=bool)
            block = lost[:, None] & (u > cfg.u_react)[None, :]
            if rec is not None:
                rec.put("blk_react", block)
        if np.isfinite(cfg.dir_dc) or cfg.nb_u > 0:      # uncert: direction block, penalty relief
            trk_box = np.array([t.x1y1x2y2 for t in tracked_lost]).reshape(-1, 4)
            det_box = np.array([d.x1y1x2y2 for d in dets]).reshape(-1, 4)
            kw = {}
            if np.isfinite(cfg.dir_le):                  # the IoU of every track with the boxes
                iou_all = iou_matrix(np.array([t.x1y1x2y2 for t in tracked_lost + new]).reshape(-1, 4), det_box)
                for r, t in enumerate(tracked_lost):     # a hidden Lost track does not count as an owner of a box
                    if t.state == _tt.TrackState.Lost and t.hid is not None:
                        iou_all[r] = 0.0
                kw = dict(tracked=[t.state == _tt.TrackState.Tracked for t in tracked_lost], gate=self.assoc_w["iou_gate"],
                          iou_p1=_tt.bbox_overlaps(trk_box, det_box), iou_all=iou_all)
            g = direction_block(cfg, trk_box, [t.mean[4] for t in tracked_lost], det_box, len(dets_high),
                                why=why.get("dir"), vscale=self.core.vscale, **kw)
            if rec is not None:
                rec.put("blk_dir", g)
            if g is not None:
                block = g if block is None else block | g
            rel = penalty_relief(cfg, trk_box, np.array([t.state == _tt.TrackState.Tracked for t in tracked_lost]),
                                 det_box, len(dets_high), u, self.args.penalty_p, self.assoc_w["iou_gate"],
                                 why=why.get("nb"))
            if rec is not None:
                rec.put("relief", rel)
            if rel is not None:
                extra = rel if extra is None else extra + rel
        if np.isfinite(cfg.y2_dn) or np.isfinite(cfg.y2_dn_lost):    # uncert: bottom-edge block
            g = y2_block(cfg, np.array([t.x1y1x2y2 for t in tracked_lost]).reshape(-1, 4),
                         np.array([t.state == _tt.TrackState.Tracked for t in tracked_lost], dtype=bool),
                         np.array([d.x1y1x2y2 for d in dets]).reshape(-1, 4), why=why.get("y2"))
            if rec is not None:
                rec.put("blk_y2", g)
            if g is not None:
                block = g if block is None else block | g
        open_ = self._corridor(tracked_lost, new, dets) if cfg.hid_enable else None     # uncert
        if self.edge is not None:                       # edge: the pairs that a test selects (filtered in the assignment)
            self.edge.prepare([t.edge for t in tracked_lost], [t.track_id for t in tracked_lost],
                              [d.box for d in dets], self.frame_id)
        hold = self.edge is not None and self.edge.fh_on
        if rec is not None:                             # before hold_pre, which can write to the log
            n_fh, n_rh = (len(self.edge.fh_log), len(self.edge.rh_log)) if self.edge is not None else (0, 0)
        if hold:                                        # edge: front hold, the pairs of a track whose exit frame is reached
            block = self.edge.hold_pre(self.frame_id, [t.track_id for t in tracked_lost], len(dets), block)
            if rec is not None:
                rec.put("fh_ending", list(self.edge._ending))
        if rec is not None:
            rec.put("why", why)
            rec.put("mods", dict(sr=None if sr is None else sr[0], open=open_, block=block, extra=extra,
                                 edge_pairs=None if self.edge is None else list(self.edge._pairs),
                                 wu=cfg.w_u * u if cfg.w_u > 0 else None))
        stage = dict(sr=sr, extra=extra, block=block, gate=cfg.w_u_gate, edge=self.edge, open_=open_, **self.assoc_w)
        veto = np.isfinite(cfg.wu_le) and extra is not None and cfg.w_u > 0     # uncert: uncertainty veto
        eb_out = [] if veto else None
        first = (tracked_lost, dets_high, dets_low, dets_del_high, self.args.match_thr, self.args.penalty_p,
                 self.args.penalty_q, self.args.reduce_step, self.frame_id)
        matches, u_tracks, u_dets = _uncert_assignment(*first, eb_out=eb_out, rec=rec, **stage)
        if veto:
            # The same stage without the w_u term. The pairs that the edge guard blocked stay blocked, and the guard is off.
            eb = eb_out[0] if eb_out else None
            cf_block = block if eb is None or not eb.any() else (eb if block is None else block | eb)
            cf = _uncert_assignment(*first, **{**stage, "edge": None, "block": cf_block,
                                               "extra": extra - cfg.w_u * u[None, :]})
            why_a = [] if rec is not None else None
            used = wu_veto(cfg, matches, cf[0], [t.x1y1x2y2 for t in tracked_lost], [t.mean[4] for t in tracked_lost],
                           [t.state == _tt.TrackState.Tracked for t in tracked_lost], [d.box for d in dets], why=why_a, vscale=self.core.vscale)
            if rec is not None:
                rec.put("veto", dict(with_wu=matches, without_wu=cf[0], used=bool(used), why=why_a))
            if used:
                matches, u_tracks, u_dets = cf
        if rec is not None:
            rec.put("assigned", dict(matches=matches, u_tracks=u_tracks, u_dets=u_dets))
        if hold:                                        # edge: front hold and reverse hold
            matches, u_tracks = self.edge.hold_post(
                self.frame_id, tracked_lost, [t.state == _tt.TrackState.Tracked for t in tracked_lost],
                [t.track_id for t in tracked_lost], [d.x1y1x2y2 for d in dets], matches, u_tracks)
        edge_end = self.edge.end if self.edge is not None else None
        if rec is not None and self.edge is not None:
            rec.put("edge_post", dict(matches=matches, u_tracks=u_tracks, end=edge_end,
                                      fh_log=self.edge.fh_log[n_fh:], rh_log=self.edge.rh_log[n_rh:]))
        if cfg.chk_enable:                               # uncert: overlap re-check
            if len(tracked_lost) and tracked_lost[0].feat.shape[-1] > 0:
                matches = recheck(cfg, self.chk, [t.track_id for t in tracked_lost],
                                  [t.feat[0] for t in tracked_lost], np.concatenate([d.feat for d in dets]),
                                  np.array([d.x1y1x2y2 for d in dets]), matches,
                                  *self._feat2_args(tracked_lost, dets),
                                  **({} if rec is None else {"why": rec.cur.setdefault("why_chk", [])}))
            else:
                self.chk.clear()
            if rec is not None:
                rec.put("recheck", matches)

        freed = []                                                   # narrow-box hold, second case: the refused boxes
        for t, d in matches:
            trk, det = tracked_lost[t], dets[d]
            if sr is not None and sr[0][t, d]:                       # uncert: shape reset
                trk.update(self.frame_id, det)
                trk.shape_reset(self.frame_id, det)
                if rec is not None:
                    rec.add("apply", (t, d, "shape_reset", None, None, None))
                continue
            if rec is not None:                                      # box width, predicted width, length of the hold
                seen = (float(det.box[2] - det.box[0]), float(trk.mean[2]), int(trk.mem.a_run))
            narrow = (trk.state == _tt.TrackState.Tracked                # uncert: narrow-box hold
                      and mode_a_hit(cfg, trk.mem, det.box[2] - det.box[0], det.u, trk.mean[2],
                                     lambda: own_box(cfg, trk.x1y1x2y2, trk.mean[2], [x.box[2] - x.box[0] for x in dets],
                                                     [x.x1y1x2y2 for x in dets], [x.u for x in dets], d)))
            if not narrow:
                trk.update(self.frame_id, det)
                kind = "update"
            elif trk.mem.a_run >= cfg.a_hold and not trk.mem.a_kept:  # the hold ends
                trk.update(self.frame_id, det)
                trk.mem.reset()
                trk.mem.add(self.frame_id, det.box, det.u)
                kind = "hand_over"
            else:
                trk.coast(self.frame_id)
                kind = "coast"
                if trk.mem.a_kept:                                   # second case: the box stays free
                    freed.append(d)
                    kind = "coast_kept"
                    if cfg.a_vy0:
                        trk.mean[5] = 0.0
            if rec is not None:
                rec.add("apply", (t, d, kind, *seen))

        if cfg.hid_enable:                                           # uncert: before any track goes Lost
            self._mark_hidden(tracked_lost, matches, dets, u_tracks)
        for t in u_tracks:
            if edge_end is not None and edge_end[t]:                     # edge: the end rule
                self.edge.ended(self.frame_id, tracked_lost[t].track_id)
                tracked_lost[t].mark_removed()
                if rec is not None:
                    rec.add("unmatched", (t, "edge_end", None))
                continue
            if rec is not None:
                rec.add("unmatched", (t, "amodal" if cfg.am_enable and tracked_lost[t].state == _tt.TrackState.Tracked
                                      else "lost", tracked_lost[t].hid))
            if cfg.am_enable and tracked_lost[t].state == _tt.TrackState.Tracked:   # uncert: state reset at a loss
                tracked_lost[t].amodal(self.frame_id)
            tracked_lost[t].mark_lost()

        if freed:
            u_dets = sorted(list(u_dets) + freed)
        dets_high_left = [dets[i] for i in u_dets if i < len(dets_high)]

        u_left = np.array([d.u for d in dets_high_left])
        extra = cfg.w_u * u_left[None, :] if cfg.w_u > 0 else None
        matches, u_tracks, u_dets = _uncert_assignment(new, dets_high_left, [], [], self.args.match_thr,
                                                       self.args.penalty_p, self.args.penalty_q,
                                                       self.args.reduce_step, self.frame_id,
                                                       extra=extra, gate=cfg.w_u_gate, rec=rec, tag="s2",
                                                       **self.assoc_w)

        for t, d in matches:
            new[t].update(self.frame_id, dets_high_left[d])

        for t in u_tracks:
            new[t].mark_removed()

        if rec is not None:
            rec.put("second", dict(freed=freed, dets=rec.di(dets_high_left), matches=matches, removed=u_tracks))
            gone = [{int(t.track_id) for t in self.tracks if t.state == _tt.TrackState.Removed}]
        self._exit()                                                  # uncert: exit end, duplicate end
        if rec is not None:
            gone.append({int(t.track_id) for t in self.tracks if t.state == _tt.TrackState.Removed})
        for track in self.tracks:
            if self.frame_id - track.end_frame_id > self.max_time_lost and not self._hidden_lives(track):
                track.mark_removed()
        if rec is not None:
            gone.append({int(t.track_id) for t in self.tracks if t.state == _tt.TrackState.Removed})
            dup = {w[0] for w in rec.cur.get("why_dup", [])}
            rec.put("removed", dict(exit=sorted(gone[1] - gone[0] - dup), dup=sorted(dup), age=sorted(gone[2] - gone[1]),
                                    max_time_lost=self.max_time_lost))

        self.tracks = [t for t in self.tracks if t.state != _tt.TrackState.Removed]

        self.init_tracks([dets_high_left[udx] for udx in u_dets])

        out = self._output([t for t in self.tracks if t.state == _tt.TrackState.Tracked])
        if rec is not None:
            rec.put("end", _rec_tracks(self.tracks))
            rec.put("out", [(int(t.track_id), t.x1y1wh, isinstance(t, _MadeRow)) for t in out])
        return out

    def _hidden_lives(self, track) -> bool:
        """Hidden corridor: a hidden Lost track lives for ``hid_life`` x ``max_time_lost`` frames."""
        return (self.cfg.hid_life != 1.0 and track.state == _tt.TrackState.Lost and track.hid is not None
                and self.frame_id - track.end_frame_id <= self.cfg.hid_life * self.max_time_lost)

    def _feat2_args(self, tracked_lost, dets):
        """The features of the second ReID model for ``recheck``, or () when ``unc_chk_m2`` is off."""
        if not np.isfinite(self.cfg.chk_m2):
            return ()
        if self.feat2_next is None:
            raise ValueError("uncert: unc_chk_m2 is on, but no second-model embeddings were given")
        D = self.feat2_next.shape[-1]
        tf = [t.feat2[0] if getattr(t, "feat2", None) is not None else np.zeros(D) for t in tracked_lost]
        return tf, (_feat2_matrix(dets) if dets else np.zeros((0, D)))   # rows in the order of ``dets`` (after the merge)

    def update_without_detections(self):
        self.frame_id += 1
        self.chk.clear()                                              # uncert: no track is matched
        rec = self.rec
        if rec is not None:
            rec.begin(self.frame_id)
            rec.put("no_dets", True)
            rec.put("post", _rec_tracks(self.tracks))
        self.tracks = [t for t in self.tracks if t.state != _tt.TrackState.New]
        warp_matrix = self.cmc.get_warp_matrix()
        _tt.apply_cmc(self.tracks, warp_matrix)
        [t.predict() for t in self.tracks]
        if rec is not None:
            rec.put("pred", _rec_tracks(self.tracks))
        for t in self.tracks:
            if self.cfg.am_enable and t.state == _tt.TrackState.Tracked:      # uncert: state reset at a loss
                t.amodal(self.frame_id)
            t.mark_lost()
        self._exit()                                                  # uncert: exit end, duplicate end
        if rec is not None:
            gone = {int(t.track_id) for t in self.tracks if t.state == _tt.TrackState.Removed}
        for track in self.tracks:
            if self.frame_id - track.end_frame_id > self.max_time_lost and not self._hidden_lives(track):
                track.mark_removed()
        if rec is not None:
            dup = {w[0] for w in rec.cur.get("why_dup", [])}
            rec.put("removed", dict(exit=sorted(gone - dup), dup=sorted(dup), max_time_lost=self.max_time_lost, age=sorted(
                {int(t.track_id) for t in self.tracks if t.state == _tt.TrackState.Removed} - gone)))
        self.tracks = [t for t in self.tracks if t.state != _tt.TrackState.Removed]
        out = self._output([])
        if rec is not None:
            rec.put("end", _rec_tracks(self.tracks))
            rec.put("out", [(int(t.track_id), t.x1y1wh, False) for t in out])
        return out


def _torch_device(device):
    """The tracker runners pass a bare device index ("0"); torch wants "cuda:0"."""
    if device is None or device == "cpu" or str(device).startswith("cuda"):
        return device
    return f"cuda:{device}"


def _l2_normalize(feats: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(feats, axis=1, keepdims=True)
    return feats / np.maximum(norms, 1e-12)


class _LazyNormalized:
    """``{frame_idx: (n_dets, D) float64, unit length}``, computed on access. So no float64 copy of the whole sequence is
    in memory. The last frame is cached."""

    def __init__(self, src):
        self._src, self._last = src, (None, None)

    def get(self, frame_idx, default=None):
        if self._last[0] == frame_idx and self._last[1] is not None:
            return self._last[1]
        v = self._src.get(frame_idx)
        if v is None:
            return default
        out = _l2_normalize(np.asarray(v, dtype=np.float64))
        self._last = (frame_idx, out)
        return out


def _resolve_embeddings(
    det_file: Path,
    image_dir: Path | None,
    reid_weights: Path | None,
    device,
    precomputed: dict[int, np.ndarray] | None,
) -> "_LazyNormalized | None":
    """Return ``{frame_idx: (n_dets, D) L2-normalized}`` (lazy, only ``get``), or None when ReID is off."""
    if reid_weights is None and precomputed is None:
        return None
    if precomputed is None:
        from reid_embedding_cache import compute_embeddings
        precomputed, _ = compute_embeddings(
            det_file, image_dir, reid_weights, _torch_device(device),
        )
    return _LazyNormalized(precomputed)


def _fmt_row(frame_idx: int, track_id: int, x1y1wh, conf: float) -> str:
    x, y, w, h = x1y1wh
    return f"{frame_idx},{track_id},{x:.2f},{y:.2f},{w:.2f},{h:.2f},{conf:.4f},-1,-1,-1"


def _track_rows(frame_idx: int, tracks, min_box_area: float) -> list[str]:
    """The MOT rows of the tracks that the tracker returned for one frame."""
    rows = []
    for t in tracks:
        if t.track_id <= 0:
            continue
        x1y1wh = t.x1y1wh
        if x1y1wh[2] * x1y1wh[3] <= min_box_area:
            continue
        rows.append(_fmt_row(frame_idx, int(t.track_id), x1y1wh, float(t.score)))
    return rows


def run_tracktrack(
    detection_file: Path,
    params: dict,
    seq_info: dict,
    *,
    seq_name: str = "",
    reid_weights: Path | None = None,
    image_dir: Path | None = None,
    device=None,
    precomputed_embeddings: dict[int, np.ndarray] | None = None,
    det_superset_file: Path | None = None,
    superset_embeddings: dict[int, np.ndarray] | None = None,
    second_embeddings: dict[int, np.ndarray] | None = None,
    stats: dict | None = None,
    frame_hook=None,
    recorder=None,
) -> list[str]:
    """Run TrackTrack on the cached detections of one sequence and return the MOT lines.

    ``precomputed_embeddings``: the ReID embeddings, one row for each detection; without them, ``reid_weights`` and
    ``image_dir`` compute them. ``second_embeddings``: the same for the second ReID model.

    ``det_superset_file``: a second detection file with a looser non-maximum suppression. The boxes that only this file
    holds are the third detection group of TrackTrack (see the module docstring). With ReID, the group needs its own
    embeddings (``superset_embeddings``).

    ``frame_hook(frame_idx, tracker, dets)`` is called after each frame. ``dets`` is the array that the tracker received
    (box, score, class, appearance), or None on a frame without a detection.

    ``stats`` receives the summary of ``edge`` (``stats["edge"]``).

    ``recorder`` (a ``StageRecorder``) receives the state of each stage of each frame. It only reads, so the tracks are the
    same with and without it. Parameters without a modification then run through ``UncertTracker`` with the neutral
    configuration, which writes the same tracks.
    """
    args = _build_args(params, seq_info)
    dets_by_frame = load_detections(detection_file)
    superset_by_frame = load_detections(det_superset_file) if det_superset_file else {}
    embeddings = _resolve_embeddings(
        detection_file, image_dir, reid_weights, device, precomputed_embeddings,
    )
    superset_emb = None
    if superset_by_frame and embeddings is not None:
        superset_emb = _resolve_embeddings(
            det_superset_file, image_dir, reid_weights, device, superset_embeddings,
        )

    frame_start = seq_info.get("frame_start", 1)
    frame_end   = frame_start + seq_info["seq_length"]

    unc = uncert_config(params)
    if unc is not None and embeddings is None:
        raise ValueError("uncert_enable is on: uncert needs ReID embeddings (pass precomputed_embeddings or reid_weights)")
    edge_cfg = edge_config(params)
    if edge_cfg is not None and not seq_info.get("im_width_from_file"):
        raise ValueError("edge needs the image width from seqinfo.ini")
    if (edge_cfg is not None or recorder is not None) and unc is None:   # the neutral configuration of uncert
        unc = uncert_config({**UNCERT_NEUTRAL, "uncert_enable": True, "unc_source": "score"})
    if unc is not None:
        if (np.isfinite(unc.chk_m2) or np.isfinite(unc.sr_reid_m2)) and second_embeddings is None:
            raise ValueError("unc_chk_m2 or unc_sr_reid_m2 is on: pass second_embeddings (the cache of the second ReID model)")
        edge = EdgeGuard(edge_cfg, args.img_w, args.fps) if edge_cfg is not None else None
        tracker = UncertTracker(args, seq_name, unc, edge)
        tracker.rec = recorder
    else:
        tracker = Tracker(args, seq_name)
    output_lines: list[str] = []

    for frame_idx in range(frame_start, frame_end):
        dets = dets_by_frame.get(frame_idx)
        if dets is None or len(dets) == 0:
            # The published tracker returns no track here. UncertTracker returns the tracks of the Lost-track output.
            tracks = tracker.update_without_detections()
            if frame_hook is not None:
                frame_hook(frame_idx, tracker, None)
            output_lines += _track_rows(frame_idx, tracks, args.min_box_area)
            continue

        # Columns of a detection: box [:4], score [4], class [5] (not used), appearance [6:].
        dets = np.asarray(dets, dtype=np.float64)
        if embeddings is not None:
            feats = embeddings.get(frame_idx)
            if feats is None or len(feats) != len(dets):
                raise ValueError(
                    f"{seq_name} frame {frame_idx}: embedding cache holds "
                    f"{0 if feats is None else len(feats)} rows for "
                    f"{len(dets)} detections — regenerate the cache for this "
                    f"(reid, detector) pair."
                )
            dets = np.concatenate([dets, feats], axis=1)

        # The third detection group, in the same columns.
        superset = superset_by_frame.get(frame_idx)
        if superset is None or len(superset) == 0:
            dets_95 = np.empty((0, dets.shape[1]), dtype=np.float64)
        else:
            dets_95 = np.asarray(superset, dtype=np.float64)
            if superset_emb is not None:
                feats_95 = superset_emb.get(frame_idx)
                if feats_95 is None or len(feats_95) != len(dets_95):
                    raise ValueError(
                        f"{seq_name} frame {frame_idx}: superset embedding cache "
                        f"holds {0 if feats_95 is None else len(feats_95)} rows for "
                        f"{len(dets_95)} detections — regenerate it."
                    )
                dets_95 = np.concatenate([dets_95, feats_95], axis=1)

        if second_embeddings is not None and isinstance(tracker, UncertTracker) and (np.isfinite(unc.chk_m2) or np.isfinite(unc.sr_reid_m2)):
            f2 = second_embeddings.get(frame_idx)
            if f2 is None or len(f2) != len(dets):
                raise ValueError(f"{seq_name} frame {frame_idx}: second embeddings hold "
                                 f"{0 if f2 is None else len(f2)} rows for {len(dets)} detections")
            tracker.feat2_next = _l2_normalize(np.asarray(f2, dtype=np.float64))
        tracks = tracker.update(dets, dets_95)
        if frame_hook is not None:
            frame_hook(frame_idx, tracker, dets)

        output_lines += _track_rows(frame_idx, tracks, args.min_box_area)

    if stats is not None and isinstance(tracker, UncertTracker) and tracker.edge is not None:
        stats["edge"] = {**tracker.edge.summary(frame_start - 1), "uncert": bool(params.get("uncert_enable")),
                         "unc_sr_reid_guard": bool(params.get("unc_sr_reid_guard"))}
    return output_lines
