"""
detector_uncertainty_lib.py
---------------------------
The ``uncert`` modification of TrackTrack: an online estimate of the uncertainty of each detection, and the rules that
use it. The module holds each rule as a function, and ``tracktrack_lib.UncertTracker`` calls the functions at its hook
points. The names of the rules are those of the paper (Table 2); docs/trackers.md gives the full
form of each rule and its values.

The uncertainty
~~~~~~~~~~~~~~~
For each detection of a frame, a model predicts the IoU of its box with the GT box of its vessel (the GT box with the
highest IoU; 0 when no GT box overlaps). The uncertainty is ``u = 1 - predicted IoU``. The model (gradient-boosted trees,
``Estimator``) reads 32 numerical features, never an image and never an embedding itself. ``tuning/fit_uncert_estimator.py``
fits it on the train sequences, and the fitted model is ``results/uncert/models/estimator_reid.npz``. With ``unc_source``
"score", u is ``1 - score``; the paper does not use this option.

``FeatureState`` computes the features. It keeps its own small history of the tracker, which holds only what every tracker
writes: the rows ``(track id, box)`` of each frame, and the detections. ``features(t)`` uses the detections of frame t and
the output rows of the frames before t, and ``observe(t)`` then stores the output rows of frame t. So no later frame can
change a feature (``--self-check`` tests this), and a replay of a stored track file gives the same features as the run
that wrote it. The fit uses such a replay. A row that the tracker makes itself, without a detection, is not stored.

The history assigns an output row to the detection with the highest IoU, when that IoU is at least ``MATCH_IOU``.

Features (``FEATURES``). The *candidate* of a detection is the track whose predicted box has the highest IoU with it. A
track is a candidate while fewer than ``ALIVE`` frames have passed since its last output row. Its predicted box is the last output box, moved with
the mean center velocity of the last ``VEL_WIN`` frames.
* Neighborhood: IoU with the candidate; IoU and horizontal gap to the nearest other track and to the nearest other
  detection; the share of the box inside another detection, and of another detection inside the box; the vertical order
  against the other box with the highest IoU (the lower bottom edge is nearer to the camera); the number of detections on
  the predicted box of the candidate.
* History of the candidate: matched frames among the last 10, frames since its last row, its age.
* Image border: the distance to each border, relative to the width or the height of the box.
* Shape and motion against the candidate: width and height against their 90th percentile over the last ``SIZE_WIN`` frames,
  width against the last matched box, the shift of the left and the right edge against the predicted box, score against the
  mean of the last 5 matched scores, the angle and the ratio of the speed to the box and the speed of the history, and the
  speed of the history.
* Appearance: cosine similarity to the stored appearance of the candidate and to that of the nearest other track, their
  difference, and the change of the first one since the last match of the candidate.

The rules
~~~~~~~~~
``uncert_enable`` switches the modification on, and each field ``<name>`` of ``UncertConfig`` is the key ``unc_<name>`` of
the parameters. Each rule has a switch or a neutral value (in brackets). With all of them neutral (``UNCERT_NEUTRAL``), the
tracks equal those of TrackTrack byte by byte (``analysis/check_modifications.py --off``). The modification needs ReID
embeddings. The predicted box and the velocity of a track come from its Kalman filter. "Match" means the first association
stage, which matches the Tracked and the Lost tracks. High and low boxes are the two confidence groups of TrackTrack.

* Uncertainty cost, ``w_u`` (0): each pair costs ``w_u`` u more. With ``w_u_gate``, this term counts only in the test
  against ``match_thr``, not in the choice of the best pair.
* Uncertainty veto, ``wu_le`` (inf), ``wu_veto``: the match also runs without the term ``w_u`` u. When a moving Tracked
  track gets another box, and the leading edge of the box with the term is worse than that of the box without it by more
  than ``wu_le`` (share of the predicted width), the frame uses the match without the term.
* Kalman update, ``kR`` (0): the measurement variance is multiplied by 1 + ``kR`` u.
* Appearance freeze, ``gal_enable`` (False), ``u_g``: the update weight of the track appearance uses 1 - u in place of the
  score, and a box with u > ``u_g`` does not change the appearance.
* Lost-track block, ``u_react`` (1): a Lost track cannot match a box with u > ``u_react``.
* Start block, ``u_birth`` (1), ``birth_blocked``: a box with u > ``u_birth`` starts no track when at least
  ``BIRTH_INSIDE`` of it lies inside the box of a Tracked or Lost track.
* Narrow-box hold, ``a_q`` (0), ``u_a``, ``a_hold``, ``width_trigger``: a Tracked track does not take a matched box that is
  narrower than ``a_q`` times the predicted width and has u > ``u_a``. It keeps its predicted box with a constant size and
  writes it, clipped to the image. After ``a_hold`` such frames in a row, it takes the box, and its size history starts
  again. A box that is wide against the prediction does not trigger the hold, because a vessel that enters grows.
  Second case, ``a_keep`` (inf), ``mode_a_hit``: when the hold starts while another box of the frame fits the track (not
  narrow, u <= ``u_a``, IoU of at least ``a_keep`` with the predicted box), the hold goes on for as long as the matched box
  is narrow, without the test of u and without the limit ``a_hold``, and the refused box stays free for other tracks. With
  ``a_vy0``, the vertical velocity is then 0.
* Shape reset, ``sr_enable`` (False), ``sr_u``, ``sr_x``, ``sr_h``, ``shape_pairs``: a pair uses the overlap in x in place of
  the IoU when u < ``sr_u``, the overlap in x is at least ``sr_x``, the ratio of the heights is below ``sr_h``, and the
  bottom edges differ by at most ``SR_BOTTOM`` of the smaller height. When the track takes such a box, the height of its
  Kalman state and its size history start again. Two guards refuse such a pair when another track looks more like the box:
  ``sr_reid_m2`` (inf), ``sr_margin_mask``, compares the similarities of the second ReID model with a margin, and
  ``sr_reid_guard`` (False) compares those of the first model without one. A finite ``sr_reid_m2`` replaces the other.
* Penalty relief, ``nb_u`` (0), ``penalty_relief``: a low box with u < ``nb_u`` does not pay ``penalty_p`` for a Tracked track
  when each high box in reach of the track overlaps the prediction of another Tracked track more, and the low box fits the
  predicted edges better than each high box.
* Fragment merge, ``fm_enable`` (False), ``fm_fit``, ``fm_margin``, ``fm_low``, ``fragment_merge``: before the match, two
  part boxes of one vessel become their union box when the union fits the prediction of a Tracked track (IoU of at least
  ``fm_fit``, and at least ``fm_margin`` above the better part), the parts lie side by side (``FM_ROWS``, ``FM_GAP``), and no
  other track overlaps them. With ``fm_low``, one of the two can be a low box.
* Direction block, ``dir_dc`` (inf), ``dir_le`` (inf), ``direction_block``: a moving track cannot match a low box whose center
  lies behind its predicted center by at least ``dir_dc`` of the predicted width. With ``dir_le``, a Tracked track also
  cannot match such a high box when a free high box fits its leading edge better by more than ``dir_le``. A track moves when
  its horizontal speed is at least ``DIR_VMIN``.
* Bottom-edge block, ``y2_dn`` (inf), ``y2_dn_lost`` (inf), ``y2_block``: a Tracked (Lost) track cannot match a box whose
  bottom edge is lower than the predicted one by at least ``y2_dn`` (``y2_dn_lost``) of the predicted height.
* Hidden corridor, ``hid_enable`` (False), ``hid_kv``, ``is_hidden``, ``corridor_mask``: a track that goes Lost under the box of
  a nearer track (a lower bottom edge) is marked as hidden until its next match. For a hidden track, a box passes the IoU
  gate when its center is at most ``HID_BASE`` + ``hid_kv`` dt widths from the predicted center (dt: frames since the last
  update), it overlaps the predicted box vertically by ``HID_ROWS``, and it does not overlap another track. The cost of the
  pair does not change. ``hid_cover`` (inf), ``max_cover``: a track is also marked when the matched box of another track
  covers at least this share of its predicted box. ``hid_life`` (1): a hidden track lives this many times longer than
  another Lost track. ``hid_ymin`` (0): the least difference of the bottom edges that makes a track nearer.
* Overlap re-check, ``chk_enable`` (False), ``chk_m``, ``chk_n``, ``chk_iou``, ``recheck``: when the boxes of two matched tracks
  overlap (IoU of at least ``chk_iou``), the appearance of both tracks at the start of the overlap is kept. When it says
  for ``chk_n`` frames in a row, by a margin above ``chk_m``, that the boxes are exchanged, the two tracks exchange their
  boxes. ``chk_live`` (inf): the present appearance may contradict this by at most this margin. ``chk_m2`` (inf): a mean
  margin of both ReID models above this value also counts.
* Duplicate end, ``dup_n`` (0), ``dup_win``, ``dup_in``, ``dup_side``, ``dup_hr``, ``dup_edge``, ``dup_nested``: the younger of two
  Tracked tracks ends when its box and that of the other track were nested in ``dup_n`` of the last ``dup_win`` frames.
* Lost-track output, ``mode`` "b" ("a"), ``b_max``: a Lost track writes its predicted box for up to ``b_max`` frames, while the
  box is fully inside the image.

Two further rules are in the search space, and the selected configuration of the main input switches them off:
* State reset at a loss, ``am_enable`` (False), ``am_q``, ``am_n``, ``am_u``, ``reliable_state``: when a track goes Lost, its Kalman
  state comes from its last reliable boxes (low u, full width, not cut by the border).
* Exit end, ``exit_enable`` (False), ``exit_frac``: a Lost or held track ends when more than ``exit_frac`` of its width is outside
  the left or right border.

The two speed limits in pixels per frame hold for 1920 px and 25 frames per second. ``UncertCore.vscale`` scales them to
another camera, and it is exactly 1 for this dataset.

Usage
~~~~~
    st = FeatureState(im_w, im_h, fps)
    for t in frames:
        X = st.features(t, boxes_xyxy, scores, embeddings)   # (N, 32)
        ...                                                  # the tracker runs
        st.observe(t, [(track_id, (x1, y1, x2, y2)), ...])

    python scripts/detector_uncertainty_lib.py --self-check
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field, fields
from functools import lru_cache
from pathlib import Path

import numpy as np

FEATURE_VERSION = 2
ALIVE = 100          # frames a track stays a candidate after its last output row
VEL_WIN = 10         # frames of history for the center velocity
SIZE_WIN = 50        # frames of history for the size percentiles
KEEP = 100           # output rows kept per track
MATCH_IOU = 0.5      # an output row "used" the detection it overlaps this much
GALLERY_ALPHA = 0.9  # rate of the exponential mean of the stored appearance

FEATURES: tuple[str, ...] = (
    "score", "log_h", "has_cand", "iou_cand", "iou_track2", "gap_track2",
    "iou_det2", "gap_det2", "in_det2", "det2_in", "front", "n_on_cand",
    "hits10", "log_gap", "log_age", "edge_l", "edge_r", "edge_t", "edge_b",
    "log_w_p90", "log_h_p90", "log_w_last", "dx1", "dx2", "score_trend",
    "vel_cos", "log_speed_ratio", "speed_hist", "cos_own", "cos_other", "cos_margin", "cos_delta",
)


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Plain IoU, (N, 4) x (M, 4) x1y1x2y2 -> (N, M)."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    iw = np.minimum(a[:, None, 2], b[None, :, 2]) - np.maximum(a[:, None, 0], b[None, :, 0])
    ih = np.minimum(a[:, None, 3], b[None, :, 3]) - np.maximum(a[:, None, 1], b[None, :, 1])
    inter = np.clip(iw, 0, None) * np.clip(ih, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / np.maximum(area_a[:, None] + area_b[None, :] - inter, 1e-9)


def _inter(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    iw = np.minimum(a[:, None, 2], b[None, :, 2]) - np.maximum(a[:, None, 0], b[None, :, 0])
    ih = np.minimum(a[:, None, 3], b[None, :, 3]) - np.maximum(a[:, None, 1], b[None, :, 1])
    return np.clip(iw, 0, None) * np.clip(ih, 0, None)


def _centre(b) -> np.ndarray:
    return np.array([(b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0])


@dataclass
class _Track:
    tid: int
    first: int
    frames: deque = field(default_factory=lambda: deque(maxlen=KEEP))
    boxes: deque = field(default_factory=lambda: deque(maxlen=KEEP))      # output boxes
    matched: deque = field(default_factory=lambda: deque(maxlen=KEEP))    # (frame, det box, score)
    gallery: np.ndarray | None = None
    last_cos: float | None = None

    def velocity(self) -> np.ndarray:
        """Center velocity (px/frame) over the last VEL_WIN frames of output."""
        f_last = self.frames[-1]
        for f, b in zip(self.frames, self.boxes):
            if f >= f_last - VEL_WIN:
                if f == f_last:
                    return np.zeros(2)
                return (_centre(self.boxes[-1]) - _centre(b)) / (f_last - f)
        return np.zeros(2)

    def predict(self, t: int) -> np.ndarray:
        b = self.boxes[-1]
        c = _centre(b) + self.velocity() * (t - self.frames[-1])
        w, h = b[2] - b[0], b[3] - b[1]
        return np.array([c[0] - w / 2, c[1] - h / 2, c[0] + w / 2, c[1] + h / 2])


class FeatureState:
    """The causal record of one tracker run; see the module docstring."""

    def __init__(self, im_w: float, im_h: float, fps: float = 25.0):
        self.W, self.H = float(im_w), float(im_h)
        self.fps = float(fps)               # speed_hist is per second
        self.names = FEATURES
        self.tracks: dict[int, _Track] = {}
        self._frame: tuple | None = None    # (t, boxes, scores, feats) of the last features() call

    # ── features of frame t (outputs < t only) ───────────────────────────────
    def features(self, t: int, boxes: np.ndarray, scores: np.ndarray, feats: np.ndarray) -> np.ndarray:
        boxes = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
        scores = np.asarray(scores, dtype=np.float64).reshape(-1)
        feats = np.asarray(feats, dtype=np.float64)
        feats = feats / np.maximum(np.linalg.norm(feats, axis=1, keepdims=True), 1e-12)
        self._frame = (t, boxes, scores, feats)
        n = len(boxes)
        X = np.zeros((n, len(self.names)))
        self.cand_ids = np.full(n, -1)      # the candidate track of each detection
        if n == 0:
            return X
        col = {k: i for i, k in enumerate(self.names)}
        alive = [tr for tr in self.tracks.values() if t - tr.frames[-1] < ALIVE]
        P = np.array([tr.predict(t) for tr in alive]).reshape(-1, 4)
        w = np.maximum(boxes[:, 2] - boxes[:, 0], 1e-6)
        h = np.maximum(boxes[:, 3] - boxes[:, 1], 1e-6)
        iou_dt = iou_matrix(boxes, P)
        iou_dd = iou_matrix(boxes, boxes)
        np.fill_diagonal(iou_dd, 0.0)
        inter_dd = _inter(boxes, boxes)
        np.fill_diagonal(inter_dd, 0.0)
        area = w * h
        X[:, col["score"]] = scores
        X[:, col["log_h"]] = np.log(h / self.H)
        X[:, col["iou_det2"]] = iou_dd.max(axis=1) if n > 1 else 0.0
        X[:, col["in_det2"]] = (inter_dd / area[:, None]).max(axis=1) if n > 1 else 0.0
        X[:, col["det2_in"]] = (inter_dd / area[None, :]).max(axis=1) if n > 1 else 0.0
        X[:, col["edge_l"]] = np.clip(boxes[:, 0] / w, 0, 3)
        X[:, col["edge_r"]] = np.clip((self.W - boxes[:, 2]) / w, 0, 3)
        X[:, col["edge_t"]] = np.clip(boxes[:, 1] / h, 0, 3)
        X[:, col["edge_b"]] = np.clip((self.H - boxes[:, 3]) / h, 0, 3)
        if n > 1:
            # horizontal gap to the nearest other detection, in box widths (< 0: overlap)
            gx = np.maximum(boxes[None, :, 0] - boxes[:, None, 2], boxes[:, None, 0] - boxes[None, :, 2])
            np.fill_diagonal(gx, np.inf)
            X[:, col["gap_det2"]] = np.clip(gx.min(axis=1) / w, -1, 3)
        else:
            X[:, col["gap_det2"]] = 3.0
        if len(P):
            iou_on = iou_matrix(P, boxes)                 # (M, N): dets on each track
            n_on = (iou_on > 0.1).sum(axis=1)
        for i in range(n):
            b = boxes[i]
            # vertical order against the most-overlapping other box (track or detection)
            others = [(iou_dd[i, j], boxes[j]) for j in range(n) if j != i]
            c = int(np.argmax(iou_dt[i])) if len(P) and iou_dt[i].max() > 0 else -1
            others += [(iou_dt[i, k], P[k]) for k in range(len(P)) if k != c]
            best = max(others, key=lambda o: o[0], default=(0.0, None))
            if best[0] > 0:
                X[i, col["front"]] = np.clip((b[3] - best[1][3]) / h[i], -1, 1)
            # nearest other track (not the candidate)
            gap, o_best, iou2 = np.inf, -1, 0.0
            for k in range(len(P)):
                if k == c:
                    continue
                iou2 = max(iou2, iou_dt[i, k])
                g = max(P[k, 0] - b[2], b[0] - P[k, 2]) / w[i]
                if g < gap:
                    gap, o_best = g, k
            X[i, col["iou_track2"]] = iou2
            X[i, col["gap_track2"]] = np.clip(gap, -1, 3)
            if c < 0:
                X[i, col["log_gap"]] = np.log1p(ALIVE)
                if o_best >= 0 and alive[o_best].gallery is not None:
                    X[i, col["cos_other"]] = float(feats[i] @ alive[o_best].gallery)
                    X[i, col["cos_margin"]] = -X[i, col["cos_other"]]
                continue
            tr = alive[c]
            self.cand_ids[i] = tr.tid
            X[i, col["has_cand"]] = 1.0
            X[i, col["iou_cand"]] = iou_dt[i, c]
            X[i, col["n_on_cand"]] = n_on[c]
            X[i, col["hits10"]] = sum(1 for m in tr.matched if m[0] >= t - 10)
            X[i, col["log_gap"]] = np.log1p(t - tr.frames[-1])
            X[i, col["log_age"]] = np.log1p(t - tr.first)
            recent = [m for m in tr.matched if m[0] >= t - SIZE_WIN]
            if recent:
                ws = np.array([m[1][2] - m[1][0] for m in recent])
                hs = np.array([m[1][3] - m[1][1] for m in recent])
                X[i, col["log_w_p90"]] = np.log(w[i] / max(np.percentile(ws, 90), 1e-6))
                X[i, col["log_h_p90"]] = np.log(h[i] / max(np.percentile(hs, 90), 1e-6))
                X[i, col["log_w_last"]] = np.log(w[i] / max(ws[-1], 1e-6))
                X[i, col["score_trend"]] = scores[i] - np.mean([m[2] for m in recent[-5:]])
            p = P[c]
            pw = max(p[2] - p[0], 1e-6)
            X[i, col["dx1"]] = np.clip((b[0] - p[0]) / pw, -2, 2)
            X[i, col["dx2"]] = np.clip((b[2] - p[2]) / pw, -2, 2)
            v_hist = tr.velocity()
            dt = max(t - tr.frames[-1], 1)
            v_imp = (_centre(b) - _centre(tr.boxes[-1])) / dt
            nh, ni = np.linalg.norm(v_hist), np.linalg.norm(v_imp)
            X[i, col["vel_cos"]] = float(v_hist @ v_imp) / (nh * ni) if nh > 1e-6 and ni > 1e-6 else 0.0
            X[i, col["log_speed_ratio"]] = np.log((ni + 0.1) / (nh + 0.1))
            X[i, col["speed_hist"]] = min(nh / w[i] * self.fps, 3.0)     # box widths per second
            if tr.gallery is not None:
                own = float(feats[i] @ tr.gallery)
                X[i, col["cos_own"]] = own
                other = (float(feats[i] @ alive[o_best].gallery)
                         if o_best >= 0 and alive[o_best].gallery is not None else 0.0)
                X[i, col["cos_other"]] = other
                X[i, col["cos_margin"]] = own - other
                X[i, col["cos_delta"]] = own - tr.last_cos if tr.last_cos is not None else 0.0
        return X

    # ── outputs of frame t ───────────────────────────────────────────────────
    def observe(self, t: int, outputs) -> None:
        """Store the tracker's output rows of frame t: ``[(track_id, box), ...]``."""
        dets = None
        if self._frame is not None and self._frame[0] == t and len(self._frame[1]):
            dets = self._frame
        for tid, box in outputs:
            box = np.asarray(box, dtype=np.float64)
            tr = self.tracks.get(tid)
            if tr is None:
                tr = self.tracks[tid] = _Track(tid=tid, first=t)
            tr.frames.append(t)
            tr.boxes.append(box)
            if dets is None:
                continue
            ious = iou_matrix(box[None], dets[1])[0]
            j = int(np.argmax(ious))
            if ious[j] < MATCH_IOU:
                continue
            tr.matched.append((t, dets[1][j].copy(), float(dets[2][j])))
            f = dets[3][j]
            if tr.gallery is None:
                tr.gallery, tr.last_cos = f.copy(), 1.0
            else:
                tr.last_cos = float(f @ tr.gallery)
                g = GALLERY_ALPHA * tr.gallery + (1 - GALLERY_ALPHA) * f
                tr.gallery = g / max(np.linalg.norm(g), 1e-12)
        stale = [k for k, tr in self.tracks.items() if t - tr.frames[-1] >= ALIVE]
        for k in stale:
            del self.tracks[k]


# ── The fitted reliability estimator (tuning/fit_uncert_estimator.py) ─────────

MODEL_DIR = Path(__file__).resolve().parent.parent / "results" / "uncert" / "models"


class Estimator:
    """Numpy inference of a fitted estimator (``<model_dir>/estimator_reid.npz``): ``predict(X)`` -> predicted IoU."""

    def __init__(self, model_dir: Path = MODEL_DIR):
        z = np.load(model_dir / "estimator_reid.npz")
        self.names = tuple(str(n) for n in z["names"])
        self.kind = str(z["kind"])
        if self.kind == "trees":
            self.t = {k: z[k] for k in ("feat", "thr", "left", "right", "leaf", "value", "base", "depth")}
            return
        self.mu, self.sd = z["mu"], z["sd"]
        self.W1, self.b1 = z["W1"], z["b1"]
        self.W2 = z["W2"] if "W2" in z.files else None
        self.b2 = z["b2"] if "b2" in z.files else None

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.kind == "trees":
            return np.clip(self._trees(np.asarray(X, dtype=np.float64)), 0.0, 1.0)
        Z = (np.asarray(X, dtype=np.float64) - self.mu) / self.sd
        if self.kind == "logistic":
            a = (Z @ self.W1)[:, 0] + self.b1[0]
        else:
            a = (np.maximum(Z @ self.W1 + self.b1, 0) @ self.W2)[:, 0] + self.b2[0]
        return 1.0 / (1.0 + np.exp(-a))

    def _trees(self, X: np.ndarray) -> np.ndarray:
        """All trees at once: one node index per (row, tree), depth + 1 steps."""
        t = self.t
        n_rows, n_trees = len(X), len(t["feat"])
        tree = np.arange(n_trees)[None, :]
        node = np.zeros((n_rows, n_trees), dtype=np.int64)
        rows = np.arange(n_rows)[:, None]
        for _ in range(int(t["depth"][0]) + 1):
            f = t["feat"][tree, node]
            go_left = X[rows, f] <= t["thr"][tree, node]
            nxt = np.where(go_left, t["left"][tree, node], t["right"][tree, node])
            node = np.where(t["leaf"][tree, node], node, nxt)
        return t["base"][0] + t["value"][tree, node].sum(axis=1)


@lru_cache(maxsize=None)
def _estimator() -> Estimator:
    # MODEL_DIR is read at call time: tune_unlocked.py --root sets it to the models of a data root.
    return Estimator(MODEL_DIR)


# ── The rules (see the module docstring) ─────────────────────────────────────

OBS_KEEP = 150       # matched observations a TrackMemory keeps
BIRTH_INSIDE = 0.8   # start block: least share of the box inside the box of a track
SR_BOTTOM = 0.15     # shape reset: largest difference of the bottom edges (share of the smaller height)
EDGE_PX = 2.0        # a box this close to the left or right border is cut by it

# Values of the keys that a parameter set does not give. A search gives each key of a rule that is on.
UNCERT_DEFAULTS: dict = {
    "unc_source": "est",
    "unc_kR": 0.0, "unc_w_u": 0.0, "unc_w_u_gate": False,
    "unc_a_q": 0.7, "unc_u_a": 0.0, "unc_a_hold": 10,
    "unc_am_enable": True, "unc_am_q": 0.85, "unc_am_n": 15, "unc_am_u": 0.5,
    "unc_mode": "a", "unc_b_max": 25,
    "unc_exit_enable": True, "unc_exit_frac": 0.5,
    "unc_u_react": 0.9, "unc_u_birth": 0.6,
    "unc_sr_enable": False, "unc_sr_u": 0.3, "unc_sr_x": 0.7, "unc_sr_h": 0.6,
    "unc_sr_reid_guard": False,
    "unc_gal_enable": True, "unc_u_g": 0.6,
}
# Hidden corridor, direction block, penalty relief and overlap re-check: all off. The other values act only with the switch on.
UNCERT_V3_DEFAULTS: dict = {
    "unc_hid_enable": False, "unc_hid_kv": 0.072,
    "unc_dir_dc": float("inf"),
    "unc_nb_u": 0.0,
    "unc_chk_enable": False, "unc_chk_m": 0.02, "unc_chk_n": 5, "unc_chk_iou": 0.3,
}
# Fragment merge: off.
UNCERT_V4_DEFAULTS: dict = {
    "unc_hid_ymin": 0.0,
    "unc_fm_enable": False, "unc_fm_fit": 0.7, "unc_fm_margin": 0.2, "unc_fm_low": False,
}
# Bottom-edge block, duplicate end and the two extensions of the overlap re-check: all off.
UNCERT_V5_DEFAULTS: dict = {"unc_y2_dn": float("inf"), "unc_y2_dn_lost": float("inf"), "unc_chk_live": float("inf"),
                                "unc_dup_n": 0, "unc_dup_win": 150, "unc_dup_in": 0.8, "unc_dup_side": 0.15,
                                "unc_dup_hr": 0.8, "unc_dup_edge": 0.01, "unc_chk_m2": float("inf")}
# Uncertainty veto, the second-model guard of the shape reset, and the extensions of the narrow-box hold, of the direction
# block and of the hidden corridor: all off.
UNCERT_V7_DEFAULTS: dict = {"unc_wu_le": float("inf"), "unc_sr_reid_m2": float("inf"),
                            "unc_a_keep": float("inf"), "unc_a_vy0": False, "unc_dir_le": float("inf"),
                            "unc_hid_cover": float("inf"), "unc_hid_life": 1.0}
# Each rule off: the tracks equal those of TrackTrack.
UNCERT_NEUTRAL: dict = {
    **UNCERT_DEFAULTS,
    "unc_kR": 0.0, "unc_w_u": 0.0, "unc_a_q": 0.0, "unc_am_enable": False,
    "unc_mode": "a", "unc_exit_enable": False, "unc_u_react": 1.0, "unc_u_birth": 1.0,
    "unc_sr_enable": False, "unc_gal_enable": False,
    **UNCERT_V3_DEFAULTS,
    **UNCERT_V4_DEFAULTS,
}
HID_ROWS = 0.5      # hidden corridor: least vertical overlap of the box and the predicted box (share of the smaller height)
HID_BASE = 0.5      # hidden corridor: half-width at the loss (share of the width of the last box)
HID_EPS = 1e-6      # hidden corridor: a pair passes the IoU gate by this margin
FM_ROWS = 0.7       # fragment merge: least vertical overlap of the two parts (share of the smaller height)
FM_GAP = 0.1        # fragment merge: largest horizontal gap of the two parts (share of the width of the union)
DIR_VMIN = 0.5      # direction block and uncertainty veto: least horizontal speed of a moving track (px/frame)
# Search ranges of the hidden corridor, the direction block and the penalty relief. A value is searched only when the switch
# of its rule is on. The ranges of the overlap re-check and of the later keys are in tuning/tune_unlocked.py (OWN_RANGES).
UNCERT_V3_SEARCH: dict[str, tuple] = {
    "unc_hid_kv": (0.01, 0.10), "unc_dir_dc": (0.05, 0.15), "unc_nb_u": (0.1, 0.6),
}
UNCERT_V3_STUDY_KEYS: tuple[str, ...] = ("unc_hid_enable", "unc_hid_kv", "unc_dir_dc", "unc_nb_u")
# Search ranges. A pair of two bools or strings is a categorical, and int bounds give an int. unc_source ("est") and
# unc_gal_enable (on) are not searched.
UNCERT_SEARCH: dict[str, tuple] = {
    "unc_kR": (0.0, 20.0), "unc_w_u": (0.0, 0.5), "unc_w_u_gate": (False, True),
    "unc_a_q": (0.5, 0.9), "unc_u_a": (0.0, 0.8), "unc_a_hold": (1, 30),
    "unc_am_enable": (False, True), "unc_am_q": (0.7, 0.95), "unc_am_n": (5, 30),
    "unc_am_u": (0.2, 0.8),
    "unc_mode": ("a", "b"), "unc_b_max": (1, 100),
    "unc_exit_enable": (False, True), "unc_exit_frac": (0.3, 0.9),
    "unc_u_react": (0.5, 1.0), "unc_u_birth": (0.3, 1.0),
    "unc_sr_enable": (False, True), "unc_sr_u": (0.1, 0.6), "unc_sr_x": (0.5, 0.9),
    "unc_sr_h": (0.4, 0.85), "unc_sr_reid_guard": (False, True),
    "unc_u_g": (0.2, 1.0),
}
UNCERT_KEYS: tuple[str, ...] = ("uncert_enable", *UNCERT_DEFAULTS)


def suggest_uncert_v3(trial) -> dict:
    """The keys of the hidden corridor, the direction block and the penalty relief of one Optuna trial: the sampled values,
    and the neutral value for a rule that is off."""
    out = dict(UNCERT_V3_DEFAULTS)
    out["unc_hid_enable"] = trial.suggest_categorical("unc_hid_enable", [False, True])
    if out["unc_hid_enable"]:
        out["unc_hid_kv"] = trial.suggest_float("unc_hid_kv", *UNCERT_V3_SEARCH["unc_hid_kv"], log=True)
    if trial.suggest_categorical("unc_dir_on", [False, True]):
        out["unc_dir_dc"] = trial.suggest_float("unc_dir_dc", *UNCERT_V3_SEARCH["unc_dir_dc"])
    if trial.suggest_categorical("unc_nb_on", [False, True]):
        out["unc_nb_u"] = trial.suggest_float("unc_nb_u", *UNCERT_V3_SEARCH["unc_nb_u"])
    return {k: out[k] for k in UNCERT_V3_STUDY_KEYS}


@dataclass(frozen=True)
class UncertConfig:
    source: str
    kR: float
    w_u: float
    w_u_gate: bool
    a_q: float
    u_a: float
    a_hold: int
    am_enable: bool
    am_q: float
    am_n: int
    am_u: float
    mode: str
    b_max: int
    exit_enable: bool
    exit_frac: float
    u_react: float
    u_birth: float
    sr_enable: bool
    sr_u: float
    sr_x: float
    sr_h: float
    sr_reid_guard: bool
    gal_enable: bool
    u_g: float
    hid_enable: bool
    hid_kv: float
    dir_dc: float
    nb_u: float
    chk_enable: bool
    chk_m: float
    chk_n: int
    chk_iou: float
    hid_ymin: float
    fm_enable: bool
    fm_fit: float
    fm_margin: float
    fm_low: bool
    y2_dn: float = float("inf")          # bottom-edge block, Tracked tracks
    y2_dn_lost: float = float("inf")     # bottom-edge block, Lost tracks
    chk_live: float = float("inf")       # overlap re-check: test of the present appearance
    dup_n: int = 0                       # duplicate end (0 = off)
    dup_win: int = 150
    dup_in: float = 0.8
    dup_side: float = 0.15
    dup_hr: float = 0.8
    dup_edge: float = 0.01
    chk_m2: float = float("inf")         # overlap re-check: mean margin of both ReID models
    wu_le: float = float("inf")          # uncertainty veto
    sr_reid_m2: float = float("inf")     # shape reset: guard on the second ReID model
    a_keep: float = float("inf")         # narrow-box hold, second case: least IoU of the other box
    a_vy0: bool = False                  # narrow-box hold, second case: vertical velocity 0
    dir_le: float = float("inf")         # direction block of a high box with a worse leading edge
    hid_cover: float = float("inf")      # hidden corridor: mark by the covered share
    hid_life: float = 1.0                # hidden corridor: life of a hidden track in units of max_time_lost


def uncert_config(params: dict) -> UncertConfig | None:
    """The configuration of the modification, or None when ``uncert_enable`` is not set."""
    if not params.get("uncert_enable"):
        return None
    p = {**UNCERT_DEFAULTS, **UNCERT_V3_DEFAULTS, **UNCERT_V4_DEFAULTS, **UNCERT_V5_DEFAULTS, **UNCERT_V7_DEFAULTS, **params}
    cfg = UncertConfig(**{f.name: p[f"unc_{f.name}"] for f in fields(UncertConfig)})
    if cfg.source not in ("est", "score") or cfg.mode not in ("a", "b"):
        raise ValueError(f"uncert: bad unc_source {cfg.source!r} or unc_mode {cfg.mode!r}")
    return cfg


class TrackMemory:
    """The matched boxes of one track since its last size reset:
    ``(frame, cx, cy, w, h, u, width / rolling p90 width, cut by the border)``,
    and the count of its narrow-box hold."""

    def __init__(self, im_w: float):
        self.W = float(im_w)
        self.obs: deque = deque(maxlen=OBS_KEEP)
        self.a_run = 0
        self.a_kept = False              # the hold is of the second case (unc_a_keep)

    def add(self, frame: int, box, u: float) -> None:
        w, h = float(box[2] - box[0]), float(box[3] - box[1])
        ws = [o[3] for o in list(self.obs)[-(SIZE_WIN - 1):]] + [w]
        ratio = w / max(float(np.percentile(ws, 90)), 1e-6)
        cut = bool(box[0] <= EDGE_PX or box[2] >= self.W - EDGE_PX)
        self.obs.append((frame, float(box[0] + box[2]) / 2, float(box[1] + box[3]) / 2,
                         w, h, float(u), ratio, cut))

    def reset(self) -> None:
        self.obs.clear()

    def reliable(self, cfg: UncertConfig) -> list:
        """The last am_n reliable boxes: u <= am_u, full width, not cut by the border."""
        return [o for o in self.obs
                if o[5] <= cfg.am_u and o[6] >= cfg.am_q and not o[7]][-cfg.am_n:]


def reliable_state(mem: TrackMemory, cfg: UncertConfig, t: int):
    """``(cx, cy, w, h, vx, vy)`` at frame t from the reliable frames, or None (< 2)."""
    rel = mem.reliable(cfg)
    if len(rel) < 2:
        return None
    a = np.array([o[:7] for o in rel], dtype=float)
    T, cx, cy = a[:, 0], a[:, 1], a[:, 2]
    tm = T.mean()
    var = float(((T - tm) ** 2).sum())
    vx = float(((T - tm) * (cx - cx.mean())).sum()) / var if var > 0 else 0.0
    vy = float(((T - tm) * (cy - cy.mean())).sum()) / var if var > 0 else 0.0
    return (cx.mean() + vx * (t - tm), cy.mean() + vy * (t - tm),
            float(np.median(a[:, 3])), float(np.median(a[:, 4])), vx, vy)


def width_trigger(cfg: UncertConfig, det_w: float, u: float, pred_w: float) -> bool:
    """Narrow-box hold: the box is narrower than ``a_q`` times the predicted width, and u > ``u_a``.

    The reference is the predicted width, not the width of earlier boxes. When a vessel leaves the image, or when
    another vessel covers it slowly, its box narrows by a few pixels in each frame and the Kalman filter follows. When
    the detector splits a vessel, the width drops at once."""
    return cfg.a_q > 0 and u > cfg.u_a and det_w < cfg.a_q * pred_w


def _iou1(a, b) -> float:
    iw = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    ih = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    i = iw * ih
    return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i)


def own_box(cfg: UncertConfig, pred, pred_w: float, widths, boxes, u, d: int) -> bool:
    """Narrow-box hold, second case: a box k other than ``d`` is not narrow, has an IoU of at least ``a_keep`` with the
    predicted box ``pred`` of the track, and has u <= ``u_a``. ``widths``, ``boxes`` (x1 y1 x2 y2) and ``u`` hold every box."""
    return any(k != d and widths[k] >= cfg.a_q * pred_w and _iou1(pred, boxes[k]) >= cfg.a_keep and u[k] <= cfg.u_a
               for k in range(len(boxes)))


def mode_a_hit(cfg: UncertConfig, mem: "TrackMemory", det_w: float, u: float, pred_w: float, own_ok) -> bool:
    """Narrow-box hold: True when the Tracked track does not take its matched box. The first frame of a hold calls
    ``own_ok()`` (``own_box``) and stores in ``mem.a_kept`` whether the hold is of the second case. In that case the test of
    the width decides, without the test of u. With ``a_keep`` infinite, the function is ``width_trigger``."""
    if not np.isfinite(cfg.a_keep):
        return width_trigger(cfg, det_w, u, pred_w)
    if mem.a_run == 0:
        mem.a_kept = False
    elif mem.a_kept:
        return cfg.a_q > 0 and det_w < cfg.a_q * pred_w
    hit = width_trigger(cfg, det_w, u, pred_w)
    if hit and mem.a_run == 0:
        mem.a_kept = bool(own_ok())
    return hit


def max_cover(p, boxes) -> float:
    """The largest share of the area of the box ``p`` that one of ``boxes`` (x1 y1 x2 y2) covers (0.0: no box)."""
    B = np.asarray(boxes, float).reshape(-1, 4)
    if not len(B):
        return 0.0
    iw = np.clip(np.minimum(p[2], B[:, 2]) - np.maximum(p[0], B[:, 0]), 0, None)
    ih = np.clip(np.minimum(p[3], B[:, 3]) - np.maximum(p[1], B[:, 1]), 0, None)
    return float((iw * ih / max((p[2] - p[0]) * (p[3] - p[1]), 1e-9)).max())


def outside_frac(box, im_w: float) -> float:
    """Share of the box width outside the left or right border."""
    w = max(float(box[2] - box[0]), 1e-6)
    return max(-float(box[0]), float(box[2]) - im_w, 0.0) / w


def inside_image(box, im_w: float, im_h: float) -> bool:
    """True when the box lies fully inside the image. A box with a width or a height of 0 or less is no box (the Kalman
    size of a Lost track can pass 0): False, so the Lost-track output writes no row for it."""
    return (box[2] > box[0] and box[3] > box[1]
            and box[0] >= 0 and box[1] >= 0 and box[2] <= im_w and box[3] <= im_h)


def clip_box(box, im_w: float, im_h: float) -> np.ndarray:
    return np.array([min(max(box[0], 0.0), im_w), min(max(box[1], 0.0), im_h),
                     min(max(box[2], 0.0), im_w), min(max(box[3], 0.0), im_h)])


def shape_pairs(cfg: UncertConfig, trk: np.ndarray, det: np.ndarray, u: np.ndarray, why=None):
    """Shape reset: ``(mask, overlap in x)``, both (tracks, detections), or None when it is off or no pair qualifies.
    ``why`` (a dict or a list, for a ``tracktrack_lib.StageRecorder``) receives the inner values. It is only written."""
    if not cfg.sr_enable or len(trk) == 0 or len(det) == 0:
        return None
    trk, det = np.asarray(trk, float).reshape(-1, 4), np.asarray(det, float).reshape(-1, 4)
    inter = np.minimum(trk[:, None, 2], det[None, :, 2]) - np.maximum(trk[:, None, 0], det[None, :, 0])
    union = np.maximum(trk[:, None, 2], det[None, :, 2]) - np.minimum(trk[:, None, 0], det[None, :, 0])
    xiou = np.clip(inter, 0, None) / np.maximum(union, 1e-9)
    ht, hd = trk[:, 3] - trk[:, 1], det[:, 3] - det[:, 1]
    hmin = np.minimum(ht[:, None], hd[None, :])
    hratio = hmin / np.maximum(np.maximum(ht[:, None], hd[None, :]), 1e-9)
    bottom = np.abs(trk[:, None, 3] - det[None, :, 3]) <= SR_BOTTOM * hmin
    mask = (np.asarray(u)[None, :] < cfg.sr_u) & (xiou >= cfg.sr_x) & (hratio < cfg.sr_h) & bottom
    if why is not None:
        why.update(xiou=xiou, hratio=hratio, bottom=bottom)
    return (mask, xiou) if mask.any() else None


def is_hidden(pred, occluders: np.ndarray, ymin: float = 0.0) -> bool:
    """Hidden corridor: True when the box of a nearer track covers any part of ``pred``. The bottom edge of a nearer
    track is lower than that of ``pred`` by more than ``ymin`` times the height of ``pred``. ``occluders`` is (N, 4)
    x1y1x2y2: the boxes of the other tracks of this frame."""
    occ = np.asarray(occluders, float).reshape(-1, 4)
    p = np.asarray(pred, float)
    if len(occ) == 0:
        return False
    return bool(((occ[:, 3] > p[3] + ymin * (p[3] - p[1])) & (_inter(p[None], occ)[0] > 0)).any())


def corridor_mask(pred, w_last: float, dt: int, boxes: np.ndarray, kv: float, why=None) -> np.ndarray:
    """Hidden corridor: which ``boxes`` (N, 4) lie in the corridor of a hidden Lost track. The center is at most
    (``HID_BASE`` + ``kv`` dt) ``w_last`` from the predicted center, and the vertical overlap with the predicted box is at
    least ``HID_ROWS`` of the smaller height."""
    p, D = np.asarray(pred, float), np.asarray(boxes, float).reshape(-1, 4)
    off = (D[:, 0] + D[:, 2]) / 2 - (p[0] + p[2]) / 2
    ok = np.abs(off) <= HID_BASE * w_last + kv * w_last * dt
    rows = np.minimum(p[3], D[:, 3]) - np.maximum(p[1], D[:, 1])
    hmin = np.minimum(p[3] - p[1], D[:, 3] - D[:, 1])
    if why is not None:                                  # for a StageRecorder; only written
        why.update(off=np.abs(off), limit=HID_BASE * w_last + kv * w_last * dt, rows=rows >= HID_ROWS * hmin)
    return ok & (rows >= HID_ROWS * hmin)


def fragment_merge(cfg: UncertConfig, pred: np.ndarray, claim: np.ndarray, boxes: np.ndarray,
                   n_high: int, iou_gate: float, why=None) -> list:
    """Fragment merge: ``[(a, b, U)]``, the pairs of boxes that merge into their union box U, or ``[]``
    (off or none). ``boxes`` holds the high boxes (columns < ``n_high``) and then the low
    ones. Both boxes of a pair are high boxes, or (``fm_low``) at least one is: a track takes a pair
    with a low box only when no pair of two high boxes qualifies for it. ``pred`` (T, 4) holds the predicted boxes of the
    Tracked, Lost and New tracks, ``claim`` marks the tracks that can claim a merge (Tracked). For a
    claiming track i, a pair qualifies when the rows of a and b overlap by ``FM_ROWS`` x the smaller
    height, their x-gap is at most ``FM_GAP`` x the width of U, IoU(U, pred_i) >= ``fm_fit`` and >=
    the larger single IoU + ``fm_margin``, and neither box has an IoU above ``iou_gate`` with the
    prediction of another track. Each track takes its best pair (the largest IoU(U, pred_i)), in track
    order, and a box joins one pair at most."""
    B = np.asarray(boxes, float).reshape(-1, 4)
    if not cfg.fm_low:
        B = B[:n_high]
    if not cfg.fm_enable or n_high == 0 or len(B) < 2 or len(pred) == 0:
        return []
    P = np.asarray(pred, float).reshape(-1, 4)
    I = iou_matrix(P, B)
    used, out = set(), []
    for i in np.flatnonzero(claim):
        free = (np.delete(I, i, axis=0).max(axis=0) <= iou_gate) if len(P) > 1 else np.ones(len(B), dtype=bool)
        best = None
        for a in range(n_high):
            for b in range(a + 1, len(B)):
                if a in used or b in used or not (free[a] and free[b]):
                    continue
                if min(B[a, 3], B[b, 3]) - max(B[a, 1], B[b, 1]) < FM_ROWS * min(B[a, 3] - B[a, 1], B[b, 3] - B[b, 1]):
                    continue
                U = np.array([min(B[a, 0], B[b, 0]), min(B[a, 1], B[b, 1]), max(B[a, 2], B[b, 2]), max(B[a, 3], B[b, 3])])
                if max(B[a, 0], B[b, 0]) - min(B[a, 2], B[b, 2]) > FM_GAP * (U[2] - U[0]):
                    continue
                iu = float(iou_matrix(P[i][None], U[None])[0, 0])
                if iu < cfg.fm_fit or iu < max(I[i, a], I[i, b]) + cfg.fm_margin:
                    continue
                key = (b < n_high, iu)                   # two high boxes first, then the best fit
                if best is None or key > best[0]:
                    best = (key, a, b, U)
        if best is not None:
            used |= {best[1], best[2]}
            out.append(best[1:])
            if why is not None:                          # for a StageRecorder; only written
                why.append((int(i), int(best[1]), int(best[2]), best[0][1], float(max(I[i, best[1]], I[i, best[2]]))))
    return out


def direction_block(cfg: UncertConfig, trk: np.ndarray, vx: np.ndarray, det: np.ndarray, n_high: int,
                    tracked=None, gate: float = 0.0, iou_p1=None, iou_all=None, why=None, vscale: float = 1.0):
    """Direction block: ``(tracks, detections)`` mask of the pairs that cannot match, or None (off or no block). A low box
    (column >= ``n_high``) is blocked for a track when |vx| is at least ``DIR_VMIN`` and the center of the box lies behind
    the predicted center by at least ``dir_dc`` times the predicted width. With ``dir_le`` finite, a high box j that lies
    behind in the same way is also blocked for a Tracked track i (``tracked``) when another high box k
      1. passes the IoU gate for i (``iou_p1``, the IoU of the association, above ``gate``) and is not wider than the
         predicted box,
      2. overlaps no other track (``iou_all``, the plain IoU of the rows of ``trk`` and then of the New tracks, at most
         ``gate``; the rows of the hidden Lost tracks are 0), and
      3. fits the leading edge better: the error of j minus that of k is above ``dir_le``."""
    if not np.isfinite(cfg.dir_dc) or len(trk) == 0 or len(det) == 0:
        return None
    trk, det, vx = np.asarray(trk, float).reshape(-1, 4), np.asarray(det, float).reshape(-1, 4), np.asarray(vx, float)
    wp = np.maximum(trk[:, 2] - trk[:, 0], 1e-6)
    dcx = (det[None, :, 0] + det[None, :, 2]) / 2 - ((trk[:, 0] + trk[:, 2]) / 2)[:, None]
    low = np.arange(len(det)) >= n_high
    vmin = DIR_VMIN * vscale                             # px/frame limit, scaled to the camera
    g = (low[None, :] & (np.abs(vx) >= vmin)[:, None] & (dcx * vx[:, None] < 0)
         & (np.abs(dcx) / wp[:, None] >= cfg.dir_dc))
    if why is not None:                                  # for a StageRecorder; only written
        why.update(dc=np.abs(dcx) / wp[:, None], vx=vx, le={})
    if np.isfinite(cfg.dir_le) and n_high:
        behind = (dcx * vx[:, None] < 0) & (np.abs(dcx) / wp[:, None] >= cfg.dir_dc)
        wide = (det[:, 2] - det[:, 0])[None, :] <= wp[:, None]
        hi = np.arange(len(det)) < n_high
        for i in np.flatnonzero(np.asarray(tracked, bool) & (np.abs(vx) >= vmin)):
            for j in np.flatnonzero(behind[i, :n_high]):
                k = (iou_p1[i] > gate) & wide[i] & hi
                k[j] = False
                k &= np.delete(iou_all, i, axis=0).max(axis=0, initial=0.0) <= gate          # k is free of other tracks
                if not k.any():
                    continue
                e = 2 if vx[i] > 0 else 0
                le = np.abs(det[:, e] - trk[i, e]) / wp[i]
                if why is not None:
                    why["le"][(int(i), int(j))] = float(le[j] - le[k].min())
                if le[j] - le[k].min() > cfg.dir_le:
                    g[i, j] = True
    return g if g.any() else None


def y2_block(cfg: UncertConfig, trk: np.ndarray, tracked: np.ndarray, det: np.ndarray, why=None):
    """Bottom-edge block: ``(tracks, dets)`` mask of the pairs that cannot match, or None (off or no block). A pair is
    blocked when ``(y2_det - y2_pred) / h_pred`` is at least ``y2_dn`` (Tracked track) or ``y2_dn_lost``
    (Lost track). ``trk`` is the predicted boxes, ``tracked`` the boolean state of each track."""
    if not (np.isfinite(cfg.y2_dn) or np.isfinite(cfg.y2_dn_lost)) or len(trk) == 0 or len(det) == 0:
        return None
    T, D = np.asarray(trk, float).reshape(-1, 4), np.asarray(det, float).reshape(-1, 4)
    y2s = (D[None, :, 3] - T[:, None, 3]) / np.maximum(T[:, 3] - T[:, 1], 1)[:, None]
    g = np.where(np.asarray(tracked, bool)[:, None], y2s >= cfg.y2_dn, y2s >= cfg.y2_dn_lost)
    if why is not None:                                  # for a StageRecorder; only written
        why.update(y2=y2s)
    return g if g.any() else None


def penalty_relief(cfg: UncertConfig, trk: np.ndarray, tracked: np.ndarray, det: np.ndarray,
                   n_high: int, u: np.ndarray, penalty_p: float, iou_gate: float, why=None):
    """Penalty relief: ``(tracks, dets)`` added cost (``-penalty_p`` at a relieved pair), or None (off or none).
    A Tracked track whose reachable high boxes (IoU > ``iou_gate``) all overlap another Tracked
    track's prediction more than its own gets relief for a low box when its largest relative edge
    error is smaller than that of every high box of the frame and its u is below ``nb_u``.
    ``tracked`` is the boolean state of each track, ``det`` is high then low boxes."""
    if cfg.nb_u <= 0 or len(trk) == 0 or len(det) <= n_high or n_high == 0:
        return None
    T, D = np.asarray(trk, float).reshape(-1, 4), np.asarray(det, float).reshape(-1, 4)
    pw, ph = np.maximum(T[:, 2] - T[:, 0], 1e-6)[:, None], np.maximum(T[:, 3] - T[:, 1], 1e-6)[:, None]
    E = np.maximum.reduce([np.abs(D[None, :, 0] - T[:, None, 0]) / pw, np.abs(D[None, :, 2] - T[:, None, 2]) / pw,
                           np.abs(D[None, :, 1] - T[:, None, 1]) / ph, np.abs(D[None, :, 3] - T[:, None, 3]) / ph])
    iou = iou_matrix(T, D)
    low_ok = (np.arange(len(D)) >= n_high) & (np.asarray(u) < cfg.nb_u)
    if why is not None:                                  # for a StageRecorder; only written
        why.update(edge_error=E)
    add = np.zeros_like(E)
    for i in np.flatnonzero(tracked):
        reach = iou[i, :n_high] > iou_gate
        if not reach.any():
            continue
        closer = (iou[:, :n_high] > iou[i, :n_high][None, :]) & tracked[:, None]
        closer[i] = False
        if not closer[:, reach].any(axis=0).all():
            continue
        add[i, low_ok & (E[i] < E[i, :n_high].min())] = -penalty_p
    return add if add.any() else None


def sr_margin_mask(S2: np.ndarray, mu: float) -> np.ndarray:
    """Shape reset: the (tracks, boxes) mask of the pairs that the guard on the second ReID model refuses:
    ``max_k S2_kj - S2_ij > mu`` with k over every other track. ``S2`` is (tracks, boxes), at least 2 tracks."""
    other = np.stack([np.delete(S2, i, axis=0).max(axis=0) for i in range(len(S2))])
    return other - S2 > mu


def wu_leading_edge(kf_box, vx: float, det_box) -> float:
    """The leading-edge error of a box: ``|edge_box - edge_KF|`` / the predicted width. The leading edge is
    x2 when ``vx`` > 0 and x1 otherwise. ``kf_box`` and ``det_box`` are x1 y1 x2 y2."""
    e = 2 if vx > 0 else 0
    return abs(float(det_box[e]) - float(kf_box[e])) / float(kf_box[2] - kf_box[0])


def wu_veto(cfg: UncertConfig, m_wu, m_cf, kf_boxes, vxs, tracked, det_boxes, why=None, vscale: float = 1.0) -> bool:
    """Uncertainty veto: True when the frame uses the matches without the ``w_u`` term (``m_cf``). ``m_wu`` and ``m_cf`` are
    the lists of ``[track, det]`` with and without ``w_u``. A track counts when both match it, the boxes differ,
    it is Tracked (``tracked[i]``) and ``|vxs[i]|`` (the horizontal Kalman velocity) is at least ``DIR_VMIN``. The veto
    holds when ``wu_leading_edge`` of the ``w_u`` box minus that of the other box is above ``cfg.wu_le``."""
    if not np.isfinite(cfg.wu_le):
        return False
    a, b = {int(t): int(d) for t, d in m_wu}, {int(t): int(d) for t, d in m_cf}
    vmin = DIR_VMIN * vscale
    for i in a.keys() & b.keys():
        if a[i] == b[i] or not tracked[i] or abs(vxs[i]) < vmin:
            continue
        if why is not None:                              # for a StageRecorder; only written
            why.append((int(i), a[i], b[i], wu_leading_edge(kf_boxes[i], vxs[i], det_boxes[a[i]])
                        - wu_leading_edge(kf_boxes[i], vxs[i], det_boxes[b[i]])))
        if (wu_leading_edge(kf_boxes[i], vxs[i], det_boxes[a[i]])
                - wu_leading_edge(kf_boxes[i], vxs[i], det_boxes[b[i]])) > cfg.wu_le:
            return True
    return False


def dup_nested(cfg: UncertConfig, a, b, im_w: float):
    """Duplicate end: the width of the outer box when boxes ``a`` and ``b`` (x1, y1, x2, y2) are nested, else None. The inner
    box lies inside the outer box (``dup_in`` of its area), the side and bottom edges differ by at most ``dup_side`` of the
    outer size, the inner height is at most ``dup_hr`` of the outer height, and no box is near the left or right border
    (``dup_edge`` of the image width)."""
    o, i = (a, b) if (a[2] - a[0]) * (a[3] - a[1]) >= (b[2] - b[0]) * (b[3] - b[1]) else (b, a)
    wo, ho, wi, hi = o[2] - o[0], o[3] - o[1], i[2] - i[0], i[3] - i[1]
    if wi <= 0 or hi <= 0 or wo <= 0:
        return None
    iw = max(0., min(o[2], i[2]) - max(o[0], i[0]))
    ih = max(0., min(o[3], i[3]) - max(o[1], i[1]))
    if min(a[0], b[0]) <= cfg.dup_edge * im_w or max(a[2], b[2]) >= (1 - cfg.dup_edge) * im_w:
        return None
    ok = (iw * ih / (wi * hi) >= cfg.dup_in and max(abs(o[0] - i[0]), abs(o[2] - i[2])) <= cfg.dup_side * wo
          and abs(o[3] - i[3]) <= cfg.dup_side * ho and hi <= cfg.dup_hr * ho)
    return wo if ok else None


def recheck(cfg: UncertConfig, state: dict, ids, tfeat, dfeat, dbox: np.ndarray, matches,
            tfeat2=None, dfeat2=None, why=None) -> list:
    """The matches after the overlap re-check (a new list of ``[track, det]``; ``matches`` stays).
    ``state`` is the caller's dict, keyed by the unordered pair of track ids: ``{id: snapshot, ..., "n": count}``.
    ``ids[i]`` and ``tfeat[i]`` belong to track i, ``dfeat[j]`` and ``dbox[j]`` to box j. A pair whose
    boxes overlap by ``chk_iou`` keeps the features of its first frame; after ``chk_n`` frames in a row
    with a margin above ``chk_m`` the two boxes swap, with no gate, and the count restarts. The snapshots
    of a pair that is not matched and overlapping in this frame are deleted. With ``chk_m2`` finite,
    ``tfeat2`` and ``dfeat2`` (the second model) are needed, and a frame also counts when the mean of the
    two snapshot margins is above ``chk_m2``."""
    use2 = np.isfinite(cfg.chk_m2)
    if use2 and (tfeat2 is None or dfeat2 is None):
        raise ValueError("uncert: unc_chk_m2 is on, but no second-model embeddings were given")
    m = [list(x) for x in matches]
    seen = set()
    I = iou_matrix(dbox, dbox) if len(m) > 1 else None
    for p in range(len(m)):
        for q in range(p + 1, len(m)):
            (i, a), (j, b) = m[p], m[q]
            if I[a, b] < cfg.chk_iou:
                continue
            key = (min(ids[i], ids[j]), max(ids[i], ids[j]))
            seen.add(key)
            if key not in state:
                state[key] = {ids[i]: np.array(tfeat[i], copy=True), ids[j]: np.array(tfeat[j], copy=True), "n": 0}
                if use2:
                    state[key][("2", ids[i])], state[key][("2", ids[j])] = tfeat2[i].copy(), tfeat2[j].copy()
            st = state[key]
            si, sj = st[ids[i]], st[ids[j]]
            mg = float(si @ dfeat[b] + sj @ dfeat[a] - si @ dfeat[a] - sj @ dfeat[b])
            live = float(tfeat[i] @ dfeat[b] + tfeat[j] @ dfeat[a] - tfeat[i] @ dfeat[a] - tfeat[j] @ dfeat[b])
            ok = mg > cfg.chk_m and live >= -cfg.chk_live
            mean2 = None
            if use2 and not ok:
                ui, uj = st[("2", ids[i])], st[("2", ids[j])]
                m2 = float(ui @ dfeat2[b] + uj @ dfeat2[a] - ui @ dfeat2[a] - uj @ dfeat2[b])
                ok = (mg + m2) / 2 > cfg.chk_m2
                mean2 = (mg + m2) / 2
            st["n"] = st["n"] + 1 if ok else 0
            if why is not None:                          # for a StageRecorder; only written
                why.append((int(ids[i]), int(ids[j]), mg, live, mean2,
                            int(st["n"]), bool(st["n"] >= cfg.chk_n)))
            if st["n"] >= cfg.chk_n:
                m[p][1], m[q][1] = b, a
                st["n"] = 0
    for key in [k for k in state if k not in seen]:
        del state[key]
    return m


def birth_blocked(cfg: UncertConfig, box, u: float, trk_boxes: np.ndarray, why=None) -> bool:
    """Start block: True when no new track may start on this box."""
    if u <= cfg.u_birth or len(trk_boxes) == 0:
        return False
    b = np.asarray(box, float)
    area = max((b[2] - b[0]) * (b[3] - b[1]), 1e-9)
    if why is not None:                                  # for a StageRecorder; only written
        why.update(u=float(u), inside=float((_inter(b[None], np.asarray(trk_boxes, float)) / area).max()), limit=BIRTH_INSIDE)
    return bool((_inter(b[None], np.asarray(trk_boxes, float)) / area).max() >= BIRTH_INSIDE)


def file_rounded(x: float, y: float, w: float, h: float) -> tuple:
    """A box as a track file stores it (``%.2f``) and as ``read_rows`` reads it back."""
    x, y, w, h = (float(f"{v:.2f}") for v in (x, y, w, h))
    return x, y, x + w, y + h


class UncertCore:
    """The state of the modification in one run: the history of the tracker and the estimator. The estimator was fitted on
    the embeddings of ``clipreid_sibenikreid418``."""

    def __init__(self, cfg: UncertConfig, im_w: float, im_h: float, fps: float = 25.0):
        self.cfg, self.W, self.H = cfg, float(im_w), float(im_h)
        self.vscale = (float(im_w) / 1920.0) * (25.0 / float(fps))   # px/frame constants: exactly 1.0 at 1920 px and 25 fps
        self.est = _estimator() if cfg.source == "est" else None
        self.state = FeatureState(im_w, im_h, fps) if self.est else None
        self.capture: list | None = None    # set to [] to collect (t, X) per frame

    def frame_u(self, t: int, boxes, scores, feats=None) -> np.ndarray:
        """u of every detection of frame t, from the detections and the rows < t."""
        scores = np.asarray(scores, dtype=np.float64).reshape(-1)
        if self.est is None:
            return 1.0 - scores
        X = self.state.features(t, np.asarray(boxes, dtype=np.float64), scores, feats)
        if self.capture is not None:
            self.capture.append((t, X))
        return 1.0 - self.est.predict(X)

    def observe(self, t: int, rows) -> None:
        """Store the rows written from a detection: ``[(track_id, x, y, w, h)]``."""
        if self.state is not None:
            self.state.observe(t, [(tid, file_rounded(x, y, w, h)) for tid, x, y, w, h in rows])


# ── Self-check ───────────────────────────────────────────────────────────────

def _self_check() -> None:
    T, D = 120, 8

    def make(seed):
        r = np.random.default_rng(seed)
        frames = []
        for t in range(1, T + 1):
            n = int(r.integers(0, 4))
            x = r.uniform(0, 900, n)
            y = r.uniform(0, 400, n)
            b = np.stack([x, y, x + r.uniform(20, 200, n), y + r.uniform(10, 80, n)], 1)
            frames.append((t, b, r.uniform(0.2, 1, n), r.normal(size=(n, D)),
                           [(int(k), b[k] + r.normal(0, 2, 4)) for k in range(n)]))
        return frames

    def run(frames):
        st = FeatureState(1000, 500)
        out = []
        for t, b, s, f, o in frames:
            out.append(st.features(t, b, s, f))
            st.observe(t, o)
        return out

    a = make(1)
    ref = run(a)
    for cut in (10, 60, 119):
        b = a[:cut] + make(100 + cut)[cut:]      # every frame after `cut` changed
        got = run(b)
        for t in range(cut):
            assert np.array_equal(ref[t], got[t]), f"feature of frame {t + 1} changed by frames > {cut}"
    assert any(np.abs(x).sum() > 0 for x in ref)
    # A track that moves right 5 px/frame predicts the next box exactly.
    st = FeatureState(1000, 500)
    for t in range(1, 12):
        bx = np.array([[100 + 5 * t, 200, 200 + 5 * t, 250]])
        X = st.features(t, bx, [0.9], np.ones((1, D)))
        st.observe(t, [(1, bx[0])])
    c = {k: i for i, k in enumerate(FEATURES)}
    assert abs(X[0, c["iou_cand"]] - 1.0) < 1e-9 and abs(X[0, c["vel_cos"]] - 1.0) < 1e-9, X
    assert X[0, c["hits10"]] == 10 and X[0, c["n_on_cand"]] == 1
    # fps: speed_hist is per second, so fps 30 gives 30/25 x the fps-25 value on the same input (below the 3.0 cap)
    st30 = FeatureState(1000, 500, fps=30)
    for t in range(1, 12):
        bx = np.array([[100 + 5 * t, 200, 200 + 5 * t, 250]])
        X30 = st30.features(t, bx, [0.9], np.ones((1, D)))
        st30.observe(t, [(1, bx[0])])
    s25, s30 = X[0, c["speed_hist"]], X30[0, c["speed_hist"]]
    assert 0 < s25 < 2.4 and abs(s30 - s25 * 30 / 25) < 1e-12, (s25, s30)

    # State reset, narrow-box hold, shape reset and start block.
    cfg = uncert_config({"uncert_enable": True, "unc_am_q": 0.85, "unc_am_u": 0.5, "unc_am_n": 15})
    assert uncert_config({}) is None and uncert_config({"uncert_enable": False}) is None
    m = TrackMemory(1000)
    m.add(0, (0, 100, 200, 150), 0.05)           # cut by the left border: never reliable
    for t in range(1, 31):                       # 200 px wide, moving +4 px/frame
        m.add(t, (4 * t, 100, 4 * t + 200, 150), 0.05)
    for t in range(31, 41):                      # partial occlusion: 160 px (0.8 x p90)
        m.add(t, (4 * t, 100, 4 * t + 160, 150), 0.05)
    cx, cy, w, h, vx, vy = reliable_state(m, cfg, 50)
    assert abs(vx - 4) < 1e-9 and vy == 0 and w == 200 and h == 50, (vx, w)
    assert abs(cx - (4 * 50 + 100)) < 1e-9 and cy == 125
    cfg_a = uncert_config({"uncert_enable": True, "unc_a_q": 0.7, "unc_u_a": 0.2})
    assert width_trigger(cfg_a, 130, 0.5, 200) and not width_trigger(cfg_a, 150, 0.5, 200)
    assert not width_trigger(cfg_a, 130, 0.1, 200) and not width_trigger(cfg_a, 300, 0.5, 200)
    assert not width_trigger(uncert_config({**UNCERT_NEUTRAL, "uncert_enable": True}), 1, 1.0, 200)
    m.add(41, (0, 0, 10, 10), 0.9)
    assert len(m.reliable(cfg)) == 15 and m.reliable(cfg)[-1][0] == 30   # 31..41 not reliable
    m.reset()
    assert reliable_state(m, cfg, 50) is None
    assert outside_frac((-60, 0, 40, 10), 1000) == 0.6 and outside_frac((950, 0, 1050, 10), 1000) == 0.5
    assert inside_image((0, 0, 1000, 500), 1000, 500) and not inside_image((-1, 0, 10, 10), 1000, 500)
    assert not inside_image((960, 535, 940, 525), 1000, 600) and not inside_image((10, 10, 10, 20), 1000, 600)
    # shape reset: a tall box and its hull box (same x, bottom edges 6 px apart)
    cfg_sr = uncert_config({"uncert_enable": True, "unc_sr_enable": True, "unc_sr_u": 0.3,
                            "unc_sr_x": 0.7, "unc_sr_h": 0.6})
    trk = np.array([[1686, 258, 1920, 851], [1686, 728, 1920, 851]])
    det = np.array([[1677, 728, 1860, 857]])
    mask, xiou = shape_pairs(cfg_sr, trk, det, np.array([0.1]))
    assert mask[0, 0] and not mask[1, 0] and abs(xiou[0, 0] - 174 / 243) < 1e-9   # same shape: no reset
    assert shape_pairs(cfg_sr, trk, det, np.array([0.5])) is None                    # u too high
    cfg_b = uncert_config({"uncert_enable": True, "unc_u_birth": 0.5})
    assert birth_blocked(cfg_b, (10, 10, 20, 20), 0.6, np.array([[0, 0, 100, 100]]))
    assert not birth_blocked(cfg_b, (10, 10, 20, 20), 0.4, np.array([[0, 0, 100, 100]]))
    assert not birth_blocked(cfg_b, (95, 10, 105, 20), 0.6, np.array([[0, 0, 100, 100]]))
    assert file_rounded(1.004, 2.006, 3.0, 4.0)[:3] == (1.0, 2.01, 4.0)
    # Neutral values and the configuration.
    assert uncert_config({**UNCERT_NEUTRAL, "uncert_enable": True}).dir_dc == float("inf")
    c3 = uncert_config({"uncert_enable": True, "unc_hid_enable": True, "unc_dir_dc": 0.1, "unc_nb_u": 0.3,
                        "unc_chk_enable": True, "unc_chk_n": 2})
    assert c3.hid_enable and c3.hid_kv == 0.072 and c3.chk_n == 2 and c3.chk_m == 0.02
    assert set(UNCERT_V3_DEFAULTS).isdisjoint(UNCERT_KEYS)
    assert set(UNCERT_V4_DEFAULTS).isdisjoint(UNCERT_KEYS) and set(UNCERT_V4_DEFAULTS).isdisjoint(UNCERT_V3_DEFAULTS)
    # Hidden corridor: the mark (a nearer box covers any part) and the corridor.
    pred = (100, 100, 200, 200)
    assert is_hidden(pred, np.array([[150, 150, 250, 300]]))
    assert not is_hidden(pred, np.array([[150, 50, 250, 150]]))          # behind (smaller y2)
    assert not is_hidden(pred, np.array([[200, 150, 300, 300]]))         # nearer, touches only
    assert not is_hidden(pred, np.zeros((0, 4)))
    assert is_hidden(pred, np.array([[150, 150, 250, 200.5]]))           # y2 larger by 0.5 px
    assert not is_hidden(pred, np.array([[150, 150, 250, 200.5]]), ymin=0.01)   # margin 1 px
    assert is_hidden(pred, np.array([[150, 150, 250, 201.5]]), ymin=0.01)
    # Fragment merge: two halves of the predicted box merge; not when another track overlaps a half, not when off.
    cm4 = uncert_config({"uncert_enable": True, "unc_fm_enable": True})
    halves = np.array([[100, 100, 155, 200], [150, 102, 200, 198], [400, 100, 500, 200]], float)
    fm = fragment_merge(cm4, np.array([pred]), np.array([True]), halves, 3, 0.03)
    assert len(fm) == 1 and fm[0][:2] == (0, 1) and fm[0][2].tolist() == [100, 100, 200, 200], fm
    assert fragment_merge(cm4, np.array([pred, (150, 100, 210, 200)]), np.array([True, False]), halves, 3, 0.03) == []
    assert fragment_merge(uncert_config({"uncert_enable": True}), np.array([pred]), np.array([True]), halves, 3, 0.03) == []
    assert fragment_merge(cm4, np.array([pred]), np.array([True]), halves, 1, 0.03) == []       # b is a low box
    cl = uncert_config({"uncert_enable": True, "unc_fm_enable": True, "unc_fm_low": True})
    assert len(fragment_merge(cl, np.array([pred]), np.array([True]), halves, 1, 0.03)) == 1
    assert fragment_merge(cl, np.array([pred]), np.array([True]), halves, 0, 0.03) == []        # no high box
    cm = corridor_mask(pred, 100.0, 10, np.array([[190, 100, 290, 200], [210, 100, 310, 200],
                                                    [140, 160, 240, 260], [140, 150, 240, 250]], float), 0.05)
    assert cm.tolist() == [True, False, False, True], cm              # offset 90 / 110 of 100; rows 40 / 50 of 100
    # Direction block: a low box behind the motion by at least dir_dc x width.
    cd = uncert_config({"uncert_enable": True, "unc_dir_dc": 0.1})
    trk = np.array([[100, 100, 200, 200]] * 2, float)
    det = np.array([[85, 100, 185, 200], [115, 100, 215, 200], [85, 100, 185, 200]], float)   # center -15, +15, -15
    g = direction_block(cd, trk, np.array([2.0, 0.3]), det, 2)
    assert g.tolist() == [[False, False, True], [False, False, False]], g    # only the low column, only the fast track
    assert direction_block(uncert_config({"uncert_enable": True}), trk, np.array([2.0, 2.0]), det, 2) is None
    assert direction_block(cd, trk, np.array([2.0, 0.3]), det, 2, vscale=0.5).tolist() == [[False, False, True], [False, False, True]]
    assert direction_block(cd, trk, np.array([2.0, 0.3]), det, 2, vscale=5.0) is None        # limit 2.5 > 2.0
    assert UncertCore(cd, 1920, 1080).vscale == 1.0 and UncertCore(cd, 1920, 1080, 25).vscale == 1.0
    assert UncertCore(cd, 640, 480, 14).vscale == (640 / 1920.0) * (25.0 / 14)
    assert UncertCore(cd, 1920, 1080, 50).vscale == 0.5 and UncertCore(cd, 960, 540, 25).vscale == 0.5
    # Direction block with unc_dir_le: the box j (leading-edge error 0.2) is blocked when the free box k (0.04) has a better edge by > key.
    kf = np.array([[178.5, 769.7, 451.4, 846.4]])
    dd = np.array([[242.1, 771.2, 453.0, 846.2], [172.4, 770.5, 347.9, 836.0]])
    dkw = dict(tracked=[True], gate=0.031, iou_p1=np.array([[0.747, 0.523]]), iou_all=np.array([[0.747, 0.523]]))
    for le, hit in ((0.19, True), (0.22, False), (float("inf"), False)):
        cl = uncert_config({"uncert_enable": True, "unc_dir_dc": 0.0503, "unc_dir_le": le})
        g = direction_block(cl, kf, np.array([-2.71]), dd, 2, **dkw)
        assert (g is not None and g.tolist() == [[True, False]]) == hit, (le, g)
    cl = uncert_config({"uncert_enable": True, "unc_dir_dc": 0.0503, "unc_dir_le": 0.19})
    g = direction_block(cl, kf, np.array([-2.71]), dd, 2, **{**dkw, "tracked": [False]})
    assert g is None or not g.any(), g                                       # only a Tracked track gets the new block
    g = direction_block(cl, kf, np.array([-2.71]), dd, 2, **{**dkw, "iou_all": np.array([[0.747, 0.523], [0.1, 0.5]])})
    assert g is None or not g.any(), g                                       # another track owns k: k is not free
    # Narrow-box hold, second case (unc_a_keep): it starts only with another box that fits, and then holds without the test of u.
    ca = uncert_config({"uncert_enable": True, "unc_a_q": 0.8, "unc_u_a": 0.3, "unc_a_keep": 0.5})
    assert uncert_config({"uncert_enable": True}).a_keep == float("inf") and set(UNCERT_V7_DEFAULTS).isdisjoint(UNCERT_KEYS)
    mem = TrackMemory(1920.0)
    assert mode_a_hit(ca, mem, 60.0, 0.5, 100.0, lambda: True) and mem.a_kept        # narrow, u 0.5 > u_a, another box fits: second case
    mem.a_run = 1
    assert mode_a_hit(ca, mem, 60.0, 0.1, 100.0, lambda: False)                      # during the hold: no test of u
    mem.a_run, mem.a_kept = 0, False
    assert mode_a_hit(ca, mem, 60.0, 0.5, 100.0, lambda: False) and not mem.a_kept   # no other box fits: first case
    mem.a_run = 1
    assert not mode_a_hit(ca, mem, 60.0, 0.1, 100.0, lambda: True)                   # the first case keeps the test of u
    off = uncert_config({"uncert_enable": True, "unc_a_q": 0.8, "unc_u_a": 0.3})
    assert mode_a_hit(off, TrackMemory(1920.0), 60.0, 0.5, 100.0, lambda: 1 / 0)      # key off: own_ok is never called
    bx = [(0, 0, 60, 100), (2, 0, 102, 100), (0, 0, 100, 100)]
    assert own_box(ca, (0, 0, 100, 100), 100.0, [60, 100, 100], bx, [0.1, 0.1, 0.1], 0)               # box 1 fits
    assert not own_box(ca, (0, 0, 100, 100), 100.0, [60, 100, 100], bx[:2], [0.1, 0.5], 0)            # u 0.5 > u_a
    assert not own_box(ca, (0, 0, 100, 100), 100.0, [60, 70], [bx[0], (30, 0, 100, 100)], [0.1, 0.1], 0)   # narrow (70 < 80)
    assert not own_box(ca, (0, 0, 100, 100), 100.0, [60, 100], [bx[0], (60, 0, 160, 100)], [0.1, 0.1], 0)  # IoU 0.25 < 0.5
    assert max_cover((0, 0, 10, 10), []) == 0.0 and abs(max_cover((0, 0, 10, 10), [(5, 0, 20, 10), (0, 0, 2, 10)]) - 0.5) < 1e-12
    # Penalty relief: every high box in reach belongs more to another Tracked track.
    ce = uncert_config({"uncert_enable": True, "unc_nb_u": 0.3})
    T = np.array([[0, 0, 100, 100], [60, 0, 160, 100]], float)
    Dd = np.array([[70, 0, 170, 100], [5, 0, 105, 100]], float)
    ad = penalty_relief(ce, T, np.array([True, True]), Dd, 1, np.array([0.1, 0.1]), 0.2, 0.1)
    assert ad.tolist() == [[0.0, -0.2], [0.0, 0.0]], ad
    assert penalty_relief(ce, T, np.array([True, True]), Dd, 1, np.array([0.1, 0.5]), 0.2, 0.1) is None   # u too high
    assert penalty_relief(ce, T, np.array([False, True]), Dd, 1, np.array([0.1, 0.1]), 0.2, 0.1) is None  # Lost: no relief
    assert penalty_relief(uncert_config({"uncert_enable": True}), T, np.array([True, True]), Dd, 1,
                          np.array([0.1, 0.1]), 0.2, 0.1) is None
    # Overlap re-check: the counter, the exchange and the unordered pair key.
    ck = uncert_config({"uncert_enable": True, "unc_chk_enable": True, "unc_chk_m": 0.02, "unc_chk_n": 2,
                        "unc_chk_iou": 0.3})
    e1, e2 = np.array([1.0, 0.0]), np.array([0.0, 1.0])
    box = np.array([[0, 0, 100, 100], [10, 0, 110, 100]], float)
    df = np.stack([e2, e1])                                  # box 0 looks like track 2, box 1 like track 1
    st: dict = {}
    assert recheck(ck, st, [1, 2], [e1, e2], df, box, [[0, 0], [1, 1]]) == [[0, 0], [1, 1]]   # count 1
    assert list(st) == [(1, 2)] and st[(1, 2)]["n"] == 1
    assert recheck(ck, st, [1, 2], [e1, e2], df, box, [[1, 1], [0, 0]]) == [[1, 0], [0, 1]]   # reversed order: count 2, swap
    assert st[(1, 2)]["n"] == 0
    far = np.array([[0, 0, 100, 100], [500, 0, 600, 100]], float)
    recheck(ck, st, [1, 2], [e1, e2], df, far, [[0, 0], [1, 1]])
    assert st == {}                                          # no overlap: the snapshot is deleted
    recheck(ck, st, [1, 2], [e1, e2], df, box, [[0, 0], [1, 1]])
    assert len(st) == 1
    recheck(ck, st, [1, 2], [e1, e2], df, box, [[0, 0]])
    assert st == {}                                          # one track unmatched: deleted
    same = np.stack([e1, e2])                                # correct pairing: margin -2, no count
    recheck(ck, st, [1, 2], [e1, e2], same, box, [[0, 0], [1, 1]])
    assert st[(1, 2)]["n"] == 0
    # Bottom-edge block, and the test of the present appearance in the overlap re-check.
    cy = uncert_config({"uncert_enable": True, "unc_y2_dn": 0.5, "unc_y2_dn_lost": 0.8})
    ty = np.array([[0, 0, 100, 100]] * 2, float)
    dy = np.array([[0, 55, 100, 155], [0, 85, 100, 185]], float)       # bottom edge 55 and 85 below the prediction
    assert y2_block(cy, ty, np.array([True, False]), dy).tolist() == [[True, True], [False, True]]
    assert y2_block(uncert_config({"uncert_enable": True}), ty, np.array([True, True]), dy) is None
    # old snapshots say "swap" (margin +2), the live features say "keep" (live margin -2)
    snap = lambda: {(1, 2): {1: e2.copy(), 2: e1.copy(), "n": 0}}
    dk = np.stack([e1, e2])
    for key, swapped in (("unc_chk_live", False), (None, True)):
        c1 = uncert_config({"uncert_enable": True, "unc_chk_enable": True, "unc_chk_n": 1, **({key: 0.5} if key else {})})
        assert (recheck(c1, snap(), [1, 2], [e1, e2], dk, box, [[0, 0], [1, 1]]) == [[0, 1], [1, 0]]) == swapped
    # Duplicate end: a part inside a vessel with an aligned bottom edge; a pair near the border is refused.
    cd = uncert_config({"uncert_enable": True, "unc_dup_n": 3})
    assert dup_nested(cd, [100, 100, 300, 200], [100, 130, 300, 200], 1920.) == 200
    assert dup_nested(cd, [100, 100, 300, 200], [100, 110, 300, 200], 1920.) is None       # inner too tall
    assert dup_nested(cd, [100, 100, 300, 200], [150, 130, 250, 150], 1920.) is None       # bottom not aligned
    assert dup_nested(cd, [10, 100, 300, 200], [10, 130, 300, 200], 1920.) is None         # at the border
    assert uncert_config({"uncert_enable": True}).dup_n == 0
    # Overlap re-check with both ReID models: model 1 says keep (-2), model 2 says swap (+2), the mean 0 beats -0.5 only.
    keep = lambda: {(1, 2): {1: e1.copy(), 2: e2.copy(), ("2", 1): e2.copy(), ("2", 2): e1.copy(), "n": 0}}
    for key, swapped in ((-0.5, True), (None, False)):
        c2 = uncert_config({"uncert_enable": True, "unc_chk_enable": True, "unc_chk_n": 1, **({"unc_chk_m2": key} if key is not None else {})})
        r = recheck(c2, keep(), [1, 2], [e1, e2], dk, box, [[0, 0], [1, 1]], [e2, e1], dk)
        assert (r == [[0, 1], [1, 0]]) == swapped
    try:
        recheck(c1.__class__(**{**c1.__dict__, "chk_m2": 0.2}), {}, [1, 2], [e1, e2], dk, box, [[0, 0], [1, 1]])
        raise AssertionError("no error without second embeddings")
    except ValueError:
        pass
    # Shape reset, guard on the second ReID model: row 0 is the own track. Margin of box 0: 0.9 - 0.5 = 0.4, of box 1: 0.1 - 0.3 = -0.2.
    S2 = np.array([[0.5, 0.3], [0.9, 0.1]])
    assert sr_margin_mask(S2, 0.28).tolist() == [[True, False], [False, False]]
    assert sr_margin_mask(S2, 0.5).sum() == 0
    assert uncert_config({"uncert_enable": True}).sr_reid_m2 == float("inf")
    # Uncertainty veto: one track moves right, KF box 100-200 (width 100). The w_u box ends at 236, the other at 200.
    cw = uncert_config({"uncert_enable": True, "unc_wu_le": 0.03})
    kf, dbx = [np.array([100., 0., 200., 50.])], [np.array([100., 0., 236., 50.]), np.array([100., 0., 200., 50.])]
    assert abs(wu_leading_edge(kf[0], 1.0, dbx[0]) - 0.36) < 1e-9 and wu_leading_edge(kf[0], -1.0, dbx[0]) == 0.0
    assert wu_veto(cw, [[0, 0]], [[0, 1]], kf, [1.0], [True], dbx)                       # 0.36 - 0 > 0.03
    assert not wu_veto(cw, [[0, 1]], [[0, 0]], kf, [1.0], [True], dbx)                   # the w_u box is the better one
    assert not wu_veto(cw, [[0, 0]], [[0, 0]], kf, [1.0], [True], dbx)                   # same box
    assert not wu_veto(cw, [[0, 0]], [[0, 1]], kf, [0.4], [True], dbx)                   # |vx| < DIR_VMIN
    assert wu_veto(cw, [[0, 0]], [[0, 1]], kf, [0.4], [True], dbx, vscale=0.5)           # limit 0.25: the track counts
    assert not wu_veto(cw, [[0, 0]], [[0, 1]], kf, [1.0], [True], dbx, vscale=3.0)       # limit 1.5: it does not
    assert not wu_veto(cw, [[0, 0]], [[0, 1]], kf, [1.0], [False], dbx)                  # not Tracked
    assert not wu_veto(cw, [[0, 0]], [], kf, [1.0], [True], dbx)                         # the track has no other match
    assert not wu_veto(uncert_config({"uncert_enable": True}), [[0, 0]], [[0, 1]], kf, [1.0], [True], dbx)   # key off
    print("detector_uncertainty_lib self-check: OK")


if __name__ == "__main__":
    import sys
    if "--self-check" in sys.argv:
        _self_check()
    else:
        print(__doc__)
