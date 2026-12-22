"""
evaluate.py
-----------
Programmatic TrackEval wrapper — no temp files, no CLI.

Public API
~~~~~~~~~~
    evaluate_sequence(tracker_lines, gt_file, seq_info) -> dict

Returned dict contains at minimum:
    IDSW, FN, FP, MOTA, IDF1, HOTA,
    IDSW_corrected, IDSW_net  (see ``count_corrected_switches``),
    ID_reuse                  (see ``identity_events``)

Design notes
~~~~~~~~~~~~
* TrackEval metric classes (CLEAR, Identity, HOTA) each expose
  ``eval_sequence(data)`` which accepts an in-memory data dict.
  We build that dict directly from parsed lines so the hot loop in
  tune_botsort.py avoids any I/O beyond reading the already-cached GT files.

* GT rows with conf == 0 are "ignore" annotations and are excluded from
  evaluation (standard MOTChallenge convention).

* The similarity matrix at each frame is the IoU matrix between GT boxes
  and tracker boxes (values ∈ [0, 1]; higher = better).
  CLEAR uses a default acceptance threshold of 0.5 IoU.

Occlusion-aware evaluation (``occlusion_aware=True``, off by default)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
The GT has no box while a vessel is fully hidden, so a tracker box that keeps
the hidden vessel's ID at the right place counts as an FP. With the option on:

* A *gap* is a run of missing frames between two boxes of one GT id. A gap is
  *inside the image* unless both of its end boxes touch the left or right image
  border (``GAP_EDGE_PX``): then the vessel left the image and came back.
* In each frame of a gap inside the image, the GT box is interpolated linearly
  between the two end boxes (evaluation only, so the future end box is allowed).
* A tracker box in such a frame is *neutral* (removed, so it is neither TP nor
  FP) when CLEAR leaves it unmatched, its IoU with the interpolated box is
  >= ``OA_IOU``, and its ID is the ID that CLEAR matched to that GT last before
  the gap. A box with another ID, or far from the interpolated box, stays an FP.
  A box that CLEAR matches to a visible vessel stays that vessel's TP: without
  this condition, the removal of such a box would turn that vessel's TP into an FN.

The pass that finds the neutral boxes runs CLEAR's matching frame by frame, so
"the ID matched last before the gap" is CLEAR's own state. It counts the
switches it sees and raises unless they equal CLEAR's IDSW on the filtered
boxes. ``OA_neutral`` in the result is the number of removed boxes.
``python scripts/evaluate.py --self-check`` tests the option.

Edge-ignore evaluation (``edge_ignore=True``, off by default, a secondary metric)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
The annotator starts a vessel that enters at the left or right border some
frames after the detector sees it, and ends an exiting vessel some frames before
it is gone. Measured on 67 sequences (116 entries and 116
exits not cut by the clip ends): the first/last GT box is 56/105 px wide
(median), and the detector sees the vessel 2 frames earlier/later (median), p95
11 (entries) and 16 (exits) frames, with detector boxes up to 196 px wide (p95).
With the option on, a tracker box is *neutral* (removed) when CLEAR leaves it
unmatched, it touches the same border as the first (last) box of a GT track
segment that starts (ends) at the left or right border (``EI_EDGE_PX``; a GT gap
ends one segment and starts the next), it is at most ``EI_W_RATIO`` of the image
width wide, its vertical extent overlaps that GT box with a 1-D IoU of at least
``EI_YIOU``, and its frame is one of the ``EI_FRAMES`` frames before the
segment's first box (after its last box, and never past the next segment). It runs in the same
CLEAR pass as the occlusion-aware option and can be combined with it;
``EI_neutral`` in the result is the number of removed boxes. Only FP, and the
metrics that use FP (MOTA, IDF1, HOTA), can change: an unmatched box never
carries an ID switch.

Objective J
~~~~~~~~~~~
``j_objective()`` is the objective of the detector-uncertainty studies:
``IDSW + ID_reuse + 0.02 max(0, FN - FN_ref) + 0.02 max(0, FP - FP_ref)
+ 0.001 (FN + FP - FN_ref - FP_ref)``, with occlusion-aware FN and FP.
"""

from pathlib import Path
from typing import Any

import numpy as np

# ─────────────────────────────────────────────────────────────────────────────
# TrackEval import — graceful error message
# ─────────────────────────────────────────────────────────────────────────────
try:
    from trackeval.metrics import CLEAR, HOTA, Identity
except ImportError as exc:
    raise ImportError(
        "TrackEval is required — install it with:\n"
        "  pip install trackeval\n"
        "or:  pip install git+https://github.com/JonathonLuiten/TrackEval.git"
    ) from exc


# ─────────────────────────────────────────────────────────────────────────────
# Parsing helpers
# ─────────────────────────────────────────────────────────────────────────────

def _parse_mot_lines(lines: list[str]) -> dict[int, list[tuple]]:
    """
    Parse MOT-format text lines into a per-frame dict.

    Each entry is a tuple: (track_id, x1, y1, x2, y2)
    Boxes are stored in [x1, y1, x2, y2] format (converted from x,y,w,h).
    """
    by_frame: dict[int, list] = {}
    for raw in lines:
        line = raw.strip()
        if not line:
            continue
        p = line.split(",")
        frame    = int(p[0])
        track_id = int(p[1])
        x, y, w, h = float(p[2]), float(p[3]), float(p[4]), float(p[5])
        x1, y1, x2, y2 = x, y, x + w, y + h
        by_frame.setdefault(frame, []).append((track_id, x1, y1, x2, y2))
    return by_frame


def _parse_gt_file(gt_file: Path) -> dict[int, list[tuple]]:
    """
    Parse a MOTChallenge GT file, skipping rows with conf == 0 (ignore regions).

    GT format: frame, id, x, y, w, h, conf, class, visibility
    Returns per-frame dict of (track_id, x1, y1, x2, y2).
    """
    by_frame: dict[int, list] = {}
    for raw in gt_file.read_text().splitlines():
        line = raw.strip()
        if not line:
            continue
        p = line.split(",")
        conf = int(float(p[6]))
        if conf == 0:
            continue   # ignore annotation — not used in evaluation
        frame    = int(p[0])
        track_id = int(p[1])
        x, y, w, h = float(p[2]), float(p[3]), float(p[4]), float(p[5])
        x1, y1, x2, y2 = x, y, x + w, y + h
        by_frame.setdefault(frame, []).append((track_id, x1, y1, x2, y2))
    return by_frame


# ─────────────────────────────────────────────────────────────────────────────
# IoU computation
# ─────────────────────────────────────────────────────────────────────────────

def _iou(a: tuple[float, float, float, float],
         b: tuple[float, float, float, float]) -> float:
    """Compute IoU between two boxes given as (x1, y1, x2, y2)."""
    ix1 = max(a[0], b[0])
    iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2])
    iy2 = min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter == 0.0:
        return 0.0
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    return inter / (area_a + area_b - inter)


def _iou_matrix(gt_boxes: list, tr_boxes: list) -> np.ndarray:
    """
    Return an (N_gt × N_tr) IoU matrix.
    Each row is a GT box; each column is a tracker box.
    """
    n, m = len(gt_boxes), len(tr_boxes)
    mat = np.zeros((n, m), dtype=np.float64)
    for i, g in enumerate(gt_boxes):
        for j, t in enumerate(tr_boxes):
            mat[i, j] = _iou(g[1:], t[1:])   # skip the track_id at index 0
    return mat


# ─────────────────────────────────────────────────────────────────────────────
# TrackEval data dict construction
# ─────────────────────────────────────────────────────────────────────────────

def build_trackeval_data(
    gt_by_frame: dict[int, list],
    tr_by_frame: dict[int, list],
    num_frames: int,
    frame_start: int = 1,
) -> dict[str, Any]:
    """
    Build the in-memory data dict expected by TrackEval metric classes.

    Parameters
    ----------
    gt_by_frame, tr_by_frame : dicts keyed by GLOBAL frame number.
    num_frames               : total number of frames in the sequence (seqLength).
    frame_start              : global frame number of the first image (from seq_info
                               "frame_start" — e.g. 628 for vid2_0001, 1 for vid1_0001).

    Keys in returned dict
    ---------------------
    num_timesteps        : total frames in the sequence
    num_gt_ids           : number of unique GT track IDs
    num_tracker_ids      : number of unique tracker track IDs
    num_gt_dets          : total GT detections (conf==1 rows)
    num_tracker_dets     : total tracker detections
    gt_ids               : list of int arrays, one per frame
    tracker_ids          : list of int arrays, one per frame
    similarity_scores    : list of (N_gt × N_tr) float64 IoU arrays
    gt_id_map            : {raw GT id -> 0-indexed TrackEval id}
    tr_id_map            : {raw tracker id -> 0-indexed TrackEval id}
    """
    # TrackEval uses gt_ids and tracker_ids as direct array indices internally
    # (e.g. prev_timestep_tracker_id[gt_ids_t[...]]).  The raw IDs from the
    # GT file (1-based or arbitrary) would index out of bounds.
    # Build stable 0-indexed remapping from all IDs seen across the sequence.
    all_raw_gt_ids = sorted({
        r[0]
        for frame_idx in range(frame_start, frame_start + num_frames)
        for r in gt_by_frame.get(frame_idx, [])
    })
    all_raw_tr_ids = sorted({
        r[0]
        for frame_idx in range(frame_start, frame_start + num_frames)
        for r in tr_by_frame.get(frame_idx, [])
    })
    gt_id_map = {raw: idx for idx, raw in enumerate(all_raw_gt_ids)}
    tr_id_map = {raw: idx for idx, raw in enumerate(all_raw_tr_ids)}

    gt_ids_per_frame:   list[np.ndarray] = []
    tr_ids_per_frame:   list[np.ndarray] = []
    sim_scores_per_frame: list[np.ndarray] = []

    for frame_idx in range(frame_start, frame_start + num_frames):
        gt_frame = gt_by_frame.get(frame_idx, [])
        tr_frame = tr_by_frame.get(frame_idx, [])

        gt_ids_per_frame.append(
            np.array([gt_id_map[r[0]] for r in gt_frame], dtype=int)
        )
        tr_ids_per_frame.append(
            np.array([tr_id_map[r[0]] for r in tr_frame], dtype=int)
        )

        if gt_frame and tr_frame:
            sim_scores_per_frame.append(_iou_matrix(gt_frame, tr_frame))
        else:
            sim_scores_per_frame.append(
                np.empty((len(gt_frame), len(tr_frame)), dtype=np.float64)
            )

    all_gt_ids_flat = np.concatenate(gt_ids_per_frame) if gt_ids_per_frame else np.array([], dtype=int)
    all_tr_ids_flat = np.concatenate(tr_ids_per_frame) if tr_ids_per_frame else np.array([], dtype=int)

    return {
        "num_timesteps":     num_frames,
        "num_gt_ids":        len(all_raw_gt_ids),
        "num_tracker_ids":   len(all_raw_tr_ids),
        "num_gt_dets":       int(all_gt_ids_flat.size),
        "num_tracker_dets":  int(all_tr_ids_flat.size),
        "gt_ids":            gt_ids_per_frame,
        "tracker_ids":       tr_ids_per_frame,
        "similarity_scores": sim_scores_per_frame,
        "gt_id_map":         gt_id_map,
        "tr_id_map":         tr_id_map,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Metric instantiation (module-level singletons — avoid reconstructing each call)
# ─────────────────────────────────────────────────────────────────────────────

def _make_metrics() -> tuple:
    """Return (clear_metric, identity_metric, hota_metric).

    TrackEval 1.3.0 dropped get_default_config(); metrics accept an optional
    config dict directly.  THRESHOLD=0.5 is already the built-in default.
    PRINT_CONFIG is silenced so module import doesn't spam the console.
    """
    return (
        CLEAR({"THRESHOLD": 0.5, "PRINT_CONFIG": False}),
        Identity({"THRESHOLD": 0.5, "PRINT_CONFIG": False}),
        HOTA(),   # no configurable threshold in this version
    )


_CLEAR_METRIC, _ID_METRIC, _HOTA_METRIC = _make_metrics()


# ─────────────────────────────────────────────────────────────────────────────
# Corrected ID switches
# ─────────────────────────────────────────────────────────────────────────────

_EPS = np.finfo("float").eps


def identity_events(data: dict[str, Any], threshold: float = 0.5
                    ) -> tuple[list[tuple[int, int, int]], list[tuple[int, int, int]]]:
    """
    The identity errors of one sequence, from TrackEval's CLEAR matching.

    Returns ``(switches, reuses)``, both in time order, with TrackEval's
    0-indexed ids:

    * ``switches``: ``(gt_id, old_tracker_id, new_tracker_id)`` for every ID
      switch that CLEAR counts. The loop is ``CLEAR.eval_sequence`` line for
      line, including its quirk that a frame with GT but no tracker boxes does
      not reset the previous-timestep match, so ``len(switches)`` equals CLEAR's
      IDSW exactly.
    * ``reuses``: ``(gt_id, tracker_id, old_gt_id)`` for every *ID reuse*: a
      tracker ID that was matched to one GT object becomes matched to a GT
      object that has never been matched before. CLEAR counts no switch for
      it (the new object has no earlier ID), so an edge hand-off onto a newly
      entering vessel, or a re-entry that gives an old ID to a different
      vessel, is invisible in IDSW. A tracker ID that moves to a GT object
      that already had an ID is a CLEAR switch of that object instead, so
      IDSW + reuses counts every identity error once.
    """
    if data["num_tracker_dets"] == 0 or data["num_gt_dets"] == 0:
        return [], []
    from scipy.optimize import linear_sum_assignment

    prev_tracker_id = np.full(data["num_gt_ids"], np.nan)
    prev_timestep_tracker_id = np.full(data["num_gt_ids"], np.nan)
    last_gt_of_tracker: dict[int, int] = {}
    switches: list[tuple[int, int, int]] = []
    reuses: list[tuple[int, int, int]] = []
    for t, (gt_ids_t, tr_ids_t) in enumerate(zip(data["gt_ids"], data["tracker_ids"])):
        if len(gt_ids_t) == 0 or len(tr_ids_t) == 0:
            continue
        sim = data["similarity_scores"][t]
        score = tr_ids_t[np.newaxis, :] == prev_timestep_tracker_id[gt_ids_t[:, np.newaxis]]
        score = 1000 * score + sim
        score[sim < threshold - _EPS] = 0
        rows, cols = linear_sum_assignment(-score)
        keep = score[rows, cols] > 0 + _EPS
        m_gt, m_tr = gt_ids_t[rows[keep]], tr_ids_t[cols[keep]]
        prev = prev_tracker_id[m_gt]
        is_idsw = np.logical_not(np.isnan(prev)) & np.not_equal(m_tr, prev)
        for g, k, p in zip(m_gt[is_idsw], m_tr[is_idsw], prev[is_idsw]):
            switches.append((int(g), int(p), int(k)))
        for g, k, p in zip(m_gt, m_tr, prev):
            old = last_gt_of_tracker.get(int(k))
            if np.isnan(p) and old is not None and old != int(g):
                reuses.append((int(g), int(k), old))
            last_gt_of_tracker[int(k)] = int(g)
        prev_tracker_id[m_gt] = m_tr
        prev_timestep_tracker_id[:] = np.nan
        prev_timestep_tracker_id[m_gt] = m_tr
    return switches, reuses


def count_corrected_switches(events: list[tuple[int, int, int]]) -> int:
    """
    How many switches undo the switch just before them.

    A switch is *corrected* when it returns a GT object to the ID it had before
    its previous switch (A -> B, then B -> A). Each correction pairs with one
    earlier switch only, so an oscillating A -> B -> A -> B -> A counts 2
    corrections, not 3. ``IDSW - corrected`` is the net ID-switch count: a
    corrected excursion counts once, the same as a switch that is never undone.
    """
    pending: dict[int, tuple[int, int] | None] = {}
    corrected = 0
    for gt_id, old, new in events:
        if pending.get(gt_id) == (new, old):
            corrected += 1
            pending[gt_id] = None
        else:
            pending[gt_id] = (old, new)
    return corrected


# ─────────────────────────────────────────────────────────────────────────────
# Occlusion-aware evaluation (see the module docstring)
# ─────────────────────────────────────────────────────────────────────────────

OA_IOU = 0.3          # minimum IoU of a neutral box with the interpolated GT box
GAP_EDGE_PX = 2.0     # an end box this close to a border touches it


def gt_gaps(gt_by_frame: dict[int, list], im_width: float, im_height: float,
            edge_px: float = GAP_EDGE_PX) -> tuple[list[tuple], list[tuple]]:
    """Return ``(inside, edge_to_edge)``: the GT gaps, each one
    ``(gt_id, f_a, f_b, box_a, box_b)`` with boxes as (x1, y1, x2, y2); the
    missing frames are ``f_a + 1 .. f_b - 1``."""
    boxes: dict[int, dict[int, tuple]] = {}
    for f, rows in gt_by_frame.items():
        for r in rows:
            boxes.setdefault(r[0], {})[f] = tuple(r[1:5])

    # Left and right borders only: a box that touches the bottom border is a
    # large, close vessel that stays in the image (vid2_0002 GT 3, width 555
    # before and 565 after its 28-frame gap).
    def at_edge(b):
        return b[0] <= edge_px or b[2] >= im_width - edge_px

    inside, edge = [], []
    for g in sorted(boxes):
        frames = sorted(boxes[g])
        for a, b in zip(frames, frames[1:]):
            if b - a < 2:
                continue
            gap = (g, a, b, boxes[g][a], boxes[g][b])
            (edge if at_edge(gap[3]) and at_edge(gap[4]) else inside).append(gap)
    return inside, edge


EI_EDGE_PX = 5.0      # edge-ignore: a box this close to the left/right border touches it
EI_FRAMES = 16        # edge-ignore: frames before an entry / after an exit (p95 of the exits)
EI_W_RATIO = 0.10     # edge-ignore: max width of a neutral box, share of the image width
EI_YIOU = 0.5         # edge-ignore: min 1-D IoU of the y extents


def edge_windows(gt_by_frame: dict[int, list], im_width: float) -> dict[int, list[tuple]]:
    """Frame -> list of ``(side, y1, y2)``: the edge-ignore windows (module
    docstring). ``side`` is ``"L"`` or ``"R"``; y1, y2 are of the first box of a
    GT track that enters (the last box of one that exits) at that border."""
    boxes: dict[int, dict[int, tuple]] = {}
    for f, rows in gt_by_frame.items():
        for r in rows:
            boxes.setdefault(r[0], {})[f] = tuple(r[1:5])

    def side(b):
        return "L" if b[0] <= EI_EDGE_PX else "R" if b[2] >= im_width - EI_EDGE_PX else None
    out: dict[int, list[tuple]] = {}
    for g, fb in boxes.items():
        fs = sorted(fb)
        # Each start of a segment is an entry and each end an exit (a GT gap
        # splits a track into segments); a window stops at the next segment.
        ends = [(fs[0], -1, -np.inf)] + [(a, 1, b) for a, b in zip(fs, fs[1:]) if b - a >= 2] \
            + [(b, -1, a) for a, b in zip(fs, fs[1:]) if b - a >= 2] + [(fs[-1], 1, np.inf)]
        for f0, step, stop in ends:
            s = side(fb[f0])
            if s is None:
                continue
            for k in range(1, EI_FRAMES + 1):
                f = f0 + step * k
                if f == stop:
                    break
                out.setdefault(f, []).append((s, fb[f0][1], fb[f0][3]))
    return out


def _in_edge_window(box: tuple, wins: list[tuple], im_width: float) -> bool:
    """``box`` (x1, y1, x2, y2) fits one of ``wins`` (edge_windows)."""
    if box[2] - box[0] > EI_W_RATIO * im_width:
        return False
    for s, y1, y2 in wins:
        if not ((s == "L" and box[0] <= EI_EDGE_PX) or (s == "R" and box[2] >= im_width - EI_EDGE_PX)):
            continue
        inter = min(box[3], y2) - max(box[1], y1)
        union = max(box[3], y2) - min(box[1], y1)
        if union > 0 and inter / union >= EI_YIOU:
            return True
    return False


def interpolated_box(gap: tuple, frame: int) -> tuple:
    """The linear GT box of ``gap`` at ``frame`` (x1, y1, x2, y2)."""
    _, a, b, box_a, box_b = gap
    s = (frame - a) / (b - a)
    return tuple(box_a[i] + s * (box_b[i] - box_a[i]) for i in range(4))


def _drop_neutral(gt_by_frame: dict[int, list], tr_by_frame: dict[int, list],
                  num_frames: int, frame_start: int, gaps: list[tuple],
                  iou_thr: float = OA_IOU, edge_win: dict | None = None,
                  im_width: float = 0.0) -> tuple:
    """Remove the neutral tracker boxes. Returns ``(filtered tr_by_frame,
    n_removed, n_switches)``; the matching loop is CLEAR's (see
    identity_events), run on raw ids over the filtered boxes. With
    ``edge_win`` (edge_windows) the unmatched boxes in an edge-ignore window are
    removed too, and the result has a 4th item, their number."""
    from scipy.optimize import linear_sum_assignment

    active: dict[int, list] = {}
    for gap in gaps:
        for f in range(gap[1] + 1, gap[2]):
            active.setdefault(f, []).append(gap)
    last: dict[int, int] = {}       # CLEAR prev_tracker_id, raw ids
    prev_ts: dict[int, int] = {}    # CLEAR prev_timestep_tracker_id, raw ids
    out: dict[int, list] = {}
    n_removed = n_switches = n_edge = 0
    for f in range(frame_start, frame_start + num_frames):
        tr = list(tr_by_frame.get(f, []))
        gt = gt_by_frame.get(f, [])
        matched: set[int] = set()
        prev_ts_before = prev_ts
        if gt and tr:
            sim = _iou_matrix(gt, tr)
            same = np.array([[prev_ts.get(g[0]) == t[0] for t in tr] for g in gt])
            score = 1000 * same + sim
            score[sim < 0.5 - _EPS] = 0
            rows, cols = linear_sum_assignment(-score)
            prev_ts = {}
            for r_, c_ in zip(rows, cols):
                if score[r_, c_] > 0 + _EPS:
                    g, k = gt[r_][0], tr[c_][0]
                    n_switches += g in last and last[g] != k
                    last[g] = prev_ts[g] = k
                    matched.add(c_)
        # Only a box that CLEAR leaves unmatched can be neutral: a box matched
        # to a visible vessel stays that vessel's TP (or switch). The hidden
        # vessel of a gap has no box in this frame, so this frame's matching
        # does not change the ID it held before the gap.
        for gap in active.get(f, ()):
            k = last.get(gap[0])
            if k is None:
                continue
            ib = interpolated_box(gap, f)
            drop = {c for c, r in enumerate(tr)
                    if c not in matched and r[0] == k and _iou(r[1:], ib) >= iou_thr}
            if drop:
                n_removed += len(drop)
                tr = [r for c, r in enumerate(tr) if c not in drop]
                matched = {c - sum(d < c for d in drop) for c in matched}
        if edge_win and f in edge_win:
            drop = {c for c, r in enumerate(tr) if c not in matched
                    and _in_edge_window(r[1:], edge_win[f], im_width)}
            if drop:
                n_edge += len(drop)
                tr = [r for c, r in enumerate(tr) if c not in drop]
        if tr:
            out[f] = tr
        elif gt:
            # Every box of the frame was neutral (so none was matched): CLEAR on
            # the filtered boxes skips this frame and keeps the previous match.
            prev_ts = prev_ts_before
    if edge_win is not None:
        return out, n_removed, n_switches, n_edge
    return out, n_removed, n_switches


def j_objective(idsw: float, id_reuse: float, fn: float, fp: float,
                fn_ref: float, fp_ref: float) -> float:
    """Objective J of the detector-uncertainty studies (module docstring).
    One identity error costs as much as 50 extra box errors; the last term
    breaks ties."""
    return (idsw + id_reuse + 0.02 * max(0.0, fn - fn_ref) + 0.02 * max(0.0, fp - fp_ref)
            + 0.001 * (fn + fp - fn_ref - fp_ref))


# ─────────────────────────────────────────────────────────────────────────────
# Public API
# ─────────────────────────────────────────────────────────────────────────────

def evaluate_sequence(
    tracker_lines: list[str],
    gt_file: Path,
    seq_info: dict,
    occlusion_aware: bool = False,
    edge_ignore: bool = False,
) -> dict[str, float]:
    """
    Evaluate tracker output for one sequence against its GT file.

    Parameters
    ----------
    tracker_lines : list[str]
        MOT-format output from run_botsort() —
        lines of "frame,id,x,y,w,h,conf,-1,-1,-1".
    gt_file : Path
        Path to the MOTChallenge GT file (…/gt/gt.txt).
    seq_info : dict
        Sequence metadata with at least ``seq_length`` key (from read_seqinfo()),
        and ``im_width`` / ``im_height`` when ``occlusion_aware``.
    occlusion_aware : bool
        Remove the neutral boxes first (module docstring); adds ``OA_neutral``.
    edge_ignore : bool
        Remove the edge-ignore boxes first (module docstring); adds ``EI_neutral``.

    Returns
    -------
    dict
        Keys: IDSW, FN, FP, MOTA, IDF1, HOTA  (all floats)
        Additional raw TrackEval keys are also included.
    """
    gt_by_frame = _parse_gt_file(gt_file)
    tr_by_frame  = _parse_mot_lines(tracker_lines)
    num_frames   = seq_info["seq_length"]
    frame_start  = seq_info.get("frame_start", 1)

    oa_switches = n_neutral = n_edge = None
    if occlusion_aware and not edge_ignore:
        inside, _ = gt_gaps(gt_by_frame, float(seq_info["im_width"]), float(seq_info["im_height"]))
        tr_by_frame, n_neutral, oa_switches = _drop_neutral(
            gt_by_frame, tr_by_frame, num_frames, frame_start, inside)
    elif edge_ignore:
        W = float(seq_info["im_width"])
        inside = gt_gaps(gt_by_frame, W, float(seq_info["im_height"]))[0] if occlusion_aware else []
        tr_by_frame, n_neutral, oa_switches, n_edge = _drop_neutral(
            gt_by_frame, tr_by_frame, num_frames, frame_start, inside,
            edge_win=edge_windows(gt_by_frame, W), im_width=W)

    data = build_trackeval_data(gt_by_frame, tr_by_frame, num_frames, frame_start)

    # ── CLEAR metrics (MOTA, FP, FN, IDSW, …) ───────────────────────────────
    clear_res = _CLEAR_METRIC.eval_sequence(data)

    # ── Identity metrics (IDF1, IDR, IDP) ───────────────────────────────────
    id_res = _ID_METRIC.eval_sequence(data)

    # ── HOTA ─────────────────────────────────────────────────────────────────
    hota_res = _HOTA_METRIC.eval_sequence(data)

    # ── Flatten into a single result dict ────────────────────────────────────
    result: dict[str, float] = {}
    result.update({k: float(v) for k, v in clear_res.items()
                   if np.isscalar(v) or (isinstance(v, np.ndarray) and v.ndim == 0)})
    result.update({k: float(v) for k, v in id_res.items()
                   if np.isscalar(v) or (isinstance(v, np.ndarray) and v.ndim == 0)})

    # HOTA returns array-valued entries (one value per IoU threshold).
    # We expose just the scalar summary values.
    for key in ("HOTA", "DetA", "AssA", "DetRe", "DetPr", "AssRe", "AssPr", "LocA"):
        val = hota_res.get(key)
        if val is not None:
            arr = np.atleast_1d(val)
            result[key] = float(arr.mean())   # mean over IoU thresholds

    # ── Friendly aliases ──────────────────────────────────────────────────────
    # CLEAR stores false negatives as CLR_FN, positives as CLR_FP, etc.
    result.setdefault("IDSW", float(clear_res.get("IDSW", 0)))
    result.setdefault("FN",   float(clear_res.get("CLR_FN", 0)))
    result.setdefault("FP",   float(clear_res.get("CLR_FP", 0)))
    result.setdefault("MOTA", float(clear_res.get("MOTA", 0.0)))
    result.setdefault("IDF1", float(id_res.get("IDF1", 0.0)))
    result.setdefault("HOTA", 0.0)

    # ── Corrected / net ID switches, and ID reuse ────────────────────────────
    switches, reuses = identity_events(data)
    if len(switches) != int(result["IDSW"]):
        raise RuntimeError(f"identity_events found {len(switches)} ID switches, "
                           f"TrackEval CLEAR counted {int(result['IDSW'])}")
    corrected = count_corrected_switches(switches)
    result["IDSW_corrected"] = float(corrected)
    result["IDSW_net"] = result["IDSW"] - corrected
    result["ID_reuse"] = float(len(reuses))
    if occlusion_aware or edge_ignore:
        if oa_switches != int(result["IDSW"]):
            raise RuntimeError(f"the neutral-box pass found {oa_switches} ID switches, "
                               f"TrackEval CLEAR counted {int(result['IDSW'])}")
    if occlusion_aware:
        result["OA_neutral"] = float(n_neutral)
    if edge_ignore:
        result["EI_neutral"] = float(n_edge)
    return result


# ─────────────────────────────────────────────────────────────────────────────
# Self-check:  python scripts/evaluate.py --self-check
# ─────────────────────────────────────────────────────────────────────────────

def _self_check() -> None:
    import tempfile

    W, H = 1000.0, 500.0
    info = {"seq_length": 30, "frame_start": 1, "im_width": W, "im_height": H}
    # GT 1 moves right 10 px/frame, hidden on frames 11-19; GT 2 is at the left
    # border on frames 1-5 and 26-30 (an edge-to-edge gap).
    gt = []
    for f in range(1, 31):
        if not 11 <= f <= 19:
            gt.append(f"{f},1,{100 + 10 * f},200,100,50,1,1,1")
        if f <= 5 or f >= 26:
            gt.append(f"{f},2,0,50,60,40,1,1,1")
    with tempfile.TemporaryDirectory() as tmp:
        gt_file = Path(tmp) / "gt.txt"
        gt_file.write_text("\n".join(gt))

        def run(lines, oa):
            return evaluate_sequence(lines, gt_file, info, occlusion_aware=oa)

        def track(tid, frames, dx=0.0):
            return [f"{f},{tid},{100 + 10 * f + dx},200,100,50,1,-1,-1,-1" for f in frames]

        gaps_in, gaps_edge = gt_gaps(_parse_gt_file(gt_file), W, H)
        assert [(g[0], g[1], g[2]) for g in gaps_in] == [(1, 10, 20)], gaps_in
        assert [(g[0], g[1], g[2]) for g in gaps_edge] == [(2, 5, 26)], gaps_edge
        assert interpolated_box(gaps_in[0], 15) == (250.0, 200.0, 350.0, 250.0)

        # 1. A box with the same ID on the interpolated path is neutral.
        base = track(7, range(1, 31))
        std, oa = run(base, False), run(base, True)
        assert std["FP"] == 9 and oa["FP"] == 0 and oa["OA_neutral"] == 9, (std["FP"], oa["FP"])
        assert std["FN"] == oa["FN"] == 10 and oa["IDSW"] == 0
        # 2. A different ID in the gap stays an FP.
        other = track(7, range(1, 11)) + track(8, range(11, 20)) + track(7, range(20, 31))
        assert run(other, True)["FP"] == 9 and run(other, True)["OA_neutral"] == 0
        # 3. A box far from the interpolated box (IoU < 0.3) stays an FP.
        far = track(7, range(1, 11)) + track(7, range(11, 20), dx=80) + track(7, range(20, 31))
        assert run(far, True)["FP"] == 9
        # 4. IoU exactly at the threshold side: dx=40 gives IoU 60/140 = 0.43, neutral.
        near = track(7, range(1, 11)) + track(7, range(11, 20), dx=40) + track(7, range(20, 31))
        assert run(near, True)["FP"] == 0
        # 5. The edge-to-edge gap of GT 2 is never neutral.
        g2 = [f"{f},9,0,50,60,40,1,-1,-1,-1" for f in range(1, 31)]
        assert run(g2, False)["FP"] == run(g2, True)["FP"] == 20
        # 6. Without boxes in a gap the two evaluations agree on every metric.
        plain = track(7, range(1, 11)) + track(7, range(20, 31))
        a, b = run(plain, False), run(plain, True)
        assert all(a[k] == b[k] for k in a), [k for k in a if a[k] != b[k]]
        # 7. A switch at the gap end is still a switch (the neutral ID is the old one).
        sw = track(7, range(1, 20)) + track(8, range(20, 31))
        assert run(sw, True)["IDSW"] == 1
        # 8. A box on the hidden vessel's path that CLEAR matches to a visible
        #    vessel stays that vessel's TP: GT 3 sits on GT 1's path in the gap.
        gt3 = gt + [f"{f},3,{100 + 10 * f},200,100,50,1,1,1" for f in range(11, 20)]
        gt_file.write_text("\n".join(gt3))
        a, b = run(base, False), run(base, True)
        assert a["FN"] == b["FN"] == 10 and b["OA_neutral"] == 0 and a["FP"] == b["FP"] == 0, (a["FN"], b["FN"])
        # 9. Edge-to-edge needs the left or right border: bottom-border ends are inside.
        bottom = {1: [(1, 400.0, 450.0, 500.0, H)], 9: [(1, 420.0, 450.0, 520.0, H)]}
        assert [g[1:3] for g in gt_gaps(bottom, W, H)[0]] == [(1, 9)]
        # 10. A frame whose only box is neutral while another vessel is visible:
        #     CLEAR skips the frame and keeps that vessel's previous match, so on
        #     frame 16 ID 5 (continuity) beats ID 6 (higher IoU). A loop that
        #     forgets the previous match counts a switch and raises.
        gt4 = gt + [f"{f},4,600,300,100,50,1,1,1" for f in range(1, 31)]
        gt_file.write_text("\n".join(gt4))
        g4 = (base + [f"{f},5,603,300,100,50,1,-1,-1,-1" for f in range(1, 31) if f != 15]
              + ["16,6,600,300,100,50,1,-1,-1,-1"])
        r = run(g4, True)
        assert r["IDSW"] == 0 and r["OA_neutral"] == 9, (r["IDSW"], r["OA_neutral"])

        # Edge-ignore. GT 5 enters at the left border on frame 25 (60 px wide,
        # y 300-340) and leaves through the right border after frame 28.
        gt5 = [f"{f},5,{0 if f < 28 else 940},300,60,40,1,1,1" for f in range(25, 29)]
        gt_file.write_text("\n".join(gt5))

        def ei(lines, oa=False):
            return evaluate_sequence(lines, gt_file, info, occlusion_aware=oa, edge_ignore=True)

        def box(tid, frames, x, w=30, y=300):
            return [f"{f},{tid},{x},{y},{w},40,1,-1,-1,-1" for f in frames]
        # 11. A narrow box at the same border before the entry: the 16 frames
        #     9-24 are neutral, frames 5-8 stay FPs; the matched frames stay TPs.
        r = ei(box(9, range(5, 25), 0) + box(9, range(25, 28), 0, w=60))
        assert r["FP"] == 4 and r["EI_neutral"] == 16 and r["FN"] == 1, (r["FP"], r["EI_neutral"], r["FN"])
        # 12. Too wide (150 > 0.1 W), another height or the other border: FPs.
        for lines in (box(9, range(20, 25), 0, w=150), box(9, range(20, 25), 0, y=100),
                      box(9, range(20, 25), 970)):
            r = ei(lines)
            assert r["FP"] == 5 and r["EI_neutral"] == 0, (lines[0], r["FP"])
        # 13. After the exit at the right border (frames 29-30 of a 30-frame clip).
        assert ei(box(9, range(29, 31), 970))["EI_neutral"] == 2
        # 14. Without boxes in a window the option changes no metric, alone or with OA.
        plain = box(9, range(25, 29), 0, w=60)
        for oa in (False, True):
            a, b = run(plain, oa), ei(plain, oa)
            assert b.pop("EI_neutral") == 0 and a == b, [k for k in a if a[k] != b.get(k)]
        # 15. A gap splits a track into segments: the exit at the left border on
        #     frame 10 and the re-entry there on frame 20 each get a window, and
        #     a window stops at the next segment (frames 11-19 only).
        gt_file.write_text("\n".join(f"{f},5,0,300,60,40,1,1,1" for f in list(range(1, 11)) + list(range(20, 31))))
        assert ei(box(9, range(11, 20), 0))["EI_neutral"] == 9
    print("evaluate.py self-check: OK")


if __name__ == "__main__":
    import sys as _sys
    if "--self-check" in _sys.argv:
        _self_check()
    else:
        print(__doc__)
