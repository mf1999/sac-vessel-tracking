"""
edge_reuse_lib.py
-----------------
The ``edge`` modification of TrackTrack: rules for the left and right image border. The module holds each rule, and
``tracktrack_lib.UncertTracker`` calls it at its hook points. The modification runs alone or together with ``uncert``. The
names of the rules are those of the paper (Table 2); docs/trackers.md gives the full form of each rule and its values.

The failure
~~~~~~~~~~~
A vessel leaves the image, and the border cuts its box until only a narrow strip is left. A new vessel enters at the same
border. The tracker gives the box of the new vessel to the track of the old one, and one identity then covers two vessels.

The state of an exit
~~~~~~~~~~~~~~~~~~~~
Frame t uses the detections of frame t and the boxes that each track took before t. The rules read the image border, the
boxes of the track and the box of the detection, and nothing that is specific to a scene.

``EdgeRecord`` keeps, for each track, the last ``NLONG`` detection boxes that the track took, and the widths of the last
``NWU`` boxes that no border cut. A box that the tracker made itself does not enter. In frame t:

* A box is at the border when its outer edge is within ``CUT_PX`` of the left or right border.
* ``v_in`` is the speed of the inner edge toward that border, from a line through the last ``NREF`` boxes. A track exits
  when ``v_in`` >= ``to_vmin`` (pixels per frame at 1920 px and 25 frames per second, scaled to the camera).
* ``vis``, the visible share, is the predicted visible width divided by the median uncut width. A track that started at
  the border has no uncut width, so no ``vis``: only the height test can act on it.
* The predicted bottom edge comes from a line through the bottom edges of the record.

The rules
~~~~~~~~~
``edge_enable`` switches the modification on, and each field ``<name>`` of ``EdgeConfig`` is the key ``edge_<name>`` of the
parameters. The neutral value is in brackets. With all keys neutral, the tracks equal those of the tracker without the
modification byte by byte (``analysis/check_modifications.py --off``).

* Take-over guard. An exiting track cannot match a box at its border when one of two tests holds.
  Height test, ``to_rup`` (inf): the box is at least ``to_rup`` times higher than the 90th percentile of the heights of the
  record. Bottom-edge test, ``to_ydn`` (inf), ``to_yup`` (inf), ``to_von``: the visible share is at most ``to_von``, and the
  bottom edge of the box is lower than the predicted one by at least ``to_ydn``, or higher by at least ``to_yup`` (shares of
  the median height).
* End rule, ``END_VIS`` (a constant): a track that the bottom-edge test blocked and that takes no other box ends when its
  visible share is between 0 and ``END_VIS``. A Lost track that is predicted fully outside keeps its normal lifetime.
* Inner-edge test, ``ij_fr`` (inf): an exiting track cannot match a box at its border whose inner edge lies back in the
  image by at least ``ij_fr`` of the full width, against the predicted inner edge
  and against the inner edge nearest to the border among the last ``NREF`` boxes.
* Exit memory, ``to_gmem_n`` (0): the height test also acts on a track that no longer exits, when the track exited during
  some ``NREF`` consecutive boxes among its last ``to_gmem_n`` boxes.
* Front hold, ``fh_vmax`` (-inf), ``fh_cov``, ``fh_nmax``: one box covers an exiting track i and a track k in front of it, and i
  takes the box. When the visible share of i is at most ``fh_vmax`` and at least ``fh_cov`` of the predicted box of k lies
  inside the box, k stays Tracked and writes its predicted box. At the predicted exit of i, i ends and k can take the box.
  The hold lasts at most ``fh_nmax`` frames.
* Reverse hold, ``rh_nmax`` (0): the end rule would end the exiting track, but the track in front took the box. The exiting
  track then writes its predicted box for up to ``rh_nmax`` frames before it ends.

Only a pair that the association can match counts as blocked: it passes the IoU gate, no other rule blocks it, and its cost
is below ``match_thr``. A blocked pair gets the cost 1, so the detection stays free and can start a new track.

The rules need the image width. ``run_tracktrack`` raises when ``seqinfo.ini`` does not give it.

Usage
~~~~~
    guard = EdgeGuard(edge_config(params), im_w, fps)
    rec = EdgeRecord()                                  # one per track
    rec.add(frame, box_xyxy, im_w)                      # a detection box only
    guard.prepare(records, ids, boxes_xyxy, frame)      # the pairs that a test selects
    B = guard.filter(cand)                              # cand: the pairs that the association can match
    ...                                                 # matching with cost 1 at B; guard.end[i] marks the tracks to end
    guard.ended(frame, track_id)                        # when a marked track is removed

    python scripts/edge_reuse_lib.py --self-check
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np

CUT_PX = 2.0         # a box this close to the left/right border is cut by it
NLONG = 30           # boxes in a record
NREF = 10            # boxes for the inner-edge fit and the median height
NWU = 50             # uncut widths kept for the full width
MIN_REC = 3          # boxes a record needs before the guard acts
END_VIS = 0.3        # end rule: largest visible share (a constant, no key)

INF = float("inf")
# The neutral values. With edge_enable True and these thresholds, the guard runs and blocks nothing.
EDGE_NEUTRAL: dict = {"edge_enable": False, "edge_to_rup": INF, "edge_to_vmin": 0.0,
                      "edge_to_ydn": INF, "edge_to_von": 0.3}
EDGE_SEARCH: dict[str, tuple[float, float]] = {
    "edge_to_rup": (1.2, 8.0), "edge_to_vmin": (0.0, 6.0),
    "edge_to_ydn": (0.05, 0.30), "edge_to_von": (0.05, 1.0),
}


def suggest_edge(trial) -> dict:
    """Sample the edge keys of one Optuna trial (EDGE_SEARCH)."""
    return {k: trial.suggest_float(k, lo, hi, log=k == "edge_to_rup")
            for k, (lo, hi) in EDGE_SEARCH.items()}


@dataclass(frozen=True)
class EdgeConfig:
    rup: float
    vmin: float
    ydn: float
    von: float
    yup: float = INF       # edge_to_yup: bottom-edge test, higher edge
    fh_vmax: float = -INF  # front hold: largest visible share (-inf: off)
    fh_cov: float = 0.9    # front hold: least covered share
    fh_nmax: int = 60      # front hold: largest number of frames
    ij_fr: float = INF     # inner-edge test: distance in full widths (inf: off)
    rh_nmax: int = 0       # reverse hold: largest number of frames (0: off)
    to_gmem_n: int = 0     # exit memory: number of boxes that it reads (0: off)


def edge_config(params: dict) -> EdgeConfig | None:
    """The configuration of the modification, or None when ``edge_enable`` is not set."""
    if not params.get("edge_enable"):
        return None
    p = {**EDGE_NEUTRAL, **params}
    return EdgeConfig(p["edge_to_rup"], p["edge_to_vmin"], p["edge_to_ydn"], p["edge_to_von"],
                      params.get("edge_to_yup", INF), params.get("edge_fh_vmax", -INF),
                      params.get("edge_fh_cov", 0.9), params.get("edge_fh_nmax", 60),
                      params.get("edge_ij_fr", INF), params.get("edge_rh_nmax", 0), int(params.get("edge_to_gmem_n", 0)))


def edge_modes(cfg: EdgeConfig) -> dict:
    """Every switch and constant of a run, for its summary (two runs can be told apart)."""
    return {"edge_to_rup": cfg.rup, "edge_to_vmin": cfg.vmin, "edge_to_ydn": cfg.ydn,
            "edge_to_von": cfg.von, "edge_to_yup": cfg.yup, "edge_fh_vmax": cfg.fh_vmax,
            "edge_fh_cov": cfg.fh_cov, "edge_fh_nmax": cfg.fh_nmax, "edge_ij_fr": cfg.ij_fr,
            "edge_rh_nmax": cfg.rh_nmax, "edge_to_gmem_n": cfg.to_gmem_n, "end_vis": END_VIS, "end_rule": "late drop, 0 <= vis <= end_vis",
            "cut_px": CUT_PX, "nlong": NLONG, "nref": NREF, "nwu": NWU, "min_rec": MIN_REC,
            "record_reset_at_shape_reset": False, "drop_reference": "line fit"}


class EdgeRecord:
    """The detection boxes one track took: ``(frame, x1, y1, x2, y2)``, and its uncut widths."""

    def __init__(self):
        self.obs: deque = deque(maxlen=NLONG)
        self.wu: deque = deque(maxlen=NWU)

    def add(self, frame: int, box, im_w: float) -> None:
        self.obs.append((frame, *map(float, box[:4])))
        if box[0] > CUT_PX and box[2] < float(im_w) - CUT_PX:
            self.wu.append(float(box[2] - box[0]))


def exit_stats(rec: EdgeRecord, frame_id: int, im_w: float):
    """The exit state of a record at frame t, or None (fewer than ``MIN_REC`` boxes). A dict with the
    ``y2_fit`` of the bottom edge, ``v_in`` and ``vis`` of each side (key 1 = left, 2 = right) and ``w_full``
    (None when the track has no uncut width; then the two ``vis`` are None). The fits are those of ``prepare``."""
    if rec is None or len(rec.obs) < MIN_REC:
        return None
    o = np.array(rec.obs, float)
    s = o[-NREF:]
    a, b = np.polyfit(o[:, 0], o[:, 4], 1)
    fl, fr = np.polyfit(s[:, 0], s[:, 3], 1), np.polyfit(s[:, 0], s[:, 1], 1)
    wf = float(np.median(rec.wu)) if rec.wu else None
    vis = {1: None, 2: None}
    if wf:
        vis = {1: (fl[0] * frame_id + fl[1]) / wf, 2: (float(im_w) - (fr[0] * frame_id + fr[1])) / wf}
    return {"y2_fit": float(a * frame_id + b), "v_in": {1: float(-fl[0]), 2: float(fr[0])}, "vis": vis, "w_full": wf}


def _exit_memory(o: np.ndarray, side: int, n: int) -> float:
    """Exit memory: the largest ``v_in`` of any run of ``NREF`` consecutive boxes among the last ``n`` boxes of the record ``o``
    (-inf: fewer than ``NREF`` boxes)."""
    o = o[-n:]
    best = -np.inf
    for k in range(0, len(o) - NREF + 1):
        w = o[k:k + NREF]
        sl = np.polyfit(w[:, 0], w[:, 3] if side == 1 else w[:, 1], 1)[0]
        best = max(best, -sl if side == 1 else sl)
    return best


def cover(inner, outer) -> float:
    """The share of the area of box ``inner`` that lies inside box ``outer`` (x1 y1 x2 y2)."""
    iw = max(0.0, min(inner[2], outer[2]) - max(inner[0], outer[0]))
    ih = max(0.0, min(inner[3], outer[3]) - max(inner[1], outer[1]))
    return iw * ih / max((inner[2] - inner[0]) * (inner[3] - inner[1]), 1e-9)


class EdgeGuard:
    """The blocked pairs of frame t and the log of a run. ``prepare`` finds the pairs that a test
    selects. ``filter`` keeps those that the association can match."""

    def __init__(self, cfg: EdgeConfig, im_w: float, fps: float = 25.0):
        self.cfg, self.W = cfg, float(im_w)
        self.vmin_eff = cfg.vmin * (float(im_w) / 1920.0) * (25.0 / float(fps))   # px/frame: x 1.0 at 1920 px and 25 fps
        self.log: list = []      # per blocked pair: (frame, track id, height ratio, bottom-edge difference, v_in, vis, bottom-edge test)
        self.ends: list = []     # (frame, track id) per track the end rule removed
        self.end = np.zeros(0, dtype=bool)
        self._pairs: list = []
        self._shape = (0, 0)
        self._frame = 0
        self._ids: list = []
        self.fh_on = cfg.fh_vmax > -INF or cfg.rh_nmax > 0     # the caller runs hold_pre and hold_post
        self._hold: dict = {}    # front hold: id of the held track k -> {"i": id of the exiting track, "t_exit", "n"}
        self._ending: list = []  # front hold: indexes of the tracks whose exit frame is reached
        self.fh_log: list = []   # front hold: (frame, event, ids ...)
        self._rh: dict = {}      # reverse hold: id of the held track -> {"t_exit", "n"}
        self._rh_done: set = set()   # reverse hold: ids whose hold ended (no second hold)
        self.rh_log: list = []   # reverse hold: (frame, event, ids ...)

    def prepare(self, records, ids, boxes, frame_id: int) -> None:
        """The pairs (track i, detection j) that a test selects at frame t."""
        cfg, W = self.cfg, self.W
        self._pairs, self._shape, self._frame, self._ids = [], (len(records), len(boxes)), frame_id, list(ids)
        db = np.asarray(boxes, dtype=float).reshape(-1, 4)                       # x1 y1 x2 y2
        sides = np.where(db[:, 0] <= CUT_PX, 1, np.where(db[:, 2] >= W - CUT_PX, 2, 0))
        if not sides.any():
            return
        for i, rec in enumerate(records):
            if len(rec.obs) < MIN_REC:
                continue
            o = np.array(rec.obs, float)
            h90 = float(np.percentile(o[:, 4] - o[:, 2], 90))                    # reference of the height test
            s = o[-NREF:]
            h_ref = float(np.median(s[:, 4] - s[:, 2]))
            a, b = np.polyfit(o[:, 0], o[:, 4], 1)
            y2_ref = float(a * frame_id + b)                                     # reference of the bottom-edge test
            fl, fr = np.polyfit(s[:, 0], s[:, 3], 1), np.polyfit(s[:, 0], s[:, 1], 1)
            v = {1: -fl[0], 2: fr[0]}                                            # inner edge toward the border
            wfull = float(np.median(rec.wu)) if rec.wu else None
            vis = {1: None, 2: None}                                             # None: no uncut width
            if wfull:
                vis = {1: (fl[0] * frame_id + fl[1]) / wfull, 2: (W - (fr[0] * frame_id + fr[1])) / wfull}
            for j in np.flatnonzero(sides):
                if v[sides[j]] < self.vmin_eff:
                    continue
                vj = vis[sides[j]]
                ratio = (db[j, 3] - db[j, 1]) / h90
                drop = (db[j, 3] - y2_ref) / h_ref
                late = vj is not None and vj <= cfg.von and (drop >= cfg.ydn or drop <= -cfg.yup)
                if ratio >= cfg.rup or late:
                    self._pairs.append((i, int(j), round(float(ratio), 3), round(float(drop), 3),
                                        round(float(v[sides[j]]), 2), None if vj is None else round(float(vj), 3),
                                        bool(late)))
        if np.isfinite(cfg.ij_fr):
            self._inner_jump(records, db, sides, frame_id)
        if cfg.to_gmem_n > 0:
            self._exit_memory_pairs(records, db, sides, frame_id)

    def _exit_memory_pairs(self, records, db, sides, frame_id: int) -> None:
        """Exit memory: the height test also acts on a pair (i, j) with ``v_in`` < ``vmin`` when some run of ``NREF``
        consecutive boxes among the last ``to_gmem_n`` boxes of the record of i had ``v_in`` >= ``vmin`` on that side. The
        end rule does not act on such a pair."""
        have = {(p[0], p[1]) for p in self._pairs}
        for i, rec in enumerate(records):
            if len(rec.obs) < max(MIN_REC, NREF):
                continue
            st = exit_stats(rec, frame_id, self.W)
            o = np.array(rec.obs, float)
            h90 = float(np.percentile(o[:, 4] - o[:, 2], 90))
            for j in np.flatnonzero(sides):
                side = int(sides[j])
                if (i, int(j)) in have or st["v_in"][side] >= self.vmin_eff:
                    continue
                ratio = (db[j, 3] - db[j, 1]) / h90
                if ratio < self.cfg.rup or _exit_memory(o, side, self.cfg.to_gmem_n) < self.vmin_eff:
                    continue
                vj = st["vis"][side]
                self._pairs.append((i, int(j), round(float(ratio), 3), 0.0, round(float(st["v_in"][side]), 2),
                                    None if vj is None else round(float(vj), 3), False))
                have.add((i, int(j)))

    def _inner_jump(self, records, db, sides, frame_id: int) -> None:
        """Inner-edge test: the pair (i, j) of an exiting track i when the inner edge of the box j at the same border lies
        back in the image by ``ij_fr`` x ``w_full`` or more. Both references must agree: the inner-edge fit of i at t and
        the inner edge nearest to the border among its last ``NREF`` boxes. The end rule does not act on such a pair."""
        have = {(p[0], p[1]) for p in self._pairs}
        for i, rec in enumerate(records):
            if len(rec.obs) < MIN_REC or not rec.wu:
                continue
            st = exit_stats(rec, frame_id, self.W)
            o = np.array(rec.obs, float)[-NREF:]
            for j in np.flatnonzero(sides):
                side = int(sides[j])
                if (i, int(j)) in have or st["v_in"][side] < self.vmin_eff or st["vis"][side] > 1.0:
                    continue
                fit = st["vis"][side] * st["w_full"]
                rev = (min(db[j, 2] - fit, db[j, 2] - o[:, 3].min()) if side == 1
                       else min((self.W - fit) - db[j, 0], o[:, 1].max() - db[j, 0]))
                if rev >= self.cfg.ij_fr * st["w_full"]:
                    self._pairs.append((i, int(j), 0.0, 0.0, round(float(st["v_in"][side]), 2),
                                        round(float(st["vis"][side]), 3), False))

    def filter(self, cand: np.ndarray) -> np.ndarray:
        """``B`` for the association. ``cand[i, j]``: the association can match the pair (it
        passes every hard gate of that stage). Only such a pair is blocked, logged, and
        counted for the end rule. ``self.end[i]``: the bottom-edge test blocked track i at
        ``0 <= vis <= END_VIS``. The caller removes it when it takes no other detection."""
        B = np.zeros(self._shape, dtype=bool)
        self.end = np.zeros(self._shape[0], dtype=bool)
        for i, j, ratio, drop, v, vj, late in self._pairs:
            if cand[i, j]:
                B[i, j] = True
                self.end[i] |= late and 0.0 <= vj <= END_VIS
                self.log.append((self._frame, self._ids[i], ratio, drop, v, vj, late))
        return B

    def hold_pre(self, frame_id: int, ids, n_dets: int, block):
        """Front hold, before the matching: drop the holds whose tracks are gone, and block every pair of each track i
        whose exit frame is reached. Returns the block for the association (``block`` itself when nothing is added)."""
        pos = {tid: n for n, tid in enumerate(ids)}
        for kid in [kid for kid in self._hold if kid not in pos or self._hold[kid]["i"] not in pos]:
            self.fh_log.append((frame_id, "drop-gone", kid, self._hold[kid]["i"]))
            del self._hold[kid]
        self._ending = [pos[h["i"]] for h in self._hold.values() if frame_id >= h["t_exit"]]
        if self._ending and n_dets:
            blk = np.zeros((len(ids), n_dets), bool)
            blk[self._ending, :] = True
            return blk if block is None else block | blk
        return block

    def hold_post(self, frame_id: int, tracks, tracked, ids, det_boxes, matches, u_tracks):
        """Front hold, after the matching: end the exits, continue and end the holds, start new holds. ``tracks[n]`` has
        ``edge``, ``x1y1x2y2``, ``end_frame_id`` and ``hold(frame)``; ``tracked[n]`` is True for a Tracked track.
        ``u_tracks`` changes in place (a held track is not unmatched). Returns ``(matches, u_tracks)``."""
        cfg, W, H = self.cfg, self.W, self._hold
        pos = {tid: n for n, tid in enumerate(ids)}
        mt = {t: d for t, d in matches}
        ending = self._ending
        for n in ending:
            if n in u_tracks and len(self.end) == len(tracks):
                self.end[n] = True
                self.fh_log.append((frame_id, "end-i", ids[n]))
        for kid in list(H):
            h = H[kid]
            k, i = pos[kid], pos[h["i"]]
            if k in mt:
                self.fh_log.append((frame_id, "k-matched", kid, h["i"], h["n"]))
                del H[kid]
            elif i in ending:
                self.fh_log.append((frame_id, "exit-done", kid, h["i"], h["n"]))
                del H[kid]
            elif i not in mt or h["n"] >= cfg.fh_nmax:
                self.fh_log.append((frame_id, "drop", kid, h["i"], h["n"]))
                del H[kid]
            else:
                h["n"] += 1
                tracks[k].hold(frame_id)
                u_tracks.remove(k)
        for i, j in matches:
            b = det_boxes[j]
            side = 1 if b[0] <= CUT_PX else (2 if b[2] >= W - CUT_PX else 0)
            if not side or ids[i] in [h["i"] for h in H.values()]:
                continue
            st = exit_stats(tracks[i].edge, frame_id, W)
            if st is None or not st["w_full"]:
                continue
            vin, vis = st["v_in"][side], st["vis"][side]
            if not (vin >= self.vmin_eff and vis <= cfg.fh_vmax):
                continue
            for k in list(u_tracks):
                tk = tracks[k]
                if (k in ending or not tracked[k] or ids[k] in H or frame_id - tk.end_frame_id != 1):
                    continue
                if cover(tk.x1y1x2y2, b) >= cfg.fh_cov and tk.x1y1x2y2[3] > st["y2_fit"]:
                    t_exit = frame_id + max(vis, 0) * st["w_full"] / vin
                    H[ids[k]] = {"i": ids[i], "t_exit": t_exit, "n": 1}
                    self.fh_log.append((frame_id, "start", ids[k], ids[i], round(float(vis), 3), round(float(t_exit), 1)))
                    tk.hold(frame_id)
                    u_tracks.remove(k)
        if cfg.rh_nmax > 0:
            self._reverse_hold(frame_id, tracks, ids, det_boxes, matches, u_tracks)
        return matches, u_tracks

    def _reverse_hold(self, frame_id: int, tracks, ids, det_boxes, matches, u_tracks) -> None:
        """Reverse hold, after the front hold: continue and end the holds of exiting tracks, start new ones. A track i
        that the end rule would end (``end[i]``) is held instead when a box j that blocked it (bottom-edge test) was taken by
        another track in this frame. A held track writes its predicted box (``tracks[n].hold``), is not unmatched, and
        has no end flag. The hold stops when i takes a box or is gone, ends (end flag) at ``t_exit`` or after
        ``edge_rh_nmax`` frames, and does not start again. ``u_tracks`` changes in place."""
        if len(self.end) != len(ids):
            return
        nmax, W, R = self.cfg.rh_nmax, self.W, self._rh
        ending_f = set(self._ending)
        pos = {tid: n for n, tid in enumerate(ids)}
        taken = {int(d): int(t) for t, d in matches}
        for tid in list(R):
            h, n = R[tid], pos.get(tid)
            if n is None or n not in u_tracks:
                self.rh_log.append((frame_id, "stop", tid, h["n"]))
                del R[tid]
            elif frame_id >= h["t_exit"] or h["n"] >= nmax:
                self.end[n] = True
                self.rh_log.append((frame_id, "end", tid, h["n"]))
                del R[tid]
                self._rh_done.add(tid)
            else:
                self.end[n] = False
                tracks[n].hold(frame_id)
                u_tracks.remove(n)
                h["n"] += 1
        for i in np.flatnonzero(self.end):
            if i in ending_f or i not in u_tracks or ids[i] in R or ids[i] in self._rh_done:
                continue
            js = [p[1] for p in self._pairs if p[0] == i and p[6] and taken.get(p[1], i) != i]
            if not js:
                continue
            b = det_boxes[js[0]]
            side = 1 if b[0] <= CUT_PX else 2
            st = exit_stats(tracks[i].edge, frame_id, W)
            if st is None or not st["w_full"] or st["v_in"][side] <= 0:
                continue
            t_exit = frame_id + max(st["vis"][side], 0) * st["w_full"] / st["v_in"][side]
            R[ids[i]] = {"t_exit": t_exit, "n": 1}
            self.rh_log.append((frame_id, "start", ids[i], taken[js[0]], round(float(t_exit), 1)))
            self.end[i] = False
            tracks[i].hold(frame_id)
            u_tracks.remove(i)

    def ended(self, frame_id: int, track_id: int) -> None:
        self.ends.append((frame_id, int(track_id)))

    def summary(self, frame_offset: int = 0) -> dict:
        """The run summary: modes, counts and the logs (frames in the sequence numbering)."""
        sh = lambda r: (r[0] + frame_offset,) + tuple(r[1:])
        return {"modes": edge_modes(self.cfg), "blocked_pairs": len(self.log), "ends": len(self.ends),
                "log": [sh(r) for r in self.log], "end_log": [sh(r) for r in self.ends],
                "fh_log": [sh(r) for r in self.fh_log], "rh_log": [sh(r) for r in self.rh_log]}


def _self_check() -> None:
    cfg = edge_config({**EDGE_NEUTRAL, "edge_enable": True})
    assert edge_config(EDGE_NEUTRAL) is None and cfg.rup == INF
    W = 1920.0

    def record(x2s, frame0=1, h=100.0, y2=500.0, w=150.0):
        r = EdgeRecord()
        for k, x2 in enumerate(x2s):
            r.add(frame0 + k, (x2 - w, y2 - h, x2, y2), W)
        return r

    # a vessel that exits right at 4 px/frame: full width 150, inner edge x1 at 1720 + 4 k
    r = EdgeRecord()
    for k in range(20):
        x1 = 1500.0 + 4 * k
        r.add(1 + k, (x1, 400.0, min(x1 + 150.0, W), 500.0), W)
    f = 21                                                       # predicted x1 = 1580, vis = 340 / 150
    det = lambda x1, y2, h: [(x1, y2 - h, W, y2)]
    prototype = EdgeConfig(1.62, 1.5, 0.10, 0.3)

    def blk(g, recs, ids, boxes, f, cand=True):
        g.prepare(recs, ids, boxes, f)
        c = np.full((len(recs), len(boxes)), cand, dtype=bool)
        return g.filter(c), g.end

    g = EdgeGuard(prototype, W)
    B, end = blk(g, [r], [7], det(1900.0, 500.0, 100.0), f)
    assert EdgeGuard(prototype, W).vmin_eff == prototype.vmin and EdgeGuard(prototype, 1920, 25).vmin_eff == prototype.vmin
    assert EdgeGuard(prototype, 960, 25).vmin_eff == prototype.vmin / 2 and EdgeGuard(prototype, 1920, 50).vmin_eff == prototype.vmin / 2
    assert not B.any()                                           # same height, same bottom
    B, end = blk(g, [r], [7], det(1900.0, 500.0, 200.0), f)
    assert B[0, 0] and not end[0]                                # growth 2.0, vis > END_VIS
    B, end = blk(EdgeGuard(EdgeConfig(INF, 1.5, 0.10, 1.0), W), [r], [7], det(1900.0, 560.0, 100.0), f)
    assert not B.any()                                           # bottom edge 0.6 lower, but vis 2.3 > von
    B, end = blk(EdgeGuard(EdgeConfig(INF, 1.5, 0.10, 3.0), W), [r], [7], det(1900.0, 560.0, 100.0), f)
    assert B[0, 0] and not end[0]                                # vis 2.3 < von: blocked, no end (vis > END_VIS)
    # the same exit, later: vis 0.2
    r2 = EdgeRecord()
    for k in range(20):
        x1 = 1810.0 + 4 * k
        r2.add(1 + k, (x1, 400.0, min(x1 + 150.0, W), 500.0), W)
    r2.wu.extend([150.0])                                        # an uncut width
    B, end = blk(EdgeGuard(EdgeConfig(INF, 1.5, 0.10, 0.3), W), [r2], [8], det(1900.0, 560.0, 100.0), 21)
    assert B[0, 0] and end[0], (B, end)                          # vis (1920 - 1890) / 150 = 0.2
    # a pair that the association cannot match: no block, no log, no end
    g4 = EdgeGuard(EdgeConfig(INF, 1.5, 0.10, 0.3), W)
    B, end = blk(g4, [r2], [8], det(1900.0, 560.0, 100.0), 21, cand=False)
    assert not B.any() and not end[0] and not g4.log
    # a Lost track that is predicted outside: vis < 0, blocked but not ended
    B, end = blk(EdgeGuard(EdgeConfig(INF, 1.5, 0.10, 0.3), W), [r2], [8], det(1900.0, 560.0, 100.0), 80)
    assert B[0, 0] and not end[0]
    # started at the border: no uncut width, no vis, only the height test acts
    r3 = EdgeRecord()
    for k in range(5):
        r3.add(1 + k, (1700.0 + 4 * k, 400.0, W, 500.0), W)
    assert not r3.wu
    g3 = EdgeGuard(EdgeConfig(1.62, 0.0, 0.10, 1.0), W)
    assert not blk(g3, [r3], [9], det(1900.0, 560.0, 100.0), 6)[0].any()
    assert blk(g3, [r3], [9], det(1900.0, 500.0, 200.0), 6)[0].any()
    # edge_to_yup: a higher bottom edge counts only when the key is set
    assert edge_config({"edge_enable": True}).yup == INF and edge_config({"edge_enable": True, "edge_to_yup": 0.11}).yup == 0.11
    for yup, hit in ((INF, False), (0.11, True)):
        gy = EdgeGuard(EdgeConfig(INF, 0.0, INF, 3.0, yup), W)
        gy.prepare([r], [9], [(1900.0, 340.0, W, 440.0)], f)                     # bottom edge 60 px higher: -0.6
        assert bool(gy._pairs) == hit, yup
    # front hold: track 7 (index 0) exits right at 4 px/frame (vis 0.2 at f21, t_exit 28.5), track 8 is in front.
    class Trk:
        def __init__(self, edge, box, end_frame_id):
            self.edge, self.x1y1x2y2, self.end_frame_id, self.held = edge, np.array(box, float), end_frame_id, []

        def hold(self, f):
            self.held.append(f)
            self.end_frame_id = f

    fh = EdgeConfig(INF, 1.5, INF, 0.3, INF, 0.3, 0.9, 60)
    assert edge_config({"edge_enable": True}).fh_vmax == -INF and not EdgeGuard(edge_config({"edge_enable": True}), W).fh_on
    jbox = (1880.0, 400.0, W, 500.0)

    def frame_fh(g, f, trk, matches, u_tracks):
        g.prepare([t.edge for t in trk], [7, 8], [jbox], f)
        g.filter(np.ones((2, 1), bool))
        blk = g.hold_pre(f, [7, 8], 1, None)
        res = g.hold_post(f, trk, [True, True], [7, 8], [jbox], matches, u_tracks)
        return blk, res

    ti, tk = Trk(r2, (1890.0, 400.0, W, 500.0), 21), Trk(EdgeRecord(), (1895.0, 450.0, 1915.0, 505.0), 20)
    g = EdgeGuard(fh, W)
    blk, (m, u) = frame_fh(g, 21, [ti, tk], [[0, 0]], [1])
    assert blk is None and u == [] and tk.held == [21] and abs(g._hold[8]["t_exit"] - 28.5) < 1e-6      # started
    ti.end_frame_id = 21
    blk, (m, u) = frame_fh(g, 22, [ti, tk], [[0, 0]], [1])
    assert blk is None and u == [] and tk.held == [21, 22] and g._hold[8]["n"] == 2                            # continues
    blk, (m, u) = frame_fh(g, 29, [ti, tk], [[1, 0]], [0])                                                     # f29 >= 28.5
    assert blk[0, 0] and not blk[1, 0] and g.end[0] and not g._hold                                           # i ends, k takes the box
    assert [e[1] for e in g.fh_log] == ["start", "end-i", "k-matched"], g.fh_log
    tk2 = Trk(EdgeRecord(), (1895.0, 450.0, 1915.0, 505.0), 20)
    g = EdgeGuard(fh, W)
    frame_fh(g, 21, [ti, tk2], [[0, 0]], [1])
    blk, (m, u) = frame_fh(g, 22, [ti, tk2], [], [0, 1])                                                       # i unmatched: the hold ends
    assert not g._hold and u == [0, 1] and tk2.held == [21]
    for kw, why in (({"fh_vmax": 0.1}, "vis 0.2 above vmax"), ({"fh_cov": 0.95}, "cover 0.909 below cov")):
        g = EdgeGuard(EdgeConfig(**{**fh.__dict__, **kw}), W)
        _, (m, u) = frame_fh(g, 21, [ti, Trk(EdgeRecord(), (1895.0, 450.0, 1915.0, 505.0), 20)], [[0, 0]], [1])
        assert u == [1] and not g._hold, why
    g = EdgeGuard(fh, W)
    _, (m, u) = frame_fh(g, 21, [ti, Trk(EdgeRecord(), (1895.0, 450.0, 1915.0, 495.0), 20)], [[0, 0]], [1])
    assert u == [1] and not g._hold                                                                           # k is not nearer (y2 495 < 500)
    _, (m, u) = frame_fh(g, 21, [ti, Trk(EdgeRecord(), (1895.0, 450.0, 1915.0, 505.0), 19)], [[0, 0]], [1])
    assert u == [1] and not g._hold                                                                           # k was not matched at t-1
    # inner-edge test: track 8 (r2) exits right, vis 0.2, inner-edge fit x1 1890, last x1 1886, w_full 150, 0.2 w_full = 30 px.
    assert edge_config({"edge_enable": True}).ij_fr == INF and edge_config({"edge_enable": True, "edge_ij_fr": 0.2}).ij_fr == 0.2
    def pairs(g, recs, ids, boxes, f):
        g.prepare(recs, ids, boxes, f)
        return g.filter(np.ones((len(recs), len(boxes)), bool)), g.end

    cfg_r3 = EdgeConfig(INF, 1.5, INF, 0.3, ij_fr=0.2)
    B, end = pairs(EdgeGuard(cfg_r3, W), [r2], [8], det(1700.0, 500.0, 100.0), 21)
    assert B[0, 0] and not end[0]                                # the box is 186 px back in the image: blocked, no end
    assert not pairs(EdgeGuard(cfg_r3, W), [r2], [8], det(1880.0, 500.0, 100.0), 21)[0].any()      # 6 px: no block
    assert not pairs(EdgeGuard(EdgeConfig(INF, 1.5, INF, 0.3), W), [r2], [8], det(1700.0, 500.0, 100.0), 21)[0].any()   # key off
    assert not pairs(EdgeGuard(cfg_r3, W), [r], [7], det(1700.0, 500.0, 100.0), 21)[0].any()        # r: vis 2.27 > 1, not exiting
    # reverse hold (edge_rh_nmax 2): track 8 takes the box that blocked track 7 (vis 0.2) -> hold of 2 frames, then the end.
    cfg_h2 = EdgeConfig(INF, 1.5, 0.10, 0.3, rh_nmax=2)
    assert EdgeGuard(cfg_h2, W).fh_on and not EdgeGuard(EdgeConfig(INF, 1.5, 0.10, 0.3), W).fh_on
    hbox = (1900.0, 460.0, W, 560.0)

    def frame_rh(g, f, trk, matches, u_tracks):
        g.prepare([t.edge for t in trk], [7, 8], [hbox], f)
        g.filter(np.ones((2, 1), bool))
        g.hold_pre(f, [7, 8], 1, None)
        return g.hold_post(f, trk, [True, True], [7, 8], [hbox], matches, u_tracks)

    ti, tk = Trk(r2, (1890.0, 400.0, W, 500.0), 20), Trk(EdgeRecord(), (1895.0, 450.0, 1915.0, 505.0), 20)
    g = EdgeGuard(cfg_h2, W)
    m, u = frame_rh(g, 21, [ti, tk], [[1, 0]], [0])
    assert u == [] and ti.held == [21] and not g.end[0] and abs(g._rh[7]["t_exit"] - 28.5) < 1e-6      # started, i held
    m, u = frame_rh(g, 22, [ti, tk], [[1, 0]], [0])
    assert u == [] and ti.held == [21, 22] and g._rh[7]["n"] == 2                                       # continues
    m, u = frame_rh(g, 23, [ti, tk], [[1, 0]], [0])
    assert u == [0] and g.end[0] and not g._rh and 7 in g._rh_done                                       # nmax reached: the end
    m, u = frame_rh(g, 24, [ti, tk], [[1, 0]], [0])
    assert u == [0] and g.end[0] and ti.held == [21, 22]                                                 # no second hold
    assert [e[1] for e in g.rh_log] == ["start", "end"], g.rh_log
    g = EdgeGuard(cfg_h2, W)
    frame_rh(g, 21, [ti, tk], [[1, 0]], [0])
    m, u = frame_rh(g, 22, [ti, tk], [[0, 0]], [1])
    assert not g._rh and u == [1] and [e[1] for e in g.rh_log] == ["start", "stop"]                   # i took no box: the hold stops
    g = EdgeGuard(cfg_h2, W)
    m, u = frame_rh(g, 21, [ti, tk], [], [0, 1])
    assert u == [0, 1] and g.end[0] and not g._rh                                                         # no taker: the end rule acts
    g = EdgeGuard(EdgeConfig(INF, 1.5, 0.10, 0.3, fh_vmax=0.3), W)
    m, u = frame_rh(g, 21, [ti, tk], [[1, 0]], [0])
    assert u == [0] and g.end[0]                                                                          # reverse hold off
    # exit memory (edge_to_gmem_n): r4 exited right at 4 px/frame in f1-10, then stood still (v_in 0 < vmin). Height ratio 2.0 at f21.
    r4 = EdgeRecord()
    for k in range(20):
        x1 = 1500.0 + 4 * min(k, 9)
        r4.add(1 + k, (x1, 400.0, min(x1 + 150.0, W), 500.0), W)
    assert edge_config({"edge_enable": True}).to_gmem_n == 0 and edge_config({"edge_enable": True, "edge_to_gmem_n": 30}).to_gmem_n == 30
    for n, hit in ((0, False), (10, False), (19, True), (30, True)):     # the run of 10 boxes lies in f1-10, 11-19 boxes back
        g = EdgeGuard(EdgeConfig(1.62, 1.5, INF, 0.3, to_gmem_n=n), W)
        assert pairs(g, [r4], [4], det(1900.0, 500.0, 200.0), 21)[0].any() == hit, n
    assert not pairs(EdgeGuard(EdgeConfig(1.62, 1.5, INF, 0.3, to_gmem_n=30), W), [r4], [4], det(1900.0, 500.0, 100.0), 21)[0].any()   # height ratio 1
    print("edge_reuse_lib self-check OK")


if __name__ == "__main__":
    import sys
    if "--self-check" in sys.argv:
        _self_check()
