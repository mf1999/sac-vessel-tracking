"""
simulate_detector_errors.py
---------------------------
The inputs with simulated detector errors (Table B.1 of the paper): the GT boxes of every
sequence as a detection file, with the errors of the RFDETRLargeVesselMega detector added at
the error level L. The paper uses four levels (L = 0.25, 0.5, 1.0, 2.0, seed 0; the detector stems
``GTerr025``, ``GTerr050``, ``GTerr100``, ``GTerr200``) and the clean set (``gt_clean``, the GT
boxes with one constant score).

Error model (all components at the same time; rates scale with L up to 1, noise values scale with L,
durations, shapes and scores stay):
    geometry and size noise of the own box (a latent Gaussian process along each GT track),
    dropout runs, merged boxes on near GT pairs, split parts, duplicates, low scores,
    ghost tracklets (border and interior) and pre-roll boxes before an entry and after an exit.
The random stream of a sequence and component is seeded by sha256(seed, sequence, component), so the
output depends on (L, seed, sequence) only. ``label_frame`` gives the classes of the calibration
(also used by ``tuning/build_study_root.py`` for the oracle identities of a detector cache).

Inputs
    MOTdataset/<seq>/gt/gt.txt, seqinfo.ini, img1/ (first frame number)
    results/<seq>/det/det_GT.txt                        (detection/gt_to_det_cache.py; box text of the GT boxes)
    results/uncert/models/detector_error_model.json     calibration of the error model (fitted on the
                                                        RFDETRLargeVesselMega cache against GT) and the
                                                        constants derived from it (high_score,
                                                        merge_validity, preroll_eligibility)

    results/dataset_splits/difficulty_split_v12.csv     the sequence list

The calibration was fitted on 63 sequences (its ``fit_sequences``): 45 train sequences and 18 of the 19 val sequences
(all except ovl8_0001), and no test sequence. A val number of a ``GTerr*`` input is therefore optimistic: the error
model saw val sequences.

Outputs (a sequence with both files is skipped)
    <out-dir>/<set>/<seq>.txt          det format  frame,-1,x,y,w,h,conf,-1,-1,-1
    <out-dir>/<set>/<seq>.labels.csv   row,frame,gt_ids,kind,low,src (the GT identities of each row)
    <set> is gt_clean or all_L<L>_s<seed>. The input ``GTerr050`` is all_L0.5_s0, and so on for the other levels.

    python scripts/detection/simulate_detector_errors.py gt-clean
    python scripts/detection/simulate_detector_errors.py set --level 0.5 [--seed 0] [--seqs ovl2_0007 ...]
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.special import ndtr

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

from evaluate import EI_EDGE_PX      # noqa: E402
from seq_io import LOCAL_DATA, read_seqinfo      # noqa: E402

MODEL = ROOT / "results" / "uncert" / "models" / "detector_error_model.json"
MANIFEST = ROOT / "results" / "dataset_splits" / "difficulty_split_v12.csv"
OUT_DIR = LOCAL_DATA / "boxsets"

# The calibration rules (classes of a detection box against the GT boxes of its frame).
T_MATCH = 0.5      # CLEAR match IoU (Hungarian, max IoU)
T_OK = 0.8         # a matched box with IoU >= T_OK is ok, else jitter
T_GHOST = 0.3      # no GT box with IoU >= T_GHOST (and no part rule) -> ghost
T_COV = 0.5        # merged: >= T_COV of each of two GT boxes is inside the box,
T_GAIN = 0.1       # and the box has an IoU with the union box of the two >= best single IoU + T_GAIN
T_PREC = 0.5       # part rule: >= T_PREC of the box lies on one GT box
T_FRAG_COV = 0.5   # an unmatched box that covers < T_FRAG_COV of its GT box is a fragment
NEAR_GAP = 0.5     # a GT pair with IoU 0 is "near" when the x gap <= NEAR_GAP * min width and the y extents overlap
H_BINS = [0, 30, 60, 120, 240, 1e9]
OCC_BINS = [-1, 0, 0.1, 0.3, 0.6, 1.01]          # share of the GT box that other GT boxes cover
PIOU_BINS = [-1, 0, 0.05, 0.15, 0.3, 0.5, 1.01]  # GT pair IoU; bin (-1, 0] = near pairs with no overlap
TYPES = ("geometry_jitter", "size", "dropout", "merged", "split", "duplicate", "ghost", "lowscore")


# ── helpers ──────────────────────────────────────────────────────────────────
def manifest_seqs() -> list[str]:
    with MANIFEST.open(newline="") as fh:
        return sorted(r["seq_name"] for r in csv.DictReader(fh))


def rng_for(*parts):
    """A generator seeded by sha256 of the parts (independent of Python's hash salt and of the sequence order)."""
    h = hashlib.sha256("|".join(str(p) for p in parts).encode()).digest()
    return np.random.default_rng(int.from_bytes(h[:8], "little"))


def set_name(level: float, seed: int) -> str:
    s = f"{float(level):g}"
    return f"all_L{s if '.' in s else s + '.0'}_s{seed}"


def atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    part.write_text(text)
    part.rename(path)


def read_lines(path: Path) -> list[str]:
    return [ln for ln in Path(path).read_text().splitlines() if ln.strip()]


def read_labels(path: Path) -> list[tuple]:
    """-> list of (frame, [gt ids], kind, low) in row order."""
    with open(path, newline="") as fh:
        return [(int(r["frame"]), [int(x) for x in r["gt_ids"].split(";") if x], r["kind"], int(r["low"]))
                for r in csv.DictReader(fh)]


def write_labels(path: Path, labels) -> None:
    lines = ["row,frame,gt_ids,kind,low,src"]
    for i, (f, ids, kind, low) in enumerate(labels):
        lines.append(f"{i},{f},{';'.join(str(x) for x in ids)},{kind},{int(low)},")
    atomic_write(path, "\n".join(lines) + "\n")


def gt_table(seq: str):
    """-> (rows, f0, nfr, W, H). rows: (frame, gid, x, y, w, h, text) in gt.txt (= det_GT.txt) order, conf != 0 only;
    text is the box text of det_GT.txt."""
    si = read_seqinfo(ROOT / "MOTdataset" / seq)
    gt = [ln.split(",") for ln in read_lines(ROOT / "MOTdataset" / seq / "gt" / "gt.txt")]
    gt = [p for p in gt if float(p[6]) != 0]
    dl = read_lines(ROOT / "results" / seq / "det" / "det_GT.txt")
    assert len(gt) == len(dl), seq
    rows = []
    for g, d in zip(gt, dl):
        p = d.split(",")
        assert p[0] == g[0] and p[2:6] == g[2:6], seq
        rows.append((int(p[0]), int(float(g[1])), *(float(v) for v in p[2:6]), ",".join(p[2:6])))
    return rows, si["frame_start"], si["seq_length"], float(si["im_width"]), float(si["im_height"])


def overlaps(D, G):
    """D (n,4), G (m,4) xywh -> iou, cov (inter / area G), prec (inter / area D)."""
    D = np.asarray(D, float).reshape(-1, 4)
    G = np.asarray(G, float).reshape(-1, 4)
    x1 = np.maximum(D[:, None, 0], G[None, :, 0])
    y1 = np.maximum(D[:, None, 1], G[None, :, 1])
    x2 = np.minimum(D[:, None, 0] + D[:, None, 2], G[None, :, 0] + G[None, :, 2])
    y2 = np.minimum(D[:, None, 1] + D[:, None, 3], G[None, :, 1] + G[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    ad = (D[:, 2] * D[:, 3])[:, None]
    ag = (G[:, 2] * G[:, 3])[None, :]
    iou = inter / np.maximum(ad + ag - inter, 1e-9)
    return iou, inter / np.maximum(ag, 1e-9), inter / np.maximum(ad, 1e-9)


def union_box(a, b):
    x1, y1 = min(a[0], b[0]), min(a[1], b[1])
    x2, y2 = max(a[0] + a[2], b[0] + b[2]), max(a[1] + a[3], b[1] + b[3])
    return (x1, y1, x2 - x1, y2 - y1)


def label_frame(D, G):
    """Label the det boxes D against the GT boxes G of one frame. -> per det (type, gt index, best IoU, targets):
    type in merged, ok, jitter, fragment, ghost; targets are the GT indices that the box stands for."""
    n, m = len(D), len(G)
    if m == 0:
        return [("ghost", -1, 0.0, []) for _ in range(n)]
    if n == 0:
        return []
    matched = [-1] * m
    iou, cov, prec = overlaps(D, G)
    r, c = linear_sum_assignment(-iou)
    m_of_d = {}
    for i, j in zip(r, c):
        if iou[i, j] >= T_MATCH:
            m_of_d[i] = j
            matched[j] = i
    res = []
    for i in range(n):
        gb = int(np.argmax(iou[i]))
        bi = float(iou[i, gb])
        big = [j for j in range(m) if cov[i, j] >= T_COV]
        typ, tgt, g_out = None, [], gb
        if len(big) >= 2:
            best_u = max(((overlaps([D[i]], [union_box(G[a], G[b])])[0][0, 0], a, b)
                          for a in big for b in big if a < b))
            if best_u[0] >= bi + T_GAIN:           # a GT box nested in another one is not a merge
                typ, tgt = "merged", big
        if typ is None and i in m_of_d:
            g_out = m_of_d[i]
            typ, tgt = ("ok" if iou[i, g_out] >= T_OK else "jitter"), [g_out]
        if typ is None:
            gp = int(np.argmax(prec[i]))
            if bi >= T_GHOST or prec[i, gp] >= T_PREC:
                g_out = gb if bi >= T_GHOST else gp
                typ = "fragment" if matched[g_out] != -1 or cov[i, g_out] < T_FRAG_COV else "jitter"
                tgt = [g_out]
            else:
                typ, g_out = "ghost", gb
        res.append((typ, g_out, bi, tgt))
    return res


def bin_of(v, edges):
    return int(np.clip(np.searchsorted(edges, v, side="left") - 1, 0, len(edges) - 2))


def _border(b, W):
    return b[0] <= EI_EDGE_PX or b[0] + b[2] >= W - EI_EDGE_PX


# ── the error model ──────────────────────────────────────────────────────────
def _counts(d):
    k = np.array([int(x) for x in d])
    v = np.array([d[x] for x in d], float)
    return k, v / v.sum()


class Cal:
    """The calibration parameters in sampler form, and the constants derived from them."""

    def __init__(self):
        model = json.loads(MODEL.read_text())
        self.high, self.mval, self.elig = model["high_score"], model["merge_validity"], model["preroll_eligibility"]
        c = model["calibration"]
        nz = c["noise"]
        self.Q = {k: {cell: np.asarray(v, float) for cell, v in nz["quantiles"][k].items()}
                  for k in ("dx", "dy", "lrw", "lrh")}
        R = np.asarray(nz["latent_corr"], float)
        self.Lc = np.linalg.cholesky(R + 1e-9 * np.eye(5))
        a, ac = nz["latent_acf"], nz["latent_acf_per_component"]["conf"]
        self.ws = np.array([a["w_slow"]] * 4 + [ac["w_slow"]])
        self.wf = np.array([a["w_fast"]] * 4 + [ac["w_fast"]])
        self.rs = np.array([a["rho_slow"]] * 4 + [ac["rho_slow"]])
        self.rf = np.array([a["rho_fast"]] * 4 + [ac["rho_fast"]])
        self.sws, self.swf, self.swe = np.sqrt(self.ws), np.sqrt(self.wf), np.sqrt(1 - self.ws - self.wf)
        d = c["dropout"]
        self.drop_tab = d["onset_hazard_table"]
        self.drop_first = d["first_frame_miss_prob"]
        self.drop_len = _counts(d["run_length_counts"])
        self.drop_len_first = _counts(d["run_length_counts_first_frame"])
        ls = c["low_score"]
        self.low_init, self.low_onset, self.low_stay = (ls[k]["table"] for k in ("p_init", "p_onset", "p_stay"))
        self.qlow, self.qhigh = np.asarray(ls["conf_quantiles_low"]), np.asarray(ls["conf_quantiles_high"])
        m = c["merge"]
        self.m_hz, self.m_extra = m["onset_hazard_by_pair_iou_bin"], m["extra_merged_box_rate_by_pair_iou_bin"]
        self.m_len = _counts(m["run_length_counts"])
        self.m_both, self.m_small = m["p_both_absorbed"], m["p_absorbed_is_smaller_when_one"]
        self.m_shape = np.asarray(m["shape_samples"], float)           # dx1 dy1 dx2 dy2 conf
        s = c["split"]
        self.s_hz, self.s_len, self.s_keep = s["onset_hazard_by_hbin"], _counts(s["run_length_counts"]), s["p_own_kept"]
        self.s_np = _counts(s["n_parts_counts"])
        sh = np.asarray(s["shape_samples"], float)                      # x1 y1 x2 y2 conf has_own
        self.s_shape = {1: sh[sh[:, 5] > 0.5], 0: sh[sh[:, 5] <= 0.5]}
        du = c["duplicate"]
        self.d_hz, self.d_len = du["onset_hazard_by_hbin"], _counts(du["run_length_counts"])
        self.d_shape = np.asarray(du["shape_samples"], float)           # x1 y1 x2 y2 conf iou_own
        self.ghost = c["ghost"]
        self.pre = c["preroll"]
        self.cq = {k: np.asarray(self.ghost[k]["conf_quantiles"], float) for k in ("border", "interior", "edge_window")}

    @staticmethod
    def q(arr, u):
        return np.interp(u, (np.arange(len(arr)) + 0.5) / len(arr), arr)


def _rel(b, shp):
    """Box (x, y, w, h) of a shape row (x1, y1, x2, y2 in units of the box b)."""
    return (b[0] + shp[0] * b[2], b[1] + shp[1] * b[3], (shp[2] - shp[0]) * b[2], (shp[3] - shp[1]) * b[3])


def _iou(a, b):
    ix = max(0.0, min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1]))
    i = ix * iy
    return i / max(a[2] * a[3] + b[2] * b[3] - i, 1e-9)


def _draw(rng, rows, own, ok, first, tries=30):
    """The episode's row if its IoU with the own box satisfies ok, else a row drawn at random that does (rejection)."""
    shp = first
    for _ in range(tries):
        if ok(_iou(_rel(own, shp), own)):
            return shp
        shp = rows[rng.integers(len(rows))]
    return shp


def _choice(rng, cv):
    return int(rng.choice(cv[0], p=cv[1]))


def border_ends(tracks, fr, box, W, lim):
    """Every entry (first GT frame of a segment) and exit (last) of a GT track that touches the left or right border:
    [(gid, kind, step, frame, box, side, room)]; room = the frames of the sequence beyond the end (lim = (first frame, last + 1)).
    A segment ends at a gap of 2 frames or more."""
    out = []
    for g in sorted(tracks):
        idx = tracks[g]
        fs = fr[idx]
        for seg in np.split(np.arange(len(idx)), np.where(np.diff(fs) >= 2)[0] + 1):
            for k, step, kind in ((seg[0], -1, "entry"), (seg[-1], 1, "exit")):
                b = box[idx[k]]
                side = "L" if b[0] <= EI_EDGE_PX else "R" if b[0] + b[2] >= W - EI_EDGE_PX else None
                if side:
                    room = int(fs[k]) - lim[0] if step < 0 else lim[1] - 1 - int(fs[k])
                    out.append((g, kind, step, int(fs[k]), b, side, room))
    return out


def near_pairs(box, gid, ii, giou):
    """The near GT pairs of one frame: {(id a, id b): (row a, row b, iou)}."""
    out = {}
    for a in range(len(ii)):
        for b in range(a + 1, len(ii)):
            ga, gb_ = box[ii[a]], box[ii[b]]
            iou = giou[a, b]
            if iou <= 0:
                xgap = max(ga[0], gb_[0]) - min(ga[0] + ga[2], gb_[0] + gb_[2])
                yov = min(ga[1] + ga[3], gb_[1] + gb_[3]) - max(ga[1], gb_[1])
                if not (xgap <= NEAR_GAP * min(ga[2], gb_[2]) and yov > 0):
                    continue
            ida, idb = int(gid[ii[a]]), int(gid[ii[b]])
            out[(min(ida, idb), max(ida, idb))] = (ii[a], ii[b], float(iou))
    return out


def mergeable(a, b, shapes):
    """Which merged-box shape rows (dx1 dy1 dx2 dy2 conf) give a box that label_frame labels as merged on the GT pair a, b."""
    ux, uy = min(a[0], b[0]), min(a[1], b[1])
    ux2, uy2 = max(a[0] + a[2], b[0] + b[2]), max(a[1] + a[3], b[1] + b[3])
    uw, uh = ux2 - ux, uy2 - uy
    x1, y1, x2, y2 = ux + shapes[:, 0] * uw, uy + shapes[:, 1] * uh, ux2 + shapes[:, 2] * uw, uy2 + shapes[:, 3] * uh
    ad = np.maximum(x2 - x1, 0) * np.maximum(y2 - y1, 0)

    def inter(t):
        return (np.clip(np.minimum(x2, t[0] + t[2]) - np.maximum(x1, t[0]), 0, None) *
                np.clip(np.minimum(y2, t[1] + t[3]) - np.maximum(y1, t[1]), 0, None))

    ia, ib, iu = inter(a), inter(b), inter((ux, uy, uw, uh))
    iou = lambda i, t: i / np.maximum(ad + t[2] * t[3] - i, 1e-9)  # noqa: E731
    return ((ia / (a[2] * a[3]) >= 0.5) & (ib / (b[2] * b[3]) >= 0.5) &
            (iou(iu, (ux, uy, uw, uh)) >= np.maximum(iou(ia, a), iou(ib, b)) + 0.1))


def sample_seq(seq, types, L, seed, cal):
    """-> (lines, labels) of one sequence. lines: det rows sorted by frame; labels: (frame, ids, kind, low) per row."""
    types = set(types)
    high = cal.high
    rows, f0, nfr, W, H = gt_table(seq)
    n = len(rows)
    R = lambda comp: rng_for(seed, seq, comp)  # noqa: E731
    if n == 0 and "ghost" not in types:
        return [], []
    fr = np.array([r[0] for r in rows], int)
    gid = np.array([r[1] for r in rows], int)
    box = np.array([r[2:6] for r in rows], float).reshape(-1, 4)
    byf = defaultdict(list)
    for i in range(n):
        byf[fr[i]].append(i)
    # features: height bin, occ (the largest share of another GT box that this box covers), border
    hb = np.array([bin_of(h, H_BINS) for h in box[:, 3]], int)
    occ = np.zeros(n)
    brd = np.array([_border(b, W) for b in box], bool)
    pairs = defaultdict(dict)
    for f, ii in byf.items():
        if len(ii) < 2:
            continue
        Gb = [tuple(box[i]) for i in ii]
        giou, gcov, _ = overlaps(Gb, Gb)
        np.fill_diagonal(giou, 0)
        np.fill_diagonal(gcov, 0)
        occ[ii] = gcov.max(1)
        if "merged" in types:
            pairs[f] = near_pairs(box, gid, ii, giou)
    ob = np.array([bin_of(o, OCC_BINS) for o in occ], int)
    occ1 = (occ > 0).astype(int)
    tracks = {}
    for g in np.unique(gid):
        idx = np.where(gid == g)[0]
        tracks[int(g)] = idx[np.argsort(fr[idx], kind="stable")]

    # ---- latent noise / conf process (every GT track; advances over gaps)
    noisy = L > 0 and bool({"geometry_jitter", "size"} & types)
    Z = np.zeros((n, 5))
    if noisy or "lowscore" in types:
        rz = R("latent")
        for g in sorted(tracks):
            idx = tracks[g]
            fs = fr[idx]
            Nm = rz.standard_normal((3 * len(idx) + 2, 5)) @ cal.Lc.T
            S, F = Nm[0], Nm[1]
            for k, r in enumerate(idx):
                if k > 0:
                    d = fs[k] - fs[k - 1]
                    a, b = cal.rs ** d, cal.rf ** d
                    S = a * S + np.sqrt(1 - a * a) * Nm[2 + 3 * k]
                    F = b * F + np.sqrt(1 - b * b) * Nm[3 + 3 * k]
                Z[r] = cal.sws * S + cal.swf * F + cal.swe * Nm[4 + 3 * k]
    U = ndtr(Z)

    # ---- own-box geometry
    B = box.copy()
    if noisy:
        val = np.zeros((n, 4))
        cell = np.array([f"{h},{o}" for h, o in zip(hb, occ1)])
        for cname in np.unique(cell):
            m = cell == cname
            for c, comp in enumerate(("dx", "dy", "lrw", "lrh")):
                val[m, c] = cal.q(cal.Q[comp][cname], U[m, c])
        val *= L
        if "geometry_jitter" not in types:
            val[:, :2] = 0
        if "size" not in types:
            val[:, 2:] = 0

        def make_box(v, b):
            cx, cy = b[:, 0] + b[:, 2] / 2 + v[:, 0] * b[:, 2], b[:, 1] + b[:, 3] / 2 + v[:, 1] * b[:, 3]
            w, h = b[:, 2] * np.exp(v[:, 2]), b[:, 3] * np.exp(v[:, 3])
            return np.stack([cx - w / 2, cy - h / 2, w, h], 1)

        def iou_vec(a, b):
            ix = np.clip(np.minimum(a[:, 0] + a[:, 2], b[:, 0] + b[:, 2]) - np.maximum(a[:, 0], b[:, 0]), 0, None)
            iy = np.clip(np.minimum(a[:, 1] + a[:, 3], b[:, 1] + b[:, 3]) - np.maximum(a[:, 1], b[:, 1]), 0, None)
            return ix * iy / np.maximum(a[:, 2] * a[:, 3] + b[:, 2] * b[:, 3] - ix * iy, 1e-9)

        B = make_box(val, box)
        # The measured noise is the noise of own boxes (IoU >= 0.5 with the GT box). Shrink the noise of a box
        # with IoU < 0.5 by 0.7 until it is an own box again.
        for _ in range(12):
            bad = iou_vec(B, box) < 0.5
            if not bad.any():
                break
            val[bad] *= 0.7
            B[bad] = make_box(val[bad], box[bad])

    # ---- merged episodes (pair level)
    mabs = np.zeros(n, bool)
    inmerge = np.zeros(n, bool)
    recs = []        # (frame, group, order, box text, conf, ids, kind, low)

    def btxt(b):
        return f"{b[0]:.2f},{b[1]:.2f},{b[2]:.2f},{b[3]:.2f}"

    if "merged" in types:
        rm = R("merged")
        mval = cal.mval
        rowof = {f: {int(gid[i]): i for i in ii} for f, ii in byf.items()}
        active, prev_pairs, prev_merged = {}, {}, set()
        for f in range(f0, f0 + nfr):
            cur, ro = pairs.get(f, {}), rowof.get(f, {})
            # an episode lasts its drawn length while both GT boxes exist
            for pk in list(active):
                if f > active[pk]["end"] or pk[0] not in ro or pk[1] not in ro:
                    del active[pk]
            items = [(pk, ro[pk[0]], ro[pk[1]], None) for pk in active]
            items += [(pk, v[0], v[1], v[2]) for pk, v in cur.items() if pk not in active]
            merged_now = set()
            for pk, ia, ib, iou in items:
                if pk not in active:
                    pb = bin_of(iou, PIOU_BINS)
                    if pk in prev_pairs and pk not in prev_merged \
                            and rm.random() < min(1.0, cal.m_hz[str(pb)] / mval[str(pb)] * L):
                        valid = np.nonzero(mergeable(box[ia], box[ib], cal.m_shape))[0]
                        if len(valid):
                            u = rm.random()
                            mode = "both" if u < cal.m_both else ("small" if rm.random() < cal.m_small else "large")
                            active[pk] = {"end": f + _choice(rm, cal.m_len) - 1, "mode": mode,
                                          "shape": cal.m_shape[valid[rm.integers(len(valid))]]}
                if pk in active:
                    ep = active[pk]
                    merged_now.add(pk)
                    inmerge[[ia, ib]] = True
                    if ep["mode"] == "both":
                        mabs[[ia, ib]] = True
                    else:
                        small = ia if box[ia, 2] * box[ia, 3] <= box[ib, 2] * box[ib, 3] else ib
                        large = ib if small == ia else ia
                        mabs[small if ep["mode"] == "small" else large] = True
                    shp = ep["shape"]
                elif rm.random() < min(1.0, cal.m_extra[str(pb)] / mval[str(pb)] * L) \
                        and mergeable(box[ia], box[ib], cal.m_shape).any():
                    valid = np.nonzero(mergeable(box[ia], box[ib], cal.m_shape))[0]
                    shp = cal.m_shape[valid[rm.integers(len(valid))]]
                    inmerge[[ia, ib]] = True
                else:
                    continue
                a_, b_ = box[ia], box[ib]
                ux, uy = min(a_[0], b_[0]), min(a_[1], b_[1])
                ux2, uy2 = max(a_[0] + a_[2], b_[0] + b_[2]), max(a_[1] + a_[3], b_[1] + b_[3])
                uw, uh = ux2 - ux, uy2 - uy
                x1, y1, x2, y2 = ux + shp[0] * uw, uy + shp[1] * uh, ux2 + shp[2] * uw, uy2 + shp[3] * uh
                recs.append((f, 1, min(ia, ib), 0, btxt((x1, y1, x2 - x1, y2 - y1)), shp[4],
                             sorted({int(gid[ia]), int(gid[ib])}), "merged", 0))
            prev_pairs, prev_merged = cur, merged_now

    # ---- dropout (per track)
    miss = np.zeros(n, bool)
    if "dropout" in types:
        rd = R("dropout")
        for g in sorted(tracks):
            idx = tracks[g]
            fs = fr[idx]
            run_left, prev_miss = 0, False
            for k, r in enumerate(idx):
                cons = k > 0 and fs[k] == fs[k - 1] + 1
                if run_left > 0 and cons:
                    miss[r] = True
                    run_left -= 1
                    prev_miss = True
                    continue
                run_left = 0
                if k == 0:
                    if rd.random() < min(1.0, cal.drop_first[str(bool(brd[r]))] * L):
                        miss[r] = True
                        run_left = _choice(rd, cal.drop_len_first) - 1
                elif cons and not prev_miss:
                    p = cal.drop_tab[f"{hb[r]},{ob[r]},{int(brd[r])}"] * L
                    if rd.random() < min(1.0, p):
                        miss[r] = True
                        run_left = _choice(rd, cal.drop_len) - 1
                prev_miss = bool(miss[r])

    # ---- split + duplicate episodes, own state after split (per track)
    base_own = ~(miss | mabs)
    ownk = base_own.copy()
    parts = defaultdict(list)       # row -> [(box text, conf)]
    dups = {}                       # row -> (box text, conf)
    if "split" in types or "duplicate" in types:
        rs_, rdp = R("split"), R("duplicate")
        for g in sorted(tracks):
            idx = tracks[g]
            fs = fr[idx]
            s_left, d_left, s_prev, d_prev = 0, 0, False, False
            s_pool = d_shape = None
            s_keep_ep = True
            for k, r in enumerate(idx):
                cons = k > 0 and fs[k] == fs[k - 1] + 1
                prev_own = cons and ownk[idx[k - 1]]
                s_on = d_on = False
                if "split" in types:
                    if s_left > 0 and cons:
                        s_on, s_left = True, s_left - 1
                    else:
                        s_left = 0
                        if cons and prev_own and not s_prev and rs_.random() < min(1.0, cal.s_hz[str(hb[r])] * L):
                            s_on, s_left = True, _choice(rs_, cal.s_len) - 1
                            s_pool = {h: cal.s_shape[h][rs_.integers(len(cal.s_shape[h]), size=4)] for h in (0, 1)}
                            # the own box is present or absent for the whole episode
                            s_keep_ep = rs_.random() < cal.s_keep
                    s_prev = s_on
                if "duplicate" in types:
                    if d_left > 0 and cons:
                        d_on, d_left = True, d_left - 1
                    else:
                        d_left = 0
                        if cons and prev_own and not d_prev and rdp.random() < min(1.0, cal.d_hz[str(hb[r])] * L):
                            d_on, d_left = True, _choice(rdp, cal.d_len) - 1
                            d_shape = cal.d_shape[rdp.integers(len(cal.d_shape))]
                    d_prev = d_on
                if s_on and base_own[r]:
                    keep = s_keep_ep
                    npart = _choice(rs_, cal.s_np)
                    for j in range(npart):
                        shp = s_pool[int(keep)][j]
                        if keep:       # a part must keep IoU < 0.5 with the own box, else the label is dup
                            shp = _draw(rs_, cal.s_shape[1], B[r], lambda v: v < 0.5, shp)
                        parts[r].append((_rel(B[r], shp), shp[4]))
                    ownk[r] = keep
                if d_on and ownk[r] and base_own[r]:
                    # a dup must keep IoU >= 0.5 with the own box
                    shp = _draw(rdp, cal.d_shape, B[r], lambda v: v >= 0.5, d_shape)
                    dups[r] = (_rel(B[r], shp), shp[4])

    # ---- low score (per track, along the own frames)
    low = np.zeros(n, bool)
    conf = np.full(n, float(high))
    if "lowscore" in types:
        rl = R("lowscore")
        for g in sorted(tracks):
            idx = tracks[g]
            fs = fr[idx]
            b1 = bool(brd[idx[0]])
            prev_own, prev_low = False, False
            for k, r in enumerate(idx):
                cons = k > 0 and fs[k] == fs[k - 1] + 1
                if not ownk[r]:
                    prev_own = False
                    continue
                age = fs[k] - fs[0]
                e4 = int(np.searchsorted((5, 13, 25), age, side="right"))
                e4 = e4 if (b1 and e4 < 3) else 3
                key = f"{e4},{occ1[r]},{int(inmerge[r])}"
                if not (prev_own and cons):
                    p = min(1.0, cal.low_init[key] * L)
                elif prev_low:
                    p = cal.low_stay[key]
                else:
                    p = min(1.0, cal.low_onset[key] * L)
                lo = rl.random() < p
                low[r] = lo
                conf[r] = cal.q(cal.qlow if lo else cal.qhigh, U[r, 4])
                prev_own, prev_low = True, lo

    # ---- own, part, dup boxes
    for i in range(n):
        f = int(fr[i])
        if ownk[i]:
            txt = btxt(B[i]) if noisy else rows[i][6]
            recs.append((f, 0, i, 0, txt, conf[i], [int(gid[i])], "own", int(low[i])))
        for j, (b, c) in enumerate(parts.get(i, [])):
            recs.append((f, 0, i, 1 + j, btxt(b), c, [int(gid[i])], "part", 0))
        if i in dups:
            b, c = dups[i]
            recs.append((f, 0, i, 9, btxt(b), c, [int(gid[i])], "dup", 0))

    # ---- ghosts (births per frame) and entry / exit pre-roll
    if "ghost" in types:
        rg = R("ghost")
        for cls in ("border", "interior"):
            gcfg = cal.ghost[cls]
            samp = np.asarray(gcfg["tracklet_samples"], float)             # cx cy w h n conf_mean
            sd = gcfg["frame_jitter_robust_sd"]
            births = rg.poisson(gcfg["births_per_frame"] * L, size=nfr)
            for t in np.nonzero(births)[0]:
                for _ in range(int(births[t])):
                    cx, cy, w0, h0, nn, _cm = samp[rg.integers(len(samp))]
                    if cls == "interior":
                        cx = rg.uniform(w0 / 2, max(w0 / 2, W - w0 / 2))
                    else:
                        d = min(cx, W - cx)
                        cx = d if rg.random() < 0.5 else W - d
                    cy = rg.uniform(h0 / 2, max(h0 / 2, H - h0 / 2))
                    for k in range(int(nn)):
                        f = f0 + int(t) + k
                        if f >= f0 + nfr:
                            break
                        w = w0 * np.exp(rg.normal(0, sd["dlw"]))
                        x = cx + rg.normal(0, sd["dcx"]) * w0 - w / 2
                        y = cy + rg.normal(0, sd["dcy"]) * h0 - h0 / 2
                        recs.append((f, 2, 0, len(recs), btxt((x, y, w, h0)),
                                     cal.q(cal.cq[cls], rg.random()), [], "ghost", 0))
        rp = R("preroll")
        elig = cal.elig
        for g, kind, step, fstart, b, side, room in border_ends(tracks, fr, box, W, (f0, f0 + nfr)):
            if room < 1:
                continue
            have = set(int(x) for x in fr[tracks[g]])
            pcfg = cal.pre[kind]
            kk, pp = _counts(pcfg["length_counts"])
            p_pos = 1.0 - pp[kk == 0].sum()
            rw = cal.q(np.asarray(pcfg["w_ratio_quantiles"], float), rp.random())
            if rw * b[2] > 0.10 * W:        # such a box is no edge-window ghost: the calibration never saw it
                continue
            if rp.random() >= min(1.0, p_pos / elig[kind] * L):
                continue
            pos = kk > 0
            m = int(rp.choice(kk[pos], p=pp[pos] / pp[pos].sum()))
            rh = cal.q(np.asarray(pcfg["h_ratio_quantiles"], float), rp.random())
            for j in range(1, m + 1):
                f = fstart + step * j
                if not (f0 <= f < f0 + nfr) or f in have:
                    break
                w, h = rw * b[2], rh * b[3]
                x = 0.0 if side == "L" else W - w
                recs.append((f, 3, 0, len(recs), btxt((x, b[1] + b[3] / 2 - h / 2, w, h)),
                             cal.q(cal.cq["edge_window"], rp.random()), [], "preroll", 0))

    recs.sort(key=lambda r: r[:4])
    lines = [f"{r[0]},-1,{r[4]},{r[5]:.4f},-1,-1,-1" for r in recs]
    labels = [(r[0], r[6], r[7], r[8]) for r in recs]
    return lines, labels


def gt_clean_seq(seq, high):
    rows, *_ = gt_table(seq)
    lines = [f"{r[0]},-1,{r[6]},{high:.4f},-1,-1,-1" for r in rows]
    labels = [(r[0], [r[1]], "own", 0) for r in rows]
    return lines, labels


def write_set(d: Path, seqs, fn) -> None:
    done = 0
    for seq in seqs:
        t, lb = d / f"{seq}.txt", d / f"{seq}.labels.csv"
        if t.exists() and lb.exists():
            continue
        lines, labels = fn(seq)
        write_labels(lb, labels)
        atomic_write(t, "\n".join(lines) + ("\n" if lines else ""))      # the det file is written last
        done += 1
    print(f"{d.name}: wrote {done}, kept {len(seqs) - done} of {len(seqs)} sequences", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=("gt-clean", "set"))
    ap.add_argument("--level", type=float, help="error level L (set)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--seqs", nargs="*", help="default: every sequence of the manifest")
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR, help=f"default {OUT_DIR}")
    a = ap.parse_args()
    seqs = a.seqs or manifest_seqs()
    cal = Cal()
    if a.cmd == "gt-clean":
        write_set(a.out_dir / "gt_clean", seqs, lambda s: gt_clean_seq(s, cal.high))
    else:
        if a.level is None:
            ap.error("set needs --level")
        write_set(a.out_dir / set_name(a.level, a.seed), seqs, lambda s: sample_seq(s, TYPES, a.level, a.seed, cal))


if __name__ == "__main__":
    main()
