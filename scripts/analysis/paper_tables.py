"""
paper_tables.py
---------------
Print the tables of the paper, with the table numbers of the paper, from the files of this repository.

    python scripts/analysis/paper_tables.py                       # every table
    python scripts/analysis/paper_tables.py --table 4 C.3         # these tables only
    python scripts/analysis/paper_tables.py --table text          # numbers that only the text of the paper gives

    1               dataset statistics                            GT files
    2               the rules and how often each one acts         rule_counts.py (it runs the tracker)
    3               computational cost per frame                   time_per_frame.py (the times; it needs a GPU)
    4, C.1, C.2     the eleven runs on test, train and val        track files, evaluated here
    5               without and with both modifications           track files, evaluated here
    C.3             identity errors on each test sequence         track files, evaluated here
    6, 7, B.1       ablation, controlled inputs                   results/optuna/tracktrack_unlocked_entries.json
    8               FVessel                                       results/fvessel/metrics.json
    A.1, A.2        training data of the detector                 docs/detector_training_data.json
    D.1             main parameters                               results/optuna/tracktrack_unlocked_entries.json

Five tables are not in the paper. They are part of docs/trackers.md, the supplementary material that the paper names:

    S.1 to S.4      all parameters of the rules, their values     results/optuna/tracktrack_unlocked_entries.json
    S.5             fixed constants of the two modifications      the two libraries in scripts/

Tables 1, 4, 5, A.2, C.1, C.2 and C.3 and ``text`` need ``MOTdataset/`` (the GT and seqinfo.ini, no images). No table needs
a model or a GPU. ``run_tracktrack.py`` writes the TrackTrack track files again; the metrics in the entries file are
those of these tracks, from the same evaluator.

A bold value is the best of its column (in Tables 6 and 7, of its role or input).
"""
from __future__ import annotations

import argparse
import csv
import functools
import json
import math
import multiprocessing as mp
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import detector_uncertainty_lib as dul                        # noqa: E402
import edge_reuse_lib as erl                                  # noqa: E402
import evaluate as ev                                         # noqa: E402
from dataset_splits import SPLIT_MANIFEST                     # noqa: E402
from seq_io import read_seqinfo                               # noqa: E402

ENTRIES = json.loads((ROOT / "results" / "optuna" / "tracktrack_unlocked_entries.json").read_text())
DETECTOR, REID = "RFDETRLargeVesselMega", "clipreid_sibenikreid418"
ROLES = ("train", "val", "test")
COUNTS, MEANS = ("IDSW", "ID_reuse", "FN", "FP"), ("HOTA", "MOTA", "IDF1")
LOW = {"IDSW", "ID_reuse", "err", "FN", "FP"}                 # columns in which the lowest value is the best
COLS = ("IDSW", "ID_reuse", "err", "FN", "FP", "HOTA", "MOTA", "IDF1")
HEAD = ("IDSW", "ID reuse", "Identity errors", "FN", "FP", "HOTA", "MOTA", "IDF1")
OURS = "TrackTrack + uncert + edge (ours)"
MODS = {"unlocked": "TrackTrack", "uncert-unlocked": "TrackTrack + uncert", "edge-unlocked": "TrackTrack + edge",
        "edge-uncert-unlocked": OURS}
# (name in the paper, uses appearance, track label)
RUNS = [(name, reid, f"{key}__{DETECTOR}" + (f"__{REID}" if reid else "")) for name, key, reid in (
    ("Deep OC-SORT", "deepocsort", True), ("OC-SORT", "ocsort", False), ("Hybrid-SORT", "hybridsort", True),
    ("StrongSORT", "strongsort", True), ("BoostTrack", "boosttrack", True), ("SFSORT", "sfsort", False),
    ("OccluBoost", "occluboost", True), ("BoT-SORT", "botsort", True), ("ByteTrack", "bytetrack", False))]
RUNS += [(MODS[m], True, f"tracktrack__{DETECTOR}__{REID}__{m}") for m in ("unlocked", "edge-uncert-unlocked")]
FPS = 25


# ── output ──────────────────────────────────────────────────────────────────────────────────────────────────────────
def show(number: str, title: str, head, rows) -> None:
    title += " (not in the paper)" if number.startswith("S.") else ""
    rows = [[str(c) for c in r] for r in rows]
    right = [i and all(not r[i] or r[i].strip("*")[:1].isdigit() for r in rows) for i in range(len(head))]
    print(f"\n## Table {number}: {title}\n")
    print("| " + " | ".join(head) + " |")
    print("|" + "|".join("---:" if r else "---" for r in right) + "|")
    for r in rows:
        print("| " + " | ".join(r) + " |")


def text(row: dict, col: str) -> str:
    return f"{100 * row[col]:.2f}" if col in MEANS else str(int(row[col]))


def bold(rows: list[dict], cols=COLS) -> list[list[str]]:
    """The cells of ``rows``, with the best printed value of each column in bold."""
    best = {c: (min if c in LOW else max)(float(text(r, c)) for r in rows) for c in cols}
    return [[f"**{t}**" if float(t) == best[c] else t for c in cols for t in [text(r, c)]] for r in rows]


def n(x: int) -> str:
    return f"{x:,}"


# ── evaluation of the track files ───────────────────────────────────────────────────────────────────────────────────
def sequences() -> dict[str, tuple[str, Path]]:
    with SPLIT_MANIFEST.open(newline="") as fh:
        return {r["seq_name"]: (r["role"], ROOT / r["path"]) for r in csv.DictReader(fh)}


def _evaluate(job) -> tuple:
    label, name, seq_dir, mode = job
    lines = (ROOT / "results" / name / "tracks" / f"{label}.txt").read_text().splitlines()
    keep = {}

    def hota(data, run=ev._HOTA_METRIC.eval_sequence):        # keep the values of each IoU threshold for the pooled HOTA
        keep["HOTA"] = run(data)
        return keep["HOTA"]
    drop = ev._drop_neutral
    ev._HOTA_METRIC.eval_sequence = hota
    if isinstance(mode, float):                               # another IoU limit of the occlusion-aware evaluation
        ev._drop_neutral = functools.partial(drop, iou_thr=mode)
    try:
        m = ev.evaluate_sequence(lines, seq_dir / "gt" / "gt.txt", read_seqinfo(seq_dir),
                                 occlusion_aware=mode != "standard", edge_ignore=mode == "border")
    finally:
        ev._drop_neutral = drop
        del ev._HOTA_METRIC.eval_sequence                     # back to the method of the class
    m["err"] = m["IDSW"] + m["ID_reuse"]
    return label, name, mode, m, keep["HOTA"]


@functools.lru_cache(maxsize=None)
def evaluated(mode="paper") -> dict[tuple[str, str], tuple[dict, dict]]:
    """(track label, sequence) -> (metrics, HOTA arrays) of the eleven runs. ``mode``: "paper" (occlusion-aware),
    "standard", "border" (occlusion-aware and border-neutral), or an IoU limit of the occlusion-aware evaluation."""
    jobs = [(label, name, d, mode) for *_, label in RUNS for name, (_, d) in sequences().items()]
    with mp.get_context("spawn").Pool(ARGS.workers) as pool:
        return {(label, name): (m, h) for label, name, _, m, h in pool.imap_unordered(_evaluate, jobs, chunksize=8)}


def role_row(label: str, role: str, mode="paper") -> dict:
    """Sums of the counts and means of the percentages over the sequences of a role."""
    ms = [evaluated(mode)[label, name][0] for name, (r, _) in sequences().items() if r == role]
    return {**{c: sum(m[c] for m in ms) for c in (*COUNTS, "err")},
            **{c: sum(m[c] for m in ms) / len(ms) for c in (*MEANS, "AssPr")}}


def entry_row(key: str, role: str) -> dict:
    m = ENTRIES[key]["metrics"][role]
    return {**{c: m[c] for c in COUNTS}, "err": m["IDSW"] + m["ID_reuse"], **{c: m[f"{c}_mean"] for c in MEANS}}


# ── the tables ──────────────────────────────────────────────────────────────────────────────────────────────────────
def dataset_statistics() -> None:
    per = {r: [] for r in ROLES}
    for role, seq_dir in sequences().values():
        info, gt = read_seqinfo(seq_dir), ev._parse_gt_file(seq_dir / "gt" / "gt.txt")
        w = float(info["im_width"])
        at_border = lambda b: b[0] <= ev.EI_EDGE_PX or b[2] >= w - ev.EI_EDGE_PX              # noqa: E731
        tracks: dict = {}
        for f in sorted(gt):
            for i, *box in gt[f]:
                tracks.setdefault(i, []).append(box)
        per[role].append((info["seq_length"], [len(t) for t in tracks.values()],
                          [b - a - 1 for _, a, b, *_ in ev.gt_gaps(gt, w, float(info["im_height"]))[0]],
                          sum(at_border(t[0]) for t in tracks.values()), sum(at_border(t[-1]) for t in tracks.values())))
    cols = []
    for part in (*per.values(), sum(per.values(), [])):
        frames, lens, gaps = sum(p[0] for p in part), [x for p in part for x in p[1]], [x for p in part for x in p[2]]
        cols.append((len(part), n(frames), f"{frames / FPS / 60:.1f}", len(lens), n(sum(lens)), f"{sum(lens) / frames:.2f}",
                     f"{np.median(lens):.1f}", len(gaps), f"{np.median(gaps):.1f}", *(sum(p[i] for p in part) for i in (3, 4))))
    names = ("Sequences", "Frames", "Duration (min)", "GT tracks", "GT boxes", "GT boxes per frame",
             "Track length (frames)", "Occlusion gaps", "Gap length (frames)", "Starts at image border",
             "Ends at image border")
    show("1", "statistics of the dataset", ("Statistic", "Train", "Val", "Test", "Total"),
         [(name, *(c[i] for c in cols)) for i, name in enumerate(names)])


def rules() -> None:
    print("\n## Table 2: the rules of the two modifications\n\nRun: python scripts/analysis/rule_counts.py")


def cost() -> None:
    print("\n## Table 3: computational cost per frame\n\nRun: python scripts/analysis/time_per_frame.py")


def eleven_runs(number: str, role: str) -> None:
    rows = [role_row(label, role) for *_, label in RUNS]
    cells = bold(rows)
    head = ("Tracker", "ReID", *HEAD)
    if role == "test":
        side = [bold([role_row(label, r) for *_, label in RUNS], ("err",)) for r in ("train", "val")]
        cells = [[*(s[i][0] for s in side), *c] for i, c in enumerate(cells)]
        head = ("Tracker", "ReID", "Identity errors, train", "Identity errors, val", *HEAD)
    show(number, f"the eleven runs, {role}", head,
         [(name, "yes" if reid else "no", *c) for (name, reid, _), c in zip(RUNS, cells)])


def each_test_sequence() -> None:
    pair = lambda label, name: "{:.0f} + {:.0f}".format(*(evaluated()[label, name][0][c] for c in ("IDSW", "ID_reuse")))  # noqa: E731
    rows, frames, tracks = [], 0, 0
    for name, (role, seq_dir) in sorted(sequences().items(), key=lambda s: (s[0][:3], *map(int, s[0][3:].split("_")))):
        if role == "test":
            k = len({r[0] for rs in ev._parse_gt_file(seq_dir / "gt" / "gt.txt").values() for r in rs})
            f = read_seqinfo(seq_dir)["seq_length"]
            rows.append((name, n(f), k, *(pair(label, name) for *_, label in RUNS[-2:])))
            frames, tracks = frames + f, tracks + k
    total = [role_row(label, "test") for *_, label in RUNS[-2:]]
    rows.append(("All", n(frames), tracks, *(f"{t['IDSW']:.0f} + {t['ID_reuse']:.0f}" for t in total)))
    show("C.3", "identity errors (IDSW + ID reuse) on each test sequence",
         ("Sequence", "Frames", "GT tracks", "TrackTrack", "Ours"), rows)


def paired() -> None:
    (*_, base), (*_, ours) = RUNS[-2:]
    rows = []
    for role in ROLES:
        diff = [evaluated()[ours, s][0]["err"] - evaluated()[base, s][0]["err"] for s, (r, _) in sequences().items() if r == role]
        rows.append((role.capitalize(), sum(d < 0 for d in diff), sum(d > 0 for d in diff), sum(d == 0 for d in diff),
                     *(f"{100 * role_row(label, role)['AssPr']:.1f}" for label in (base, ours))))
    show("5", "TrackTrack without and with both modifications, sequence by sequence",
         ("Role", "Fewer identity errors", "More", "Same", "Association precision, without", "With"), rows)


def ablation_main() -> None:
    rows = []
    for role in ROLES:
        part = [entry_row(f"{DETECTOR}|{REID}|{m}", role) for m in MODS]
        rows += [(role.capitalize(), name, *c) for name, c in zip(MODS.values(), bold(part))]
    show("6", "each modification alone on the main input", ("Role", "Run", *HEAD), rows)


def _controlled(inputs, mods, last=None) -> list:
    """Rows with IDSW + ID reuse, FN and FP on each role. The fewest of each input and role are bold."""
    rows = []
    for det, reid, *names in inputs:
        part = {m: [entry_row(f"{det}|{reid}|{m}", role) for role in ROLES] for m in mods}
        for m, by_role in part.items():
            e = ENTRIES[f"{det}|{reid}|{m}"]
            cells = []
            for i, r in enumerate(by_role):
                for c in ("err", "FN", "FP"):
                    t = f"{r['IDSW']:.0f} + {r['ID_reuse']:.0f}" if c == "err" else str(int(r[c]))
                    cells.append(f"**{t}**" if r[c] == min(p[i][c] for p in part.values()) else t)
            rows.append((*names, MODS[m], *cells, last(m, e)))
    return rows


CONTROLLED_HEAD = [f"{c}, {r}" for r in ROLES for c in ("IDSW + ID reuse", "FN", "FP")]


def ablation_controlled() -> None:
    kind = lambda m, e: ("" if m in ("unlocked", "edge-uncert-unlocked") else                                          # noqa: E731
                         "knock-out" if e["study"].startswith("ko") else f"trial {e['selected_trial']} of {e['n_trials']}")
    rows = _controlled(((DETECTOR, "oracle", "RF-DETR", "oracle"), ("GT", REID, "GT", "real"), ("GT", "oracle", "GT", "oracle")),
                       MODS, kind)
    show("7", "each modification alone on the three controlled inputs",
         ("Boxes", "ReID", "Run", *CONTROLLED_HEAD, "Row"), rows)


def simulated_errors() -> None:
    on = lambda m, e: "--" if m == "unlocked" else ", ".join(k for k in ("uncert", "edge") if e["params"][f"{k}_enable"])  # noqa: E731
    rows = _controlled([(f"GTerr{k:03d}", "oracle", f"GT, level {k / 100:g}") for k in (25, 50, 100, 200)],
                       ("unlocked", "edge-uncert-unlocked"), on)
    show("B.1", "GT boxes with simulated detector errors, oracle ReID", ("Boxes", "Run", *CONTROLLED_HEAD, "On"), rows)


def fvessel() -> None:
    d = json.loads((ROOT / "results" / "fvessel" / "metrics.json").read_text())
    rows = []
    for *_, label in RUNS:
        t = d["runs"][label]["total"]
        rows.append({**{c: t[c] for c in COUNTS}, "err": t["IDSW"] + t["ID_reuse"], **{c: t[f"{c}_mean"] for c in MEANS}})
    show("8", f"the eleven runs on the {d['videos']} videos of FVessel", ("Tracker", "ReID", *HEAD),
         [(name, "yes" if reid else "no", *c) for (name, reid, _), c in zip(RUNS, bold(rows))])
    print(f"\n{d['gt_ids']} vessels, {n(d['gt_boxes'])} GT boxes; the detector finds "
          f"{100 * d['gt_boxes_detected_iou50'] / d['gt_boxes']:.1f} % of them.")


def detector_data() -> dict:
    return json.loads((ROOT / "docs" / "detector_training_data.json").read_text())


def detector_images() -> None:
    d = detector_data()
    own, other = d["earlier_version_of_this_dataset"]["train"], sum(x["images"] for x in d["datasets"])
    assert own + other == d["images"]["train"]
    show("A.1", "training images of the detector", ("Dataset", "Images", "Reference", "License (as stated)"),
         [(x["name"], n(x["images"]), x["reference"] or "--", x["license"]) for x in d["datasets"]]
         + [("Sum of the other datasets", n(other), "", ""), ("Earlier version of this dataset", n(own), "", ""),
            ("All training images", n(own + other), "", "")])


def detector_roles() -> None:
    held = detector_data()["sequences"]
    rows = []
    for role in ROLES:
        seqs = {name: read_seqinfo(d)["seq_length"] for name, (r, d) in sequences().items() if r == role}
        used = [[seqs[s] for s in held[k] if s in seqs] for k in ("train", "val")]
        rows.append([len(seqs), sum(seqs.values()), len(used[0]), sum(used[0]), len(used[1]), sum(used[1]),
                     len(seqs) - len(used[0]) - len(used[1])])
    rows.append([sum(c) for c in zip(*rows)])
    show("A.2", "sequences and frames of each role in the data of the detector",
         ("Role", "Seq.", "Frames", "Detector training, seq.", "Frames", "Detector validation, seq.", "Frames",
          "Not in the detector data, seq."), [(r, *map(n, row)) for r, row in zip(("Train", "Val", "Test", "All"), rows)])


# ── parameters: (symbol, key, meaning) of the text of the paper; the values come from the entries file ──────────────
U = "uncertainty in [0, 1]"
P_BASE = [
    ("τ_d", "det_thr", "Score above which a box is a high-confidence box (score)."),
    ("--", "w_iou", "Weight of the overlap distance in the cost."),
    ("--", "w_cos", "Weight of the appearance distance in the cost."),
    ("--", "w_conf", "Weight of the score-trend distance in the cost."),
    ("--", "w_angle", "Weight of the direction-of-motion distance in the cost."),
    ("τ_p", "penalty_p", "Cost added for a low-confidence box (cost units)."),
    ("τ_g", "iou_gate", "A pair whose IoU with the predicted box is at or below this has cost 1 (IoU)."),
    ("τ_m", "match_thr", "Match limit of the first round (cost units)."),
    ("--", "reduce_step", "Decrease of the match limit after each round (cost units)."),
    ("α", "feat_alpha", "Base rate of the appearance memory."),
    ("n_min", "min_len", "Number of boxes after which a New track becomes Tracked (boxes)."),
    ("n_lost", "max_time_lost", "Frames for which a Lost track is kept before it ends (frames)."),
    ("--", "tai_thr", "Overlap limit of the track start (IoU)."),
    ("--", "init_thr", "Score above which a box can start a track; below τ_d in both runs, so it excludes no box (score)."),
    ("--", "delta_t", "Look-back of the direction of motion (frames)."),
    ("--", "kf_std_pos", "Noise factor of the Kalman filter for position and size (share of the box size)."),
    ("--", "kf_std_vel", "Noise factor of the Kalman filter for the speeds (share of the box size per frame)."),
]
P_UNCERT = [
    ("λ_u", "unc_w_u", "Weight of the uncertainty in the cost."),
    ("--", "unc_wu_le", "Margin of the uncertainty veto (predicted widths)."),
    ("κ", "unc_kR", "Gain of the uncertainty in the Kalman update."),
    ("θ_mem", "unc_u_g", f"Uncertainty above which the appearance memory stays unchanged ({U})."),
    ("θ_lost", "unc_u_react", f"Uncertainty above which a Lost track cannot take the box ({U})."),
    ("θ_start", "unc_u_birth", f"Uncertainty above which a box inside a track starts no track ({U})."),
    ("θ_nar", "unc_u_a", f"Uncertainty above which a narrow box is refused ({U})."),
    ("q_nar", "unc_a_q", "A box is narrow when its width is below this share of the predicted width (share)."),
    ("n_nar", "unc_a_hold", "Frames after which a held track takes the narrow box, first case of the hold (frames)."),
    ("--", "unc_a_keep", "Narrow-box hold, second case: least IoU of another box with the predicted box (IoU)."),
    ("--", "unc_a_vy0", "Narrow-box hold, second case: sets the vertical speed of the track to zero (switch)."),
    ("--", "unc_sr_u", f"Uncertainty below which a shape reset is allowed ({U})."),
    ("--", "unc_sr_x", "Shape reset: least horizontal overlap of the box and the predicted box (share of their joint extent)."),
    ("--", "unc_sr_h", "Shape reset: ratio of the smaller to the larger height below which the heights differ (ratio)."),
    ("--", "unc_sr_reid_m2", "Shape reset: margin of its guard on the similarity of the second appearance model (cosine similarity)."),
    ("θ_rel", "unc_nb_u", f"Uncertainty below which the penalty relief is allowed ({U})."),
]
P_UNCERT_2 = [
    ("--", "unc_fm_fit", "Least IoU of the merged box with the predicted box (IoU)."),
    ("--", "unc_fm_margin", "Least IoU gain of the merged box over each of its parts (IoU)."),
    ("--", "unc_dir_dc", "Least center offset against the motion for the direction block (predicted widths)."),
    ("--", "unc_fm_low", "Fragment merge: the second part box may be a low-confidence box (switch)."),
    ("--", "unc_dir_le", "Direction block: limit on the front-edge error of a high box behind the track minus that of another high box, which overlaps this prediction and no other track (predicted widths)."),
    ("--", "unc_y2_dn", "Least drop of the bottom edge below the prediction, Tracked track (predicted heights)."),
    ("--", "unc_y2_dn_lost", "Least drop of the bottom edge below the prediction, Lost track (predicted heights)."),
    ("k_v", "unc_hid_kv", "Growth of the hidden corridor per frame (box widths per frame)."),
    ("c_hid", "unc_hid_cover", "Share of the predicted box that a box of another track must cover to mark the track hidden (area share)."),
    ("ℓ_hid", "unc_hid_life", "Factor on the maximum lost time of a hidden track."),
    ("--", "unc_chk_iou", "Least IoU of two matched boxes for the overlap re-check (IoU)."),
    ("--", "unc_chk_n", "Frames in a row after which two tracks exchange their boxes (frames)."),
    ("--", "unc_chk_m", "Overlap re-check: least appearance margin of an exchange, first appearance model (cosine similarity)."),
    ("--", "unc_chk_live", "Overlap re-check: tolerance on the same margin with the present appearance memories (cosine similarity)."),
    ("--", "unc_chk_m2", "Overlap re-check: least mean margin of both appearance models (cosine similarity)."),
    ("--", "unc_dup_n", "Frames, within the window, in which a nested pair of tracks counts as a duplicate (frames)."),
    ("--", "unc_dup_win", "Length of the window of the duplicate end (frames)."),
    ("--", "unc_dup_in", "Duplicate end: least share of the smaller box inside the larger box (area share)."),
    ("--", "unc_dup_side", "Duplicate end: largest difference of the side edges and of the bottom edges (share of the larger box)."),
    ("--", "unc_dup_hr", "Duplicate end: largest height of the smaller box (share of the height of the larger box)."),
    ("--", "unc_dup_edge", "Duplicate end: least distance of both boxes from the left and right image border (share of the image width)."),
    ("n_out", "unc_b_max", "Frames for which a Lost track writes its predicted box (frames)."),
]
P_EDGE = [
    ("v_min", "edge_to_vmin", "Least exit speed of an exiting track (pixels per frame)."),
    ("ρ_max", "edge_to_rup", "Height-ratio limit of the guard (ratio to the 90th-percentile box height)."),
    ("φ_late", "edge_to_von", "Visible share at or below which the bottom-edge test acts (full widths)."),
    ("δ_dn", "edge_to_ydn", "Limit of the bottom-edge jump downward (median box heights)."),
    ("δ_up", "edge_to_yup", "Limit of the bottom-edge jump upward (median box heights)."),
    ("--", "edge_ij_fr", "Limit of the inner-edge test (full widths)."),
    ("--", "edge_to_gmem_n", "Number of recent boxes that the exit memory searches (boxes)."),
    ("φ_end", "END_VIS", "Visible share at or below which the end rule ends a track (full widths); fixed, not searched."),
    ("--", "edge_fh_vmax", "Visible share of the exiting track at or below which a front hold can start (full widths)."),
    ("--", "edge_fh_cov", "Share of the predicted box of the nearer track that the box must cover (area share)."),
    ("--", "edge_fh_nmax", "Maximum length of one front hold (frames)."),
    ("--", "edge_rh_nmax", "Maximum length of one reverse hold (frames)."),
]
# The parameters of Table D.1 of the paper; the others are only in Tables S.1 to S.4.
MAIN = {
    "TrackTrack": ("det_thr", "w_iou", "w_cos", "w_conf", "w_angle", "penalty_p", "iou_gate", "match_thr", "reduce_step",
                   "feat_alpha", "min_len", "max_time_lost", "tai_thr"),
    "uncert": ("unc_w_u", "unc_kR", "unc_u_g", "unc_a_q", "unc_u_a", "unc_a_hold", "unc_nb_u", "unc_hid_cover", "unc_hid_kv",
               "unc_hid_life", "unc_u_react", "unc_u_birth", "unc_b_max"),
    "edge": ("edge_to_vmin", "edge_to_rup", "edge_to_von", "edge_to_ydn", "edge_to_yup", "END_VIS"),
}
CONSTANTS = [
    (dul, "ALIVE", "uncert, estimator: a track of the history is a candidate while fewer frames than this have passed since its last output row."),
    (dul, "VEL_WIN", "uncert, estimator: frames used for the speed of a track of the history."),
    (dul, "SIZE_WIN", "uncert, estimator: frames used for the size and score features."),
    (dul, "KEEP", "uncert, estimator: output rows kept for each track of the history."),
    (dul, "MATCH_IOU", "uncert, estimator: least IoU at which an output row is assigned to a box of its frame."),
    (dul, "GALLERY_ALPHA", "uncert, estimator: rate of the appearance that the history keeps for each track."),
    (dul, "BIRTH_INSIDE", "Start block: least share of the box that lies inside the box of a track."),
    (dul, "SR_BOTTOM", "Shape reset: largest difference of the bottom edges (share of the smaller height)."),
    (dul, "HID_ROWS", "Hidden corridor: least vertical overlap of the box and the predicted box (share of the smaller height)."),
    (dul, "HID_BASE", "Hidden corridor: half-width at the loss (share of the width of the last box)."),
    (dul, "FM_ROWS", "Fragment merge: least vertical overlap of the two part boxes (share of the smaller height)."),
    (dul, "FM_GAP", "Fragment merge: largest horizontal gap of the two part boxes (share of the width of the union box)."),
    (dul, "DIR_VMIN", "Direction block and uncertainty veto: least horizontal speed of a moving track (pixels per frame)."),
    (erl, "CUT_PX", "edge: distance from the left or right image border within which a box touches it (pixels)."),
    (erl, "NLONG", "edge: boxes in the record of a track."),
    (erl, "NREF", "edge: recent boxes for the inner-edge line, the median height, the second reference of the inner-edge test and each run of the exit memory."),
    (erl, "NWU", "edge: boxes that touch no border, kept for the full width."),
    (erl, "MIN_REC", "edge: boxes that a record needs before a rule reads it."),
    (erl, "END_VIS", "edge: visible share φ_end of the end rule (full widths)."),
]


def value(v) -> str:
    return ("on" if v else "off") if isinstance(v, bool) else str(v) if isinstance(v, int) else f"{v:.4f}"


def _values() -> tuple[dict, dict]:
    """The parameters of the runs of Table 4 with and without the modifications."""
    ours, base = (ENTRIES[f"{DETECTOR}|{REID}|{m}"]["params"] for m in ("edge-uncert-unlocked", "unlocked"))
    return {**ours, "END_VIS": erl.END_VIS}, base


def main_parameters() -> None:
    ours, base = _values()
    text = {k: (s, m) for s, k, m in (*P_BASE, *P_UNCERT, *P_UNCERT_2, *P_EDGE)}
    show("D.1", "main parameters and their values in the runs of Table 4", ("Part", "Symbol", "Code key", "Meaning", "Ours", "Base"),
         [(part, text[k][0], f"`{k}`", text[k][1], value(ours[k]), value(base[k]) if k in base else "--")
          for part, keys in MAIN.items() for k in keys])


def parameters(number: str, title: str, rows) -> None:
    ours, base = _values()
    both = rows is P_BASE
    show(number, f"parameters, {title}", ("Symbol", "Code key", "Meaning", *(("Ours", "Base") if both else ("Value",))),
         [(s, f"`{k}`", m, value(ours[k]), *((value(base[k]),) if both else ())) for s, k, m in rows])


def constants() -> None:
    show("S.5", "fixed constants of the two modifications", ("Code name", "Meaning", "Value"),
         [(f"`{k}`", m, value(getattr(lib, k))) for lib, k, m in CONSTANTS])


# ── numbers of the text ─────────────────────────────────────────────────────────────────────────────────────────────
def sign_test(ours: dict, other: dict) -> str:
    lo, hi = sum(ours[s] < other[s] for s in other), sum(ours[s] > other[s] for s in other)
    p = min(1.0, 2 * sum(math.comb(lo + hi, i) for i in range(min(lo, hi) + 1)) / 2 ** (lo + hi))
    return f"fewer in {lo}, more in {hi}, equal in {len(other) - lo - hi} (two-sided sign test, p = {p:.3g})"


def in_text() -> None:
    (*_, base), (*_, ours) = RUNS[-2:]
    pairs = [(label, role) for *_, label in RUNS for role in ROLES]
    paper = {k: role_row(*k) for k in pairs}
    print("\n## Numbers of the text\n\nEvaluation protocol: each of the eleven runs on each role, against the evaluation of the paper")
    for name, mode in (("standard evaluation", "standard"), ("IoU limit 0.1", 0.1), ("IoU limit 0.5", 0.5)):
        other = {k: role_row(*k, mode) for k in pairs}
        same = all(other[k][c] == paper[k][c] for k in pairs for c in ("IDSW", "ID_reuse", "FN"))
        fp = [int(other[k]["FP"] - paper[k]["FP"]) for k in pairs]
        hota = [100 * (other[k]["HOTA"] - paper[k]["HOTA"]) for k in pairs]
        print(f"- {name}: IDSW, ID reuse and FN {'equal' if same else 'DIFFERENT'}; FP {min(fp):+d} to {max(fp):+d}; "
              f"HOTA {min(hota):+.2f} to {max(hota):+.2f}")
    other = {k: role_row(*k, "border") for k in pairs}
    fp = [100 * (1 - other[k]["FP"] / paper[k]["FP"]) for k in pairs]
    hota = [100 * (other[k]["HOTA"] - paper[k]["HOTA"]) for k in pairs]
    same = all(other[k][c] == paper[k][c] for k in pairs for c in ("IDSW", "ID_reuse", "FN"))
    print(f"- boxes at the image border outside the GT tracks ignored: IDSW, ID reuse and FN {'equal' if same else 'DIFFERENT'}; "
          f"FP {min(fp):.1f} % to {max(fp):.1f} % lower; HOTA {min(hota):.2f} to {max(hota):.2f} higher")

    print("\nTrackTrack with both modifications against TrackTrack, identity errors per sequence")
    for role in ("val", "test"):
        err = [{s: evaluated()[label, s][0]["err"] for s, (r, _) in sequences().items() if r == role} for label in (ours, base)]
        print(f"- {role}: {sign_test(*err)}")
    d = json.loads((ROOT / "results" / "fvessel" / "metrics.json").read_text())["runs"]
    print(f"- FVessel: {sign_test(*({v: m['IDSW'] + m['ID_reuse'] for v, m in d[x]['per_video'].items()} for x in (ours, base)))}")

    print("\nAssociation precision (AssPr), without and with both modifications")
    for role in ROLES:
        print(f"- {role}: {100 * paper[base, role]['AssPr']:.1f} and {100 * paper[ours, role]['AssPr']:.1f}")
    print("\nID reuse in the identity errors of the nine BoxMOT trackers")
    for role in ROLES:
        rows = [paper[label, role] for *_, label in RUNS[:9]]
        print(f"- {role}: {sum(r['ID_reuse'] for r in rows):.0f} of {sum(r['err'] for r in rows):.0f}")
    print("\nPooled over the 23 test sequences")
    for name, label in (("without", base), ("with", ours)):
        res = {s: evaluated()[label, s] for s, (r, _) in sequences().items() if r == "test"}
        t = {k: sum(m[k] for m, _ in res.values()) for k in ("CLR_TP", "CLR_FN", "CLR_FP", "IDSW", "IDTP", "IDFN", "IDFP")}
        mota = (t["CLR_TP"] - t["CLR_FP"] - t["IDSW"]) / (t["CLR_TP"] + t["CLR_FN"])
        idf1 = t["IDTP"] / (t["IDTP"] + 0.5 * t["IDFN"] + 0.5 * t["IDFP"])
        hota = ev._HOTA_METRIC.combine_sequences({s: h for s, (_, h) in res.items()})["HOTA"].mean()
        print(f"- {name} the modifications: MOTA {100 * mota:.2f}, IDF1 {100 * idf1:.2f}, HOTA {100 * hota:.2f}")
    print("\nIdentity errors over all eight inputs, without and with both modifications (not in the paper)")
    for role in ROLES:
        s = [sum(entry_row(k, role)["err"] for k in ENTRIES if k.endswith(f"|{m}")) for m in ("unlocked", "edge-uncert-unlocked")]
        print(f"- {role}: {s[0]} and {s[1]}")


TABLES = {
    "1": dataset_statistics, "2": rules, "3": cost, "4": lambda: eleven_runs("4", "test"), "5": paired, "6": ablation_main,
    "7": ablation_controlled, "8": fvessel, "A.1": detector_images, "A.2": detector_roles, "B.1": simulated_errors,
    "C.1": lambda: eleven_runs("C.1", "train"), "C.2": lambda: eleven_runs("C.2", "val"), "C.3": each_test_sequence,
    "D.1": main_parameters, "text": in_text,
    "S.1": lambda: parameters("S.1", "TrackTrack", P_BASE),
    "S.2": lambda: parameters("S.2", "`uncert`, rules that read the uncertainty", P_UNCERT),
    "S.3": lambda: parameters("S.3", "`uncert`, rules that do not read the uncertainty", P_UNCERT_2),
    "S.4": lambda: parameters("S.4", "`edge`", P_EDGE), "S.5": constants,
}

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--table", nargs="+", choices=list(TABLES), default=list(TABLES), metavar="NUMBER",
                    help="table numbers of the paper, S.1 to S.5 (docs/trackers.md), or text (default: all)")
    ap.add_argument("--workers", type=int, default=4, help="processes of the evaluation (default 4)")
    ARGS = ap.parse_args()
    need = [t for t in ARGS.table if t in ("1", "4", "5", "A.2", "C.1", "C.2", "C.3", "text")]
    if need and not (ROOT / "MOTdataset").is_dir():
        ap.error(f"{', '.join(need)}: MOTdataset/ is missing (docs/data.md). Without it: --table "
                 + " ".join(t for t in TABLES if t not in need))
    for t in ARGS.table:
        TABLES[t]()
