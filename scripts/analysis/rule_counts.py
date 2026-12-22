"""
rule_counts.py
--------------
Table 2 of the paper: how often each rule of ``uncert`` and ``edge`` acts on the 47 train sequences in the selected
configuration (TrackTrack + uncert + edge on RF-DETR boxes with real ReID), and in how many of these sequences.

The script runs the tracker with a recorder (``tracktrack_lib.StageRecorder``), checks that each output equals the
committed track file, and counts the recorded acts. An act is one use of a rule; it need not change a match. A blocked
pair counts only when it passes the IoU gate, because the gate rejects every other pair in any case.

    python scripts/analysis/rule_counts.py [--workers 4]
    python scripts/analysis/rule_counts.py --without [--workers 4]

``--without`` prints the numbers of the appendix on single parts of ``uncert``: the identity errors on train, val and
test of the selected configuration without the uncertainty veto, without the overlap re-check, and without the second
appearance model, and the number of sequences whose tracks change.

It needs ``MOTdataset/`` and the embedding caches of both ReID models (``reid/precompute_detection_embeddings.py``).
"""
from __future__ import annotations

import argparse
import collections
import csv
import multiprocessing as mp
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "scripts" / "tuning"))

import tune_unlocked as tu                                    # noqa: E402
from dataset_splits import SPLIT_MANIFEST                     # noqa: E402
from evaluate import evaluate_sequence                        # noqa: E402
from seq_io import read_seqinfo                               # noqa: E402
from tracker_params import tracktrack_unlocked_params_for     # noqa: E402
from tracktrack_lib import StageRecorder, run_tracktrack      # noqa: E402

WITHOUT = {  # part that is switched off -> the parameters that switch it off
    "nothing (the selected configuration)": {},
    "the uncertainty veto": {"unc_wu_le": float("inf")},
    "the overlap re-check": {"unc_chk_enable": False},
    "the second appearance model": {"unc_sr_reid_m2": float("inf"), "unc_chk_m2": float("inf")},
}
DETECTOR, REAL, MODS = "RFDETRLargeVesselMega", tu.REAL_REID, "edge-uncert-unlocked"
# (modification, rule, what one act is); a rule that acts on every box or row has no count
ROWS = [
    ("uncert", "Uncertainty cost", "every pair"),
    ("uncert", "Uncertainty veto", "frame with a veto"),
    ("uncert", "Uncertain Kalman update", "every matched box"),
    ("uncert", "Appearance freeze", "every matched box"),
    ("uncert", "Lost-track block", "blocked pair"),
    ("uncert", "Start block", "refused start"),
    ("uncert", "Narrow-box hold", "held track-frame"),
    ("uncert", "Shape reset", "reset"),
    ("uncert", "Penalty relief", "relieved pair"),
    ("uncert", "Fragment merge", "merge"),
    ("uncert", "Direction block", "blocked pair"),
    ("uncert", "Bottom-edge block", "blocked pair"),
    ("uncert", "Hidden corridor", "opened pair"),
    ("uncert", "Overlap re-check", "exchange"),
    ("uncert", "Duplicate end", "ended track"),
    ("uncert", "Lost-track output", "every Lost-track row"),
    ("edge", "Take-over guard", "blocked pair"),
    ("edge", "Inner-edge test", "blocked pair"),
    ("edge", "Exit memory", "blocked pair"),
    ("edge", "End rule", "ended track"),
    ("edge", "Front hold", "start"),
    ("edge", "Reverse hold", "start"),
]


def acts(fr: dict, p: dict) -> collections.Counter:
    """The acts of each rule in one recorded frame. Each value is a copy that the recorder took from the tracker."""
    c: collections.Counter = collections.Counter()
    s1 = fr.get("s1")
    gate = s1["w"]["iou_gate"] if s1 else None

    def pairs(mask) -> np.ndarray:
        """The pairs of a block mask that the IoU gate lets through."""
        if mask is None:
            return np.zeros((0, 2), dtype=int)
        m = np.asarray(mask).astype(bool)
        return np.argwhere(m & (np.asarray(s1["iou"]) > gate) if s1 else m)

    c["Lost-track block"] = len(pairs(fr.get("blk_react")))
    c["Direction block"] = len(pairs(fr.get("blk_dir")))
    c["Bottom-edge block"] = len(pairs(fr.get("blk_y2")))
    if fr.get("relief") is not None:
        c["Penalty relief"] = int(np.count_nonzero(fr["relief"]))
    c["Fragment merge"] = len(fr.get("why_fm", []))

    edge = fr.get("s1_edge")
    mods = fr.get("mods", {})
    if mods.get("open") is not None and s1:
        # The corridor acts on a pair that the IoU gate rejects: it sets the IoU of the pair to the gate + 1e-6.
        for i, j in np.argwhere(np.asarray(mods["open"])):
            opened = abs(float(s1["iou"][i][j]) - float(gate) - 1e-6) < 1e-9
            stopped = (mods.get("block") is not None and mods["block"][i][j]) or (edge and edge["blocked"][i][j])
            c["Hidden corridor"] += bool(opened and not stopped)
    if edge:
        for i, j, ratio, drop, v, _visible, late in edge["pairs"]:
            if edge["blocked"][i][j]:
                # The inner-edge test writes growth 0 and drop 0; the exit memory acts below the speed limit only.
                c["Inner-edge test" if ratio == 0.0 and drop == 0.0 and not late else
                  "Exit memory" if v < p["edge_to_vmin"] else "Take-over guard"] += 1
    veto = fr.get("veto", {})
    c["Uncertainty veto"] = int(bool(veto.get("used")) and any(w[3] > p["unc_wu_le"] for w in veto.get("why", [])))

    for *_, kind, _w_box, _w_pred, _run in fr.get("apply", []):
        c["Shape reset"] += kind == "shape_reset"
        c["Narrow-box hold"] += kind in ("coast", "coast_kept")
    c["Overlap re-check"] = sum(bool(w[-1]) for w in fr.get("why_chk", []))
    c["Duplicate end"] = len(fr.get("why_dup", []))
    c["End rule"] = sum(kind == "edge_end" for _, kind, _ in fr.get("unmatched", []))
    if fr.get("birth"):
        c["Start block"] = len(fr["birth"]["blocked"])
    if fr.get("edge_post"):
        c["Front hold"] = sum(e[1] == "start" for e in fr["edge_post"]["fh_log"])
        c["Reverse hold"] = sum(e[1] == "start" for e in fr["edge_post"]["rh_log"])
    return c


def track(name: str, seq_dir: Path, params: dict, recorder=None) -> list[str]:
    cache = ROOT / "results" / "reid_embedding_cache"
    emb, emb2 = (tu._npz(cache / f"{r}__{DETECTOR}" / f"{name}.npz") for r in (REAL, tu.SECOND_REID))
    return run_tracktrack(ROOT / "results" / name / "det" / f"det_{DETECTOR}.txt", params, read_seqinfo(seq_dir),
                          seq_name=name, precomputed_embeddings=emb, second_embeddings=emb2, recorder=recorder)


def committed(name: str) -> Path:
    return ROOT / "results" / name / "tracks" / f"tracktrack__{DETECTOR}__{REAL}__{MODS}.txt"


def count(job) -> tuple[str, collections.Counter]:
    name, _, seq_dir = job
    params = tracktrack_unlocked_params_for(DETECTOR, REAL, MODS)
    rec = StageRecorder()
    if tu.track_text(track(name, seq_dir, params, rec)) != committed(name).read_text():
        raise RuntimeError(f"{name}: the recorded run differs from {committed(name).relative_to(ROOT)}")
    return name, sum((acts(fr, params) for fr in rec.frames.values()), collections.Counter())


def without(job) -> tuple[str, str, float, bool]:
    (_, role, seq_dir), part = job
    name = seq_dir.name
    lines = track(name, seq_dir, {**tracktrack_unlocked_params_for(DETECTOR, REAL, MODS), **WITHOUT[part]})
    m = evaluate_sequence(lines, seq_dir / "gt" / "gt.txt", read_seqinfo(seq_dir), occlusion_aware=True)
    return part, role, m["IDSW"] + m["ID_reuse"], tu.track_text(lines) != committed(name).read_text()


def without_table(jobs, workers: int) -> None:
    err, changed = collections.Counter(), collections.Counter()
    with mp.get_context("spawn").Pool(workers) as pool:
        for part, role, e, differs in pool.imap_unordered(without, [(j, part) for part in WITHOUT for j in jobs]):
            err[part, role] += e
            changed[part] += differs
    print("| Without | Identity errors, train | val | test | Sequences with other tracks |\n|---|---:|---:|---:|---:|")
    for part in WITHOUT:
        print(f"| {part} | " + " | ".join(f"{err[part, r]:.0f}" for r in ("train", "val", "test")) + f" | {changed[part]} |")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--without", action="store_true", help="identity errors without single parts of uncert")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    with SPLIT_MANIFEST.open(newline="") as fh:
        jobs = [(r["seq_name"], r["role"], ROOT / r["path"]) for r in csv.DictReader(fh)]
    if a.without:
        return without_table(jobs, a.workers)
    jobs = [j for j in jobs if j[1] == "train"]
    total, seqs = collections.Counter(), collections.Counter()
    with mp.get_context("spawn").Pool(a.workers) as pool:
        for _, c in pool.imap_unordered(count, jobs):
            total.update(c)
            seqs.update({k: 1 for k, v in c.items() if v})
    print(f"{len(jobs)} train sequences\n\n| Rule | One act is | Acts | Sequences |\n|---|---|---:|---:|")
    for mod, rule, unit in ROWS:
        cells = "-- | --" if unit.startswith("every") else f"{total[rule]} | {seqs[rule]}"
        print(f"| {rule} (`{mod}`) | {unit} | {cells} |")


if __name__ == "__main__":
    main()
