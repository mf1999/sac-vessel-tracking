"""Run and evaluate the eleven committed tracker configurations on FVessel (inference only).

FVessel V1.0 (Guo et al., IEEE T-ITS 2023, doi:10.1109/TITS.2023.3285415) is a public dataset of the Yangtze at Wuhan.
Nothing is tuned, fitted or selected on it: each tracker runs with the parameters that ``tracker_params.py`` gives
for the main input (RFDETRLargeVesselMega boxes, clipreid_sibenikreid418 embeddings) of Saint Anthony's Channel MOT.

Commands
    run    the nine BoxMOT trackers and the two TrackTrack entries -> <out>/<seq>/tracks/<stem>.txt
           Reads <data>/<seq>/seqinfo.ini, <out>/<seq>/det/ and the embedding cache. CPU only. The tracker runs on
           every frame; the file holds the rows of the labelled seconds only (``--all-frames``: every row, 223 MB in all).
    eval   evaluate the eleven track sets -> <out>/metrics.json, and print the table
    check  run one sequence of Saint Anthony's Channel MOT through the same code path and compare each track file
           byte by byte with the committed one (needs MOTdataset/ and results/reid_embedding_cache/)

Evaluation protocol (fixed before the first evaluation): the tracker runs on every frame (1920 x 1080). The FVessel
labels are at one per second, so only the frame of each labelled second is evaluated (gt/frame_of_second.txt of
``data_prep/convert_fvessel.py``; 25(s+1) at 25 fps), renumbered 1, 2, ... ``evaluate.evaluate_sequence`` with
``occlusion_aware=True`` (no FVessel track has a gap, so the standard evaluation gives the same numbers).
IDSW, ID reuse, FN and FP are sums over the videos, HOTA, MOTA and IDF1 means.

    python scripts/tracking/run_fvessel.py check --seqs ovl1_0005 --workers 2
    python scripts/tracking/run_fvessel.py run --workers 4
    python scripts/tracking/run_fvessel.py eval --workers 4
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from multiprocessing import get_context
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")                 # one thread for each worker process

ROOT = Path(__file__).resolve().parent.parent.parent
for _sub in ("scripts", "scripts/tuning", "scripts/tracking"):
    sys.path.insert(0, str(ROOT / _sub))

DETECTOR = "RFDETRLargeVesselMega"
REAL, SECOND = "clipreid_sibenikreid418", "shipreid2400_sibenikreid418"
# (tracker, it uses appearance)
BOXMOT = (("bytetrack", False), ("ocsort", False), ("sfsort", False), ("botsort", True), ("deepocsort", True),
          ("hybridsort", True), ("strongsort", True), ("boosttrack", True), ("occluboost", True))
TT_MODS = ("unlocked", "edge-uncert-unlocked")
STEMS = {f"{n}__{DETECTOR}" + (f"__{REAL}" if u else ""): (n, u) for n, u in BOXMOT} | \
        {f"tracktrack__{DETECTOR}__{REAL}__{m}": ("tracktrack", m) for m in TT_MODS}
COUNTS, MEANS = ("IDSW", "ID_reuse", "FN", "FP"), ("HOTA", "MOTA", "IDF1")


def track_text(stem: str, seq: str, data: Path, dets: Path, cache: Path) -> str:
    """The track file of one configuration on one sequence: the code path of the committed track files."""
    import boxmot_lib
    import tracker_params
    from seq_io import load_detections, read_seqinfo
    name, arg = STEMS[stem]
    info = read_seqinfo(data / seq)
    det = dets / seq / "det" / f"det_{DETECTOR}.txt"
    boxmot_lib.EMB_ROOT = cache
    if name == "tracktrack":
        import tune_unlocked as tu
        from tracktrack_lib import run_tracktrack
        params = tracker_params.tracktrack_unlocked_params_for(DETECTOR, REAL, mods=arg)
        emb, emb2 = (tu._npz(cache / f"{r}__{DETECTOR}" / f"{seq}.npz") for r in (REAL, SECOND))
        return tu.track_text(run_tracktrack(det, params, info, seq_name=seq,
                                            precomputed_embeddings=emb, second_embeddings=emb2))
    params = getattr(tracker_params, f"{name}_params_for")(detector=DETECTOR, **({"reid": REAL} if arg else {}))
    s = boxmot_lib.Seq(seq, det, None, info, dets=load_detections(det),
                       embs=boxmot_lib.load_embeddings(REAL, DETECTOR, seq) if arg else None)
    return "\n".join(boxmot_lib.run_sequence(name, params, s))


def labelled_rows(text: str, seq: str, data: Path) -> str:
    """The rows of the labelled seconds (the rows that ``eval`` reads), with their video frame numbers."""
    from seq_io import read_seqinfo
    keep = seconds(seq, data, read_seqinfo(data / seq)["seq_length"])
    return "".join(ln for ln in text.splitlines(keepends=True) if int(ln.split(",", 1)[0]) in keep)


def _run(job) -> str:
    stem, seq, data, dets, cache, out, all_frames = job
    t0 = time.perf_counter()
    text = track_text(stem, seq, data, dets, cache)
    if out is None:                                # check
        ref = ROOT / "results" / seq / "tracks" / f"{stem}.txt"
        return f"{'identical' if ref.read_bytes() == text.encode() else 'DIFFERENT'}  {seq}  {stem}"
    if not all_frames:
        text = labelled_rows(text, seq, data)
    dst = out / seq / "tracks" / f"{stem}.txt"
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(text)
    return f"{seq}  {stem}  {text.count(chr(10)) + bool(text)} rows  {time.perf_counter() - t0:.0f} s"


def seconds(seq: str, data: Path, seq_length: int) -> dict[int, int]:
    """Video frame -> 1-based labelled second."""
    f = data / seq / "gt" / "frame_of_second.txt"
    frames = [int(x) for x in f.read_text().split()] if f.exists() else range(25, seq_length + 1, 25)
    return {f: i for i, f in enumerate(frames, 1)}


def _eval(job) -> tuple[str, str, dict]:
    from evaluate import evaluate_sequence
    from seq_io import read_seqinfo
    stem, seq, data, out = job
    info = read_seqinfo(data / seq)
    second = seconds(seq, data, info["seq_length"])
    rows = (ln.split(",") for ln in (out / seq / "tracks" / f"{stem}.txt").read_text().splitlines() if ln)
    lines = [",".join([str(second[int(p[0])]), *p[1:]]) for p in rows if int(p[0]) in second]
    m = evaluate_sequence(lines, data / seq / "gt" / "gt_1hz.txt",
                          dict(info, seq_length=len(second), frame_start=1, frame_rate=1), occlusion_aware=True)
    return stem, seq, {k: int(m[k]) for k in COUNTS} | {k: float(m[k]) for k in MEANS}


def det_hits(seq: str, a) -> int:
    """GT boxes of the labelled seconds that some detection covers with IoU >= 0.5."""
    import numpy as np
    from seq_io import load_detections, read_seqinfo
    dets = load_detections(a.out / seq / "det" / f"det_{DETECTOR}.txt")
    frame = {i: f for f, i in seconds(seq, a.data, read_seqinfo(a.data / seq)["seq_length"]).items()}
    n = 0
    for ln in (a.data / seq / "gt" / "gt_1hz.txt").read_text().splitlines():
        s, _, x, y, w, h = (float(v) for v in ln.split(",")[:6])
        d = dets.get(frame[int(s)])
        if d is None:
            continue
        iw = np.minimum(d[:, 2], x + w) - np.maximum(d[:, 0], x)
        ih = np.minimum(d[:, 3], y + h) - np.maximum(d[:, 1], y)
        inter = np.clip(iw, 0, None) * np.clip(ih, 0, None)
        n += bool((inter / ((d[:, 2] - d[:, 0]) * (d[:, 3] - d[:, 1]) + w * h - inter)).max() >= 0.5)
    return n


def evaluate_all(seqs, a) -> None:
    per: dict = {s: {} for s in a.stems}
    with get_context("spawn").Pool(a.workers) as pool:
        for stem, seq, m in pool.imap(_eval, [(st, s, a.data, a.out) for st in a.stems for s in seqs]):
            per[stem][seq] = m
    gt = {s: [ln.split(",") for ln in (a.data / s / "gt" / "gt_1hz.txt").read_text().splitlines()] for s in seqs}
    hits = {s: det_hits(s, a) for s in seqs}
    out = {"videos": len(seqs), "gt_boxes": sum(map(len, gt.values())),
           "gt_boxes_detected_iou50": sum(hits.values()),
           "gt_ids": sum(len({r[1] for r in g}) for g in gt.values()),
           "gt_per_video": {s: {"ids": len({r[1] for r in g}), "boxes": len(g), "detected": hits[s]} for s, g in gt.items()}, "runs": {}}
    for stem, p in per.items():
        tot = {k: sum(m[k] for m in p.values()) for k in COUNTS}
        tot |= {f"{k}_mean": sum(m[k] for m in p.values()) / len(p) for k in MEANS}
        out["runs"][stem] = {"total": tot, "per_video": p}
        print(f"{stem.replace('__' + DETECTOR, '').replace('__' + REAL, ''):<34}"
              + "".join(f"{tot[k]:>7}" for k in COUNTS) + f"{tot['IDSW'] + tot['ID_reuse']:>6}"
              + "".join(f"{100 * tot[k + '_mean']:>7.2f}" for k in MEANS))
    (a.out / "metrics.json").write_text(json.dumps(out, indent=1) + "\n")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=("run", "eval", "check"))
    ap.add_argument("--seqs", nargs="+", help="default: every sequence of --data (check: name one)")
    ap.add_argument("--stems", nargs="+", choices=list(STEMS), default=list(STEMS), metavar="STEM",
                    help="these track stems only")
    ap.add_argument("--data", type=Path, default=ROOT / "local_data" / "fvessel" / "data",
                    help="converted sequences (default local_data/fvessel/data)")
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "fvessel", help="root of <seq>/det and <seq>/tracks")
    ap.add_argument("--cache", type=Path, default=ROOT / "results" / "fvessel" / "reid_embedding_cache",
                    help="embedding caches (default results/fvessel/reid_embedding_cache)")
    ap.add_argument("--workers", type=int, default=2, help="processes (about 1 GB of RAM each)")
    ap.add_argument("--all-frames", action="store_true",
                    help="run: write every output row. Default: the rows of the labelled seconds, as in results/fvessel/")
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()
    seqs = a.seqs or sorted(p.parent.name for p in a.data.glob("*/seqinfo.ini"))
    if a.cmd == "eval":
        evaluate_all(seqs, a)
        return 0
    if a.cmd == "check":
        if not a.seqs:
            ap.error("check needs --seqs")
        res = ROOT / "results"
        jobs = [(st, s, ROOT / "MOTdataset", res, res / "reid_embedding_cache", None, True) for s in seqs for st in a.stems]
    else:
        jobs = [(st, s, a.data, a.out, a.cache, a.out, a.all_frames) for s in seqs for st in a.stems
                if a.overwrite or not (a.out / s / "tracks" / f"{st}.txt").exists()]
    # longest videos first, one job at a time for each worker, a fresh process for each job (memory)
    jobs.sort(key=lambda j: -(j[3] / j[1] / "det" / f"det_{DETECTOR}.txt").stat().st_size)
    bad = 0
    with get_context("spawn").Pool(a.workers, maxtasksperchild=1) as pool:
        for msg in pool.imap_unordered(_run, jobs):
            bad += msg.startswith("DIFFERENT")
            print(msg, flush=True)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
