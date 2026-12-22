"""
check_modifications.py
----------------------
Two checks of the modifications ``uncert`` and ``edge`` (``detector_uncertainty_lib.py``, ``edge_reuse_lib.py`` and their
hooks in ``tracktrack_lib.py``), on RF-DETR boxes with real ReID.

``--off``      With its switches off, each modification leaves TrackTrack as it is: the tracks of the tuned TrackTrack
               equal, byte by byte, those of the same configuration (a) through ``UncertTracker`` with every
               ``uncert`` action neutral, (b) with the ``edge`` record running and every ``edge`` rule neutral, (c) with both.
               Tracks are compared, and no GT file is read.
``--causal``   The tracker is online: the detections after a cut frame are replaced, and every output row up to the cut
               must stay the same, while the rows after it change (tuned TrackTrack + uncert + edge).

    python scripts/analysis/check_modifications.py --off --causal [--seqs ovl1_0005 ...] [--workers 4]

It needs ``MOTdataset/`` and the embedding caches of both ReID models. The exit code is 1 on a failure.
"""
from __future__ import annotations

import argparse
import csv
import multiprocessing as mp
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "scripts" / "tuning"))

import tune_unlocked as tu                                    # noqa: E402
from dataset_splits import SPLIT_MANIFEST                     # noqa: E402
from detector_uncertainty_lib import UNCERT_NEUTRAL           # noqa: E402
from edge_reuse_lib import EDGE_NEUTRAL                       # noqa: E402
from seq_io import read_seqinfo                               # noqa: E402
from tracker_params import tracktrack_unlocked_params_for     # noqa: E402
from tracktrack_lib import run_tracktrack                     # noqa: E402

DETECTOR, REAL = "RFDETRLargeVesselMega", tu.REAL_REID
UNCERT_OFF = {**UNCERT_NEUTRAL, "uncert_enable": True}        # the estimator runs, no action does
EDGE_OFF = {**EDGE_NEUTRAL, "edge_enable": True}              # the edge records run, no rule does


def _run(name: str, seq_dir: Path, params: dict, det_file: Path | None = None) -> list[str]:
    cache = ROOT / "results" / "reid_embedding_cache"
    emb, emb2 = (tu._npz(cache / f"{r}__{DETECTOR}" / f"{name}.npz") for r in (REAL, tu.SECOND_REID))
    det_file = det_file or ROOT / "results" / name / "det" / f"det_{DETECTOR}.txt"
    return run_tracktrack(det_file, params, read_seqinfo(seq_dir), seq_name=name,
                          precomputed_embeddings=emb, second_embeddings=emb2)


def off_state(job) -> tuple[bool, str]:
    name, seq_dir = job
    base = tracktrack_unlocked_params_for(DETECTOR, REAL, "unlocked")
    ref = _run(name, seq_dir, base)
    same = {label: _run(name, seq_dir, {**base, **off}) == ref for label, off in
            (("uncert", UNCERT_OFF), ("edge", EDGE_OFF), ("uncert + edge", {**UNCERT_OFF, **EDGE_OFF}))}
    bad = [k for k, v in same.items() if not v]
    return not bad, f"off     {name:<10} {len(ref):>6} rows  " + (f"DIFFERENT with {', '.join(bad)}" if bad else "identical")


def causal(job) -> tuple[bool, str]:
    name, seq_dir = job
    params = tracktrack_unlocked_params_for(DETECTOR, REAL, "edge-uncert-unlocked")
    src = (ROOT / "results" / name / "det" / f"det_{DETECTOR}.txt").read_text().splitlines()
    frames = sorted({int(ln.split(",")[0]) for ln in src})
    cut = frames[len(frames) // 2]
    rng = np.random.default_rng(0)
    out = []
    for ln in src:
        p = ln.split(",")
        if int(p[0]) > cut:                                   # each later box moves and gets a new score
            p[2] = f"{float(p[2]) + rng.uniform(-80, 80):.2f}"
            p[6] = f"{rng.uniform(0.25, 1.0):.4f}"
        out.append(",".join(p))
    ref = _run(name, seq_dir, params)
    with tempfile.TemporaryDirectory() as d:
        f = Path(d) / "det.txt"
        f.write_text("\n".join(out))
        got = _run(name, seq_dir, params, f)
    part = lambda rows, late: [r for r in rows if (int(r.split(",")[0]) > cut) == late]   # noqa: E731
    same, changed = part(ref, False) == part(got, False), part(ref, True) != part(got, True)
    return same and changed, (f"causal  {name:<10} cut at frame {cut}: rows up to the cut {'identical' if same else 'DIFFERENT'}, "
                              f"rows after it {'changed' if changed else 'NOT CHANGED'}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--off", action="store_true")
    ap.add_argument("--causal", action="store_true")
    ap.add_argument("--seqs", nargs="+", metavar="SEQ", help="these sequences only (default: all 89)")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    if not (a.off or a.causal):
        ap.error("give --off, --causal or both")
    with SPLIT_MANIFEST.open(newline="") as fh:
        jobs = [(r["seq_name"], ROOT / r["path"]) for r in csv.DictReader(fh) if not a.seqs or r["seq_name"] in a.seqs]
    n = bad = 0
    with mp.get_context("spawn").Pool(a.workers) as pool:
        for check in [f for f, on in ((off_state, a.off), (causal, a.causal)) if on]:
            for ok, text in pool.imap(check, jobs):
                print(text, flush=True)
                n, bad = n + 1, bad + (not ok)
    print(f"\n{n - bad} of {n} checks passed")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
