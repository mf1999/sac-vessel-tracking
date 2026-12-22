"""
run_tracktrack.py
-----------------
Run the TrackTrack configurations of the paper, and compare the tracks with the committed files.

A run is one entry of ``results/optuna/tracktrack_unlocked_entries.json``. Its key is
``<detector>|<reid>|<mods>``, and its track file is ``results/<seq>/tracks/tracktrack__<detector>__<reid>__<mods>.txt``:

    detector   RFDETRLargeVesselMega (RF-DETR boxes), GT, or GTerr025 / GTerr050 / GTerr100 / GTerr200 (GT boxes
               with simulated detector errors at 0.25, 0.5, 1 and 2 times the fitted rates)
    reid       clipreid_sibenikreid418 (real ReID) or oracle
    mods       unlocked (TrackTrack), edge-uncert-unlocked (TrackTrack + uncert + edge), uncert-unlocked, edge-unlocked

``--runs`` takes keys, or the name of a group:
    main         the two TrackTrack rows of the main comparison (default)
    ablation     each modification alone, on four inputs (16 runs)
    controlled   the six inputs with oracle ReID (12 runs)
    all          every entry (24 runs)

Inputs. A run on RF-DETR boxes with real ReID reads ``results/`` and ``MOTdataset/`` of this repository, and the
embedding caches of both ReID models (``scripts/reid/precompute_detection_embeddings.py``). Every other input reads a
data root, ``local_data/shadow/<root>`` (``scripts/tuning/build_study_root.py <root>``).

The tracks go to ``--out`` (default ``local_data/rerun``); the committed files stay as they are. A run with an existing
output file is not repeated (``--overwrite`` repeats it). The script then compares each output with the reference byte
by byte, and prints the metrics of a file that differs. The exit code is 1 when a file differs. The reference is the
committed track file. The track files on GT boxes, with or without simulated errors, hold the GT boxes of the
dataset, so they are not in this repository: their reference is the SHA-256 hash in
``results/optuna/tracktrack_gt_tracks.sha256``.

    python scripts/tracking/run_tracktrack.py
    python scripts/tracking/run_tracktrack.py --runs all --workers 4
    python scripts/tracking/run_tracktrack.py --runs "GT|oracle|edge-uncert-unlocked" --seqs ovl1_0005
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "scripts" / "tuning"))

import detector_uncertainty_lib as dul                        # noqa: E402
import tune_unlocked as tu                                    # noqa: E402
from dataset_splits import SPLIT_MANIFEST                     # noqa: E402
from evaluate import evaluate_sequence                        # noqa: E402
from seq_io import LOCAL_DATA, read_seqinfo                   # noqa: E402
from tracker_params import (                                  # noqa: E402
    STUDY_ROOTS, STUDY_ROOT_OF, UNLOCKED_ENTRIES_FILE, tracktrack_unlocked_params_for,
)
from tracktrack_lib import run_tracktrack                     # noqa: E402

DETECTOR, REAL = "RFDETRLargeVesselMega", tu.REAL_REID
MAIN = (DETECTOR, REAL)
GT_TRACK_HASHES = ROOT / "results" / "optuna" / "tracktrack_gt_tracks.sha256"   # "<sha256>  <file>" for each GT track file
ABLATION_INPUTS = (MAIN, (DETECTOR, "oracle"), ("GT", REAL), ("GT", "oracle"))
_SEQS: dict = {}
_PARAMS: dict = {}


def runs_of(names: list[str]) -> list[str]:
    """Group names and entry keys -> entry keys, in the order of the entries file."""
    entries = json.loads(UNLOCKED_ENTRIES_FILE.read_text())
    pick: set = set()
    for n in names:
        match = {"main": lambda d, r, m: (d, r) == MAIN and m in ("unlocked", "edge-uncert-unlocked"),
                 "ablation": lambda d, r, m: (d, r) in ABLATION_INPUTS,
                 "controlled": lambda d, r, m: r == "oracle" and m in ("unlocked", "edge-uncert-unlocked"),
                 "all": lambda d, r, m: True}.get(n)
        keys = {k for k in entries if match(*k.split("|"))} if match else {n} & set(entries)
        if not keys:
            sys.exit(f"[ERROR] unknown run {n!r}. Groups: main, ablation, controlled, all. Keys:\n  " + "\n  ".join(entries))
        pick |= keys
    return [k for k in entries if k in pick]


def track_file(key: str) -> str:
    return "tracktrack__" + key.replace("|", "__") + ".txt"


def source(key: str) -> tuple[Path, str]:
    """(root, detector stem) that a run reads: this repository, or the data root of the input."""
    detector, reid, _ = key.split("|")
    if (detector, reid) == MAIN:
        return ROOT, DETECTOR
    root = STUDY_ROOTS / STUDY_ROOT_OF[detector, reid]
    if not (root / ".ready").exists():
        sys.exit(f"[ERROR] {key} reads the data root {root}, which is not there. Build it:\n"
                 f"        python scripts/tuning/build_study_root.py {root.name}")
    return root, (root / "STEM").read_text().strip()


def _work(job) -> tuple[str, str, float]:
    key, name, dst = job
    s, t0 = _SEQS[name], time.perf_counter()
    lines = run_tracktrack(s.det_file, _PARAMS[key], s.seq_info, seq_name=name,
                           precomputed_embeddings=s.emb, second_embeddings=s.emb2)
    dst.parent.mkdir(parents=True, exist_ok=True)
    part = dst.with_suffix(".part")
    part.write_text(tu.track_text(lines))
    part.replace(dst)
    return key, name, time.perf_counter() - t0


def _metrics(path: Path, gt: Path, info: dict) -> str:
    m = evaluate_sequence(path.read_text().splitlines(), gt, info, occlusion_aware=True)
    return "  ".join(f"{k} {int(m[k])}" for k in ("IDSW", "ID_reuse", "FN", "FP")) + "  " + \
           "  ".join(f"{k} {100 * m[k]:.2f}" for k in ("HOTA", "MOTA", "IDF1"))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", default=["main"], metavar="RUN", help="entry keys or groups (default: main)")
    ap.add_argument("--seqs", nargs="+", metavar="SEQ", help="these sequences only (default: all 89)")
    ap.add_argument("--workers", type=int, default=4, help="processes (default 4)")
    ap.add_argument("--out", type=Path, default=LOCAL_DATA / "rerun", help="output folder (default local_data/rerun)")
    ap.add_argument("--overwrite", action="store_true", help="repeat a run whose output file exists")
    a = ap.parse_args()

    keys = runs_of(a.runs)
    with SPLIT_MANIFEST.open(newline="") as fh:
        rows = {r["seq_name"]: ROOT / r["path"] for r in csv.DictReader(fh)}
    names = a.seqs or list(rows)
    if unknown := sorted(set(names) - set(rows)):
        sys.exit(f"[ERROR] unknown sequence(s): {', '.join(unknown)}")
    infos = {n: read_seqinfo(d) for n, d in rows.items()}
    dst = lambda k, n: a.out / n / "tracks" / track_file(k)                               # noqa: E731

    sources = {k: source(k) for k in keys}
    for root, stem in dict.fromkeys(sources.values()):
        todo = [(k, n, dst(k, n)) for k in keys if sources[k] == (root, stem) for n in names
                if a.overwrite or not dst(k, n).exists()]
        if not todo:
            continue
        dul.MODEL_DIR = root / "results" / "uncert" / "models"
        roles = {"train", "val", "test"}
        _SEQS.clear()
        _SEQS.update({s.name: s for s in tu.load_sequences(root, stem, SPLIT_MANIFEST, infos, roles, second=True,
                                                           names=set(names))})
        _PARAMS.update({k: tracktrack_unlocked_params_for(*k.split("|")) for k, _, _ in todo})
        print(f"{root.name if root != ROOT else 'main input'}: {len(todo)} runs of a sequence", flush=True)
        with mp.get_context("fork").Pool(a.workers) as pool:
            for i, (k, n, dt) in enumerate(pool.imap_unordered(_work, todo), 1):
                print(f"  [{i}/{len(todo)}] {k}  {n}  {dt:.1f} s", flush=True)

    n_diff = 0
    hashes = {f: h for h, f in (ln.split() for ln in GT_TRACK_HASHES.read_text().splitlines())}
    digest = lambda f: hashlib.sha256(f.read_bytes()).hexdigest()                          # noqa: E731
    print("\nComparison with the reference")
    for k in keys:
        ref = {n: ROOT / "results" / n / "tracks" / track_file(k) for n in names}
        want = lambda n: digest(ref[n]) if ref[n].exists() else hashes[ref[n].relative_to(ROOT).as_posix()]     # noqa: E731, B023
        diff = [n for n in names if digest(dst(k, n)) != want(n)]
        n_diff += len(diff)
        print(f"  {k}: {len(names) - len(diff)} of {len(names)} files identical")
        for n in diff:
            gt = rows[n] / "gt" / "gt.txt"
            if ref[n].exists():
                print(f"    {n}  committed  {_metrics(ref[n], gt, infos[n])}")
            print(f"    {n}  this run   {_metrics(dst(k, n), gt, infos[n])}")
    return 1 if n_diff else 0


if __name__ == "__main__":
    sys.exit(main())
