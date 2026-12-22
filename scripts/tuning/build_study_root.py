"""
build_study_root.py
-------------------
Builds one data root of the TrackTrack studies (``tune_unlocked.py --root``): a tree with only the
files that a study reads, for one box set and one kind of embedding.

Roots (``<box set>__<embeddings>``) and their detector stem (the text of ``<root>/STEM``):
    GT__real            gt_clean                  GT boxes, real embeddings of det_GT.txt
    GT__oracle          gt_clean_oracle           GT boxes, oracle embeddings
    RFDETR__real        RFDETRLargeVesselMega     the detector cache, real embeddings
    RFDETR__oracle      mega_oracle               the detector cache, oracle embeddings
    GTerr025__oracle    all_L025_s0_oracle        simulated detector errors L = 0.25, oracle embeddings
    GTerr050__oracle    all_L05_s0_oracle         L = 0.5
    GTerr100__oracle    all_L10_s0_oracle         L = 1.0
    GTerr200__oracle    all_L20_s0_oracle         L = 2.0

Oracle embeddings: each box gets a fixed random unit vector (float32) for its GT identity, one vector
for each (ReID label, sequence, GT id, seed) from sha256. A box with no GT identity (a ghost) gets
its own random vector. The identity of a box comes from the labels sidecar of the box set (one id:
that id; several ids, a merged box: the GT box with the highest IoU). The detector cache has no
sidecar: its boxes get the classes of ``simulate_detector_errors.label_frame`` against the GT boxes
of the frame. The dimension is that of the real cache. Each npz has one array per frame (rows in
det-file order) and ``__dim__``, as ``reid_embedding_cache.py`` writes it.

Inputs
    MOTdataset/<seq>/gt/, seqinfo.ini, img1/ (the file names only)
    results/dataset_splits/difficulty_split_v12.csv     the sequences and their path column
    results/uncert/models/                               estimator_reid.npz
    results/<seq>/det/det_RFDETRLargeVesselMega.txt      RFDETR roots
    results/reid_embedding_cache/<reid>__RFDETRLargeVesselMega/   RFDETR__real, and the dimension
    results/reid_embedding_cache/<reid>__GT/                      GT__real
    <boxsets>/{gt_clean,all_L<L>_s0}/<seq>.txt + .labels.csv          GT roots and GTerr roots
                                                         (detection/simulate_detector_errors.py)
Outputs (an existing file is kept, so a run resumes; .ready is written last)
    <out>/STEM, <out>/.ready
    <out>/results/dataset_splits/difficulty_split_v12.csv and difficulty_split_v11.csv (the tuners read v11: the same
    train and val roles), <out>/results/uncert/models/*
    <out>/MOTdataset/<seq>/{gt/, seqinfo.ini, img1/<zero-byte stand-ins with the image names>}
    <out>/results/<seq>/det/det_<STEM>.txt, <out>/results/<seq>/tracks/
    <out>/results/reid_embedding_cache/<reid>__<STEM>/<seq>.npz   for both ReID labels

    python scripts/detection/simulate_detector_errors.py set --level 0.5     # GTerr050 needs its box set
    python scripts/tuning/build_study_root.py GTerr050__oracle               # -> local_data/shadow/GTerr050__oracle
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import shutil
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "scripts" / "detection"))

from seq_io import LOCAL_DATA  # noqa: E402
from simulate_detector_errors import OUT_DIR, gt_table, label_frame, overlaps, read_labels, read_lines  # noqa: E402

MANIFEST = Path("results/dataset_splits/difficulty_split_v12.csv")     # relative to the repo and to the root
STUDY_MANIFEST = Path("results/dataset_splits/difficulty_split_v11.csv")   # the file that the tuners read from the root
CACHE = ROOT / "results" / "reid_embedding_cache"
MEGA = "RFDETRLargeVesselMega"
REIDS = ("clipreid_sibenikreid418", "shipreid2400_sibenikreid418")
LEVELS = {"025": "0.25", "050": "0.5", "100": "1.0", "200": "2.0"}
ROOTS = ("GT__real", "GT__oracle", "RFDETR__real", "RFDETR__oracle") + tuple(f"GTerr{k}__oracle" for k in LEVELS)


def spec(name: str, boxsets: Path):
    """-> (stem, det(seq) path, labels(seq) path or None, real cache dir(reid) or None for oracle)."""
    boxes, kind = name.split("__")
    if boxes == "GT":
        ds, stem = "gt_clean", "gt_clean"
    elif boxes == "RFDETR":
        ds, stem = None, MEGA if kind == "real" else "mega_oracle"
    else:
        ds = f"all_L{LEVELS[boxes[5:]]}_s0"
        stem = ds.replace(".", "")
    if kind == "oracle" and boxes != "RFDETR":
        stem += "_oracle"
    if ds is None:
        det = lambda s: ROOT / "results" / s / "det" / f"det_{MEGA}.txt"  # noqa: E731
        lab = lambda s: None  # noqa: E731
    else:
        det = lambda s: boxsets / ds / f"{s}.txt"  # noqa: E731
        lab = lambda s: boxsets / ds / f"{s}.labels.csv"  # noqa: E731
    real = (lambda r: CACHE / f"{r}__{'GT' if boxes == 'GT' else MEGA}") if kind == "real" else None
    return stem, det, lab, real


# ── oracle embeddings ────────────────────────────────────────────────────────
def unit(*parts, dim: int) -> np.ndarray:
    h = hashlib.sha256("|".join(str(p) for p in parts).encode()).digest()
    v = np.random.default_rng(int.from_bytes(h[:8], "little")).standard_normal(dim).astype(np.float64)
    return (v / np.linalg.norm(v)).astype(np.float32)


def cache_dim(reid: str) -> int:
    with np.load(sorted((CACHE / f"{reid}__{MEGA}").glob("*.npz"))[0]) as z:
        return int(z["__dim__"][0])


def row_ids(seq: str, det_path: Path, lab_path: Path | None) -> tuple[list[int], list]:
    """-> (frames, ids): per det row (file order) the frame and the GT id (None for a ghost)."""
    det = [ln.split(",") for ln in read_lines(det_path)]
    frames = [int(p[0]) for p in det]
    boxes = [tuple(float(v) for v in p[2:6]) for p in det]
    gt = gt_table(seq)[0]
    gf = defaultdict(list)
    for r in gt:
        gf[r[0]].append(r)
    ids_of = [None] * len(det)
    if lab_path is not None:
        labs = read_labels(lab_path)
        assert len(labs) == len(det), (seq, len(labs), len(det))
        for i, (f, ids, _kind, _low) in enumerate(labs):
            assert f == frames[i], (seq, i)
            ids_of[i] = ids
    else:
        byf = defaultdict(list)
        for i, f in enumerate(frames):
            byf[f].append(i)
        for f, ii in byf.items():
            G = gf.get(f, [])
            res = label_frame([boxes[i] for i in ii], [r[2:6] for r in G])
            for k, i in enumerate(ii):
                ids_of[i] = [G[j][1] for j in res[k][3]]
    out = [None] * len(det)
    for i, ids in enumerate(ids_of):
        if len(ids) == 1:
            out[i] = ids[0]
        elif len(ids) > 1:          # a merged box: the GT box with the highest IoU
            cand = [r for r in gf[frames[i]] if r[1] in ids]
            out[i] = cand[int(np.argmax(overlaps([boxes[i]], [r[2:6] for r in cand])[0][0]))][1]
    return frames, out


def write_oracle(dst: Path, seq: str, reid: str, seed: int, dim: int, frames, ids) -> None:
    vec = {}
    byf = defaultdict(list)
    for i, f in enumerate(frames):
        byf[f].append(i)
    payload = {}
    for f, ii in byf.items():
        rows = []
        for i in ii:
            if ids[i] is None:
                rows.append(unit("oracle_ghost", seed, reid, seq, f, i, dim=dim))
            else:
                if ids[i] not in vec:
                    vec[ids[i]] = unit("oracle", seed, reid, seq, ids[i], dim=dim)
                rows.append(vec[ids[i]])
        payload[str(f)] = np.stack(rows)
    payload["__dim__"] = np.array([dim], dtype=np.int64)
    dst.parent.mkdir(parents=True, exist_ok=True)
    part = dst.with_name(dst.stem + ".part.npz")
    np.savez_compressed(part, **payload)
    part.rename(dst)


# ── the root ─────────────────────────────────────────────────────────────────
def copy_new(src: Path, dst: Path) -> None:
    if not dst.exists():
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)


def build(name: str, out: Path, boxsets: Path, seed: int, seqs: list[str] | None) -> None:
    stem, det, lab, real = spec(name, boxsets)
    with (ROOT / MANIFEST).open(newline="") as fh:
        rows = [r for r in csv.DictReader(fh) if not seqs or r["seq_name"] in seqs]
    copy_new(ROOT / MANIFEST, out / MANIFEST)
    copy_new(ROOT / STUDY_MANIFEST, out / STUDY_MANIFEST)
    for f in sorted((ROOT / "results" / "uncert" / "models").glob("*")):
        copy_new(f, out / "results" / "uncert" / "models" / f.name)
    dims = {r: cache_dim(r) for r in REIDS} if real is None else {}
    for row in rows:
        s, src = row["seq_name"], ROOT / row["path"]
        dst = out / row["path"]
        for f in sorted((src / "gt").glob("*")):
            copy_new(f, dst / "gt" / f.name)
        copy_new(src / "seqinfo.ini", dst / "seqinfo.ini")
        (dst / "img1").mkdir(parents=True, exist_ok=True)
        for f in (src / "img1").iterdir():           # the tuner needs only the first frame number
            (dst / "img1" / f.name).touch()
        (out / "results" / s / "tracks").mkdir(parents=True, exist_ok=True)
        copy_new(det(s), out / "results" / s / "det" / f"det_{stem}.txt")
        ids = None
        for r in REIDS:
            dst_npz = out / "results" / "reid_embedding_cache" / f"{r}__{stem}" / f"{s}.npz"
            if dst_npz.exists():
                continue
            if real is not None:
                copy_new(real(r) / f"{s}.npz", dst_npz)
                continue
            if ids is None:
                lp = lab(s)
                if lp is not None and not lp.exists():
                    sys.exit(f"[ERROR] missing labels sidecar {lp} (make the box set with simulate_detector_errors.py)")
                ids = row_ids(s, det(s), lp)
            write_oracle(dst_npz, s, r, seed, dims[r], *ids)
        print(f"{name}: {s}", flush=True)
    (out / "STEM").write_text(stem + "\n")
    (out / ".ready").touch()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root", choices=ROOTS)
    ap.add_argument("--out", type=Path, help="default local_data/shadow/<root>")
    ap.add_argument("--boxsets", type=Path, default=OUT_DIR,
                    help="output folder of simulate_detector_errors.py (default local_data/boxsets)")
    ap.add_argument("--seed", type=int, default=0, help="seed of the oracle vectors")
    ap.add_argument("--seqs", nargs="*", help="default: every sequence of the manifest")
    a = ap.parse_args()
    build(a.root, a.out or LOCAL_DATA / "shadow" / a.root, a.boxsets, a.seed, a.seqs)


if __name__ == "__main__":
    main()
