"""
uncert_features.py
------------------
Compute and cache the causal detector-uncertainty features
(detector_uncertainty_lib.FeatureState) of every detection, replayed from a
cached track file, with the training target: the IoU of the detection with its
best-IoU GT box (0 when no GT box overlaps).

    python scripts/analysis/uncert_features.py --label tracktrack__RFDETRLargeVesselMega__clipreid_sibenikreid418__unlocked

The label must name a ReID key: the features use the embeddings of
results/reid_embedding_cache/<reid>__<detector>/.
Only the train and val roles of the current split (``MANIFEST``) are read (``--roles``), never test.
The features get the frame rate of the sequence (``FeatureState(fps=)``; 25 on every sequence of ours).

Cache: results/uncert/features/v<FEATURE_VERSION>/<label>/<seq>.npz with
X (features), y (target IoU), frame, det (row in the frame), gt (best-IoU GT id,
-1 when none), cand (candidate track id, -1 when none).
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

from seq_io import load_detections, read_seqinfo          # noqa: E402
from detector_uncertainty_lib import (                         # noqa: E402
    FEATURE_VERSION, FeatureState, iou_matrix,
)
from track_naming import parse_track_stem                      # noqa: E402

MANIFEST = ROOT / "results" / "dataset_splits" / "difficulty_split_v11.csv"
CACHE = ROOT / "results" / "uncert" / "features" / f"v{FEATURE_VERSION}"


def role_sequences(roles, manifest: Path = MANIFEST) -> list[tuple[str, str, Path]]:
    bad = set(roles) - {"train", "val"}
    if bad:
        raise SystemExit(f"roles {sorted(bad)} refused: only train and val are read")
    with manifest.open(newline="") as fh:
        return [(r["seq_name"], r["role"], ROOT / r["path"])
                for r in csv.DictReader(fh) if r["role"] in roles]


def read_rows(path: Path, skip_zero_conf: bool = False) -> dict[int, list]:
    """MOT rows -> {frame: [(id, x1, y1, x2, y2)]}."""
    out: dict[int, list] = {}
    for ln in path.read_text().splitlines():
        p = ln.split(",")
        if len(p) < 6:
            continue
        if skip_zero_conf and float(p[6]) == 0:
            continue
        x, y, w, h = (float(v) for v in p[2:6])
        out.setdefault(int(p[0]), []).append((int(float(p[1])), x, y, x + w, y + h))
    return out


def replay(label: str, seq: str, seq_dir: Path) -> dict[str, np.ndarray]:
    meta = parse_track_stem(label)
    reid = meta.get("reid") or "none"
    det = meta["detector"]
    info = read_seqinfo(seq_dir)
    dets = load_detections(ROOT / "results" / seq / "det" / f"det_{det}.txt")
    tracks = read_rows(ROOT / "results" / seq / "tracks" / f"{label}.txt")
    gt = read_rows(seq_dir / "gt" / "gt.txt", skip_zero_conf=True)
    emb = np.load(ROOT / "results" / "reid_embedding_cache" / f"{reid}__{det}" / f"{seq}.npz")
    st = FeatureState(info["im_width"], info["im_height"], info.get("frame_rate", 25.0))
    cols = {k: [] for k in ("X", "y", "frame", "det", "gt", "cand")}
    f0 = info.get("frame_start", 1)
    for t in range(f0, f0 + info["seq_length"]):
        d = dets.get(t)
        if d is not None and len(d):
            boxes, scores = d[:, :4].astype(np.float64), d[:, 4].astype(np.float64)
            X = st.features(t, boxes, scores, emb[str(t)])
            g = gt.get(t, [])
            if g:
                gb = np.array([r[1:] for r in g])
                iou = iou_matrix(boxes, gb)
                y = iou.max(axis=1)
                gid = np.where(y > 0, np.array([r[0] for r in g])[iou.argmax(axis=1)], -1)
            else:
                y, gid = np.zeros(len(boxes)), np.full(len(boxes), -1)
            cols["X"].append(X)
            cols["y"].append(y)
            cols["frame"].append(np.full(len(boxes), t))
            cols["det"].append(np.arange(len(boxes)))
            cols["gt"].append(gid)
            cols["cand"].append(st.cand_ids.copy())
        st.observe(t, [(r[0], r[1:]) for r in tracks.get(t, [])])
    out = {k: np.concatenate(v) if v else np.zeros(0) for k, v in cols.items()}
    out["X"] = out["X"].astype(np.float32).reshape(-1, len(st.names))
    out["names"] = np.array(st.names)
    return out


def load_features(label: str, roles=("train",), refresh: bool = False,
                  manifest: Path = MANIFEST) -> dict[str, dict]:
    """{seq: arrays} for every sequence of ``roles`` of ``manifest``; computes and caches misses."""
    if (parse_track_stem(label).get("reid") or "none") == "none":
        raise ValueError(f"label {label!r} has no ReID key: the uncert features need ReID embeddings")
    out = {}
    for seq, role, seq_dir in role_sequences(roles, manifest):
        f = CACHE / label / f"{seq}.npz"
        if f.exists() and not refresh:
            z = np.load(f)
            out[seq] = {k: z[k] for k in z.files}
        else:
            out[seq] = replay(label, seq, seq_dir)
            f.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(f, **out[seq])
        out[seq]["role"] = role
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--label", action="append", required=True)
    ap.add_argument("--roles", nargs="+", default=["train", "val"])
    ap.add_argument("--refresh", action="store_true")
    args = ap.parse_args()
    for label in args.label:
        feats = load_features(label, args.roles, args.refresh)
        n = sum(len(v["y"]) for v in feats.values())
        print(f"{label}: {len(feats)} sequences, {n} detections -> {CACHE / label}")


if __name__ == "__main__":
    main()
