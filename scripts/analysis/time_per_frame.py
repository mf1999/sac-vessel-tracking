"""
time_per_frame.py
-----------------
Time per frame of the detector, the two appearance models and the tracker (Section 5.1 of the paper).

Networks: 50 consecutive frames from the middle of each of the 23 test sequences (1150 frames), one frame at a time,
after 60 warm-up frames. The clock stops when the GPU has finished. Image loading is not counted. The appearance models
get the boxes that the detector returns for the frame.
Tracker: every frame of the 23 test sequences, from the cached detections and embeddings, one CPU process, without and
with ``uncert`` and ``edge``. The time covers the whole call, reading the detection file included.

    python scripts/analysis/time_per_frame.py [--parts networks tracker] [--json FILE]

The detector prepares each image on the CPU. By default glibc returns that memory to the system after each frame and
takes it again for the next one, which costs about 6 ms per frame (13,000 page faults; the output gives their number).
The paper reports this default, and also the times with these variables set before the command, which keep the memory in
the process:

    MALLOC_MMAP_THRESHOLD_=1073741824 MALLOC_TRIM_THRESHOLD_=8589934592 MALLOC_TOP_PAD_=268435456

Without them, the time also depends on the order in which the models are loaded; here the detector is the last one.

``networks`` needs a GPU, ``MOTdataset/`` with the images and the three weight files (``docs/models.md``).
``tracker`` needs the embedding caches of both ReID models. Run it on an idle computer. The values of the paper are from
an NVIDIA RTX 4070 Ti SUPER and an AMD Ryzen 9 7900; other hardware gives other values.
"""
from __future__ import annotations

import argparse
import csv
import json
import resource
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
for _sub in ("scripts", "scripts/tuning", "scripts/detection"):
    sys.path.insert(0, str(ROOT / _sub))

from dataset_splits import SPLIT_MANIFEST                     # noqa: E402
from seq_io import read_seqinfo                               # noqa: E402

DETECTOR, CONF = "RFDETRLargeVesselMega", 0.25
FRAMES, WARMUP = 50, 60


def networks(seqs: dict[str, Path]) -> dict:
    import cv2
    import numpy as np
    import torch
    import tune_unlocked as tu
    from detectors.rfdetr import RfdetrDetector
    from reid_embedding_cache import _get_model
    from reid_staging import stage_reid_weights
    from tracker_params import REID_STAGE_STEMS, REID_WEIGHTS

    if not torch.cuda.is_available():
        raise SystemExit("networks: no GPU")
    files = []
    for path in seqs.values():
        f = sorted((path / "img1").glob("*.jpg"))
        files += f[max(0, len(f) // 2 - FRAMES // 2):][:FRAMES]
    if len(files) != FRAMES * len(seqs):
        raise SystemExit(f"networks: {len(files)} images found, {FRAMES * len(seqs)} expected")
    reid = [_get_model(stage_reid_weights(REID_WEIGHTS[r], REID_STAGE_STEMS[r])).model
            for r in (tu.REAL_REID, tu.SECOND_REID)]
    detector = RfdetrDetector(ROOT / "weights" / f"{DETECTOR}.pth", CONF)._model      # last: see the docstring

    def clock() -> float:
        torch.cuda.synchronize()
        return time.perf_counter()

    times: dict[str, list[float]] = {"detector": [], "appearance model 1": [], "appearance model 2": []}
    boxes = faults = 0
    for i, f in enumerate(files[:WARMUP] + files):
        bgr = cv2.imread(str(f))
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        t = [clock()]
        det = detector.predict(rgb, threshold=CONF, include_source_image=False)
        t.append(clock())
        xyxy = np.asarray(det.xyxy, np.float32)
        for model in reid:
            if len(xyxy):
                model.get_features(xyxy, bgr)
            t.append(clock())
        if i == WARMUP - 1:
            faults = resource.getrusage(resource.RUSAGE_SELF).ru_minflt
        if i >= WARMUP:
            boxes += len(xyxy)
            for k, a, b in zip(times, t, t[1:]):
                times[k].append(1e3 * (b - a))
    faults = resource.getrusage(resource.RUSAGE_SELF).ru_minflt - faults
    print(f"networks on {torch.cuda.get_device_name(0)}, {torch.get_num_threads()} CPU threads, {len(files)} frames, "
          f"{boxes / len(files):.1f} boxes and {faults / len(files):.0f} page faults per frame")
    out = {}
    for k, v in times.items():
        out[k] = {"mean_ms": statistics.mean(v), "median_ms": statistics.median(v)}
        print(f"  {k:<20} mean {out[k]['mean_ms']:6.2f} ms   median {out[k]['median_ms']:6.2f} ms")
    return out


def tracker(seqs: dict[str, Path]) -> dict:
    import tune_unlocked as tu
    from tracker_params import tracktrack_unlocked_params_for
    from tracktrack_lib import run_tracktrack

    cache = ROOT / "results" / "reid_embedding_cache"
    total, frames = {"unlocked": 0.0, "edge-uncert-unlocked": 0.0}, 0
    for name, path in seqs.items():
        info = read_seqinfo(path)
        frames += info["seq_length"]
        emb, emb2 = (tu._npz(cache / f"{r}__{DETECTOR}" / f"{name}.npz") for r in (tu.REAL_REID, tu.SECOND_REID))
        for mods in total:
            params = tracktrack_unlocked_params_for(DETECTOR, tu.REAL_REID, mods)
            t = time.perf_counter()
            run_tracktrack(ROOT / "results" / name / "det" / f"det_{DETECTOR}.txt", params, info, seq_name=name,
                           precomputed_embeddings=emb, second_embeddings=emb2)
            total[mods] += time.perf_counter() - t
    print(f"tracker, {frames} frames")
    out = {}
    for mods, label in (("unlocked", "TrackTrack"), ("edge-uncert-unlocked", "with uncert + edge")):
        out[label] = {"mean_ms": 1e3 * total[mods] / frames}
        print(f"  {label:<20} mean {out[label]['mean_ms']:6.2f} ms")
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--parts", nargs="+", choices=("networks", "tracker"), default=["networks", "tracker"])
    ap.add_argument("--json", type=Path, help="also write the values to this file")
    a = ap.parse_args()
    with SPLIT_MANIFEST.open(newline="") as fh:
        seqs = {r["seq_name"]: ROOT / r["path"] for r in csv.DictReader(fh) if r["role"] == "test"}
    res = {}
    for part in a.parts:
        res[part] = {"networks": networks, "tracker": tracker}[part](seqs)
    if len(res) == 2:
        ms = sum(v["mean_ms"] for v in res["networks"].values()) + res["tracker"]["with uncert + edge"]["mean_ms"]
        print(f"all parts in sequence: {ms:.0f} ms, {1000 / ms:.0f} frames per second")
    if a.json:
        a.json.parent.mkdir(parents=True, exist_ok=True)
        a.json.write_text(json.dumps(res, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
