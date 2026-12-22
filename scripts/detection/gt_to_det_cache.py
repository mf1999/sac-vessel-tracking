"""
gt_to_det_cache.py
------------------
Convert ground-truth annotations into a detection cache (det_GT.txt) for
every MOT sequence: the input "GT boxes" of the paper, and the source of the
inputs with simulated detector errors (simulate_detector_errors.py). The output
holds the GT boxes, so it is not part of this repository.

Output
~~~~~~
    results/<seq>/det/det_GT.txt
        MOT-format: frame,-1,x,y,w,h,1.0,-1,-1,-1

Usage
~~~~~
    python scripts/detection/gt_to_det_cache.py
    python scripts/detection/gt_to_det_cache.py --seq vid1_0001
"""

from __future__ import annotations

import argparse
from pathlib import Path

ROOT    = Path(__file__).resolve().parent.parent.parent
DATASET = ROOT / "MOTdataset"
RESULTS = ROOT / "results"


def convert_sequence(seq_dir: Path) -> int:
    gt_file = seq_dir / "gt" / "gt.txt"
    if not gt_file.exists():
        print(f"  [SKIP] {seq_dir.name}: no gt.txt")
        return 0

    out_file = RESULTS / seq_dir.name / "det" / "det_GT.txt"
    out_file.parent.mkdir(parents=True, exist_ok=True)

    lines: list[str] = []
    for raw in gt_file.read_text().splitlines():
        if not raw.strip():
            continue
        parts = raw.split(",")
        frame, conf = parts[0], parts[6]
        if float(conf) == 0:
            continue  # ignore region
        x, y, w, h = parts[2], parts[3], parts[4], parts[5]
        lines.append(f"{frame},-1,{x},{y},{w},{h},1.0,-1,-1,-1")

    out_file.write_text("\n".join(lines))
    print(f"  {seq_dir.name}: {len(lines)} detections → {out_file.relative_to(ROOT)}")
    return len(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1].strip())
    ap.add_argument("--seq", default=None, help="Process a single sequence only.")
    args = ap.parse_args()

    candidates = ([DATASET / args.seq] if args.seq else sorted(DATASET.iterdir()))
    total = 0
    for seq_dir in candidates:
        if seq_dir.is_dir():
            total += convert_sequence(seq_dir)
    print(f"\nTotal detections written: {total}")


if __name__ == "__main__":
    main()
