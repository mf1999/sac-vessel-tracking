"""
detect_cache_check.py
---------------------
Scans ``results/`` for cached detection files (``det_*.txt``), prints a
per-sequence × per-detector summary, and verifies that each sequence has a
matching GT file.

Run before starting tuning / tracking to confirm the cache is wired up.

Usage
~~~~~
    python scripts/detection/detect_cache_check.py                              # all detectors
    python scripts/detection/detect_cache_check.py --detector RFDETRLargeVesselMega    # filter
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

ROOT        = Path(__file__).resolve().parent.parent.parent
RESULTS_DIR = ROOT / "results"
DATASET_DIR = ROOT / "MOTdataset"
SPLIT_FILE  = RESULTS_DIR / "dataset_splits" / "difficulty_split_v12.csv"


def _load_roles() -> dict[str, str]:
    """seq_name -> 'train'/'held_out' across the whole split manifest."""
    if not SPLIT_FILE.exists():
        return {}
    with SPLIT_FILE.open(newline="") as f:
        return {row["seq_name"]: row["split"] for row in csv.DictReader(f)}


def _count_det_file(path: Path) -> tuple[int, int]:
    """Return (num_unique_frames, num_detections) for a MOT det.txt file."""
    frames = set()
    det_count = 0
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        frames.add(int(line.split(",")[0]))
        det_count += 1
    return len(frames), det_count


def _discover_det_files(detector_filter: str | None) -> list[Path]:
    """Find every ``results/<seq>/det/det_*.txt`` matching the filter."""
    pattern = f"*/det/det_{detector_filter}.txt" if detector_filter else "*/det/det_*.txt"
    return sorted(RESULTS_DIR.glob(pattern))


def main() -> None:
    global DATASET_DIR

    ap = argparse.ArgumentParser()
    ap.add_argument("--detector", default=None,
                    help="Detector stem (e.g. 'RFDETRLargeVesselMega'); default: all detectors.")
    ap.add_argument("--dataset-dir", type=Path, default=DATASET_DIR,
                    help=f"MOT-format dataset root to check (default: {DATASET_DIR}).")
    args = ap.parse_args()
    DATASET_DIR = args.dataset_dir.resolve()

    all_sequences = sorted(d.name for d in DATASET_DIR.iterdir() if d.is_dir())
    roles = _load_roles()  # {} if difficulty_split_v12.csv hasn't been built yet

    print("=" * 72)
    print("  Detection Cache Check")
    print("=" * 72)
    print(f"\n  Dataset: {DATASET_DIR}")

    det_files = _discover_det_files(args.detector)
    if not det_files:
        print(f"\n[ERROR] No detection files found under {RESULTS_DIR}")
        print("        Run: python scripts/detection/run_detector.py")
        sys.exit(1)

    # Group by detector stem (filename without the "det_" prefix and ".txt" suffix).
    by_detector: dict[str, list[Path]] = {}
    for f in det_files:
        stem = f.stem.removeprefix("det_")
        by_detector.setdefault(stem, []).append(f)

    print(f"\n  Detectors found: {', '.join(sorted(by_detector))}")
    print(f"  All sequences ({len(all_sequences)}):")

    for stem in sorted(by_detector):
        files_for_stem = by_detector[stem]
        seqs_with_det  = {f.parts[-3] for f in files_for_stem if f.parts[-3] in all_sequences}

        print()
        print("-" * 72)
        print(f"  Detector: {stem}")
        print("-" * 72)
        header = f"  {'Sequence':<20} {'Role':<10} {'Frames':>7} {'Dets':>9}  GT"
        print(header)
        print("  " + "-" * (len(header) - 2))

        for s in all_sequences:
            role = roles.get(s, "?")
            gt_file = DATASET_DIR / s / "gt" / "gt.txt"
            gt_mark = "OK " if gt_file.exists() else "MISS"
            det_path = RESULTS_DIR / s / "det" / f"det_{stem}.txt"
            if det_path.exists():
                nf, nd = _count_det_file(det_path)
                print(f"  {s:<20} {role:<10} {nf:>7} {nd:>9}  {gt_mark}")
            else:
                print(f"  {s:<20} {role:<10} {'—':>7} {'—':>9}  {gt_mark}   [no det]")

        print(f"\n  sequences covered: {len(seqs_with_det)}/{len(all_sequences)}")


if __name__ == "__main__":
    main()
