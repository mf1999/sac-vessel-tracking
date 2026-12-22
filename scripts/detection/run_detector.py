"""
run_detector.py
---------------
Run the detector on each frame of the dataset and write one MOT file for each sequence:
``results/<seq>/det/det_<model>.txt`` with the rows ``frame,-1,x,y,w,h,conf,-1,-1,-1``.

    python scripts/detection/run_detector.py --model RFDETRLargeVesselMega.pth [--seq ovl1_0005] [--skip-existing]

``--model`` is a file of ``weights/`` or a full path (README.md, "Models"). The file extension selects the backend
(``scripts/detection/detectors/``); this repository has one, RF-DETR (``.pth``). The committed boxes have a confidence of
at least 0.25 (``--conf``). The frame number of a row is the number in the name of the image file.

``--dataset-dir`` and ``--results-dir`` run the detector on another dataset (``results/fvessel/README.md``).
``detect_cache_check.py`` compares a new run with the committed boxes.
"""

from __future__ import annotations

import argparse
import sys
import time
from dataclasses import dataclass
from pathlib import Path

ROOT    = Path(__file__).resolve().parent.parent.parent
WEIGHTS = ROOT / "weights"
DATASET = ROOT / "MOTdataset"
RESULTS = ROOT / "results"

sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "scripts" / "detection"))

from detectors import build_for_weights, all_extensions  # noqa: E402


DEFAULT_CONF = 0.25


def _discover_weights() -> list[Path]:
    if not WEIGHTS.is_dir():
        return []
    paths: set[Path] = set()
    for ext in all_extensions():
        paths.update(p for p in WEIGHTS.glob(f"*{ext}") if p.is_file())
    return sorted(paths)


def _resolve_model(requested: str | None, available: list[Path]) -> Path:
    if requested:
        candidate = Path(requested)
        if not candidate.is_absolute():
            candidate = WEIGHTS / requested
        if not candidate.exists():
            sys.exit(
                f"[ERROR] Model not found: {candidate}\n"
                f"        Available weights: {', '.join(p.name for p in available) or '(none)'}"
            )
        return candidate

    if not available:
        sys.exit(f"[ERROR] No weights found under {WEIGHTS.relative_to(ROOT)}/.")

    if len(available) == 1:
        print(f"  Using the only available model: {available[0].name}")
        return available[0]

    print("\nAvailable detector weights:")
    for i, p in enumerate(available, 1):
        size_mb = p.stat().st_size / (1024 * 1024)
        print(f"  {i:2d}. {p.name:<30} {size_mb:6.1f} MB")

    while True:
        try:
            choice = int(input(f"Select model (1–{len(available)}): ").strip())
            if 1 <= choice <= len(available):
                return available[choice - 1]
        except ValueError:
            pass
        print(f"  Enter a number between 1 and {len(available)}.")


def _discover_sequences(requested: str | None) -> list[Path]:
    if requested:
        seq_dir = DATASET / requested
        if not seq_dir.is_dir():
            sys.exit(f"[ERROR] Sequence not found: {seq_dir}")
        return [seq_dir]
    if not DATASET.is_dir():
        sys.exit(f"[ERROR] Dataset dir not found: {DATASET}")
    return sorted(d for d in DATASET.iterdir()
                  if d.is_dir() and (d / "img1").is_dir())


def _format_eta(seconds: float) -> str:
    seconds = max(0, int(seconds))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    if h:
        return f"{h}h{m:02d}m{s:02d}s"
    if m:
        return f"{m}m{s:02d}s"
    return f"{s}s"


@dataclass
class Progress:
    """Cumulative-rate tracker shared across all sequences in one run."""
    total_frames: int
    t_start: float
    done_frames: int = 0
    _last_print: float = 0.0

    def overall_rate(self) -> float:
        elapsed = time.perf_counter() - self.t_start
        return self.done_frames / elapsed if elapsed > 0 else 0.0

    def overall_eta_s(self) -> float:
        rate = self.overall_rate()
        remaining = self.total_frames - self.done_frames
        return remaining / rate if rate > 0 else 0.0

    def should_print(self, *, throttle_s: float = 2.0) -> bool:
        now = time.perf_counter()
        if now - self._last_print >= throttle_s:
            self._last_print = now
            return True
        return False


def _run_on_sequence(
    detector,
    seq_dir: Path,
    output_file: Path,
    progress: Progress,
) -> int:
    """Run the detector on every frame in seq_dir/img1; write one MOT file."""
    img_dir = seq_dir / "img1"
    image_paths = sorted(img_dir.glob("*.jpg")) + sorted(img_dir.glob("*.png"))
    if not image_paths:
        print(f"  [WARN] no images in {img_dir}")
        return 0

    n_frames = len(image_paths)
    t_seq_start = time.perf_counter()

    lines: list[str] = []
    for i, img_path in enumerate(image_paths, 1):
        # Image filename stem is the GLOBAL frame number.
        frame_idx = int(img_path.stem)
        for (x, y, w, h, conf) in detector.detect(img_path):
            lines.append(
                f"{frame_idx},-1,{x:.2f},{y:.2f},{w:.2f},{h:.2f},{conf:.4f},-1,-1,-1"
            )

        progress.done_frames += 1
        if i == n_frames or progress.should_print():
            seq_rate = i / (time.perf_counter() - t_seq_start)
            print(
                f"    frame {i:>5d}/{n_frames}  "
                f"{seq_rate:5.1f} fps  "
                f"overall {progress.done_frames}/{progress.total_frames}  "
                f"ETA {_format_eta(progress.overall_eta_s())}",
                flush=True,
            )

    output_file.parent.mkdir(parents=True, exist_ok=True)
    # Write-then-rename, so a crash never leaves a truncated file that
    # --skip-existing would then accept as finished.
    tmp = output_file.with_suffix(".txt.tmp")
    tmp.write_text("\n".join(lines))
    tmp.replace(output_file)
    return len(lines)


def main() -> None:
    global DATASET, RESULTS

    ap = argparse.ArgumentParser(
        description="Run a detector over every sequence and cache MOT-format detections."
    )
    ap.add_argument("--model", default=None,
                    help="Weights filename under weights/ or full path (omit for interactive).")
    ap.add_argument("--seq", default=None,
                    help="Run on a single sequence only (default: all).")
    ap.add_argument("--conf", type=float, default=DEFAULT_CONF,
                    help=f"Confidence threshold (default: {DEFAULT_CONF}).")
    ap.add_argument("--dataset-dir", type=Path, default=DATASET,
                    help=f"MOT-format dataset root to run over (default: {DATASET}).")
    ap.add_argument("--results-dir", type=Path, default=RESULTS,
                    help=f"Root of the <seq>/det output folders (default: {RESULTS}).")
    ap.add_argument("--out-stem", default=None, metavar="STEM",
                    help="Write det_<STEM>.txt, not det_<model>.txt (the committed files then stay as they are).")
    ap.add_argument("--skip-existing", action="store_true",
                    help="Skip every sequence whose output file already exists, so an "
                         "interrupted run resumes where it stopped.")
    args = ap.parse_args()

    DATASET, RESULTS = args.dataset_dir, args.results_dir

    available  = _discover_weights()
    model_path = _resolve_model(args.model, available)
    sequences  = _discover_sequences(args.seq)
    stem       = args.out_stem or model_path.stem
    out_name   = f"det_{stem}.txt"
    if args.skip_existing:
        done = [s for s in sequences if (RESULTS / s.name / "det" / out_name).is_file()]
        if done:
            print(f"  --skip-existing: {len(done)} sequence(s) already cached, skipped")
        sequences = [s for s in sequences if s not in done]

    detector   = build_for_weights(model_path, args.conf)

    seq_frame_counts = {
        seq_dir.name: len(sorted((seq_dir / "img1").glob("*.jpg")) +
                           sorted((seq_dir / "img1").glob("*.png")))
        for seq_dir in sequences
    }
    total_frames = sum(seq_frame_counts.values())

    print()
    print("=" * 72)
    print(f"  Detector    : {model_path.name}  ({type(detector).__name__})")
    print(f"  Conf thresh : {args.conf}")
    print(f"  Output file : {RESULTS}/<seq>/det/{out_name}")
    print(f"  Sequences   : {len(sequences)}")
    print(f"  Total frames: {total_frames}")
    print("=" * 72)

    progress = Progress(total_frames=total_frames, t_start=time.perf_counter())
    total_dets = 0
    for seq_dir in sequences:
        out_file = RESULTS / seq_dir.name / "det" / out_name
        n_frames = seq_frame_counts[seq_dir.name]
        print(f"  [{seq_dir.name}]  {n_frames} frames")
        n = _run_on_sequence(detector, seq_dir, out_file, progress)
        print(f"  [{seq_dir.name}]  {n} detections → {out_file}")
        total_dets += n

    elapsed = time.perf_counter() - progress.t_start
    print()
    print(f"  Done — {total_dets} detections written across {len(sequences)} sequence(s) "
          f"in {_format_eta(elapsed)}.")


if __name__ == "__main__":
    main()
