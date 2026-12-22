#!/usr/bin/env python
"""
precompute_detection_embeddings.py
----------------------------------
Compute the ReID embedding of each detection box, once for each (ReID model, box set) pair:
``results/reid_embedding_cache/<reid>__<detector>/<seq>.npz``. The trackers and the searches read only this cache.
A sequence with a cache file is skipped. The script needs a GPU and the ReID weights (README.md, "Models").

    # both ReID models on the RF-DETR boxes: what the main comparison needs
    python scripts/reid/precompute_detection_embeddings.py --detector RFDETRLargeVesselMega
    # and on the GT boxes, for the controlled inputs
    python scripts/reid/precompute_detection_embeddings.py --detector RFDETRLargeVesselMega GT

``--dataset-dir`` and ``--results-dir`` name another dataset and the folder of its ``<seq>/det/`` files. The cache then
goes to ``<results-dir>/reid_embedding_cache/`` (``results/fvessel/README.md``).
"""

from __future__ import annotations

import argparse
import sys
import time
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
RESULTS = ROOT / "results"
DATASET = ROOT / "MOTdataset"

sys.path.insert(0, str(ROOT / "scripts"))
from reid_embedding_cache import load_or_compute_for_sequences             # noqa: E402
from reid_staging import stage_reid_weights                                 # noqa: E402
from tracker_params import REID_STAGE_STEMS, REID_WEIGHTS                   # noqa: E402


@dataclass
class Seq:
    name: str
    det_file: Path
    img_dir: Path


def _sequences(detector_stem: str, wanted: list[str] | None, dataset: Path, results: Path) -> list[Seq]:
    det_filename = f"det_{detector_stem}.txt"
    names = sorted(d.name for d in dataset.iterdir() if d.is_dir())
    if wanted:
        missing = sorted(set(wanted) - set(names))
        if missing:
            sys.exit(f"[ERROR] unknown sequence(s): {', '.join(missing)}")
        names = [n for n in names if n in wanted]

    out: list[Seq] = []
    for name in names:
        det_file = results / name / "det" / det_filename
        if not det_file.exists():
            print(f"  [SKIP] {name}: no {det_filename}")
            continue
        out.append(Seq(name=name, det_file=det_file, img_dir=dataset / name / "img1"))
    return out


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--reid", nargs="+", default=["all"],
                        help=f"ReID key(s), or 'all' (default): {', '.join(REID_WEIGHTS)}")
    parser.add_argument("--detector", nargs="+", required=True,
                        help="Box set(s): RFDETRLargeVesselMega, GT")
    parser.add_argument("--seq", nargs="+", default=None,
                        help="Sequence name(s) (default: every sequence with a "
                             "detection file for that detector)")
    parser.add_argument("--dataset-dir", type=Path, default=DATASET,
                        help="root of <seq>/img1 (default: MOTdataset)")
    parser.add_argument("--results-dir", type=Path, default=RESULTS,
                        help="root of <seq>/det and of the cache (default: results)")
    args = parser.parse_args()

    reid_keys = list(REID_WEIGHTS) if args.reid == ["all"] else args.reid
    for key in reid_keys:
        if key not in REID_WEIGHTS:
            sys.exit(f"[ERROR] bad --reid {key!r}; choices: {', '.join(REID_WEIGHTS)}")
    cache_root = args.results_dir / "reid_embedding_cache"

    print("=" * 72)
    print("  Detection-box ReID embedding cache")
    print(f"  Cache root : {cache_root}")
    print(f"  ReID       : {', '.join(reid_keys)}")
    print(f"  Detectors  : {', '.join(args.detector)}")
    print("=" * 72)

    t_all = time.perf_counter()
    for key in reid_keys:
        src = REID_WEIGHTS[key]
        if not src.exists():
            print(f"\n[SKIP] --reid {key}: checkpoint missing at "
                  f"{src.relative_to(ROOT)}")
            continue
        weights = stage_reid_weights(src, REID_STAGE_STEMS[key])

        for detector_stem in args.detector:
            seqs = _sequences(detector_stem, args.seq, args.dataset_dir, args.results_dir)
            if not seqs:
                print(f"\n[SKIP] {key} x {detector_stem}: no sequences with a "
                      f"det_{detector_stem}.txt cache")
                continue
            print(f"\n  {key} x {detector_stem}  ({len(seqs)} sequences)")
            t0 = time.perf_counter()
            _, dim = load_or_compute_for_sequences(
                seqs, key, detector_stem, weights, verbose=True, cache_root=cache_root,
            )
            print(f"    -> dim={dim}  {time.perf_counter() - t0:.1f}s  "
                  f"({cache_root / f'{key}__{detector_stem}'})")

    print(f"\nTotal {time.perf_counter() - t_all:.1f}s")


if __name__ == "__main__":
    main()
