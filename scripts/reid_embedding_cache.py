"""
reid_embedding_cache.py
-----------------------
Compute and cache the ReID embedding of each detection. An embedding depends only on the box, the image and the
checkpoint, and no tracker parameter changes it. So each tracker and each trial of a search reads the same cache.

Cache layout
~~~~~~~~~~~~
    results/reid_embedding_cache/<reid_key>__<detector_stem>/<seq_name>.npz
        one array per frame index (key = str(frame_idx)), shape (n_dets, D);
        plus a "__dim__" scalar array holding D, for constructing correctly
        shaped empty arrays on frames with zero detections.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from seq_io import load_detections  # noqa: E402

CACHE_ROOT = ROOT / "results" / "reid_embedding_cache"

_MODEL_CACHE: dict[str, object] = {}  # reid_weights path (str) -> loaded ReID wrapper


def load_reid(reid_weights: Path, device, half: bool = False):
    """Build the CLIP-ReID model of the BoxMOT fork. ``tracker_params.REID_MODEL_SPECS`` gives its backbone, input
    size and normalization. Returns a holder with ``.model.get_features(boxes, image)``."""
    from types import SimpleNamespace
    from boxmot.reid.clip_reid import ClipReID
    from tracker_params import REID_MODEL_SPECS
    spec = REID_MODEL_SPECS.get(Path(reid_weights).stem)
    return SimpleNamespace(model=ClipReID(reid_weights, device, half=half, spec=spec))


def _get_model(reid_weights: Path, device=None):
    import torch

    key = str(reid_weights)
    if key in _MODEL_CACHE:
        return _MODEL_CACHE[key]
    if device is None:
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    elif isinstance(device, str):
        device = torch.device(device)
    model = load_reid(reid_weights, device)
    _MODEL_CACHE[key] = model
    return model


def compute_embeddings(
    det_file: Path,
    img_dir: Path,
    reid_weights: Path,
    device=None,
) -> tuple[dict[int, np.ndarray], int]:
    """Embeddings of every detection of ``det_file``: ({frame: (n, D) array}, D). A process loads each model once."""
    import cv2

    model = _get_model(reid_weights, device)
    dets_by_frame = load_detections(det_file)

    frame_to_image: dict[int, Path] = {}
    for img_path in sorted(Path(img_dir).glob("*.jpg")) + sorted(Path(img_dir).glob("*.png")):
        try:
            frame_to_image[int(img_path.stem)] = img_path
        except ValueError:
            continue

    embeddings: dict[int, np.ndarray] = {}
    embed_dim = None
    for frame_idx, dets in dets_by_frame.items():
        if len(dets) == 0:
            continue
        img_path = frame_to_image[frame_idx]
        img = cv2.imread(str(img_path))
        feats = model.model.get_features(dets[:, :4], img)
        embeddings[frame_idx] = np.asarray(feats, dtype=np.float32)
        if embed_dim is None:
            embed_dim = feats.shape[1]

    return embeddings, (embed_dim or 0)


def _cache_path(cache_dir: Path, seq_name: str) -> Path:
    return cache_dir / f"{seq_name}.npz"


def load_or_compute_embeddings(
    seq_name: str,
    det_file: Path,
    img_dir: Path,
    reid_weights: Path,
    cache_dir: Path,
    device=None,
) -> tuple[dict[int, np.ndarray], int]:
    """Load a cached embedding set for one sequence, computing + saving it if absent."""
    path = _cache_path(cache_dir, seq_name)
    if path.exists():
        with np.load(path) as data:
            embed_dim = int(data["__dim__"][0])
            embeddings = {int(k): data[k] for k in data.files if k != "__dim__"}
        return embeddings, embed_dim

    embeddings, embed_dim = compute_embeddings(det_file, img_dir, reid_weights, device)
    cache_dir.mkdir(parents=True, exist_ok=True)
    payload = {str(k): v for k, v in embeddings.items()}
    payload["__dim__"] = np.array([embed_dim], dtype=np.int64)
    np.savez_compressed(path, **payload)
    return embeddings, embed_dim


def load_or_compute_for_sequences(
    sequences,  # list of objects with .name, .det_file, .img_dir attributes
    reid_key: str,
    detector_stem: str,
    reid_weights: Path,
    device=None,
    verbose: bool = True,
    cache_root: Path = CACHE_ROOT,
) -> tuple[dict[str, dict[int, np.ndarray]], int]:
    """({sequence: {frame: (n, D) array}}, D). It reads ``<cache_root>/<reid_key>__<detector_stem>/<seq>.npz`` and
    computes and writes a missing file."""
    cache_dir = cache_root / f"{reid_key}__{detector_stem}"
    embeddings_by_seq: dict[str, dict[int, np.ndarray]] = {}
    embed_dim = 0

    for i, seq in enumerate(sequences, 1):
        cached = _cache_path(cache_dir, seq.name).exists()
        t0 = time.perf_counter()
        embeddings, dim = load_or_compute_embeddings(
            seq.name, seq.det_file, seq.img_dir, reid_weights, cache_dir, device,
        )
        embeddings_by_seq[seq.name] = embeddings
        embed_dim = dim or embed_dim
        if verbose:
            tag = "cached" if cached else "computed"
            print(f"    [{i:2d}/{len(sequences)}] {seq.name:<20} {tag:<8} "
                  f"({time.perf_counter() - t0:.1f}s)")

    return embeddings_by_seq, embed_dim
