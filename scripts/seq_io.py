"""Shared sequence I/O: read_seqinfo and load_detections, and ``LOCAL_DATA``.

No BoxMOT import.
"""
import configparser
from pathlib import Path

import numpy as np

# The git-ignored data of this machine: study roots, study outputs, caches and check outputs.
LOCAL_DATA = Path(__file__).resolve().parent.parent / "local_data"


def load_detections(det_file: Path) -> dict[int, np.ndarray]:
    """
    Parse a MOT-format detection file.

    Returns
    -------
    dict mapping frame_index (1-based int) →
        float32 array of shape (N, 6): [x1, y1, x2, y2, conf, cls]
    The class column is always 0 (single-class vessel detector).
    """
    by_frame: dict[int, list] = {}
    for raw in det_file.read_text().splitlines():
        line = raw.strip()
        if not line:
            continue
        parts = line.split(",")
        frame = int(parts[0])
        x, y, w, h = float(parts[2]), float(parts[3]), float(parts[4]), float(parts[5])
        conf = float(parts[6])
        x1, y1, x2, y2 = x, y, x + w, y + h
        by_frame.setdefault(frame, []).append([x1, y1, x2, y2, conf, 0.0])

    return {
        f: np.array(dets, dtype=np.float32)
        for f, dets in by_frame.items()
    }


def read_seqinfo(seq_dir: Path) -> dict:
    """
    Parse seqinfo.ini and return a dict with:
        seq_length, frame_rate, im_width, im_height, frame_start

    ``frame_start`` is the global frame number of the first image (derived
    from the image filename stem, e.g. "00628.jpg" → 628).  It is NOT always
    1 — sequences from vid2_* and vid3_* use global timestamps as filenames.
    """
    cfg = configparser.ConfigParser()
    cfg.read(seq_dir / "seqinfo.ini")
    sec = cfg["Sequence"]

    img_dir = seq_dir / sec.get("imDir", "img1")
    images  = sorted(img_dir.glob("*.jpg")) + sorted(img_dir.glob("*.png"))
    frame_start = int(images[0].stem) if images else 1

    return {
        "seq_length":  int(sec.get("seqLength",  "1000")),
        "frame_rate":  int(sec.get("frameRate",  "25")),
        "im_width":    int(sec.get("imWidth",    "1920")),
        "im_height":   int(sec.get("imHeight",   "1080")),
        "frame_start": frame_start,
        "im_width_from_file": "imWidth" in sec,    # False: im_width is the fallback (the edge mod refuses it)
    }
