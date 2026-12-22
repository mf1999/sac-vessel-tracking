"""Convert the FVessel V1.0 videos to MOT sequences at 1920 x 1080 for ``tracking/run_fvessel.py``.

Input: the folders Video-01 .. Video-26 of ``01_Video+AIS`` in FVessel_V1.0.zip
(https://huggingface.co/datasets/gy65896/FVessel), each with one video and gt/*_gt_tracking.txt.
FVessel states no licence for its data: do not publish the frames, the videos or the labels.

Output <out>/fvNN/
    img1/%05d.jpg            every decoded frame, scaled from 2560 x 1440 to 1920 x 1080 (0.75), JPEG quality 95
    seqinfo.ini
    gt/gt_1hz.txt            the labels, one label set per second: second s -> s + 1, id + 1, box * 0.75 (the file evaluated)
    gt/gt.txt                the same rows in the frame numbers of the video
    gt/frame_of_second.txt   line s + 1 = video frame (from 1) of the labelled second s

Label row <second> s belongs to video frame ``second_frames()[s]``: the clock of the authors' code (DeepSORVF main.py),
25(s + 1) at 25 fps. It was checked against the labelled videos of the authors, not against a tracker result.

    python scripts/data_prep/convert_fvessel.py --src "FVessel/01_Video+AIS" [--videos 7 14] [--out local_data/fvessel/data]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
SCALE = 0.75


def second_frames(fps: float, n: int) -> list[int]:
    """Video frame (from 1) of each labelled second. The clock adds t = int(1000 / int(fps)) ms for each frame, and
    a label set belongs to the first frame after each full second. 25 fps: 25(s + 1). 24.94 fps: t = 41 ms."""
    t, ms, out = int(1000 / int(fps)), 0, []
    for k in range(1, n + 1):
        ms += t
        if ms >= 1000:
            ms -= 1000
        if ms < t:
            out.append(k)
    return out


def gt_rows(text: str, sec: list[int]) -> tuple[list[str], list[str]]:
    """(rows in video frame numbers, rows in seconds from 1) of a *_gt_tracking.txt file."""
    full, hz = [], []
    for line in text.split():
        p = line.split(",")
        if len(p) < 6:
            continue
        s, i = int(float(p[0])), int(float(p[1]))
        if s >= len(sec):
            sys.exit(f"[ERROR] label second {s} is beyond the end of the video")
        tail = f"{i + 1}," + ",".join(f"{float(v) * SCALE:.2f}" for v in p[2:6]) + ",1,1,1.0"
        full.append(f"{sec[s]},{tail}")
        hz.append(f"{s + 1},{tail}")
    return full, hz


def convert(src: Path, dst: Path) -> None:
    import cv2
    (video,) = src.glob("*.mp4")
    (labels,) = (src / "gt").glob("*_gt_tracking.txt")
    (dst / "img1").mkdir(parents=True, exist_ok=True)
    (dst / "gt").mkdir(exist_ok=True)
    cap = cv2.VideoCapture(str(video))
    w, h, fps = (cap.get(k) for k in (cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT, cv2.CAP_PROP_FPS))
    if (w, h) != (2560, 1440) or not 24 < fps < 25.1:
        sys.exit(f"[ERROR] {video.name}: {w} x {h} at {fps} fps, expected 2560 x 1440 at about 25")
    n = 0
    while True:                                    # sequential decoding: the frame order of the authors' code
        ok, frame = cap.read()
        if not ok:
            break
        n += 1
        cv2.imwrite(str(dst / "img1" / f"{n:05d}.jpg"), cv2.resize(frame, (1920, 1080), interpolation=cv2.INTER_AREA),
                    [cv2.IMWRITE_JPEG_QUALITY, 95])
    cap.release()
    sec = second_frames(fps, n)
    full, hz = gt_rows(labels.read_text(), sec)
    for name, rows in (("frame_of_second", map(str, sec)), ("gt", full), ("gt_1hz", hz)):
        (dst / "gt" / f"{name}.txt").write_text("\n".join(rows) + "\n")
    (dst / "seqinfo.ini").write_text(f"[Sequence]\nname={dst.name}\nimDir=img1\nframeRate=25\nseqLength={n}\n"
                                     f"imWidth=1920\nimHeight=1080\nimExt=.jpg\nsource={video.name}\n\n")
    print(f"{dst.name}: {n} frames, {len(hz)} label rows")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", type=Path, required=True, help="folder that holds Video-01 .. Video-26")
    ap.add_argument("--out", type=Path, default=ROOT / "local_data" / "fvessel" / "data")
    ap.add_argument("--videos", type=int, nargs="+", default=list(range(1, 27)), help="video numbers (default: all 26)")
    a = ap.parse_args()
    for v in a.videos:
        convert(a.src / f"Video-{v:02d}", a.out / f"fv{v:02d}")
