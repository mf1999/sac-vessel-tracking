"""
run_bytetrack.py
----------------
Run ByteTrack (BoxMOT) with its tuned parameters on the committed boxes, and evaluate it.

    python scripts/tracking/run_bytetrack.py [--seq ovl1_0005] [--roles test] [--out-root DIR]

Output: ``results/<seq>/tracks/bytetrack__RFDETRLargeVesselMega.txt``. The shared code is
in ``scripts/boxmot_lib.py``, the search space in ``scripts/bytetrack_lib.py`` and the parameters in ``scripts/tracker_params.py``.
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import bytetrack_lib as lib  # noqa: E402
from boxmot_lib import run_main  # noqa: E402

if __name__ == "__main__":
    run_main(lib)
