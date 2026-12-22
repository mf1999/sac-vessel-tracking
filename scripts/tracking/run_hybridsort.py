"""
run_hybridsort.py
-----------------
Run Hybrid-SORT (BoxMOT) with its tuned parameters on the committed boxes and the embedding cache, and evaluate it.

    python scripts/tracking/run_hybridsort.py --use-cached-embeddings [--seq ovl1_0005] [--roles test] [--out-root DIR]

Output: ``results/<seq>/tracks/hybridsort__RFDETRLargeVesselMega__clipreid_sibenikreid418.txt``. The shared code is
in ``scripts/boxmot_lib.py``, the search space in ``scripts/hybridsort_lib.py`` and the parameters in ``scripts/tracker_params.py``.
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import hybridsort_lib as lib  # noqa: E402
from boxmot_lib import run_main  # noqa: E402

if __name__ == "__main__":
    run_main(lib)
