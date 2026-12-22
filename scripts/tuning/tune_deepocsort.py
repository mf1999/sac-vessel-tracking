"""
tune_deepocsort.py
------------------
The parameter search of Deep OC-SORT (BoxMOT) on the train role: Optuna TPE. ``scripts/tuning/run_boxmot_studies.sh`` gives the
two calls behind the committed parameters. The shared code and the two objectives are in ``scripts/boxmot_lib.py``, and the
search space is in ``scripts/deepocsort_lib.py``. A stopped study resumes (``--n-trials`` is the total). It needs no GPU.
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import deepocsort_lib as lib  # noqa: E402
from boxmot_lib import tune_main  # noqa: E402

if __name__ == "__main__":
    tune_main(lib)
