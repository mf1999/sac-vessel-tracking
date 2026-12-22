"""
select_boxmot.py
----------------
Select one trial of a BoxMOT 26 study of the objective J on val, with the rule of the TrackTrack
studies (select_unlocked.py):

1. Candidates: the complete trials with train J <= best train J + 2 (no 1e6 penalty).
2. Result: the lowest val IDSW + ID reuse. On a tie, the highest val mean occlusion-aware HOTA,
   then the lowest train J, then the lowest trial number.
3. The result replaces trial 0 (the start of the J study) only if its val J is lower and its
   train J is not higher. Otherwise trial 0 is selected.

Val J uses the FN and FP of trial 0 on val as the reference. The script loads only the val role.

    python scripts/tuning/select_boxmot.py NAME [NAME ...] [--workers 4]

Output: results/optuna/<study stem>_selected.json  {selected_trial, rule_result, start_trial, params,
train (from the trial log), val (computed), candidates}. ``boxmot26_results.py --print-entry NAME``
prints the BOXMOT26_PARAMS entry of the selected trial.
"""
from __future__ import annotations

import argparse
import csv
import importlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import boxmot_lib as bl                       # noqa: E402
from evaluate import j_objective              # noqa: E402

MARGIN = 2.0


def selected_path(name: str) -> Path:
    lib = importlib.import_module(f"{name}_lib")
    stem = bl.study_stem(name, bl.SPLIT_MANIFEST, bl.DETECTOR, bl.REID_KEY if lib.USES_REID else None)
    return bl.OPTUNA_DIR / f"{stem}_selected.json"


def select(name: str, workers: int) -> dict:
    import optuna
    from seq_pool import SeqPool
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    lib = importlib.import_module(f"{name}_lib")
    reid = bl.REID_KEY if lib.USES_REID else None
    stem = bl.study_stem(name, bl.SPLIT_MANIFEST, bl.DETECTOR, reid)
    if json.loads((bl.OPTUNA_DIR / f"{stem}_best_params.json").read_text()).get("objective") != "j":
        sys.exit(f"[ERROR] {stem}: not a study of the objective J")
    rows = {int(r["trial"]): r for r in csv.DictReader((bl.OPTUNA_DIR / f"{stem}_trial_log.csv").open())}
    ok = {t: r for t, r in rows.items() if r["objective"] and float(r["objective"]) < 1e5}
    best = min(float(r["objective"]) for r in ok.values())
    cands = sorted(t for t, r in ok.items() if float(r["objective"]) <= best + MARGIN)
    study = optuna.load_study(study_name=stem, storage=f"sqlite:///{bl.OPTUNA_DIR / f'{stem}.db'}")
    trials = {t.number: t for t in study.trials}
    params = {t: lib.suggest(optuna.trial.FixedTrial(trials[t].params, number=t)) for t in set(cands) | {0}}
    seqs = bl.load_sequences({"val"}, bl.DETECTOR, reid, verbose=False)
    pool = SeqPool(lambda i, p: bl.eval_sequence(name, p, seqs[i], occlusion_aware=True), len(seqs),
                   workers=workers, cost=[s.seq_info["seq_length"] for s in seqs])
    try:
        val = {t: bl.aggregate(pool.map(params[t])) for t in sorted(params)}
    finally:
        pool.close()
    ref = val[0]
    vj = {t: j_objective(v["IDSW"], v["ID_reuse"], v["FN"], v["FP"], ref["FN"], ref["FP"]) for t, v in val.items()}
    tj = {t: float(rows[t]["objective"]) for t in params}
    key = lambda t: (val[t]["IDSW"] + val[t]["ID_reuse"], -val[t]["HOTA_mean"], tj[t], t)
    res = min(cands, key=key)
    sel = res if (vj[res] < vj[0] and tj[res] <= tj[0]) else 0
    tr = lambda t: {k: float(rows[t][k]) for k in ("IDSW", "ID_reuse", "FN", "FP", "HOTA_mean")} | {"J": tj[t]}
    va = lambda t: {k: val[t][k] for k in ("IDSW", "ID_reuse", "FN", "FP", "HOTA_mean")} | {"J": round(vj[t], 4)}
    out = {"study": stem, "rule": "select_boxmot.py docstring", "margin": MARGIN, "selected_trial": sel,
           "rule_result": res, "start_trial": 0, "params": params[sel], "train": tr(sel), "val": va(sel),
           "start": {"train": tr(0), "val": va(0)},
           "candidates": [{"trial": t, "train": tr(t), "val": va(t)} for t in cands]}
    selected_path(name).write_text(json.dumps(out, indent=1))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("trackers", nargs="+")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    if len(a.trackers) > 1:   # SeqPool allows one pool per process: one child for each tracker
        import subprocess
        sys.exit(max(subprocess.run([sys.executable, __file__, n, "--workers", str(a.workers)]).returncode
                     for n in a.trackers))
    for name in a.trackers:
        o = select(name, a.workers)
        v, s = o["val"], o["start"]["val"]
        print(f"{name:<11} candidates {len(o['candidates']):2d}  rule result trial {o['rule_result']:4d}  "
              f"selected trial {o['selected_trial']:4d}  val ids {int(v['IDSW'])}+{int(v['ID_reuse'])} J {v['J']:.2f} "
              f"(start {int(s['IDSW'])}+{int(s['ID_reuse'])} J {s['J']:.2f})  train J {o['train']['J']:.2f} "
              f"(start {o['start']['train']['J']:.2f})", flush=True)


if __name__ == "__main__":
    main()
