"""
tuning_status.py
----------------
Report the live progress of Optuna tuning studies: how far each one is, what its
best objective is so far, and when the whole sweep should finish.

Everything is read from the trial-log CSVs the tuners append to after every
trial, so this works while a study is running, needs no lock, and cannot
interfere with it. A study is "running" when its CSV was touched recently,
"finished" when a ``*_best_params.json`` sits beside it, and "in progress"
otherwise (interrupted, or between trials).

Usage
~~~~~
    python scripts/tuning/tuning_status.py                       # every tracker
    python scripts/tuning/tuning_status.py --tracker bytetrack

``--workers``: the number of studies that run at the same time (for the estimate of the end).
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from datetime import datetime, timedelta
from pathlib import Path

ROOT       = Path(__file__).resolve().parent.parent.parent
OPTUNA_OUT = ROOT / "results" / "optuna"

# A study whose CSV has not grown in this long is not currently running.
STALE_AFTER_S = 300


def _fmt_dur(seconds: float) -> str:
    seconds = max(0, int(seconds))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    if h:
        return f"{h}h{m:02d}m"
    if m:
        return f"{m}m{s:02d}s"
    return f"{s}s"


def _read_study(csv_path: Path, trials_target: int) -> dict:
    stem = csv_path.name[: -len("_trial_log.csv")]
    rows: list[dict] = []
    try:
        with csv_path.open(encoding="utf-8") as fh:
            rows = [r for r in csv.DictReader(fh) if r.get("objective")]
    except OSError:
        pass

    done_json = OPTUNA_OUT / f"{stem}_best_params.json"
    age = time.time() - csv_path.stat().st_mtime

    best_obj = best_trial = None
    idsw = fn = hota = None
    if rows:
        best = min(rows, key=lambda r: float(r["objective"]))
        best_obj   = float(best["objective"])
        best_trial = int(best["trial"])
        idsw, fn   = int(float(best["IDSW"])), int(float(best["FN"]))
        hota       = float(best["HOTA_mean"])

    # Mean of the last 10 trials is a better ETA basis than the whole run: the
    # first trials of a resumed study carry the embedding-cache load with them.
    recent = [float(r["elapsed_s"]) for r in rows[-10:] if r.get("elapsed_s")]
    per_trial = sum(recent) / len(recent) if recent else None

    if done_json.exists():
        state = "done"
    elif age < STALE_AFTER_S:
        state = "running"
    else:
        state = "stopped"

    remaining = max(0, trials_target - len(rows)) if state != "done" else 0
    return {
        "stem": stem, "state": state, "n_trials": len(rows),
        "target": trials_target, "best_obj": best_obj, "best_trial": best_trial,
        "IDSW": idsw, "FN": fn, "HOTA": hota,
        "per_trial": per_trial, "remaining": remaining,
        "eta_s": (per_trial * remaining) if (per_trial and remaining) else 0.0,
        "idle_s": age,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ap.add_argument("--tracker", default=None,
                    help="Only studies whose filename starts with this tracker "
                         "(e.g. tracktrack). Default: every tracker.")
    ap.add_argument("--trials", type=int, default=300,
                    help="Trials each study targets, for the progress bar and "
                         "ETA (default: 300). A study may early-stop sooner.")
    ap.add_argument("--expect", type=int, default=None,
                    help="Total studies the sweep will run. Studies not started "
                         "yet are counted into the sweep ETA.")
    ap.add_argument("--workers", type=int, default=1,
                    help="Studies the sweep driver runs at once (default: 1). "
                         "a sweep driver may run several at once; pass the same "
                         "number here or the sweep ETA reads as if the arms ran "
                         "one after another.")
    args = ap.parse_args()

    pattern = f"{args.tracker}_*_trial_log.csv" if args.tracker else "*_trial_log.csv"
    studies = [_read_study(p, args.trials) for p in sorted(OPTUNA_OUT.glob(pattern))]
    if not studies:
        print(f"No trial logs matching {pattern} under "
              f"{OPTUNA_OUT.relative_to(ROOT)} — nothing has started yet.")
        return

    n_done    = sum(s["state"] == "done" for s in studies)
    n_running = sum(s["state"] == "running" for s in studies)
    mark      = {"done": "✓", "running": "▶", "stopped": "·"}

    print(f"{'study':<58} {'state':<8} {'trials':>9}  {'best obj':>9}  "
          f"{'IDSW':>5} {'HOTA':>6}  {'ETA':>8}")
    print("-" * 112)
    for s in studies:
        obj  = f"{s['best_obj']:.2f}" if s["best_obj"] is not None else "—"
        hota = f"{s['HOTA']:.3f}" if s["HOTA"] is not None else "—"
        idsw = s["IDSW"] if s["IDSW"] is not None else "—"
        eta  = _fmt_dur(s["eta_s"]) if s["state"] == "running" else (
               "—" if s["state"] == "done" else f"idle {_fmt_dur(s['idle_s'])}")
        print(f"{mark[s['state']]} {s['stem']:<56} {s['state']:<8} "
              f"{s['n_trials']:>4}/{s['target']:<4}  {obj:>9}  {idsw:>5} {hota:>6}  {eta:>8}")

    # Sweep-level ETA: what is left in the running study, plus a full study per
    # arm that has not started, priced at the running study's observed rate.
    rate = next((s["per_trial"] for s in studies
                 if s["state"] == "running" and s["per_trial"]), None)
    if rate is None:
        rate = next((s["per_trial"] for s in reversed(studies) if s["per_trial"]), None)
    running_etas = [s["eta_s"] for s in studies if s["state"] == "running"]
    left_s = sum(running_etas)
    not_started = max(0, (args.expect or len(studies)) - len(studies))
    if rate:
        left_s += not_started * args.trials * rate
    if args.workers > 1:
        # Makespan, not total work: with W workers the sweep cannot finish
        # before its longest running arm does, nor before the remaining work
        # spread over W workers is used up.
        left_s = max(max(running_etas, default=0.0), left_s / args.workers)

    print("-" * 112)
    total = args.expect or len(studies)
    print(f"{n_done}/{total} studies finished, {n_running} running, "
          f"{not_started} not started"
          + (f" · ~{rate:.0f}s/trial" if rate else ""))
    if left_s:
        eta = datetime.now() + timedelta(seconds=left_s)
        print(f"Sweep ETA: {_fmt_dur(left_s)} remaining → about "
              f"{eta.strftime('%a %H:%M')} "
              f"(upper bound — every study may early-stop on --patience)")

    for s in studies:
        if s["state"] == "done":
            body = json.loads((OPTUNA_OUT / f"{s['stem']}_best_params.json").read_text())
            if body.get("inert_params"):
                print(f"  [note] {s['stem']}: inert params "
                      f"{', '.join(body['inert_params'])}")


if __name__ == "__main__":
    main()
