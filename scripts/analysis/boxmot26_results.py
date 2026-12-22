"""
boxmot26_results.py
-------------------
Train and val results of the BoxMOT 26 trackers: upstream defaults against tuned params.

    python scripts/analysis/boxmot26_results.py [NAME ...] [--workers 3]
    python scripts/analysis/boxmot26_results.py --print-entry NAME

Default trackers: each tracker with an entry in ``BOXMOT26_PARAMS``.
Rows: tracker x {defaults, tuned} x {train, val} of the split (test is not used).
Aggregation is ``boxmot_lib.aggregate``, the same as in the tuner: IDSW, FN and FP are sums,
MOTA, IDF1 and HOTA are means over the sequences. Nothing is written to ``results/``.

Self-check (exit code 1 on a mismatch), against the trial log of the study:
    defaults, train  ==  trial 0     (IDSW, FN, FP)
    tuned,    train  ==  best trial, or the trial of <stem>_selected.json (select_boxmot.py)  (IDSW, FN, FP)
Trial 0 is the upstream defaults in a study of the objective ``idsw_fn``. The FN baseline of boosttrack
and occluboost differs, but it changes only the objective, not these rows.
A study of the objective J (``boxmot_lib.py --objective j``): trial 0 is the best trial of an earlier
study (``--start``), so only the tuned row is checked, on IDSW, ID_reuse, FN and FP, and every row
uses the occlusion-aware evaluation, as the study did.

``--print-entry NAME`` prints the literal ``BOXMOT26_PARAMS`` entry of a finished study.
Paste it into ``scripts/tracker_params.py``. Steps for a new tracker:
    1. python scripts/analysis/boxmot26_results.py --print-entry NAME   (paste the entry)
    2. python scripts/tracking/run_NAME.py [--use-cached-embeddings] --all --no-eval
    3. python scripts/analysis/boxmot26_results.py NAME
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

import boxmot_lib as bl  # noqa: E402

SPLITS = ("train", "val")
KEYS = ("IDSW", "FN", "FP")


def _lib(name: str):
    return importlib.import_module(f"{name}_lib")


def _files(name: str, reid: str | None) -> tuple[Path, Path]:
    stem = bl.study_stem(name, bl.SPLIT_MANIFEST, bl.DETECTOR, reid)
    return bl.OPTUNA_DIR / f"{stem}_trial_log.csv", bl.OPTUNA_DIR / f"{stem}_best_params.json"


def _selected(js: Path) -> dict | None:
    """The val selection of a J study (select_boxmot.py), when it exists."""
    f = js.with_name(js.name.replace("_best_params.json", "_selected.json"))
    return json.loads(f.read_text()) if f.is_file() else None


def _is_j(js: Path) -> bool:
    """True for a study of the objective J (its best-params file says so)."""
    return json.loads(js.read_text()).get("objective") == "j"


def print_entry(name: str) -> None:
    lib = _lib(name)
    reid = bl.REID_KEY if lib.USES_REID else None
    _, js = _files(name, reid)
    study = json.loads(js.read_text())
    sel = _selected(js)
    if sel:          # the trial chosen on val (select_boxmot.py) replaces the best train trial
        t = sel["train"]
        study = {**study, "best_trial": sel["selected_trial"], "best_objective": t["J"], "params": sel["params"],
                 **{k: int(t[k]) for k in ("IDSW", "ID_reuse", "FN", "FP")}}
    up = lib.DEFAULTS
    print(f"    # {name}: study {js.stem[:-len('_best_params')]}")
    if _is_j(js):
        print(f"    # objective J, trial 0 = the best trial of the study of the objective idsw_fn")
        print(f"    # {study['n_trials']} trials, {'trial selected on val' if sel else 'best trial'} {study['best_trial']}, objective {study['best_objective']:.2f} "
              f"(IDSW {study['IDSW']}, ID_reuse {study['ID_reuse']}, FN {study['FN']}, FP {study['FP']}, train, occlusion-aware)")
    else:
        print(f"    # {study['n_trials']} trials, best trial {study['best_trial']}, "
              f"objective {study['best_objective']:.2f} (IDSW {study['IDSW']}, FN {study['FN']}, train)")
    print(f'    ("{bl.DETECTOR}", "{reid or "none"}"): {{')
    for k in sorted(up):
        v = study["params"][k]
        print(f'            "{k}":'.ljust(53) + f"{v!r},".ljust(26) + f"# {up[k]!r}")
    print("    },")


def evaluate(name: str, workers: int) -> dict:
    """Aggregates of {defaults, tuned} x {train, val} for one tracker."""
    import tracker_params
    from dataset_splits import load_roles
    from seq_pool import SeqPool
    lib = _lib(name)
    reid = bl.REID_KEY if lib.USES_REID else None
    seqs = bl.load_sequences(set(SPLITS), bl.DETECTOR, reid, verbose=False)
    role_of = load_roles(bl.SPLIT_MANIFEST)
    tuned = getattr(tracker_params, f"{name}_params_for")(
        detector=bl.DETECTOR, **({"reid": reid} if reid else {}))
    occ = _is_j(_files(name, reid)[1])
    pool = SeqPool(lambda i, p: bl.eval_sequence(name, p, seqs[i], occlusion_aware=occ), len(seqs), workers=workers,
                   cost=[s.seq_info["seq_length"] for s in seqs])
    out = {}
    try:
        for label, params in (("defaults", lib.DEFAULTS), ("tuned", tuned)):
            per = pool.map(params)
            for split in SPLITS:
                out[(label, split)] = bl.aggregate([m for s, m in zip(seqs, per) if role_of[s.name] == split])
                out[(label, split)]["n_seqs"] = sum(role_of[s.name] == split for s in seqs)
    finally:
        pool.close()
    return out


def self_check(name: str, res: dict) -> list[str]:
    lib = _lib(name)
    csv_path, js = _files(name, bl.REID_KEY if lib.USES_REID else None)
    sel = _selected(js)
    best = sel["selected_trial"] if sel else json.loads(js.read_text())["best_trial"]
    with csv_path.open(encoding="utf-8") as f:
        rows = {int(r["trial"]): r for r in csv.DictReader(f)}
    errors = []
    j = _is_j(js)
    for label, trial in ((("tuned", best),) if j else (("defaults", 0), ("tuned", best))):
        for k in KEYS + (("ID_reuse",) if j else ()):
            got, want = int(res[(label, "train")][k]), int(rows[trial][k])
            if got != want:
                errors.append(f"{name} {label} train {k}: {got} != trial {trial} {want}")
    return errors


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("trackers", nargs="*", help="Tracker names (default: all with a table entry).")
    ap.add_argument("--workers", type=int, default=3, help="Sequence processes (default 3).")
    ap.add_argument("--body", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--print-entry", metavar="NAME", help="Print the BOXMOT26_PARAMS entry and exit.")
    args = ap.parse_args()
    if args.print_entry:
        return print_entry(args.print_entry)

    from tracker_params import BOXMOT26_PARAMS
    names = args.trackers or [n for n, e in BOXMOT26_PARAMS.items() if e]
    header = ("| Tracker | Params | Role | Seqs | IDSW | ID reuse | FN | FP | MOTA | IDF1 | HOTA | Trials |\n"
              "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    if len(names) > 1:   # SeqPool allows one pool per process: one child for each tracker
        import subprocess
        print(header, flush=True)
        failed = [n for n in names if subprocess.run(
            [sys.executable, __file__, n, "--workers", str(args.workers), "--body"]).returncode]
        print()
        if failed:
            sys.exit(f"SELF-CHECK FAILED for: {', '.join(failed)}")
        print(f"Self-check passed for {len(names)} trackers (defaults = trial 0 [objective idsw_fn only], tuned = best trial, train).")
        return
    name = names[0]
    lib = _lib(name)
    _, js = _files(name, bl.REID_KEY if lib.USES_REID else None)
    n_trials = json.loads(js.read_text())["n_trials"]
    res = evaluate(name, args.workers)
    errors = self_check(name, res)
    if not args.body:
        print(header, flush=True)
    for label in ("defaults", "tuned"):
        for split in SPLITS:
            a = res[(label, split)]
            print(f"| {name} | {label} | {split} | {a['n_seqs']} | {int(a['IDSW'])} | {int(a['ID_reuse'])} | {int(a['FN'])} "
                  f"| {int(a['FP'])} | {a['MOTA_mean']:.4f} | {a['IDF1_mean']:.4f} "
                  f"| {a['HOTA_mean']:.4f} | {n_trials if (label, split) == ('tuned', 'train') else ''} |",
                  flush=True)
    if errors:
        print("\n".join(f"SELF-CHECK FAILED: {e}" for e in errors), file=sys.stderr)
        sys.exit(1)
    if not args.body:
        print(f"\nSelf-check passed for {name}.")


if __name__ == "__main__":
    main()
