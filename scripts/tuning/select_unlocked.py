"""
select_unlocked.py
------------------
Select one trial of a study of tune_unlocked.py on the val sequences. Then evaluate the
selected trial on test and write its tracks for every sequence.

Selection rule
~~~~~~~~~~~~~~
1. Candidates: the complete trials with train J <= best train J + 2 (``--margin``). A trial with
   the penalty 1e6 is not a candidate.
2. Result: the lowest val IDSW + ID reuse. On a tie, the highest val mean occlusion-aware HOTA.
   On a tie, the lowest train J. On a tie, the lowest trial number.
The selection does not use a test sequence.

``--trial N`` writes trial N instead of the result of the rule and records it as ``fixed_trial`` in
``selected.json``. The script still computes and stores the val ranking.

Metrics
~~~~~~~
Each role (train, val, test) gets IDSW, ID reuse, FN, FP (occlusion-aware), the mean
occlusion-aware HOTA, and J. J on train uses the reference of the study (FN_ref, FP_ref). J on
val and on test uses the FN and FP of trial 0 on the same role, because the train reference does
not apply to other sequences. The script runs trial 0 on all sequences for that reference and
writes its metrics as ``reference_trial0``.

Outputs (in ``--out-dir``, the study directory)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
    val_cache.json   the val metrics of trial 0 and of each candidate. A new run evaluates only
                     the trials that are not in it, so a re-run is fast.
    selected.json    the rule, the candidates, the selected trial (number, Optuna parameters,
                     params dict) and its train / val / test metrics. When it already holds the
                     selected trial, the script does not evaluate test again.
    tracks/<seq>/tracktrack__<detector>__<reid>__<label>.txt
                     the tracks of the selected trial on every sequence (label ``unlocked`` or
                     ``edge-uncert-unlocked``; ``uncert-unlocked`` or ``edge-unlocked`` for a study with
                     ``--mod-off``: ``tune_unlocked.label_of``).

The script reads the study inputs from ``study_header.json`` and ``seqinfo.json``. ``--root``
replaces the root of the header (another machine).

Usage
~~~~~
    python scripts/tuning/select_unlocked.py --out-dir local_data/unlocked_studies/tt__RFDETR__real --workers 4
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import optuna

import tune_unlocked as tu

RULE = ("candidates: complete trials with train J <= best train J + margin; result: lowest val IDSW + ID_reuse, "
        "then highest val mean occlusion-aware HOTA, then lowest train J, then lowest trial number; test is not used")


def _sha(params: dict) -> str:
    return hashlib.sha1(json.dumps(params, sort_keys=True).encode()).hexdigest()[:12]


def _with_j(agg: dict, ref: dict) -> dict:
    return {**agg, "J": tu.j_objective(agg["IDSW"], agg["ID_reuse"], agg["FN"], agg["FP"], ref["FN"], ref["FP"])}


def main() -> None:
    ap = argparse.ArgumentParser(description="Select a trial of a study on val (module docstring)")
    ap.add_argument("--out-dir", type=Path, required=True, help="The study directory of tune_unlocked.py.")
    ap.add_argument("--root", type=Path, default=None, help="Data tree (default: the root in study_header.json).")
    ap.add_argument("--split-manifest", type=Path, default=None, help=f"Default: <root>/{tu.MANIFEST}.")
    ap.add_argument("--margin", type=float, default=2.0)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--trial", type=int, default=None,
                    help="Write this trial instead of the result of the rule.")
    args = ap.parse_args()
    out = args.out_dir.resolve()
    hdr = json.loads((out / "study_header.json").read_text())
    args.root = args.root or Path(hdr["root"])
    args.detector = hdr["detector"]
    root, detector, manifest = tu.resolve_inputs(args)
    tracker, reid = hdr["tracker"], hdr["reid"]

    study = optuna.load_study(study_name=hdr["study"], storage=f"sqlite:///{out / 'study.db'}")
    complete = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE and t.value < tu.PENALTY]
    trial0 = next(t for t in complete if t.number == 0)
    best = min(t.value for t in complete)
    cands = [t for t in complete if t.value <= best + args.margin]
    print(f"{hdr['study']}: {len(complete)} complete trials, best train J {best:.3f}, "
          f"{len(cands)} candidates (J <= best + {args.margin})")

    seqs = tu.load_sequences(root, detector, manifest, json.loads((out / "seqinfo.json").read_text()),
                             {"train", "val", "test"}, second=tracker == "ue")
    if [s.name for s in seqs if s.role == "train"] != hdr["train_sequences"]:
        sys.exit("[ERROR] the train sequences of the manifest are not the train sequences of the study")
    tu.check_reid_label(seqs, reid)
    tu.start_pool(seqs, args.workers)
    names = {r: {s.name for s in seqs if s.role == r} for r in ("train", "val", "test")}

    cache_path = out / "val_cache.json"
    cache = json.loads(cache_path.read_text()) if cache_path.exists() else {}
    for t in [trial0] + [t for t in cands if t.number != 0]:
        p = t.user_attrs["params"]
        if cache.get(str(t.number), {}).get("sha") != _sha(p):
            cache[str(t.number)] = {"sha": _sha(p), **tu.totals(tu.run(p, names["val"]))}
            cache_path.write_text(json.dumps(cache, indent=1))
        v = cache[str(t.number)]
        print(f"  val trial {t.number:4d}  train J {t.value:8.3f}  IDSW+reuse {v['IDSW'] + v['ID_reuse']:3d}  "
              f"OA HOTA {v['HOTA_mean']:.4f}")

    def key(t):
        v = cache[str(t.number)]
        return (v["IDSW"] + v["ID_reuse"], -v["HOTA_mean"], t.value, t.number)
    ranked = sorted(cands, key=key)
    sel = ranked[0]
    if args.trial is not None:
        sel = next((t for t in complete if t.number == args.trial), None)
        if sel is None:
            sys.exit(f"[ERROR] trial {args.trial} is not a complete trial of the study")
        print(f"the rule selects trial {ranked[0].number}, --trial {args.trial} replaces it")
    params = sel.user_attrs["params"]
    print(f"selected trial {sel.number}")

    sel_path = out / "selected.json"
    if sel_path.exists():
        old = json.loads(sel_path.read_text())
        if old.get("rule", RULE) != RULE:       # a study selected with an older rule keeps its selection
            sys.exit(f"[ERROR] {sel_path} was selected with another rule. This script does not select it again.")
        if old["selected_trial"] == sel.number and old["params_sha"] == _sha(params):
            print(f"{sel_path} already holds trial {sel.number}: test is not evaluated again")
            return

    # The selected trial on train, val and test, and its tracks.
    res = tu.run(params, mode="both")
    ref0 = res if sel.number == 0 else tu.run(trial0.user_attrs["params"])
    ref0 = {k: v[0] if isinstance(v, tuple) else v for k, v in ref0.items()}
    metrics, reference = {}, {}
    for role, ns in names.items():
        r0 = tu.totals({n: ref0[n] for n in ns})
        ref = {"FN": study.user_attrs["fn_ref"], "FP": study.user_attrs["fp_ref"]} if role == "train" else r0
        metrics[role] = _with_j(tu.totals({n: res[n][0] for n in ns}), ref)
        reference[role] = _with_j(r0, ref)
    stored = sel.user_attrs["train"]
    if any(stored[k] != metrics["train"][k] for k in ("IDSW", "ID_reuse", "FN", "FP")):
        print(f"[WARN] train metrics differ from the study: study {stored}, now {metrics['train']}")

    fname = f"tracktrack__{detector}__{reid}__{tu.label_of(hdr)}.txt"
    for n, (_, lines) in res.items():
        f = out / "tracks" / n / fname
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(tu.track_text(lines))
    sel_path.write_text(json.dumps({
        "study": hdr["study"], "rule": RULE, "margin": args.margin, "n_complete": len(complete),
        "best_train_J": best, "candidates": [t.number for t in cands],
        "ranking": [[t.number, *key(t)[:2]] for t in ranked[:20]],
        "fixed_trial": args.trial, "selected_trial": sel.number, "params_sha": _sha(params), "optuna_params": sel.params, "params": params,
        "metrics": metrics, "reference_trial0": reference,
        "j_reference": "train: study FN_ref, FP_ref; val, test: trial 0 on the same role",
        "tracks": {"dir": "tracks/<seq>", "file": fname, "n_sequences": len(res)},
    }, indent=1))
    for role in ("train", "val", "test"):
        m = metrics[role]
        print(f"  {role:<5} IDSW {m['IDSW']:3d}  reuse {m['ID_reuse']:3d}  FN {m['FN']:5d}  FP {m['FP']:5d}  "
              f"OA HOTA {m['HOTA_mean']:.4f}  J {m['J']:.3f}")
    print(f"wrote {sel_path} and {len(res)} track files ({fname})")


if __name__ == "__main__":
    main()
