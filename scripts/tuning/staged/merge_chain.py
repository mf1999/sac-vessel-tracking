#!/usr/bin/env python
"""merge_chain.py <out dir> <stage dir>...

Copy the complete trials of the stage studies, in the given order, into one Optuna study in <out dir>, in the layout
that select_unlocked.py reads (study.db, study_header.json, seqinfo.json). Every stage must have the same tracker,
detector, ReID label, train sequences, J reference (FN_ref, FP_ref) and ``mod_off`` (tune_unlocked.py --mod-off), so
the J values compare. Trial 0 of the merged study is trial 0 of the first stage (the start of the chain). Each trial
keeps its stage and its number there (user attributes "stage", "stage_trial"). The out dir is made again on each call.
The merged header keeps ``label`` and ``mod_off`` of the stages, so select_unlocked.py names the tracks by them.
"""
import json
import shutil
import sys
from pathlib import Path

import optuna

optuna.logging.set_verbosity(optuna.logging.WARNING)
COMPLETE = optuna.trial.TrialState.COMPLETE


def main():
    out, stages = Path(sys.argv[1]), [Path(p) for p in sys.argv[2:]]
    hdrs = [json.loads((d / "study_header.json").read_text()) for d in stages]
    same = ("study", "tracker", "detector", "reid", "train_sequences", "fn_ref", "fp_ref")
    for h, d in zip(hdrs, stages):
        bad = [k for k in same if h[k] != hdrs[0][k]] + (["mod_off"] if h.get("mod_off") != hdrs[0].get("mod_off") else [])
        if bad:
            sys.exit(f"[ERROR] {d} differs from {stages[0]} in {bad}")
    keep = {}
    if (out / "val_cache.json").exists():      # keyed by trial number and params: valid when the stages are the same
        keep = {f: (out / f).read_bytes() for f in ("val_cache.json",)}
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    h0 = hdrs[0]
    study = optuna.create_study(study_name=h0["study"], storage=f"sqlite:///{out / 'study.db'}", direction="minimize")
    study.set_user_attr("ident", {"tracker": h0["tracker"], "detector": h0["detector"], "reid": h0["reid"],
                                  "train_sequences": h0["train_sequences"]})
    study.set_user_attr("fn_ref", h0["fn_ref"])
    study.set_user_attr("fp_ref", h0["fp_ref"])
    counts = []
    for d, h in zip(stages, hdrs):
        src = optuna.load_study(study_name=h["study"], storage=f"sqlite:///{d / 'study.db'}")
        done = sorted((t for t in src.trials if t.state == COMPLETE), key=lambda t: t.number)
        if not counts and (not done or done[0].number != 0):
            sys.exit(f"[ERROR] {d}: trial 0 of the first stage is not complete")
        for t in done:
            study.add_trial(optuna.trial.create_trial(
                params=t.params, distributions=t.distributions, value=t.value,
                user_attrs={**t.user_attrs, "stage": d.name, "stage_trial": t.number}))
        best = min(done, key=lambda t: (t.value, t.number))
        counts.append({"stage": d.name, "dir": str(d), "search": h.get("search"), "seed": h["seed"],
                       "complete": len(done), "best_trial": best.number, "best_J": best.value,
                       "trial0_J": done[0].value, "trial0_source": h["trial0_source"]})
    shutil.copy(stages[0] / "seqinfo.json", out / "seqinfo.json")
    (out / "study_header.json").write_text(json.dumps({
        **{k: h0[k] for k in ("study", "tracker", "label", "detector", "reid", "root", "manifest", "embeddings",
                              "estimator_dir", "train_sequences", "objective", "fn_ref", "fp_ref", "penalty")},
        **({"mod_off": h0["mod_off"]} if h0.get("mod_off") else {}),
        "merged_from": counts, "trials": len(study.trials), "storage": "study.db",
        "note": "merged by merge_chain.py from the stage studies of a staged search; trial 0 = the start of the chain",
    }, indent=1))
    for f, b in keep.items():
        (out / f).write_bytes(b)
    for c in counts:
        print(f"  {c['stage']:<12} {c['complete']:5d} trials  start J {c['trial0_J']:8.3f}  best J {c['best_J']:8.3f} (trial {c['best_trial']})")
    print(f"merged {len(study.trials)} trials into {out}")


if __name__ == "__main__":
    main()
