#!/usr/bin/env python
"""chain.py <chain name> --workers N [--base DIR] [--shadow DIR]      (cwd = the repo root)

Run one chain of chains.json (beside this file) to its end: the staged search of the TrackTrack entries with the
modifications (README.md, "How the trackers were tuned"; docs/reproduce.md). A chain is a list of studies of
scripts/tuning/tune_unlocked.py.
Each stage starts from the best train trial of the stage before it (--start <study dir>). Every stage of a chain
uses the same J reference: FN_ref and FP_ref of <base>/studies/ref__<root> (the start configuration of the root, one trial).
After the last stage: merge the stages into <chain>/merged (merge_chain.py) and select on val (select_unlocked.py).
A stage with the file DONE is skipped, so the same command resumes a chain.

Chain kinds (key "kind"):
  ref     one trial of starts/known__<root>.json (beside this file). Its train FN and FP are the J reference of the root.
  ue      stages [name, [groups] or null (all keys), trials, patience, seed]; "start" = starts/<file> (beside this
          file) or studies/<chain> (below --base). Optional "off": "uncert" or "edge" passes --mod-off to every stage.
  tt      a TrackTrack study in <base>/studies/<chain> with the total budget of the ue chain, then select. When the folder
          already holds a study, the chain adds trials to it.

The chains of the published entries: ref__<root>, then B__<root> and tt__<root>. A__RFDETR__real (one search of all keys)
and C__<root> (from the start configuration with both modifications off) were run as well, and val selected B.
The ablation of each modification alone: U__<root> ("off": "edge", uncert only) and E__<root> ("off": "uncert", edge only), B
without the stages of the modification that is off, from studies/ref__<root>, for RFDETR__real, RFDETR__oracle, GT__real, GT__oracle.
Output: <base>/studies/<chain>; each chain needs its ref__<root> chain first.

    python scripts/tuning/staged/chain.py ref__GT__oracle --workers 4
    python scripts/tuning/staged/chain.py B__GT__oracle --workers 4
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent.parent
MANIFEST = "results/dataset_splits/difficulty_split_v11.csv"
PY = sys.executable


def log(msg):
    print(f"{time.strftime('%F %T')} [chain] {msg}", flush=True)


def run(cmd):
    log(" ".join(str(c) for c in cmd))
    rc = subprocess.run([str(c) for c in cmd], stdin=subprocess.DEVNULL).returncode
    if rc:
        log(f"FAILED ({rc})")
        sys.exit(1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("--workers", type=int, required=True)
    ap.add_argument("--base", type=Path, default=ROOT / "local_data" / "staged", help="Folder of studies/.")
    ap.add_argument("--shadow", type=Path, default=ROOT / "local_data" / "shadow",
                    help="Folder of the data roots (scripts/tuning/build_study_root.py).")
    a = ap.parse_args()
    S = a.base
    src = lambda p: (HERE if p.startswith("starts/") else S) / p
    c = json.loads((HERE / "chains.json").read_text())[a.name]
    root = a.shadow / c["root"]
    reid = "oracle" if c["root"].endswith("__oracle") else "clipreid_sibenikreid418"
    out = S / "studies" / a.name
    common = ["--reid", reid, "--root", root, "--split-manifest", MANIFEST, "--workers", a.workers]
    tune = [PY, "scripts/tuning/tune_unlocked.py"]
    select = [PY, "scripts/tuning/select_unlocked.py", "--root", root, "--split-manifest", MANIFEST, "--workers", a.workers]
    if (out / "CHAIN_DONE").exists():
        return log(f"{a.name}: done before")
    if c["kind"] == "ref":
        run(tune + ["--tracker", "ue", "--new-keys", *common, "--patience", 0, "--seed", 42, "--trials", 1,
                    "--start", src(c["start"]), "--out-dir", out])
    elif c["kind"] == "tt":
        run(tune + ["--tracker", "tt", *common, "--patience", 0, "--seed", 42, "--trials", c["trials"], "--out-dir", out])
        run(select + ["--out-dir", out])
    else:
        hdr = json.loads((S / "studies" / f"ref__{c['root']}" / "study_header.json").read_text())
        ref = [hdr["fn_ref"], hdr["fp_ref"]]
        prev, dirs = src(c["start"]), []
        for name, groups, trials, patience, seed in c["stages"]:
            d = out / name
            dirs.append(d)
            if not (d / "DONE").exists():
                run(tune + ["--tracker", "ue", "--new-keys", *common, "--patience", patience, "--seed", seed,
                            "--trials", trials, "--ref", *ref, "--start", prev, "--out-dir", d]
                    + (["--search", *groups] if groups else []) + (["--mod-off", c["off"]] if c.get("off") else []))
                (d / "DONE").write_text(time.strftime("%F %T\n"))
            prev = d
        run([PY, HERE / "merge_chain.py", out / "merged", *dirs])
        run(select + ["--out-dir", out / "merged"])
    (out / "CHAIN_DONE").write_text(time.strftime("%F %T\n"))
    log(f"{a.name}: chain end")


if __name__ == "__main__":
    main()
