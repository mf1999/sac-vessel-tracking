"""
publish_unlocked.py
-------------------
Copy the selected trial of a study into the results: write its entry in
``results/optuna/tracktrack_unlocked_entries.json`` and copy its track files to ``results/<seq>/tracks/``.
Run it after ``select_unlocked.py``. It runs no tracker.

Inputs (each ``--studies`` directory)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
    study_header.json   tracker, reid, root, manifest, patience
    selected.json       selected_trial, params_sha, metrics, params, n_complete, the track file name
    tracks/<seq>/tracktrack__<root STEM>__<reid>__<label>.txt

The name of the data root (the last part of ``root`` in the header, ``<input>__<real|oracle>``) gives the
detector name of the entry: ``GT``, ``RFDETRLargeVesselMega``, or ``GTerr025`` .. ``GTerr200``. Label
``unlocked`` = tt, ``edge-uncert-unlocked`` = ue; a ue study with ``mod_off`` in its header (tune_unlocked.py
``--mod-off``): ``uncert-unlocked`` (edge off) or ``edge-unlocked`` (uncert off).

Entry ``"<detector>|<reid>|<label>"``: ``study`` (the directory name; ``<chain>/merged`` for a staged chain), ``selected_trial``, ``n_trials``
(``n_complete``), ``patience`` (null for a staged chain), ``split`` (the file name of the manifest), ``params_sha``, ``metrics``,
``params``. When the entry exists with the same ``params_sha``, its other fields (notes) stay, in their order.

Outputs
~~~~~~~
Default (safe): the full entries table goes to ``--dest`` (default
``local_data/publish_unlocked/tracktrack_unlocked_entries.json``). The script writes nothing under ``results/``.
It prints, for each entry, the fields that differ from the entries file in the repo, and the number of
track files that are byte-identical to, differ from, or are missing in ``results/``.
``--write``: the same report, then the entries file and the track files in ``results/`` are replaced.

Usage
~~~~~
    python scripts/tuning/publish_unlocked.py --studies local_data/staged/studies/B__GT__oracle/merged
    python scripts/tuning/publish_unlocked.py --studies local_data/staged/studies/B__GT__oracle/merged --write
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

from seq_io import LOCAL_DATA                                                # noqa: E402

ENTRIES = ROOT / "results" / "optuna" / "tracktrack_unlocked_entries.json"
DETECTOR = {"GT": "GT", "RFDETR": "RFDETRLargeVesselMega", "GTerr025": "GTerr025", "GTerr050": "GTerr050",
            "GTerr100": "GTerr100", "GTerr200": "GTerr200"}
LABEL = {"tt": "unlocked", "ue": "edge-uncert-unlocked"}       # as tune_unlocked.LABEL (no import: it loads optuna)
LABEL_MOD_OFF = {"edge": "uncert-unlocked", "uncert": "edge-unlocked"}     # as tune_unlocked.LABEL_MOD_OFF


def entry_of(study: Path) -> tuple[str, dict, dict[Path, Path]]:
    """(entry key, entry, {track file of the study: track file in results/}) of one study directory."""
    hdr = json.loads((study / "study_header.json").read_text())
    sel = json.loads((study / "selected.json").read_text())
    detector = DETECTOR[Path(hdr["root"]).name.split("__")[0]]
    label = LABEL_MOD_OFF[hdr["mod_off"]] if hdr.get("mod_off") else LABEL[hdr["tracker"]]
    key = f"{detector}|{hdr['reid']}|{label}"
    # A staged chain (staged/chain.py): <chain>/merged, no patience.
    name = f"{study.parent.name}/{study.name}" if study.name == "merged" else study.name
    entry = {"study": name, "selected_trial": sel["selected_trial"], "n_trials": sel["n_complete"],
             "patience": hdr.get("patience"), "split": Path(hdr["manifest"]).name, "params_sha": sel["params_sha"],
             "metrics": sel["metrics"], "params": sel["params"]}
    dst_name = f"tracktrack__{detector}__{hdr['reid']}__{label}.txt"
    files = {f: ROOT / "results" / f.parent.name / "tracks" / dst_name
             for f in sorted((study / "tracks").glob(f"*/{sel['tracks']['file']}"))}
    if len(files) != sel["tracks"]["n_sequences"]:
        sys.exit(f"[ERROR] {study}: {len(files)} track files, selected.json says {sel['tracks']['n_sequences']}")
    return key, entry, files


def merged(old: dict | None, new: dict) -> dict:
    """``new``; with the same params_sha, the other fields of ``old`` stay, in the order of ``old``."""
    if not old or old.get("params_sha") != new["params_sha"]:
        return new
    return {**{k: new.get(k, old[k]) for k in old}, **new}


def main() -> None:
    ap = argparse.ArgumentParser(description="Copy the selected trials of studies into results/ (module docstring)")
    ap.add_argument("--studies", type=Path, nargs="+", required=True,
                    help="Study directories with a selected.json.")
    ap.add_argument("--dest", type=Path, default=LOCAL_DATA / "publish_unlocked" / ENTRIES.name,
                    help="Output of the entries table in the safe mode.")
    ap.add_argument("--write", action="store_true",
                    help="Replace the entries file and the track files in results/ (default: report only).")
    args = ap.parse_args()
    table = json.loads(ENTRIES.read_text())
    out = dict(table)
    copies: dict[Path, Path] = {}
    for study in args.studies:
        key, entry, files = entry_of(study.resolve())
        out[key] = merged(table.get(key), entry)
        diff = [k for k in sorted(set(out[key]) | set(table.get(key, {}))) if out[key].get(k) != table.get(key, {}).get(k)]
        same = sum(d.exists() and s.read_bytes() == d.read_bytes() for s, d in files.items())
        missing = sum(not d.exists() for d in files.values())
        print(f"{key:<62} {study.name:<22} trial {entry['selected_trial']:4d}  "
              f"fields that differ: {diff if key in table else 'new entry'}  "
              f"tracks {same} identical, {len(files) - same - missing} differ, {missing} missing")
        copies.update(files)
    text = json.dumps(out, indent=1)
    print(f"entries table: {'identical to' if text == ENTRIES.read_text() else 'differs from'} {ENTRIES.relative_to(ROOT)}")
    if not args.write:
        args.dest.parent.mkdir(parents=True, exist_ok=True)
        args.dest.write_text(text)
        print(f"wrote {args.dest} (results/ unchanged; --write replaces it)")
        return
    for s, d in copies.items():
        d.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(s, d)
        assert d.read_bytes() == s.read_bytes(), d
    ENTRIES.write_text(text)
    print(f"wrote {ENTRIES.relative_to(ROOT)} and {len(copies)} track files")


if __name__ == "__main__":
    main()
