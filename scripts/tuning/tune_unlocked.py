"""
tune_unlocked.py
----------------
One Optuna study of TrackTrack, with or without the two modifications of the paper. A study can search every parameter at
once ("unlocked"), or one part of them as a stage of a staged search (``--search``). ``select_unlocked.py`` then selects a
trial on the val sequences.

The two trackers
~~~~~~~~~~~~~~~~
    --tracker tt   TrackTrack: the 16 keys of ``tracktrack_lib.SEARCH_SPACE``, with ``w_iou = 1 - w_cos``.
    --tracker ue   TrackTrack + uncert + edge: the 16 keys of tt and every key of ``uncert``
                   (detector_uncertainty_lib.py) and ``edge`` (edge_reuse_lib.py). Each rule has an on/off switch.

Study rules
~~~~~~~~~~~
- Optuna sees only the train sequences of the split manifest (default ``results/dataset_splits/difficulty_split_v11.csv``;
  its train and val roles equal those of v12).
- The objective is minimized (``evaluate.j_objective``), with FN and FP of the occlusion-aware evaluation:

      J = IDSW + ID_reuse + 0.02 max(0, FN - FN_ref) + 0.02 max(0, FP - FP_ref)
          + 0.001 (FN + FP - FN_ref - FP_ref)

  FN_ref and FP_ref are the train result of trial 0, or the two values of ``--ref``. A resumed study uses the same values.
- Trial 0 is fixed: the configuration ``tt`` or ``ue`` of ``results/optuna/tracktrack_unlocked_trial0.json``, which comes
  from earlier tuning rounds on the same footage, or the configuration of ``--start``. The script checks that each value is
  inside its range.
- TPE sampler (``--seed``, default 42), ``--trials`` (tt 500, ue 1000), ``--patience`` (default 150: stop after this many
  trials without a better J).
- A configuration that ``run_tracktrack`` refuses gets the value 1e6 and does not run.

Search space of ``--tracker ue``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
A parameter is sampled only when its switch is on. Otherwise it is not in the params dict, and the rule is off.

    switch (True/False)    needs             parameters (source of the range)
    -                      -                 the 16 keys of tt (tracktrack_lib.SEARCH_SPACE)
    uncert_enable          -                 unc_kR, unc_w_u, unc_w_u_gate, unc_a_q, unc_u_a, unc_a_hold, unc_mode,
                                             unc_u_react, unc_u_birth, unc_u_g (UNCERT_SEARCH)
    unc_am_enable          uncert_enable     unc_am_q, unc_am_n, unc_am_u (UNCERT_SEARCH)
    unc_mode == "b"        uncert_enable     unc_b_max (UNCERT_SEARCH)
    unc_exit_enable        uncert_enable     unc_exit_frac (UNCERT_SEARCH)
    unc_sr_enable          uncert_enable     unc_sr_u, unc_sr_x, unc_sr_h, unc_sr_reid_guard (UNCERT_SEARCH)
    unc_sr_reid_m2_on      unc_sr_enable     unc_sr_reid_m2
    unc_hid_enable         uncert_enable     unc_hid_kv (UNCERT_V3_SEARCH, log)
    unc_dir_on             uncert_enable     unc_dir_dc (UNCERT_V3_SEARCH)
    unc_nb_on              uncert_enable     unc_nb_u (UNCERT_V3_SEARCH)
    unc_chk_enable         uncert_enable     unc_chk_m (log), unc_chk_n, unc_chk_iou
    unc_chk_live_on        unc_chk_enable    unc_chk_live
    unc_chk_m2_on          unc_chk_enable    unc_chk_m2
    unc_fm_enable          uncert_enable     unc_fm_low (True/False), unc_fm_fit, unc_fm_margin
    unc_y2_dn_on           uncert_enable     unc_y2_dn
    unc_y2_dn_lost_on      uncert_enable     unc_y2_dn_lost
    unc_dup_on             uncert_enable     unc_dup_n, unc_dup_win, unc_dup_in, unc_dup_side, unc_dup_hr, unc_dup_edge
    unc_wu_le_on           uncert_enable     unc_wu_le
    edge_enable            -                 edge_to_rup (log), edge_to_vmin, edge_to_ydn, edge_to_von (EDGE_SEARCH)
    edge_to_yup_on         edge_enable       edge_to_yup
    edge_fh_on             edge_enable       edge_fh_vmax, edge_fh_cov, edge_fh_nmax
    edge_ij_fr_on          edge_enable       edge_ij_fr
    edge_rh_on             edge_enable       edge_rh_nmax
  and with ``--new-keys``:
    edge_to_gmem_on        edge_enable       edge_to_gmem_n
    unc_a_keep_on          unc_a_q > 0       unc_a_keep, unc_a_vy0 (True/False)
    unc_dir_le_on          unc_dir_on        unc_dir_le
    unc_hid_cover_on       unc_hid_enable    unc_hid_cover
    unc_hid_life_on        unc_hid_enable    unc_hid_life

The other ranges are in ``OWN_RANGES`` below. Not searched: ``unc_source`` "est", ``unc_gal_enable`` True, ``unc_hid_ymin`` 0,
``penalty_q``, ``min_box_area``, ``cmc_enabled`` and ``zero_wh_vel_when_lost``.

Options
~~~~~~~
    --new-keys       ue: also search the 11 names of the second table part. Each published ue study uses it.
    --freeze-base    Search only the names of ``--new-keys`` and fix every other name at its value in trial 0.
    --start PATH     Trial 0 comes from PATH. A study directory: its trial with the lowest train J (on a tie, the lowest
                     number). A JSON file: a params dict, or an object with a params dict under ``params`` (an entry of
                     ``tracktrack_unlocked_entries.json``, a ``selected.json``).
    --search G [G…]  ue with ``--new-keys``: search only the names of these key groups. Every other name keeps its value of
                     trial 0, and a name that trial 0 does not have stays off.
    --ref FN FP      FN_ref and FP_ref of J. Give the same values to each study of a chain, so that their J compare.
    --mod-off MOD    ue: keep ``uncert`` or ``edge`` off in trial 0 and in every trial (the ablation of each modification).
                     The label of the tracks is then ``edge-unlocked`` (uncert off) or ``uncert-unlocked`` (edge off).

    group   names
    base    the 16 keys of tt
    core    uncertainty cost, uncertain Kalman update, appearance freeze, narrow-box hold, Lost-track block, start block
    life    state reset at a loss, Lost-track output, exit end, hidden corridor, duplicate end
    match   shape reset, direction block, penalty relief, bottom-edge block, fragment merge, overlap re-check, uncertainty
            veto
    edge    every edge name of the first table part
    new     the 11 names of ``--new-keys``

The options go into ``study_header.json`` and into the study. A resume with other options stops. The chains of the
published configurations are in ``staged/chains.json`` (``staged/chain.py``).

Inputs (``--root``)
~~~~~~~~~~~~~~~~~~~
``--root`` is the repo (default) or a data root of ``build_study_root.py``. The script reads these files from it:

    <root>/<path column of the manifest>/gt/gt.txt, seqinfo.ini, img1/
    <root>/results/<seq>/det/det_<detector>.txt
    <root>/results/reid_embedding_cache/clipreid_sibenikreid418__<detector>/<seq>.npz
    <root>/results/reid_embedding_cache/shipreid2400_sibenikreid418__<detector>/<seq>.npz   (ue)
    <root>/results/uncert/models/estimator_reid.npz                                          (ue)

``--detector`` defaults to the text of ``<root>/STEM``. A missing file stops the script. It computes no embedding, so it
needs no GPU.

``--reid`` is the label of the embeddings (``clipreid_sibenikreid418`` or ``oracle``). A data root keeps the oracle vectors
under the file names of the real caches, a different vector for each identity and ReID model. The script checks the label:
an oracle cache repeats one vector for each identity.

``--seqinfo``: the number of the first frame comes from the image names, so a tree without images needs the ``seqinfo.json``
of a run on a tree with images.

Outputs (``--out-dir``)
~~~~~~~~~~~~~~~~~~~~~~~
    study.db            the Optuna storage (sqlite). The same command resumes the study.
    study_header.json   the study rules, FN_ref and FP_ref, trial 0, the inputs
    study.log           the header and one line for each trial
    trial_log.csv       one row for each trial: the metrics and the Optuna parameters (JSON)
    seqinfo.json        the seq_info of every manifest sequence

Self-check (``--self-check``)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
On every manifest sequence of ``--root``, without a study:
  1. Each value of trial 0 is inside its range, and trial 0 samples no parameter at random.
  2. ue with every switch off writes the tracks of tt byte by byte.
  3. The key groups hold each name of the space exactly once, and a study of one group samples no other name.
  4. ``--mod-off``: no trial samples a name of the modification that is off.
It exits with an error when a check fails.

Usage
~~~~~
    python scripts/tuning/tune_unlocked.py --tracker tt --reid clipreid_sibenikreid418 \\
        --detector RFDETRLargeVesselMega --workers 4 --out-dir local_data/unlocked_studies/tt__RFDETR__real
    python scripts/tuning/tune_unlocked.py --tracker ue --new-keys --reid oracle --root local_data/shadow/GT__oracle \\
        --search edge --start local_data/staged/studies/ref__GT__oracle --ref 173 0 \\
        --workers 4 --out-dir local_data/unlocked_studies/ue_edge__GT__oracle
    python scripts/tuning/tune_unlocked.py --self-check --reid clipreid_sibenikreid418 \\
        --detector RFDETRLargeVesselMega --workers 4
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import optuna

optuna.logging.set_verbosity(optuna.logging.WARNING)

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import detector_uncertainty_lib as dul                                       # noqa: E402
from seq_io import read_seqinfo                                         # noqa: E402
from dataset_splits import load_roles                                        # noqa: E402
from detector_uncertainty_lib import UNCERT_SEARCH, suggest_uncert_v3       # noqa: E402
from edge_reuse_lib import EDGE_NEUTRAL, EDGE_SEARCH, suggest_edge                        # noqa: E402
from evaluate import evaluate_sequence, j_objective                         # noqa: E402
from seq_pool import SeqPool                                                 # noqa: E402
from tracktrack_lib import (                                                 # noqa: E402
    MOTION_KEYS, REID_KEYS, format_eta, params_for, patience_callback, run_tracktrack, suggest,
)

REAL_REID = "clipreid_sibenikreid418"
SECOND_REID = "shipreid2400_sibenikreid418"
TRIAL0_FILE = ROOT / "results" / "optuna" / "tracktrack_unlocked_trial0.json"   # trial 0
MANIFEST = Path("results/dataset_splits/difficulty_split_v11.csv")     # relative to --root
LABEL = {"tt": "unlocked", "ue": "edge-uncert-unlocked"}                # mods field of the track files
LABEL_MOD_OFF = {"edge": "uncert-unlocked", "uncert": "edge-unlocked"}  # ue with --mod-off
MOD_SWITCH = {"uncert": "uncert_enable", "edge": "edge_enable"}
DEFAULT_TRIALS = {"tt": 500, "ue": 1000}
PENALTY = 1e6
INF = float("inf")
J_TEXT = ("J = IDSW + ID_reuse + 0.02 max(0, FN - FN_ref) + 0.02 max(0, FP - FP_ref) "
          "+ 0.001 (FN + FP - FN_ref - FP_ref); occlusion-aware FN and FP; "
          "FN_ref, FP_ref = train result of trial 0 of this study")
J_TEXT_REF = J_TEXT.rsplit(";", 1)[0] + "; FN_ref, FP_ref = the two values of --ref"

# (low, high, kind): "f" float, "log" log-uniform float, "i" int. See the module docstring.
OWN_RANGES: dict[str, tuple] = {
    "unc_chk_m": (0.005, 0.1, "log"), "unc_chk_n": (1, 20, "i"), "unc_chk_iou": (0.1, 0.6, "f"),
    "unc_chk_live": (0.005, 0.1, "f"), "unc_chk_m2": (0.05, 0.6, "f"),
    "unc_fm_fit": (0.6, 1.0, "f"), "unc_fm_margin": (0.05, 0.5, "f"),
    "unc_y2_dn": (0.2, 1.0, "f"), "unc_y2_dn_lost": (0.2, 1.0, "f"),
    "unc_dup_n": (5, 100, "i"), "unc_dup_win": (50, 300, "i"), "unc_dup_in": (0.5, 1.0, "f"),
    "unc_dup_side": (0.05, 0.4, "f"), "unc_dup_hr": (0.5, 1.0, "f"), "unc_dup_edge": (0.0, 0.05, "f"),
    "unc_wu_le": (0.01, 0.3, "f"), "unc_sr_reid_m2": (0.1, 0.5, "f"),
    "edge_to_yup": (0.05, 0.5, "f"), "edge_fh_vmax": (0.05, 0.6, "f"), "edge_fh_cov": (0.5, 1.0, "f"),
    "edge_fh_nmax": (5, 100, "i"), "edge_ij_fr": (0.05, 0.5, "f"), "edge_rh_nmax": (1, 10, "i"),
    # --new-keys
    "edge_to_gmem_n": (10, 30, "i"), "unc_a_keep": (0.3, 1.0, "f"), "unc_dir_le": (-0.3, 0.3, "f"),
    "unc_hid_cover": (0.0, 1.0, "f"), "unc_hid_life": (1.0, 3.0, "f"),
}
NEW_NAMES = frozenset(("edge_to_gmem_on", "edge_to_gmem_n", "unc_a_keep_on", "unc_a_keep", "unc_a_vy0", "unc_dir_le_on",
                       "unc_dir_le", "unc_hid_cover_on", "unc_hid_cover", "unc_hid_life_on", "unc_hid_life"))
# (switch, its keys) for the rules with one plain switch each
UNC_SWITCHES = (("unc_y2_dn_on", ("unc_y2_dn",)), ("unc_y2_dn_lost_on", ("unc_y2_dn_lost",)),
                ("unc_dup_on", ("unc_dup_n", "unc_dup_win", "unc_dup_in", "unc_dup_side", "unc_dup_hr",
                                "unc_dup_edge")),
                ("unc_wu_le_on", ("unc_wu_le",)))
EDGE_SWITCHES = (("edge_to_yup_on", ("edge_to_yup",)),
                 ("edge_fh_on", ("edge_fh_vmax", "edge_fh_cov", "edge_fh_nmax")),
                 ("edge_ij_fr_on", ("edge_ij_fr",)), ("edge_rh_on", ("edge_rh_nmax",)))

# The key groups of --search (Optuna names, module docstring). Together: every name of the ue space with --new-keys.
GROUPS: dict[str, frozenset] = {
    "base": frozenset((*MOTION_KEYS, *REID_KEYS)),
    "core": frozenset(("uncert_enable", "unc_kR", "unc_w_u", "unc_w_u_gate", "unc_a_q", "unc_u_a", "unc_a_hold",
                       "unc_u_react", "unc_u_birth", "unc_u_g")),
    "life": frozenset(("unc_am_enable", "unc_am_q", "unc_am_n", "unc_am_u", "unc_mode", "unc_b_max",
                       "unc_exit_enable", "unc_exit_frac", "unc_hid_enable", "unc_hid_kv",
                       "unc_dup_on", "unc_dup_n", "unc_dup_win", "unc_dup_in", "unc_dup_side", "unc_dup_hr",
                       "unc_dup_edge")),
    "match": frozenset(("unc_sr_enable", "unc_sr_u", "unc_sr_x", "unc_sr_h", "unc_sr_reid_guard",
                        "unc_sr_reid_m2_on", "unc_sr_reid_m2", "unc_dir_on", "unc_dir_dc", "unc_nb_on", "unc_nb_u",
                        "unc_y2_dn_on", "unc_y2_dn", "unc_y2_dn_lost_on", "unc_y2_dn_lost",
                        "unc_fm_enable", "unc_fm_low", "unc_fm_fit", "unc_fm_margin",
                        "unc_chk_enable", "unc_chk_m", "unc_chk_n", "unc_chk_iou", "unc_chk_live_on", "unc_chk_live",
                        "unc_chk_m2_on", "unc_chk_m2", "unc_wu_le_on", "unc_wu_le")),
    "edge": frozenset(("edge_enable", *EDGE_SEARCH, *(n for sw, keys in EDGE_SWITCHES for n in (sw, *keys)))),
    "new": NEW_NAMES,
}


# ── Search space ─────────────────────────────────────────────────────────────

def _on(trial, name: str) -> bool:
    return trial.suggest_categorical(name, [False, True])


def _own(trial, keys) -> dict:
    out = {}
    for k in keys:
        lo, hi, kind = OWN_RANGES[k]
        out[k] = (trial.suggest_int(k, lo, hi) if kind == "i"
                  else trial.suggest_float(k, lo, hi, log=kind == "log"))
    return out


def _unc(trial, keys) -> dict:
    """Keys of UNCERT_SEARCH: a pair of bools or strings is a categorical, int bounds give an int."""
    out = {}
    for k in keys:
        lo, hi = UNCERT_SEARCH[k]
        if isinstance(lo, (bool, str)):
            out[k] = trial.suggest_categorical(k, [lo, hi])
        elif isinstance(lo, int):
            out[k] = trial.suggest_int(k, lo, hi)
        else:
            out[k] = trial.suggest_float(k, lo, hi)
    return out


def suggest_tt(trial) -> dict:
    """The params dict of one tt trial."""
    p = params_for(REAL_REID)
    p.update({k: suggest(trial, k) for k in (*MOTION_KEYS, *REID_KEYS)})
    p["w_iou"] = 1.0 - p["w_cos"]       # the cost keeps the scale of match_thr
    return p


def suggest_ue(trial) -> dict:
    """The params dict of one ue trial (the table of the module docstring)."""
    p = suggest_tt(trial)
    p["uncert_enable"] = _on(trial, "uncert_enable")
    if p["uncert_enable"]:
        u = _unc(trial, ("unc_kR", "unc_w_u", "unc_w_u_gate", "unc_a_q", "unc_u_a", "unc_a_hold",
                         "unc_am_enable", "unc_mode", "unc_exit_enable", "unc_u_react", "unc_u_birth",
                         "unc_sr_enable", "unc_u_g"))
        if u["unc_am_enable"]:
            u.update(_unc(trial, ("unc_am_q", "unc_am_n", "unc_am_u")))
        if u["unc_mode"] == "b":
            u.update(_unc(trial, ("unc_b_max",)))
        if u["unc_exit_enable"]:
            u.update(_unc(trial, ("unc_exit_frac",)))
        if u["unc_sr_enable"]:
            u.update(_unc(trial, ("unc_sr_u", "unc_sr_x", "unc_sr_h", "unc_sr_reid_guard")))
            if _on(trial, "unc_sr_reid_m2_on"):
                u.update(_own(trial, ("unc_sr_reid_m2",)))
        u.update(suggest_uncert_v3(trial))
        u["unc_chk_enable"] = _on(trial, "unc_chk_enable")
        if u["unc_chk_enable"]:
            u.update(_own(trial, ("unc_chk_m", "unc_chk_n", "unc_chk_iou")))
            for sw, keys in (("unc_chk_live_on", ("unc_chk_live",)), ("unc_chk_m2_on", ("unc_chk_m2",))):
                if _on(trial, sw):
                    u.update(_own(trial, keys))
        u["unc_fm_enable"] = _on(trial, "unc_fm_enable")
        if u["unc_fm_enable"]:
            u["unc_fm_low"] = _on(trial, "unc_fm_low")
            u.update(_own(trial, ("unc_fm_fit", "unc_fm_margin")))
        for sw, keys in UNC_SWITCHES:
            if _on(trial, sw):
                u.update(_own(trial, keys))
        p.update(u)
    p["edge_enable"] = _on(trial, "edge_enable")
    if p["edge_enable"]:
        p.update(suggest_edge(trial))
        for sw, keys in EDGE_SWITCHES:
            if _on(trial, sw):
                p.update(_own(trial, keys))
    if NEW_KEYS:                                 # after every other suggestion: the other samples do not change
        if p["edge_enable"] and _on(trial, "edge_to_gmem_on"):
            p.update(_own(trial, ("edge_to_gmem_n",)))
        if p["uncert_enable"]:
            if p.get("unc_a_q", 0.0) > 0 and _on(trial, "unc_a_keep_on"):
                p.update(_own(trial, ("unc_a_keep",)))
                p["unc_a_vy0"] = _on(trial, "unc_a_vy0")
            if np.isfinite(p.get("unc_dir_dc", INF)) and _on(trial, "unc_dir_le_on"):
                p.update(_own(trial, ("unc_dir_le",)))
            if p.get("unc_hid_enable"):
                for sw, key in (("unc_hid_cover_on", "unc_hid_cover"), ("unc_hid_life_on", "unc_hid_life")):
                    if _on(trial, sw):
                        p.update(_own(trial, (key,)))
    return p


NEW_KEYS = False       # --new-keys
SUGGEST = {"tt": suggest_tt, "ue": suggest_ue}


def trial0_config(tracker: str) -> dict:
    """The config of trial 0 (module docstring), from ``TRIAL0_FILE``."""
    return json.loads(TRIAL0_FILE.read_text())[tracker]


def make_sampler(seed: int, fixed: dict | None):
    """TPE. With ``fixed``, the sampler gives each of these names its fixed value and TPE searches the other names."""
    sampler = optuna.samplers.TPESampler(seed=seed)
    return optuna.samplers.PartialFixedSampler(fixed, sampler) if fixed is not None else sampler


def space_names() -> dict:
    """{name: distribution} of the ue space with ``--new-keys`` and every gate open."""
    global NEW_KEYS
    keep, NEW_KEYS = NEW_KEYS, True
    try:
        on, names = {}, {}
        while True:                          # each pass opens the gates that the pass before it found
            study = optuna.create_study(sampler=optuna.samplers.RandomSampler(seed=0))
            study.enqueue_trial(on)
            trial = study.ask()
            suggest_ue(trial)
            if set(trial.distributions) <= set(names):
                return names
            names.update(trial.distributions)
            on = {k: True for k, d in names.items() if getattr(d, "choices", None) == (False, True)}
            on["unc_mode"] = "b"
    finally:
        NEW_KEYS = keep


def label_of(hdr: dict) -> str:
    """The mods label of the tracks and the entry of a study (its ``study_header.json``)."""
    return LABEL_MOD_OFF[hdr["mod_off"]] if hdr.get("mod_off") else LABEL[hdr["tracker"]]


def of_mod(name: str, mod: str) -> bool:
    """True when ``name`` (an Optuna name or a params key) belongs to ``mod``: uncert_enable and unc_*, or edge_*."""
    return name == "uncert_enable" or name.startswith("unc_") if mod == "uncert" else name.startswith("edge_")


def mod_off(q: dict, mod: str) -> dict:
    """``q`` with the switch of ``mod`` at False and without the other names of ``mod`` (module docstring)."""
    return {**{k: v for k, v in q.items() if not of_mod(k, mod)}, MOD_SWITCH[mod]: False}


def mod_names_in(params: dict, mod: str) -> list[str]:
    """The names of ``mod`` in the Optuna parameters of a trial, other than its switch at False (empty: none)."""
    return sorted(k for k, v in params.items() if of_mod(k, mod) and not (k == MOD_SWITCH[mod] and v is False))


def fixed_values(q0: dict, groups, mod: str | None = None) -> tuple[frozenset, dict]:
    """(the names that a ``--search`` study of ``groups`` searches, the fixed value of every other name).
    A name that ``q0`` does not have gets "off": False for each True/False name, "a" for ``unc_mode``.
    ``mod`` (``--mod-off``): its names are not searched."""
    free = frozenset(n for g in groups for n in GROUPS[g] if not (mod and of_mod(n, mod)))
    off = {k: False for k, d in space_names().items() if getattr(d, "choices", None) == (False, True)}
    off["unc_mode"] = "a"
    return free, {k: v for k, v in {**off, **q0}.items() if k not in free}


def check_groups(starts: dict) -> list[str]:
    """The problems of the key groups (an empty list: none). ``starts`` is {label: Optuna parameters of a trial 0}.
    For each start and each group, 40 random trials of the group study must sample only free and fixed names."""
    global NEW_KEYS
    names, problems = set(space_names()), []
    union = set().union(*GROUPS.values())
    if union != names:
        problems.append(f"names in no group {sorted(names - union)}, group names not in the space {sorted(union - names)}")
    if sum(len(g) for g in GROUPS.values()) != len(union):
        problems.append("a name is in two groups")
    keep, NEW_KEYS = NEW_KEYS, True
    try:
        for label, q0 in starts.items():
            for g in GROUPS:
                free, fixed = fixed_values(q0, [g])
                study = optuna.create_study(sampler=make_sampler(0, fixed))
                study.sampler._base_sampler = optuna.samplers.RandomSampler(seed=0)
                seen: set = set()
                for _ in range(40):
                    trial = study.ask()
                    suggest_ue(trial)
                    seen |= set(trial.params)
                    moved = {k for k, v in trial.params.items() if k in fixed and v != fixed[k]}
                    if (set(trial.params) - free - set(fixed)) or moved:
                        problems.append(f"{label}, group {g}: stray {sorted(set(trial.params) - free - set(fixed))}, "
                                        f"fixed value changed {sorted(moved)}")
                        break
                    study.tell(trial, 0.0)
    finally:
        NEW_KEYS = keep
    return problems


def check_mod_off(start: dict) -> list[str]:
    """The problems of ``--mod-off`` (an empty list: none). ``start`` is a params dict with its switches (a trial 0).
    For each mod: trial 0 with the mod off, then 40 random trials of a full study and of a study of each group."""
    global NEW_KEYS
    names, problems = set(space_names()), []
    unc, edge = ({n for n in names if of_mod(n, m)} for m in ("uncert", "edge"))
    if unc & edge or names - unc - edge != GROUPS["base"]:
        problems.append(f"the names of uncert, of edge and the base keys do not split the space: "
                        f"in both mods {sorted(unc & edge)}, rest {sorted(names - unc - edge - GROUPS['base'])}")
    keep, NEW_KEYS = NEW_KEYS, True
    try:
        for mod in MOD_SWITCH:
            q0, _ = checked_params("ue", mod_off(start, mod))
            if mod_names_in(q0, mod) or q0[MOD_SWITCH[mod]] is not False:
                problems.append(f"{mod} off: trial 0 has {mod_names_in(q0, mod)}")
            for groups in (None, *([g] for g in GROUPS)):
                free, fixed = fixed_values(q0, groups, mod) if groups else (None, {MOD_SWITCH[mod]: False})
                if groups and not free:          # a study of these groups stops with an error
                    continue
                study = optuna.create_study(sampler=make_sampler(0, fixed))
                study.sampler._base_sampler = optuna.samplers.RandomSampler(seed=0)
                for _ in range(40):
                    trial = study.ask()
                    suggest_ue(trial)
                    stray = set(trial.params) - free - set(fixed) if groups else set()
                    if mod_names_in(trial.params, mod) or stray:
                        problems.append(f"{mod} off, {groups or 'full'}: names of the mod {mod_names_in(trial.params, mod)}, "
                                        f"stray {sorted(stray)}")
                        break
                    study.tell(trial, 0.0)
    finally:
        NEW_KEYS = keep
    return problems


def start_params(tracker: str, path: Path) -> tuple[dict, dict, str]:
    """(the Optuna parameters, the params dict, the source text) of ``--start`` (module docstring)."""
    if path.is_dir():
        hdr = json.loads((path / "study_header.json").read_text())
        study = optuna.load_study(study_name=hdr["study"], storage=f"sqlite:///{path / 'study.db'}")
        done = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE and t.value < PENALTY]
        if not done:
            sys.exit(f"[ERROR] --start {path}: the study has no complete trial")
        best = min(done, key=lambda t: (t.value, t.number))
        q, cfg = checked_params(tracker, dict(best.params))
        if with_defaults(cfg) != with_defaults(best.user_attrs["params"]):
            sys.exit(f"[ERROR] --start {path}: trial {best.number} does not give its stored params dict again")
        return q, cfg, f"{path}: trial {best.number}, train J {best.value:.3f}"
    obj = json.loads(path.read_text())
    ref = obj["params"] if isinstance(obj.get("params"), dict) else obj
    q, cfg = checked_params(tracker, {**ref, **switches_of(ref)})
    return q, cfg, str(path)


def switches_of(cfg: dict) -> dict:
    """The switch values that give ``cfg`` (a switch is on when its key is not at the off value)."""
    g = cfg.get
    fin = lambda k: bool(np.isfinite(g(k, INF)))         # noqa: E731
    return {
        "uncert_enable": bool(g("uncert_enable")), "edge_enable": bool(g("edge_enable")),
        "unc_sr_reid_m2_on": fin("unc_sr_reid_m2"), "unc_dir_on": fin("unc_dir_dc"),
        "unc_nb_on": g("unc_nb_u", 0.0) > 0, "unc_chk_live_on": fin("unc_chk_live"),
        "unc_chk_m2_on": fin("unc_chk_m2"), "unc_y2_dn_on": fin("unc_y2_dn"),
        "unc_y2_dn_lost_on": fin("unc_y2_dn_lost"), "unc_dup_on": g("unc_dup_n", 0) > 0,
        "unc_wu_le_on": fin("unc_wu_le"), "edge_to_yup_on": fin("edge_to_yup"),
        "edge_fh_on": g("edge_fh_vmax", -INF) > -INF, "edge_ij_fr_on": fin("edge_ij_fr"),
        "edge_rh_on": g("edge_rh_nmax", 0) > 0,
        "edge_to_gmem_on": g("edge_to_gmem_n", 0) > 0, "unc_a_keep_on": fin("unc_a_keep"),
        "unc_a_vy0": bool(g("unc_a_vy0", False)), "unc_dir_le_on": fin("unc_dir_le"),
        "unc_hid_cover_on": fin("unc_hid_cover"), "unc_hid_life_on": g("unc_hid_life", 1.0) != 1.0,
    }


def checked_params(tracker: str, fixed: dict) -> tuple[dict, dict]:
    """Ask one trial with the fixed values ``fixed`` (Optuna ignores the keys that the trial does
    not sample). Returns (the Optuna parameters, the params dict). Raises when a value is outside
    its range or when the trial samples a parameter that ``fixed`` does not give."""
    study = optuna.create_study()
    study.enqueue_trial(fixed)
    trial = study.ask()
    cfg = SUGGEST[tracker](trial)
    missing = sorted(set(trial.params) - set(fixed))
    bad = [k for k, d in trial.distributions.items() if k in fixed and not d._contains(d.to_internal_repr(fixed[k]))]
    if missing or bad:
        raise ValueError(f"{tracker}: parameters not given {missing}, outside the range {bad}")
    return dict(trial.params), cfg


def with_defaults(p: dict) -> dict:
    """``p`` with the library defaults of the uncert and edge keys filled in (for a comparison)."""
    return {**dul.UNCERT_DEFAULTS, **dul.UNCERT_V3_DEFAULTS, **dul.UNCERT_V4_DEFAULTS,
            **dul.UNCERT_V5_DEFAULTS, **dul.UNCERT_V7_DEFAULTS, **EDGE_NEUTRAL, "edge_to_gmem_n": 0, **p}


def invalid(params: dict, has_second: bool) -> str | None:
    """Why run_tracktrack refuses ``params``, or None (module docstring)."""
    if (params.get("uncert_enable") and not has_second
            and (np.isfinite(params.get("unc_chk_m2", INF)) or np.isfinite(params.get("unc_sr_reid_m2", INF)))):
        return "unc_chk_m2 or unc_sr_reid_m2 is on, but there is no cache of the second model"
    return None


# ── Sequences and evaluation ─────────────────────────────────────────────────

def seq_infos(root: Path, manifest: Path, seqinfo_file: Path | None) -> dict[str, dict]:
    """seq_info of every manifest sequence: from ``seqinfo_file``, or from the dataset (needs the images)."""
    given = json.loads(seqinfo_file.read_text()) if seqinfo_file else {}
    out = {}
    with manifest.open(newline="") as fh:
        for row in csv.DictReader(fh):
            name, seq_dir = row["seq_name"], root / row["path"]
            if name in given:
                out[name] = given[name]
                continue
            img = seq_dir / "img1"
            if not (next(img.glob("*.jpg"), None) or next(img.glob("*.png"), None)):
                sys.exit(f"[ERROR] {img} has no images, so the first frame number is not known.\n"
                         f"        Pass --seqinfo <seqinfo.json of a run on a tree with images>.")
            out[name] = read_seqinfo(seq_dir)
    return out


def _npz(path: Path) -> dict[int, np.ndarray]:
    if not path.exists():
        sys.exit(f"[ERROR] missing embedding cache file {path}")
    with np.load(path) as z:
        return {int(k): z[k] for k in z.files if k != "__dim__"}


def load_sequences(root: Path, detector: str, manifest: Path, infos: dict, roles: set,
                   second: bool, names: set | None = None) -> list[SimpleNamespace]:
    """The manifest sequences of ``roles`` (and ``names``), with the detections, GT, seq_info and embeddings."""
    role_of = load_roles(manifest)
    cache = root / "results" / "reid_embedding_cache"
    seqs = []
    with manifest.open(newline="") as fh:
        for row in csv.DictReader(fh):
            name = row["seq_name"]
            if role_of[name] not in roles or (names is not None and name not in names):
                continue
            det_file = root / "results" / name / "det" / f"det_{detector}.txt"
            gt_file = root / row["path"] / "gt" / "gt.txt"
            for f in (det_file, gt_file):
                if not f.exists():
                    sys.exit(f"[ERROR] missing {f}")
            seqs.append(SimpleNamespace(
                name=name, role=role_of[name], det_file=det_file, gt_file=gt_file, seq_info=infos[name],
                emb=_npz(cache / f"{REAL_REID}__{detector}" / f"{name}.npz"),
                emb2=_npz(cache / f"{SECOND_REID}__{detector}" / f"{name}.npz") if second else None))
    return seqs


def check_reid_label(seqs: list, reid: str) -> float:
    """Stop when ``reid`` does not match the cache: an oracle cache repeats one vector for each
    identity (unique rows < 50 %), a real cache does not. Returns the share of unique rows."""
    seq = next((s for s in seqs if sum(len(v) for v in s.emb.values()) >= 500), seqs[0])   # one sequence is enough
    rows = np.concatenate([v for v in seq.emb.values() if len(v)])
    share = len(np.unique(rows, axis=0)) / len(rows)
    if (share < 0.5) != (reid == "oracle"):
        sys.exit(f"[ERROR] --reid {reid}, but {share:.1%} of the embedding rows of {seq.name} are unique "
                 f"(an oracle cache has less than 50 %).")
    return share


_SEQS: list = []
_POOL: SeqPool | None = None


def _task(i: int, payload):
    params, names, mode = payload
    s = _SEQS[i]
    if names is not None and s.name not in names:
        return None
    lines = run_tracktrack(s.det_file, params, s.seq_info, seq_name=s.name,
                           precomputed_embeddings=s.emb, second_embeddings=s.emb2)
    if mode == "lines":
        return lines
    m = evaluate_sequence(lines, s.gt_file, s.seq_info, occlusion_aware=True)
    return (m, lines) if mode == "both" else m


def start_pool(seqs: list, workers: int) -> None:
    """Bind the process pool to ``seqs``. Call it once, after the embeddings are loaded."""
    global _POOL
    _SEQS[:] = seqs
    _POOL = SeqPool(_task, len(seqs), workers=workers, cost=[s.seq_info["seq_length"] for s in seqs])


def run(params: dict, names: set | None = None, mode: str = "metrics") -> dict:
    """{seq: result} for the pool sequences in ``names`` (None: all). ``mode``: "metrics" (the
    occlusion-aware evaluate_sequence dict), "lines" (the track lines) or "both"."""
    out = _POOL.map((params, names, mode))
    return {s.name: r for s, r in zip(_SEQS, out) if r is not None}


def totals(per_seq: dict) -> dict:
    """Summed IDSW, ID_reuse, FN, FP and the mean HOTA, MOTA, IDF1 of a {seq: metrics} dict."""
    m = list(per_seq.values())
    out = {k: int(round(sum(x[k] for x in m))) for k in ("IDSW", "ID_reuse", "FN", "FP")}
    out.update({f"{k}_mean": float(np.mean([x[k] for x in m])) for k in ("HOTA", "MOTA", "IDF1")})
    return out


def track_text(lines: list[str]) -> str:
    return "\n".join(lines)              # as run_tracktrack.py writes a track file (no final newline)


# ── Self-check ───────────────────────────────────────────────────────────────

def self_check(root: Path, detector: str, reid: str, manifest: Path, seqinfo: Path | None, workers: int) -> int:
    seqs = load_sequences(root, detector, manifest, seq_infos(root, manifest, seqinfo),
                          {"train", "val", "test"}, second=True)
    share = check_reid_label(seqs, reid)
    print(f"self-check  root={root}  detector={detector}  reid={reid}  sequences={len(seqs)}  "
          f"unique embedding rows {share:.1%}")
    start_pool(seqs, workers)
    fails = 0

    q_tt, cfg_tt = checked_params("tt", trial0_config("tt"))
    ref_ue = trial0_config("ue")
    q_ue, cfg_ue = checked_params("ue", {**ref_ue, **switches_of(ref_ue)})
    print(f"[1] trial 0 inside the search space: tt {len(q_tt)} parameters, ue {len(q_ue)} parameters: PASS")
    a, b = with_defaults(cfg_ue), with_defaults(ref_ue)
    diff = {k: (a.get(k), b.get(k)) for k in sorted(set(a) | set(b)) if a.get(k) != b.get(k)}
    print(f"    ue trial-0 keys with a value other than the reference config (their switch is off): {diff}")

    _, cfg_off = checked_params("ue", {**q_tt, "uncert_enable": False, "edge_enable": False})
    tt_lines, off_lines = run(cfg_tt, mode="lines"), run(cfg_off, mode="lines")
    same = sum(tt_lines[n] == off_lines[n] for n in tt_lines)
    fails += same != len(seqs)
    print(f"[2] ue with every switch off == tt (trial-0 base): {same}/{len(seqs)} sequences byte-identical: "
          f"{'PASS' if same == len(seqs) else 'FAIL'}")

    q_clean, _ = checked_params("ue", {**q_tt, "uncert_enable": False, "edge_enable": False})
    problems = check_groups({"trial 0": q_ue, "tt with both mods off": q_clean})
    fails += bool(problems)
    print(f"[3] key groups of --search ({', '.join(f'{g} {len(n)}' for g, n in GROUPS.items())}; "
          f"{len(space_names())} names): {'PASS' if not problems else 'FAIL'}" + "".join(f"\n    {x}" for x in problems))
    problems = check_mod_off({**ref_ue, **switches_of(ref_ue)})
    fails += bool(problems)
    print(f"[4] --mod-off uncert and edge (trial 0, a full study, a study of each group): "
          f"{'PASS' if not problems else 'FAIL'}" + "".join(f"\n    {x}" for x in problems))
    print("self-check:", "PASS" if not fails else f"FAIL ({fails})")
    return 1 if fails else 0


# ── Study ────────────────────────────────────────────────────────────────────

def resolve_inputs(args) -> tuple[Path, str, Path]:
    """(root, detector, manifest) of the command line. Also points the uncert estimator at the root."""
    root = args.root.resolve()
    detector = args.detector
    if detector is None:
        if not (root / "STEM").exists():
            sys.exit(f"[ERROR] no --detector and no {root / 'STEM'}")
        detector = (root / "STEM").read_text().strip()
    dul.MODEL_DIR = root / "results" / "uncert" / "models"
    return root, detector, (args.split_manifest or root / MANIFEST).resolve()


def main() -> None:
    ap = argparse.ArgumentParser(description="Unlocked Optuna study of TrackTrack (tt) or TrackTrack + uncert + edge (ue)")
    ap.add_argument("--tracker", choices=("tt", "ue"))
    ap.add_argument("--reid", choices=(REAL_REID, "oracle"), required=True,
                    help="Label of the embeddings in the root (the tuner checks it).")
    ap.add_argument("--root", type=Path, default=ROOT, help="Data tree (default: the repo). See the module docstring.")
    ap.add_argument("--detector", default=None, help="Detector stem (default: the text of <root>/STEM).")
    ap.add_argument("--split-manifest", type=Path, default=None, help=f"Default: <root>/{MANIFEST}.")
    ap.add_argument("--seqinfo", type=Path, default=None,
                    help="seqinfo.json of an earlier run (needed on a tree without images).")
    ap.add_argument("--out-dir", type=Path, default=None, help="Study directory (storage, logs), for example local_data/unlocked_studies/<study>. Required for a study.")
    ap.add_argument("--trials", type=int, default=None, help="Complete trials to reach (default: tt 500, ue 1000).")
    ap.add_argument("--patience", type=int, default=150,
                    help="Stop when this many trials pass with no better J (0: no early stop).")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--workers", type=int, default=1, help="Processes for the sequences of one trial.")
    ap.add_argument("--new-keys", action="store_true", help="ue: also search the keys that the module docstring lists under --new-keys.")
    ap.add_argument("--freeze-base", action="store_true",
                    help="Fix every parameter except the new keys at the trial-0 values (needs --new-keys).")
    ap.add_argument("--start", type=Path, default=None,
                    help="Trial 0 from a study directory (its best train trial) or from a JSON file with a params dict.")
    ap.add_argument("--search", nargs="+", choices=tuple(GROUPS), default=None, metavar="GROUP",
                    help=f"Search only these key groups and fix every other parameter (needs --new-keys): {', '.join(GROUPS)}.")
    ap.add_argument("--ref", type=int, nargs=2, default=None, metavar=("FN", "FP"),
                    help="FN_ref and FP_ref of J (default: the train result of trial 0).")
    ap.add_argument("--mod-off", choices=tuple(MOD_SWITCH), default=None,
                    help="ue: switch this mod off in trial 0 and in every trial; search none of its names "
                         "(module docstring).")
    ap.add_argument("--self-check", action="store_true", help="Run the self-check (module docstring), no study.")
    args = ap.parse_args()
    if args.search and (not args.new_keys or args.freeze_base):
        sys.exit("[ERROR] --search needs --new-keys and does not go with --freeze-base")
    if args.new_keys and (args.tracker != "ue" and not args.self_check):
        sys.exit("[ERROR] --new-keys needs --tracker ue")
    if args.freeze_base and not args.new_keys:
        sys.exit("[ERROR] --freeze-base needs --new-keys")
    if args.mod_off and (args.tracker != "ue" or args.self_check):
        sys.exit("[ERROR] --mod-off needs --tracker ue (the self-check covers it without the option)")
    global NEW_KEYS
    NEW_KEYS = args.new_keys
    root, detector, manifest = resolve_inputs(args)
    if args.self_check:
        sys.exit(self_check(root, detector, args.reid, manifest, args.seqinfo, args.workers))
    if args.tracker is None or args.out_dir is None:
        sys.exit("[ERROR] a study needs --tracker and --out-dir")
    n_trials = args.trials or DEFAULT_TRIALS[args.tracker]
    out = args.out_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)

    def log(msg: str) -> None:
        print(msg, flush=True)
        with (out / "study.log").open("a", encoding="utf-8") as fh:
            fh.write(msg + "\n")

    infos = seq_infos(root, manifest, args.seqinfo)
    (out / "seqinfo.json").write_text(json.dumps(infos, indent=1))
    second = args.tracker == "ue"
    seqs = load_sequences(root, detector, manifest, infos, {"train"}, second)
    share = check_reid_label(seqs, args.reid)
    if second and not (dul.MODEL_DIR / "estimator_reid.npz").exists():
        sys.exit(f"[ERROR] missing {dul.MODEL_DIR / 'estimator_reid.npz'}")
    start_pool(seqs, args.workers)

    name = f"{args.tracker}__{detector}__{args.reid}"
    if args.start:
        q0, cfg0, source = start_params(args.tracker, args.start.resolve())
    else:
        ref = trial0_config(args.tracker)
        q0, cfg0 = checked_params(args.tracker, {**ref, **switches_of(ref)})
        source = f"{TRIAL0_FILE.relative_to(ROOT)}[{args.tracker!r}]"
    if args.mod_off:                # the start with the switch of the mod off and without the other names of the mod
        q0, cfg0 = checked_params(args.tracker, mod_off(q0, args.mod_off))
        source += f", mod {args.mod_off} off (--mod-off)"
    free, fixed = None, None
    if args.search:
        problems = check_groups({"trial 0": q0})
        if problems:
            sys.exit("[ERROR] --search: " + "; ".join(problems))
        free, fixed = fixed_values(q0, args.search, args.mod_off)
        if not free:
            sys.exit(f"[ERROR] --search {' '.join(args.search)} holds only names of the mod {args.mod_off}, "
                     f"which --mod-off switches off: nothing to search")
        if not free & set(q0):      # every gate of the groups is closed in trial 0 and fixed: each trial would be trial 0
            n_trials = 1
    elif args.freeze_base:          # every parameter of trial 0 except the new keys (their switches are off in trial 0)
        fixed = {k: v for k, v in q0.items() if k not in NEW_NAMES}
    elif args.mod_off:              # the switch at False: the gates of every other name of the mod stay closed
        fixed = {MOD_SWITCH[args.mod_off]: False}
    sampler = make_sampler(args.seed, fixed)
    study = optuna.create_study(study_name=name, storage=f"sqlite:///{out / 'study.db'}", load_if_exists=True,
                                direction="minimize", sampler=sampler)
    ident = {"tracker": args.tracker, "detector": detector, "reid": args.reid,
             "train_sequences": [s.name for s in seqs]}
    if study.user_attrs.get("ident", ident) != ident:
        sys.exit(f"[ERROR] {out / 'study.db'} holds another study: {study.user_attrs['ident']}")
    opts = {"new_keys": args.new_keys, "freeze_base": args.freeze_base}
    if args.search:
        opts["search"] = sorted(args.search)
    if args.start:
        opts["start"] = hashlib.sha1(json.dumps(q0, sort_keys=True).encode()).hexdigest()[:12]
    if args.ref:
        opts["ref"] = list(args.ref)
    if args.mod_off:
        opts["mod_off"] = args.mod_off
    j_text = J_TEXT_REF if args.ref else J_TEXT
    old = {"new_keys": False, "freeze_base": False} if "ident" in study.user_attrs else opts   # an old study has no "opts"
    if study.user_attrs.get("opts", old) != opts:
        sys.exit(f"[ERROR] {out / 'study.db'} was made with other options: {study.user_attrs.get('opts')}")
    for t in study.trials:                     # a trial that was running when the process stopped
        if t.state == optuna.trial.TrialState.RUNNING:
            study._storage.set_trial_state_values(t._trial_id, optuna.trial.TrialState.FAIL)

    log("=" * 100)
    log(f"  Unlocked study {name}  ({time.strftime('%Y-%m-%d %H:%M:%S')})")
    log(f"  root {root}  manifest {manifest}  train sequences {len(seqs)}  workers {args.workers}")
    log(f"  embeddings {REAL_REID}{' + ' + SECOND_REID if second else ''} (label {args.reid}, "
        f"{share:.1%} unique rows)  sampler TPE seed {args.seed}  trials {n_trials}  patience {args.patience}  "
        f"new_keys {args.new_keys}  freeze_base {args.freeze_base}"
        + (f"  mod_off {args.mod_off} (label {LABEL_MOD_OFF[args.mod_off]})" if args.mod_off else ""))
    if args.start or args.search or args.mod_off:
        log(f"  trial 0: {source}")
        if args.search:
            log(f"  search: {' '.join(sorted(args.search))} ({len(free)} names), {len(fixed)} fixed values")
            if not free & set(q0):
                log("  nothing to search: trial 0 has no name of these groups (their gates are closed and fixed). Trials: 1")
    if "fn_ref" not in study.user_attrs:
        t0 = time.perf_counter()
        agg = None if args.ref else totals(run(cfg0))
        fn0, fp0 = args.ref or (agg["FN"], agg["FP"])
        study.set_user_attr("ident", ident)
        if any(opts.values()):
            study.set_user_attr("opts", opts)
        study.set_user_attr("fn_ref", fn0)
        study.set_user_attr("fp_ref", fp0)
        study.set_user_attr("trial0_train", agg)
        log(f"  J reference: --ref {fn0} {fp0}" if args.ref else
            f"  J reference: trial-0 config on train ({time.perf_counter() - t0:.0f}s): {agg}")
        (out / "study_header.json").write_text(json.dumps({
            "study": name, "tracker": args.tracker, "label": label_of(vars(args)), "detector": detector,
            "reid": args.reid, "root": str(root), "manifest": str(manifest),
            "embeddings": [REAL_REID] + ([SECOND_REID] if second else []),
            "estimator_dir": str(dul.MODEL_DIR) if second else None,
            "train_sequences": ident["train_sequences"], "objective": j_text,
            "fn_ref": fn0, "fp_ref": fp0, "trial0_train": agg,
            "trial0_source": source,
            "trial0_params": q0, "sampler": "TPE", "seed": args.seed,
            "new_keys": args.new_keys, "freeze_base": args.freeze_base,
            **({"mod_off": args.mod_off} if args.mod_off else {}),
            **({"search": sorted(args.search), "search_names": sorted(free), "fixed": fixed} if args.search else {}),
            "trials": n_trials,
            "patience": args.patience, "penalty": PENALTY, "storage": "study.db", "command": sys.argv,
            "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        }, indent=1))
    fn_ref, fp_ref = study.user_attrs["fn_ref"], study.user_attrs["fp_ref"]
    log(f"  {j_text}")
    log(f"  FN_ref {fn_ref}  FP_ref {fp_ref}")

    copies = [t for t in study.trials if t.system_attrs.get("fixed_params") == q0
              and t.state in (optuna.trial.TrialState.COMPLETE, optuna.trial.TrialState.WAITING)]
    if not copies:
        study.enqueue_trial(q0)
        log(f"  trial 0 enqueued: {source}")
    done = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    remaining = max(0, n_trials - len(done))
    if done:
        best = study.best_trial
        log(f"  resume: {len(done)} complete trials, best J {best.value:.3f} (trial {best.number}), {remaining} to go")
        if args.patience > 0 and max(t.number for t in done) - best.number >= args.patience:
            log(f"  [EARLY STOP] no better J in {args.patience} trials since trial {best.number}: nothing to do")
            remaining = 0
    log("-" * 100)

    csv_path = out / "trial_log.csv"
    new_csv = not csv_path.exists() or csv_path.stat().st_size == 0
    fh = csv_path.open("a", newline="", encoding="utf-8")
    writer = csv.writer(fh)
    if new_csv:
        writer.writerow(["trial", "J", "IDSW", "ID_reuse", "FN", "FP", "MOTA_mean", "IDF1_mean", "HOTA_mean",
                         "elapsed_s", "optuna_params"])
    times: list[float] = []

    def objective(trial: optuna.Trial) -> float:
        params = SUGGEST[args.tracker](trial)
        if free is not None and set(trial.params) - free - set(fixed):
            sys.exit(f"[ERROR] trial {trial.number} samples names outside the groups and the fixed values: "
                     f"{sorted(set(trial.params) - free - set(fixed))}")
        if args.mod_off and mod_names_in(trial.params, args.mod_off):
            sys.exit(f"[ERROR] trial {trial.number} samples names of the mod {args.mod_off} (--mod-off): "
                     f"{mod_names_in(trial.params, args.mod_off)}")
        trial.set_user_attr("params", params)
        reason = invalid(params, second)
        if reason:
            log(f"  trial {trial.number:4d} | obj={PENALTY:8.2f} refused: {reason}")
            return PENALTY
        t0 = time.perf_counter()
        agg = totals(run(params))
        elapsed = time.perf_counter() - t0
        J = j_objective(agg["IDSW"], agg["ID_reuse"], agg["FN"], agg["FP"], fn_ref, fp_ref)
        trial.set_user_attr("train", {**agg, "J": J})
        trial.set_user_attr("elapsed_s", round(elapsed, 2))
        writer.writerow([trial.number, round(J, 4), agg["IDSW"], agg["ID_reuse"], agg["FN"], agg["FP"],
                         round(agg["MOTA_mean"], 4), round(agg["IDF1_mean"], 4), round(agg["HOTA_mean"], 4),
                         round(elapsed, 1), json.dumps(trial.params)])
        fh.flush()
        times.append(elapsed)
        n_done = len(done) + len(times)
        log(f"  trial {trial.number:4d} | obj={J:8.2f} IDSW={agg['IDSW']:4d}  FN={agg['FN']:4d}  "
            f"MOTA={agg['MOTA_mean']:6.3f}  IDF1={agg['IDF1_mean']:6.3f}  HOTA={agg['HOTA_mean']:6.3f}  "
            f"({elapsed:.0f}s)  J={J:8.3f} reuse={agg['ID_reuse']:3d} FP={agg['FP']:5d}  "
            f"[{n_done}/{n_trials} ETA {format_eta(np.mean(times) * max(0, n_trials - n_done))}]")
        return J

    callbacks = [patience_callback(args.patience)] if args.patience > 0 else []
    try:
        study.optimize(objective, n_trials=remaining, callbacks=callbacks)
    finally:
        fh.close()
    if any(t.state == optuna.trial.TrialState.COMPLETE for t in study.trials):
        best = study.best_trial
        log(f"  best: trial {best.number}  J {best.value:.3f}  train {best.user_attrs.get('train')}")
    log(f"  next: python scripts/tuning/select_unlocked.py --out-dir {out} --workers {args.workers}")


if __name__ == "__main__":
    main()
