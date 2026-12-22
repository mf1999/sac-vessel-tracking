"""
boxmot_lib.py
-------------
Shared code of the nine BoxMOT trackers (BoxMOT 26, the ``boxmot`` submodule): bytetrack, botsort, deepocsort,
hybridsort, ocsort, sfsort, strongsort, boosttrack and occluboost. BoxMOT builds each tracker through its own factory
(``boxmot.create_tracker``).

Each tracker has three thin files:
    scripts/<name>_lib.py            the defaults and the search space
    scripts/tracking/run_<name>.py   the runner, ``run_main``
    scripts/tuning/tune_<name>.py    the search, ``tune_main``
and its tuned parameters are in ``tracker_params.py``.

A ``<name>_lib`` module defines:
    NAME      the BoxMOT name of the tracker (also the name in the file names)
    USES_REID True when the tracker takes embeddings
    DEFAULTS  the complete parameters (upstream defaults, ``use_cmc=False``)
    SPACE     list of ``Param``: the search space
    suggest(trial) -> parameters, or None for an invalid combination
    enqueue() -> Optuna values of the upstream defaults

How each tracker runs
~~~~~~~~~~~~~~~~~~~~~
* Python backend. Camera-motion compensation is off (``use_cmc=False``), because the camera is static.
* The boxes come from ``results/<seq>/det/`` and the embeddings from ``results/reid_embedding_cache/``: a run needs no GPU.
* ``update`` runs on each frame of the sequence, also on a frame with no box, with a zero image of the size of the
  sequence. Frame numbers follow ``seq_io`` (``frame_start``). BoxMOT track IDs start at 0, and the MOT file has ``id + 1``.

The search (``tune_main``, Optuna TPE, train role only)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
* First study, ``--objective idsw_fn``: ``IDSW + 0.1 * max(0, FN - FN_baseline)`` with the standard evaluation. Trial 0
  is the upstream defaults, and ``FN_baseline`` is the FN of these defaults (boosttrack and occluboost: see their libs).
  Files: ``results/optuna/boxmot26_idsw_fn/``.
* Second study, ``--objective j --start <best_params.json of the first study>``: the objective J of the paper
  (``evaluate.j_objective``) with the occlusion-aware evaluation: ``IDSW + ID_reuse + 0.02 max(0, FN - FN_ref)
  + 0.02 max(0, FP - FP_ref) + 0.001 (FN + FP - FN_ref - FP_ref)``. Trial 0 is the best trial of the first study, and
  ``FN_ref`` and ``FP_ref`` are its FN and FP. Files: ``results/optuna/``.
* ``select_boxmot.py`` then selects the trial on val.
* An invalid combination gets the penalty 1e6, and the tracker does not run.
* The searches read ``difficulty_split_v11.csv``. Its train and val roles are those of ``difficulty_split_v12.csv``.

Study files (``--storage-dir``, default ``results/optuna``)
    <name>_boxmot26_<split>_<detector>[_<reid>]_trial_log.csv
    <name>_boxmot26_<split>_<detector>[_<reid>]_best_params.json
    <name>_boxmot26_<split>_<detector>[_<reid>].db      (the Optuna storage, not in this repository)
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

from seq_io import load_detections, read_seqinfo  # noqa: E402

RESULTS = ROOT / "results"
DATASET = ROOT / "MOTdataset"
OPTUNA_DIR = RESULTS / "optuna"
EMB_ROOT = RESULTS / "reid_embedding_cache"
SPLIT_MANIFEST = RESULTS / "dataset_splits" / "difficulty_split_v11.csv"
DETECTOR = "RFDETRLargeVesselMega"
REID_KEY = "clipreid_sibenikreid418"
STUDY_TAG = "boxmot26"
PENALTY = 1e6
FN_WEIGHT = 0.1


# ── Tracker, one sequence ────────────────────────────────────────────────────

def upstream_defaults(name: str, keys, overrides: dict | None = None) -> dict:
    """Upstream values of ``keys`` (dotted names) from the BoxMOT YAML defaults."""
    from boxmot.trackers.common.config import load_tracker_defaults
    base = load_tracker_defaults(name)
    overrides = overrides or {}
    missing = [k for k in keys if k not in base and k not in overrides]
    if missing:
        raise KeyError(f"{name}: no upstream default for {missing}")
    return {**{k: base[k] for k in keys if k in base}, **overrides}


def build_tracker(name: str, params: dict):
    """Build a tracker with the BoxMOT factory. A list value becomes a tuple."""
    from boxmot import create_tracker
    if os.environ.get("GITHUB_ACTIONS"):
        # StrongSort confirms each new track at once when this variable is set.
        raise RuntimeError("GITHUB_ACTIONS is set: unset it for a valid run")
    kw = {k: (tuple(v) if isinstance(v, list) else v) for k, v in params.items()}
    return create_tracker(name, backend="python", **kw)


@dataclass
class Seq:
    """One sequence with its cached detections and (optional) embeddings."""
    name: str
    det_file: Path
    gt_file: Path | None
    seq_info: dict
    dets: dict[int, np.ndarray] = field(default_factory=dict, repr=False)
    embs: dict[int, np.ndarray] | None = field(default=None, repr=False)

    @property
    def img_dir(self) -> Path:   # used by reid_embedding_cache
        return DATASET / self.name / "img1"


def _to_tensor(a: np.ndarray):
    import torch
    return torch.from_numpy(np.ascontiguousarray(a))


def run_sequence(name: str, params: dict, seq: Seq, use_embeddings: bool | None = None) -> list[str]:
    """Run one tracker config on one sequence. Return MOT lines with ``id + 1``."""
    return [f"{f},{i},{x1:.2f},{y1:.2f},{x2 - x1:.2f},{y2 - y1:.2f},{c:.4f},-1,-1,-1"
            for f, i, x1, y1, x2, y2, c in track_rows(name, params, seq, use_embeddings)]


def track_rows(name: str, params: dict, seq: Seq, use_embeddings: bool | None = None) -> list[tuple]:
    """Rows (frame, id + 1, x1, y1, x2, y2, score) of one sequence, at full precision."""
    from boxmot.structures.detections import Detections
    from boxmot.structures.geometry import Boxes
    import torch

    tracker = build_tracker(name, params)
    use_emb = tracker.requirements.embeddings if use_embeddings is None else use_embeddings
    if use_emb and seq.embs is None:
        raise ValueError(f"{name} needs embeddings for {seq.name}")
    info = seq.seq_info
    img = np.zeros((info["im_height"], info["im_width"], 3), dtype=np.uint8)
    empty = np.empty((0, 6), dtype=np.float32)
    start = info.get("frame_start", 1)
    rows: list[tuple] = []
    for frame in range(start, start + info["seq_length"]):
        d = seq.dets.get(frame, empty)
        emb = None
        if use_emb:
            e = seq.embs.get(frame)
            if e is None:
                e = np.empty((0, next(iter(seq.embs.values())).shape[1]), dtype=np.float32)
            if len(e) != len(d):
                raise ValueError(f"{seq.name} frame {frame}: {len(e)} embeddings, {len(d)} boxes")
            emb = _to_tensor(e)
        det = Detections(
            geometry=Boxes(_to_tensor(d[:, :4])),
            scores=_to_tensor(d[:, 4]),
            class_ids=torch.zeros(len(d), dtype=torch.int64),
            embeddings=emb,
        )
        tr = tracker.update(det, img)
        boxes = np.asarray(tr.geometry.values)
        ids = np.asarray(tr.track_ids)
        scores = np.asarray(tr.scores)
        for i in range(len(ids)):
            x1, y1, x2, y2 = (float(v) for v in boxes[i])
            rows.append((frame, int(ids[i]) + 1, x1, y1, x2, y2, float(scores[i])))
    return rows


# ── Sequences, embeddings ────────────────────────────────────────────────────

def load_embeddings(reid: str, detector: str, seq_name: str) -> dict[int, np.ndarray]:
    """Read the cached embeddings of one sequence. No model, no CUDA, no write."""
    path = EMB_ROOT / f"{reid}__{detector}" / f"{seq_name}.npz"
    if not path.exists():
        raise FileNotFoundError(
            f"No embedding cache: {path}\n  Fill it first (needs a GPU): "
            f"python scripts/reid/precompute_detection_embeddings.py --reid {reid} --detector {detector}")
    with np.load(path) as data:
        return {int(k): data[k] for k in data.files if k != "__dim__"}


def load_sequences(roles: set[str] | None, detector: str, reid: str | None,
                   manifest: Path = SPLIT_MANIFEST, only: list[str] | None = None,
                   limit: int | None = None, verbose: bool = True) -> list[Seq]:
    """Sequences of the given roles (None = every role) with detections and embeddings."""
    from dataset_splits import load_roles
    role_of = load_roles(manifest)
    seqs: list[Seq] = []
    for name, role in role_of.items():
        if only and name not in only:
            continue
        if roles is not None and role not in roles:
            continue
        det_file = RESULTS / name / "det" / f"det_{detector}.txt"
        seq_dir = DATASET / name
        if not det_file.exists() or not (seq_dir / "seqinfo.ini").exists():
            if verbose:
                print(f"  [SKIP] {name}: no detections or seqinfo")
            continue
        gt = seq_dir / "gt" / "gt.txt"
        seqs.append(Seq(name, det_file, gt if gt.exists() else None, read_seqinfo(seq_dir),
                        dets=load_detections(det_file),
                        embs=load_embeddings(reid, detector, name) if reid else None))
    return seqs[:limit] if limit else seqs


# ── Evaluation ───────────────────────────────────────────────────────────────

def eval_sequence(name: str, params: dict, seq: Seq, occlusion_aware: bool = False) -> dict:
    from evaluate import evaluate_sequence
    m = evaluate_sequence(run_sequence(name, params, seq), seq.gt_file, seq.seq_info, occlusion_aware=occlusion_aware)
    return {k: float(m[k]) for k in ("IDSW", "ID_reuse", "FN", "FP", "MOTA", "IDF1", "HOTA")}


def aggregate(per_seq: list[dict]) -> dict:
    """Sums of IDSW, ID reuse, FN and FP; means of MOTA, IDF1 and HOTA over the sequences."""
    mean = lambda k: float(np.mean([m[k] for m in per_seq])) if per_seq else 0.0
    return {"IDSW": sum(m["IDSW"] for m in per_seq), "ID_reuse": sum(m["ID_reuse"] for m in per_seq),
            "FN": sum(m["FN"] for m in per_seq),
            "FP": sum(m["FP"] for m in per_seq), "MOTA_mean": mean("MOTA"),
            "IDF1_mean": mean("IDF1"), "HOTA_mean": mean("HOTA")}


def objective_value(agg: dict, fn_baseline: float) -> float:
    return agg["IDSW"] + FN_WEIGHT * max(0.0, agg["FN"] - fn_baseline)


# ── Search space ─────────────────────────────────────────────────────────────

_UNSET = object()


@dataclass
class Param:
    """One searched parameter.

    key      name in the tracker params (dotted for the Kalman keys)
    kind     "float", "int" or "cat"
    lo, hi   range. ``choices`` for "cat". ``log`` and ``step`` as in Optuna.
    name     Optuna name. Use another name for a second range of the same key.
    when     ``when(p)`` is True when the key is active. ``p`` holds the params
             that were sampled before. When inactive, the key keeps its default.
    off      the key may be switched off: Optuna samples ``<name>.on`` first, and
             the value is ``off`` when the switch is False (the upstream default).
    make     ``make(v, p)`` turns the sampled number into the param value.
    dsample  the sampled value that gives the upstream default (when it differs
             from ``DEFAULTS[key]``).
    """
    key: str
    kind: str
    lo: float | None = None
    hi: float | None = None
    choices: tuple | None = None
    log: bool = False
    step: int | None = None
    name: str | None = None
    when: Callable[[dict], bool] | None = None
    off: Any = _UNSET
    make: Callable[[Any, dict], Any] | None = None
    dsample: Any = _UNSET

    @property
    def oname(self) -> str:
        return self.name or self.key


def F(key, lo, hi, **kw) -> Param:
    return Param(key, "float", lo, hi, **kw)


def I(key, lo, hi, **kw) -> Param:  # noqa: E741
    return Param(key, "int", lo, hi, **kw)


def C(key, choices, **kw) -> Param:
    return Param(key, "cat", choices=tuple(choices), **kw)


def _draw(e: Param, trial, p: dict) -> Any:
    n = e.oname
    if e.off is not _UNSET and not trial.suggest_categorical(n + ".on", [False, True]):
        return e.off
    if e.kind == "float":
        v = trial.suggest_float(n, e.lo, e.hi, log=e.log)
    elif e.kind == "int":
        v = (trial.suggest_int(n, e.lo, e.hi, log=True) if e.log
             else trial.suggest_int(n, e.lo, e.hi, step=e.step or 1))
    else:
        v = trial.suggest_categorical(n, list(e.choices))
    return e.make(v, p) if e.make else v


def sample(space: list[Param], defaults: dict, trial, fixed: dict | None = None,
           valid: Callable[[dict], bool] | None = None) -> dict | None:
    """Walk the space in order. Return the full params dict, or None when invalid.

    An inactive key keeps its upstream default, so the dict is always complete.
    """
    p = {**defaults, **(fixed or {})}
    for e in space:
        if e.when is not None and not e.when(p):
            continue
        p[e.key] = _draw(e, trial, p)
    return p if (valid is None or valid(p)) else None


ASSO_FUNCS = ("iou", "giou", "diou", "ciou", "hmiou", "centroid")


def is_centroid(p: dict) -> bool:
    return p["asso_func"] == "centroid"


def not_centroid(p: dict) -> bool:
    return p["asso_func"] != "centroid"


def asso_block(centroid_lo: float, centroid_hi: float, log: bool = True) -> list[Param]:
    """``asso_func`` and its ``centroid_max_distance`` (active for ``centroid`` only)."""
    return [C("asso_func", ASSO_FUNCS),
            F("centroid_max_distance", centroid_lo, centroid_hi, log=log, when=is_centroid)]


def motion_fusion_block(lam: tuple[float, float], gate: tuple[float, float]) -> list[Param]:
    """Motion fusion: ``off``, ``gate`` or ``blend``. The gate scale is on a log scale."""
    on = lambda p: p["motion_fusion"] != "off"  # noqa: E731
    return [C("motion_fusion", ("off", "gate", "blend")),
            F("motion_fusion_lambda", *lam, when=lambda p: p["motion_fusion"] == "blend"),
            C("motion_fusion_only_position", (False, True), when=on),
            F("motion_fusion_gate_scale", *gate, log=True, when=on)]


def kalman_block(types: tuple[str, ...] | None, pos, vel, meas, ipos, ivel) -> list[Param]:
    """``kalman.type`` (None = fixed by the lib) and the five noise scales (log scale)."""
    pre = "kalman.noise."
    return ([C("kalman.type", types)] if types else []) + [
        F(pre + "process_position_scale", *pos, log=True),
        F(pre + "process_velocity_scale", *vel, log=True),
        F(pre + "measurement_noise_scale", *meas, log=True),
        F(pre + "initial_position_scale", *ipos, log=True),
        F(pre + "initial_velocity_scale", *ivel, log=True)]


KALMAN_TYPES = ("xyah", "xywh", "xysr", "xyhr", "xyscr")
KALMAN_KEYS = tuple("kalman.noise." + k + "_scale" for k in (
    "process_position", "process_velocity", "measurement_noise", "initial_position", "initial_velocity"))


def defaults(name: str, space: list[Param], fixed: dict, overrides: dict | None = None) -> dict:
    """Complete params dict: upstream value of each searched key, then ``fixed``."""
    keys = sorted({e.key for e in space} | set(fixed))
    return {**upstream_defaults(name, keys, overrides), **fixed}


class _DefaultTrial:
    """Trial stub that returns the upstream default of each Optuna name."""

    def __init__(self, space: list[Param], defaults: dict):
        self.values: dict[str, Any] = {}
        self.number = 0
        self._d = {}
        for e in space:
            if e.off is not _UNSET:
                self._d[e.oname + ".on"] = False
            self._d[e.oname] = defaults[e.key] if e.dsample is _UNSET else e.dsample

    def _get(self, name, lo=None, hi=None, choices=None):
        v = self._d[name]
        if choices is not None:
            assert v in choices, f"default {v!r} of {name} is not in {choices}"
        elif lo is not None:
            assert lo <= v <= hi, f"default {v!r} of {name} is outside [{lo}, {hi}]"
        self.values[name] = v
        return v

    def suggest_float(self, name, lo, hi, log=False):
        return self._get(name, lo, hi)

    def suggest_int(self, name, lo, hi, step=1, log=False):
        return self._get(name, lo, hi)

    def suggest_categorical(self, name, choices):
        if name.endswith(".on"):
            self.values[name] = False
            return False
        return self._get(name, choices=choices)


def default_trial(space: list[Param], defaults: dict, fixed: dict | None = None) -> dict:
    """Optuna values of trial 0 (the upstream defaults). Fails when a default is out of range."""
    t = _DefaultTrial(space, defaults)
    p = sample(space, defaults, t, fixed)
    assert p == {**defaults, **(fixed or {})}, "trial 0 does not reproduce the upstream defaults"
    return t.values


# ── Runner ───────────────────────────────────────────────────────────────────

def _load_params_file(path: Path) -> dict:
    return json.loads(path.read_text())["params"]


def run_main(lib) -> None:
    """Command line of ``scripts/tracking/run_<name>.py``."""
    import dataset_splits
    from track_naming import encode_track_filename, config_label, REID_CHOICES
    ap = argparse.ArgumentParser(description=f"Run {lib.NAME} (BoxMOT 26) on cached detections.")
    ap.add_argument("--detector", default=DETECTOR, help="Detector stem of the cached detections.")
    if lib.USES_REID:
        ap.add_argument("--reid", default=REID_KEY, choices=[r for r in REID_CHOICES if r != "none"],
                        help="ReID key (embeddings from the cache).")
        ap.add_argument("--use-cached-embeddings", action="store_true",
                        help="Read the cache only. Without it, a missing cache is computed (GPU).")
    ap.add_argument("--seq", default=None, help="One sequence only.")
    ap.add_argument("--roles", default="train,val,test", help="Roles to run, comma-separated (default: all three).")
    ap.add_argument("--split-manifest", type=Path, default=dataset_splits.SPLIT_MANIFEST)
    ap.add_argument("--overwrite", action="store_true", help="Run again when the output exists.")
    ap.add_argument("--no-eval", action="store_true", help="Skip the evaluation.")
    ap.add_argument("--params-file", type=Path, default=None,
                    help="best_params.json of a study. It replaces the tuned params.")
    ap.add_argument("--out-root", type=Path, default=RESULTS,
                    help="Root of the <seq>/tracks folders (default: results).")
    args = ap.parse_args()

    reid = args.reid if lib.USES_REID else None
    if args.params_file:
        params = {**lib.DEFAULTS, **_load_params_file(args.params_file)}
    else:
        import tracker_params
        params = getattr(tracker_params, f"{lib.NAME}_params_for")(
            detector=args.detector, **({"reid": reid} if reid else {}))
    roles = set(args.roles.split(","))
    seqs = load_sequences(roles, args.detector, None, args.split_manifest,
                          only=[args.seq] if args.seq else None)
    if lib.USES_REID:
        for s in seqs:
            s.embs = _embeddings_for(s, reid, args.detector, args.use_cached_embeddings)
    label = config_label(lib.NAME, args.detector, reid)
    print("-" * 72)
    print(f"  [{label}]  {len(seqs)} sequences")
    print("-" * 72)
    rows = []
    for s in seqs:
        out = args.out_root / s.name / "tracks" / encode_track_filename(lib.NAME, args.detector, reid)
        if out.exists() and not args.overwrite and args.no_eval:
            print(f"    [{s.name}]  exists, skipped")
            continue
        t0 = time.perf_counter()
        lines = run_sequence(lib.NAME, params, s)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text("\n".join(lines))
        msg = f"    [{s.name}]  {len(lines):>6} rows  {time.perf_counter() - t0:5.1f}s"
        if not args.no_eval and s.gt_file is not None:
            from evaluate import evaluate_sequence
            m = evaluate_sequence(lines, s.gt_file, s.seq_info, occlusion_aware=True)
            rows.append(m)
            msg += (f"   MOTA={m['MOTA']:>7.4f}  IDF1={m['IDF1']:>7.4f}"
                    f"  HOTA={m['HOTA']:>7.4f}  IDSW={int(m['IDSW'])}")
        print(msg)
    if rows:
        print("-" * 72)
        print(f"  AGGREGATE  MOTA={np.mean([r['MOTA'] for r in rows]):.4f}  "
              f"IDF1={np.mean([r['IDF1'] for r in rows]):.4f}  "
              f"HOTA={np.mean([r['HOTA'] for r in rows]):.4f}  "
              f"IDSW={sum(int(r['IDSW']) for r in rows)}  FN={sum(int(r['FN']) for r in rows)}  "
              f"FP={sum(int(r['FP']) for r in rows)}")


def _embeddings_for(seq: Seq, reid: str, detector: str, cached_only: bool) -> dict:
    """Cached embeddings. When allowed, compute and store a missing cache (GPU)."""
    path = EMB_ROOT / f"{reid}__{detector}" / f"{seq.name}.npz"
    if path.exists() or cached_only:
        return load_embeddings(reid, detector, seq.name)
    from reid_embedding_cache import load_or_compute_embeddings
    from reid_staging import stage_reid_weights
    from tracker_params import REID_WEIGHTS, REID_STAGE_STEMS
    weights = stage_reid_weights(REID_WEIGHTS[reid], REID_STAGE_STEMS[reid])
    return load_or_compute_embeddings(seq.name, seq.det_file, seq.img_dir, weights,
                                      EMB_ROOT / f"{reid}__{detector}")[0]


# ── Tuner ────────────────────────────────────────────────────────────────────

def study_stem(name: str, manifest: Path, detector: str, reid: str | None) -> str:
    return f"{name}_{STUDY_TAG}_{manifest.stem}_{detector}" + (f"_{reid}" if reid else "")


def _fmt_eta(s: float) -> str:
    h, rem = divmod(max(0, int(s)), 3600)
    m, sec = divmod(rem, 60)
    return f"{h}h{m:02d}m{sec:02d}s" if h else (f"{m}m{sec:02d}s" if m else f"{sec}s")


def _start_trial(path: Path, lib) -> tuple[dict, dict]:
    """(Optuna values, params dict) of the best trial of the study of ``path`` (``--start``)."""
    import optuna
    body = json.loads(path.read_text())
    db = path.with_name(path.name.replace("_best_params.json", ".db"))
    if not db.is_file():
        sys.exit(f"[ERROR] --start {path}: no study file {db.name} beside it")
    old = optuna.load_study(study_name=db.stem, storage=f"sqlite:///{db}")
    values = old.trials[body["best_trial"]].params
    # The trial number of the old study: a lib may fix a key by the trial number (sfsort_lib, the cap of trial 0).
    params = lib.suggest(optuna.trial.FixedTrial(values, number=body["best_trial"]))
    if json.dumps(params, sort_keys=True) != json.dumps(body["params"], sort_keys=True):
        sys.exit(f"[ERROR] --start {path}: trial {body['best_trial']} does not give its stored params dict again")
    return values, params


def tune_main(lib) -> None:
    """Command line of ``scripts/tuning/tune_<name>.py`` (Optuna TPE, train role only)."""
    import optuna
    from seq_pool import SeqPool
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    ap = argparse.ArgumentParser(description=f"Tune {lib.NAME} (BoxMOT 26) with Optuna.")
    ap.add_argument("--detector", default=DETECTOR)
    if lib.USES_REID:
        ap.add_argument("--reid", default=REID_KEY)
    n_def, t_def = getattr(lib, "N_TRIALS", 500), getattr(lib, "TIMEOUT", 43200)
    ap.add_argument("--n-trials", type=int, default=n_def, help=f"Trials of the study in total (default {n_def}).")
    ap.add_argument("--timeout", type=int, default=t_def, help=f"Seconds for this call (default {t_def}).")
    ap.add_argument("--workers", type=int, default=1, help="Sequence processes (SeqPool).")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--fresh", action="store_true", help="Delete the study and start again.")
    ap.add_argument("--split-manifest", type=Path, default=SPLIT_MANIFEST)
    ap.add_argument("--storage-dir", type=Path, default=OPTUNA_DIR,
                    help="Folder of the .db, the trial log and the best-params file.")
    ap.add_argument("--limit-seqs", type=int, default=None, help="First N train sequences (tests).")
    ap.add_argument("--objective", choices=("idsw_fn", "j"), default="idsw_fn",
                    help="idsw_fn: IDSW + an FN term (default). j: the objective J, occlusion-aware (module docstring).")
    ap.add_argument("--start", type=Path, default=None,
                    help="A *_best_params.json (its .db beside it): trial 0 is the best trial of that study.")
    ap.add_argument("--patience", type=int, default=0,
                    help="Stop when this many trials pass with no better objective than the best trial (0 = off).")
    args = ap.parse_args()
    use_j = args.objective == "j"

    reid = args.reid if lib.USES_REID else None
    manifest = args.split_manifest.resolve()
    stem = study_stem(lib.NAME, manifest, args.detector, reid)
    out = args.storage_dir
    out.mkdir(parents=True, exist_ok=True)
    csv_path, json_path, db_path = (out / f"{stem}_trial_log.csv", out / f"{stem}_best_params.json",
                                    out / f"{stem}.db")
    print("=" * 72)
    print(f"  {lib.NAME} (BoxMOT 26) tuning  (Optuna TPE, seed {args.seed})")
    print(f"  Study   : {stem}")
    print(f"  Split   : {manifest.name}   train role only")
    print(f"  Objective: {args.objective}   start: {args.start or 'upstream defaults'}   patience: {args.patience or 'off'}")
    print("=" * 72)
    train = load_sequences({"train"}, args.detector, reid, manifest, limit=args.limit_seqs)
    if not train:
        sys.exit("[ERROR] No train sequences.")
    print(f"  TRAIN: {len(train)} sequences, {sum(s.seq_info['seq_length'] for s in train)} frames")

    pool = SeqPool(lambda i, p: eval_sequence(lib.NAME, p, train[i], occlusion_aware=use_j), len(train),
                   workers=args.workers, cost=[s.seq_info["seq_length"] for s in train])
    print(f"  Workers : {pool.workers}")

    def evaluate(params: dict) -> dict:
        return aggregate(pool.map(params))

    if args.fresh:
        for f in (db_path, csv_path, json_path):
            f.unlink(missing_ok=True)
    study = optuna.create_study(study_name=stem, storage=f"sqlite:///{db_path}", load_if_exists=True,
                                direction="minimize",
                                sampler=optuna.samplers.TPESampler(seed=args.seed))
    # A new seed on each resume: the same seed would repeat the random start trials.
    study.sampler = optuna.samplers.TPESampler(seed=args.seed + len(study.trials))
    if study.user_attrs.get("objective", "idsw_fn") != args.objective and (study.trials or study.user_attrs):
        sys.exit(f"[ERROR] {db_path.name} is a study of the objective {study.user_attrs.get('objective', 'idsw_fn')}: "
                 "use another --storage-dir")
    study.set_user_attr("objective", args.objective)
    base_agg = None
    start_values, start_params = _start_trial(args.start, lib) if args.start else (lib.enqueue(), lib.DEFAULTS)
    # J: the reference is trial 0 (the start). idsw_fn: the upstream defaults, or the baseline params of the lib.
    base_params = start_params if use_j else getattr(lib, "fn_baseline_params", lambda: lib.DEFAULTS)()
    if use_j and "fn_ref" not in study.user_attrs:
        print("  J reference on train: trial 0 ...")
        t0 = time.perf_counter()
        base_agg = evaluate(base_params)
        study.set_user_attr("fn_ref", base_agg["FN"])
        study.set_user_attr("fp_ref", base_agg["FP"])
        study.set_user_attr("start", str(args.start) if args.start else "upstream defaults")
        print(f"    IDSW={int(base_agg['IDSW'])}  ID_reuse={int(base_agg['ID_reuse'])}  FN={int(base_agg['FN'])}  "
              f"FP={int(base_agg['FP'])}  HOTA={base_agg['HOTA_mean']:.3f}  ({time.perf_counter() - t0:.0f}s)")
    if not use_j and "fn_baseline" not in study.user_attrs:
        # A lib may set ``fn_baseline_params()`` and ``FN_BASELINE_HOW`` (see boosttrack_lib).
        print("  FN baseline on train: " + getattr(lib, "FN_BASELINE_HOW", "upstream defaults") + " ...")
        t0 = time.perf_counter()
        base_agg = evaluate(base_params)
        if base_params != lib.DEFAULTS:
            print("  Trial 0 (upstream defaults) is evaluated apart from the baseline.")
        study.set_user_attr("fn_baseline", base_agg["FN"])
        study.set_user_attr("fn_baseline_how", getattr(lib, "FN_BASELINE_HOW", "upstream defaults"))
        print(f"    IDSW={int(base_agg['IDSW'])}  FN={int(base_agg['FN'])}  "
              f"HOTA={base_agg['HOTA_mean']:.3f}  ({time.perf_counter() - t0:.0f}s)")
    fn_baseline = float(study.user_attrs["fn_ref" if use_j else "fn_baseline"])
    fp_ref = float(study.user_attrs["fp_ref"]) if use_j else None
    if not study.trials:
        study.enqueue_trial(start_values)

    cols = ["trial", "objective", "IDSW", *(["ID_reuse"] if use_j else []), "FN", "FP", "MOTA_mean", "IDF1_mean",
            "HOTA_mean", *sorted(lib.DEFAULTS), "elapsed_s"]
    new_log = not csv_path.exists()
    fh = csv_path.open("a", newline="", encoding="utf-8")
    writer = csv.DictWriter(fh, fieldnames=cols)
    if new_log:
        writer.writeheader()
        fh.flush()
    times: list[float] = []

    done = sum(t.state == optuna.trial.TrialState.COMPLETE for t in study.trials)
    remaining = max(0, args.n_trials - done)
    print(f"  Trials  : {done} done, {remaining} to run (timeout {args.timeout}s)")
    print("-" * 72)

    def objective(trial) -> float:
        params = lib.suggest(trial)
        if trial.number == 0 and args.start:
            params = start_params            # exactly the start, also for a key that a lib fixes by the trial number
        if params is None:
            print(f"  trial {trial.number:4d} | invalid combination, penalty {PENALTY:.0f}")
            return PENALTY
        t0 = time.perf_counter()
        # Trial 0 equals the baseline run when the baseline params are the defaults: reuse it.
        reuse = base_agg is not None and params == base_params and (use_j or params == lib.DEFAULTS)
        try:
            agg = base_agg if reuse else evaluate(params)
        except ValueError as exc:   # a config that BoxMOT refuses
            if trial.number == 0:
                raise
            print(f"  trial {trial.number:4d} | invalid config ({str(exc)[:80]}), penalty {PENALTY:.0f}")
            return PENALTY
        el = time.perf_counter() - t0
        if use_j:
            from evaluate import j_objective
            obj = j_objective(agg["IDSW"], agg["ID_reuse"], agg["FN"], agg["FP"], fn_baseline, fp_ref)
        else:
            obj = objective_value(agg, fn_baseline)
        writer.writerow({"trial": trial.number, "objective": round(obj, 4),
                         "IDSW": int(agg["IDSW"]), **({"ID_reuse": int(agg["ID_reuse"])} if use_j else {}),
                         "FN": int(agg["FN"]), "FP": int(agg["FP"]),
                         "MOTA_mean": round(agg["MOTA_mean"], 4), "IDF1_mean": round(agg["IDF1_mean"], 4),
                         "HOTA_mean": round(agg["HOTA_mean"], 4),
                         **{k: json.dumps(v) if isinstance(v, (tuple, list)) else v
                            for k, v in params.items()},
                         "elapsed_s": round(el, 1)})
        fh.flush()
        times.append(el)
        print(f"  trial {trial.number:4d} | obj={obj:8.2f} IDSW={int(agg['IDSW']):4d}  "
              + (f"reuse={int(agg['ID_reuse']):3d}  FP={int(agg['FP']):4d}  " if use_j else "") +
              f"FN={int(agg['FN']):4d}  MOTA={agg['MOTA_mean']:6.3f}  IDF1={agg['IDF1_mean']:6.3f}  "
              f"HOTA={agg['HOTA_mean']:6.3f}  ({el:.0f}s)", flush=True)
        trial.set_user_attr("params", json.dumps(params))
        return obj

    try:
        if remaining:
            def stop_on_patience(st, tr) -> None:      # trial numbers of the storage: it continues after a resume
                if tr.number - st.best_trial.number >= args.patience:
                    print(f"  [EARLY STOP] no better objective in {args.patience} trials since trial "
                          f"{st.best_trial.number}", flush=True)
                    st.stop()
            study.optimize(objective, n_trials=remaining, timeout=args.timeout,
                           callbacks=[stop_on_patience] if args.patience > 0 else [])
    finally:
        fh.close()
        pool.close()

    complete = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE
                and t.value is not None and t.value < PENALTY]
    if not complete:
        sys.exit("[ERROR] No valid trial.")
    best = min(complete, key=lambda t: t.value)
    row = {}
    with csv_path.open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if int(r["trial"]) == best.number:
                row = r
    json_path.write_text(json.dumps({
        "best_trial": best.number, "best_objective": best.value,
        "IDSW": int(row["IDSW"]) if row else None, "FN": int(row["FN"]) if row else None,
        **({"objective": "j", "ID_reuse": int(row["ID_reuse"]), "FP": int(row["FP"]), "fn_ref": fn_baseline,
            "fp_ref": fp_ref, "start": study.user_attrs.get("start"), "patience": args.patience} if use_j and row else {}),
        "MOTA_mean": float(row["MOTA_mean"]) if row else None,
        "IDF1_mean": float(row["IDF1_mean"]) if row else None,
        "HOTA_mean": float(row["HOTA_mean"]) if row else None,
        "params": json.loads(best.user_attrs["params"]),
        **({} if use_j else {"fn_baseline": fn_baseline, "fn_baseline_how": study.user_attrs.get("fn_baseline_how")}),
        "detector_stem": args.detector, "reid": reid or "none",
        "mods": [], "split_manifest": _rel(manifest), "n_train_seqs": len(train),
        "n_trials": sum(t.state.name == "COMPLETE" for t in study.trials), "tracker_backend": "boxmot26",
    }, indent=2))
    print("-" * 72)
    print(f"  Best trial {best.number}  obj={best.value:.2f}")
    print(f"  Saved: {json_path}")
    print(f"  Log  : {csv_path}")
    if times:
        print(f"  Mean seconds for a trial: {sum(times) / len(times):.1f}")


def _rel(path: Path) -> str:
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)
