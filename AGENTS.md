# sac-vessel-tracking

Code and results of the paper "Vessel tracking from a static shore camera: Reducing identity errors under occlusion and at the image border": multi-object tracking of vessels on 89 annotated sequences of one static camera. The main comparison has eleven runs on the same RF-DETR boxes: TrackTrack without and with the modifications `uncert` and `edge`, and nine BoxMOT trackers.

## Read when

| When you | Read |
|---|---|
| look for a number of the paper or the command that computes it | `README.md`, `docs/paper_tables.md` |
| run a tracker, a search or a check | `docs/reproduce.md` |
| need a metric, the objective J or the split | `docs/evaluation.md` |
| change a tracker, a rule, a parameter or a track filename | `docs/trackers.md` |
| look for a file or a data format | `docs/data.md` |
| need the models | `docs/models.md` |

The docstring of a script and its `--help` are the reference for its options.

## Rules for changes

- `MOTdataset/` and `results/dataset_splits/` are inputs. Leave them as they are.
- `evaluate.py::evaluate_sequence` is the only evaluator. The reported numbers use `occlusion_aware=True` and count identity errors as IDSW + ID reuse.
- A search uses the train sequences only, and val selects the configuration. A test number never chooses a parameter or a configuration.
- With all rules off, the tracks equal those of TrackTrack byte by byte. A new rule is off by default and keeps this property: `python scripts/analysis/check_modifications.py --off --causal`.
- After a change to `tracktrack_lib.py`, `detector_uncertainty_lib.py` or `edge_reuse_lib.py`, `python scripts/tracking/run_tracktrack.py --runs all` must give the committed tracks (for the inputs with GT boxes: the committed hashes; `docs/reproduce.md` names the few files that differ between machines).
- A rule uses the image border, the track history and the boxes, and no fact of this scene. The camera is static, so camera-motion compensation stays off in every tracker.
- `scripts/tracker_params.py` returns the parameters of a run only when the run has its own search. Keep it strict.
- The name of a track file is the identity of a run. `scripts/track_naming.py` holds the grammar.

## Environment

Python 3.12 in `.venv` (`README.md`, "Install"). vLLM, autoawq and gptqmodel pin another torch and break `boxmot`: keep them out of this environment. Searches and embedding caches use some GB of memory.
