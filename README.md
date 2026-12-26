# Vessel tracking from a static shore camera

Code and results of the paper *Vessel tracking from a static shore camera: Reducing identity errors under occlusion and at the image border* by Matej Fabijanić and Fausto Ferreira, submitted to the journal *Image and Vision Computing*.

A static camera looks at Saint Anthony's Channel near Šibenik, Croatia. Vessels hide each other, and one vessel can exit at the image border while another one enters. In both situations a tracker can give the ID of one vessel to another vessel. The paper adds two modifications to the tracker [TrackTrack](https://github.com/kamkyu94/TrackTrack):

- **`uncert`** estimates an uncertainty for each detected box, and its rules handle doubtful boxes and hidden vessels ([`scripts/detector_uncertainty_lib.py`](scripts/detector_uncertainty_lib.py)).
- **`edge`** keeps the track of an exiting vessel from taking the box of an entering one ([`scripts/edge_reuse_lib.py`](scripts/edge_reuse_lib.py)).

![A vessel exits at the left image border and another one enters there, without and with the edge modification](docs/figures/border_handover.gif)

*Sequence `ovl2_0003` (val). Left: `edge` is off, and the track of the exiting vessel (ID 1) moves to the entering one, an ID reuse. Right: `edge` is on, track 1 ends, and the entering vessel gets ID 2. Red marks an identity error against the ground truth.*

## Results

Identity errors (ID switches + ID reuse) on 47 train, 19 val and 23 test sequences, and all metrics on test. All trackers get the same RF-DETR boxes, and those that use appearance get the same embeddings. Each tracker is tuned on train and selected on val, so the train and val columns are not independent results. This is Table 4 of the paper; the other tables are in [`docs/paper_tables.md`](docs/paper_tables.md).

| Tracker | ReID | Identity errors, train | Identity errors, val | IDSW | ID reuse | Identity errors | FN | FP | HOTA | MOTA | IDF1 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Deep OC-SORT | yes | 46 | 34 | 21 | 5 | 26 | 1444 | 273 | 83.74 | 93.49 | 88.64 |
| OC-SORT | no | 43 | 25 | 18 | **1** | 19 | 1562 | **248** | 86.18 | 93.21 | 92.71 |
| Hybrid-SORT | yes | 40 | 28 | 12 | 7 | 19 | **926** | 626 | 83.72 | 93.94 | 88.85 |
| StrongSORT | yes | 33 | 22 | 13 | 5 | 18 | 1426 | 402 | 85.06 | 93.18 | 91.11 |
| BoostTrack | yes | 38 | 19 | 12 | 4 | 16 | 1139 | 381 | 85.96 | 94.22 | 91.39 |
| SFSORT | no | 47 | 30 | 10 | 5 | 15 | 1071 | 466 | 85.66 | 94.12 | 90.92 |
| OccluBoost | yes | 39 | 17 | 7 | 2 | 9 | 1038 | 562 | 87.32 | 94.02 | **94.54** |
| BoT-SORT | yes | 31 | 16 | 7 | 3 | 10 | 963 | 626 | 85.33 | 93.93 | 92.29 |
| ByteTrack | no | 27 | 12 | 6 | 2 | 8 | 1077 | 579 | 84.40 | 93.91 | 90.85 |
| TrackTrack | yes | 28 | 15 | 5 | **1** | 6 | 994 | 524 | 87.21 | **94.44** | 93.58 |
| TrackTrack + uncert + edge (ours) | yes | **11** | **7** | **3** | **1** | **4** | 973 | 547 | **87.75** | 94.17 | 94.40 |

An ID reuse is the move of a tracker ID from one vessel to a vessel that has had no ID before. The CLEAR MOT metrics do not count it. All metrics use the occlusion-aware evaluation of the paper ([`docs/evaluation.md`](docs/evaluation.md)).

The difference between the last two rows on test is two identity errors, and it is not significant (sign test over the sequences, p = 1.0 on test and 0.125 on val).

## What you need

| You have | You can |
|---|---|
| this repository | read every table ([`docs/paper_tables.md`](docs/paper_tables.md)), the RF-DETR boxes, the tracks on these boxes, the search logs and the selected parameters |
| + the dataset | compute Tables 1, 4, 5, A.2 and C.1 to C.3 from the track files; run ByteTrack, OC-SORT and SFSORT again |
| + the two ReID models | compute Table 2; run every tracker and every search again, also on the ground-truth (GT) boxes |
| + the detector | make the RF-DETR boxes again |

**Ground truth (GT).** The GT boxes are part of the dataset on Zenodo (`gt/gt.txt` of each sequence). The runs on GT boxes (Table B.1 and two of the three inputs of Table 7) use boxes and tracks made from them. This repository has their metrics and the hashes of their track files, and [`docs/reproduce.md`](docs/reproduce.md#4-inputs-with-gt-boxes-d-m) gives the commands that make the files.

**Dataset.** *Saint Anthony's Channel MOT* v2.0, CC BY-NC 4.0, is open on Zenodo as two records: train and val ([10.5281/zenodo.25518926](https://doi.org/10.5281/zenodo.25518926)) and test ([10.5281/zenodo.25518804](https://doi.org/10.5281/zenodo.25518804)). Example clips: <https://mf1999.github.io/sac-datasets/mot/>. The appearance models are trained on *Saint Anthony's Channel ReID* ([10.5281/zenodo.24979736](https://doi.org/10.5281/zenodo.24979736)), which the code here does not need. Unzip the three MOT archives in the root of this repository, so that the sequences are in `MOTdataset/` ([`docs/data.md`](docs/data.md)).

**Models.** The detector and the two ReID models are available on request for non-commercial use: [request form](https://docs.google.com/forms/d/e/1FAIpQLSfBs3mx6xUPMESc1VDrHqGl3VDPjuHcrxTLIKz0tDEJb16nKw/viewform). [`docs/models.md`](docs/models.md) describes them.

| Model | Name in the code | Path |
|---|---|---|
| RF-DETR Large, vessel detector | `RFDETRLargeVesselMega` | `weights/RFDETRLargeVesselMega.pth` |
| CLIP-ReID, the appearance model of the trackers | `clipreid_sibenikreid418` | `weights/reid/clipreid_sibenikreid418.pth` |
| D2InterNet, the second appearance model of `uncert` | `shipreid2400_sibenikreid418` | `weights/reid/shipreid2400_sibenikreid418.pth` |

## Install

Python 3.12 on Linux. The trackers and the searches run on the CPU. New boxes and new embeddings need a CUDA GPU (6 GB are enough).

```bash
git clone --recurse-submodules https://github.com/mf1999/sac-vessel-tracking.git
cd sac-vessel-tracking
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install -e rf-detr                 # only to make new RF-DETR boxes
python scripts/evaluate.py --self-check
```

`requirements.txt` installs the default build of PyTorch. For another build (CPU only, or another CUDA version), install `torch` and `torchvision` [as PyTorch describes](https://pytorch.org/get-started/locally/) before it.

## Reproduce the paper

Run each command from the root of the repository. [`docs/paper_tables.md`](docs/paper_tables.md) has their output.

| Table or number of the paper | Command | Needs |
|---|---|---|
| all tables except Tables 2 and 3 | `python scripts/analysis/paper_tables.py` | dataset |
| 6, 7, 8, A.1, B.1, D.1 | `python scripts/analysis/paper_tables.py --table 6 7 8 A.1 B.1 D.1` | this repository |
| 1, 4, 5, A.2, C.1, C.2, C.3 | `python scripts/analysis/paper_tables.py --table 1 4 5 A.2 C.1 C.2 C.3` | dataset |
| 2 (how often each rule acts) | `python scripts/analysis/rule_counts.py` | dataset, ReID models |
| 3 (time per frame; the parameters and GFLOPs have no script) | `python scripts/analysis/time_per_frame.py` | dataset, all models, GPU |
| numbers in the text: other evaluation settings, sign tests, association precision, pooled metrics | `python scripts/analysis/paper_tables.py --table text` | dataset |
| Appendix D.4: without the uncertainty veto, the overlap re-check or the second appearance model | `python scripts/analysis/rule_counts.py --without` | dataset, ReID models |
| Appendix D.3: the eleven candidates of the estimator | [`results/uncert/models/estimator_reid_report.md`](results/uncert/models/estimator_reid_report.md) | this repository |
| not in the paper: all parameters and fixed constants (Tables S.1 to S.5 of [`docs/trackers.md`](docs/trackers.md#rules-of-the-modifications)) | `python scripts/analysis/paper_tables.py --table S.1 S.2 S.3 S.4 S.5` | this repository |

The times depend on the computer. Those of the paper are from an NVIDIA RTX 4070 Ti SUPER and an AMD Ryzen 9 7900. The docstring of `time_per_frame.py` explains the effect of the memory allocator.

`paper_tables.py` reads the committed track files and the stored metrics. To run the trackers and compare the new track files with the committed ones byte by byte:

```bash
python scripts/reid/precompute_detection_embeddings.py --detector RFDETRLargeVesselMega   # once, GPU
python scripts/tracking/run_tracktrack.py                    # TrackTrack without and with both modifications
python scripts/tracking/run_bytetrack.py --no-eval --out-root local_data/rerun
for f in local_data/rerun/*/tracks/bytetrack__*.txt; do cmp "$f" "results/${f#local_data/rerun/}"; done
```

[`docs/reproduce.md`](docs/reproduce.md) has the full sequence: all nine BoxMOT trackers, the 24 TrackTrack configurations, the inputs with GT boxes, FVessel, the estimator and the searches.

## Layout

| Path | Content |
|---|---|
| `scripts/tracktrack_lib.py` | TrackTrack as run in the paper, with the calls of the two modifications |
| `scripts/detector_uncertainty_lib.py`, `scripts/edge_reuse_lib.py` | `uncert` and `edge` |
| `scripts/boxmot_lib.py`, `scripts/<tracker>_lib.py` | the nine BoxMOT trackers: shared code, default values and search spaces |
| `scripts/evaluate.py` | the evaluation protocol |
| `scripts/tracker_params.py` | the selected parameters of each tracker |
| `scripts/{detection,reid,tracking,tuning,analysis}/` | boxes, embeddings, tracker runs, searches, tables and checks |
| `results/<sequence>/` | the RF-DETR boxes and the tracks on them |
| `results/optuna/` | search logs and selected parameters; `tracktrack_unlocked_entries.json` has the 24 TrackTrack configurations |
| `results/fvessel/` | boxes, tracks and metrics on [FVessel](https://github.com/gy65896/FVessel) |
| `docs/` | [reproduce](docs/reproduce.md), [trackers and rules](docs/trackers.md), [evaluation](docs/evaluation.md), [data](docs/data.md), [models](docs/models.md), [tables](docs/paper_tables.md) |
| `TrackTrack/`, `boxmot/`, `rf-detr/` | submodules: forks of TrackTrack and BoxMOT v26 with small changes ([`docs/trackers.md`](docs/trackers.md)), and RF-DETR |

## Limits of the results

- The detector saw frames of this dataset: all frames of 6 test and 8 val sequences are in its training data, and all frames of 4 test sequences and 1 val sequence in its validation data (Table A.2). The counts on these sequences may be optimistic, for every tracker alike.
- Six train sequences share vessels with the training or validation data of the ReID models. No val or test sequence does.
- The searches use the 47 train sequences, and val selects the configuration; neither step uses a test sequence. The start configurations of TrackTrack come from earlier tuning rounds on the same footage, with other splits, in which six of the present test sequences had the train or val role.
- All annotated data come from one camera. FVessel (Table 8) is the only test on another waterway.

## Citation

```bibtex
@article{fabijanic2027vessel,
  author  = {Fabijani{\'c}, Matej and Ferreira, Fausto},
  title   = {Vessel tracking from a static shore camera: {R}educing identity errors under occlusion and at the image border},
  journal = {Image and Vision Computing},
  year    = {2027},
  note    = {Submitted}
}
```

## License

- **Code**: Copyright 2026 University of Zagreb Faculty of Electrical Engineering and Computing. GNU Affero General Public License v3.0 ([`LICENSE`](LICENSE)), the license of BoxMOT. The submodules keep the licenses of their upstream projects.
- **`results/`**: [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/).
- **Dataset** (Copyright 2026 University of Zagreb Faculty of Electrical Engineering and Computing and Ruđer Bošković Institute) and **models** (Copyright 2026 University of Zagreb Faculty of Electrical Engineering and Computing): CC BY-NC 4.0, non-commercial use only. The rightholders consider the training or fine-tuning of machine learning models for commercial products or services a commercial use.

Contact, also for a commercial license: Matej.Fabijanic@fer.unizg.hr.

## Funding

This work was supported by the Croatian Science Foundation under the project number HRZZ-DOK-2023-10-6296. It was also partly supported by the European Union under the Horizon Europe Teaming for Excellence project MARBLE (Grant Agreement No. 101136349) and by the NextGenerationEU framework through the project "POmorski Siguran autonomni sustav za Ekologiju, IDentifikaciju, Očuvanje i Nadzor zaštićenih područja (POSEIDON)" (NPOO 581-16939) at the University of Zagreb Faculty of Electrical Engineering and Computing. The project "Young Researchers' Career Development Project – Training of Doctoral Students" is funded by the European Union – NextGenerationEU, through the National Recovery and Resilience Plan 2021–2026 (NPOO). Funded by the European Union. However, the views and opinions expressed are solely those of the author(s) and do not necessarily reflect those of the European Union, the European Commission or the European Research Executive Agency (REA). Neither the European Union nor the granting authorities can be held responsible for them.

## Acknowledgment

The authors thank Dr. Neven Cukrov and Tomislav Bulat of the Ruđer Bošković Institute, who collected the footage of Saint Anthony's Channel at the Martinska Research Station of the institute.
