# Reproduce the results

Run each command from the root of the repository, in the environment of the [README](../README.md#install). Each script describes its options with `--help`.

What each step needs: **D** the dataset in `MOTdataset/` ([`data.md`](data.md)), **M** the models in `weights/` ([`models.md`](models.md)), **G** a CUDA GPU. The other steps run on the CPU. The searches and the runs with several workers use some GB of memory, so choose `--workers` for your machine.

## 1. Tables from the committed track files (D)

```bash
python scripts/analysis/paper_tables.py --workers 8          # all tables except Tables 2 and 3
python scripts/analysis/paper_tables.py --table 4 C.3        # single tables
```

The output is in [`paper_tables.md`](paper_tables.md), and that of Tables S.1 to S.5 in [`trackers.md`](trackers.md). `python scripts/analysis/time_per_frame.py` (D, M, G) measures the times of Table 3.

## 2. Boxes and embeddings (D, M, G)

The RF-DETR boxes are in the repository. To make them again without a change to the committed files:

```bash
python scripts/detection/run_detector.py --model RFDETRLargeVesselMega.pth --out-stem rerun
```

Every tracker with ReID reads its embeddings from a cache. This command makes the caches of both models once:

```bash
python scripts/reid/precompute_detection_embeddings.py --detector RFDETRLargeVesselMega
```

## 3. Trackers on RF-DETR boxes (D, M)

The two TrackTrack rows of Table 4. The script writes to `local_data/rerun/` and compares each file with the committed one:

```bash
python scripts/tracking/run_tracktrack.py --workers 4
```

The nine BoxMOT trackers. ByteTrack, OC-SORT and SFSORT need no model:

```bash
for T in bytetrack ocsort sfsort; do
    python scripts/tracking/run_$T.py --no-eval --out-root local_data/rerun
done
for T in botsort deepocsort hybridsort strongsort boosttrack occluboost; do
    python scripts/tracking/run_$T.py --use-cached-embeddings --no-eval --out-root local_data/rerun
done
for f in local_data/rerun/*/tracks/*.txt; do cmp "$f" "results/${f#local_data/rerun/}"; done
```

No output of `cmp` means that all files are identical.

How often each rule of the modifications acts (Table 2), and the configuration without single parts (Appendix D.4):

```bash
python scripts/analysis/rule_counts.py --workers 8
python scripts/analysis/rule_counts.py --without --workers 8
```

## 4. Inputs with GT boxes (D, M)

The boxes and the tracks of these inputs hold the GT boxes of the dataset, so they are not in the repository. These commands make the boxes, from the dataset alone:

```bash
python scripts/detection/gt_to_det_cache.py                                  # GT boxes
python scripts/detection/simulate_detector_errors.py gt-clean                # GT boxes with the identity of each box
for L in 0.25 0.5 1.0 2.0; do
    python scripts/detection/simulate_detector_errors.py set --level $L      # simulated detector errors
done
```

Each input then gets a folder with its boxes and its embeddings, `local_data/shadow/<input>` (about 9.5 GB for all eight). The inputs `*__real` need the models, and `GT__real` also the embeddings of the GT boxes (`precompute_detection_embeddings.py --detector GT`). The inputs `*__oracle` give one fixed random vector to each GT track; they take the length of the vector from the embedding cache of the RF-DETR boxes.

```bash
for R in RFDETR__real RFDETR__oracle GT__real GT__oracle \
         GTerr025__oracle GTerr050__oracle GTerr100__oracle GTerr200__oracle; do
    python scripts/tuning/build_study_root.py $R
done
python scripts/tracking/run_tracktrack.py --runs all --workers 4             # all 24 configurations
```

The script compares the tracks on GT boxes with the hashes in `results/optuna/tracktrack_gt_tracks.sha256`.

**Differences between machines.** On a second computer, 2,132 of the 2,136 files of the 24 configurations were byte-identical. The other four are train sequences of two configurations with RF-DETR boxes and oracle ReID: `ovl1_0010` and `ovl1_0011` (both modifications), and `ovl1_0011` and `ovl2_0022` (`uncert` only). The identity errors and FN are equal there, and FP differ by one box on `ovl2_0022`.

## 5. FVessel

[`results/fvessel/README.md`](../results/fvessel/README.md) gives the commands of Table 8.

## 6. Checks

```bash
python scripts/evaluate.py --self-check                                      # the evaluation protocol
python scripts/detector_uncertainty_lib.py --self-check                      # the features and rules of uncert
python scripts/edge_reuse_lib.py --self-check                                # the rules of edge
python scripts/analysis/check_modifications.py --off --causal --workers 4    # D, M: off = TrackTrack; no later frame
```

## 7. Searches (D, M)

Nobody needs the searches to compute the tables: the selected parameters are in the repository. All searches use seed 42 and the 47 train sequences, and val selects the configuration. The same command resumes a stopped search. [`evaluation.md`](evaluation.md) defines the objective J.

### BoxMOT trackers

Two steps for each tracker. The first minimizes IDSW with a penalty on FN (500 trials, 1000 for BoostTrack and OccluBoost). The second starts from the best trial of the first and minimizes J. It stops after 100 trials without a better value, or at 500 trials. Work in a copy of the repository: the tuners write to `results/optuna/`.

```bash
T="bytetrack botsort deepocsort hybridsort ocsort sfsort strongsort boosttrack occluboost"
bash scripts/tuning/run_boxmot_studies.sh --workers 4 --storage-dir results/optuna/boxmot26_idsw_fn $T
bash scripts/tuning/run_boxmot_studies.sh --workers 4 --j results/optuna/boxmot26_idsw_fn $T
python scripts/tuning/select_boxmot.py $T                                    # selection on val
python scripts/analysis/boxmot26_results.py                                  # train and val, default and tuned values
```

### TrackTrack

One search of all 16 parameters for each input. The first study stops after 150 trials without a better value (at 500 trials at most; on `RFDETR__real` it runs all 500), and the chain `tt__<input>` continues it to 3400 trials:

```bash
R=GTerr100__oracle; REID=oracle                                              # clipreid_sibenikreid418 for *__real
python scripts/tuning/tune_unlocked.py --tracker tt --reid $REID --root local_data/shadow/$R \
    --workers 4 --out-dir local_data/staged/studies/tt__$R                   # --patience 0 for RFDETR__real
python scripts/tuning/staged/chain.py tt__$R --workers 4
```

### TrackTrack with the modifications

`scripts/tuning/staged/chains.json` defines the searches as chains of studies, and `chain.py` runs one chain and then selects on val. A search has 98 parameters with the switches of the rules. Each chain starts from a configuration of the earlier tuning rounds (`scripts/tuning/staged/starts/`).

```bash
python scripts/tuning/staged/chain.py ref__$R --workers 4    # the start configuration: the reference of J
python scripts/tuning/staged/chain.py B__$R --workers 4      # six groups of parameters in turn, twice
python scripts/tuning/staged/chain.py U__$R --workers 4      # uncert only  (RFDETR__* and GT__*)
python scripts/tuning/staged/chain.py E__$R --workers 4      # edge only    (RFDETR__* and GT__*)
```

On all inputs except `RFDETR__real`, the chain first searches all parameters at once. The chains `A__RFDETR__real` (all parameters at once) and `C__<input>` (from a start with both modifications off) are further searches, and val selected none of them.

**Which configuration is in the paper.** The result of a chain replaces the start configuration when its val J is lower and its train J is not higher. When the val metrics are equal, the lower train J decides. The entries differ from a plain run of these commands in three points:

- On `GT__real`, `GT__oracle` and `RFDETR__oracle`, the TrackTrack configuration is the one of the first study (`select_unlocked.py --out-dir <study>` selects it on val).
- For each modification alone, the second candidate is the configuration with both modifications and the other one switched off (`tune_unlocked.py --mod-off`). It is the entry for `edge` on `RFDETR__oracle` and for `uncert` on `GT__real`.
- On `GTerr050__oracle` with both modifications, the authors took the result of the chain although its train J is 0.017 higher than that of the start. The paper states this exception (Appendix B).

`publish_unlocked.py --studies <folder>` compares the result of a chain with the entries file and the track files, and changes nothing without `--write`.

### The estimator of `uncert`

```bash
python scripts/tuning/fit_uncert_estimator.py --out local_data/uncert_fit
```

The committed estimator was fitted on the tracks of an earlier configuration of TrackTrack, so a new fit gives a different model. [`estimator_reid_report.md`](../results/uncert/models/estimator_reid_report.md) is the report of the committed one.
