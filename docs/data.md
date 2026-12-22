# Data

## The dataset

*Saint Anthony's Channel MOT* v2.0 has 89 sequences of one static camera, 1920 x 1080 pixels, 25 frames per second. It is open on Zenodo (CC BY-NC 4.0) as two records that belong together:

| Record | Archives |
|---|---|
| train and val: [10.5281/zenodo.25518926](https://doi.org/10.5281/zenodo.25518926) | `SaintAnthonysChannelMOT_v2.0_train.zip` (28.6 GB), `SaintAnthonysChannelMOT_v2.0_val.zip` (10.4 GB) |
| test: [10.5281/zenodo.25518804](https://doi.org/10.5281/zenodo.25518804) | `SaintAnthonysChannelMOT_v2.0_test.zip` (12.9 GB) |

Each archive holds a folder `MOTdataset/`. Unzip all three in the root of this repository:

```bash
for r in train val test; do unzip SaintAnthonysChannelMOT_v2.0_$r.zip -d .; done
find MOTdataset -name '*.jpg' | wc -l                # 100035
python scripts/detection/detect_cache_check.py       # 89 of 89 sequences have boxes and GT
```

```
MOTdataset/<sequence>/img1/*.jpg      the frames
MOTdataset/<sequence>/gt/gt.txt       frame, id, x, y, w, h, conf, class, visibility
MOTdataset/<sequence>/seqinfo.ini     frame rate, length, image size
```

The names of the images of `vid2_*` and `vid3_*` are frame numbers of the source clip (`00628.jpg` is frame 628). All other sequences start at frame 1. The GT, the boxes and the tracks use the same numbers.

The evaluation needs the image names (for the first frame number) but does not open the images. Only new boxes and new embeddings read the pixels.

## Files in this repository

| Path | Content |
|---|---|
| `results/<sequence>/det/det_RFDETRLargeVesselMega.txt` | the RF-DETR boxes: `frame,-1,x,y,w,h,score,-1,-1,-1` |
| `results/<sequence>/tracks/*.txt` | the track files of the nine BoxMOT trackers and of the eight TrackTrack configurations on RF-DETR boxes ([names](trackers.md#names-of-the-runs)) |
| `results/dataset_splits/` | the split, and the source clip of each sequence |
| `results/optuna/<tracker>_boxmot26_*` | search log, best trial and selected trial of each BoxMOT tracker; `boxmot26_idsw_fn/` holds the first step of each search |
| `results/optuna/tracktrack_unlocked_entries.json` | the 24 TrackTrack configurations, with their metrics |
| `results/optuna/tracktrack_unlocked_trial0.json` | the start of the first TrackTrack searches |
| `results/optuna/tracktrack_gt_tracks.sha256` | hashes of the track files on GT boxes |
| `results/uncert/models/` | the fitted estimator of `uncert`, its report, and the model of the simulated detector errors |
| `results/fvessel/` | FVessel: boxes, tracks and metrics ([README](../results/fvessel/README.md)) |
| `docs/detector_training_data.json` | the training data of the detector |

## Files that are not in this repository

- **The dataset**: on Zenodo (above).
- **The models**: on request ([`models.md`](models.md)).
- **The boxes and the track files of the inputs with GT boxes.** They hold the GT boxes of the dataset. The scripts make them again: the boxes need the dataset, and the tracks also need the ReID models ([`reproduce.md`](reproduce.md#4-inputs-with-gt-boxes-d-m)).
- **The embedding cache**, `results/reid_embedding_cache/<reid>__<detector>/<sequence>.npz` (about 2.4 GB). `scripts/reid/precompute_detection_embeddings.py` makes it with the ReID models. A cache belongs to one set of boxes.
- **`local_data/`**: the working folder of the scripts, for the inputs of the searches, their studies and reruns.
