# FVessel

The eleven runs of the main comparison on the public dataset FVessel V1.0 (Table 6 of the paper): 26 videos of shore cameras on an inland waterway, with one labelled frame per second. Every tracker runs with the parameters tuned on Saint Anthony's Channel MOT. Nothing is tuned, fitted or selected on FVessel.

- Source: <https://github.com/gy65896/FVessel>, <https://huggingface.co/datasets/gy65896/FVessel> (`FVessel_V1.0.zip`)
- Reference: Y. Guo, R. W. Liu, J. Qu, Y. Lu, F. Zhu, Y. Lv, "Asynchronous Trajectory Matching-Based Multimodal Maritime Data Fusion for Vessel Traffic Surveillance in Inland Waterways", IEEE Transactions on Intelligent Transportation Systems, 2023, doi:10.1109/TITS.2023.3285415

This folder holds no frame, video or label of FVessel. Get them from the source.

## Files

| Path | Content |
|---|---|
| `fvNN/det/det_RFDETRLargeVesselMega.txt` | the RF-DETR boxes of Video-NN at 1920 x 1080 |
| `fvNN/tracks/<run>.txt` | the tracks of each run in the labelled frames, with the frame numbers of the video |
| `metrics.json` | the metrics of each run, in total and for each video |

## Protocol

- The trackers run on every frame, scaled from 2560 x 1440 to 1920 x 1080. The evaluation uses the labelled frames only.
- The detector finds 20,203 of the 31,895 labelled boxes (63.3 %, IoU of at least 0.5). Every tracker gets the same boxes and the same embeddings.
- The evaluation is that of the paper. No track of FVessel has a gap, so the standard evaluation gives the same numbers.
- The counts at one frame per second do not compare with those at 25 frames per second on Saint Anthony's Channel MOT.

## Reproduce

`python scripts/analysis/paper_tables.py --table 6` prints the table from `metrics.json`. To run the trackers again, unzip FVessel and convert it:

```bash
D=local_data/fvessel/data
python scripts/data_prep/convert_fvessel.py --src "<FVessel_V1.0>/01_Video+AIS"          # writes local_data/fvessel/data
python scripts/reid/precompute_detection_embeddings.py --detector RFDETRLargeVesselMega \
    --dataset-dir $D --results-dir results/fvessel                                       # GPU, about 8 GB on disk
python scripts/tracking/run_fvessel.py run --workers 4 --overwrite                       # the eleven runs
python scripts/tracking/run_fvessel.py eval --workers 4                                  # metrics.json
```

The boxes are in this folder. To make them again (GPU): `python scripts/detection/run_detector.py --model RFDETRLargeVesselMega.pth --dataset-dir $D --results-dir results/fvessel`.
