# Models

Three models made the boxes and the embeddings of the paper. They are available on request for non-commercial use (CC BY-NC 4.0): [request form](https://docs.google.com/forms/d/e/1FAIpQLSfBs3mx6xUPMESc1VDrHqGl3VDPjuHcrxTLIKz0tDEJb16nKw/viewform). The scripts read them from these paths:

| Name in the code | File |
|---|---|
| `RFDETRLargeVesselMega` | `weights/RFDETRLargeVesselMega.pth` |
| `clipreid_sibenikreid418` | `weights/reid/clipreid_sibenikreid418.pth` |
| `shipreid2400_sibenikreid418` | `weights/reid/shipreid2400_sibenikreid418.pth` |

## Detector: `RFDETRLargeVesselMega`

- **Model.** RF-DETR Large (submodule `rf-detr`), one class (vessel), input size 896 pixels. The boxes in `results/` have a score of at least 0.25.
- **Training.** Fine-tuned from the public RF-DETR Large weights on 306,414 images: 270,480 images of other datasets and 35,934 frames of an earlier version of the dataset of the paper. A validation set of 79,867 images chose the epoch. [`detector_training_data.json`](detector_training_data.json) lists the datasets and the sequences, and [`detector_datasets.bib`](detector_datasets.bib) their references (Tables A.1 and A.2).
- **Overlap with the evaluation.** All frames of 10 of the 23 test sequences and of 9 of the 19 val sequences are in the training or validation data. The counts on these sequences may be optimistic, for every tracker alike.
- **Use.** `python scripts/detection/run_detector.py --model RFDETRLargeVesselMega.pth`

## Appearance model: `clipreid_sibenikreid418`

- **Model.** [CLIP-ReID](https://github.com/Syliz517/CLIP-ReID) with a CLIP ViT-B/16 image encoder, input 192 x 384 pixels (height x width). The embedding is the feature before the batch-norm neck.
- **Training.** The 479 training identities of *Saint Anthony's Channel ReID* ([10.5281/zenodo.24979736](https://doi.org/10.5281/zenodo.24979736)). The weights of the image encoder are a WiSE-FT mix of two fine-tuned checkpoints, 0.8 of the first and 0.2 of the second. The first follows the CLIP-ReID recipe. The second also swaps the background of the crops and samples crops of the same clip. The 84 validation identities of the dataset selected the models.
- **Use.** The appearance embedding of every tracker that uses ReID.

## Second appearance model: `shipreid2400_sibenikreid418`

- **Model.** D2InterNet, the model of [ShipReID-2400](https://github.com/HuiGuanLab/ShipReID-2400), with a CLIP ViT-B/16 image encoder, input 256 x 256 pixels. Only the global image encoder is used.
- **Training.** The same training identities as the appearance model, not the ShipReID-2400 dataset.
- **Use.** Two rules of `uncert` compare its embeddings: the guard of the shape reset and the overlap re-check. No pair cost uses it.

## Overlap of the ReID data with the sequences

In the names of the two ReID models, `sibenikreid418` is the internal name of the ReID dataset. Six sequences share a vessel with its training or validation identities: `ovl1_0011`, `ovl2_0021`, `ovl2_0024`, `ovl5_0004`, `ovl6_0002` and `ovl7_0003`. All six are train sequences. Results with real ReID on these sequences are optimistic.

## Embeddings and cached files

`scripts/reid/precompute_detection_embeddings.py` computes the embedding of each box once and writes it to `results/reid_embedding_cache/`. The trackers and the searches read only this cache, so all trackers get the same embeddings. The loader links each checkpoint into `weights/reid_staged/` under a name that BoxMOT recognizes.
