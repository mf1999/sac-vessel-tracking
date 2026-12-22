## Reliability estimator, variant `reid`

Train: 76011 detection rows from tracktrack__RFDETRLargeVesselMega__clipreid_sibenikreid418__unlocked, 46 source clips, 8-fold grouped CV. Val: 28023 rows. Target: IoU with the best-IoU GT box; 0.044 of the train rows are below 0.5.

| model | CV Brier | fold Brier (min-max) | CV MAE | CV Brier on IoU<0.5 | CV AUC (IoU<0.5) | fit s |
|---|---|---|---|---|---|---|
| raw score | 0.0164 | 0.0103-0.0302 | 0.0584 | 0.1444 | 0.946 | 1 |
| raw score, isotonic | 0.0149 | 0.0102-0.0261 | 0.0595 | 0.1858 | 0.944 | 0 |
| logistic C=0.01 | 0.0140 | 0.0101-0.0221 | 0.0593 | 0.1611 | 0.940 | 5 |
| logistic C=0.1 | 0.0140 | 0.0102-0.0223 | 0.0593 | 0.1602 | 0.939 | 7 |
| logistic C=1.0 | 0.0140 | 0.0102-0.0223 | 0.0593 | 0.1600 | 0.939 | 7 |
| boosted trees depth=2 n=100 | 0.0125 | 0.0094-0.0189 | 0.0566 | 0.1555 | 0.965 | 1 |
| boosted trees depth=3 n=200 | 0.0119 | 0.0096-0.0172 | 0.0542 | 0.1355 | 0.968 | 2 |
| boosted trees depth=4 n=300 | 0.0117 | 0.0093-0.0163 | 0.0531 | 0.1293 | 0.969 | 4 |
| MLP hidden=16 | 0.0120 | 0.0098-0.0176 | 0.0536 | 0.1214 | 0.970 | 22 |
| MLP hidden=32 | 0.0127 | 0.0100-0.0177 | 0.0544 | 0.1304 | 0.965 | 21 |
| MLP hidden=64 | 0.0126 | 0.0100-0.0181 | 0.0538 | 0.1337 | 0.965 | 22 |

Selected: **boosted trees depth=4 n=300** (lowest CV Brier).

| on val | Brier | MAE | Brier on IoU<0.5 | AUC (IoU<0.5) |
|---|---|---|---|---|
| raw score | 0.0150 | 0.0580 | 0.1382 | 0.964 |
| raw score, isotonic | 0.0148 | 0.0590 | 0.1942 | 0.964 |
| boosted trees depth=4 n=300 | 0.0130 | 0.0555 | 0.1438 | 0.975 |

Reliability (mean predicted vs mean true IoU per bin of predicted IoU):

| bin | train CV: n | pred | true | raw score CV: n | pred | true | val: n | pred | true |
|---|---|---|---|---|---|---|---|---|---|
| 0.0-0.1 | 61 | 0.053 | 0.229 | 0 | - | - | 20 | 0.056 | 0.064 |
| 0.1-0.2 | 223 | 0.163 | 0.257 | 0 | - | - | 83 | 0.163 | 0.171 |
| 0.2-0.3 | 488 | 0.254 | 0.285 | 1289 | 0.274 | 0.433 | 220 | 0.253 | 0.264 |
| 0.3-0.4 | 824 | 0.351 | 0.395 | 1701 | 0.347 | 0.505 | 323 | 0.353 | 0.340 |
| 0.4-0.5 | 1174 | 0.453 | 0.438 | 1253 | 0.448 | 0.563 | 471 | 0.449 | 0.410 |
| 0.5-0.6 | 1277 | 0.552 | 0.524 | 1007 | 0.549 | 0.618 | 501 | 0.553 | 0.531 |
| 0.6-0.7 | 1556 | 0.654 | 0.647 | 1038 | 0.652 | 0.681 | 516 | 0.650 | 0.620 |
| 0.7-0.8 | 3225 | 0.759 | 0.752 | 1556 | 0.756 | 0.737 | 884 | 0.759 | 0.739 |
| 0.8-0.9 | 11363 | 0.858 | 0.866 | 6887 | 0.866 | 0.825 | 5152 | 0.865 | 0.848 |
| 0.9-1.0 | 55820 | 0.958 | 0.958 | 61280 | 0.960 | 0.950 | 19853 | 0.958 | 0.956 |

Split: `difficulty_split_v11.csv`. Model: `estimator_reid.npz`; plot: `estimator_reid_reliability.png`.
