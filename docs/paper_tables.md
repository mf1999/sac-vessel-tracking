# Tables of the paper

Every table has the number that it has in the paper. `python scripts/analysis/paper_tables.py` prints this page from the files of this repository and the dataset. `python scripts/analysis/rule_counts.py` prints Table 2, and with `--without` the last section. The best value of a column is bold.

## Table 1: statistics of the dataset

| Statistic | Train | Val | Test | Total |
|---|---:|---:|---:|---:|
| Sequences | 47 | 19 | 23 | 89 |
| Frames | 55,503 | 19,762 | 24,770 | 100,035 |
| Duration (min) | 37.0 | 13.2 | 16.5 | 66.7 |
| GT tracks | 167 | 66 | 73 | 306 |
| GT boxes | 73,309 | 26,801 | 31,881 | 131,991 |
| GT boxes per frame | 1.32 | 1.36 | 1.29 | 1.32 |
| Track length (frames) | 403.0 | 370.5 | 386.0 | 393.0 |
| Occlusion gaps | 22 | 8 | 11 | 41 |
| Starts at image border | 123 | 49 | 52 | 224 |
| Ends at image border | 109 | 44 | 52 | 205 |

## Table 2: the rules of the two modifications

47 train sequences

| Rule | One act is | Acts | Sequences |
|---|---|---:|---:|
| Uncertainty cost (`uncert`) | every pair | -- | -- |
| Uncertainty veto (`uncert`) | frame with a veto | 0 | 0 |
| Uncertain Kalman update (`uncert`) | every matched box | -- | -- |
| Appearance freeze (`uncert`) | every matched box | -- | -- |
| Lost-track block (`uncert`) | blocked pair | 95 | 22 |
| Start block (`uncert`) | refused start | 15 | 1 |
| Narrow-box hold (`uncert`) | held track-frame | 197 | 37 |
| Shape reset (`uncert`) | reset | 107 | 32 |
| Penalty relief (`uncert`) | relieved pair | 879 | 36 |
| Fragment merge (`uncert`) | merge | 5 | 2 |
| Direction block (`uncert`) | blocked pair | 2165 | 46 |
| Bottom-edge block (`uncert`) | blocked pair | 218 | 6 |
| Hidden corridor (`uncert`) | opened pair | 10 | 5 |
| Overlap re-check (`uncert`) | exchange | 0 | 0 |
| Duplicate end (`uncert`) | ended track | 1 | 1 |
| Lost-track output (`uncert`) | every Lost-track row | -- | -- |
| Take-over guard (`edge`) | blocked pair | 624 | 21 |
| Inner-edge test (`edge`) | blocked pair | 138 | 8 |
| Exit memory (`edge`) | blocked pair | 86 | 3 |
| End rule (`edge`) | ended track | 11 | 10 |
| Front hold (`edge`) | start | 1 | 1 |
| Reverse hold (`edge`) | start | 6 | 3 |

## Table 3: the eleven runs, test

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

## Table 4: each modification alone on the main input

| Role | Run | IDSW | ID reuse | Identity errors | FN | FP | HOTA | MOTA | IDF1 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Train | TrackTrack | 20 | 8 | 28 | 3006 | 1511 | 86.99 | 94.66 | 92.34 |
| Train | TrackTrack + uncert | 10 | 7 | 17 | **2915** | **1322** | 88.46 | **94.90** | 94.48 |
| Train | TrackTrack + edge | 17 | 4 | 21 | 3388 | 1556 | 87.61 | 94.05 | 93.75 |
| Train | TrackTrack + uncert + edge (ours) | **8** | **3** | **11** | 2939 | 1329 | **89.39** | 94.87 | **96.04** |
| Val | TrackTrack | 12 | 3 | 15 | **921** | 498 | 85.99 | 94.74 | 92.02 |
| Val | TrackTrack + uncert | **6** | 3 | 9 | 971 | **415** | **87.68** | **94.81** | 93.61 |
| Val | TrackTrack + edge | 9 | **1** | 10 | 1111 | 458 | 86.57 | 94.07 | 92.98 |
| Val | TrackTrack + uncert + edge (ours) | **6** | **1** | **7** | 979 | 436 | 87.49 | 94.78 | **93.64** |
| Test | TrackTrack | 5 | 1 | 6 | 994 | 524 | 87.21 | **94.44** | 93.58 |
| Test | TrackTrack + uncert | 4 | 1 | 5 | 1019 | 562 | 87.05 | 93.90 | 93.33 |
| Test | TrackTrack + edge | 6 | **0** | 6 | 1101 | **517** | 86.85 | 94.04 | 93.88 |
| Test | TrackTrack + uncert + edge (ours) | **3** | 1 | **4** | **973** | 547 | **87.75** | 94.17 | **94.40** |

## Table 5: each modification alone on the three controlled inputs

| Boxes | ReID | Run | IDSW + ID reuse, train | FN, train | FP, train | IDSW + ID reuse, val | FN, val | FP, val | IDSW + ID reuse, test | FN, test | FP, test | Row |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| RF-DETR | oracle | TrackTrack | 11 + 0 | 2910 | 1022 | 5 + 0 | 870 | 381 | 10 + 0 | 997 | 336 |  |
| RF-DETR | oracle | TrackTrack + uncert | **3 + 0** | 2811 | **684** | **2 + 0** | 931 | **165** | **1 + 0** | 1076 | **256** | trial 2077 of 3000 |
| RF-DETR | oracle | TrackTrack + edge | 15 + 0 | 2894 | 981 | 5 + 0 | **818** | 377 | 7 + 0 | **960** | 313 | knock-out |
| RF-DETR | oracle | TrackTrack + uncert + edge (ours) | 4 + 0 | **2763** | 737 | **2 + 0** | 854 | 322 | 3 + 0 | 1113 | 378 |  |
| GT | real | TrackTrack | 7 + 3 | 172 | **0** | 3 + 1 | **68** | **0** | 3 + 2 | 75 | **0** |  |
| GT | real | TrackTrack + uncert | **3 + 1** | **169** | **0** | **2 + 0** | **68** | **0** | **2 + 1** | **74** | **0** | knock-out |
| GT | real | TrackTrack + edge | 6 + 2 | 174 | **0** | 5 + 0 | 69 | **0** | **3 + 0** | 78 | **0** | trial 625 of 1168 |
| GT | real | TrackTrack + uncert + edge (ours) | **3 + 1** | **169** | **0** | **2 + 0** | **68** | **0** | **2 + 1** | **74** | **0** |  |
| GT | oracle | TrackTrack | 6 + 0 | 173 | **0** | 3 + 0 | 69 | **0** | 3 + 0 | 77 | **0** |  |
| GT | oracle | TrackTrack + uncert | **2 + 0** | **169** | **0** | **2 + 0** | **68** | **0** | **1 + 0** | 138 | **0** | trial 1316 of 2291 |
| GT | oracle | TrackTrack + edge | 6 + 0 | 173 | **0** | 3 + 0 | 69 | **0** | 3 + 0 | 77 | **0** | trial 464 of 1445 |
| GT | oracle | TrackTrack + uncert + edge (ours) | 3 + 0 | 170 | **0** | **2 + 0** | **68** | **0** | **1 + 0** | **74** | **0** |  |

## Table 6: the eleven runs on the 26 videos of FVessel

| Tracker | ReID | IDSW | ID reuse | Identity errors | FN | FP | HOTA | MOTA | IDF1 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Deep OC-SORT | yes | 138 | 3 | 141 | 21059 | 638 | 36.97 | 40.16 | 44.93 |
| OC-SORT | no | 129 | 2 | 131 | 20419 | 998 | 38.09 | 40.95 | 45.99 |
| Hybrid-SORT | yes | 29 | 16 | 45 | 16424 | 3232 | 46.18 | **47.05** | 58.19 |
| StrongSORT | yes | 123 | 4 | 127 | 17134 | 5790 | 42.60 | 35.70 | 52.21 |
| BoostTrack | yes | 144 | 2 | 146 | 19220 | 2986 | 39.89 | 38.51 | 48.80 |
| SFSORT | no | **19** | 5 | **24** | 19654 | **608** | 43.59 | 45.57 | 53.44 |
| OccluBoost | yes | 44 | 3 | 47 | 17166 | 3777 | 44.92 | 42.44 | 56.02 |
| BoT-SORT | yes | 62 | 11 | 73 | 17091 | 4402 | 42.83 | 41.72 | 53.36 |
| ByteTrack | no | 24 | 6 | 30 | 18756 | 1235 | 43.47 | 45.07 | 53.13 |
| TrackTrack | yes | 27 | 7 | 34 | **15618** | 5319 | 46.33 | 42.87 | 58.56 |
| TrackTrack + uncert + edge (ours) | yes | 24 | **1** | 25 | 16272 | 3856 | **47.58** | 45.81 | **60.43** |

107 vessels, 31,895 GT boxes; the detector finds 63.3 % of them.

## Table A.1: training images of the detector

| Dataset | Images | Reference | License (as stated) |
|---|---:|---|---|
| KOLOMVERSE | 147,681 | nanda2024kolomverse | none stated |
| PoLaRIS | 37,237 | choi2024polaris | none stated |
| Open Images V7, boat images | 27,242 | kuznetsova2020openimages | annotations CC BY 4.0, images their own licenses |
| SMD-Plus, onshore and onboard | 16,735 | kim2022smdplus, prasad2017smd | none stated |
| SPSCD | 13,819 | petkovic2023spscd | scientific use only |
| ABOships-PLUS | 7,842 | iancu2023abosplus | CC BY 4.0 |
| MODD2 | 6,483 | bovcon2018modd2 | none stated |
| SeaShips (7000 images) | 5,230 | shao2018seaships | none stated |
| COCO, boat images | 2,517 | lin2014coco | annotations CC BY 4.0, images their own licenses |
| LaRS | 2,353 | zust2023lars | CC BY-NC 4.0, scientific use only |
| MBZIRC trials, Rijeka (own recordings) | 1,226 | -- | not public |
| FloW-Img | 1,200 | cheng2021flow | none stated |
| A static-camera set | 915 | -- | not public |
| Sum of the other datasets | 270,480 |  |  |
| Earlier version of this dataset | 35,934 |  |  |
| All training images | 306,414 |  |  |

## Table A.2: sequences and frames of each role in the data of the detector

| Role | Seq. | Frames | Detector training, seq. | Frames | Detector validation, seq. | Frames | Not in the detector data, seq. |
|---|---:|---:|---:|---:|---:|---:|---:|
| Train | 47 | 55,503 | 19 | 20,157 | 7 | 7,593 | 21 |
| Val | 19 | 19,762 | 8 | 6,806 | 1 | 1,872 | 10 |
| Test | 23 | 24,770 | 6 | 8,971 | 4 | 2,429 | 13 |
| All | 89 | 100,035 | 33 | 35,934 | 12 | 11,894 | 44 |

## Table B.1: GT boxes with simulated detector errors, oracle ReID

| Boxes | Run | IDSW + ID reuse, train | FN, train | FP, train | IDSW + ID reuse, val | FN, val | FP, val | IDSW + ID reuse, test | FN, test | FP, test | On |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| GT, level 0.25 | TrackTrack | 8 + 0 | 607 | 68 | **2 + 0** | 261 | 28 | 4 + 0 | **291** | **29** | -- |
| GT, level 0.25 | TrackTrack + uncert + edge (ours) | **5 + 0** | **566** | **39** | **2 + 0** | **236** | **18** | **1 + 0** | 363 | **29** | uncert, edge |
| GT, level 0.5 | TrackTrack | 7 + 0 | 1050 | 184 | **2 + 0** | 442 | 38 | 3 + 0 | **494** | 62 | -- |
| GT, level 0.5 | TrackTrack + uncert + edge (ours) | **4 + 0** | **1031** | **168** | **2 + 0** | **413** | **22** | **2 + 0** | 734 | **44** | uncert, edge |
| GT, level 1 | TrackTrack | 9 + 0 | **1902** | 475 | 3 + 0 | **671** | 122 | 3 + 0 | **737** | 170 | -- |
| GT, level 1 | TrackTrack + uncert + edge (ours) | **4 + 0** | 2069 | **332** | **2 + 0** | 730 | **85** | **2 + 0** | 819 | **75** | uncert |
| GT, level 2 | TrackTrack | **9 + 0** | **3317** | 859 | 4 + 0 | **1138** | **183** | **3 + 0** | **1303** | 268 | -- |
| GT, level 2 | TrackTrack + uncert + edge (ours) | 13 + 0 | 3484 | **768** | **2 + 0** | 1141 | 190 | **3 + 0** | 1423 | **205** | uncert, edge |

## Table C.1: the eleven runs, train

| Tracker | ReID | IDSW | ID reuse | Identity errors | FN | FP | HOTA | MOTA | IDF1 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Deep OC-SORT | yes | 32 | 14 | 46 | 4446 | 908 | 86.18 | 93.59 | 91.68 |
| OC-SORT | no | 36 | 7 | 43 | 4695 | **804** | 86.72 | 93.42 | 92.55 |
| Hybrid-SORT | yes | 26 | 14 | 40 | **2929** | 1705 | 86.78 | 94.57 | 91.93 |
| StrongSORT | yes | 20 | 13 | 33 | 4284 | 1258 | 85.72 | 93.08 | 91.70 |
| BoostTrack | yes | 26 | 12 | 38 | 3696 | 1080 | 86.78 | 94.33 | 91.85 |
| SFSORT | no | 32 | 15 | 47 | 3442 | 1418 | 84.74 | 94.15 | 89.61 |
| OccluBoost | yes | 29 | 10 | 39 | 3491 | 1588 | 85.77 | 93.90 | 91.41 |
| BoT-SORT | yes | 18 | 13 | 31 | 3197 | 1760 | 86.35 | 94.17 | 92.47 |
| ByteTrack | no | 16 | 11 | 27 | 3432 | 1707 | 85.48 | 93.87 | 91.50 |
| TrackTrack | yes | 20 | 8 | 28 | 3006 | 1511 | 86.99 | 94.66 | 92.34 |
| TrackTrack + uncert + edge (ours) | yes | **8** | **3** | **11** | 2939 | 1329 | **89.39** | **94.87** | **96.04** |

## Table C.2: the eleven runs, val

| Tracker | ReID | IDSW | ID reuse | Identity errors | FN | FP | HOTA | MOTA | IDF1 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Deep OC-SORT | yes | 27 | 7 | 34 | 1399 | 213 | 85.78 | 93.72 | 91.37 |
| OC-SORT | no | 21 | 4 | 25 | 1483 | **188** | 83.76 | 93.49 | 89.22 |
| Hybrid-SORT | yes | 23 | 5 | 28 | 934 | 550 | 83.26 | 94.48 | 88.55 |
| StrongSORT | yes | 18 | 4 | 22 | 1454 | 254 | 82.10 | 93.16 | 87.58 |
| BoostTrack | yes | 14 | 5 | 19 | 1181 | 312 | 86.95 | 94.18 | 93.03 |
| SFSORT | no | 24 | 6 | 30 | 1102 | 418 | 82.58 | 94.17 | 87.63 |
| OccluBoost | yes | 14 | 3 | 17 | 1053 | 413 | 83.43 | 94.37 | 89.90 |
| BoT-SORT | yes | 12 | 4 | 16 | 987 | 548 | 84.72 | 94.18 | 91.22 |
| ByteTrack | no | 8 | 4 | 12 | 1088 | 496 | 85.97 | 93.98 | 93.03 |
| TrackTrack | yes | 12 | 3 | 15 | **921** | 498 | 85.99 | 94.74 | 92.02 |
| TrackTrack + uncert + edge (ours) | yes | **6** | **1** | **7** | 979 | 436 | **87.49** | **94.78** | **93.64** |

## Table C.3: identity errors (IDSW + ID reuse) on each test sequence

| Sequence | Frames | GT tracks | TrackTrack | Ours |
|---|---:|---:|---:|---:|
| ovl1_0005 | 3,435 | 5 | 1 + 0 | 1 + 0 |
| ovl2_0006 | 1,720 | 5 | 0 + 0 | 0 + 0 |
| ovl2_0011 | 525 | 4 | 0 + 0 | 0 + 0 |
| ovl2_0025 | 728 | 2 | 0 + 0 | 0 + 0 |
| ovl3_0001 | 1,935 | 3 | 0 + 0 | 0 + 0 |
| ovl4_0003 | 899 | 3 | 0 + 0 | 0 + 0 |
| ovl6_0003 | 1,501 | 5 | 0 + 0 | 0 + 0 |
| ovl6_0008 | 804 | 2 | 0 + 0 | 0 + 0 |
| ovl6_0009 | 1,501 | 4 | 0 + 0 | 0 + 0 |
| ovl7_0001 | 1,001 | 5 | 0 + 1 | 0 + 1 |
| ovl7_0002 | 1,001 | 5 | 0 + 0 | 0 + 0 |
| ovl8_0002 | 1,001 | 2 | 0 + 0 | 0 + 0 |
| ovl9_0001 | 846 | 2 | 2 + 0 | 0 + 0 |
| ovl9_0002 | 1,025 | 2 | 0 + 0 | 0 + 0 |
| ovl10_0001 | 1,262 | 3 | 1 + 0 | 1 + 0 |
| ovl10_0002 | 1,028 | 2 | 0 + 0 | 0 + 0 |
| ovl10_0003 | 1,147 | 2 | 0 + 0 | 0 + 0 |
| vid2_0001 | 452 | 4 | 1 + 0 | 0 + 0 |
| vid2_0002 | 802 | 4 | 0 + 0 | 0 + 0 |
| vid2_0003 | 577 | 3 | 0 + 0 | 0 + 0 |
| vid2_0006 | 502 | 2 | 0 + 0 | 0 + 0 |
| vid2_0009 | 451 | 2 | 0 + 0 | 1 + 0 |
| vid3_0010 | 627 | 2 | 0 + 0 | 0 + 0 |
| All | 24,770 | 73 | 5 + 1 | 3 + 1 |

## Table D.1: parameters of the selected configuration, TrackTrack

| Symbol | Code key | Meaning | Value |
|---|---|---|---:|
| τ_d | `det_thr` | Score above which a box is a high-confidence box (score). | 0.6625 |
| w_IoU | `w_iou` | Weight of the overlap distance in the cost. | 0.2154 |
| w_cos | `w_cos` | Weight of the appearance distance in the cost. | 0.7846 |
| w_conf | `w_conf` | Weight of the score-trend distance in the cost. | 0.0818 |
| w_ang | `w_angle` | Weight of the direction-of-motion distance in the cost. | 0.2269 |
| τ_p | `penalty_p` | Cost added for a low-confidence box (cost units). | 0.4996 |
| τ_g | `iou_gate` | A pair whose IoU with the predicted box is at or below this has cost 1 (IoU). | 0.0309 |
| τ_m | `match_thr` | Match limit of the first round (cost units). | 0.9256 |
| r | `reduce_step` | Decrease of the match limit after each round (cost units). | 0.1855 |
| α | `feat_alpha` | Base rate of the appearance memory. | 0.5574 |
| n_min | `min_len` | Number of boxes after which a New track becomes Tracked (boxes). | 3 |
| n_lost | `max_time_lost` | Frames for which a Lost track is kept before it ends (frames). | 83 |
| τ_n | `tai_thr` | Overlap limit of the track start (IoU). | 0.7419 |
| -- | `init_thr` | Score above which a box can start a track; below τ_d, so it excludes no box here (score). | 0.4370 |
| -- | `delta_t` | Look-back of the direction of motion (frames). | 4 |
| -- | `kf_std_pos` | Noise factor of the Kalman filter for position and size (share of the box size). | 0.2682 |
| -- | `kf_std_vel` | Noise factor of the Kalman filter for the speeds (share of the box size per frame). | 0.0016 |

## Table D.2: parameters of the selected configuration, uncert, rules that read the uncertainty

| Symbol | Code key | Meaning | Value |
|---|---|---|---|
| λ_u | `unc_w_u` | Weight of the uncertainty in the cost. | 0.2241 |
| ε_veto | `unc_wu_le` | Margin of the uncertainty veto (predicted widths). | 0.1100 |
| κ | `unc_kR` | Gain of the uncertain Kalman update. | 12.0299 |
| θ_mem | `unc_u_g` | Uncertainty above which the appearance memory stays unchanged (uncertainty in [0, 1]). | 0.2694 |
| θ_lost | `unc_u_react` | Uncertainty above which a Lost track cannot take the box (uncertainty in [0, 1]). | 0.8418 |
| θ_start | `unc_u_birth` | Uncertainty above which a box inside a track starts no track (uncertainty in [0, 1]). | 0.6259 |
| θ_nar | `unc_u_a` | Uncertainty above which a narrow box is refused (uncertainty in [0, 1]). | 0.2665 |
| q_nar | `unc_a_q` | A box is narrow when its width is below this share of the predicted width (share). | 0.8730 |
| n_nar | `unc_a_hold` | Frames after which a held track takes the narrow box (frames). | 5 |
| -- | `unc_a_keep` | Least IoU of another box with the predicted box that keeps a narrow-box hold running (IoU). | 0.4188 |
| -- | `unc_a_vy0` | A kept narrow-box hold sets the vertical speed of the track to zero (switch). | on |
| θ_shape | `unc_sr_u` | Uncertainty below which a shape reset is allowed (uncertainty in [0, 1]). | 0.3642 |
| -- | `unc_sr_x` | Shape reset: least horizontal overlap of the box and the predicted box (share of their joint extent). | 0.6787 |
| -- | `unc_sr_h` | Shape reset: ratio of the smaller to the larger height below which the heights differ (ratio). | 0.5215 |
| -- | `unc_sr_reid_m2` | Shape reset: margin of its guard on the similarity of the second appearance model (cosine similarity). | 0.2800 |
| θ_rel | `unc_nb_u` | Uncertainty below which the penalty relief is allowed (uncertainty in [0, 1]). | 0.5484 |

## Table D.3: parameters of the selected configuration, uncert, rules that do not read the uncertainty

| Symbol | Code key | Meaning | Value |
|---|---|---|---|
| φ_mrg | `unc_fm_fit` | Least IoU of the merged box with the predicted box (IoU). | 0.9168 |
| μ_mrg | `unc_fm_margin` | Least IoU gain of the merged box over each of its parts (IoU). | 0.2500 |
| δ_dir | `unc_dir_dc` | Least center offset against the motion for the direction block (predicted widths). | 0.0503 |
| -- | `unc_fm_low` | Fragment merge: the second part box may be a low-confidence box (switch). | on |
| -- | `unc_dir_le` | Direction block: limit on the front-edge error of a box behind the track minus that of a free box (predicted widths). | -0.1354 |
| δ_y | `unc_y2_dn` | Least drop of the bottom edge below the prediction, Tracked track (predicted heights). | 0.5500 |
| δ_y | `unc_y2_dn_lost` | Least drop of the bottom edge below the prediction, Lost track (predicted heights). | 0.5500 |
| k_v | `unc_hid_kv` | Growth of the hidden corridor per frame (box widths per frame). | 0.0383 |
| c_hid | `unc_hid_cover` | Share of the predicted box that a box of another track must cover to mark the track hidden (area share). | 0.2749 |
| l_hid | `unc_hid_life` | Factor on the maximum lost time of a hidden track. | 2.8580 |
| o_chk | `unc_chk_iou` | Least IoU of two matched boxes for the overlap re-check (IoU). | 0.3000 |
| n_chk | `unc_chk_n` | Frames in a row after which two tracks exchange their boxes (frames). | 5 |
| -- | `unc_chk_m` | Overlap re-check: least appearance margin of an exchange, first appearance model (cosine similarity). | 0.0120 |
| -- | `unc_chk_live` | Overlap re-check: tolerance on the same margin with the present appearance memories (cosine similarity). | 0.0200 |
| -- | `unc_chk_m2` | Overlap re-check: least mean margin of both appearance models (cosine similarity). | 0.2000 |
| n_dup | `unc_dup_n` | Frames, within the window, in which a nested pair of tracks counts as a duplicate (frames). | 18 |
| N_dup | `unc_dup_win` | Length of the window of the duplicate end (frames). | 231 |
| -- | `unc_dup_in` | Duplicate end: least share of the smaller box inside the larger box (area share). | 0.5102 |
| -- | `unc_dup_side` | Duplicate end: largest difference of the side edges and of the bottom edges (share of the larger box). | 0.1446 |
| -- | `unc_dup_hr` | Duplicate end: largest height of the smaller box (share of the height of the larger box). | 0.8593 |
| -- | `unc_dup_edge` | Duplicate end: least distance of both boxes from the left and right image border (share of the image width). | 0.0387 |
| n_out | `unc_b_max` | Frames for which a Lost track writes its predicted box (frames). | 2 |

## Table D.4: parameters of the selected configuration, edge

| Symbol | Code key | Meaning | Value |
|---|---|---|---:|
| v_min | `edge_to_vmin` | Least exit speed of an exiting track (pixels per frame). | 1.5000 |
| ρ_max | `edge_to_rup` | Height-ratio limit of the guard (ratio to the 90th-percentile box height). | 1.6200 |
| ν_late | `edge_to_von` | Visible share at or below which the bottom-edge test acts (full widths). | 0.3000 |
| δ_dn | `edge_to_ydn` | Limit of the bottom-edge jump downward (median box heights). | 0.1000 |
| δ_up | `edge_to_yup` | Limit of the bottom-edge jump upward (median box heights). | 0.1100 |
| ι | `edge_ij_fr` | Limit of the inner-edge test (full widths). | 0.2000 |
| n_mem | `edge_to_gmem_n` | Number of recent boxes that the exit memory searches (boxes). | 22 |
| ν_end | `END_VIS` | Visible share at or below which the end rule ends a track (full widths); fixed, not searched. | 0.3000 |
| ν_hold | `edge_fh_vmax` | Visible share of the exiting track at or below which a front hold can start (full widths). | 0.3000 |
| c_hold | `edge_fh_cov` | Share of the predicted box of the nearer track that the box must cover (area share). | 0.9000 |
| n_hold | `edge_fh_nmax` | Maximum length of a front hold (frames). | 60 |
| n_rev | `edge_rh_nmax` | Maximum length of a reverse hold (frames). | 2 |

## Table D.5: fixed constants of the two modifications

| Code name | Meaning | Value |
|---|---|---:|
| `ALIVE` | uncert, estimator: frames for which a track of the history stays a candidate after its last output row. | 100 |
| `VEL_WIN` | uncert, estimator: frames used for the speed of a track of the history. | 10 |
| `SIZE_WIN` | uncert, estimator: frames used for the size and score features. | 50 |
| `KEEP` | uncert, estimator: output rows kept for each track of the history. | 100 |
| `MATCH_IOU` | uncert, estimator: least IoU at which an output row is assigned to a box of its frame. | 0.5000 |
| `GALLERY_ALPHA` | uncert, estimator: rate of the appearance that the history keeps for each track. | 0.9000 |
| `BIRTH_INSIDE` | Start block: least share of the box that lies inside the box of a track. | 0.8000 |
| `SR_BOTTOM` | Shape reset: largest difference of the bottom edges (share of the smaller height). | 0.1500 |
| `HID_ROWS` | Hidden corridor: least vertical overlap of the box and the predicted box (share of the smaller height). | 0.5000 |
| `HID_BASE` | Hidden corridor: half-width at the loss (share of the width of the last box). | 0.5000 |
| `FM_ROWS` | Fragment merge: least vertical overlap of the two part boxes (share of the smaller height). | 0.7000 |
| `FM_GAP` | Fragment merge: largest horizontal gap of the two part boxes (share of the width of the union box). | 0.1000 |
| `DIR_VMIN` | Direction block and uncertainty veto: least horizontal speed of a moving track (pixels per frame). | 0.5000 |
| `CUT_PX` | edge: distance from the left or right image border within which a box touches it (pixels). | 2.0000 |
| `NLONG` | edge: boxes in the record of a track. | 30 |
| `NREF` | edge: recent boxes for the inner-edge line, the median height and each run of the exit memory. | 10 |
| `NWU` | edge: boxes that touch no border, kept for the full width. | 50 |
| `MIN_REC` | edge: boxes that a record needs before a rule reads it. | 3 |
| `END_VIS` | edge: visible share ν_end of the end rule (full widths). | 0.3000 |

## Numbers of the text

Evaluation protocol: each of the eleven runs on each role, against the evaluation of the paper
- standard evaluation: IDSW, ID reuse and FN equal; FP +1 to +52; HOTA -0.11 to -0.00
- IoU limit 0.1: IDSW, ID reuse and FN equal; FP -4 to +0; HOTA +0.00 to +0.02
- IoU limit 0.5: IDSW, ID reuse and FN equal; FP +0 to +9; HOTA -0.04 to +0.00
- boxes at the image border outside the GT tracks ignored: IDSW, ID reuse and FN equal; FP 9.5 % to 26.8 % lower; HOTA 0.07 to 0.40 higher

TrackTrack with both modifications against TrackTrack, identity errors per sequence
- val: fewer in 6, more in 1, equal in 12 (two-sided sign test, p = 0.125)
- test: fewer in 2, more in 1, equal in 20 (two-sided sign test, p = 1)
- FVessel: fewer in 10, more in 4, equal in 12 (two-sided sign test, p = 0.18)

Association precision (AssPr), without and with both modifications
- train: 90.9 and 94.1
- val: 90.6 and 93.8
- test: 92.1 and 93.8

ID reuse in the identity errors of the nine BoxMOT trackers
- train: 109 of 344
- val: 42 of 203
- test: 34 of 140

Pooled over the 23 test sequences
- without the modifications: MOTA 95.22, IDF1 94.07, HOTA 88.41
- with the modifications: MOTA 95.22, IDF1 94.82, HOTA 88.90

Identity errors over all eight inputs, without and with both modifications
- train: 88 and 48
- val: 38 and 21
- test: 37 and 19

## Without single parts of uncert (Appendix D)

| Without | Identity errors, train | val | test | Sequences with other tracks |
|---|---:|---:|---:|---:|
| nothing (the selected configuration) | 11 | 7 | 4 | 0 |
| the uncertainty veto | 11 | 7 | 4 | 0 |
| the overlap re-check | 11 | 9 | 5 | 2 |
| the second appearance model | 11 | 9 | 4 | 21 |
