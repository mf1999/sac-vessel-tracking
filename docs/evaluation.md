# Evaluation

`scripts/evaluate.py` implements the evaluation protocol of the paper with the metric classes of [TrackEval](https://github.com/JonathonLuiten/TrackEval) 1.3.0. `evaluate_sequence(tracker_lines, gt_file, seq_info, occlusion_aware=False, edge_ignore=False)` returns the metrics of one sequence. `python scripts/evaluate.py --self-check` tests it.

## Metrics

- **IDSW, FN, FP, MOTA** (CLEAR MOT) and **IDF1** match a tracker box with a GT box at an IoU of at least 0.5. **HOTA** is the mean over 19 IoU thresholds.
- **ID reuse**: a tracker ID that was on one GT track moves to a GT track that has had no tracker ID before. CLEAR MOT counts no switch for it.
- **Identity errors** = IDSW + ID reuse. Each identity error counts once.
- Over the sequences of a role, IDSW, ID reuse, FN and FP are sums, and HOTA, MOTA and IDF1 are means.

## Occlusion-aware evaluation (`occlusion_aware=True`)

All results of the paper on the dataset use this option. The GT has no box while a vessel is fully hidden, so the standard evaluation counts a box that follows the hidden vessel with the correct ID as a false positive. With the option:

- An occlusion gap is a run of missing frames between two boxes of one GT track. A gap whose two end boxes both touch the left or right image border does not count: the vessel left the image and came back.
- In each frame of a gap, the GT box is interpolated linearly between the two end boxes.
- A tracker box in such a frame is ignored (neither correct nor false) when CLEAR MOT leaves it unmatched, its IoU with the interpolated box is at least 0.3, and it has the ID that CLEAR MOT matched last to that GT track before the gap.

`python scripts/analysis/paper_tables.py --table text` prints how much the results change with the standard evaluation and with the limits 0.1 and 0.5.

## Border-neutral evaluation (`edge_ignore=True`)

A GT track starts some frames after the vessel enters the image and ends some frames before it is gone. The tables of the paper count a tracker box in those frames as a false positive, for every tracker alike. With this option, such a box is ignored. The docstring of `scripts/evaluate.py` gives the conditions. Only FP and the metrics that use FP change. The paper gives the size of the change in the text of Section 5.2.

## Objective of the searches

The searches minimize

    J = E + 0.02 (max(0, dFN) + max(0, dFP)) + 0.001 (dFN + dFP)

(Eq. 6 of the paper), where E is the number of identity errors, and dFN and dFP are the FN and FP minus those of the start configuration of the search, all with the occlusion-aware evaluation. One identity error weighs about as much as 50 added box errors. The code is `evaluate.j_objective`. The first step of the search of a BoxMOT tracker minimizes IDSW + 0.1 max(0, dFN) with the standard evaluation.

## Split

`results/dataset_splits/difficulty_split_v12.csv` gives each of the 89 sequences its role: 47 train, 19 val, 23 test. The study files name `difficulty_split_v11.csv`, an earlier file with the same train and val sequences.

- The searches use the train sequences only.
- Val selects the configuration of each search. Neither step uses a test sequence.
- `select_unlocked.py` evaluates the selected configuration on test after the selection.
- The start configurations of TrackTrack come from earlier tuning rounds on the same footage, with other splits, in which six of the present test sequences had the train or val role.
- All sequences that are cut from one source clip have the same role.
