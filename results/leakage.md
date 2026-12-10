# Effect of patient leakage

The same original model and recipe (Baseline A), trained and tested on two splits. The slice-level split copies the original notebook's random `train_test_split` on slices: all 108 test patients of that split also have slices in training.

| Run | Run folder | Model (params) | Threshold | Dice (global) | IoU (global) | Dice (per patient) | 95% CI (per patient) | IoU (per patient) | Dice (tumor slices) | FP rate (empty slices) |
|---|---|---|---|---|---|---|---|---|---|---|
| A, patient-level split | `baseline_a` | Swin-Unet (3.05M) | 0.5 | 0.387 | 0.240 | 0.336 | 0.19–0.48 | 0.249 | 0.270 | 0.073 |
| A, leaky slice-level split | `baseline_a_slicesplit` | Swin-Unet (3.05M) | 0.5 | 0.484 | 0.319 | 0.450 | 0.38–0.52 | 0.380 | 0.323 | 0.044 |

Test set of the first row: 17 patients, 600 slices (215 with tumor), split `splits/patient_split_seed42.json`. Metrics at the native 256x256 resolution. 95% CI: percentile bootstrap over test patients (10,000 resamples) of the mean per-patient Dice.

Test set of the second row: 108 patients, 590 slices (200 with tumor), split `splits/slice_split_seed42.json`. Compare the global columns: per-patient Dice is not meaningful on the slice-level split, because a patient whose test slices are all tumor-free scores 1 when nothing is predicted. The two test sets differ and each row is a single training run, so the size of the gap is a rough indication only.
