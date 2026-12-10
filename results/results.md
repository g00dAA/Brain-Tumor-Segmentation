| Run | Run folder | Model (params) | Threshold | Dice (global) | IoU (global) | Dice (per patient) | 95% CI (per patient) | IoU (per patient) | Dice (tumor slices) | FP rate (empty slices) |
|---|---|---|---|---|---|---|---|---|---|---|
| A: 2024 model + 2024 recipe | `baseline_a` | Swin-Unet (3.05M) | 0.5 | 0.387 | 0.240 | 0.336 | 0.19–0.48 | 0.249 | 0.270 | 0.073 |
| A, threshold tuned on val | `baseline_a` (`test_metrics_tuned.json`) | Swin-Unet (3.05M) | 0.1 | 0.402 | 0.252 | 0.362 | 0.25–0.48 | 0.249 | 0.418 | 0.325 |
| B: + fixed data pipeline | `run_b` | Swin-Unet (3.05M) | 0.5 | 0.611 | 0.440 | 0.509 | 0.35–0.66 | 0.405 | 0.463 | 0.062 |
| C: + BCE/Dice loss, AdamW, cosine, longer training | `c3_long` | Swin-Unet (3.05M) | 0.15, min comp. 50 px | 0.673 | 0.507 | 0.582 | 0.43–0.72 | 0.471 | 0.556 | 0.106 |
| D: U-Net, same recipe as C | `run_d_unet` | U-Net (3.03M) | 0.05, min comp. 10 px | 0.785 | 0.646 | 0.773 | 0.65–0.86 | 0.669 | 0.696 | 0.057 |

Test set: 17 patients, 600 slices (215 with tumor), split `splits/patient_split_seed42.json`. Metrics at the native 256x256 resolution. 95% CI: percentile bootstrap over test patients (10,000 resamples) of the mean per-patient Dice.

Paired comparisons on the same test patients (paired bootstrap, 10,000 resamples):

- `run_b` vs `baseline_a`: per-patient Dice difference +0.173 (95% CI +0.089 to +0.257); better on 14 of 17 patients
- `c3_long` vs `run_b`: per-patient Dice difference +0.072 (95% CI -0.011 to +0.159); better on 8 of 17 patients
- `c3_long` vs `baseline_a`: per-patient Dice difference +0.245 (95% CI +0.097 to +0.384); better on 12 of 17 patients
- `run_d_unet` vs `c3_long`: per-patient Dice difference +0.191 (95% CI +0.085 to +0.312); better on 15 of 17 patients
