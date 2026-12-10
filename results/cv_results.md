# 5-fold cross-validation by patient

5 folds over all 110 patients (seed 42, `splits/cv5_seed42_fold*.json`). In each fold: 22 test patients, 16 validation patients (best epoch, threshold, post-processing) and 72 training patients. Same recipes as the single-split results. Metrics at 256x256.

## Mean ± standard deviation over the folds

| Run | Dice (global) | IoU (global) | Dice (per patient) | IoU (per patient) | Dice (tumor slices) | FP rate (empty slices) |
|---|---|---|---|---|---|---|
| A: 2024 model + 2024 recipe | 0.325 ± 0.147 | 0.201 ± 0.100 | 0.207 ± 0.087 | 0.147 ± 0.065 | 0.180 ± 0.085 | 0.024 ± 0.016 |
| B: + fixed data pipeline | 0.661 ± 0.103 | 0.500 ± 0.113 | 0.573 ± 0.074 | 0.465 ± 0.068 | 0.533 ± 0.062 | 0.111 ± 0.052 |
| C: + BCE/Dice loss, AdamW, cosine, longer training | 0.728 ± 0.064 | 0.575 ± 0.077 | 0.640 ± 0.062 | 0.529 ± 0.059 | 0.589 ± 0.063 | 0.076 ± 0.021 |
| D: U-Net, same recipe as C | 0.811 ± 0.037 | 0.683 ± 0.052 | 0.764 ± 0.026 | 0.654 ± 0.021 | 0.698 ± 0.033 | 0.034 ± 0.025 |

## Per-patient Dice pooled over all 110 patients

| Run | Mean | 95% CI | Median | Patients with Dice 0 |
|---|---|---|---|---|
| A: 2024 model + 2024 recipe | 0.207 | 0.158–0.260 | 0.031 | 45 of 110 |
| B: + fixed data pipeline | 0.573 | 0.514–0.631 | 0.693 | 10 of 110 |
| C: + BCE/Dice loss, AdamW, cosine, longer training | 0.640 | 0.583–0.694 | 0.761 | 14 of 110 |
| D: U-Net, same recipe as C | 0.764 | 0.723–0.801 | 0.847 | 2 of 110 |

## Paired comparisons on the same 110 patients

Per-patient Dice of the second run minus the first; percentile bootstrap over patients (10,000 resamples).

| Comparison | Mean difference | 95% CI | Second run better on |
|---|---|---|---|
| B vs A | +0.366 | +0.306 to +0.425 | 93 of 110 patients |
| C vs B | +0.067 | +0.039 to +0.098 | 69 of 110 patients |
| C vs A | +0.433 | +0.373 to +0.491 | 91 of 110 patients |
| D vs C | +0.124 | +0.082 to +0.168 | 87 of 110 patients |

## Per fold

| Run | Fold | Best epoch | Threshold | Min component | Per-patient Dice | Global Dice |
|---|---|---|---|---|---|---|
| A | 0 | 5 | 0.5 | 0 | 0.159 | 0.249 |
| A | 1 | 10 | 0.5 | 0 | 0.298 | 0.427 |
| A | 2 | 3 | 0.5 | 0 | 0.261 | 0.414 |
| A | 3 | 8 | 0.5 | 0 | 0.238 | 0.435 |
| A | 4 | 10 | 0.5 | 0 | 0.081 | 0.100 |
| B | 0 | 10 | 0.5 | 0 | 0.577 | 0.689 |
| B | 1 | 10 | 0.5 | 0 | 0.590 | 0.727 |
| B | 2 | 8 | 0.5 | 0 | 0.669 | 0.777 |
| B | 3 | 7 | 0.5 | 0 | 0.461 | 0.582 |
| B | 4 | 10 | 0.5 | 0 | 0.568 | 0.530 |
| C | 0 | 57 | 0.25 | 100 | 0.608 | 0.727 |
| C | 1 | 54 | 0.2 | 50 | 0.687 | 0.754 |
| C | 2 | 53 | 0.05 | 50 | 0.723 | 0.802 |
| C | 3 | 42 | 0.55 | 100 | 0.575 | 0.728 |
| C | 4 | 59 | 0.8 | 100 | 0.606 | 0.627 |
| D | 0 | 39 | 0.25 | 200 | 0.805 | 0.846 |
| D | 1 | 31 | 0.15 | 100 | 0.764 | 0.826 |
| D | 2 | 31 | 0.3 | 200 | 0.747 | 0.830 |
| D | 3 | 57 | 0.3 | 100 | 0.738 | 0.803 |
| D | 4 | 49 | 0.35 | 100 | 0.767 | 0.750 |
