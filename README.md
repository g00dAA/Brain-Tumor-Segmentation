# Brain Tumor Segmentation with Swin-Unet (LGG MRI)

Binary segmentation of FLAIR abnormality (lower-grade glioma) in brain MRI slices, with a
Swin-Unet written from scratch in PyTorch, evaluated with Dice and IoU on a patient-level test set
and compared against a CNN U-Net of the same size.

The repository has two parts:

- **2024 course project** (Zewail City, team project): Swin-Unet implemented from scratch and trained on
  the LGG dataset. The original work is kept unchanged: `Brain_Tumor_Segmentation.ipynb` (Kaggle
  notebook), `DL_paper.pdf` (report) and `Brain Tumor segmentation.pdf` (slides).
- **2026 follow-up**: scripts in `src/` that measure the original model correctly
  and then improve the data pipeline and training, plus a real U-Net baseline.

## A note on the original "98.9% accuracy"

The 2024 notebook reported 98.9% accuracy. That number was a metric bug: `pred.argmax(axis=1)` over a
1-channel output is always 0, so the "accuracy" was the share of background pixels (about 99% of all
pixels are background). No Dice or IoU was computed. The notebook also had three data problems:
flip/rotation augmentation was applied to the images but not to the masks, augmentation ran only once
at load time, and the random slice-level train/test split put slices of the same patient in both sets.
The follow-up replaces all of this with a patient-level split and Dice/IoU.

## Results

Each row is one training run (seed 42) of the follow-up scripts, evaluated on the 17 held-out test
patients. Rows A–C change one group of things at a time; D swaps the model and keeps C's recipe.
Each run's settings, training log and test metrics are in `results/runs/<run folder>/`.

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

**What the runs are**

| Run | Model | Data pipeline | Training |
|---|---|---|---|
| A | 2024 Swin-Unet, unchanged | 2024 pipeline: flip/rotation on images only, once at load time | 2024 recipe: Adam 1e-3, BCE, batch 16, 10 epochs |
| B | 2024 Swin-Unet, unchanged | fixed: joint image+mask augmentation every epoch, intensity augmentation on the image only, normalization | 2024 recipe |
| C | 2024 Swin-Unet, unchanged | fixed | BCE + soft Dice loss, AdamW (weight decay 0.05), 1 warmup epoch + cosine decay, up to 60 epochs with early stopping on validation Dice |
| D | CNN U-Net, same size (3.03M parameters) | fixed | same as C |

All runs use the same patient-level split: 77 training, 16 validation and 17 test patients. The best
epoch, the probability threshold and the post-processing (removing small connected components) are
chosen on the validation patients; the test set is evaluated once per run.

**Findings**

- **The 2024 model and recipe, re-trained and measured correctly (A):** per-patient Dice 0.336, global Dice 0.387. The best
  validation epoch was 7; the epoch-10 model the notebook ended with predicted almost no tumor at the
  0.5 threshold (validation Dice below 0.01).
- **Fixing the data pipeline gave the largest gain for the Swin-Unet (A → B):** +0.173 per-patient Dice
  on the same test patients (95% CI +0.089 to +0.257).
- **Loss, optimizer and longer training (B → C):** +0.072 per-patient Dice, but the 95% CI
  (−0.011 to +0.159) includes zero, so 17 test patients cannot confirm this step. On validation,
  the loss change and the AdamW/cosine schedule alone made no difference at 10 epochs (per-patient Dice
  0.463 and 0.452 vs 0.459 for B); the longer schedule reached 0.481 (best epoch 19, stopped at 34).
  In total, A → C is +0.245 (95% CI +0.097 to +0.384).
- **A CNN U-Net of the same size beats the Swin-Unet (C → D):** per-patient Dice 0.773 vs 0.582,
  +0.191 (95% CI +0.085 to +0.312), better on 15 of 17 test patients. A likely reason is that the
  Swin-Unet is trained from scratch on a small dataset; transformers usually need more data or
  pretrained weights. That explanation was not tested here.
- **Failure cases:** the Swin-Unet (C) misses 3 of the 17 test patients completely (Dice 0), so its
  median per-patient Dice (0.760) is well above its mean (0.582); the U-Net misses 1 (median 0.859).
  The Swin-Unet's masks also have blocky edges from its 4×4 patch embedding. See the figure below.
- **Patient leakage inflates the scores:** the same recipe as A on a random slice-level split (as in the
  2024 notebook, where every test patient also has slices in training) gives global Dice 0.484 instead
  of 0.387. The test sets differ, so this is a rough size. See [`results/leakage.md`](results/leakage.md).
- **Threshold and post-processing** tuned on validation changed validation per-patient Dice by less
  than 0.01 for both C and D.
- **Mixed precision (fp16)** was tried and not used: no NaNs, but about 2× slower per epoch on the
  GTX 1660 Ti, which has no tensor cores. One fp32 epoch takes about 30 s, with about 1.5 GiB of GPU memory.

**Limits.** One training run per setting and a 17-patient test set: the confidence intervals are
wide, and differences of a few points between runs are not meaningful. The runs were made before this
code was first committed, so their `config.json` records the previous commit with `"dirty": true`;
the committed code is the code that produced them.

![Test-set examples for Run C: best, median and worst test patient](results/qualitative_run_c.png)

*Run C on test-set patients: the best, median and worst patient by per-patient Dice, each on its
slice with the largest tumor. Green: ground truth; red: prediction. The bottom row is a complete miss.*

## Setup

Python 3.12 and a CUDA GPU (developed on a GTX 1660 Ti, 6 GB).

```bash
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cu126
uv pip install -r requirements.txt
python -m src.download_data      # LGG dataset -> data/kaggle_3m (via kagglehub, no Kaggle login needed)
```

## Usage

All commands run from the repository root with the virtual environment active. The first run builds
a cache of the dataset (`data/cache_kaggle_3m.npz`, about 2 minutes).

```bash
python -m pytest                          # unit tests (metrics, split, transforms, post-processing)
python -m src.make_split --seed 42        # patient-level split; already committed in splits/

# Baseline A: original 2024 model and recipe (Adam 1e-3, BCE, batch 16, 10 epochs, original augmentation)
python -m src.train --run baseline_a --pipeline original
python -m src.evaluate --run baseline_a  # test set, once

# Run B: fixed data pipeline, same model and recipe
python -m src.train --run run_b --pipeline fixed --num-workers 4
python -m src.evaluate --run run_b

# Run C: + BCE/Dice loss, AdamW, warmup + cosine, up to 60 epochs with early stopping
python -m src.train --run c3_long --pipeline fixed --loss bce_dice --optimizer adamw --weight-decay 0.05 \
    --schedule cosine --warmup-epochs 1 --epochs 60 --patience 15 --num-workers 4
python -m src.tune_threshold --run c3_long --postprocess   # threshold + post-processing, on validation
python -m src.evaluate --run c3_long

# Run D: U-Net (3.03M parameters), same recipe as C
python -m src.train --run run_d_unet --model unet --pipeline fixed --loss bce_dice --optimizer adamw \
    --weight-decay 0.05 --schedule cosine --warmup-epochs 1 --epochs 60 --patience 15 --num-workers 4
python -m src.tune_threshold --run run_d_unet --postprocess
python -m src.evaluate --run run_d_unet

# results table and figure
python -m src.results_table "baseline_a=A: 2024 model + 2024 recipe" "baseline_a:tuned=A, threshold tuned on val" \
    "run_b=B: + fixed data pipeline" "c3_long=C: + BCE/Dice loss, AdamW, cosine, longer training" \
    "run_d_unet=D: U-Net, same recipe as C" --paired baseline_a,run_b --paired run_b,c3_long \
    --paired baseline_a,c3_long --paired c3_long,run_d_unet --out results/results.md
python -m src.visualize --run c3_long --out results/qualitative_run_c.png
```

`src.train` validates on the validation patients every epoch, keeps the best checkpoint by val per-patient
Dice (`checkpoints/<run>/best.pt`) and writes `outputs/<run>/config.json` (all settings, git commit,
split hash, a copy of the code) and `outputs/<run>/log.csv`. `src.tune_threshold` chooses the probability
threshold and the post-processing on the validation set only; `src.evaluate` refuses to evaluate the same
run on the test set twice unless `--force` is given. Runs are seeded, but GPU kernels and data-loader workers
are not bit-deterministic, so a re-run gives close but not identical numbers.

## Repository layout

```
src/
  download_data.py      download the dataset to data/kaggle_3m
  data.py               dataset loading (cached in RAM), patient-level split
  make_split.py         create the split files
  transforms.py         joint image+mask augmentation (the fixed pipeline)
  models/swin_unet.py   original 2024 Swin-Unet, ported unchanged from the notebook
  models/swin_unet_variants.py  ablation variants (standard MLP, drop-path)
  models/unet.py        CNN U-Net baseline
  losses.py             BCE, BCE + soft Dice, focal + soft Dice
  metrics.py            Dice / IoU (global, per patient, per tumor slice), empty-slice false positives
  train.py              training with validation every epoch, best checkpoint by val Dice
  tune_threshold.py     choose threshold / post-processing on the validation set
  evaluate.py           one-time test-set evaluation
  results_table.py      results table from outputs/*/test_metrics.json
  visualize.py          qualitative test-set figure
splits/                 the fixed patient-level split (seed 42) and the leaky slice-level split
tests/                  unit tests (metrics, split, transforms, post-processing)
results/                results tables, figure, and each reported run's config, log and metrics (runs/)
```

## Credits

- The original 2024 team project at Zewail City (see `DL_paper.pdf` for the authors).
- Swin-Unet: H. Cao et al., "Swin-Unet: Unet-like Pure Transformer for Medical Image Segmentation",
  arXiv:2105.05537, 2021.
- Swin Transformer: Z. Liu et al., "Swin Transformer: Hierarchical Vision Transformer using Shifted
  Windows", ICCV 2021. The window attention, relative position bias and shifted-window mask code
  follows the reference implementation ([microsoft/Swin-Transformer](https://github.com/microsoft/Swin-Transformer))
  and its [timm](https://github.com/huggingface/pytorch-image-models) port.
- U-Net: O. Ronneberger, P. Fischer, T. Brox, "U-Net: Convolutional Networks for Biomedical Image
  Segmentation", MICCAI 2015.
- Dataset: [LGG Segmentation Dataset](https://www.kaggle.com/datasets/mateuszbuda/lgg-mri-segmentation)
  by M. Buda; M. Buda, A. Saha, M. A. Mazurowski, "Association of genomic subtypes of lower-grade gliomas
  with shape features automatically extracted by a deep learning algorithm", Computers in Biology and
  Medicine, 2019. Images from The Cancer Imaging Archive (TCGA-LGG).
