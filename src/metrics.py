"""Segmentation metrics for binary masks.

Everything is computed from per-slice counts (true positives, predicted pixels, ground-truth
pixels), so evaluation can stream batch by batch:

- global Dice / IoU: all pixels of the evaluated set pooled together;
- mean per-patient Dice / IoU: each patient's slices stacked into one volume, Dice per volume, then averaged;
- mean per-slice Dice on tumor-positive slices (slices whose ground truth has any tumor);
- empty-slice false-positive rate: share of tumor-free slices where any pixel is predicted as tumor.

Convention: Dice/IoU of an empty prediction against an empty ground truth is 1.
"""
from __future__ import annotations

import numpy as np
import torch


def slice_counts(pred: torch.Tensor, gt: torch.Tensor) -> np.ndarray:
    """pred, gt: boolean tensors (N, H, W) or (N, 1, H, W). Returns int64 array (N, 3): tp, pred_sum, gt_sum."""
    pred = pred.reshape(pred.shape[0], -1).bool()
    gt = gt.reshape(gt.shape[0], -1).bool()
    tp = (pred & gt).sum(1)
    return torch.stack([tp, pred.sum(1), gt.sum(1)], 1).cpu().numpy().astype(np.int64)


def _dice(tp, ps, gs):
    tp, ps, gs = (np.asarray(a, dtype=np.float64) for a in (tp, ps, gs))
    denom = ps + gs
    return np.where(denom > 0, 2 * tp / np.maximum(denom, 1), 1.0)


def _iou(tp, ps, gs):
    tp, ps, gs = (np.asarray(a, dtype=np.float64) for a in (tp, ps, gs))
    union = ps + gs - tp
    return np.where(union > 0, tp / np.maximum(union, 1), 1.0)


def compute_metrics(counts: np.ndarray, patients) -> dict:
    """counts: (N, 3) from `slice_counts`, one row per slice; patients: (N,) patient id per slice."""
    counts = np.asarray(counts, dtype=np.int64)
    patients = np.asarray(patients)
    tp, ps, gs = counts[:, 0], counts[:, 1], counts[:, 2]

    pat_ids = np.unique(patients)
    pat_counts = np.stack([counts[patients == p].sum(0) for p in pat_ids])
    pat_dice = _dice(*pat_counts.T)
    pat_iou = _iou(*pat_counts.T)

    pos = gs > 0
    neg = ~pos
    return {
        "global_dice": float(_dice(tp.sum(), ps.sum(), gs.sum())),
        "global_iou": float(_iou(tp.sum(), ps.sum(), gs.sum())),
        "patient_dice": float(pat_dice.mean()),
        "patient_iou": float(pat_iou.mean()),
        "pos_slice_dice": float(_dice(tp[pos], ps[pos], gs[pos]).mean()) if pos.any() else float("nan"),
        "empty_fp_rate": float((ps[neg] > 0).mean()) if neg.any() else float("nan"),
        "n_patients": int(len(pat_ids)),
        "n_slices": int(len(counts)),
        "n_pos_slices": int(pos.sum()),
        "n_empty_slices": int(neg.sum()),
        "per_patient_dice": {str(p): float(d) for p, d in zip(pat_ids, pat_dice)},
    }
