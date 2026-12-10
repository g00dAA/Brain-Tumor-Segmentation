import math

import numpy as np
import pytest
import torch

from src.metrics import compute_metrics, slice_counts


def _mask(h=4, w=4, on=()):
    m = torch.zeros(h, w, dtype=torch.bool)
    for r, c in on:
        m[r, c] = True
    return m


def test_slice_counts():
    pred = torch.stack([_mask(on=[(0, 0), (0, 1)]), _mask()])
    gt = torch.stack([_mask(on=[(0, 1), (1, 1), (2, 2)]), _mask(on=[(3, 3)])])
    np.testing.assert_array_equal(slice_counts(pred, gt), [[1, 2, 3], [0, 0, 1]])
    # (N, 1, H, W) input gives the same result
    np.testing.assert_array_equal(slice_counts(pred[:, None], gt[:, None]), [[1, 2, 3], [0, 0, 1]])


def test_perfect_prediction():
    gt = torch.stack([_mask(on=[(0, 0), (1, 1)]), _mask(), _mask(on=[(2, 2)])])
    m = compute_metrics(slice_counts(gt, gt), ["a", "a", "b"])
    for k in ("global_dice", "global_iou", "patient_dice", "patient_iou", "pos_slice_dice"):
        assert m[k] == pytest.approx(1.0), k
    assert m["empty_fp_rate"] == 0.0
    assert (m["n_slices"], m["n_pos_slices"], m["n_empty_slices"], m["n_patients"]) == (3, 2, 1, 2)


def test_hand_computed_values():
    # patient a: slice 1 tp=1 pred=2 gt=3; slice 2 empty gt, 1 false positive pixel
    # patient b: slice 3 tp=2 pred=2 gt=2 (perfect)
    pred = torch.stack([_mask(on=[(0, 0), (0, 1)]), _mask(on=[(3, 3)]), _mask(on=[(2, 2), (2, 3)])])
    gt = torch.stack([_mask(on=[(0, 1), (1, 1), (2, 2)]), _mask(), _mask(on=[(2, 2), (2, 3)])])
    m = compute_metrics(slice_counts(pred, gt), ["a", "a", "b"])
    # global: tp=3, pred=5, gt=5
    assert m["global_dice"] == pytest.approx(2 * 3 / 10)
    assert m["global_iou"] == pytest.approx(3 / 7)
    # patient a volume: tp=1, pred=3, gt=3 -> dice 1/3, iou 1/5; patient b: 1
    assert m["per_patient_dice"]["a"] == pytest.approx(1 / 3)
    assert m["patient_dice"] == pytest.approx((1 / 3 + 1) / 2)
    assert m["patient_iou"] == pytest.approx((1 / 5 + 1) / 2)
    # positive slices: slice 1 dice 2*1/5, slice 3 dice 1
    assert m["pos_slice_dice"] == pytest.approx((0.4 + 1) / 2)
    assert m["empty_fp_rate"] == 1.0


def test_empty_prediction_on_tumor():
    gt = torch.stack([_mask(on=[(0, 0)]), _mask()])
    pred = torch.zeros_like(gt)
    m = compute_metrics(slice_counts(pred, gt), ["a", "a"])
    assert m["global_dice"] == 0.0
    assert m["global_iou"] == 0.0
    assert m["patient_dice"] == 0.0
    assert m["pos_slice_dice"] == 0.0
    assert m["empty_fp_rate"] == 0.0


def test_all_empty():
    # no tumor anywhere and nothing predicted: Dice/IoU defined as 1, no positive slices
    gt = torch.zeros(3, 4, 4, dtype=torch.bool)
    m = compute_metrics(slice_counts(gt, gt), ["a", "a", "b"])
    assert m["global_dice"] == 1.0 and m["patient_dice"] == 1.0 and m["patient_iou"] == 1.0
    assert math.isnan(m["pos_slice_dice"])
    assert m["empty_fp_rate"] == 0.0


def test_false_positive_on_empty_patient():
    # patient b has no tumor but gets a predicted pixel: Dice 0 for that patient
    pred = torch.stack([_mask(on=[(0, 0)]), _mask(on=[(1, 1)])])
    gt = torch.stack([_mask(on=[(0, 0)]), _mask()])
    m = compute_metrics(slice_counts(pred, gt), ["a", "b"])
    assert m["per_patient_dice"] == {"a": 1.0, "b": 0.0}
    assert m["empty_fp_rate"] == 1.0
    assert m["global_dice"] == pytest.approx(2 / 3)
