import random

import torch

from src.transforms import TrainTransform


def test_geometry_is_joint_and_mask_stays_binary():
    torch.manual_seed(0)
    random.seed(0)
    # no intensity change, identity normalization: image channel 0 is a copy of the mask
    t = TrainTransform({"mean": [0, 0, 0], "std": [1, 1, 1]}, brightness=0, contrast=0, gamma=(1, 1))
    mask = torch.zeros(1, 224, 224)
    mask[0, 50:90, 30:80] = 1
    img = torch.cat([mask, torch.rand(2, 224, 224)], 0)
    for _ in range(20):
        i, m = t(img.clone(), mask.clone())
        assert set(m.unique().tolist()) <= {0.0, 1.0}
        assert ((i[0] > 0.5) == (m[0] > 0.5)).float().mean() > 0.995


def test_intensity_changes_image_only():
    torch.manual_seed(0)
    random.seed(0)
    t = TrainTransform({"mean": [0, 0, 0], "std": [1, 1, 1]}, rotation=0, translate=0, scale=(1, 1),
                       brightness=0.5, contrast=0.5, p_gamma=1.0)
    t.geometry = lambda a, b: (a, b)  # disable flips too
    mask = torch.zeros(1, 8, 8)
    mask[0, 2:4, 2:4] = 1
    img = torch.rand(3, 8, 8)
    i, m = t(img.clone(), mask.clone())
    assert torch.equal(m, mask)
    assert not torch.allclose(i, img)
