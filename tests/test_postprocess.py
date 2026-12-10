import torch

from src.evaluate import remove_small_components


def test_remove_small_components():
    p = torch.zeros(2, 10, 10, dtype=torch.bool)
    p[0, 1:4, 1:4] = True  # 9 px, kept
    p[0, 8, 8] = True      # 1 px, removed
    p[1, 0, 0] = True      # 1 px, removed
    q = remove_small_components(p, 5)
    assert q[0, 1:4, 1:4].all() and not q[0, 8, 8] and not q[1].any() and q.sum() == 9
    assert torch.equal(remove_small_components(p, 0), p)
