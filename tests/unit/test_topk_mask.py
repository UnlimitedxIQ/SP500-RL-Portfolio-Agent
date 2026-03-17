from __future__ import annotations

import torch

from sp500_rl.training.actions import deterministic_topk


def test_topk_respects_mask() -> None:
    scores = torch.tensor([[0.1, 0.9, 0.8, -1e9]], dtype=torch.float32)
    mask = torch.tensor([[True, True, False, False]], dtype=torch.bool)
    idx = deterministic_topk(scores, mask, k=2)
    selected = idx[0].tolist()
    assert 2 not in selected
    assert 3 not in selected
