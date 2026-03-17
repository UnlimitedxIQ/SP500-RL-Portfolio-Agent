from __future__ import annotations

import torch

from sp500_rl.training.actions import deterministic_topk, log_prob_of_selected


def _reference_log_prob(scores: torch.Tensor, mask: torch.Tensor, selected_idx: torch.Tensor) -> torch.Tensor:
    b, _ = scores.shape
    k = selected_idx.shape[1]
    out = torch.zeros((b,), dtype=scores.dtype)
    for i in range(b):
        logits = scores[i].clone()
        logits[~mask[i]] = torch.finfo(scores.dtype).min
        for j in range(k):
            idx = int(selected_idx[i, j].item())
            if idx < 0:
                break
            probs = torch.softmax(logits, dim=-1)
            out[i] = out[i] + torch.log(probs[idx] + 1e-12)
            logits[idx] = torch.finfo(logits.dtype).min
    return out


def test_deterministic_topk_pads_rows_with_fewer_eligible_assets() -> None:
    scores = torch.tensor([[5.0, 4.0, -1.0, -2.0], [1.0, 3.0, 2.0, 0.0]])
    mask = torch.tensor([[True, True, False, False], [True, True, True, False]])
    out = deterministic_topk(scores, mask, k=3)
    expected = torch.tensor([[0, 1, -1], [1, 2, 0]])
    assert torch.equal(out, expected)


def test_log_prob_of_selected_matches_reference() -> None:
    scores = torch.tensor(
        [[1.2, 0.3, -0.4, -1.0], [0.5, 1.5, -0.2, 0.7]],
        dtype=torch.float32,
    )
    mask = torch.tensor(
        [[True, True, True, False], [True, True, False, True]],
        dtype=torch.bool,
    )
    selected = torch.tensor([[0, 2, 1], [1, 3, -1]], dtype=torch.long)

    actual = log_prob_of_selected(scores, mask, selected)
    expected = _reference_log_prob(scores, mask, selected)

    assert torch.allclose(actual, expected, atol=1e-6, rtol=1e-6)


def test_sample_topk_plackett_handles_nonfinite_scores_without_invalid_indices() -> None:
    torch.manual_seed(0)
    from sp500_rl.training.actions import sample_topk_plackett

    scores = torch.tensor(
        [[float('nan'), float('nan'), -1.0, -2.0], [float('-inf'), 0.5, 0.1, float('nan')]],
        dtype=torch.float32,
    )
    mask = torch.tensor(
        [[True, True, True, False], [False, True, True, True]],
        dtype=torch.bool,
    )
    selected, logp = sample_topk_plackett(scores, mask, k=2)

    assert selected.shape == (2, 2)
    assert torch.all((selected >= -1) & (selected < scores.shape[1]))
    assert torch.isfinite(logp).all()
    for row in range(selected.shape[0]):
        for col in range(selected.shape[1]):
            idx = int(selected[row, col].item())
            if idx >= 0:
                assert bool(mask[row, idx])
