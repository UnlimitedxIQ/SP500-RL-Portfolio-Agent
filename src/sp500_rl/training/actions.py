from __future__ import annotations

import torch


def deterministic_topk(scores: torch.Tensor, mask: torch.Tensor, k: int) -> torch.Tensor:
    """
    scores: (B, N) with masked entries already -inf
    mask: (B, N) bool
    returns: indices (B, K_eff_max) padded with -1 for rows with fewer eligible assets.
    """
    b, n = scores.shape
    k = min(k, n)
    min_value = torch.finfo(scores.dtype).min
    masked_scores = torch.nan_to_num(scores, nan=min_value, posinf=1e6, neginf=min_value)
    masked_scores = masked_scores.masked_fill(~mask, min_value)
    _, order = torch.sort(masked_scores, dim=-1, descending=True, stable=True)
    top = order[:, :k]
    real_n = mask.sum(dim=1).clamp(max=k)
    slots = torch.arange(k, device=scores.device).unsqueeze(0).expand(b, k)
    return torch.where(slots < real_n.unsqueeze(1), top, torch.full_like(top, -1))


def _plackett_luce_logp(
    clean_scores: torch.Tensor, mask: torch.Tensor, selected_idx: torch.Tensor
) -> torch.Tensor:
    """
    Vectorized Plackett-Luce log-probability using cumulative sum trick.
    O(B*K) instead of O(B*K*N) sequential logsumexp.

    clean_scores: (B, N) — nan/inf cleaned; masked positions at finfo.min
    mask:         (B, N) bool
    selected_idx: (B, K) — actions padded with -1 for invalid/padding slots
    returns:      log_prob (B,)
    """
    b = clean_scores.size(0)
    k = selected_idx.size(1)
    dtype = clean_scores.dtype
    device = clean_scores.device

    valid = selected_idx >= 0  # (B, K)
    idx_safe = selected_idx.clamp(min=0)  # (B, K) — clamp -1 to 0 for safe gather

    # Shift by per-row max eligible score for numerical stability (shift cancels in log-space).
    neginf_val = torch.finfo(dtype).min
    max_scores = clean_scores.masked_fill(~mask, neginf_val).max(-1, keepdim=True).values  # (B, 1)
    max_scores = max_scores.clamp(min=-1e9, max=1e9)  # guard all-masked rows
    shifted = clean_scores - max_scores  # (B, N); eligible ≤ 0, masked ≈ very negative

    # Total eligible mass after shifting.
    exp_shifted = shifted.exp() * mask.to(dtype=dtype)  # (B, N); masked → 0
    S_all = exp_shifted.sum(-1, keepdim=True)  # (B, 1)

    # Gather shifted scores for selected assets; mask out invalid slots before exp.
    selected_shifted = shifted.gather(1, idx_safe)  # (B, K)
    selected_shifted = selected_shifted.masked_fill(~valid, float("-inf"))
    exp_sel = selected_shifted.exp()  # (B, K); invalid → 0, valid ∈ (0, 1]

    # cumsum_before[b, j] = sum of exp_sel[b, 0..j-1] (mass of assets already chosen).
    zeros_col = torch.zeros(b, 1, dtype=dtype, device=device)
    cumsum_before = torch.cat([zeros_col, exp_sel[:, :-1].cumsum(-1)], dim=1)  # (B, K)
    remaining = (S_all - cumsum_before).clamp(min=1e-6)  # (B, K)

    # log_prob contribution per valid slot: selected_shifted[b,j] - log(remaining[b,j]).
    log_contrib = (selected_shifted - remaining.log()).masked_fill(~valid, 0.0)
    return log_contrib.sum(-1)  # (B,)


def sample_topk_plackett(
    scores: torch.Tensor, mask: torch.Tensor, k: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Samples K assets without replacement from the Plackett-Luce distribution.

    Uses the Gumbel-Top-K trick (Vieira 2014; Kool et al. 2019): mathematically
    equivalent to sequential multinomial sampling but O(N log K) with no in-place
    CUDA advanced indexing, fixing the device-side assertion crash.

    Returns:
      selected_idx: (B, K) with -1 padding when eligible < K
      log_prob:     (B,)
    """
    b, n = scores.shape
    k = min(k, n)
    min_value = torch.finfo(scores.dtype).min

    # Clean scores and mask ineligible positions.
    clean = torch.nan_to_num(scores, nan=min_value, posinf=1e6, neginf=min_value)
    clean = clean.masked_fill(~mask, min_value)

    eligible_counts = mask.sum(-1)  # (B,)

    # Gumbel-Top-K: add Gumbel(0,1) noise and take the top-K indices.
    u = torch.rand_like(clean).clamp(min=1e-20, max=1.0 - 1e-7)
    gumbel = -torch.log(-torch.log(u))
    noisy = clean + gumbel  # masked positions stay near min_value (ranked last)

    _, topk_idx = noisy.topk(k, dim=-1)  # (B, K)

    # Pad slots beyond the eligible count with -1.
    slot_rank = torch.arange(k, device=scores.device).unsqueeze(0)  # (1, K)
    valid_slots = slot_rank < eligible_counts.unsqueeze(1)  # (B, K)
    selected_idx = torch.where(valid_slots, topk_idx, torch.full_like(topk_idx, -1))

    log_prob = _plackett_luce_logp(clean, mask, selected_idx)
    return selected_idx, log_prob


def log_prob_of_selected(
    scores: torch.Tensor, mask: torch.Tensor, selected_idx: torch.Tensor
) -> torch.Tensor:
    """
    Computes Plackett-Luce log probability of the provided selection order.
    selected_idx shape: (B, K), may include -1 padding.
    """
    min_value = torch.finfo(scores.dtype).min
    clean = torch.nan_to_num(scores, nan=min_value, posinf=1e6, neginf=min_value)
    clean = clean.masked_fill(~mask, min_value)
    return _plackett_luce_logp(clean, mask, selected_idx)


def entropy_of_scores(scores: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    min_value = torch.finfo(scores.dtype).min
    logits = torch.nan_to_num(scores, nan=min_value, posinf=1e6, neginf=min_value)
    logits = logits.masked_fill(~mask, min_value)
    probs = torch.softmax(logits, dim=-1)
    probs = torch.where(torch.isfinite(probs), probs, torch.zeros_like(probs))
    ent = -(probs * torch.log(probs + 1e-12)).sum(dim=-1)
    return ent
