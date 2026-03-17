"""Supervised encoder pre-training for warm-starting RL representations.

Iterates over all training snapshots as a supervised dataset, computing
MSE on pct-ranked aux targets (1m, 3m, vol) through the full encoder
pipeline WITHOUT detach -- so gradients flow into shared_stem, actor_trunk,
set_encoder, and GNN layers.

After pretraining, actor_score weights are re-initialized to prevent
pretrained biases from dominating early RL exploration.
"""
from __future__ import annotations

import logging
from typing import Any

import torch
from torch import nn
from torch.optim import Adam

from ..config import RunConfig
from ..model import PortfolioActorCritic

logger = logging.getLogger(__name__)


def _compute_aux_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    valid = mask & (~torch.isnan(target))
    target_filled = torch.nan_to_num(target, nan=0.0)
    sq_error = (pred - target_filled) ** 2
    weight = valid.to(dtype=sq_error.dtype)
    return (sq_error * weight).sum() / weight.sum().clamp(min=1.0)


def _compute_ic(
    pred: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
) -> float:
    """Rank IC (Spearman) between pred and target for valid entries."""
    valid = mask & (~torch.isnan(target)) & (~torch.isnan(pred))
    if valid.sum() < 5:
        return 0.0
    p = pred[valid].float()
    t = target[valid].float()

    def _rank(x: torch.Tensor) -> torch.Tensor:
        return x.argsort().argsort().float()

    rp = _rank(p)
    rt = _rank(t)
    rp = rp - rp.mean()
    rt = rt - rt.mean()
    denom = rp.norm() * rt.norm()
    if denom < 1e-12:
        return 0.0
    return float((rp * rt).sum() / denom)


def pretrain_encoder(
    model: PortfolioActorCritic,
    train_cache: Any,
    train_snaps: list,
    device: torch.device,
    config: RunConfig,
) -> dict[str, list[float]]:
    """Pre-train encoder with supervised aux objectives.

    Returns dict with 'loss' and 'ic_1m' history per epoch.
    """
    epochs = config.pretrain_epochs
    if epochs <= 0:
        return {"loss": [], "ic_1m": []}

    logger.info("Starting encoder pre-training for %d epochs (lr=%.1e)", epochs, config.pretrain_lr)

    # Temporarily set aux_grad_scale=1.0 so full gradients flow during pretraining
    original_scale = model.aux_grad_scale
    model.aux_grad_scale = 1.0

    optimizer = Adam(model.parameters(), lr=config.pretrain_lr, weight_decay=1e-4)
    n_snaps = len(train_snaps)
    batch_size = min(64, n_snaps)

    history: dict[str, list[float]] = {"loss": [], "ic_1m": []}

    for epoch in range(epochs):
        model.train()
        perm = torch.randperm(n_snaps)
        epoch_loss = 0.0
        n_batches = 0

        for start in range(0, n_snaps, batch_size):
            idx = perm[start : start + batch_size]
            b_x = train_cache.x[idx]
            b_ctx = train_cache.context[idx]
            b_mask = train_cache.mask[idx]
            b_seq = train_cache.seq_x[idx]
            b_sector = train_cache.sector_ids[idx]
            b_aux_1m = train_cache.aux_target[idx]
            b_aux_3m = train_cache.aux_target_3m[idx]
            b_aux_vol = train_cache.aux_target_vol[idx]

            # Zero w_state for pretraining (no position info before RL)
            b_w = torch.zeros(
                (len(idx), b_x.size(1), model.position_feat_dim),
                dtype=torch.float32,
                device=device,
            )

            _scores, _value, aux_pred_1m, aux_pred_3m, aux_pred_vol = model(
                b_x, b_w, b_ctx, b_mask, seq_x=b_seq, sector_ids=b_sector,
            )

            loss_1m = _compute_aux_loss(aux_pred_1m, b_aux_1m, b_mask)
            loss_3m = _compute_aux_loss(aux_pred_3m, b_aux_3m, b_mask)
            loss_vol = _compute_aux_loss(aux_pred_vol, b_aux_vol, b_mask)
            loss = loss_1m + 0.5 * loss_3m + 0.5 * loss_vol

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            epoch_loss += float(loss.detach())
            n_batches += 1

        avg_loss = epoch_loss / max(1, n_batches)

        # Compute IC on full training set
        model.eval()
        with torch.no_grad():
            all_pred_1m = []
            for cs in range(0, n_snaps, batch_size):
                ce = min(cs + batch_size, n_snaps)
                b_w_chunk = torch.zeros(
                    (ce - cs, train_cache.x.size(1), model.position_feat_dim),
                    dtype=torch.float32,
                    device=device,
                )
                _s, _v, p1m, _p3m, _pvol = model(
                    train_cache.x[cs:ce],
                    b_w_chunk,
                    train_cache.context[cs:ce],
                    train_cache.mask[cs:ce],
                    seq_x=train_cache.seq_x[cs:ce],
                    sector_ids=train_cache.sector_ids[cs:ce],
                )
                all_pred_1m.append(p1m)
            all_pred_1m_t = torch.cat(all_pred_1m, dim=0)
            flat_pred = all_pred_1m_t.reshape(-1)
            flat_target = train_cache.aux_target.reshape(-1)
            flat_mask = train_cache.mask.reshape(-1)
            ic = _compute_ic(flat_pred, flat_target, flat_mask)

        history["loss"].append(avg_loss)
        history["ic_1m"].append(ic)
        logger.info(
            "Pretrain epoch %d/%d  loss=%.4f  aux_IC=%.4f",
            epoch + 1, epochs, avg_loss, ic,
        )

    # Restore aux_grad_scale to configured value for RL
    model.aux_grad_scale = original_scale

    # Re-initialize actor_score weights to prevent pretrained biases
    # from dominating early RL exploration
    nn.init.normal_(model.actor_score.weight, mean=0.0, std=0.1)
    nn.init.zeros_(model.actor_score.bias)
    logger.info(
        "Encoder pre-training complete. Final loss=%.4f, IC=%.4f. "
        "Re-initialized actor_score weights.",
        history["loss"][-1] if history["loss"] else float("nan"),
        history["ic_1m"][-1] if history["ic_1m"] else 0.0,
    )

    return history
