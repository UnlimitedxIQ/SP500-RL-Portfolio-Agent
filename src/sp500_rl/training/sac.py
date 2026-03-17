"""SAC (Soft Actor-Critic) training for portfolio optimization.

Replaces PPO with an off-policy algorithm that:
1. Uses a replay buffer for sample efficiency
2. Has entropy regularization to prevent policy collapse
3. Supports auto-tuning of the entropy coefficient (alpha)
4. Uses twin Q-networks for stable value estimation
"""
from __future__ import annotations

import copy
import json
import math
import time
from contextlib import nullcontext
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.optim import Adam
from torch.optim.lr_scheduler import CosineAnnealingLR

from ..config import RunConfig, default_fold_map
from ..constants import PRD
from ..evaluation import regime_metrics_from_bins, regime_weighted_score, snapshots_in_range
from ..features import FeatureSnapshot, FeatureStore
from ..model import PortfolioActorCritic, resolve_device
from ..model_transformer import PortfolioQNetwork, TransformerActorCritic
from ..simulator import EpisodeState, Simulator
from ..utils.seeding import seed_everything
from .actions import (
    deterministic_topk,
    entropy_of_scores,
    log_prob_of_selected,
    sample_topk_plackett,
)
from .ppo import (
    RunningMeanStd,
    StaticTensorCache,
    TrainResult,
    _build_static_tensor_cache,
    _cpu_state_dict,
    _gather_tensor_batch,
    _utc_now_iso,
    _write_progress,
    evaluate_validation_metrics,
)
from ..regime_classifier import RegimeClassifier
from .replay_buffer import ReplayBuffer, Transition


def _autocast_context(device: torch.device, enabled: bool):
    if enabled and device.type == "cuda":
        return torch.amp.autocast("cuda")
    return nullcontext()


def _soft_update(target: nn.Module, source: nn.Module, tau: float) -> None:
    """Polyak averaging: target <- tau*source + (1-tau)*target."""
    for tp, sp in zip(target.parameters(), source.parameters()):
        tp.data.mul_(1.0 - tau).add_(sp.data, alpha=tau)


def _compute_action_weights(
    scores: torch.Tensor,
    mask: torch.Tensor,
    action_idx: torch.Tensor,
    k_select: int,
    score_temperature: float,
    n_assets: int,
) -> torch.Tensor:
    """Convert selected indices + scores into portfolio weight vector (B, N)."""
    b = scores.size(0)
    weights = torch.zeros(b, n_assets, device=scores.device, dtype=scores.dtype)
    for i in range(b):
        sel = action_idx[i]
        sel_valid = sel[sel >= 0]
        if len(sel_valid) == 0:
            continue
        sel_scores = scores[i, sel_valid]
        sel_w = torch.softmax(sel_scores / max(score_temperature, 0.01), dim=0)
        weights[i, sel_valid] = sel_w
    return weights


def _get_seq_emb(
    model: nn.Module,
    seq_x: torch.Tensor,
    device: torch.device,
) -> torch.Tensor:
    """Compute sequence embedding, handling the 'none' case."""
    base = getattr(model, "_orig_mod", model)
    if base.sequence_model_type == "none":
        b, n = seq_x.shape[0], seq_x.shape[1]
        return torch.zeros(b, n, base.sequence_emb_dim, dtype=seq_x.dtype, device=device)
    return base.sequence_encoder(seq_x)


def _cache_to_device(cache: StaticTensorCache, device: torch.device) -> StaticTensorCache:
    """Return a new StaticTensorCache with all tensors moved to *device*.

    Val/fold caches are stored on CPU to save VRAM and promoted to GPU only
    during evaluation calls.  Using non_blocking=True lets the H2C DMA transfer
    overlap with Python overhead.
    """
    return StaticTensorCache(
        x=cache.x.to(device, non_blocking=True),
        context=cache.context.to(device, non_blocking=True),
        mask=cache.mask.to(device, non_blocking=True),
        seq_x=cache.seq_x.to(device, non_blocking=True),
        sector_ids=cache.sector_ids.to(device, non_blocking=True),
        aux_target=cache.aux_target.to(device, non_blocking=True),
        aux_target_3m=cache.aux_target_3m.to(device, non_blocking=True),
        aux_target_vol=cache.aux_target_vol.to(device, non_blocking=True),
        alpha_scores=(
            cache.alpha_scores.to(device, non_blocking=True)
            if cache.alpha_scores is not None else None
        ),
    )


def _collect_regime_ir(
    model: nn.Module,
    simulator: Simulator,
    snapshots: list[FeatureSnapshot],
    device: torch.device,
    k_select: int,
    static_cache: StaticTensorCache,
    num_envs: int,
    score_temperature: float,
    annualization_factor: int = 12,
) -> dict[str, float]:
    """Run one forward pass over val snapshots to compute per-regime IR.

    Uses ``snap.regime_bin`` (0=low-vol, 1=mid, 2=high-vol) already stored
    on each ``FeatureSnapshot`` — no external SPY vol Series required.
    Mirrors the core loop of ``evaluate_validation_metrics`` but only
    collects active_returns and regime labels.
    """
    model.eval()
    base_model = getattr(model, "_orig_mod", model)
    state = simulator.initial_state()
    active_rets: list[float] = []
    regime_bins: list[int] = []
    amp_enabled = device.type == "cuda"

    with torch.no_grad():
        for snap_idx, snap in enumerate(snapshots):
            x, w_state, c, mask, seq_x, sector_ids, _a, _a3m, _av = _gather_tensor_batch(
                static_cache, simulator, snapshots, [snap_idx], [state], device, use_alpha=False,
            )
            pad_n = num_envs - 1
            if pad_n > 0:
                x = x.expand(num_envs, -1, -1)
                w_state = w_state.expand(num_envs, -1, -1)
                c = c.expand(num_envs, -1)
                mask = mask.expand(num_envs, -1)
                seq_x = seq_x.expand(num_envs, -1, -1, -1)
                sector_ids = sector_ids.expand(num_envs, -1)

            with _autocast_context(device, amp_enabled):
                if base_model.sequence_model_type != "none":
                    seq_emb = base_model.sequence_encoder(seq_x).float()
                else:
                    seq_emb = torch.zeros(
                        (num_envs, seq_x.size(1), base_model.sequence_emb_dim),
                        dtype=x.dtype, device=device,
                    )
                scores, _v, _ap, _ap3m, _apv = model(
                    x, w_state, c, mask,
                    seq_x=None, sector_ids=sector_ids,
                    precomputed_seq_emb=seq_emb,
                )

            scores = scores[0:1].float()
            action_idx = deterministic_topk(scores, mask[0:1], k_select)[0].detach().cpu().numpy()
            score_arr = scores[0].detach().cpu().numpy()
            sel_valid = action_idx[action_idx >= 0]
            raw_weight_by_permno: dict[int, float] | None = None
            if len(sel_valid) > 0:
                sel_scores = score_arr[sel_valid]
                sel_weights = np.exp((sel_scores - sel_scores.max()) / score_temperature)
                sel_weights /= sel_weights.sum()
                raw_weight_by_permno = {
                    int(snap.permnos[i]): float(w)
                    for i, w in zip(sel_valid, sel_weights)
                    if snap.permnos[i] >= 0
                }

            out, state = simulator.step_with_selected(
                snap, [], state, collect_detail=False,
                raw_weight_by_permno=raw_weight_by_permno,
            )
            active_rets.append(out.active_ret)
            regime_bins.append(int(snap.regime_bin))

    return regime_metrics_from_bins(
        active_rets, [], [], regime_bins,
        annualization_factor=annualization_factor,
    )


def train_sac(
    *,
    config: RunConfig,
    simulator: Simulator,
    train_snaps: list[FeatureSnapshot],
    val_snaps: list[FeatureSnapshot],
    checkpoint_dir: str | Path | None = None,
    progress_path: str | Path | None = None,
    control_dir: str | Path | None = None,
    train_alpha_scores: np.ndarray | None = None,
    val_alpha_scores: np.ndarray | None = None,
    feature_store: FeatureStore | None = None,
) -> TrainResult:
    """Train a portfolio agent using SAC with Transformer architecture."""
    seed_everything(config.seed)
    device = resolve_device(config.device)

    # Derive context dim from actual data
    context_dim = int(train_snaps[0].context.shape[0])
    feat_dim = int(train_snaps[0].x.shape[1])

    # -- Precompute regime labels (Phase B: regime-conditioned reward shaping) --
    # Uses FeatureSnapshot.regime_bin set during feature engineering — O(N), zero overhead.
    regime_labels: np.ndarray = RegimeClassifier.regime_labels_for_snaps(train_snaps)

    # -- Build models --
    actor_kwargs = dict(
        n_assets=config.n_eligible,
        feat_dim=feat_dim,
        position_feat_dim=4,
        context_dim=context_dim,
        d_model=getattr(config, "transformer_d_model", 128),
        nhead=getattr(config, "transformer_nhead", 4),
        num_layers=getattr(config, "transformer_num_layers", 3),
        ff_dim=getattr(config, "transformer_ff_dim", 256),
        dropout=getattr(config, "transformer_dropout", 0.1),
        sequence_model_type=config.sequence_model_type,
        sequence_feat_dim=config.sequence_feat_dim,
        sequence_emb_dim=config.sequence_emb_dim,
        gnn_enabled=config.gnn_enabled,
        gnn_layers=config.gnn_layers,
        score_temperature=config.score_temperature,
        aux_grad_scale=config.aux_grad_scale,
        # FTRL-inspired cross-stock attention
        cross_stock_attn_enabled=getattr(config, "cross_stock_attn_enabled", False),
        cross_stock_attn_heads=getattr(config, "cross_stock_attn_heads", 4),
        cross_stock_attn_layers=getattr(config, "cross_stock_attn_layers", 1),
    )

    if getattr(config, "model_type", "mlp") == "transformer":
        actor = TransformerActorCritic(**actor_kwargs).to(device)
    else:
        # Fallback to MLP actor-critic
        actor = PortfolioActorCritic(
            n_assets=config.n_eligible,
            feat_dim=feat_dim,
            position_feat_dim=4,
            context_dim=context_dim,
            pooling_type=config.pooling_type,
            attention_heads=config.attention_heads,
            separate_actor_critic_trunks=config.separate_actor_critic_trunks,
            set_transformer_layers=config.set_transformer_layers,
            set_transformer_heads=config.set_transformer_heads,
            sequence_model_type=config.sequence_model_type,
            sequence_feat_dim=config.sequence_feat_dim,
            sequence_emb_dim=config.sequence_emb_dim,
            gnn_enabled=config.gnn_enabled,
            gnn_layers=config.gnn_layers,
            score_temperature=config.score_temperature,
            aux_grad_scale=config.aux_grad_scale,
        ).to(device)

    d_model = getattr(config, "transformer_d_model", 128)
    q_kwargs = dict(
        n_assets=config.n_eligible,
        feat_dim=feat_dim,
        position_feat_dim=4,
        context_dim=context_dim,
        d_model=d_model,
        nhead=getattr(config, "transformer_nhead", 4),
        num_layers=2,  # Q-nets use fewer layers
        ff_dim=getattr(config, "transformer_ff_dim", 256),
        dropout=getattr(config, "transformer_dropout", 0.1),
        sequence_emb_dim=config.sequence_emb_dim,
        # FTRL-inspired cross-stock attention
        cross_stock_attn_enabled=getattr(config, "cross_stock_attn_enabled", False),
        cross_stock_attn_heads=getattr(config, "cross_stock_attn_heads", 4),
        cross_stock_attn_layers=getattr(config, "cross_stock_attn_layers", 1),
    )

    q1 = PortfolioQNetwork(**q_kwargs).to(device)
    q2 = PortfolioQNetwork(**q_kwargs).to(device)
    target_q1 = copy.deepcopy(q1)
    target_q2 = copy.deepcopy(q2)
    # Freeze targets
    for p in target_q1.parameters():
        p.requires_grad = False
    for p in target_q2.parameters():
        p.requires_grad = False

    # -- Entropy coefficient (auto-tuned) --
    sac_auto_alpha = getattr(config, "sac_auto_alpha", True)
    sac_alpha_init = getattr(config, "sac_alpha_init", 0.2)
    target_entropy_ratio = getattr(config, "sac_target_entropy_ratio", 0.5)
    regime_conditional_alpha = getattr(config, "regime_conditional_alpha", False)

    if regime_conditional_alpha:
        # Per-regime log_alpha: index 0=low_vol, 1=mid_vol, 2=high_vol.
        # A single 1-D tensor keeps the optimizer API unchanged — Adam([log_alpha])
        # will track all 3 entries; gradients only flow through entries sampled
        # in the current batch, so they diverge naturally.
        log_alpha = torch.tensor(
            [math.log(sac_alpha_init)] * 3,
            device=device, requires_grad=sac_auto_alpha,
        )
        _base_te = -target_entropy_ratio * config.k_select
        _high_scale = getattr(config, "regime_high_vol_entropy_scale", 1.5)
        _mid_scale = getattr(config, "regime_mid_vol_entropy_scale", 1.2)
        # More negative target = agent must produce higher entropy = more exploration.
        target_entropy_per_regime = torch.tensor(
            [_base_te, _base_te * _mid_scale, _base_te * _high_scale],
            device=device, dtype=torch.float32,
        )
        target_entropy = float(_base_te)  # scalar fallback kept for compat
    else:
        # Standard single-alpha path — no behaviour change.
        log_alpha = torch.tensor(
            math.log(sac_alpha_init), device=device, requires_grad=sac_auto_alpha,
        )
        # Target entropy: -ratio * dim(action). For Plackett-Luce with K selections
        # from N assets, we use -ratio * K as a heuristic.
        target_entropy = -target_entropy_ratio * config.k_select

    # -- Optimizers --
    actor_lr = config.lr
    q_lr = config.lr
    alpha_lr = config.lr
    actor_optimizer = Adam(actor.parameters(), lr=actor_lr, weight_decay=config.weight_decay)
    q_optimizer = Adam(
        list(q1.parameters()) + list(q2.parameters()),
        lr=q_lr,
        weight_decay=config.weight_decay,
    )
    alpha_optimizer = Adam([log_alpha], lr=alpha_lr) if sac_auto_alpha else None

    # -- LR Schedulers (cosine annealing, matching PPO's approach) --
    sac_total_steps = getattr(config, "sac_total_steps", 100_000)
    actor_scheduler = CosineAnnealingLR(actor_optimizer, T_max=sac_total_steps, eta_min=config.lr_final)
    q_scheduler = CosineAnnealingLR(q_optimizer, T_max=sac_total_steps, eta_min=config.lr_final)

    # Dense reward guard: SAC doesn't implement differential Sharpe blending
    if getattr(config, "dense_reward_enabled", False):
        print("WARNING: dense_reward_enabled is not supported by SAC, ignoring")

    # -- Replay buffer (with optional PER) --
    buffer_capacity = getattr(config, "sac_buffer_capacity", 200_000)
    per_alpha = getattr(config, "sac_per_alpha", 0.0)
    per_beta_start = getattr(config, "sac_per_beta_start", 0.4)
    buffer = ReplayBuffer(
        buffer_capacity, config.n_eligible, config.k_select,
        per_alpha=per_alpha, per_beta_start=per_beta_start,
    )

    # -- Reward normalization --
    reward_normalizer: RunningMeanStd | None = None
    if config.reward_normalization:
        reward_normalizer = RunningMeanStd(beta=config.reward_norm_beta)

    # -- SAC hyperparameters --
    sac_batch_size = getattr(config, "sac_batch_size", 256)
    sac_warmup_steps = getattr(config, "sac_warmup_steps", 1000)
    sac_tau = getattr(config, "sac_tau", 0.005)
    sac_gamma = config.gamma
    sac_updates_per_step = getattr(config, "sac_updates_per_step", 1)
    sac_num_envs = getattr(config, "sac_num_envs", 8)
    sac_eval_every = getattr(config, "sac_eval_every_steps", 500)
    score_temperature = config.score_temperature

    # -- Build static tensor cache --
    # train_cache stays on GPU (accessed every env step during rollout collection).
    # val/fold caches are built on CPU to save VRAM (~290 MB freed); they are
    # promoted to GPU only during evaluation via _cache_to_device(), then deleted.
    train_cache = _build_static_tensor_cache(train_snaps, device, train_alpha_scores)
    _cpu_dev = torch.device("cpu")
    val_cache_cpu = _build_static_tensor_cache(val_snaps, _cpu_dev, val_alpha_scores) if val_snaps else None

    # -- Regime lookup (Phase C): one int per snapshot, indexed by snap_idx --
    # Avoids storing regime in the replay buffer; instead we look up the regime
    # of any sampled transition via regime_bins_t[snap_idx].
    if regime_conditional_alpha:
        regime_bins_t = torch.tensor(
            [int(s.regime_bin) for s in train_snaps],
            dtype=torch.long, device=device,
        )

    # -- Multi-fold validation caches --
    fold_val_caches: dict[str, tuple[list[FeatureSnapshot], StaticTensorCache]] = {}
    if config.multi_fold_validation:
        if feature_store is None:
            raise ValueError("multi_fold_validation requires feature_store to be passed")
        fold_map = default_fold_map()
        for fid in config.multi_fold_ids:
            if fid not in fold_map:
                raise ValueError(f"Unknown fold_id in multi_fold_ids: {fid}")
            fold_spec = fold_map[fid]
            fold_snaps = snapshots_in_range(feature_store, fold_spec.val_start, fold_spec.val_end)
            if fold_snaps:
                fold_cache = _build_static_tensor_cache(fold_snaps, _cpu_dev)  # CPU to save VRAM
                fold_val_caches[fid] = (fold_snaps, fold_cache)
                print(f"  Multi-fold: {fid} val [{fold_spec.val_start}..{fold_spec.val_end}] -> {len(fold_snaps)} snaps")
            else:
                print(f"  Multi-fold: {fid} val has 0 snapshots, skipping")
        if not fold_val_caches:
            raise ValueError("multi_fold_validation enabled but no fold produced validation snapshots")

    # -- Overfitting mitigations config --
    feature_noise_std = getattr(config, "feature_noise_std", 0.0)
    sac_alpha_floor = getattr(config, "sac_alpha_floor", 0.0)
    cost_randomize_range = getattr(config, "cost_randomize_range", 0.0)
    shuffle_snap_order = getattr(config, "shuffle_snap_order", False)

    # -- Environment state --
    rng = np.random.default_rng(config.seed)
    num_envs = min(sac_num_envs, len(train_snaps))

    n_train_snaps = len(train_snaps)
    if shuffle_snap_order:
        # Each env gets its own shuffled order of snapshot indices
        env_snap_orders = [list(range(n_train_snaps)) for _ in range(num_envs)]
        for order in env_snap_orders:
            rng.shuffle(order)
        env_snap_pos = [0] * num_envs
        env_positions = [env_snap_orders[i][0] for i in range(num_envs)]
    else:
        env_positions = rng.integers(0, n_train_snaps, size=num_envs, endpoint=False).tolist()
        env_snap_orders = None  # type: ignore[assignment]
        env_snap_pos = None  # type: ignore[assignment]

    env_states = [simulator.initial_state() for _ in range(num_envs)]

    # -- Checkpointing --
    best_val_ir = float("-inf")
    no_improve = 0
    alpha_restarts_done = 0
    stop_reason = "max_steps"
    best_state_dict = _cpu_state_dict(actor)
    best_checkpoint_path: str | None = None
    if checkpoint_dir is not None:
        Path(checkpoint_dir).mkdir(parents=True, exist_ok=True)
        best_checkpoint_path = str(Path(checkpoint_dir) / "checkpoint_best.pt")

    progress_file = Path(progress_path) if progress_path is not None else None
    history: list[dict[str, Any]] = []
    validation_history: list[dict[str, Any]] = []
    amp_enabled = config.enable_amp and device.type == "cuda"

    print(f"SAC training: {sac_total_steps} steps, {num_envs} envs, "
          f"buffer={buffer_capacity}, batch={sac_batch_size}, "
          f"feat_dim={feat_dim}, d_model={d_model}")
    print(f"Actor params: {sum(p.numel() for p in actor.parameters()):,}")
    print(f"Q-net params: {sum(p.numel() for p in q1.parameters()):,} (x2)")
    print(f"Anti-overfit: noise_std={feature_noise_std}(grad-only), alpha_floor={sac_alpha_floor}, "
          f"cost_rand=+/-{cost_randomize_range}bps, shuffle={shuffle_snap_order}, "
          f"PER(a={per_alpha},b={per_beta_start}->1.0), reward_norm={config.reward_normalization}, "
          f"spectral_norm=Q-net, cosine_lr={config.lr}->{config.lr_final}")

    start_time = time.perf_counter()

    # -- Main SAC loop --
    global_step = 0
    q_loss = torch.tensor(0.0, device=device)
    actor_loss = torch.tensor(0.0, device=device)
    for step in range(1, sac_total_steps + 1):
        global_step = step

        # -- Collect transitions from all envs (BATCHED forward pass) --
        actor.eval()
        with torch.no_grad():
            # Build batched tensors for all envs at once
            idx_t = torch.tensor(env_positions, dtype=torch.long, device=device)
            x_batch = train_cache.x.index_select(0, idx_t)
            c_batch = train_cache.context.index_select(0, idx_t)
            m_batch = train_cache.mask.index_select(0, idx_t)
            sx_batch = train_cache.seq_x.index_select(0, idx_t)
            sid_batch = train_cache.sector_ids.index_select(0, idx_t)

            w_np_batch = np.stack([
                simulator.position_state_features(train_snaps[env_positions[i]], env_states[i])
                for i in range(num_envs)
            ], axis=0)
            w_batch = torch.as_tensor(w_np_batch, dtype=torch.float32, device=device)

            if step <= sac_warmup_steps:
                # Random policy during warmup
                scores_batch = torch.randn(num_envs, config.n_eligible, device=device)
                scores_batch = scores_batch.masked_fill(~m_batch, torch.finfo(scores_batch.dtype).min)
            else:
                scores_batch, _, _, _, _ = actor(
                    x_batch, w_batch, c_batch, m_batch,
                    seq_x=sx_batch, sector_ids=sid_batch,
                )
                scores_batch = scores_batch.float()

            try:
                action_idx_batch, _ = sample_topk_plackett(scores_batch, m_batch, config.k_select)
            except Exception:
                action_idx_batch = deterministic_topk(scores_batch, m_batch, config.k_select)
            action_weights_batch = _compute_action_weights(
                scores_batch, m_batch, action_idx_batch, config.k_select,
                score_temperature, config.n_eligible,
            )

            # Step each env through the simulator (CPU-bound, must be serial)
            action_idx_cpu = action_idx_batch.cpu().numpy()
            aw_cpu = action_weights_batch.cpu().numpy()
            for env_i in range(num_envs):
                snap_idx = env_positions[env_i]
                snap = train_snaps[snap_idx]

                sel_valid_np = action_idx_cpu[env_i][action_idx_cpu[env_i] >= 0]
                raw_weight_by_permno: dict[int, float] | None = None
                if sel_valid_np.size > 0:
                    raw_weight_by_permno = {
                        int(snap.permnos[j]): float(aw_cpu[env_i, j])
                        for j in sel_valid_np
                        if snap.permnos[j] >= 0
                    }

                # Mitigation 3: transaction cost randomization
                rand_cost_rate = None
                if cost_randomize_range > 0:
                    base_bps = config.cost_bps
                    low = max(1.0, base_bps - cost_randomize_range)
                    high = base_bps + cost_randomize_range
                    rand_cost_rate = rng.uniform(low, high) / 10_000.0

                out, new_state = simulator.step_with_selected(
                    snap, [], env_states[env_i],
                    collect_detail=False,
                    raw_weight_by_permno=raw_weight_by_permno,
                    cost_rate=rand_cost_rate,
                )

                # Mitigation 4: snap index shuffling
                if shuffle_snap_order:
                    env_snap_pos[env_i] += 1
                    done = env_snap_pos[env_i] >= n_train_snaps
                    if done:
                        rng.shuffle(env_snap_orders[env_i])
                        env_snap_pos[env_i] = 0
                    next_snap_idx = env_snap_orders[env_i][env_snap_pos[env_i]]
                else:
                    next_snap_idx = (snap_idx + 1) % n_train_snaps
                    done = next_snap_idx == 0

                next_w_np = simulator.position_state_features(
                    train_snaps[next_snap_idx], new_state
                )

                raw_reward = out.reward_components.reward
                # Update normalizer stats but store RAW reward in buffer.
                # Normalization happens at gradient time so all batch items
                # use the same (current) statistics — avoids distribution shift.
                if reward_normalizer is not None:
                    reward_normalizer.update(torch.tensor([raw_reward]))

                buffer.add(Transition(
                    snap_idx=snap_idx,
                    w_state=w_np_batch[env_i],
                    action_indices=action_idx_cpu[env_i],
                    action_weights=aw_cpu[env_i],
                    reward=raw_reward,
                    next_snap_idx=next_snap_idx,
                    next_w_state=next_w_np,
                    done=done,
                    regime=int(regime_labels[snap_idx]),
                ))

                env_states[env_i] = new_state
                env_positions[env_i] = next_snap_idx
                if done:
                    env_states[env_i] = simulator.initial_state()

        # -- Skip gradient updates until buffer is warm --
        if not buffer.is_ready(sac_batch_size):
            continue

        # -- Gradient updates --
        actor.train()
        q1.train()
        q2.train()

        for _ in range(sac_updates_per_step):
            # PER beta annealing: 0.4 → 1.0 over training
            per_beta = min(1.0, per_beta_start + (1.0 - per_beta_start) * (step / sac_total_steps))
            batch = buffer.sample(sac_batch_size, rng, beta=per_beta)

            # Gather state tensors from cache
            snap_indices = torch.as_tensor(batch["snap_idx"], dtype=torch.long, device=device)
            next_snap_indices = torch.as_tensor(batch["next_snap_idx"], dtype=torch.long, device=device)

            # Per-regime alpha lookup (Phase C) — derived from snapshot index, not buffer field
            if regime_conditional_alpha:
                regime_b = regime_bins_t[snap_indices]        # (B,) in {0, 1, 2}
                regime_b_next = regime_bins_t[next_snap_indices]  # (B,) for Q-target

            x_b = train_cache.x.index_select(0, snap_indices)
            # Mitigation 1b: feature noise during gradient updates
            if feature_noise_std > 0:
                noise = torch.randn_like(x_b) * feature_noise_std
                x_b = (x_b + noise).clamp(0.0, 1.0)
            c_b = train_cache.context.index_select(0, snap_indices)
            m_b = train_cache.mask.index_select(0, snap_indices)
            sx_b = train_cache.seq_x.index_select(0, snap_indices)
            sid_b = train_cache.sector_ids.index_select(0, snap_indices)
            w_b = torch.as_tensor(batch["w_state"], dtype=torch.float32, device=device)
            aw_b = torch.as_tensor(batch["action_weights"], dtype=torch.float32, device=device)
            rewards_raw = torch.as_tensor(batch["rewards"], dtype=torch.float32, device=device)
            if reward_normalizer is not None:
                rewards_b = reward_normalizer.normalize(rewards_raw)
                # Clamp to prevent extreme normalized rewards from blowing up Q-targets
                rewards_b = rewards_b.clamp(-10.0, 10.0)
            else:
                rewards_b = rewards_raw
            dones_b = torch.as_tensor(batch["dones"], dtype=torch.float32, device=device)

            # -- Regime-conditioned reward shaping (Phase B) --
            if getattr(config, "regime_reward_shaping", False):
                regime_b = torch.as_tensor(batch["regimes"], dtype=torch.long, device=device)
                high_scale = getattr(config, "regime_high_vol_reward_scale", 1.5)
                low_scale = getattr(config, "regime_low_vol_reward_scale", 0.8)
                regime_scale = torch.where(
                    regime_b == 2,
                    torch.full_like(rewards_b, high_scale),
                    torch.where(
                        regime_b == 0,
                        torch.full_like(rewards_b, low_scale),
                        torch.ones_like(rewards_b),  # mid_vol: no scaling
                    ),
                )
                rewards_b = rewards_b * regime_scale

            # Next state
            x_next = train_cache.x.index_select(0, next_snap_indices)
            c_next = train_cache.context.index_select(0, next_snap_indices)
            m_next = train_cache.mask.index_select(0, next_snap_indices)
            sx_next = train_cache.seq_x.index_select(0, next_snap_indices)
            sid_next = train_cache.sector_ids.index_select(0, next_snap_indices)
            w_next = torch.as_tensor(batch["next_w_state"], dtype=torch.float32, device=device)

            # Alpha coefficient(s) — per-regime or scalar
            if regime_conditional_alpha:
                alpha_b = log_alpha[regime_b].detach().exp()          # (B,) for actor loss
                alpha_b_next = log_alpha[regime_b_next].detach().exp()  # (B,) for Q target
            else:
                alpha_b = log_alpha.detach().exp()      # scalar tensor
                alpha_b_next = alpha_b

            # -- Q-network update --
            with torch.no_grad():
                # Sample next action from current policy (no autocast for consistency)
                next_scores, _, _, _, _ = actor(
                    x_next, w_next, c_next, m_next,
                    seq_x=sx_next, sector_ids=sid_next,
                )
                next_action_idx, next_log_prob = sample_topk_plackett(
                    next_scores.float(), m_next, config.k_select
                )
                next_aw = _compute_action_weights(
                    next_scores.float(), m_next, next_action_idx, config.k_select,
                    score_temperature, config.n_eligible,
                )

                # Compute sequence embeddings for Q targets
                seq_emb_next = _get_seq_emb(actor, sx_next, device).float()

                # Target Q-values
                target_q1_val = target_q1(
                    x_next, w_next, c_next, m_next, seq_emb_next, next_aw,
                ).float()
                target_q2_val = target_q2(
                    x_next, w_next, c_next, m_next, seq_emb_next, next_aw,
                ).float()
                min_target_q = torch.min(target_q1_val, target_q2_val)
                # Clamp log_prob to prevent -inf from Plackett-Luce on degenerate scores
                safe_next_logp = next_log_prob.float().clamp(min=-50.0)
                q_target = rewards_b + sac_gamma * (1.0 - dones_b) * (min_target_q - alpha_b_next * safe_next_logp)
                # Prevent extreme Q-targets from blowing up MSE loss
                q_target = q_target.clamp(-100.0, 100.0)

            # Current Q-values (no autocast for Q-loss to avoid float16/float32 mismatch)
            seq_emb_curr = _get_seq_emb(actor, sx_b, device).detach()
            q1_val = q1(x_b, w_b, c_b, m_b, seq_emb_curr, aw_b)
            q2_val = q2(x_b, w_b, c_b, m_b, seq_emb_curr, aw_b)

            # Per-sample MSE loss for PER weighting
            q1_loss_per = (q1_val.float() - q_target.float()).pow(2)
            q2_loss_per = (q2_val.float() - q_target.float()).pow(2)
            is_weights_t = torch.as_tensor(batch["is_weights"], dtype=torch.float32, device=device)
            q_loss = (is_weights_t * (q1_loss_per + q2_loss_per)).mean()

            # Update PER priorities with TD-errors
            with torch.no_grad():
                td_errors = torch.abs(q_target - torch.min(q1_val.float(), q2_val.float()))
                buffer.update_priorities(batch["indices"], td_errors.cpu().numpy())

            if torch.isfinite(q_loss):
                q_optimizer.zero_grad(set_to_none=True)
                q_loss.backward()
                nn.utils.clip_grad_norm_(
                    list(q1.parameters()) + list(q2.parameters()),
                    config.max_grad_norm,
                )
                q_optimizer.step()

            # -- Actor update --
            # Freeze Q-networks during actor update
            for p in q1.parameters():
                p.requires_grad = False
            for p in q2.parameters():
                p.requires_grad = False

            # Actor forward (no autocast for gradient consistency)
            new_scores, _, aux_pred, aux_pred_3m, aux_pred_vol = actor(
                x_b, w_b, c_b, m_b, seq_x=sx_b, sector_ids=sid_b,
            )
            new_action_idx, new_log_prob = sample_topk_plackett(
                new_scores.float(), m_b, config.k_select
            )
            new_aw = _compute_action_weights(
                new_scores.float(), m_b, new_action_idx, config.k_select,
                score_temperature, config.n_eligible,
            )
            seq_emb_actor = _get_seq_emb(actor, sx_b, device)
            q1_pi = q1(x_b, w_b, c_b, m_b, seq_emb_actor.detach(), new_aw)
            q2_pi = q2(x_b, w_b, c_b, m_b, seq_emb_actor.detach(), new_aw)
            min_q_pi = torch.min(q1_pi.float(), q2_pi.float())

            actor_loss = (alpha_b * new_log_prob.float().clamp(min=-50.0) - min_q_pi).mean()

            # Auxiliary losses (same as PPO)
            aux_targets = train_cache.aux_target.index_select(0, snap_indices)
            aux_targets_3m = train_cache.aux_target_3m.index_select(0, snap_indices)
            aux_targets_vol = train_cache.aux_target_vol.index_select(0, snap_indices)

            aux_loss = torch.tensor(0.0, device=device)
            if config.aux_loss_alpha > 0:
                valid_aux = m_b & ~torch.isnan(aux_targets) & ~torch.isnan(aux_pred)
                if valid_aux.any():
                    aux_loss = aux_loss + config.aux_loss_alpha * F.mse_loss(
                        aux_pred[valid_aux], aux_targets[valid_aux]
                    )
            if config.aux_loss_alpha_3m > 0:
                valid_3m = m_b & ~torch.isnan(aux_targets_3m) & ~torch.isnan(aux_pred_3m)
                if valid_3m.any():
                    aux_loss = aux_loss + config.aux_loss_alpha_3m * F.mse_loss(
                        aux_pred_3m[valid_3m], aux_targets_3m[valid_3m]
                    )
            if config.aux_loss_alpha_vol > 0:
                valid_vol = m_b & ~torch.isnan(aux_targets_vol) & ~torch.isnan(aux_pred_vol)
                if valid_vol.any():
                    aux_loss = aux_loss + config.aux_loss_alpha_vol * F.mse_loss(
                        aux_pred_vol[valid_vol], aux_targets_vol[valid_vol]
                    )

            total_actor_loss = actor_loss + aux_loss

            if torch.isfinite(total_actor_loss):
                actor_optimizer.zero_grad(set_to_none=True)
                total_actor_loss.backward()
                nn.utils.clip_grad_norm_(actor.parameters(), config.max_grad_norm)
                actor_optimizer.step()

            # Unfreeze Q-networks
            for p in q1.parameters():
                p.requires_grad = True
            for p in q2.parameters():
                p.requires_grad = True

            # -- Alpha (entropy coefficient) update --
            if sac_auto_alpha and alpha_optimizer is not None:
                if regime_conditional_alpha:
                    # Vectorized: gradients flow only through log_alpha[regime_b] entries
                    # present in this batch. Sparse regimes will update less frequently —
                    # acceptable given the planner's note on minimum batch count.
                    alpha_loss = -(
                        log_alpha[regime_b] * (new_log_prob.detach() + target_entropy_per_regime[regime_b])
                    ).mean()
                else:
                    alpha_loss = -(log_alpha * (new_log_prob.detach() + target_entropy)).mean()

                if torch.isfinite(alpha_loss):
                    alpha_optimizer.zero_grad(set_to_none=True)
                    alpha_loss.backward()
                    alpha_optimizer.step()
                # Mitigation 2: alpha floor to prevent entropy collapse
                # Also recover from NaN by resetting to init value
                with torch.no_grad():
                    if regime_conditional_alpha:
                        nan_mask = ~torch.isfinite(log_alpha)
                        if nan_mask.any():
                            log_alpha[nan_mask] = math.log(sac_alpha_init)
                        if sac_alpha_floor > 0:
                            log_alpha.clamp_(min=math.log(sac_alpha_floor))
                    else:
                        if not torch.isfinite(log_alpha):
                            log_alpha.fill_(math.log(sac_alpha_init))
                        elif sac_alpha_floor > 0:
                            log_alpha.clamp_(min=math.log(sac_alpha_floor))

            # -- Soft target update --
            _soft_update(target_q1, q1, sac_tau)
            _soft_update(target_q2, q2, sac_tau)

        # Release any fragmented allocations left by the gradient update loop.
        # Keeps peak VRAM stable across long runs (especially with updates_per_step > 1).
        if device.type == "cuda":
            torch.cuda.empty_cache()

        # -- LR scheduling (outside gradient loop — step once per env step) --
        actor_scheduler.step()
        q_scheduler.step()

        # -- Logging --
        if step % 100 == 0:
            elapsed = time.perf_counter() - start_time
            cur_lr = actor_scheduler.get_last_lr()[0]
            if regime_conditional_alpha:
                alpha_vals = log_alpha.detach().exp().tolist()  # [low, mid, high]
                alpha_val = sum(alpha_vals) / len(alpha_vals)   # mean for scalar compat
                entry = {
                    "step": step,
                    "q_loss": float(q_loss.item()),
                    "actor_loss": float(actor_loss.item()),
                    "alpha": alpha_val,
                    "alpha_low": alpha_vals[0],
                    "alpha_mid": alpha_vals[1],
                    "alpha_high": alpha_vals[2],
                    "buffer_size": len(buffer),
                    "elapsed_sec": elapsed,
                    "lr": cur_lr,
                }
            else:
                alpha_val = float(log_alpha.detach().exp())
                entry = {
                    "step": step,
                    "q_loss": float(q_loss.item()),
                    "actor_loss": float(actor_loss.item()),
                    "alpha": alpha_val,
                    "buffer_size": len(buffer),
                    "elapsed_sec": elapsed,
                    "lr": cur_lr,
                }
            history.append(entry)
            if step % 500 == 0:
                alpha_str = (
                    f"a=[{alpha_vals[0]:.3f},{alpha_vals[1]:.3f},{alpha_vals[2]:.3f}]"
                    if regime_conditional_alpha else f"a={alpha_val:.4f}"
                )
                print(
                    f"[SAC step {step}/{sac_total_steps}] "
                    f"Q={q_loss.item():.4f} actor={actor_loss.item():.4f} "
                    f"{alpha_str} lr={cur_lr:.2e} buf={len(buffer)} "
                    f"t={elapsed:.0f}s"
                )

        # -- Validation --
        if step % sac_eval_every == 0 and val_snaps:
            # Promote CPU val cache to GPU for this eval call only, then release.
            _eval_val_cache = _cache_to_device(val_cache_cpu, device) if val_cache_cpu is not None else None
            ir, active_cagr, max_dd = evaluate_validation_metrics(
                actor, simulator, val_snaps, device, config.k_select,
                static_cache=_eval_val_cache,
                num_envs=num_envs,
                score_temperature=score_temperature,
            )
            val_entry: dict[str, Any] = {
                "step": step,
                "val_ir": ir,
                "val_active_cagr": active_cagr,
                "val_max_dd": max_dd,
            }

            # Multi-fold validation: aggregate IR across all folds
            if config.multi_fold_validation and fold_val_caches:
                fold_irs: dict[str, float] = {}
                for fid, (f_snaps, f_cache_cpu) in fold_val_caches.items():
                    _f_cache_gpu = _cache_to_device(f_cache_cpu, device)
                    f_ir, _, _ = evaluate_validation_metrics(
                        actor, simulator, f_snaps, device, config.k_select,
                        static_cache=_f_cache_gpu,
                        num_envs=num_envs,
                        score_temperature=score_temperature,
                    )
                    del _f_cache_gpu  # release GPU memory before next fold
                    fold_irs[fid] = f_ir if f_ir is not None else 0.0
                    val_entry[f"val_ir_{fid}"] = fold_irs[fid]

                ir_values = list(fold_irs.values())
                if config.multi_fold_aggregation == "mean":
                    agg_ir = float(np.mean(ir_values))
                elif config.multi_fold_aggregation == "min":
                    agg_ir = float(np.min(ir_values))
                else:  # median
                    agg_ir = float(np.median(ir_values))
                val_entry["val_ir_multifold"] = agg_ir
                ir_val = agg_ir

                fold_ir_str = " ".join(f"{fid}={v:.4f}" for fid, v in fold_irs.items())
                print(
                    f"  -> VAL step {step}: IR(agg={config.multi_fold_aggregation})={ir_val:.4f} "
                    f"[{fold_ir_str}] CAGR={active_cagr:.4f} DD={max_dd:.4f}"
                )
            else:
                ir_val = ir if ir is not None else 0.0
                print(
                    f"  -> VAL step {step}: IR={ir_val:.4f} "
                    f"CAGR={active_cagr:.4f} DD={max_dd:.4f}"
                )

            # -- Regime-aware model selection --
            # Compute a weighted score that prioritises high-vol robustness.
            # Falls back to plain ir_val when disabled (backward-compatible).
            selection_score = ir_val
            if config.regime_aware_model_selection and val_cache is not None:
                r_dict = _collect_regime_ir(
                    actor, simulator, val_snaps, device, config.k_select,
                    static_cache=val_cache,
                    num_envs=num_envs,
                    score_temperature=score_temperature,
                    annualization_factor=config.annualization_factor,
                )
                val_entry["high_vol_ir"] = r_dict["high_vol_ir"]
                val_entry["low_vol_ir"] = r_dict["low_vol_ir"]
                selection_score = regime_weighted_score(
                    ir_val, r_dict, config.regime_selection_weights
                )
                val_entry["val_selection_score"] = selection_score
                print(
                    f"  -> Regime IR: high_vol={r_dict['high_vol_ir']:.4f} "
                    f"low_vol={r_dict['low_vol_ir']:.4f} "
                    f"weighted_score={selection_score:.4f}"
                )

            validation_history.append(val_entry)

            if selection_score > best_val_ir:
                best_val_ir = selection_score
                best_state_dict = _cpu_state_dict(actor)
                no_improve = 0
                if best_checkpoint_path:
                    torch.save(best_state_dict, best_checkpoint_path)
                    print(f"  -> New best model saved (IR={best_val_ir:.4f})")
            else:
                no_improve += 1

                # Alpha warm restart on plateau
                alpha_restart_patience = getattr(config, "sac_alpha_restart_patience", 20)
                alpha_restart_value = getattr(config, "sac_alpha_restart_value", 0.2)
                alpha_max_restarts = getattr(config, "sac_alpha_max_restarts", 3)
                if (
                    no_improve >= alpha_restart_patience
                    and alpha_restarts_done < alpha_max_restarts
                    and sac_auto_alpha
                    and alpha_optimizer is not None
                ):
                    with torch.no_grad():
                        log_alpha.fill_(math.log(alpha_restart_value))
                    alpha_optimizer.state.clear()
                    alpha_restarts_done += 1
                    no_improve = 0
                    print(f"  -> Alpha warm restart #{alpha_restarts_done}: "
                          f"alpha={alpha_restart_value}, optimizer reset")

                patience = config.early_stop_patience_evals
                if no_improve >= patience:
                    stop_reason = f"early_stop_no_improve_{no_improve}"
                    print(f"  -> Early stopping after {no_improve} evals without improvement")
                    break

            # Write progress
            if progress_file:
                payload = {
                    "run_id": config.run_id,
                    "algorithm": "sac",
                    "state": "running",
                    "step": step,
                    "total_steps": sac_total_steps,
                    "best_val_ir": best_val_ir,
                    "no_improve": no_improve,
                    "buffer_size": len(buffer),
                    "alpha": log_alpha.detach().exp().mean().item(),
                    "alpha_restarts": alpha_restarts_done,
                    "last_update_utc": _utc_now_iso(),
                }
                _write_progress(progress_file, payload)

    # -- Return result --
    # Load best weights back into actor
    actor.load_state_dict(best_state_dict)

    elapsed_total = time.perf_counter() - start_time
    bench_metrics = {
        "algorithm": "sac",
        "total_steps": global_step,
        "training_time_sec": elapsed_total,
        "final_buffer_size": len(buffer),
        "final_alpha": log_alpha.detach().exp().mean().item(),
        "actor_params": sum(p.numel() for p in actor.parameters()),
        "q_net_params": sum(p.numel() for p in q1.parameters()),
    }

    # -- Write completion state (mirrors ppo.py completion logic) --
    if progress_file:
        _write_progress(
            progress_file,
            {
                "run_id": config.run_id,
                "algorithm": "sac",
                "state": "completed",
                "step": global_step,
                "total_steps": sac_total_steps,
                "best_val_ir": None if best_val_ir == float("-inf") else float(best_val_ir),
                "no_improve": no_improve,
                "buffer_size": len(buffer),
                "alpha": log_alpha.detach().exp().mean().item(),
                "alpha_restarts": alpha_restarts_done,
                "stop_reason": stop_reason,
                "training_time_sec": elapsed_total,
                "bench_metrics": bench_metrics,
                "completed_at_utc": _utc_now_iso(),
                "last_update_utc": _utc_now_iso(),
            },
        )

    return TrainResult(
        model=actor,
        best_state_dict=best_state_dict,
        history=history,
        validation_history=validation_history,
        best_val_ir=best_val_ir,
        updates_run=global_step,
        best_checkpoint_path=best_checkpoint_path,
        stop_reason=stop_reason,
        bench_metrics=bench_metrics,
    )
