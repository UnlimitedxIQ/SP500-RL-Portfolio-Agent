"""Diagnostic: trace one validation episode to find where passivity originates."""
from __future__ import annotations
import sys
import numpy as np
import torch

sys.path.insert(0, "src")

from sp500_rl.config import RunConfig, apply_fold
from sp500_rl.constants import REQUIRED_TABLES
from sp500_rl.data.loaders import load_canonical_data
from sp500_rl.features import build_feature_store
from sp500_rl.evaluation import snapshots_in_range
from sp500_rl.simulator import MonthlySimulator
from sp500_rl.model import PortfolioActorCritic, resolve_device
from sp500_rl.training.actions import deterministic_topk
from sp500_rl.training.ppo import _build_static_tensor_cache, _gather_tensor_batch


def main():
    cfg = RunConfig.from_path("configs/alpha_v7_quality.json")
    cfg = apply_fold(cfg)
    device = resolve_device(cfg.device)
    print(f"Device: {device}")

    # Load data
    data = load_canonical_data(cfg.data_dir, require_manifest=True)
    feature_store = build_feature_store(
        data, n_eligible=cfg.n_eligible,
        use_regime_embedding=cfg.use_regime_embedding,
        sequence_lookback=cfg.sequence_lookback,
    )
    simulator = MonthlySimulator(data, feature_store, cfg)

    # Get val snapshots
    val_snaps = snapshots_in_range(feature_store, cfg.val_start, cfg.val_end)
    print(f"Val snapshots: {len(val_snaps)}")
    if not val_snaps:
        print("No val snapshots!")
        return

    # Check features for NaN
    snap0 = val_snaps[0]
    x0 = snap0.x  # (N_ELIGIBLE, 17)
    mask0 = snap0.mask
    valid_x = x0[mask0]
    nan_count = np.isnan(valid_x).sum()
    nan_per_col = np.isnan(valid_x).sum(axis=0)
    print(f"\nFeature NaN check (first snapshot):")
    print(f"  Valid stocks: {mask0.sum()}")
    print(f"  Total NaN in valid features: {nan_count} / {valid_x.size}")
    print(f"  NaN per feature column: {nan_per_col}")
    if nan_count > 0:
        nan_rows = np.isnan(valid_x).any(axis=1).sum()
        print(f"  Stocks with ANY NaN feature: {nan_rows} / {mask0.sum()}")

    # Build fresh model (untrained, random init)
    model = PortfolioActorCritic(
        n_assets=cfg.n_eligible,
        feat_dim=snap0.x.shape[1],
        position_feat_dim=4,
        context_dim=snap0.context.shape[0],
        pooling_type=cfg.pooling_type,
        attention_heads=cfg.attention_heads,
        separate_actor_critic_trunks=cfg.separate_actor_critic_trunks,
        set_transformer_layers=cfg.set_transformer_layers,
        set_transformer_heads=cfg.set_transformer_heads,
        sequence_model_type=cfg.sequence_model_type,
        sequence_feat_dim=cfg.sequence_feat_dim,
        sequence_emb_dim=cfg.sequence_emb_dim,
        gnn_enabled=cfg.gnn_enabled,
        gnn_layers=cfg.gnn_layers,
    ).to(device)
    model.eval()

    # Build cache
    cache = _build_static_tensor_cache(val_snaps, device)
    state = simulator.initial_state()
    num_envs = 64

    # Run first 3 val steps
    for snap_idx in range(min(3, len(val_snaps))):
        snap = val_snaps[snap_idx]
        print(f"\n{'='*60}")
        print(f"Step {snap_idx}: date={snap.execution_date}, eligible={snap.eligible_count}")

        x, w_state, c, mask, seq_x, sector_ids, _aux, _aux3m, _auxv = _gather_tensor_batch(
            cache, simulator, val_snaps, [snap_idx], [state], device
        )

        # Check for NaN in input tensors
        print(f"  Input NaN: x={torch.isnan(x).sum().item()} w_state={torch.isnan(w_state).sum().item()} c={torch.isnan(c).sum().item()}")

        # Pad to num_envs
        x = x.expand(num_envs, -1, -1)
        w_state = w_state.expand(num_envs, -1, -1)
        c = c.expand(num_envs, -1)
        mask = mask.expand(num_envs, -1)
        seq_x = seq_x.expand(num_envs, -1, -1, -1)
        sector_ids = sector_ids.expand(num_envs, -1)

        with torch.no_grad():
            seq_emb = torch.zeros(
                (num_envs, seq_x.size(1), model.sequence_emb_dim),
                dtype=x.dtype, device=device,
            )
            scores, value, _ap, _ap3, _apv = model(
                x, w_state, c, mask,
                seq_x=None, sector_ids=sector_ids,
                precomputed_seq_emb=seq_emb,
            )

        scores_0 = scores[0].float()
        mask_0 = mask[0]
        valid_scores = scores_0[mask_0]

        print(f"  Mask: {mask_0.sum().item()} / {mask_0.numel()} valid")
        nan_scores = torch.isnan(valid_scores).sum().item()
        inf_scores = torch.isinf(valid_scores).sum().item()
        print(f"  Score NaN count: {nan_scores}, Inf count: {inf_scores}")
        if nan_scores == 0 and inf_scores == 0:
            print(f"  Score stats (valid): min={valid_scores.min().item():.6f} max={valid_scores.max().item():.6f} mean={valid_scores.mean().item():.6f} std={valid_scores.std().item():.6f}")
            print(f"  Score range: {(valid_scores.max() - valid_scores.min()).item():.8f}")
        else:
            print(f"  SCORES HAVE NaN/Inf - this is the bug!")
            finite = valid_scores[torch.isfinite(valid_scores)]
            if len(finite) > 0:
                print(f"  Finite scores: {len(finite)}, range [{finite.min().item():.6f}, {finite.max().item():.6f}]")
        print(f"  Value: {value[0].item():.6f}")

        # deterministic_topk
        action_idx = deterministic_topk(scores[0:1].float(), mask[0:1], cfg.k_select)[0].cpu().numpy()
        sel_valid = action_idx[action_idx >= 0]
        print(f"  Selected {len(sel_valid)} stocks: indices {sel_valid[:5]}...")

        # Score-weighted sizing
        score_arr = scores_0.cpu().numpy()
        if len(sel_valid) > 0:
            sel_scores = score_arr[sel_valid]
            print(f"  Sel score stats: min={np.nanmin(sel_scores):.6f} max={np.nanmax(sel_scores):.6f}")
            any_nan = np.isnan(sel_scores).any()
            print(f"  Sel scores NaN: {any_nan}")

            sel_weights = np.exp(sel_scores - np.nanmax(sel_scores))
            sel_weights_sum = np.nansum(sel_weights)
            print(f"  exp weights sum (before norm): {sel_weights_sum:.6f}, any NaN: {np.isnan(sel_weights).any()}")
            if sel_weights_sum > 0:
                sel_weights /= sel_weights_sum
            print(f"  Final weights: min={np.nanmin(sel_weights):.6f} max={np.nanmax(sel_weights):.6f} sum={np.nansum(sel_weights):.6f}")

            raw_weight_by_permno = {
                int(snap.permnos[i]): float(w)
                for i, w in zip(sel_valid, sel_weights)
                if snap.permnos[i] >= 0
            }
            n_valid = sum(1 for v in raw_weight_by_permno.values() if not np.isnan(v) and v > 0)
            print(f"  raw_weight_by_permno: {len(raw_weight_by_permno)} entries, {n_valid} with valid>0 weight, total={sum(v for v in raw_weight_by_permno.values() if not np.isnan(v)):.6f}")
        else:
            raw_weight_by_permno = None
            print(f"  NO STOCKS SELECTED!")

        out, state = simulator.step_with_selected(
            snap, [], state,
            collect_detail=False,
            raw_weight_by_permno=raw_weight_by_permno,
        )
        print(f"  RESULT: port_ret={out.port_ret:.6f} bench_ret={out.bench_ret:.6f} active={out.active_ret:.6f}")
        print(f"  turnover={out.turnover:.6f} cash={out.cash_weight:.6f} stocks_held={len(out.weights)}")
        print(f"  reward={out.reward_components.reward:.6f} invest_bonus={out.reward_components.invest_bonus:.6f}")

if __name__ == "__main__":
    main()
