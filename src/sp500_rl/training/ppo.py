from __future__ import annotations

import json
import importlib.util
import math
import time
from concurrent.futures import ThreadPoolExecutor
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

from ..config import RunConfig
from ..constants import PRD
from ..features import FeatureSnapshot
from ..model import AlphaPortfolioPolicy, PortfolioActorCritic, resolve_device
from ..model_transformer import TransformerActorCritic
from ..reward import differential_sharpe_reward, DifferentialSharpeState
from ..simulator import EpisodeState, Simulator
from ..utils.seeding import seed_everything
from .actions import deterministic_topk, entropy_of_scores, log_prob_of_selected, sample_topk_plackett
from .pretrain import pretrain_encoder


class RunningMeanStd:
    """Exponential moving average reward normalizer."""

    def __init__(self, beta: float = 0.99):
        self.mean = 0.0
        self.var = 1.0
        self.beta = beta
        self._count = 0

    def update(self, x: torch.Tensor) -> None:
        batch_mean = float(x.mean())
        # Use ddof=0 to handle single-element tensors (ddof=1 returns NaN for n=1)
        batch_var = float(x.var(correction=0)) if x.numel() > 0 else 0.0
        if not math.isfinite(batch_var) or batch_var < 0:
            batch_var = 0.0
        if self._count == 0:
            self.mean = batch_mean
            self.var = batch_var if batch_var > 0 else 1.0
        else:
            self.mean = self.beta * self.mean + (1.0 - self.beta) * batch_mean
            self.var = self.beta * self.var + (1.0 - self.beta) * batch_var
        self._count += 1

    def normalize(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self.mean) / (max(math.sqrt(self.var), 1e-4) + 1e-8)


@dataclass
class TrainResult:
    model: PortfolioActorCritic | AlphaPortfolioPolicy | nn.Module
    best_state_dict: dict[str, Any]
    history: list[dict[str, Any]]
    validation_history: list[dict[str, Any]]
    best_val_ir: float
    updates_run: int
    best_checkpoint_path: str | None
    stop_reason: str
    bench_metrics: dict[str, Any]


@dataclass(frozen=True)
class StaticTensorCache:
    x: torch.Tensor
    context: torch.Tensor
    mask: torch.Tensor
    seq_x: torch.Tensor
    sector_ids: torch.Tensor
    aux_target: torch.Tensor
    aux_target_3m: torch.Tensor
    aux_target_vol: torch.Tensor
    alpha_scores: torch.Tensor | None = None  # (num_snaps, N, alpha_dim) if alpha mode


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _write_progress(progress_path: Path | None, payload: dict[str, Any]) -> None:
    if progress_path is None:
        return
    progress_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = progress_path.with_suffix(progress_path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    for _attempt in range(5):
        try:
            tmp.replace(progress_path)
            return
        except PermissionError:
            import time
            time.sleep(0.1)
    # Last resort: write directly without atomic rename
    try:
        progress_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    except PermissionError:
        pass  # Non-fatal — progress file is informational only


def _wait_if_paused(
    control_dir: Path | None,
    progress_path: Path | None,
    payload: dict[str, Any],
) -> None:
    if control_dir is None:
        return
    pause_flag = control_dir / "pause.flag"
    if not pause_flag.exists():
        return

    if payload.get("state") != "paused":
        payload.update(
            {
                "state": "paused",
                "pause_requested": True,
                "paused_at_utc": _utc_now_iso(),
                "last_update_utc": _utc_now_iso(),
            }
        )
        _write_progress(progress_path, payload)

    while pause_flag.exists():
        time.sleep(2.0)

    payload.update(
        {
            "state": "running",
            "pause_requested": False,
            "resumed_at_utc": _utc_now_iso(),
            "last_update_utc": _utc_now_iso(),
        }
    )
    _write_progress(progress_path, payload)


def _autocast_context(device: torch.device, enabled: bool):
    if enabled and device.type == "cuda":
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    return nullcontext()


def _can_enable_torch_compile(device: torch.device, config: RunConfig) -> bool:
    if not config.enable_compile:
        return False
    if device.type != "cuda" or not hasattr(torch, "compile"):
        return False
    return importlib.util.find_spec("triton") is not None


def _configure_torch_runtime(device: torch.device, config: RunConfig) -> dict[str, Any]:
    settings: dict[str, Any] = {
        "tf32_enabled": False,
        "cudnn_benchmark": False,
        "flash_sdp_enabled": False,
        "mem_efficient_sdp_enabled": False,
        "math_sdp_enabled": False,
        "compile_mode": config.compile_mode,
        "cudagraph_skip_dynamic_graphs": False,
    }
    if device.type != "cuda":
        return settings

    try:
        torch.set_float32_matmul_precision("high")
    except Exception:
        pass

    if hasattr(torch.backends, "cuda") and hasattr(torch.backends.cuda, "matmul"):
        torch.backends.cuda.matmul.allow_tf32 = True
        settings["tf32_enabled"] = True
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
        settings["cudnn_benchmark"] = True
    if hasattr(torch.backends, "cuda") and hasattr(torch.backends.cuda, "enable_flash_sdp"):
        torch.backends.cuda.enable_flash_sdp(True)
        settings["flash_sdp_enabled"] = True
    if hasattr(torch.backends, "cuda") and hasattr(torch.backends.cuda, "enable_mem_efficient_sdp"):
        torch.backends.cuda.enable_mem_efficient_sdp(True)
        settings["mem_efficient_sdp_enabled"] = True
    if hasattr(torch.backends, "cuda") and hasattr(torch.backends.cuda, "enable_math_sdp"):
        torch.backends.cuda.enable_math_sdp(True)
        settings["math_sdp_enabled"] = True

    if config.enable_compile:
        try:
            import torch._dynamo as dynamo

            dynamo.config.capture_scalar_outputs = True
        except Exception:
            pass
        try:
            import torch._inductor.config as inductor_config

            if hasattr(inductor_config, "triton") and hasattr(inductor_config.triton, "cudagraph_skip_dynamic_graphs"):
                inductor_config.triton.cudagraph_skip_dynamic_graphs = True
                settings["cudagraph_skip_dynamic_graphs"] = True
        except Exception:
            pass
    return settings


def _cpu_state_dict(module: nn.Module) -> dict[str, Any]:
    return {k: v.detach().cpu().clone() for k, v in module.state_dict().items()}


def _optimizer_to_device(optimizer: torch.optim.Optimizer, device: torch.device) -> None:
    for state in optimizer.state.values():
        for key, value in list(state.items()):
            if torch.is_tensor(value):
                state[key] = value.to(device)


def _save_recovery_checkpoint(
    recovery_path: Path | None,
    *,
    base_model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    env_positions: list[int],
    env_states: list[EpisodeState],
    best_val_ir: float,
    no_improve: int,
    last_eval_update: int,
    last_val_ir: float | None,
    last_val_active_cagr: float | None,
    last_val_maxdd: float | None,
    best_state_dict: dict[str, Any],
    history: list[dict[str, Any]],
    validation_history: list[dict[str, Any]],
    elapsed_before_resume_sec: float,
    train_started: float,
    rng: np.random.Generator,
    progress_payload: dict[str, Any],
    device: torch.device,
) -> None:
    if recovery_path is None:
        return
    payload = {
        'update': int(len(history)),
        'model_state_dict': _cpu_state_dict(base_model),
        'optimizer_state_dict': optimizer.state_dict(),
        'scaler_state_dict': scaler.state_dict(),
        'env_positions': list(env_positions),
        'env_states': env_states,
        'best_val_ir': float(best_val_ir),
        'no_improve': int(no_improve),
        'last_eval_update': int(last_eval_update),
        'last_val_ir': last_val_ir,
        'last_val_active_cagr': last_val_active_cagr,
        'last_val_maxdd': last_val_maxdd,
        'best_state_dict': best_state_dict,
        'history': history,
        'validation_history': validation_history,
        'elapsed_before_resume_sec': float(elapsed_before_resume_sec + (time.perf_counter() - train_started)),
        'numpy_rng_state': rng.bit_generator.state,
        'torch_rng_state': torch.get_rng_state(),
        'cuda_rng_state_all': torch.cuda.get_rng_state_all() if device.type == 'cuda' else None,
        'started_at_utc': progress_payload.get('started_at_utc'),
    }
    recovery_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = recovery_path.with_suffix(recovery_path.suffix + '.tmp')
    torch.save(payload, tmp_path)
    tmp_path.replace(recovery_path)


def _load_recovery_checkpoint(
    recovery_path: Path | None,
    *,
    base_model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    rng: np.random.Generator,
    progress_payload: dict[str, Any],
    device: torch.device,
) -> dict[str, Any] | None:
    if recovery_path is None or not recovery_path.exists():
        return None
    payload = torch.load(recovery_path, map_location='cpu', weights_only=False)
    try:
        base_model.load_state_dict(payload['model_state_dict'])
    except RuntimeError as exc:
        print(f"WARNING: Checkpoint incompatible ({exc}), starting fresh training")
        return None
    optimizer.load_state_dict(payload['optimizer_state_dict'])
    _optimizer_to_device(optimizer, device)
    scaler_state = payload.get('scaler_state_dict')
    if scaler_state:
        scaler.load_state_dict(scaler_state)
        if scaler.get_scale() == 0.0:
            scaler.update(new_scale=torch.tensor(65536.0))
    rng.bit_generator.state = payload['numpy_rng_state']
    torch.set_rng_state(payload['torch_rng_state'])
    if device.type == 'cuda' and payload.get('cuda_rng_state_all') is not None:
        torch.cuda.set_rng_state_all(payload['cuda_rng_state_all'])
    progress_payload['started_at_utc'] = payload.get('started_at_utc', progress_payload.get('started_at_utc'))
    progress_payload['resumed_at_utc'] = _utc_now_iso()
    progress_payload['resumed_from_update'] = int(payload.get('update', 0))
    progress_payload['state'] = 'running'
    return payload


def _build_static_tensor_cache(
    snapshots: list[FeatureSnapshot],
    device: torch.device,
    alpha_scores: np.ndarray | None = None,
) -> StaticTensorCache:
    x = np.stack([s.x for s in snapshots], axis=0)
    c = np.stack([s.context for s in snapshots], axis=0)
    m = np.stack([s.mask for s in snapshots], axis=0)
    seq_x = np.stack([s.seq_x for s in snapshots], axis=0)
    sector_ids = np.stack([s.sector_ids for s in snapshots], axis=0)
    aux_target = np.stack([s.aux_target for s in snapshots], axis=0)
    # Priority 5: multi-target aux tensors (may be NaN-filled for old snapshots)
    if hasattr(snapshots[0], "aux_target_3m"):
        aux_target_3m = np.stack([s.aux_target_3m for s in snapshots], axis=0)
        aux_target_vol = np.stack([s.aux_target_vol for s in snapshots], axis=0)
    else:
        aux_target_3m = np.full_like(aux_target, np.nan)
        aux_target_vol = np.full_like(aux_target, np.nan)
    alpha_t = None
    if alpha_scores is not None:
        alpha_t = torch.as_tensor(alpha_scores, dtype=torch.float32, device=device)
    return StaticTensorCache(
        x=torch.as_tensor(x, dtype=torch.float32, device=device),
        context=torch.as_tensor(c, dtype=torch.float32, device=device),
        mask=torch.as_tensor(m, dtype=torch.bool, device=device),
        seq_x=torch.as_tensor(seq_x, dtype=torch.float32, device=device),
        sector_ids=torch.as_tensor(sector_ids, dtype=torch.long, device=device),
        aux_target=torch.as_tensor(aux_target, dtype=torch.float32, device=device),
        aux_target_3m=torch.as_tensor(aux_target_3m, dtype=torch.float32, device=device),
        aux_target_vol=torch.as_tensor(aux_target_vol, dtype=torch.float32, device=device),
        alpha_scores=alpha_t,
    )


def _gather_tensor_batch(
    cache: StaticTensorCache,
    simulator: Simulator,
    snapshots: list[FeatureSnapshot],
    indices: list[int],
    state_batch: list[EpisodeState],
    device: torch.device,
    use_alpha: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    idx = torch.as_tensor(indices, dtype=torch.long, device=device)
    w_state = np.empty((len(indices), cache.x.size(1), 4), dtype=np.float32)
    for row_idx, snap_pos in enumerate(indices):
        w_state[row_idx] = simulator.position_state_features(snapshots[snap_pos], state_batch[row_idx])
    # When alpha mode is active, substitute alpha scores for raw features
    x_tensor = cache.alpha_scores.index_select(0, idx) if (use_alpha and cache.alpha_scores is not None) else cache.x.index_select(0, idx)
    return (
        x_tensor,
        torch.as_tensor(w_state, dtype=torch.float32, device=device),
        cache.context.index_select(0, idx),
        cache.mask.index_select(0, idx),
        cache.seq_x.index_select(0, idx),
        cache.sector_ids.index_select(0, idx),
        cache.aux_target.index_select(0, idx),
        cache.aux_target_3m.index_select(0, idx),
        cache.aux_target_vol.index_select(0, idx),
    )


def _validation_snapshot_view(
    snapshots: list[FeatureSnapshot],
    config: RunConfig,
    update: int,
) -> tuple[list[FeatureSnapshot], str]:
    if config.validation_mode != "fast" or config.validation_stride <= 1:
        return snapshots, "full"
    if update % config.full_validation_every_updates == 0 or update == config.total_updates:
        return snapshots, "full"
    return snapshots[:: config.validation_stride], "fast"


def evaluate_validation_metrics(
    model: PortfolioActorCritic | AlphaPortfolioPolicy,
    simulator: Simulator,
    snapshots: list[FeatureSnapshot],
    device: torch.device,
    k_select: int,
    static_cache: StaticTensorCache | None = None,
    num_envs: int = 64,
    score_temperature: float = 1.0,
    use_alpha: bool = False,
    return_raw: bool = False,
) -> tuple[float | None, float | None, float | None] | tuple[float | None, float | None, float | None, dict[str, list[float]]]:
    """Run the validation loop and return aggregate metrics.

    Args:
        return_raw: When True, a 4th element ``{"active_rets", "port_rets",
            "bench_rets"}`` is appended to the return tuple, containing the
            per-step return lists in snapshot order.  Used by regime-aware
            model selection in SAC without any backward-compat breakage.
    """
    if not snapshots:
        import logging
        logging.getLogger(__name__).warning("evaluate_validation_metrics called with empty snapshots — skipping")
        if return_raw:
            return None, None, None, {"active_rets": [], "port_rets": [], "bench_rets": []}
        return None, None, None
    model.eval()
    amp_enabled = device.type == "cuda"
    cache = static_cache if static_cache is not None else _build_static_tensor_cache(snapshots, device)
    # Access the unwrapped model for the sequence encoder (works through torch.compile)
    base_model = getattr(model, '_orig_mod', model)
    state = simulator.initial_state()
    active_returns: list[float] = []
    port_returns: list[float] = []
    bench_returns: list[float] = []
    eq = 1.0
    peak = 1.0
    max_dd = 0.0
    with torch.no_grad():
        for snap_idx, snap in enumerate(snapshots):
            x, w_state, c, mask, seq_x, sector_ids, _aux, _aux3m, _aux_vol = _gather_tensor_batch(
                cache, simulator, snapshots, [snap_idx], [state], device, use_alpha=use_alpha
            )
            # Pad B=1 → B=num_envs so compiled model sees a consistent batch
            # size matching the rollout path (avoids CUDAGraph recompilation).
            pad_n = num_envs - 1
            if pad_n > 0:
                x = x.expand(num_envs, -1, -1)
                w_state = w_state.expand(num_envs, -1, -1)
                c = c.expand(num_envs, -1)
                mask = mask.expand(num_envs, -1)
                seq_x = seq_x.expand(num_envs, -1, -1, -1)
                sector_ids = sector_ids.expand(num_envs, -1)
            # Precompute seq_emb so model always takes the precomputed_seq_emb
            # branch — avoids a second traced graph path in torch.compile.
            with _autocast_context(device, amp_enabled):
                if base_model.sequence_model_type != "none":
                    seq_emb = base_model.sequence_encoder(seq_x).float()
                else:
                    seq_emb = torch.zeros(
                        (num_envs, seq_x.size(1), base_model.sequence_emb_dim),
                        dtype=x.dtype, device=device,
                    )
                scores, _value, _aux_pred, _aux_pred_3m, _aux_pred_vol = model(
                    x, w_state, c, mask,
                    seq_x=None, sector_ids=sector_ids,
                    precomputed_seq_emb=seq_emb,
                )
            # Only use the first element (the real snapshot); rest are padding.
            scores = scores[0:1].float()
            action_idx = deterministic_topk(scores, mask[0:1], k_select)[0].detach().cpu().numpy()

            # Priority 1: Score-weighted position sizing (with temperature)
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
                snap,
                [],
                state,
                collect_detail=False,
                raw_weight_by_permno=raw_weight_by_permno,
            )
            active_returns.append(out.active_ret)
            port_returns.append(out.port_ret)
            bench_returns.append(out.bench_ret)
            eq *= 1.0 + out.port_ret
            peak = max(peak, eq)
            dd = 1.0 - (eq / peak if peak > 0 else 1.0)
            max_dd = max(max_dd, dd)
    if len(active_returns) < 2:
        if return_raw:
            return 0.0, 0.0, float(max_dd), {
                "active_rets": list(active_returns),
                "port_rets": list(port_returns),
                "bench_rets": list(bench_returns),
            }
        return 0.0, 0.0, float(max_dd)
    arr = np.asarray(active_returns, dtype=np.float64)
    std = float(arr.std(ddof=1))
    ir = 0.0 if std == 0 else float(arr.mean() / std * np.sqrt(12.0))
    years = max(1.0 / 12.0, len(port_returns) / 12.0)
    eq_port = float(np.prod(1.0 + np.asarray(port_returns, dtype=np.float64)))
    eq_bench = float(np.prod(1.0 + np.asarray(bench_returns, dtype=np.float64)))
    cagr_port = eq_port ** (1.0 / years) - 1.0
    cagr_bench = eq_bench ** (1.0 / years) - 1.0
    active_cagr = float(cagr_port - cagr_bench)
    if return_raw:
        return ir, active_cagr, float(max_dd), {
            "active_rets": list(active_returns),
            "port_rets": list(port_returns),
            "bench_rets": list(bench_returns),
        }
    return ir, active_cagr, float(max_dd)


def train_ppo(
    *,
    config: RunConfig,
    simulator: Simulator,
    train_snaps: list[FeatureSnapshot],
    val_snaps: list[FeatureSnapshot],
    checkpoint_dir: str | Path | None = None,
    progress_path: str | Path | None = None,
    control_dir: str | Path | None = None,
    train_alpha_scores: np.ndarray | None = None,  # (num_train_snaps, N, alpha_dim)
    val_alpha_scores: np.ndarray | None = None,     # (num_val_snaps, N, alpha_dim)
) -> TrainResult:
    if not train_snaps:
        raise ValueError("No training snapshots available.")

    seed_everything(config.seed)
    device = resolve_device(config.device)
    runtime_settings = _configure_torch_runtime(device, config)

    use_alpha_policy = config.alpha_policy_enabled and train_alpha_scores is not None
    # Derive context_dim from actual FeatureStore data to avoid mismatch when
    # config says use_macro_features=True but macro data file is absent.
    context_dim = int(train_snaps[0].context.shape[0])

    if use_alpha_policy:
        alpha_dim = train_alpha_scores.shape[2] if train_alpha_scores.ndim == 3 else 2
        base_model: PortfolioActorCritic | AlphaPortfolioPolicy = AlphaPortfolioPolicy(
            n_assets=config.n_eligible,
            alpha_dim=alpha_dim,
            position_feat_dim=4,
            context_dim=context_dim,
            score_temperature=config.score_temperature,
        ).to(device)
    elif getattr(config, "model_type", "mlp") == "transformer":
        feat_dim = int(train_snaps[0].x.shape[1])
        base_model = TransformerActorCritic(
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
        ).to(device)
    else:
        feat_dim = int(train_snaps[0].x.shape[1])
        base_model = PortfolioActorCritic(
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

    model: nn.Module = base_model
    compile_enabled = False
    if _can_enable_torch_compile(device, config):
        try:
            model = torch.compile(base_model, mode=config.compile_mode)
            compile_enabled = True
        except Exception as exc:
            model = base_model
            config.fallbacks["compile_disabled"] = type(exc).__name__

    optimizer_fused = False
    if device.type == "cuda":
        try:
            optimizer = Adam(base_model.parameters(), lr=config.lr, weight_decay=config.weight_decay, fused=True)
            optimizer_fused = True
        except TypeError:
            optimizer = Adam(base_model.parameters(), lr=config.lr, weight_decay=config.weight_decay)
    else:
        optimizer = Adam(base_model.parameters(), lr=config.lr, weight_decay=config.weight_decay)

    amp_enabled = bool(config.enable_amp and device.type == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)

    best_checkpoint_path: str | None = None
    checkpoint_root: Path | None = None
    recovery_checkpoint_path: Path | None = None
    if checkpoint_dir is not None:
        checkpoint_root = Path(checkpoint_dir)
        checkpoint_root.mkdir(parents=True, exist_ok=True)
        best_checkpoint_path = str(checkpoint_root / "checkpoint_best.pt")
        recovery_checkpoint_path = checkpoint_root / "checkpoint_recovery.pt"
    progress_file = Path(progress_path) if progress_path is not None else None
    control_root = Path(control_dir) if control_dir is not None else None

    num_envs = max(1, config.num_envs)
    if num_envs > len(train_snaps):
        num_envs = min(len(train_snaps), num_envs)
        config.fallbacks["num_envs_adjusted"] = num_envs

    rng = np.random.default_rng(config.seed)
    env_positions = rng.integers(0, len(train_snaps), size=num_envs, endpoint=False).tolist()
    env_states = [simulator.initial_state() for _ in range(num_envs)]
    dense_reward_states: list[DifferentialSharpeState] = [DifferentialSharpeState() for _ in range(num_envs)]

    best_val_ir = float("-inf")
    no_improve = 0
    stop_reason = "max_updates"
    last_eval_update = 0
    last_val_ir: float | None = None
    last_val_active_cagr: float | None = None
    last_val_maxdd: float | None = None
    best_state_dict = _cpu_state_dict(base_model)
    history: list[dict[str, Any]] = []
    validation_history: list[dict[str, Any]] = []

    progress_payload: dict[str, Any] = {
        "run_id": config.run_id,
        "fold_id": config.fold_id,
        "seed": int(config.seed),
        "state": "running",
        "started_at_utc": _utc_now_iso(),
        "last_update_utc": _utc_now_iso(),
        "update": 0,
        "updates_run": 0,
        "total_updates": int(config.total_updates),
        "progress_pct": 0.0,
        "best_val_ir": None,
        "last_val_ir": None,
        "last_val_active_cagr": None,
        "last_val_maxdd": None,
        "last_eval_update": 0,
        "no_improve_count": 0,
        "eval_every_updates": int(config.eval_every_updates),
        "early_stop_patience_evals": int(config.early_stop_patience_evals),
        "device": str(device),
        "stop_reason": "",
        "pause_requested": False,
        "amp_enabled": amp_enabled,
        "compile_enabled": compile_enabled,
        "optimizer_fused": optimizer_fused,
        "runtime_settings": runtime_settings,
        "recovery_checkpoint_path": str(recovery_checkpoint_path) if recovery_checkpoint_path is not None else None,
        "phase": "startup",
        "phase_step": 0,
        "phase_total": 0,
        "progress_within_update_pct": 0.0,
    }

    if device.type == "cuda" and config.benchmark_record_gpu_memory:
        torch.cuda.reset_peak_memory_stats(device)

    bench_metrics: dict[str, Any] = {
        "wall_time_sec": 0.0,
        "samples_per_sec": 0.0,
        "rollout_time_sec": 0.0,
        "bootstrap_time_sec": 0.0,
        "optimizer_time_sec": 0.0,
        "validation_time_sec": 0.0,
        "compile_enabled": compile_enabled,
        "amp_enabled": amp_enabled,
        "optimizer_fused": optimizer_fused,
        "peak_gpu_mem_mb": 0.0,
        "validation_mode": config.validation_mode,
        "validation_stride": int(config.validation_stride),
        "runtime_settings": runtime_settings,
    }

    train_cache = _build_static_tensor_cache(train_snaps, device, alpha_scores=train_alpha_scores)
    val_cache_full = _build_static_tensor_cache(val_snaps, device, alpha_scores=val_alpha_scores) if val_snaps else None
    val_cache_fast = (
        _build_static_tensor_cache(
            val_snaps[:: config.validation_stride],
            device,
            alpha_scores=val_alpha_scores[:: config.validation_stride] if val_alpha_scores is not None else None,
        )
        if val_snaps and config.validation_mode == "fast" and config.validation_stride > 1
        else val_cache_full
    )

    # Phase 1: Encoder pre-training (before compile, before RL loop)
    if config.pretrain_epochs > 0:
        pretrain_encoder(base_model, train_cache, train_snaps, device, config)

    # Phase 3: Reward normalization
    reward_normalizer = RunningMeanStd(beta=config.reward_norm_beta) if config.reward_normalization else None

    elapsed_before_resume_sec = 0.0
    resumed_payload = None
    if config.auto_resume:
        resumed_payload = _load_recovery_checkpoint(
            recovery_checkpoint_path,
            base_model=base_model,
            optimizer=optimizer,
            scaler=scaler,
            rng=rng,
            progress_payload=progress_payload,
            device=device,
        )
    if resumed_payload is not None:
        env_positions = list(resumed_payload["env_positions"])
        env_states = resumed_payload["env_states"]
        best_val_ir = float(resumed_payload["best_val_ir"])
        no_improve = int(resumed_payload["no_improve"])
        last_eval_update = int(resumed_payload["last_eval_update"])
        last_val_ir = resumed_payload.get("last_val_ir")
        last_val_active_cagr = resumed_payload.get("last_val_active_cagr")
        last_val_maxdd = resumed_payload.get("last_val_maxdd")
        best_state_dict = resumed_payload["best_state_dict"]
        history = resumed_payload["history"]
        validation_history = resumed_payload["validation_history"]
        elapsed_before_resume_sec = float(resumed_payload.get("elapsed_before_resume_sec", 0.0))
        progress_payload.update(
            {
                "update": int(len(history)),
                "updates_run": int(len(history)),
                "progress_pct": float(100.0 * len(history) / max(1, config.total_updates)),
                "best_val_ir": None if best_val_ir == float("-inf") else float(best_val_ir),
                "last_val_ir": last_val_ir,
                "last_val_active_cagr": last_val_active_cagr,
                "last_val_maxdd": last_val_maxdd,
                "last_eval_update": int(last_eval_update),
                "no_improve_count": int(no_improve),
            }
        )
    _write_progress(progress_file, progress_payload)

    train_started = time.perf_counter()
    rollout_progress_every = max(1, config.rollout_steps // 6)
    epoch_progress_every = max(1, config.num_epochs // 5)
    start_update = len(history) + 1
    SEQ_BATCH = 64

    _sim_pool = ThreadPoolExecutor(max_workers=min(num_envs, 8))
    for update in range(start_update, config.total_updates + 1):
        update_started = time.perf_counter()

        # --- LR cosine decay + linear entropy schedule ---
        progress = (update - 1) / max(1, config.total_updates - 1)  # 0 → 1
        lr_now = config.lr_final + 0.5 * (config.lr - config.lr_final) * (1 + math.cos(math.pi * progress))
        for pg in optimizer.param_groups:
            pg['lr'] = lr_now
        entropy_coef_now = config.entropy_coef_start - (config.entropy_coef_start - config.entropy_coef_final) * progress
        # -------------------------------------------------

        _wait_if_paused(control_root, progress_file, progress_payload)
        model.train()
        early_stop = False

        rollout_steps = config.rollout_steps
        roll_x: torch.Tensor | None = None
        roll_w_state: torch.Tensor | None = None
        roll_c: torch.Tensor | None = None
        roll_mask: torch.Tensor | None = None
        roll_seq_x: torch.Tensor | None = None
        roll_sector_ids: torch.Tensor | None = None
        roll_aux_target: torch.Tensor | None = None
        roll_aux_target_3m: torch.Tensor | None = None
        roll_aux_target_vol: torch.Tensor | None = None
        roll_actions = torch.empty((rollout_steps, num_envs, config.k_select), dtype=torch.long, device=device)
        roll_old_logp = torch.empty((rollout_steps, num_envs), dtype=torch.float32, device=device)
        roll_values = torch.empty((rollout_steps, num_envs), dtype=torch.float32, device=device)
        roll_rewards = torch.empty((rollout_steps, num_envs), dtype=torch.float32, device=device)
        roll_dones = torch.zeros((rollout_steps, num_envs), dtype=torch.float32, device=device)

        progress_payload.update(
            {
                "phase": "rollout",
                "phase_step": 0,
                "phase_total": int(rollout_steps),
                "progress_within_update_pct": 0.0,
            }
        )
        rollout_started = time.perf_counter()

        # Precompute sequence embeddings for all train snapshots once per update.
        seq_emb_cache = None
        if config.sequence_model_type != "none":
            base_model.eval()
            _chunks: list[torch.Tensor] = []
            with torch.no_grad():
                for _s in range(0, len(train_snaps), SEQ_BATCH):
                    _batch_seq = train_cache.seq_x[_s : _s + SEQ_BATCH]
                    with _autocast_context(device, amp_enabled):
                        _chunks.append(base_model.sequence_encoder(_batch_seq).float())
            seq_emb_cache = torch.cat(_chunks, dim=0)  # (num_snaps, 450, seq_emb_dim)
            base_model.train()

        for step in range(rollout_steps):
            _wait_if_paused(control_root, progress_file, progress_payload)
            batch_snaps = [train_snaps[pos] for pos in env_positions]
            x, w_state, c, mask, seq_x, sector_ids, aux_target, aux_target_3m, aux_target_vol = _gather_tensor_batch(
                train_cache, simulator, train_snaps, env_positions, env_states, device, use_alpha=use_alpha_policy
            )

            with torch.no_grad():
                with _autocast_context(device, amp_enabled):
                    if seq_emb_cache is not None:
                        _idx_t = torch.as_tensor(env_positions, dtype=torch.long, device=device)
                        _step_seq_emb = seq_emb_cache.index_select(0, _idx_t)
                        scores, values, _aux_pred, _aux_pred_3m, _aux_pred_vol = model(
                            x, w_state, c, mask,
                            seq_x=None, sector_ids=sector_ids,
                            precomputed_seq_emb=_step_seq_emb,
                        )
                    else:
                        scores, values, _aux_pred, _aux_pred_3m, _aux_pred_vol = model(x, w_state, c, mask, seq_x=seq_x, sector_ids=sector_ids)
                scores = scores.float()
                values = values.float()
                try:
                    actions, old_logp = sample_topk_plackett(scores, mask, config.k_select)
                except Exception as exc:
                    config.fallbacks["sampling_runtime_fallback"] = type(exc).__name__
                    actions = deterministic_topk(scores, mask, config.k_select)
                    old_logp = log_prob_of_selected(scores, mask, actions)
                old_logp = old_logp.float()

            rewards_step = torch.empty((num_envs,), dtype=torch.float32, device=device)
            actions_np = actions.detach().cpu().numpy()
            # Priority 1: precompute score-weighted raw weights per env
            score_arr = scores.detach().cpu().numpy()  # (num_envs, N)

            def _run_sim(env_idx: int):
                sel = actions_np[env_idx]
                sel_valid = sel[sel >= 0]
                raw_weight_by_permno: dict[int, float] | None = None
                if len(sel_valid) > 0:
                    sel_scores = score_arr[env_idx, sel_valid]
                    _temp = config.score_temperature
                    sel_weights = np.exp((sel_scores - sel_scores.max()) / _temp)
                    sel_weights /= sel_weights.sum()
                    raw_weight_by_permno = {
                        int(batch_snaps[env_idx].permnos[i]): float(w)
                        for i, w in zip(sel_valid, sel_weights)
                        if batch_snaps[env_idx].permnos[i] >= 0
                    }
                _sim_out, _new_state = simulator.step_with_selected(
                    snapshot=batch_snaps[env_idx],
                    selected_permnos=[],
                    state=env_states[env_idx],
                    collect_detail=False,
                    raw_weight_by_permno=raw_weight_by_permno,
                )
                return env_idx, _sim_out, _new_state

            for _fut in [_sim_pool.submit(_run_sim, i) for i in range(num_envs)]:
                _env_idx, _sim_out, _new_state = _fut.result()
                env_states[_env_idx] = _new_state
                _base_reward = _sim_out.reward_components.reward
                # Dense reward: blend differential Sharpe signal with base reward
                if config.dense_reward_enabled:
                    _active_ret = _sim_out.reward_components.active_return
                    _dsr, _new_dsr_state = differential_sharpe_reward(
                        dense_reward_states[_env_idx], _active_ret,
                    )
                    dense_reward_states[_env_idx] = _new_dsr_state
                    _base_reward = (1.0 - config.dense_reward_weight) * _base_reward + config.dense_reward_weight * _dsr
                rewards_step[_env_idx] = _base_reward
                new_pos = (env_positions[_env_idx] + 1) % len(train_snaps)
                if new_pos < env_positions[_env_idx]:
                    roll_dones[step, _env_idx] = 1.0
                    dense_reward_states[_env_idx] = DifferentialSharpeState()
                env_positions[_env_idx] = new_pos

            if roll_x is None:
                roll_x = torch.empty((rollout_steps, *x.shape), dtype=x.dtype, device=device)
                roll_w_state = torch.empty((rollout_steps, *w_state.shape), dtype=w_state.dtype, device=device)
                roll_c = torch.empty((rollout_steps, *c.shape), dtype=c.dtype, device=device)
                roll_mask = torch.empty((rollout_steps, *mask.shape), dtype=mask.dtype, device=device)
                roll_seq_x = torch.empty((rollout_steps, *seq_x.shape), dtype=seq_x.dtype, device=device)
                roll_sector_ids = torch.empty((rollout_steps, *sector_ids.shape), dtype=sector_ids.dtype, device=device)
                roll_aux_target = torch.empty((rollout_steps, *aux_target.shape), dtype=aux_target.dtype, device=device)
                roll_aux_target_3m = torch.empty((rollout_steps, *aux_target_3m.shape), dtype=aux_target_3m.dtype, device=device)
                roll_aux_target_vol = torch.empty((rollout_steps, *aux_target_vol.shape), dtype=aux_target_vol.dtype, device=device)

            roll_x[step].copy_(x)
            roll_w_state[step].copy_(w_state)
            roll_c[step].copy_(c)
            roll_mask[step].copy_(mask)
            roll_seq_x[step].copy_(seq_x)
            roll_sector_ids[step].copy_(sector_ids)
            roll_aux_target[step].copy_(aux_target)
            roll_aux_target_3m[step].copy_(aux_target_3m)
            roll_aux_target_vol[step].copy_(aux_target_vol)
            roll_actions[step].copy_(actions)
            roll_old_logp[step].copy_(old_logp)
            roll_values[step].copy_(values)
            roll_rewards[step].copy_(rewards_step)

            if (step + 1) % rollout_progress_every == 0 or (step + 1) == rollout_steps:
                progress_payload.update(
                    {
                        "phase": "rollout",
                        "phase_step": int(step + 1),
                        "phase_total": int(rollout_steps),
                        "progress_within_update_pct": float(100.0 * (step + 1) / max(1, rollout_steps)),
                    }
                )
                _write_progress(progress_file, progress_payload)
        bench_metrics["rollout_time_sec"] += time.perf_counter() - rollout_started

        if (
            roll_x is None
            or roll_w_state is None
            or roll_c is None
            or roll_mask is None
            or roll_seq_x is None
            or roll_sector_ids is None
            or roll_aux_target is None
            or roll_aux_target_3m is None
            or roll_aux_target_vol is None
        ):
            raise RuntimeError("rollout_steps must be >= 1")

        progress_payload.update({"phase": "bootstrap", "phase_step": 0, "phase_total": 1})
        _write_progress(progress_file, progress_payload)
        bootstrap_started = time.perf_counter()
        x_n, w_n, c_n, m_n, seq_n, sector_n, _aux_n, _aux3m_n, _auxv_n = _gather_tensor_batch(
            train_cache, simulator, train_snaps, env_positions, env_states, device, use_alpha=use_alpha_policy
        )
        with torch.no_grad():
            with _autocast_context(device, amp_enabled):
                if seq_emb_cache is not None:
                    _idx_boot = torch.as_tensor(env_positions, dtype=torch.long, device=device)
                    _boot_seq_emb = seq_emb_cache.index_select(0, _idx_boot)
                    _scores_n, next_values, _aux_pred_n, _aux_pred_3m_n, _aux_pred_vol_n = model(
                        x_n, w_n, c_n, m_n,
                        seq_x=None, sector_ids=sector_n,
                        precomputed_seq_emb=_boot_seq_emb,
                    )
                else:
                    _scores_n, next_values, _aux_pred_n, _aux_pred_3m_n, _aux_pred_vol_n = model(x_n, w_n, c_n, m_n, seq_x=seq_n, sector_ids=sector_n)
            next_values = next_values.float()
        bench_metrics["bootstrap_time_sec"] += time.perf_counter() - bootstrap_started

        values_t = roll_values
        rewards_t = roll_rewards
        old_logp_t = roll_old_logp
        actions_t = roll_actions
        x_t = roll_x
        w_t = roll_w_state
        c_t = roll_c
        m_t = roll_mask
        seq_t = roll_seq_x
        sector_t = roll_sector_ids
        aux_t = roll_aux_target
        aux_t_3m = roll_aux_target_3m
        aux_t_vol = roll_aux_target_vol

        # Reward normalization: stabilize advantage estimates for noisy monthly returns
        if reward_normalizer is not None:
            reward_normalizer.update(rewards_t)
            norm_rewards_t = reward_normalizer.normalize(rewards_t)
        else:
            norm_rewards_t = rewards_t
        done_t = roll_dones

        advantages = torch.zeros_like(norm_rewards_t)
        gae = torch.zeros((num_envs,), dtype=torch.float32, device=device)
        for t in reversed(range(config.rollout_steps)):
            v_next = next_values if t == config.rollout_steps - 1 else values_t[t + 1]
            not_done = 1.0 - done_t[t]
            delta = norm_rewards_t[t] + config.gamma * not_done * v_next - values_t[t]
            gae = delta + config.gamma * config.gae_lambda * not_done * gae
            advantages[t] = gae
        returns_t = advantages + values_t

        flat_n = config.rollout_steps * num_envs
        flat_x = x_t.view(flat_n, x_t.size(2), x_t.size(3))
        flat_w = w_t.view(flat_n, w_t.size(2), w_t.size(3))
        flat_c = c_t.view(flat_n, c_t.size(2))
        flat_m = m_t.view(flat_n, m_t.size(2))
        flat_seq = seq_t.view(flat_n, seq_t.size(2), seq_t.size(3), seq_t.size(4))
        flat_sector = sector_t.view(flat_n, sector_t.size(2))
        flat_aux = aux_t.view(flat_n, aux_t.size(2))
        flat_aux_3m = aux_t_3m.view(flat_n, aux_t_3m.size(2))
        flat_aux_vol = aux_t_vol.view(flat_n, aux_t_vol.size(2))
        flat_actions = actions_t.view(flat_n, actions_t.size(2))
        flat_old_logp = old_logp_t.view(flat_n)
        flat_adv = advantages.view(flat_n)
        flat_returns = returns_t.view(flat_n)
        flat_values = values_t.view(flat_n)

        flat_adv = (flat_adv - flat_adv.mean()) / (flat_adv.std(unbiased=False) + 1e-8)

        minibatch = config.minibatch_size
        if minibatch > flat_n:
            minibatch = max(32, flat_n)
            config.fallbacks["minibatch_adjusted"] = int(minibatch)
        # Round down to nearest divisor of flat_n so all minibatches are
        # equal-sized — eliminates tail remainder that breaks CUDAGraph replay.
        if flat_n % minibatch != 0:
            for _candidate in range(minibatch, 0, -1):
                if flat_n % _candidate == 0:
                    minibatch = _candidate
                    break
            config.fallbacks["minibatch_divisor_adjusted"] = int(minibatch)

        epoch_policy_loss = torch.zeros((), dtype=torch.float32, device=device)
        epoch_value_loss = torch.zeros((), dtype=torch.float32, device=device)
        epoch_entropy = torch.zeros((), dtype=torch.float32, device=device)
        epoch_aux_loss = torch.zeros((), dtype=torch.float32, device=device)
        epoch_grad_norm = 0.0
        epoch_actor_grad_norm = 0.0
        epoch_score_std = 0.0

        progress_payload.update(
            {
                "phase": "optimize",
                "phase_step": 0,
                "phase_total": int(config.num_epochs),
                "progress_within_update_pct": 0.0,
            }
        )
        _write_progress(progress_file, progress_payload)
        optimize_started = time.perf_counter()

        for epoch in range(config.num_epochs):
            _wait_if_paused(control_root, progress_file, progress_payload)
            perm = torch.randperm(flat_n, device=device)
            for start in range(0, flat_n, minibatch):
                idx = perm[start : start + minibatch]
                b_x = flat_x[idx]
                b_w = flat_w[idx]
                b_c = flat_c[idx]
                b_m = flat_m[idx]
                b_seq = flat_seq[idx]
                b_sector = flat_sector[idx]
                b_aux_target = flat_aux[idx]
                b_aux_target_3m = flat_aux_3m[idx]
                b_aux_target_vol = flat_aux_vol[idx]
                b_actions = flat_actions[idx]
                b_old_logp = flat_old_logp[idx]
                b_adv = flat_adv[idx]
                b_returns = flat_returns[idx]
                b_old_values = flat_values[idx]

                with _autocast_context(device, amp_enabled):
                    scores_new, values_new, aux_pred_new, aux_pred_3m_new, aux_pred_vol_new = model(
                        b_x, b_w, b_c, b_m,
                        seq_x=b_seq,
                        sector_ids=b_sector,
                    )
                scores_new = scores_new.float()
                values_new = values_new.float()
                aux_pred_new = aux_pred_new.float()
                aux_pred_3m_new = aux_pred_3m_new.float()
                aux_pred_vol_new = aux_pred_vol_new.float()
                logp_new = log_prob_of_selected(scores_new, b_m, b_actions)
                ratio = torch.exp(logp_new - b_old_logp)
                unclipped = ratio * b_adv
                clipped = torch.clamp(ratio, 1.0 - config.clip_range, 1.0 + config.clip_range) * b_adv
                policy_loss = -torch.mean(torch.minimum(unclipped, clipped))

                v_clipped = b_old_values + torch.clamp(values_new - b_old_values, -config.clip_range, config.clip_range)
                value_loss = 0.5 * torch.mean(torch.max((values_new - b_returns) ** 2, (v_clipped - b_returns) ** 2))

                entropy = entropy_of_scores(scores_new, b_m).mean()

                # 1m return aux loss
                aux_valid = b_m & (~torch.isnan(b_aux_target))
                aux_target_filled = torch.nan_to_num(b_aux_target, nan=0.0)
                aux_sq_error = (aux_pred_new - aux_target_filled) ** 2
                aux_weight = aux_valid.to(dtype=aux_sq_error.dtype)
                aux_loss_1m = (aux_sq_error * aux_weight).sum() / aux_weight.sum().clamp(min=1.0)

                # 3m return aux loss (Priority 5)
                aux_valid_3m = b_m & (~torch.isnan(b_aux_target_3m))
                aux_3m_filled = torch.nan_to_num(b_aux_target_3m, nan=0.0)
                aux_sq_3m = (aux_pred_3m_new - aux_3m_filled) ** 2
                aux_weight_3m = aux_valid_3m.to(dtype=aux_sq_3m.dtype)
                aux_loss_3m = (aux_sq_3m * aux_weight_3m).sum() / aux_weight_3m.sum().clamp(min=1.0)

                # Vol prediction aux loss (Priority 5)
                aux_valid_vol = b_m & (~torch.isnan(b_aux_target_vol))
                aux_vol_filled = torch.nan_to_num(b_aux_target_vol, nan=0.0)
                aux_sq_vol = (aux_pred_vol_new - aux_vol_filled) ** 2
                aux_weight_vol = aux_valid_vol.to(dtype=aux_sq_vol.dtype)
                aux_loss_vol = (aux_sq_vol * aux_weight_vol).sum() / aux_weight_vol.sum().clamp(min=1.0)

                aux_loss = (
                    config.aux_loss_alpha * aux_loss_1m
                    + config.aux_loss_alpha_3m * aux_loss_3m
                    + config.aux_loss_alpha_vol * aux_loss_vol
                )

                loss = (
                    policy_loss
                    + config.value_coef * value_loss
                    - entropy_coef_now * entropy
                    + aux_loss
                )

                optimizer.zero_grad(set_to_none=True)
                if amp_enabled:
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    total_norm = nn.utils.clip_grad_norm_(base_model.parameters(), config.max_grad_norm)
                    if torch.isfinite(total_norm):
                        scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    total_norm = nn.utils.clip_grad_norm_(base_model.parameters(), config.max_grad_norm)
                    if torch.isfinite(total_norm):
                        optimizer.step()

                epoch_policy_loss += policy_loss.detach().float()
                epoch_value_loss += value_loss.detach().float()
                epoch_entropy += entropy.detach().float()
                epoch_aux_loss += aux_loss.detach().float()
                if torch.isfinite(total_norm):
                    epoch_grad_norm += float(total_norm)

                # Actor-specific gradient norm (collapse detector)
                if hasattr(base_model, "actor_head") and hasattr(base_model, "actor_score"):
                    _actor_grads = [
                        p.grad.detach().float().norm()
                        for p in list(base_model.actor_head.parameters()) + list(base_model.actor_score.parameters())
                        if p.grad is not None
                    ]
                elif hasattr(base_model, "actor"):
                    _actor_grads = [
                        p.grad.detach().float().norm()
                        for p in base_model.actor.parameters()
                        if p.grad is not None
                    ]
                else:
                    _actor_grads = []
                if _actor_grads:
                    epoch_actor_grad_norm += float(torch.stack(_actor_grads).norm())

                # Score std across assets per sample (collapse → 0)
                with torch.no_grad():
                    _score_std = scores_new.masked_fill(~b_m, float("nan"))
                    epoch_score_std += float(torch.nanmean(torch.std(_score_std, dim=-1)))

            if (epoch + 1) % epoch_progress_every == 0 or (epoch + 1) == config.num_epochs:
                progress_payload.update(
                    {
                        "phase": "optimize",
                        "phase_step": int(epoch + 1),
                        "phase_total": int(config.num_epochs),
                        "progress_within_update_pct": float(100.0 * (epoch + 1) / max(1, config.num_epochs)),
                    }
                )
                _write_progress(progress_file, progress_payload)
        bench_metrics["optimizer_time_sec"] += time.perf_counter() - optimize_started

        n_minibatch_steps = config.num_epochs * max(1, flat_n // minibatch)
        history.append(
            {
                "update": float(update),
                "policy_loss": float(epoch_policy_loss.item() / max(1, n_minibatch_steps)),
                "value_loss": float(epoch_value_loss.item() / max(1, n_minibatch_steps)),
                "entropy": float(epoch_entropy.item() / max(1, n_minibatch_steps)),
                "aux_loss": float(epoch_aux_loss.item() / max(1, n_minibatch_steps)),
                "grad_norm": float(epoch_grad_norm / max(1, n_minibatch_steps)),
                "actor_grad_norm": float(epoch_actor_grad_norm / max(1, n_minibatch_steps)),
                "score_std": float(epoch_score_std / max(1, n_minibatch_steps)),
                "update_time_sec": float(time.perf_counter() - update_started),
            }
        )

        if update % config.eval_every_updates == 0:
            progress_payload.update({"phase": "validate", "phase_step": 0, "phase_total": 1})
            _write_progress(progress_file, progress_payload)
            validation_snaps, validation_mode = _validation_snapshot_view(val_snaps, config, update)
            validation_cache = val_cache_full if validation_mode == "full" else val_cache_fast
            validation_started = time.perf_counter()
            val_ir, val_active_cagr, val_maxdd = evaluate_validation_metrics(
                model=model,
                simulator=simulator,
                snapshots=validation_snaps,
                device=device,
                k_select=config.k_select,
                static_cache=validation_cache,
                num_envs=num_envs,
                score_temperature=config.score_temperature,
                use_alpha=use_alpha_policy,
            )
            bench_metrics["validation_time_sec"] += time.perf_counter() - validation_started
            if val_ir is not None:
                history[-1]["val_ir"] = float(val_ir)
                history[-1]["val_active_cagr"] = float(val_active_cagr)
                history[-1]["val_maxdd"] = float(val_maxdd)
                history[-1]["val_mode"] = validation_mode
                last_eval_update = update
                last_val_ir = float(val_ir)
                last_val_active_cagr = float(val_active_cagr)
                last_val_maxdd = float(val_maxdd)
                validation_record = {
                    "update": float(update),
                    "val_ir": float(val_ir),
                    "val_active_cagr": float(val_active_cagr),
                    "val_maxdd": float(val_maxdd),
                    "val_mode": validation_mode,
                    "snapshots_used": int(len(validation_snaps)),
                    "is_best": 0.0,
                }
                if val_ir > best_val_ir:
                    best_val_ir = val_ir
                    no_improve = 0
                    best_state_dict = _cpu_state_dict(base_model)
                    validation_record["is_best"] = 1.0
                    if checkpoint_root is not None:
                        torch.save(best_state_dict, checkpoint_root / "checkpoint_best.pt")
                else:
                    no_improve += 1
                validation_history.append(validation_record)
                if no_improve >= config.early_stop_patience_evals:
                    stop_reason = "early_stop_patience"
                    early_stop = True

        completed_updates = len(history)
        elapsed = elapsed_before_resume_sec + (time.perf_counter() - train_started)
        samples_seen = completed_updates * config.rollout_steps * num_envs
        avg_update_sec = elapsed / max(1, completed_updates)
        progress_payload.update(
            {
                "state": "running",
                "last_update_utc": _utc_now_iso(),
                "update": int(update),
                "updates_run": int(update),
                "total_updates": int(config.total_updates),
                "progress_pct": float(100.0 * update / max(1, config.total_updates)),
                "best_val_ir": None if best_val_ir == float("-inf") else float(best_val_ir),
                "last_val_ir": last_val_ir,
                "last_val_active_cagr": last_val_active_cagr,
                "last_val_maxdd": last_val_maxdd,
                "last_eval_update": int(last_eval_update),
                "no_improve_count": int(no_improve),
                "phase": "idle",
                "phase_step": 0,
                "phase_total": 0,
                "progress_within_update_pct": 100.0,
                "avg_update_sec": float(avg_update_sec),
                "samples_seen": int(samples_seen),
                "samples_per_sec": float(samples_seen / max(elapsed, 1e-9)),
                "lr_now": float(lr_now),
                "entropy_coef_now": float(entropy_coef_now),
            }
        )
        _write_progress(progress_file, progress_payload)
        if update % config.recovery_checkpoint_every_updates == 0 or early_stop or update == config.total_updates:
            _save_recovery_checkpoint(
                recovery_checkpoint_path,
                base_model=base_model,
                optimizer=optimizer,
                scaler=scaler,
                env_positions=env_positions,
                env_states=env_states,
                best_val_ir=best_val_ir,
                no_improve=no_improve,
                last_eval_update=last_eval_update,
                last_val_ir=last_val_ir,
                last_val_active_cagr=last_val_active_cagr,
                last_val_maxdd=last_val_maxdd,
                best_state_dict=best_state_dict,
                history=history,
                validation_history=validation_history,
                elapsed_before_resume_sec=elapsed_before_resume_sec,
                train_started=train_started,
                rng=rng,
                progress_payload=progress_payload,
                device=device,
            )
        if early_stop:
            break

    _sim_pool.shutdown(wait=True)

    if checkpoint_root is not None:
        torch.save(base_model.state_dict(), checkpoint_root / "checkpoint_last.pt")

    total_train_sec = elapsed_before_resume_sec + (time.perf_counter() - train_started)
    samples_seen = len(history) * config.rollout_steps * num_envs
    bench_metrics["wall_time_sec"] = float(total_train_sec)
    bench_metrics["samples_per_sec"] = float(samples_seen / max(total_train_sec, 1e-9))
    if device.type == "cuda" and config.benchmark_record_gpu_memory:
        bench_metrics["peak_gpu_mem_mb"] = float(torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0))

    progress_payload.update(
        {
            "state": "completed",
            "completed_at_utc": _utc_now_iso(),
            "last_update_utc": _utc_now_iso(),
            "update": int(len(history)),
            "updates_run": int(len(history)),
            "total_updates": int(config.total_updates),
            "progress_pct": float(100.0 * len(history) / max(1, config.total_updates)),
            "best_val_ir": None if best_val_ir == float("-inf") else float(best_val_ir),
            "last_val_ir": last_val_ir,
            "last_val_active_cagr": last_val_active_cagr,
            "last_val_maxdd": last_val_maxdd,
            "last_eval_update": int(last_eval_update),
            "no_improve_count": int(no_improve),
            "stop_reason": stop_reason,
            "phase": "completed",
            "phase_step": 0,
            "phase_total": 0,
            "progress_within_update_pct": 100.0,
            "avg_update_sec": float(total_train_sec / max(1, len(history))),
            "samples_seen": int(samples_seen),
            "samples_per_sec": bench_metrics["samples_per_sec"],
            "bench_metrics": bench_metrics,
        }
    )
    _write_progress(progress_file, progress_payload)

    base_model.load_state_dict(best_state_dict)
    return TrainResult(
        model=base_model,
        best_state_dict=best_state_dict,
        history=history,
        validation_history=validation_history,
        best_val_ir=best_val_ir,
        updates_run=len(history),
        best_checkpoint_path=best_checkpoint_path,
        stop_reason=stop_reason,
        bench_metrics=bench_metrics,
    )


