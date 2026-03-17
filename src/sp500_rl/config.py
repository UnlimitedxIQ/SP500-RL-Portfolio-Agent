from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from .constants import PRD


class FoldSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    fold_id: str
    train_start: str
    train_end: str
    val_start: str
    val_end: str
    test_start: str
    test_end: str


class RunConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    run_id: str
    data_dir: str = "data"
    data_source: str = "kaggle"  # kaggle | canonical | wrds
    auto_prepare_data: bool = True
    kaggle_dataset: str = "andrewmvd/sp-500-stocks"
    kaggle_raw_dir: str = "data/raw/kaggle"
    kaggle_force_download: bool = False
    runs_dir: str = "runs"
    data_version_id: str
    git_commit_hash: str = ""
    fold_id: str = "fold_1"
    train_start: str = "2005-01-01"
    train_end: str = "2014-12-31"
    val_start: str = "2015-01-01"
    val_end: str = "2017-12-31"
    test_start: str = "2018-01-01"
    test_end: str = "2019-12-31"
    seed: int = 0
    device: str = "auto"  # auto | cpu | cuda
    runtime_backend: Literal["auto", "windows", "wsl2", "linux"] = "auto"

    n_eligible: int = PRD.N_ELIGIBLE
    k_select: int = PRD.K_SELECT
    name_cap: float = PRD.NAME_CAP
    sector_cap: float = PRD.SECTOR_CAP
    budget_cap: float = PRD.BUDGET_CAP

    cost_bps: float = 10.0
    slippage_bps: float = 0.0
    delist_penalty_bps: float = 200.0
    cost_rate: float = PRD.DEFAULT_COST_RATE
    slippage_rate: float = 0.0
    delist_penalty_rate: float = PRD.DELIST_PENALTY_RATE
    execution_price_mode: str = "close"  # close | vwap_proxy

    lambda_tc: float = PRD.LAMBDA_TC
    lambda_te: float = PRD.LAMBDA_TE
    lambda_dd: float = PRD.LAMBDA_DD
    lambda_invest: float = 0.0
    ewma_beta: float = PRD.EWMA_BETA

    projection_max_iters: int = PRD.PROJECTION_MAX_ITERS
    projection_tol: float = PRD.PROJECTION_TOL

    optimizer: str = "Adam"
    lr: float = PRD.LR
    lr_final: float = 3e-5                 # cosine decay target; if equal to lr, no decay
    gamma: float = PRD.GAMMA
    gae_lambda: float = PRD.GAE_LAMBDA
    clip_range: float = PRD.CLIP_RANGE
    entropy_coef: float = PRD.ENTROPY_COEF
    entropy_coef_start: float = 0.05      # linear entropy schedule start
    entropy_coef_final: float = 0.005     # linear entropy schedule end
    value_coef: float = PRD.VALUE_COEF
    max_grad_norm: float = PRD.MAX_GRAD_NORM
    num_envs: int = PRD.NUM_ENVS
    rollout_steps: int = PRD.ROLLOUT_STEPS
    num_epochs: int = PRD.NUM_EPOCHS
    minibatch_size: int = PRD.MINIBATCH_SIZE
    total_updates: int = PRD.TOTAL_UPDATES
    eval_every_updates: int = PRD.EVAL_EVERY_UPDATES
    early_stop_patience_evals: int = PRD.EARLY_STOP_PATIENCE_EVALS

    enable_amp: bool = True
    enable_compile: bool = True
    compile_mode: str = "reduce-overhead"

    validation_mode: Literal["full", "fast"] = "fast"
    validation_stride: int = 2
    full_validation_every_updates: int = 10

    benchmark_enabled: bool = False
    benchmark_record_gpu_memory: bool = True
    benchmark_record_stage_times: bool = True
    recovery_checkpoint_every_updates: int = 25
    auto_resume: bool = True
    max_runtime_retries: int = 2

    pooling_type: str = "attention"  # mean | attention
    attention_heads: int = 4
    separate_actor_critic_trunks: bool = True
    set_transformer_layers: int = 1
    set_transformer_heads: int = 4
    sequence_model_type: str = "lstm"  # none | lstm | tcn | transformer
    sequence_lookback: int = 63
    sequence_feat_dim: int = 5       # was 2; now 5 channels (ret, vol_z, excess_ret, high_ratio, vol5d)
    sequence_emb_dim: int = 32
    gnn_enabled: bool = True
    gnn_layers: int = 1

    use_position_state_features: bool = True
    use_regime_embedding: bool = True
    use_macro_features: bool = False  # add VIX, yield, spread to context vector
    weight_decay: float = 5e-4
    aux_loss_alpha: float = 0.10      # weight for 1m return aux loss
    aux_loss_alpha_3m: float = 0.05   # weight for 3m return aux loss (Priority 5)
    aux_loss_alpha_vol: float = 0.05  # weight for vol aux loss (Priority 5)
    score_temperature: float = 1.0    # <1.0 concentrates weights, >1.0 flattens

    pretrain_epochs: int = 0          # supervised encoder pre-training epochs (0 = disabled)
    pretrain_lr: float = 1e-3         # learning rate for pre-training
    aux_grad_scale: float = 0.0       # gradient scale for aux heads (0.0 = full detach, 1.0 = full gradient)
    reward_normalization: bool = False # normalize rewards with running mean/std
    reward_norm_beta: float = 0.99    # EMA decay for reward normalization

    # WRDS data settings
    wrds_data_dir: str = "data/wrds"
    use_fundamental_features: bool = False  # load Compustat fundamentals
    use_ibes_features: bool = False         # load IBES analyst estimates

    # Alpha model settings (Layer 2)
    alpha_enabled: bool = False           # enable supervised alpha model pipeline
    alpha_model_type: str = "lgbm"        # lgbm | master | ensemble
    alpha_retrain_months: int = 12        # walk-forward retrain frequency
    alpha_ensemble_seeds: int = 5         # number of LightGBM ensemble members
    alpha_lgbm_num_leaves: int = 63
    alpha_lgbm_learning_rate: float = 0.05
    alpha_lgbm_n_estimators: int = 500
    alpha_lgbm_subsample: float = 0.8
    alpha_lookback_months: int = 60       # minimum training window (months)
    alpha_use_158_features: bool = True   # use Alpha158 factor library
    alpha_targets: list[str] = Field(default_factory=lambda: ["1m", "3m"])

    # Alpha-based PPO (Layer 3)
    alpha_policy_enabled: bool = False    # use AlphaPortfolioPolicy instead of full model
    dense_reward_enabled: bool = False    # weekly intermediate rewards
    dense_reward_weight: float = 0.3      # weight for weekly vs monthly reward

    # Rebalance frequency settings
    rebalance_freq: str = "monthly"           # daily | weekly | monthly
    feature_refresh_freq: str = "weekly"      # how often to recompute Alpha158 (daily | weekly)
    annualization_factor: int = 12            # 12 for monthly, 252 for daily, 52 for weekly

    # Feature set selection
    feature_set: str = "v1_24"              # "v1_24" | "alpha158_full"

    # Model architecture
    model_type: str = "mlp"                 # "mlp" | "transformer"
    transformer_d_model: int = 128
    transformer_nhead: int = 4
    transformer_num_layers: int = 3
    transformer_ff_dim: int = 256
    transformer_dropout: float = 0.1

    # FTRL-inspired cross-stock attention (applied after encoder, before heads)
    cross_stock_attn_enabled: bool = False
    cross_stock_attn_heads: int = 4         # must divide transformer_d_model evenly
    cross_stock_attn_layers: int = 1        # 0 = disabled even if enabled=True

    # Training algorithm
    training_algorithm: str = "ppo"         # "ppo" | "sac"
    sac_buffer_capacity: int = 200_000
    sac_batch_size: int = 256
    sac_warmup_steps: int = 1000
    sac_tau: float = 0.005
    sac_alpha_init: float = 0.2
    sac_auto_alpha: bool = True
    sac_target_entropy_ratio: float = 0.5
    sac_updates_per_step: int = 1
    sac_num_envs: int = 8
    sac_eval_every_steps: int = 500
    sac_total_steps: int = 100_000

    # SAC overfitting mitigations
    feature_noise_std: float = 0.03       # σ for Gaussian noise on pct-ranked features (0 = disabled)
    sac_alpha_floor: float = 0.01         # minimum entropy coefficient (0 = no floor)
    cost_randomize_range: float = 10.0    # ±bps range around cost_bps (0 = disabled)
    shuffle_snap_order: bool = True       # shuffle training snapshot order per env
    sac_per_alpha: float = 0.6            # PER priority exponent (0 = uniform sampling)
    sac_per_beta_start: float = 0.4       # PER IS correction start (anneals to 1.0)

    # Regime-conditioned reward shaping (Phase B)
    regime_reward_shaping: bool = False       # master toggle; safe to leave off
    regime_high_vol_reward_scale: float = 1.5 # scale rewards in high-vol (crash) regime
    regime_low_vol_reward_scale: float = 0.8  # scale rewards in low-vol (calm) regime

    # SAC alpha warm restart on plateau
    sac_alpha_restart_patience: int = 20    # no-improve evals before alpha restart
    sac_alpha_restart_value: float = 0.2    # reset alpha to this value
    sac_alpha_max_restarts: int = 3         # max restarts before giving up

    # Regime-conditional entropy coefficients (Phase C)
    regime_conditional_alpha: bool = False
    regime_high_vol_entropy_scale: float = 1.5   # multiply target entropy for high-vol regime
    regime_mid_vol_entropy_scale: float = 1.2    # multiply target entropy for mid-vol regime

    # Multi-fold validation for model selection (regime-shift robustness)
    multi_fold_validation: bool = False
    multi_fold_ids: list[str] = Field(default_factory=lambda: ["fold_1", "fold_2", "fold_3"])
    multi_fold_aggregation: str = "mean"    # mean | min | median

    # Regime-aware model selection (Phase D): prefer checkpoints robust in high-vol periods
    regime_aware_model_selection: bool = False
    regime_selection_weights: dict[str, float] = Field(
        default_factory=lambda: {
            "overall_ir": 0.50,
            "high_vol_ir": 0.35,
            "low_vol_ir": 0.15,
        }
    )

    store_rebalance_parquet: bool = True
    guardrails_pass: bool = False
    notes: str = ""
    fallbacks: dict[str, Any] = Field(default_factory=dict)
    adjustments_log: list[str] = Field(default_factory=list)

    @model_validator(mode="before")
    @classmethod
    def sync_legacy_rate_inputs(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        payload = dict(data)
        if "cost_bps" not in payload and "cost_rate" in payload:
            payload["cost_bps"] = float(payload["cost_rate"]) * 10_000.0
        if "slippage_bps" not in payload and "slippage_rate" in payload:
            payload["slippage_bps"] = float(payload["slippage_rate"]) * 10_000.0
        if "delist_penalty_bps" not in payload and "delist_penalty_rate" in payload:
            payload["delist_penalty_bps"] = float(payload["delist_penalty_rate"]) * 10_000.0
        return payload

    @field_validator("k_select")
    @classmethod
    def validate_k_select(cls, value: int) -> int:
        if value <= 0:
            raise ValueError("k_select must be > 0")
        return value

    @model_validator(mode="after")
    def validate_cross_fields(self) -> "RunConfig":
        if self.data_source not in {"kaggle", "canonical", "wrds"}:
            raise ValueError("data_source must be kaggle|canonical|wrds")
        if self.data_source == "kaggle" and not self.kaggle_dataset.strip():
            raise ValueError("kaggle_dataset cannot be empty when data_source=kaggle")
        if self.k_select > self.n_eligible:
            raise ValueError("k_select cannot exceed n_eligible")
        if not (0 < self.name_cap <= 1):
            raise ValueError("name_cap must be in (0, 1]")
        if not (0 < self.sector_cap <= 1):
            raise ValueError("sector_cap must be in (0, 1]")
        if self.cost_bps < 0 or self.slippage_bps < 0 or self.delist_penalty_bps < 0:
            raise ValueError("bps values must be non-negative")
        if self.cost_rate < 0 or self.slippage_rate < 0 or self.delist_penalty_rate < 0:
            raise ValueError("rate values cannot be negative")
        if self.execution_price_mode not in {"close", "vwap_proxy"}:
            raise ValueError("execution_price_mode must be close|vwap_proxy")
        if self.pooling_type not in {"mean", "attention"}:
            raise ValueError("pooling_type must be mean|attention")
        if self.sequence_model_type not in {"none", "lstm", "tcn", "transformer"}:
            raise ValueError("sequence_model_type must be none|lstm|tcn|transformer")
        if self.runtime_backend not in {"auto", "windows", "wsl2", "linux"}:
            raise ValueError("runtime_backend must be auto|windows|wsl2|linux")
        if self.compile_mode.strip() == "":
            raise ValueError("compile_mode cannot be empty")
        if self.validation_mode not in {"full", "fast"}:
            raise ValueError("validation_mode must be full|fast")
        if self.validation_stride < 1:
            raise ValueError("validation_stride must be >= 1")
        if self.full_validation_every_updates < 1:
            raise ValueError("full_validation_every_updates must be >= 1")
        if self.recovery_checkpoint_every_updates < 1:
            raise ValueError("recovery_checkpoint_every_updates must be >= 1")
        if self.max_runtime_retries < 0:
            raise ValueError("max_runtime_retries must be >= 0")
        if self.set_transformer_layers < 0 or self.gnn_layers < 0:
            raise ValueError("set_transformer_layers and gnn_layers must be >= 0")
        if self.sequence_lookback < 2:
            raise ValueError("sequence_lookback must be >= 2")
        if self.entropy_coef_start < self.entropy_coef_final:
            raise ValueError("entropy_coef_start must be >= entropy_coef_final (schedule decays)")
        if self.lr < self.lr_final:
            raise ValueError("lr must be >= lr_final (cosine decay target)")
        if self.set_transformer_layers > 8:
            raise ValueError("set_transformer_layers must be <= 8")
        if self.gnn_layers > 8:
            raise ValueError("gnn_layers must be <= 8")

        if self.rebalance_freq not in {"daily", "weekly", "monthly"}:
            raise ValueError("rebalance_freq must be daily|weekly|monthly")
        if self.feature_refresh_freq not in {"daily", "weekly"}:
            raise ValueError("feature_refresh_freq must be daily|weekly")
        if self.feature_set not in {"v1_24", "alpha158_full"}:
            raise ValueError("feature_set must be v1_24|alpha158_full")
        if self.model_type not in {"mlp", "transformer"}:
            raise ValueError("model_type must be mlp|transformer")
        if self.training_algorithm not in {"ppo", "sac"}:
            raise ValueError("training_algorithm must be ppo|sac")
        if self.multi_fold_aggregation not in {"mean", "min", "median"}:
            raise ValueError("multi_fold_aggregation must be mean|min|median")

        # Regime-conditional SAC validators
        if self.regime_high_vol_reward_scale < 0:
            raise ValueError("regime_high_vol_reward_scale must be >= 0")
        if self.regime_low_vol_reward_scale < 0:
            raise ValueError("regime_low_vol_reward_scale must be >= 0")
        if self.regime_high_vol_entropy_scale <= 0:
            raise ValueError("regime_high_vol_entropy_scale must be > 0")
        if self.regime_mid_vol_entropy_scale <= 0:
            raise ValueError("regime_mid_vol_entropy_scale must be > 0")
        sel_weights = self.regime_selection_weights
        if sel_weights:
            total = sum(sel_weights.values())
            if total > 1.0 + 1e-9:
                raise ValueError(
                    f"regime_selection_weights must sum to <= 1.0, got {total:.4f}"
                )

        self.cost_rate = self.cost_bps / 10_000.0
        self.slippage_rate = self.slippage_bps / 10_000.0
        self.delist_penalty_rate = self.delist_penalty_bps / 10_000.0
        return self

    @model_validator(mode="after")
    def set_annualization(self) -> "RunConfig":
        if self.rebalance_freq == "daily":
            self.annualization_factor = 252
        elif self.rebalance_freq == "weekly":
            self.annualization_factor = 52
        else:
            self.annualization_factor = 12
        return self

    def to_dict(self) -> dict[str, Any]:
        return self.model_dump()

    @classmethod
    def from_path(cls, path: str | Path) -> "RunConfig":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(**payload)

    def to_path(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")


def detect_git_commit_hash() -> str:
    try:
        output = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return output.strip()
    except Exception:
        return "unknown"


def default_fold_map() -> dict[str, FoldSpec]:
    out: dict[str, FoldSpec] = {}
    for fold in PRD.FOLDS:
        fold_id, train_start, train_end, val_start, val_end, test_window = fold
        test_start, test_end = test_window.split("|")
        out[fold_id] = FoldSpec(
            fold_id=fold_id,
            train_start=train_start,
            train_end=train_end,
            val_start=val_start,
            val_end=val_end,
            test_start=test_start,
            test_end=test_end,
        )
    return out


def apply_fold(config: RunConfig) -> RunConfig:
    fold_map = default_fold_map()
    if config.fold_id not in fold_map:
        return config
    fold = fold_map[config.fold_id]
    return config.model_copy(
        update={
            "train_start": fold.train_start,
            "train_end": fold.train_end,
            "val_start": fold.val_start,
            "val_end": fold.val_end,
            "test_start": fold.test_start,
            "test_end": fold.test_end,
        }
    )


@dataclass(frozen=True)
class DateRange:
    start: str
    end: str


def ranges_from_config(config: RunConfig) -> dict[str, DateRange]:
    return {
        "train": DateRange(config.train_start, config.train_end),
        "val": DateRange(config.val_start, config.val_end),
        "test": DateRange(config.test_start, config.test_end),
    }
