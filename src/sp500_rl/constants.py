from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class PRDConstants:
    # Universe and construction
    N_ELIGIBLE: int = 450
    K_SELECT: int = 50
    NAME_CAP: float = 0.05
    SECTOR_CAP: float = 0.75
    BUDGET_CAP: float = 1.0
    CASH_RETURN: float = 0.0

    # Costs and events
    DEFAULT_COST_RATE: float = 0.001  # 10 bps
    DELIST_PENALTY_RATE: float = 0.02  # 200 bps

    # Projection
    PROJECTION_MAX_ITERS: int = 50
    PROJECTION_TOL: float = 1e-10

    # Reward
    LAMBDA_TC: float = 0.05   # was 0.10 — cost penalty stays but reduced
    LAMBDA_TE: float = 0.00   # was 0.05 — REMOVED tracking error penalty
    LAMBDA_DD: float = 0.10   # was 0.20 — reduced; uses LEVEL drawdown
    EWMA_BETA: float = 0.94

    # Features
    FEATURE_DIM: int = 24     # 16 price + 4 alpha + 3 static fund + 4 dynamic fund + 1 sentiment (pead_20d removed)
    FEATURE_DIM_ALPHA158: int = 72  # 63 Alpha158 + 9 fundamentals
    SEQUENCE_FEAT_DIM: int = 5  # was 2; +3 new sequence channels
    CONTEXT_DIM: int = 4       # base context (SPY ret/vol/breadth); macro adds 4 more

    # PPO
    LR: float = 3e-4
    GAMMA: float = 0.99       # was 1.0 — standard discounting
    GAE_LAMBDA: float = 0.95
    CLIP_RANGE: float = 0.20
    ENTROPY_COEF: float = 0.02  # was 0.01 — more exploration
    VALUE_COEF: float = 0.50
    MAX_GRAD_NORM: float = 0.5
    NUM_ENVS: int = 32
    NUM_ENVS_FALLBACK: int = 8
    ROLLOUT_STEPS: int = 120
    NUM_EPOCHS: int = 10
    MINIBATCH_SIZE: int = 256
    TOTAL_UPDATES: int = 2000
    EVAL_EVERY_UPDATES: int = 50
    EARLY_STOP_PATIENCE_EVALS: int = 10

    # Seeds and folds
    SEEDS: tuple[int, ...] = (0, 1, 2, 3, 4)
    FOLDS: tuple[tuple[str, str, str, str, str, str], ...] = (
        ("fold_1", "2005-01-01", "2014-12-31", "2015-01-01", "2017-12-31", "2018-01-01|2019-12-31"),
        ("fold_2", "2008-01-01", "2017-12-31", "2018-01-01", "2020-12-31", "2021-01-01|2022-12-31"),
        ("fold_3", "2011-01-01", "2020-12-31", "2021-01-01", "2023-12-31", "2024-01-01|2025-12-31"),
    )


PRD = PRDConstants()

REQUIRED_TABLES = (
    "membership_intervals.parquet",
    "prices_daily.parquet",
    "sectors.parquet",
    "benchmark_daily.parquet",
)

GICS_11 = (
    "Communication Services",
    "Consumer Discretionary",
    "Consumer Staples",
    "Energy",
    "Financials",
    "Health Care",
    "Industrials",
    "Information Technology",
    "Materials",
    "Real Estate",
    "Utilities",
    "Unknown",
)
