from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from .baselines import BacktestResult
from .config import RunConfig


REQUIRED_RETURNS_COLS = [
    "date",
    "port_ret",
    "bench_ret",
    "active_ret",
    "turnover",
    "cost",
    "equity_port",
    "equity_bench",
]
REQUIRED_WEIGHTS_COLS = ["date", "permno", "weight"]
REQUIRED_PROJECTION_COLS = [
    "date",
    "name_clips",
    "sector_clips",
    "clipped_mass_name",
    "clipped_mass_sector",
    "cash_weight",
    "max_iters_hit",
]
REQUIRED_EVENTS_COLS = ["date", "permno", "event_type", "details_json"]
REQUIRED_REBALANCE_COLS = [
    "permno",
    "score",
    "selected",
    "w_raw",
    "w_final",
    "sector",
    "clip_reason",
    "delta_w",
]


def _ensure_cols(df: pd.DataFrame, cols: list[str], name: str) -> pd.DataFrame:
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError(f"{name} missing required columns: {missing}")
    return df[cols].copy()


def write_strategy_artifacts(run_dir: str | Path, result: BacktestResult) -> Path:
    base = Path(run_dir) / result.strategy_name
    base.mkdir(parents=True, exist_ok=True)

    ret_df = _ensure_cols(result.returns_monthly, REQUIRED_RETURNS_COLS, "returns_monthly")
    w_df = _ensure_cols(result.weights_monthly, REQUIRED_WEIGHTS_COLS, "weights_monthly")
    p_df = _ensure_cols(result.projection_log, REQUIRED_PROJECTION_COLS, "projection_log")
    e_df = _ensure_cols(result.events_log, REQUIRED_EVENTS_COLS, "events_log")

    ret_df.to_csv(base / "returns_monthly.csv", index=False)
    w_df.to_csv(base / "weights_monthly.csv", index=False)
    p_df.to_csv(base / "projection_log.csv", index=False)
    e_df.to_csv(base / "events_log.csv", index=False)

    detail_dir = base / "rebalance_detail"
    detail_dir.mkdir(parents=True, exist_ok=True)
    for d, df in result.rebalance_detail_by_date.items():
        detail = _ensure_cols(df, REQUIRED_REBALANCE_COLS, f"rebalance_detail[{d}]")
        detail.to_parquet(detail_dir / f"{d}.parquet", index=False)
    return base


def write_run_package(
    *,
    runs_dir: str | Path,
    config: RunConfig,
    summary_metrics: dict[str, Any],
    strategy_results: dict[str, BacktestResult],
) -> Path:
    run_dir = Path(runs_dir) / config.run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    (run_dir / "config.json").write_text(json.dumps(config.to_dict(), indent=2), encoding="utf-8")
    (run_dir / "summary_metrics.json").write_text(
        json.dumps(summary_metrics, indent=2), encoding="utf-8"
    )

    for _name, res in strategy_results.items():
        write_strategy_artifacts(run_dir, res)

    (run_dir / "_COMPLETE").write_text("ok\n", encoding="utf-8")
    return run_dir
