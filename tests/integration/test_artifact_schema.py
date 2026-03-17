from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from sp500_rl.artifacts import write_run_package
from sp500_rl.baselines import BacktestResult
from sp500_rl.config import RunConfig


def test_write_run_package_schema(tmp_path: Path) -> None:
    config = RunConfig(run_id="run_test", data_version_id="dv")
    result = BacktestResult(
        strategy_name="ppo_policy",
        returns_monthly=pd.DataFrame(
            [
                {
                    "date": "2021-01-01",
                    "port_ret": 0.01,
                    "bench_ret": 0.005,
                    "active_ret": 0.005,
                    "turnover": 0.1,
                    "cost": 0.0002,
                    "equity_port": 1.01,
                    "equity_bench": 1.005,
                }
            ]
        ),
        weights_monthly=pd.DataFrame([{"date": "2021-01-01", "permno": 1, "weight": 0.05}]),
        projection_log=pd.DataFrame(
            [
                {
                    "date": "2021-01-01",
                    "name_clips": 0,
                    "sector_clips": 0,
                    "clipped_mass_name": 0.0,
                    "clipped_mass_sector": 0.0,
                    "cash_weight": 0.95,
                    "max_iters_hit": 0,
                }
            ]
        ),
        events_log=pd.DataFrame(columns=["date", "permno", "event_type", "details_json"]),
        rebalance_detail_by_date={
            "2021-01-01": pd.DataFrame(
                [
                    {
                        "permno": 1,
                        "score": 1.0,
                        "selected": 1,
                        "w_raw": 0.02,
                        "w_final": 0.02,
                        "sector": "Industrials",
                        "clip_reason": "",
                        "delta_w": 0.02,
                    }
                ]
            )
        },
    )

    run_dir = write_run_package(
        runs_dir=tmp_path / "runs",
        config=config,
        summary_metrics={"ppo_policy": {"cagr": 0.1}},
        strategy_results={"ppo_policy": result},
    )
    assert (run_dir / "config.json").exists()
    assert (run_dir / "summary_metrics.json").exists()
    assert (run_dir / "ppo_policy" / "returns_monthly.csv").exists()
    assert (run_dir / "ppo_policy" / "rebalance_detail" / "2021-01-01.parquet").exists()
    cfg = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    assert cfg["run_id"] == "run_test"
