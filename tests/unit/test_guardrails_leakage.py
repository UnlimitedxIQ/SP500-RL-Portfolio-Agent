from __future__ import annotations

import numpy as np
import pandas as pd

from sp500_rl.baselines import BacktestResult
from sp500_rl.config import RunConfig
from sp500_rl.features import FeatureSnapshot, FeatureStore
from sp500_rl.guardrails import build_guardrail_report


def test_guardrails_fail_on_leakage_violation() -> None:
    snap = FeatureSnapshot(
        decision_date=pd.Timestamp("2021-01-31"),
        execution_date=pd.Timestamp("2021-02-01"),
        next_execution_date=pd.Timestamp("2021-03-01"),
        permnos=np.array([1, -1]),
        sectors=np.array(["Industrials", "Unknown"], dtype=object),
        sector_ids=np.array([0, -1], dtype=np.int64),
        x=np.zeros((2, 17), dtype=np.float32),
        context=np.zeros((7,), dtype=np.float32),
        mask=np.array([True, False], dtype=bool),
        aux_target=np.array([0.5, np.nan], dtype=np.float32),
        aux_target_3m=np.array([0.5, np.nan], dtype=np.float32),
        aux_target_vol=np.array([0.5, np.nan], dtype=np.float32),
        seq_x=np.zeros((2, 63, 5), dtype=np.float32),
        regime_bin=1,
        eligible_count=1,
        detail_df=pd.DataFrame({"permno": [1], "w_final": [0.02], "sector": ["Industrials"]}),
    )
    store = FeatureStore(
        snapshots=[snap],
        schedule=[],
        leakage_audit=pd.DataFrame(
            [
                {
                    "decision_date": "2021-01-31",
                    "feature_name": "ret_1m",
                    "max_date_used": "2021-02-01",
                    "passes_guard": False,
                }
            ]
        ),
    )
    result = BacktestResult(
        strategy_name="ppo_policy",
        returns_monthly=pd.DataFrame(),
        weights_monthly=pd.DataFrame(columns=["date", "permno", "weight"]),
        projection_log=pd.DataFrame(columns=["date", "name_clips", "sector_clips", "clipped_mass_name", "clipped_mass_sector", "cash_weight", "max_iters_hit"]),
        events_log=pd.DataFrame(columns=["date", "permno", "event_type", "details_json"]),
        rebalance_detail_by_date={"2021-02-01": pd.DataFrame([{"w_final": 0.02, "sector": "Industrials"}])},
    )
    cfg = RunConfig(run_id="r", data_version_id="dv")
    report = build_guardrail_report(config=cfg, store=store, result=result)
    assert not report.pass_all
    assert report.leakage_violations == 1
