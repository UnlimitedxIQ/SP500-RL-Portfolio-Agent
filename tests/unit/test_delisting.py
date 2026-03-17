from __future__ import annotations

import numpy as np
import pandas as pd

from sp500_rl.config import RunConfig
from sp500_rl.data.schemas import DataBundle
from sp500_rl.features import FeatureSnapshot, FeatureStore
from sp500_rl.simulator import EpisodeState, MonthlySimulator


def test_delisting_liquidation_penalty_and_cash() -> None:
    membership = pd.DataFrame(
        {"permno": [1], "start_date": [pd.Timestamp("2021-01-01")], "end_date": [pd.Timestamp("2021-12-31")]}
    )
    prices = pd.DataFrame(
        {
            "date": [pd.Timestamp("2021-02-01"), pd.Timestamp("2021-02-15")],
            "permno": [1, 1],
            "adj_close": [100.0, 90.0],
            "volume": [1000.0, 1000.0],
        }
    )
    sectors = pd.DataFrame({"permno": [1], "sector": ["Industrials"]})
    benchmark = pd.DataFrame(
        {
            "date": [pd.Timestamp("2021-02-01"), pd.Timestamp("2021-03-01")],
            "spy_adj_close": [100.0, 101.0],
        }
    )
    data = DataBundle(
        membership=membership,
        prices=prices,
        sectors=sectors,
        benchmark=benchmark,
        data_version_id="test",
    )

    snap = FeatureSnapshot(
        decision_date=pd.Timestamp("2021-01-29"),
        execution_date=pd.Timestamp("2021-02-01"),
        next_execution_date=pd.Timestamp("2021-03-01"),  # missing for permno 1, triggers delisting path
        permnos=np.array([1] + [-1] * 449, dtype=np.int64),
        sectors=np.array(["Industrials"] + ["Unknown"] * 449, dtype=object),
        sector_ids=np.array([1] + [-1] * 449, dtype=np.int64),
        x=np.zeros((450, 17), dtype=np.float32),
        context=np.zeros((7,), dtype=np.float32),
        mask=np.array([True] + [False] * 449, dtype=bool),
        aux_target=np.array([0.5] + [np.nan] * 449, dtype=np.float32),
        aux_target_3m=np.array([0.5] + [np.nan] * 449, dtype=np.float32),
        aux_target_vol=np.array([0.5] + [np.nan] * 449, dtype=np.float32),
        seq_x=np.zeros((450, 63, 5), dtype=np.float32),
        regime_bin=1,
        eligible_count=1,
        detail_df=pd.DataFrame({"permno": [1], "ret_1m": [0.01], "ret_12m": [0.2], "vol_6m": [0.3]}),
    )
    store = FeatureStore(snapshots=[snap], schedule=[], leakage_audit=pd.DataFrame())

    cfg = RunConfig(
        run_id="r",
        data_version_id="test",
        k_select=50,
        n_eligible=450,
    )
    sim = MonthlySimulator(data=data, features=store, config=cfg)
    out, _state = sim.step_with_selected(snap, [1], EpisodeState())

    assert out.cost > 0.0
    assert any(e["event_type"] == "delisting_liquidation" for e in out.events)
    assert 0.0 <= out.cash_weight <= 1.0
