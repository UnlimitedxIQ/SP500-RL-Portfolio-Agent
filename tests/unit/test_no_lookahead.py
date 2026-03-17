from __future__ import annotations

import numpy as np
import pandas as pd

from sp500_rl.features import FeatureSnapshot, assert_no_lookahead


def test_no_lookahead_guard() -> None:
    snap = FeatureSnapshot(
        decision_date=pd.Timestamp("2021-01-31"),
        execution_date=pd.Timestamp("2021-02-01"),
        next_execution_date=pd.Timestamp("2021-03-01"),
        permnos=np.array([1, -1]),
        sectors=np.array(["Tech", "Unknown"], dtype=object),
        sector_ids=np.array([0, -1], dtype=np.int64),
        x=np.zeros((2, 17), dtype=np.float32),
        context=np.zeros((4,), dtype=np.float32),
        mask=np.array([True, False]),
        aux_target=np.array([0.5, np.nan], dtype=np.float32),
        aux_target_3m=np.array([0.5, np.nan], dtype=np.float32),
        aux_target_vol=np.array([0.5, np.nan], dtype=np.float32),
        seq_x=np.zeros((2, 63, 5), dtype=np.float32),
        regime_bin=1,
        eligible_count=1,
        detail_df=pd.DataFrame(),
    )
    ok_dates = [pd.Timestamp("2021-01-31"), pd.Timestamp("2021-01-15")]
    bad_dates = [pd.Timestamp("2021-02-01")]
    assert assert_no_lookahead(snap, ok_dates)
    assert not assert_no_lookahead(snap, bad_dates)
