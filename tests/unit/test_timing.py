from __future__ import annotations

import pandas as pd

from sp500_rl.calendar import build_monthly_schedule


def test_monthly_timing_spec() -> None:
    dates = pd.to_datetime(
        [
            "2021-01-04",
            "2021-01-29",
            "2021-02-01",
            "2021-02-26",
            "2021-03-01",
            "2021-03-31",
            "2021-04-01",
            "2021-04-30",
            "2021-05-03",
        ]
    )
    sched = build_monthly_schedule(pd.Series(dates))
    assert len(sched) >= 2
    first = sched[0]
    assert str(first.decision_date.date()) == "2021-01-29"
    assert str(first.execution_date.date()) == "2021-02-01"
    assert str(first.next_execution_date.date()) == "2021-03-01"
