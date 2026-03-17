from __future__ import annotations

import pandas as pd

from sp500_rl.data.kaggle_pull import build_canonical_from_frames


def test_build_canonical_from_frames_uses_spy_when_available() -> None:
    prices_raw = pd.DataFrame(
        {
            "Date": [
                "2020-01-02",
                "2020-01-02",
                "2020-01-02",
                "2020-01-03",
                "2020-01-03",
                "2020-01-03",
            ],
            "Symbol": ["AAPL", "MSFT", "SPY", "AAPL", "MSFT", "SPY"],
            "Close": [100.0, 50.0, 300.0, 101.0, 52.0, 303.0],
            "Volume": [1_000, 2_000, 10_000, 1_100, 2_100, 10_100],
        }
    )
    constituents_raw = pd.DataFrame(
        {
            "Symbol": ["AAPL", "MSFT"],
            "GICS Sector": ["Information Technology", "Information Technology"],
        }
    )

    membership, prices, sectors, benchmark, benchmark_source = build_canonical_from_frames(
        prices_raw=prices_raw,
        constituents_raw=constituents_raw,
    )

    assert benchmark_source == "SPY"
    assert len(prices["permno"].unique()) == 2
    assert len(membership) == 2
    assert len(sectors) == 2
    assert benchmark["spy_adj_close"].tolist() == [300.0, 303.0]


def test_build_canonical_from_frames_builds_proxy_benchmark_when_spy_missing() -> None:
    prices_raw = pd.DataFrame(
        {
            "date": ["2020-01-02", "2020-01-02", "2020-01-03", "2020-01-03"],
            "name": ["AAPL", "MSFT", "AAPL", "MSFT"],
            "adj_close": [100.0, 50.0, 110.0, 55.0],
            "volume": [1_000, 2_000, 1_100, 2_100],
        }
    )

    membership, prices, sectors, benchmark, benchmark_source = build_canonical_from_frames(prices_raw)

    assert benchmark_source == "proxy_equal_weight"
    assert len(prices["permno"].unique()) == 2
    assert len(membership) == 2
    assert len(sectors) == 2
    assert len(benchmark) == 2
