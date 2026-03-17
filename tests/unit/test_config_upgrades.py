from __future__ import annotations

import pytest

from sp500_rl.config import RunConfig


def test_bps_to_rate_sync() -> None:
    cfg = RunConfig(
        run_id="r1",
        data_version_id="dv1",
        cost_bps=25.0,
        slippage_bps=3.0,
        delist_penalty_bps=150.0,
    )
    assert abs(cfg.cost_rate - 0.0025) < 1e-12
    assert abs(cfg.slippage_rate - 0.0003) < 1e-12
    assert abs(cfg.delist_penalty_rate - 0.015) < 1e-12


def test_data_source_defaults_to_kaggle() -> None:
    cfg = RunConfig(run_id="r1", data_version_id="dv1")
    assert cfg.data_source == "kaggle"
    assert cfg.auto_prepare_data is True


def test_invalid_data_source_rejected() -> None:
    with pytest.raises(ValueError):
        RunConfig(run_id="r1", data_version_id="dv1", data_source="unknown_source")
