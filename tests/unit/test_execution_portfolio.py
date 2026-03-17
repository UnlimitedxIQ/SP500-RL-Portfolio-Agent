from __future__ import annotations

import pytest

from sp500_rl.execution.controls import resolve_trading_mode
from sp500_rl.execution.models import Position, TargetWeight
from sp500_rl.execution.portfolio import (
    build_trade_intents,
    normalize_long_only_weights,
    validate_turnover,
)


def test_normalize_long_only_weights_scales_to_gross_cap() -> None:
    targets = [
        TargetWeight(symbol="AAPL", target_weight=0.04),
        TargetWeight(symbol="MSFT", target_weight=0.04),
    ]
    normalized = normalize_long_only_weights(targets, gross_cap=0.05, max_name_weight=0.05)
    total = sum(item.target_weight for item in normalized)
    assert total == pytest.approx(0.05)
    assert normalized[0].target_weight == pytest.approx(0.025)


def test_build_trade_intents_closes_missing_positions_and_opens_new_targets() -> None:
    positions = {
        "OLD": Position(symbol="OLD", qty=10, market_value=500.0, current_price=50.0, side="long"),
        "AAPL": Position(symbol="AAPL", qty=5, market_value=500.0, current_price=100.0, side="long"),
    }
    targets = [TargetWeight(symbol="AAPL", target_weight=0.15), TargetWeight(symbol="MSFT", target_weight=0.10)]
    prices = {"AAPL": 100.0, "MSFT": 200.0, "OLD": 50.0}

    intents = build_trade_intents(
        account_equity=2_000.0,
        targets=targets,
        current_positions=positions,
        latest_prices=prices,
        min_order_notional=25.0,
    )

    by_symbol = {item.symbol: item for item in intents}
    assert by_symbol["OLD"].side == "sell"
    assert by_symbol["OLD"].delta_notional == pytest.approx(-500.0)
    assert by_symbol["MSFT"].side == "buy"
    assert by_symbol["MSFT"].delta_notional == pytest.approx(200.0)


def test_validate_turnover_raises_when_limit_is_exceeded() -> None:
    intents = build_trade_intents(
        account_equity=1_000.0,
        targets=[TargetWeight(symbol="AAPL", target_weight=0.5)],
        current_positions={},
        latest_prices={"AAPL": 100.0},
        min_order_notional=1.0,
    )
    with pytest.raises(ValueError, match="max_turnover"):
        validate_turnover(intents, account_equity=1_000.0, max_turnover=0.1)


def test_resolve_trading_mode_blocks_live_without_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("SP500_RL_ALLOW_LIVE", raising=False)
    with pytest.raises(RuntimeError, match="Live trading is disabled"):
        resolve_trading_mode(True)
