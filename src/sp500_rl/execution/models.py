from __future__ import annotations

from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True)
class BrokerAccount:
    equity: float
    cash: float
    buying_power: float
    portfolio_value: float
    pattern_day_trader: bool
    trading_blocked: bool


@dataclass(frozen=True)
class Position:
    symbol: str
    qty: float
    market_value: float
    current_price: float
    side: Literal["long", "short"]


@dataclass(frozen=True)
class TargetWeight:
    symbol: str
    target_weight: float


@dataclass(frozen=True)
class TradeIntent:
    symbol: str
    current_weight: float
    target_weight: float
    delta_weight: float
    current_notional: float
    target_notional: float
    delta_notional: float
    side: Literal["buy", "sell"]
    qty_estimate: float
