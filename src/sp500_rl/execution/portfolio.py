from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

import pandas as pd

from .models import Position, TargetWeight, TradeIntent


def load_target_weights_csv(path: str | Path) -> list[TargetWeight]:
    df = pd.read_csv(path)
    required = {"symbol", "target_weight"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"target weights file missing columns: {sorted(missing)}")

    work = df[["symbol", "target_weight"]].copy()
    work["symbol"] = work["symbol"].astype(str).str.upper().str.strip()
    work["target_weight"] = pd.to_numeric(work["target_weight"], errors="raise")
    work = work[work["symbol"] != ""]
    if work.empty:
        raise ValueError("target weights file has no usable rows")

    grouped = (
        work.groupby("symbol", as_index=False)["target_weight"]
        .sum()
        .sort_values(["target_weight", "symbol"], ascending=[False, True], kind="stable")
    )
    return [
        TargetWeight(symbol=str(row.symbol), target_weight=float(row.target_weight))
        for row in grouped.itertuples(index=False)
    ]


def normalize_long_only_weights(
    targets: Iterable[TargetWeight],
    *,
    gross_cap: float = 1.0,
    max_name_weight: float = 0.05,
) -> list[TargetWeight]:
    items = list(targets)
    if not items:
        raise ValueError("at least one target weight is required")
    if gross_cap <= 0 or gross_cap > 1.0:
        raise ValueError("gross_cap must be in (0, 1]")
    if max_name_weight <= 0 or max_name_weight > 1.0:
        raise ValueError("max_name_weight must be in (0, 1]")

    total = 0.0
    for item in items:
        if item.target_weight < 0:
            raise ValueError(f"negative target weight for {item.symbol}")
        if item.target_weight > max_name_weight + 1e-12:
            raise ValueError(
                f"target weight for {item.symbol} exceeds max_name_weight={max_name_weight:.4f}"
            )
        total += item.target_weight

    if total <= 0:
        raise ValueError("sum of target weights must be positive")

    scale = min(1.0, gross_cap / total)
    normalized = [
        TargetWeight(symbol=item.symbol, target_weight=item.target_weight * scale)
        for item in items
        if item.target_weight * scale > 0
    ]
    return normalized


def build_trade_intents(
    *,
    account_equity: float,
    targets: Iterable[TargetWeight],
    current_positions: dict[str, Position],
    latest_prices: dict[str, float],
    min_order_notional: float = 100.0,
    min_share_qty: float = 1e-6,
) -> list[TradeIntent]:
    if account_equity <= 0:
        raise ValueError("account_equity must be positive")

    target_map = {item.symbol: float(item.target_weight) for item in targets}
    symbols = sorted(set(target_map) | set(current_positions))
    intents: list[TradeIntent] = []

    for symbol in symbols:
        target_weight = target_map.get(symbol, 0.0)
        position = current_positions.get(symbol)
        current_notional = float(position.market_value) if position else 0.0
        current_weight = current_notional / account_equity
        price = float(latest_prices.get(symbol, 0.0))
        if price <= 0 and position is not None:
            price = float(position.current_price)
        if price <= 0:
            raise ValueError(f"missing usable price for {symbol}")

        target_notional = account_equity * target_weight
        delta_notional = target_notional - current_notional
        if abs(delta_notional) < min_order_notional:
            continue

        qty_estimate = abs(delta_notional) / price
        if qty_estimate < min_share_qty:
            continue

        intents.append(
            TradeIntent(
                symbol=symbol,
                current_weight=current_weight,
                target_weight=target_weight,
                delta_weight=target_weight - current_weight,
                current_notional=current_notional,
                target_notional=target_notional,
                delta_notional=delta_notional,
                side="buy" if delta_notional > 0 else "sell",
                qty_estimate=qty_estimate,
            )
        )

    intents.sort(key=lambda item: abs(item.delta_notional), reverse=True)
    return intents


def validate_turnover(
    intents: Iterable[TradeIntent],
    *,
    account_equity: float,
    max_turnover: float,
) -> None:
    if account_equity <= 0:
        raise ValueError("account_equity must be positive")
    if max_turnover <= 0:
        raise ValueError("max_turnover must be positive")

    turnover = sum(abs(item.delta_notional) for item in intents) / account_equity
    if turnover > max_turnover + 1e-12:
        raise ValueError(
            f"rebalance turnover {turnover:.4f} exceeds max_turnover={max_turnover:.4f}"
        )


def intents_to_frame(intents: Iterable[TradeIntent]) -> pd.DataFrame:
    rows = [
        {
            "symbol": item.symbol,
            "side": item.side,
            "qty_estimate": round(item.qty_estimate, 6),
            "delta_notional": round(item.delta_notional, 2),
            "current_weight": round(item.current_weight, 6),
            "target_weight": round(item.target_weight, 6),
            "delta_weight": round(item.delta_weight, 6),
        }
        for item in intents
    ]
    return pd.DataFrame(
        rows,
        columns=[
            "symbol",
            "side",
            "qty_estimate",
            "delta_notional",
            "current_weight",
            "target_weight",
            "delta_weight",
        ],
    )
