from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd

from .features import FeatureSnapshot
from .reward import RewardState
from .simulator import Simulator


@dataclass
class BacktestResult:
    strategy_name: str
    returns_monthly: pd.DataFrame
    weights_monthly: pd.DataFrame
    projection_log: pd.DataFrame
    events_log: pd.DataFrame
    rebalance_detail_by_date: dict[str, pd.DataFrame]


Selector = Callable[[FeatureSnapshot], tuple[list[int], dict[int, float] | None, dict[int, float] | None]]


def _run_with_selector(
    strategy_name: str,
    simulator: Simulator,
    snapshots: list[FeatureSnapshot],
    selector: Selector,
    cost_rate: float | None = None,
) -> BacktestResult:
    state = simulator.initial_state()
    rows_returns: list[dict[str, float | str]] = []
    rows_weights: list[dict[str, float | str | int]] = []
    rows_proj: list[dict[str, float | str | int]] = []
    rows_events: list[dict[str, str | int]] = []
    rebalance_details: dict[str, pd.DataFrame] = {}

    for snap in snapshots:
        selected, raw_map, score_map = selector(snap)
        out, state = simulator.step_with_selected(
            snapshot=snap,
            selected_permnos=selected,
            raw_weight_by_permno=raw_map,
            score_by_permno=score_map,
            state=state,
            cost_rate=cost_rate,
        )
        d = str(snap.execution_date.date())
        rows_returns.append(
            {
                "date": d,
                "port_ret": out.port_ret,
                "bench_ret": out.bench_ret,
                "active_ret": out.active_ret,
                "turnover": out.turnover,
                "cost": out.cost,
                "equity_port": state.reward_state.equity_port,
                "equity_bench": state.reward_state.equity_bench,
            }
        )
        for permno, weight in out.weights.items():
            rows_weights.append({"date": d, "permno": int(permno), "weight": float(weight)})

        rows_proj.append(
            {
                "date": d,
                "name_clips": out.projection_log.name_clips,
                "sector_clips": out.projection_log.sector_clips,
                "clipped_mass_name": out.projection_log.clipped_mass_name,
                "clipped_mass_sector": out.projection_log.clipped_mass_sector,
                "cash_weight": out.projection_log.cash_weight,
                "max_iters_hit": out.projection_log.max_iters_hit,
            }
        )

        for event in out.events:
            rows_events.append(
                {
                    "date": event["date"],
                    "permno": int(event["permno"]),
                    "event_type": str(event["event_type"]),
                    "details_json": str(event["details_json"]),
                }
            )
        rebalance_details[d] = out.rebalance_detail

    returns_df = pd.DataFrame(rows_returns)
    weights_df = pd.DataFrame(rows_weights, columns=["date", "permno", "weight"])
    proj_df = pd.DataFrame(rows_proj)
    events_df = pd.DataFrame(rows_events, columns=["date", "permno", "event_type", "details_json"])

    return BacktestResult(
        strategy_name=strategy_name,
        returns_monthly=returns_df,
        weights_monthly=weights_df,
        projection_log=proj_df,
        events_log=events_df,
        rebalance_detail_by_date=rebalance_details,
    )


def _topk_from_series(values: pd.Series, k: int, ascending: bool = False) -> list[int]:
    ranked = values.sort_values(ascending=ascending)
    return ranked.head(k).index.astype(int).tolist()


def selector_equal_weight_eligible(snapshot: FeatureSnapshot) -> tuple[list[int], dict[int, float], None]:
    real_permnos = [int(x) for x in snapshot.permnos[: snapshot.eligible_count]]
    n = len(real_permnos)
    if n == 0:
        return [], {}, None
    raw = {p: 1.0 / n for p in real_permnos}
    return real_permnos, raw, None


def selector_momentum_12_1_topk(snapshot: FeatureSnapshot, k: int) -> tuple[list[int], None, dict[int, float]]:
    df = snapshot.detail_df.set_index("permno")
    momentum_12_1 = (1.0 + df["ret_12m"]) / (1.0 + df["ret_1m"]) - 1.0
    selected = _topk_from_series(momentum_12_1, k=k, ascending=False)
    score_map = momentum_12_1.astype(float).to_dict()
    return selected, None, score_map


def selector_low_vol_topk(snapshot: FeatureSnapshot, k: int) -> tuple[list[int], None, dict[int, float]]:
    df = snapshot.detail_df.set_index("permno")
    selected = _topk_from_series(df["vol_6m"], k=k, ascending=True)
    score_map = (-df["vol_6m"]).astype(float).to_dict()
    return selected, None, score_map


def selector_mom_vol_filter(snapshot: FeatureSnapshot) -> tuple[list[int], None, dict[int, float]]:
    df = snapshot.detail_df.set_index("permno").copy()
    df["mom_12_1"] = (1.0 + df["ret_12m"]) / (1.0 + df["ret_1m"]) - 1.0
    top100 = df.sort_values("mom_12_1", ascending=False).head(100)
    top50 = top100.sort_values("vol_6m", ascending=True).head(50)
    selected = top50.index.astype(int).tolist()
    score_map = top50["mom_12_1"].astype(float).to_dict()
    return selected, None, score_map


def run_baseline_equal_weight(simulator: Simulator, snaps: list[FeatureSnapshot]) -> BacktestResult:
    return _run_with_selector(
        strategy_name="equal_weight_eligible",
        simulator=simulator,
        snapshots=snaps,
        selector=selector_equal_weight_eligible,
    )


def run_baseline_momentum_topk(
    simulator: Simulator, snaps: list[FeatureSnapshot], k: int
) -> BacktestResult:
    return _run_with_selector(
        strategy_name="momentum_12_1_topk",
        simulator=simulator,
        snapshots=snaps,
        selector=lambda s: selector_momentum_12_1_topk(s, k=k),
    )


def run_baseline_low_vol_topk(
    simulator: Simulator, snaps: list[FeatureSnapshot], k: int
) -> BacktestResult:
    return _run_with_selector(
        strategy_name="low_vol_topk",
        simulator=simulator,
        snapshots=snaps,
        selector=lambda s: selector_low_vol_topk(s, k=k),
    )


def run_baseline_mom_vol_filter(simulator: Simulator, snaps: list[FeatureSnapshot]) -> BacktestResult:
    return _run_with_selector(
        strategy_name="momentum_plus_vol_filter",
        simulator=simulator,
        snapshots=snaps,
        selector=selector_mom_vol_filter,
    )


def run_benchmark_only(simulator: Simulator, snaps: list[FeatureSnapshot]) -> BacktestResult:
    reward_state = RewardState()
    rows = []
    for snap in snaps:
        b = simulator._bench_return(snap.execution_date, snap.next_execution_date)  # noqa: SLF001
        reward_state.equity_port *= 1.0 + b
        reward_state.equity_bench *= 1.0 + b
        rows.append(
            {
                "date": str(snap.execution_date.date()),
                "port_ret": b,
                "bench_ret": b,
                "active_ret": 0.0,
                "turnover": 0.0,
                "cost": 0.0,
                "equity_port": reward_state.equity_port,
                "equity_bench": reward_state.equity_bench,
            }
        )
    returns = pd.DataFrame(rows)
    return BacktestResult(
        strategy_name="benchmark_spy",
        returns_monthly=returns,
        weights_monthly=pd.DataFrame(columns=["date", "permno", "weight"]),
        projection_log=pd.DataFrame(
            columns=[
                "date",
                "name_clips",
                "sector_clips",
                "clipped_mass_name",
                "clipped_mass_sector",
                "cash_weight",
                "max_iters_hit",
            ]
        ),
        events_log=pd.DataFrame(columns=["date", "permno", "event_type", "details_json"]),
        rebalance_detail_by_date={},
    )
