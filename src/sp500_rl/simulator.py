from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from .config import RunConfig
from .constants import PRD
from .data.schemas import DataBundle
from .features import FeatureSnapshot, FeatureStore
from .projection import ProjectionLog, ProjectionResult, project_weights
from .reward import RewardComponents, RewardState, compute_reward


@dataclass
class EpisodeState:
    prev_weights_arr: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float32))
    prev_prev_weights_arr: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float32))
    holding_age_arr: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int16))
    active_mask: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=bool))
    prev_cash: float = 1.0
    reward_state: RewardState = field(default_factory=RewardState)

    def ensure_size(self, universe_size: int) -> None:
        if self.prev_weights_arr.size == universe_size:
            return
        self.prev_weights_arr = np.zeros(universe_size, dtype=np.float32)
        self.prev_prev_weights_arr = np.zeros(universe_size, dtype=np.float32)
        self.holding_age_arr = np.zeros(universe_size, dtype=np.int16)
        self.active_mask = np.zeros(universe_size, dtype=bool)
        self.prev_cash = 1.0
        self.reward_state = RewardState()


@dataclass
class SimStepOutput:
    date: pd.Timestamp
    reward_components: RewardComponents
    port_ret: float
    bench_ret: float
    active_ret: float
    turnover: float
    cost: float
    cash_weight: float
    weights: dict[int, float]
    projection_log: ProjectionLog
    events: list[dict[str, Any]]
    rebalance_detail: pd.DataFrame


@dataclass(frozen=True)
class SnapshotIntervalCache:
    asset_returns: np.ndarray
    delist_flags: np.ndarray
    event_meta: tuple[dict[str, Any] | None, ...]


class Simulator:
    def __init__(self, data: DataBundle, features: FeatureStore, config: RunConfig):
        self.data = data
        self.features = features
        self.config = config

        self._benchmark = data.benchmark.sort_values("date").set_index("date")
        self._price_groups: dict[int, pd.DataFrame] = {}
        for permno, grp in data.prices.sort_values(["permno", "date"]).groupby("permno", sort=False):
            self._price_groups[int(permno)] = grp.set_index("date").sort_index()

        universe_permnos = pd.Index(
            sorted(set(data.membership["permno"].astype(int).tolist()) | set(data.prices["permno"].astype(int).tolist()))
        )
        self.universe_permnos = universe_permnos.to_numpy(dtype=np.int64)
        self.universe_size = int(len(self.universe_permnos))
        self._permno_to_universe_idx = {int(permno): idx for idx, permno in enumerate(self.universe_permnos)}
        self._snapshot_universe_idx_cache: dict[int, np.ndarray] = {}
        self._snapshot_local_idx_cache: dict[int, dict[int, int]] = {}
        self._snapshot_interval_cache: dict[int, SnapshotIntervalCache] = {}
        self._bench_return_cache: dict[tuple[pd.Timestamp, pd.Timestamp], float] = {}

    def initial_state(self) -> EpisodeState:
        state = EpisodeState()
        state.ensure_size(self.universe_size)
        return state

    def ensure_state(self, state: EpisodeState) -> EpisodeState:
        state.ensure_size(self.universe_size)
        return state

    def _price_for_mode(self, price_df: pd.DataFrame, date: pd.Timestamp) -> float | None:
        if date not in price_df.index:
            return None
        row = price_df.loc[date]
        if self.config.execution_price_mode == "vwap_proxy":
            need = ["adj_open", "adj_high", "adj_low", "adj_close"]
            if all(c in price_df.columns for c in need):
                vals = [float(row[c]) for c in need]
                if all(v > 0 for v in vals):
                    return float(sum(vals) / 4.0)
        close = float(row["adj_close"])
        return close if close > 0 else None

    def _bench_return(self, execution_date: pd.Timestamp, next_execution_date: pd.Timestamp) -> float:
        key = (execution_date, next_execution_date)
        cached = self._bench_return_cache.get(key)
        if cached is not None:
            return cached
        b = self._benchmark
        if execution_date not in b.index or next_execution_date not in b.index:
            self._bench_return_cache[key] = 0.0
            return 0.0
        p0 = float(b.loc[execution_date, "spy_adj_close"])
        p1 = float(b.loc[next_execution_date, "spy_adj_close"])
        if p0 <= 0:
            self._bench_return_cache[key] = 0.0
            return 0.0
        out = p1 / p0 - 1.0
        self._bench_return_cache[key] = out
        return out

    def _asset_interval_metadata(
        self,
        permno: int,
        execution_date: pd.Timestamp,
        next_execution_date: pd.Timestamp,
    ) -> tuple[float, float, dict[str, Any] | None]:
        price_df = self._price_groups.get(int(permno))
        if price_df is None or execution_date not in price_df.index:
            event = {
                "date": str(execution_date.date()),
                "permno": int(permno),
                "event_type": "missing_execution_price",
            }
            return 0.0, 0.0, event

        exec_price = self._price_for_mode(price_df, execution_date)
        if exec_price is None:
            return 0.0, 0.0, None

        if next_execution_date in price_df.index:
            next_price = self._price_for_mode(price_df, next_execution_date)
            if next_price is None:
                return 0.0, 0.0, None
            return (next_price / exec_price - 1.0), 0.0, None

        interval = price_df.loc[
            (price_df.index >= execution_date) & (price_df.index <= next_execution_date), "adj_close"
        ].dropna()
        if interval.empty:
            last_price = exec_price
            last_date = execution_date
        else:
            last_price = float(interval.iloc[-1])
            last_date = pd.Timestamp(interval.index[-1]).normalize()
        ret = last_price / exec_price - 1.0
        event = {
            "date": str(next_execution_date.date()),
            "permno": int(permno),
            "event_type": "delisting_liquidation",
            "details_json": json.dumps(
                {
                    "execution_date": str(execution_date.date()),
                    "next_execution_date": str(next_execution_date.date()),
                    "last_available_date": str(last_date.date()),
                    "exec_price": exec_price,
                    "liquidation_price": last_price,
                    "return": ret,
                    "penalty": self.config.delist_penalty_rate,
                }
            ),
        }
        return ret, 1.0, event

    def _snapshot_key(self, snapshot: FeatureSnapshot) -> int:
        return id(snapshot)

    def snapshot_universe_idx(self, snapshot: FeatureSnapshot) -> np.ndarray:
        key = self._snapshot_key(snapshot)
        cached = self._snapshot_universe_idx_cache.get(key)
        if cached is not None:
            return cached
        out = np.full(len(snapshot.permnos), -1, dtype=np.int32)
        for idx, permno in enumerate(snapshot.permnos):
            if permno < 0:
                continue
            out[idx] = self._permno_to_universe_idx.get(int(permno), -1)
        self._snapshot_universe_idx_cache[key] = out
        return out

    def snapshot_local_idx_map(self, snapshot: FeatureSnapshot) -> dict[int, int]:
        key = self._snapshot_key(snapshot)
        cached = self._snapshot_local_idx_cache.get(key)
        if cached is not None:
            return cached
        real_n = int(snapshot.eligible_count)
        out = {int(snapshot.permnos[idx]): idx for idx in range(real_n) if int(snapshot.permnos[idx]) >= 0}
        self._snapshot_local_idx_cache[key] = out
        return out

    def snapshot_interval_cache(self, snapshot: FeatureSnapshot) -> SnapshotIntervalCache:
        key = self._snapshot_key(snapshot)
        cached = self._snapshot_interval_cache.get(key)
        if cached is not None:
            return cached

        real_n = int(snapshot.eligible_count)
        asset_returns = np.zeros(real_n, dtype=np.float32)
        delist_flags = np.zeros(real_n, dtype=np.float32)
        event_meta: list[dict[str, Any] | None] = [None] * real_n
        for idx in range(real_n):
            permno = int(snapshot.permnos[idx])
            ret, delist_flag, meta = self._asset_interval_metadata(
                permno=permno,
                execution_date=snapshot.execution_date,
                next_execution_date=snapshot.next_execution_date,
            )
            asset_returns[idx] = float(ret)
            delist_flags[idx] = float(delist_flag)
            event_meta[idx] = meta

        cache = SnapshotIntervalCache(
            asset_returns=asset_returns,
            delist_flags=delist_flags,
            event_meta=tuple(event_meta),
        )
        self._snapshot_interval_cache[key] = cache
        return cache

    def position_state_features(self, snapshot: FeatureSnapshot, state: EpisodeState) -> np.ndarray:
        state = self.ensure_state(state)
        out = np.zeros((len(snapshot.permnos), 4), dtype=np.float32)
        universe_idx = self.snapshot_universe_idx(snapshot)
        valid = universe_idx >= 0
        if not np.any(valid):
            return out
        idx = universe_idx[valid]
        prev = state.prev_weights_arr[idx]
        prev_prev = state.prev_prev_weights_arr[idx]
        ages = np.minimum(state.holding_age_arr[idx], 12).astype(np.float32)
        out[valid, 0] = prev
        out[valid, 1] = prev - prev_prev
        out[valid, 2] = (prev > 0).astype(np.float32)
        out[valid, 3] = ages
        return out

    def _make_raw_weights(
        self,
        snapshot: FeatureSnapshot,
        selected_permnos: list[int],
        raw_weight_by_permno: dict[int, float] | None = None,
        selected_indices: np.ndarray | list[int] | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        real_n = int(snapshot.eligible_count)
        permnos_real = snapshot.permnos[:real_n]
        raw = np.zeros(real_n, dtype=np.float64)
        if real_n == 0:
            return raw, permnos_real, np.zeros(0, dtype=np.int64)

        local_idx: np.ndarray
        if selected_indices is not None:
            local_idx = np.asarray(selected_indices, dtype=np.int64)
            local_idx = local_idx[(local_idx >= 0) & (local_idx < real_n)]
        else:
            local_map = self.snapshot_local_idx_map(snapshot)
            local_idx = np.asarray(
                [local_map[p] for p in selected_permnos if int(p) in local_map],
                dtype=np.int64,
            )

        if raw_weight_by_permno is not None:
            for i, p in enumerate(permnos_real):
                raw[i] = float(max(0.0, raw_weight_by_permno.get(int(p), 0.0)))
            local_idx = np.flatnonzero(raw > self.config.projection_tol).astype(np.int64)
        elif local_idx.size > 0:
            raw[local_idx] = 1.0 / float(self.config.k_select)

        return raw, permnos_real, local_idx

    def _project(self, snapshot: FeatureSnapshot, raw: np.ndarray) -> ProjectionResult:
        real_n = int(snapshot.eligible_count)
        sectors_real = snapshot.sectors[:real_n]
        total = float(raw.sum())
        if real_n == 0:
            return ProjectionResult(
                weights=np.zeros(0, dtype=np.float64),
                cash_weight=float(self.config.budget_cap),
                log=ProjectionLog(
                    name_clips=0,
                    sector_clips=0,
                    clipped_mass_name=0.0,
                    clipped_mass_sector=0.0,
                    cash_weight=float(self.config.budget_cap),
                    max_iters_hit=0,
                ),
            )
        if total <= self.config.budget_cap + self.config.projection_tol and np.all(raw <= self.config.name_cap + self.config.projection_tol):
            violating = False
            for sector in np.unique(sectors_real):
                if float(raw[sectors_real == sector].sum()) > self.config.sector_cap + self.config.projection_tol:
                    violating = True
                    break
            if not violating:
                cash = max(0.0, self.config.budget_cap - total)
                return ProjectionResult(
                    weights=raw.astype(np.float64, copy=True),
                    cash_weight=float(cash),
                    log=ProjectionLog(
                        name_clips=0,
                        sector_clips=0,
                        clipped_mass_name=0.0,
                        clipped_mass_sector=0.0,
                        cash_weight=float(cash),
                        max_iters_hit=0,
                    ),
                )
        return project_weights(
            raw_weights=raw,
            sectors=sectors_real,
            name_cap=self.config.name_cap,
            sector_cap=self.config.sector_cap,
            budget_cap=self.config.budget_cap,
            max_iters=self.config.projection_max_iters,
            tol=self.config.projection_tol,
        )

    def _event_from_meta(self, meta: dict[str, Any] | None, weight: float) -> dict[str, Any] | None:
        if meta is None:
            return None
        if meta["event_type"] == "missing_execution_price":
            return {
                "date": meta["date"],
                "permno": int(meta["permno"]),
                "event_type": "missing_execution_price",
                "details_json": json.dumps({"weight": float(weight)}),
            }
        return dict(meta)

    def step_with_selected(
        self,
        snapshot: FeatureSnapshot,
        selected_permnos: list[int],
        state: EpisodeState,
        score_by_permno: dict[int, float] | None = None,
        raw_weight_by_permno: dict[int, float] | None = None,
        cost_rate: float | None = None,
        collect_detail: bool = True,
        selected_indices: np.ndarray | list[int] | None = None,
    ) -> tuple[SimStepOutput, EpisodeState]:
        state = self.ensure_state(state)
        raw, permnos_real, selected_local_idx = self._make_raw_weights(
            snapshot,
            selected_permnos,
            raw_weight_by_permno=raw_weight_by_permno,
            selected_indices=selected_indices,
        )
        proj = self._project(snapshot, raw)
        final_local_idx = np.flatnonzero(proj.weights > self.config.projection_tol).astype(np.int64)
        universe_idx = self.snapshot_universe_idx(snapshot)[: int(snapshot.eligible_count)]

        current_weights_arr = np.zeros_like(state.prev_weights_arr)
        if final_local_idx.size > 0:
            current_weights_arr[universe_idx[final_local_idx]] = proj.weights[final_local_idx].astype(np.float32)
        union_mask = state.active_mask | (current_weights_arr > 0)
        l1 = float(np.abs(current_weights_arr[union_mask] - state.prev_weights_arr[union_mask]).sum())
        turnover = 0.5 * l1
        tx_cost = (self.config.cost_rate if cost_rate is None else cost_rate) * l1
        slippage_cost = self.config.slippage_rate * l1

        interval_cache = self.snapshot_interval_cache(snapshot)
        gross_ret = 0.0
        delist_pen = 0.0
        events: list[dict[str, Any]] = []
        if final_local_idx.size > 0:
            final_weights = proj.weights[final_local_idx]
            gross_ret = float(np.dot(final_weights, interval_cache.asset_returns[final_local_idx]))
            delist_pen = float(
                np.dot(final_weights, interval_cache.delist_flags[final_local_idx]) * self.config.delist_penalty_rate
            )
            if collect_detail:
                for local_idx in final_local_idx.tolist():
                    event = self._event_from_meta(interval_cache.event_meta[local_idx], float(proj.weights[local_idx]))
                    if event is not None:
                        events.append(event)

        port_ret = gross_ret - tx_cost - slippage_cost - delist_pen + float(proj.cash_weight) * PRD.CASH_RETURN
        bench_ret = self._bench_return(snapshot.execution_date, snapshot.next_execution_date)
        reward_components, reward_state_new = compute_reward(
            state=state.reward_state,
            port_ret=port_ret,
            bench_ret=bench_ret,
            turnover=turnover,
            ewma_beta=self.config.ewma_beta,
            lambda_tc=self.config.lambda_tc,
            lambda_te=self.config.lambda_te,
            lambda_dd=self.config.lambda_dd,
            cash_weight=float(proj.cash_weight),
            lambda_invest=self.config.lambda_invest,
        )

        weights: dict[int, float] = {
            int(permnos_real[idx]): float(proj.weights[idx]) for idx in final_local_idx.tolist()
        }
        cash_weight = float(proj.cash_weight)

        if collect_detail:
            detail_rows = []
            real_n = int(snapshot.eligible_count)
            selected_set = set(int(permnos_real[idx]) for idx in selected_local_idx.tolist())
            for idx in range(real_n):
                permno = int(permnos_real[idx])
                raw_w = float(raw[idx])
                final_w = float(proj.weights[idx])
                prev_w = float(state.prev_weights_arr[universe_idx[idx]])
                detail_rows.append(
                    {
                        "permno": permno,
                        "score": float(score_by_permno.get(permno, np.nan)) if score_by_permno is not None else np.nan,
                        "selected": int(permno in selected_set),
                        "w_raw": raw_w,
                        "w_final": final_w,
                        "sector": str(snapshot.sectors[idx]),
                        "clip_reason": "clipped" if final_w + 1e-12 < raw_w else "",
                        "delta_w": final_w - prev_w,
                    }
                )
            rebalance_detail = pd.DataFrame(detail_rows)
        else:
            rebalance_detail = pd.DataFrame()

        prev_weights_old = state.prev_weights_arr.copy()
        prev_age_old = state.holding_age_arr.copy()
        state.prev_prev_weights_arr[:] = prev_weights_old
        state.prev_weights_arr.fill(0.0)
        state.holding_age_arr.fill(0)
        state.active_mask.fill(False)
        if final_local_idx.size > 0:
            current_universe_idx = universe_idx[final_local_idx]
            state.prev_weights_arr[current_universe_idx] = proj.weights[final_local_idx].astype(np.float32)
            held_before = prev_weights_old[current_universe_idx] > 0
            state.holding_age_arr[current_universe_idx] = np.where(
                held_before,
                np.minimum(prev_age_old[current_universe_idx] + 1, 12),
                1,
            ).astype(np.int16)
            state.active_mask[current_universe_idx] = True
        state.prev_cash = cash_weight
        state.reward_state = reward_state_new

        out = SimStepOutput(
            date=snapshot.execution_date,
            reward_components=reward_components,
            port_ret=float(port_ret),
            bench_ret=float(bench_ret),
            active_ret=float(port_ret - bench_ret),
            turnover=float(turnover),
            cost=float(tx_cost + slippage_cost + delist_pen),
            cash_weight=cash_weight,
            weights=weights,
            projection_log=proj.log,
            events=events,
            rebalance_detail=rebalance_detail,
        )
        return out, state


MonthlySimulator = Simulator
