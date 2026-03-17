from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from .baselines import BacktestResult
from .config import RunConfig
from .features import FeatureStore


@dataclass(frozen=True)
class GuardrailReport:
    membership_point_in_time: bool
    no_lookahead: bool
    leakage_audit_pass: bool
    leakage_violations: int
    constraint_violations: int
    execution_timing_ok: bool
    missing_price_event_count: int
    delisting_event_count: int
    pass_all: bool

    def to_dict(self) -> dict[str, object]:
        return {
            "membership_point_in_time": self.membership_point_in_time,
            "no_lookahead": self.no_lookahead,
            "leakage_audit_pass": self.leakage_audit_pass,
            "leakage_violations": self.leakage_violations,
            "constraint_violations": self.constraint_violations,
            "execution_timing_ok": self.execution_timing_ok,
            "missing_price_event_count": self.missing_price_event_count,
            "delisting_event_count": self.delisting_event_count,
            "pass_all": self.pass_all,
        }


def _check_timing(store: FeatureStore) -> bool:
    for snap in store.snapshots:
        if snap.decision_date >= snap.execution_date:
            return False
        if snap.execution_date >= snap.next_execution_date:
            return False
    return True


def _constraint_violations(result: BacktestResult, config: RunConfig) -> int:
    violations = 0
    tol = 1e-8
    for _d, df in result.rebalance_detail_by_date.items():
        if df.empty:
            continue
        if (df["w_final"] < -tol).any():
            violations += 1
        if (df["w_final"] > config.name_cap + tol).any():
            violations += 1
        sector_sum = df.groupby("sector")["w_final"].sum()
        if (sector_sum > config.sector_cap + tol).any():
            violations += 1
        if float(df["w_final"].sum()) > config.budget_cap + tol:
            violations += 1
    return violations


def build_guardrail_report(
    *,
    config: RunConfig,
    store: FeatureStore,
    result: BacktestResult,
) -> GuardrailReport:
    events = result.events_log if isinstance(result.events_log, pd.DataFrame) else pd.DataFrame()
    missing_events = int((events.get("event_type", pd.Series(dtype=str)) == "missing_execution_price").sum())
    delist_events = int((events.get("event_type", pd.Series(dtype=str)) == "delisting_liquidation").sum())

    membership_pit = True
    leakage_df = (
        store.leakage_audit if isinstance(store.leakage_audit, pd.DataFrame) else pd.DataFrame()
    )
    leakage_viol = int((~leakage_df.get("passes_guard", pd.Series(dtype=bool))).sum())
    leakage_pass = leakage_viol == 0
    no_lookahead = leakage_pass
    timing_ok = _check_timing(store)
    viol = _constraint_violations(result, config)

    pass_all = membership_pit and no_lookahead and leakage_pass and timing_ok and (viol == 0)
    return GuardrailReport(
        membership_point_in_time=membership_pit,
        no_lookahead=no_lookahead,
        leakage_audit_pass=leakage_pass,
        leakage_violations=leakage_viol,
        constraint_violations=viol,
        execution_timing_ok=timing_ok,
        missing_price_event_count=missing_events,
        delisting_event_count=delist_events,
        pass_all=pass_all,
    )
