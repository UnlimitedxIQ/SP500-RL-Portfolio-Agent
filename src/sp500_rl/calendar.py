from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd


@dataclass(frozen=True)
class RebalanceDecision:
    decision_date: pd.Timestamp
    execution_date: pd.Timestamp
    next_execution_date: pd.Timestamp
    label: str
    feature_refresh: bool = True


# Backward-compatible alias
MonthlyDecision = RebalanceDecision


def build_daily_schedule(
    trading_dates: pd.Series,
    feature_refresh_day: int = 0,
    feature_refresh_freq: str = "weekly",
) -> list[RebalanceDecision]:
    """
    Build one RebalanceDecision per trading day.

    - decision  = close of day T
    - execution = open of day T+1
    - next_execution = open of day T+2
    - feature_refresh = True on the first day and whenever
      decision_date.dayofweek == feature_refresh_day (Monday=0 by default),
      or every day when feature_refresh_freq == "daily".
    """
    dates = (
        pd.to_datetime(trading_dates)
        .dropna()
        .drop_duplicates()
        .sort_values()
        .reset_index(drop=True)
    )
    if len(dates) < 3:
        return []

    out: list[RebalanceDecision] = []
    for i in range(len(dates) - 2):
        decision_date = pd.Timestamp(dates.iloc[i]).normalize()
        execution_date = pd.Timestamp(dates.iloc[i + 1]).normalize()
        next_execution_date = pd.Timestamp(dates.iloc[i + 2]).normalize()
        if feature_refresh_freq == "daily":
            refresh = True
        else:
            refresh = (i == 0) or (decision_date.dayofweek == feature_refresh_day)
        out.append(
            RebalanceDecision(
                decision_date=decision_date,
                execution_date=execution_date,
                next_execution_date=next_execution_date,
                label=str(decision_date.date()),
                feature_refresh=refresh,
            )
        )
    return out


def build_monthly_schedule(trading_dates: pd.Series) -> list[RebalanceDecision]:
    """
    PRD 2.1 timing:
    - decision: last trading day of month m-1
    - execution: first trading day of month m
    - return interval: execution m -> execution m+1
    """
    dates = pd.to_datetime(trading_dates).dropna().drop_duplicates().sort_values().reset_index(drop=True)
    if dates.empty:
        return []

    df = pd.DataFrame({"date": dates})
    df["ym"] = df["date"].dt.to_period("M")
    first_by_month = df.groupby("ym", sort=True)["date"].min()
    last_by_month = df.groupby("ym", sort=True)["date"].max()
    months = sorted(first_by_month.index.tolist())

    out: list[RebalanceDecision] = []
    for i in range(1, len(months) - 1):
        m_prev = months[i - 1]
        m_curr = months[i]
        m_next = months[i + 1]
        decision_date = pd.Timestamp(last_by_month[m_prev]).normalize()
        execution_date = pd.Timestamp(first_by_month[m_curr]).normalize()
        next_execution_date = pd.Timestamp(first_by_month[m_next]).normalize()
        out.append(
            RebalanceDecision(
                decision_date=decision_date,
                execution_date=execution_date,
                next_execution_date=next_execution_date,
                label=str(m_curr),
                feature_refresh=True,
            )
        )
    return out
