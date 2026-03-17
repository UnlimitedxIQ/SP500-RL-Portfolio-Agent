from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from ..constants import GICS_11


@dataclass(frozen=True)
class DataBundle:
    membership: pd.DataFrame
    prices: pd.DataFrame
    sectors: pd.DataFrame
    benchmark: pd.DataFrame
    data_version_id: str
    fundamentals: pd.DataFrame | None = None  # optional: static market cap, EBITDA, etc.
    macro: pd.DataFrame | None = None  # optional: VIX, yields, yield spread (daily)
    fundamentals_quarterly: pd.DataFrame | None = None  # optional: per-stock quarterly financials
    ibes_estimates: pd.DataFrame | None = None  # optional: IBES analyst EPS estimates


def _ensure_columns(df: pd.DataFrame, required: list[str], table_name: str) -> None:
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"{table_name} missing required columns: {missing}")


def _coerce_date(df: pd.DataFrame, column: str) -> pd.Series:
    out = pd.to_datetime(df[column], errors="raise").dt.normalize()
    return out


def validate_membership(df: pd.DataFrame) -> pd.DataFrame:
    _ensure_columns(df, ["permno", "start_date", "end_date"], "membership_intervals")
    out = df.copy()
    out["permno"] = out["permno"].astype("int64")
    out["start_date"] = _coerce_date(out, "start_date")
    out["end_date"] = _coerce_date(out, "end_date")
    bad = out[out["start_date"] > out["end_date"]]
    if not bad.empty:
        raise ValueError("membership_intervals has start_date > end_date")
    return out


def validate_prices(df: pd.DataFrame) -> pd.DataFrame:
    _ensure_columns(df, ["date", "permno", "adj_close", "volume"], "prices_daily")
    out = df.copy()
    out["date"] = _coerce_date(out, "date")
    out["permno"] = out["permno"].astype("int64")
    out["adj_close"] = out["adj_close"].astype("float64")
    out["volume"] = out["volume"].astype("float64")
    dupes = out.duplicated(["date", "permno"])
    if dupes.any():
        raise ValueError("prices_daily has duplicate (date, permno) rows")
    return out


def validate_sectors(df: pd.DataFrame) -> pd.DataFrame:
    _ensure_columns(df, ["permno", "sector"], "sectors")
    out = df.copy()
    out["permno"] = out["permno"].astype("int64")
    out["sector"] = out["sector"].fillna("Unknown").astype(str)
    out.loc[~out["sector"].isin(GICS_11), "sector"] = "Unknown"
    return out


def validate_macro(df: pd.DataFrame) -> pd.DataFrame:
    _ensure_columns(df, ["date"], "macro_daily")
    out = df.copy()
    out["date"] = _coerce_date(out, "date")
    for col in ["vix", "vix_z", "yield_10y", "yield_3m", "yield_spread", "yield_spread_chg_3m"]:
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce").fillna(0.0)
    out = out.sort_values("date").drop_duplicates(subset=["date"], keep="last").reset_index(drop=True)
    return out


def validate_fundamentals_quarterly(df: pd.DataFrame) -> pd.DataFrame:
    _ensure_columns(df, ["permno", "quarter_date"], "fundamentals_quarterly")
    out = df.copy()
    out["permno"] = out["permno"].astype("int64")
    out["quarter_date"] = _coerce_date(out, "quarter_date")
    for col in ["net_income", "revenue", "shares_outstanding", "profit_margin",
                "debt_to_equity", "ttm_net_income", "ttm_revenue", "total_debt",
                "stockholder_equity"]:
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce")
    return out


def validate_fundamentals(df: pd.DataFrame) -> pd.DataFrame:
    _ensure_columns(df, ["permno", "market_cap"], "fundamentals_static")
    out = df.copy()
    out["permno"] = out["permno"].astype("int64")
    out["market_cap"] = pd.to_numeric(out["market_cap"], errors="coerce")
    for col in ["ebitda", "revenue_growth", "index_weight", "log_market_cap"]:
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce")
    return out


def validate_benchmark(df: pd.DataFrame) -> pd.DataFrame:
    _ensure_columns(df, ["date", "spy_adj_close"], "benchmark_daily")
    out = df.copy()
    out["date"] = _coerce_date(out, "date")
    out["spy_adj_close"] = out["spy_adj_close"].astype("float64")
    if out.duplicated(["date"]).any():
        raise ValueError("benchmark_daily has duplicate date rows")
    out = out.sort_values("date").reset_index(drop=True)
    return out
