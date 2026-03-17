"""Fundamental and analyst revision features from Compustat + IBES data.

Computes cross-sectionally z-scored features:
  - From Compustat: P/B, P/E, ROE, debt/equity, earnings yield, asset growth
  - From IBES: revision momentum (1M, 3M), analyst dispersion, coverage change

All features are forward-filled from quarterly to daily, winsorized at 1/99
percentile, and z-scored within each cross-section.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def _winsorize(s: pd.Series, lower: float = 0.01, upper: float = 0.99) -> pd.Series:
    lo = s.quantile(lower)
    hi = s.quantile(upper)
    return s.clip(lower=lo, upper=hi)


def _cross_sectional_zscore(s: pd.Series) -> pd.Series:
    std = s.std(ddof=1)
    if std < 1e-12:
        return pd.Series(0.0, index=s.index)
    return (s - s.mean()) / std


def compute_compustat_features(
    fundamentals: pd.DataFrame,
    prices: pd.DataFrame,
    as_of_date: pd.Timestamp,
) -> pd.DataFrame:
    """Compute fundamental features from Compustat quarterly data.

    Args:
        fundamentals: DataFrame with columns [permno, date, eps, revenue, book_equity,
                       total_assets, total_liabilities, net_income, ebitda, shares_outstanding]
        prices: DataFrame with columns [date, permno, adj_close] (daily)
        as_of_date: compute features as of this date (forward-fill quarterly to this point)

    Returns:
        DataFrame indexed by permno with fundamental feature columns.
    """
    if fundamentals.empty:
        return pd.DataFrame()

    fund = fundamentals.copy()
    fund["date"] = pd.to_datetime(fund["date"])
    # Only use data available on or before as_of_date (no lookahead)
    fund = fund[fund["date"] <= as_of_date].sort_values(["permno", "date"])

    # Get most recent quarter per permno (forward-fill)
    latest = fund.groupby("permno").last().reset_index()

    if latest.empty:
        return pd.DataFrame()

    # Get latest price per permno for market cap computation
    px = prices.copy()
    px["date"] = pd.to_datetime(px["date"])
    px = px[px["date"] <= as_of_date].sort_values(["permno", "date"])
    latest_price = px.groupby("permno")["adj_close"].last()

    # Merge price into fundamentals
    latest = latest.set_index("permno")
    latest["last_price"] = latest_price

    # Market cap = price * shares_outstanding (Compustat cshoq is in millions)
    latest["market_cap"] = latest["last_price"] * latest["shares_outstanding"] * 1e6

    # --- Value factors ---
    # P/B = market_cap / book_equity
    latest["pb_ratio"] = latest["market_cap"] / latest["book_equity"].replace(0, np.nan)

    # TTM EPS (sum of last 4 quarters)
    ttm = fund.groupby("permno").apply(
        lambda g: g.tail(4)[["eps", "net_income", "revenue", "total_assets"]].sum(),
        include_groups=False,
    )
    latest["ttm_eps"] = ttm["eps"]
    latest["ttm_net_income"] = ttm["net_income"]
    latest["ttm_revenue"] = ttm["revenue"]

    # P/E = market_cap / (ttm_eps * shares_outstanding * 1e6)
    ttm_earnings = latest["ttm_eps"] * latest["shares_outstanding"] * 1e6
    latest["pe_ratio"] = latest["market_cap"] / ttm_earnings.replace(0, np.nan)

    # Earnings yield = inverse of P/E
    latest["earnings_yield"] = ttm_earnings / latest["market_cap"].replace(0, np.nan)

    # --- Quality factors ---
    # ROE = ttm_net_income / book_equity
    latest["roe"] = latest["ttm_net_income"] / latest["book_equity"].replace(0, np.nan)

    # --- Leverage ---
    # Debt/equity = total_liabilities / book_equity
    latest["debt_equity"] = latest["total_liabilities"] / latest["book_equity"].replace(0, np.nan)

    # --- Asset growth (YoY) ---
    # Get total_assets from ~4 quarters ago
    assets_prev = fund.groupby("permno").apply(
        lambda g: g["total_assets"].iloc[-5] if len(g) >= 5 else np.nan,
        include_groups=False,
    )
    latest["asset_growth"] = (latest["total_assets"] / assets_prev.replace(0, np.nan)) - 1.0

    # Select and z-score features
    feature_cols = ["pb_ratio", "pe_ratio", "earnings_yield", "roe", "debt_equity", "asset_growth"]
    result = latest[feature_cols].copy()

    for col in feature_cols:
        valid = result[col].notna()
        if valid.sum() > 2:
            result.loc[valid, col] = _winsorize(result.loc[valid, col])
            result.loc[valid, col] = _cross_sectional_zscore(result.loc[valid, col])

    return result.reset_index()


def compute_ibes_features(
    ibes: pd.DataFrame,
    as_of_date: pd.Timestamp,
) -> pd.DataFrame:
    """Compute analyst revision features from IBES data.

    Args:
        ibes: DataFrame with columns [permno, date, eps_mean_est, eps_median_est,
              num_analysts, eps_dispersion, fiscal_period_end]
        as_of_date: compute features as of this date

    Returns:
        DataFrame indexed by permno with IBES feature columns.
    """
    if ibes.empty:
        return pd.DataFrame()

    df = ibes.copy()
    df["date"] = pd.to_datetime(df["date"])
    df = df[df["date"] <= as_of_date].sort_values(["permno", "date"])

    if df.empty:
        return pd.DataFrame()

    results = []
    for permno, grp in df.groupby("permno"):
        if grp.empty:
            continue
        latest = grp.iloc[-1]
        row = {"permno": int(permno)}

        # Current estimate
        current_est = latest["eps_mean_est"]

        # Revision momentum 1M: change in eps_mean_est over past 30 days
        cutoff_1m = as_of_date - pd.Timedelta(days=30)
        past_1m = grp[grp["date"] <= cutoff_1m]
        if not past_1m.empty and not np.isnan(current_est):
            row["revision_1m"] = float(current_est - past_1m.iloc[-1]["eps_mean_est"])
        else:
            row["revision_1m"] = np.nan

        # Revision momentum 3M: change over past 90 days
        cutoff_3m = as_of_date - pd.Timedelta(days=90)
        past_3m = grp[grp["date"] <= cutoff_3m]
        if not past_3m.empty and not np.isnan(current_est):
            row["revision_3m"] = float(current_est - past_3m.iloc[-1]["eps_mean_est"])
        else:
            row["revision_3m"] = np.nan

        # Analyst dispersion: eps_dispersion / abs(eps_mean_est)
        if not np.isnan(latest["eps_dispersion"]) and abs(current_est) > 1e-8:
            row["analyst_dispersion"] = float(latest["eps_dispersion"] / abs(current_est))
        else:
            row["analyst_dispersion"] = np.nan

        # Num analysts change: current vs 3M ago
        if not past_3m.empty:
            row["coverage_change"] = float(latest["num_analysts"] - past_3m.iloc[-1]["num_analysts"])
        else:
            row["coverage_change"] = np.nan

        results.append(row)

    if not results:
        return pd.DataFrame()

    result = pd.DataFrame(results)

    # Cross-sectional winsorize + z-score
    feature_cols = ["revision_1m", "revision_3m", "analyst_dispersion", "coverage_change"]
    for col in feature_cols:
        if col in result.columns:
            valid = result[col].notna()
            if valid.sum() > 2:
                result.loc[valid, col] = _winsorize(result.loc[valid, col])
                result.loc[valid, col] = _cross_sectional_zscore(result.loc[valid, col])

    return result
