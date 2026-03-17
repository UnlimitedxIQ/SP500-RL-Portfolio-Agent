"""Download macro data and quarterly fundamentals from yfinance.

Produces two parquet files:
  - macro_daily.parquet: VIX, 10yr yield, 3mo yield, yield spread (daily)
  - fundamentals_quarterly.parquet: per-stock quarterly financials

The macro file is guaranteed gap-free after forward-fill on trading days.
The fundamentals file uses a 4-layer hole defense:
  1. yfinance quarterly data (forward-filled between quarters)
  2. Backward-fill earliest quarter for dates before coverage
  3. Static Kaggle fallback
  4. nan_to_num(0.5) at model input (handled downstream in features.py)
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf


# ---------------------------------------------------------------------------
# Macro data (index-level, shared across all stocks)
# ---------------------------------------------------------------------------
MACRO_TICKERS = {
    "^VIX": "vix",
    "^TNX": "yield_10y",   # 10-year Treasury yield (% * 10 in Yahoo)
    "^IRX": "yield_3m",    # 13-week T-bill rate
}


def pull_macro(
    out_dir: Path,
    start: str = "2004-01-01",
    end: str | None = None,
    benchmark_dates: pd.DatetimeIndex | None = None,
) -> pd.DataFrame:
    """Download VIX + Treasury yields, forward-fill, save to parquet."""
    frames: dict[str, pd.Series] = {}
    for ticker, col_name in MACRO_TICKERS.items():
        print(f"  [macro] Downloading {ticker} ({col_name})...")
        try:
            df = yf.download(ticker, start=start, end=end, progress=False, auto_adjust=True)
            if df.empty:
                print(f"  [WARN] No data for {ticker}")
                continue
            close = df["Close"].squeeze()
            if isinstance(close, pd.DataFrame):
                close = close.iloc[:, 0]
            close.index = pd.to_datetime(close.index).normalize()
            frames[col_name] = close.astype(float)
        except Exception as exc:
            print(f"  [WARN] Failed to download {ticker}: {exc}")

    if not frames:
        raise RuntimeError("Failed to download any macro data from yfinance")

    macro = pd.DataFrame(frames)
    macro.index.name = "date"

    # Yahoo reports ^TNX and ^IRX as yield * 10 (e.g., 45.5 = 4.55%)
    # Normalize to percentage
    for col in ["yield_10y", "yield_3m"]:
        if col in macro.columns:
            macro[col] = macro[col] / 10.0  # now in percent (e.g., 4.55)

    # Compute derived features
    if "yield_10y" in macro.columns and "yield_3m" in macro.columns:
        macro["yield_spread"] = macro["yield_10y"] - macro["yield_3m"]
    else:
        macro["yield_spread"] = np.nan

    # Reindex to trading days if benchmark dates provided
    if benchmark_dates is not None:
        macro = macro.reindex(benchmark_dates)

    # Forward-fill gaps (weekends, holidays, missing days)
    macro = macro.ffill()
    # Backward-fill the very start if macro starts after benchmark
    macro = macro.bfill()

    # Compute rolling z-scores and changes
    if "vix" in macro.columns:
        vix_roll = macro["vix"].rolling(252, min_periods=63)
        macro["vix_z"] = (macro["vix"] - vix_roll.mean()) / vix_roll.std().clip(lower=1e-8)
        macro["vix_z"] = macro["vix_z"].fillna(0.0)

    if "yield_spread" in macro.columns:
        macro["yield_spread_chg_3m"] = macro["yield_spread"] - macro["yield_spread"].shift(63)
        macro["yield_spread_chg_3m"] = macro["yield_spread_chg_3m"].fillna(0.0)

    # Final safety: fill any remaining NaN with 0
    macro = macro.fillna(0.0)

    out_path = out_dir / "macro_daily.parquet"
    out_df = macro.reset_index()
    # Ensure the date column is named 'date' (index.name may be 'date' or None)
    if "date" not in out_df.columns:
        out_df = out_df.rename(columns={out_df.columns[0]: "date"})
    out_df.to_parquet(out_path, index=False)
    print(f"  [OK] Macro data: {len(macro)} days, columns={list(macro.columns)}")

    # Coverage report
    for col in macro.columns:
        non_null = macro[col].notna().sum()
        print(f"    {col}: {non_null}/{len(macro)} ({non_null/len(macro)*100:.1f}%)")

    return macro


# ---------------------------------------------------------------------------
# Quarterly fundamentals (per-stock)
# ---------------------------------------------------------------------------
def _safe_get_financials(ticker_obj: yf.Ticker) -> dict[str, pd.DataFrame]:
    """Safely get income statement and balance sheet, handling yfinance API changes."""
    result: dict[str, pd.DataFrame] = {}
    try:
        inc = ticker_obj.quarterly_income_stmt
        if inc is not None and not inc.empty:
            result["income"] = inc
    except Exception:
        pass
    try:
        bs = ticker_obj.quarterly_balance_sheet
        if bs is not None and not bs.empty:
            result["balance"] = bs
    except Exception:
        pass
    try:
        info = ticker_obj.info
        if info:
            result["info"] = info  # type: ignore[assignment]
    except Exception:
        pass
    return result


def _extract_quarterly_row(
    symbol: str,
    permno: int,
    financials: dict[str, pd.DataFrame | dict],
) -> list[dict]:
    """Extract quarterly fundamental rows from yfinance data."""
    rows: list[dict] = []
    income = financials.get("income")
    balance = financials.get("balance")

    if income is None or not isinstance(income, pd.DataFrame) or income.empty:
        return rows

    # Income statement columns are dates (quarters)
    for quarter_date in income.columns:
        qd = pd.Timestamp(quarter_date).normalize()
        row: dict = {"permno": permno, "quarter_date": qd, "symbol": symbol}

        # Net income
        for key in ["Net Income", "Net Income Common Stockholders", "NetIncome"]:
            if key in income.index:
                val = income.loc[key, quarter_date]
                if pd.notna(val):
                    row["net_income"] = float(val)
                    break

        # Total revenue
        for key in ["Total Revenue", "TotalRevenue", "Revenue"]:
            if key in income.index:
                val = income.loc[key, quarter_date]
                if pd.notna(val):
                    row["revenue"] = float(val)
                    break

        # EBITDA
        for key in ["EBITDA", "Ebitda"]:
            if key in income.index:
                val = income.loc[key, quarter_date]
                if pd.notna(val):
                    row["ebitda_q"] = float(val)
                    break

        # Balance sheet: total debt, total equity, shares outstanding
        if balance is not None and isinstance(balance, pd.DataFrame) and quarter_date in balance.columns:
            for key in ["Total Debt", "TotalDebt", "Long Term Debt"]:
                if key in balance.index:
                    val = balance.loc[key, quarter_date]
                    if pd.notna(val):
                        row["total_debt"] = float(val)
                        break

            for key in ["Stockholders Equity", "StockholdersEquity", "Total Stockholder Equity"]:
                if key in balance.index:
                    val = balance.loc[key, quarter_date]
                    if pd.notna(val):
                        row["stockholder_equity"] = float(val)
                        break

            for key in ["Share Issued", "ShareIssued", "Ordinary Shares Number"]:
                if key in balance.index:
                    val = balance.loc[key, quarter_date]
                    if pd.notna(val):
                        row["shares_outstanding"] = float(val)
                        break

        rows.append(row)

    return rows


def pull_fundamentals(
    out_dir: Path,
    symbol_to_permno: dict[str, int],
    static_fundamentals: pd.DataFrame | None = None,
    batch_sleep: float = 0.5,
) -> pd.DataFrame:
    """Download quarterly fundamentals for all tickers via yfinance.

    Returns a DataFrame with one row per (permno, quarter_date) containing:
    net_income, revenue, ebitda_q, total_debt, stockholder_equity, shares_outstanding.
    """
    all_rows: list[dict] = []
    symbols = sorted(symbol_to_permno.keys())
    total = len(symbols)
    failed: list[str] = []

    print(f"  [fundamentals] Downloading quarterly data for {total} tickers...")
    for i, symbol in enumerate(symbols):
        permno = symbol_to_permno[symbol]
        if (i + 1) % 25 == 0 or (i + 1) == total:
            print(f"    Progress: {i+1}/{total} ({len(failed)} failed)")

        try:
            ticker = yf.Ticker(symbol)
            financials = _safe_get_financials(ticker)
            rows = _extract_quarterly_row(symbol, permno, financials)
            all_rows.extend(rows)
        except Exception as exc:
            failed.append(symbol)
            if len(failed) <= 5:
                print(f"    [WARN] {symbol}: {exc}")

        # Rate limit: sleep between requests
        if batch_sleep > 0:
            time.sleep(batch_sleep)

    if failed:
        print(f"  [WARN] Failed to download {len(failed)} tickers: {failed[:10]}...")

    if not all_rows:
        print("  [WARN] No quarterly fundamentals downloaded")
        return pd.DataFrame()

    df = pd.DataFrame(all_rows)
    df["permno"] = df["permno"].astype("int64")
    df["quarter_date"] = pd.to_datetime(df["quarter_date"]).dt.normalize()
    df = df.sort_values(["permno", "quarter_date"]).reset_index(drop=True)

    # Compute derived metrics
    # Trailing 4-quarter (TTM) earnings
    df["ttm_net_income"] = df.groupby("permno")["net_income"].transform(
        lambda s: s.rolling(4, min_periods=1).sum()
    )
    df["ttm_revenue"] = df.groupby("permno")["revenue"].transform(
        lambda s: s.rolling(4, min_periods=1).sum()
    )

    # Earnings yield = TTM net income / (shares * price) — price merged downstream
    # For now store TTM income and shares; compute yield in features.py
    # Profit margin = TTM net income / TTM revenue
    with np.errstate(divide="ignore", invalid="ignore"):
        df["profit_margin"] = np.where(
            df["ttm_revenue"].abs() > 0,
            df["ttm_net_income"] / df["ttm_revenue"],
            np.nan,
        )
        # Debt-to-equity
        df["debt_to_equity"] = np.where(
            df["stockholder_equity"].abs() > 1e-6,
            df["total_debt"] / df["stockholder_equity"],
            np.nan,
        )

    out_path = out_dir / "fundamentals_quarterly.parquet"
    df.to_parquet(out_path, index=False)

    # Coverage report
    n_permnos = df["permno"].nunique()
    n_quarters = df["quarter_date"].nunique()
    print(f"  [OK] Fundamentals: {len(df)} rows, {n_permnos} stocks, {n_quarters} quarters")
    for col in ["net_income", "revenue", "shares_outstanding", "total_debt", "stockholder_equity"]:
        if col in df.columns:
            non_null = df[col].notna().sum()
            print(f"    {col}: {non_null}/{len(df)} ({non_null/len(df)*100:.0f}%)")

    return df


# ---------------------------------------------------------------------------
# Expand quarterly → monthly (forward-fill)
# ---------------------------------------------------------------------------
def expand_quarterly_to_monthly(
    quarterly_df: pd.DataFrame,
    monthly_dates: list[pd.Timestamp],
    static_fundamentals: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Expand quarterly fundamentals to monthly granularity via forward-fill.

    For each (permno, month): use the most recent quarter's values.
    Applies 4-layer hole defense:
      1. Forward-fill from most recent quarter
      2. Backward-fill from earliest quarter (for dates before coverage)
      3. Static Kaggle fallback
      4. Cross-sectional median per month
    """
    if quarterly_df.empty:
        return pd.DataFrame()

    value_cols = [
        "ttm_net_income", "ttm_revenue", "shares_outstanding",
        "profit_margin", "debt_to_equity",
    ]

    # Build per-permno monthly series
    all_monthly: list[pd.DataFrame] = []
    for permno, grp in quarterly_df.groupby("permno"):
        grp = grp.sort_values("quarter_date").drop_duplicates("quarter_date", keep="last")
        # Create monthly index and forward-fill
        monthly_idx = pd.DatetimeIndex(monthly_dates)
        monthly = pd.DataFrame(index=monthly_idx)
        monthly["permno"] = int(permno)

        for col in value_cols:
            if col not in grp.columns:
                monthly[col] = np.nan
                continue
            # Place quarterly values at their dates
            q_series = grp.set_index("quarter_date")[col]
            # Reindex to monthly, forward-fill
            combined = q_series.reindex(monthly_idx.union(q_series.index)).sort_index()
            combined = combined.ffill().bfill()  # Layer 1+2: forward-fill + backward-fill
            monthly[col] = combined.reindex(monthly_idx).values

        all_monthly.append(monthly.reset_index().rename(columns={"index": "date"}))

    if not all_monthly:
        return pd.DataFrame()

    result = pd.concat(all_monthly, ignore_index=True)
    result["permno"] = result["permno"].astype("int64")

    # Layer 3: Fill from static Kaggle fundamentals
    if static_fundamentals is not None and not static_fundamentals.empty:
        static_lookup = static_fundamentals.set_index("permno")
        for _, row in result[result["shares_outstanding"].isna()].iterrows():
            pno = int(row["permno"])
            if pno in static_lookup.index:
                # Use Kaggle EBITDA as proxy for TTM income if missing
                kaggle_row = static_lookup.loc[pno]
                if pd.isna(row.get("ttm_net_income")) and "ebitda" in kaggle_row.index:
                    result.loc[row.name, "ttm_net_income"] = kaggle_row["ebitda"]
                if pd.isna(row.get("ttm_revenue")) and "revenue_growth" in kaggle_row.index:
                    # Can't derive revenue from growth alone, skip
                    pass

    # Layer 4: Cross-sectional median per month
    for col in value_cols:
        if col in result.columns:
            monthly_median = result.groupby("date")[col].transform("median")
            result[col] = result[col].fillna(monthly_median)

    # Ultimate fallback: fill remaining NaN with 0
    result[value_cols] = result[value_cols].fillna(0.0)

    return result


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------
def pull_all_yfinance_data(
    data_dir: Path,
    symbol_to_permno: dict[str, int],
    benchmark_dates: pd.DatetimeIndex | None = None,
    static_fundamentals: pd.DataFrame | None = None,
    batch_sleep: float = 0.5,
) -> dict[str, pd.DataFrame]:
    """Download all yfinance data (macro + fundamentals) and save to parquet."""
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)

    print("[yfinance_pull] Starting data download...")

    # 1. Macro data
    print("\n[Phase A] Macro data (VIX, yields)...")
    macro = pull_macro(data_dir, benchmark_dates=benchmark_dates)

    # 2. Quarterly fundamentals
    print("\n[Phase B] Quarterly fundamentals...")
    quarterly = pull_fundamentals(
        data_dir, symbol_to_permno,
        static_fundamentals=static_fundamentals,
        batch_sleep=batch_sleep,
    )

    print("\n[yfinance_pull] Done!")
    return {"macro": macro, "quarterly": quarterly}


if __name__ == "__main__":
    # Standalone usage: pull data using existing canonical tables
    import sys

    data_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("data")
    print(f"Pulling yfinance data into {data_dir}/")

    # Load permno_ticker mapping
    pt_path = data_dir / "permno_ticker.parquet"
    if not pt_path.exists():
        print(f"ERROR: {pt_path} not found. Run kaggle_pull first.")
        sys.exit(1)

    pt = pd.read_parquet(pt_path)
    sym_to_permno = dict(zip(pt["ticker"].astype(str), pt["permno"].astype(int)))

    # Load benchmark dates
    bench = pd.read_parquet(data_dir / "benchmark_daily.parquet")
    bench_dates = pd.DatetimeIndex(pd.to_datetime(bench["date"]).sort_values().unique())

    # Load static fundamentals
    static_fund = None
    static_path = data_dir / "fundamentals_static.parquet"
    if static_path.exists():
        static_fund = pd.read_parquet(static_path)

    pull_all_yfinance_data(
        data_dir,
        sym_to_permno,
        benchmark_dates=bench_dates,
        static_fundamentals=static_fund,
        batch_sleep=0.3,
    )
