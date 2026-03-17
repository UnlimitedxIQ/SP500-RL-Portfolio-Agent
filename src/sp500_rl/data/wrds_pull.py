from __future__ import annotations

import os
from pathlib import Path

import pandas as pd

from .versioning import (
    compute_data_version_id,
    default_pull_date_utc,
    summarize_table,
    write_manifest,
)


def _require_wrds():
    try:
        import wrds  # type: ignore
    except Exception as exc:  # pragma: no cover - dependency gating
        raise RuntimeError(
            "wrds package is required for live data pull. Install with: pip install wrds sqlalchemy"
        ) from exc
    return wrds


def _connect_wrds(wrds_module):
    username = os.getenv("WRDS_USERNAME")
    password = os.getenv("WRDS_PASSWORD")
    allow_interactive = os.getenv("WRDS_ALLOW_INTERACTIVE", "0") == "1"

    # Prefer explicit env credentials in non-interactive execution.
    if username and password:
        return wrds_module.Connection(wrds_username=username, wrds_password=password)
    if username:
        return wrds_module.Connection(wrds_username=username)
    if not allow_interactive:
        raise RuntimeError(
            "WRDS credentials are not configured. "
            "Set WRDS_USERNAME (and optionally WRDS_PASSWORD) environment variables. "
            "Set WRDS_ALLOW_INTERACTIVE=1 to enable prompt-based login."
        )
    try:
        return wrds_module.Connection()
    except EOFError as exc:
        raise RuntimeError(
            "WRDS interactive credential prompt failed. "
            "Set WRDS_USERNAME/WRDS_PASSWORD env vars for non-interactive use."
        ) from exc


def pull_wrds_canonical(out_dir: str | Path, start_date: str = "2000-01-01") -> str:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    wrds = _require_wrds()
    db = _connect_wrds(wrds)

    print("[WRDS] Pulling S&P 500 membership...")
    # Try crsp.dsp500list first; fall back to comp.idxcst_his + CCM link
    try:
        membership_q = """
        SELECT permno, start AS start_date, ending AS end_date
        FROM crsp.dsp500list
        """
        membership = db.raw_sql(membership_q)
        print(f"[WRDS] Got {len(membership)} membership rows from crsp.dsp500list")
    except Exception:
        print("[WRDS] crsp.dsp500list not accessible, using comp.idxcst_his fallback...")
        # gvkeyx='000003' is the S&P 500 index in Compustat
        membership_q = """
        SELECT DISTINCT c.lpermno AS permno,
               i."from" AS start_date,
               COALESCE(i.thru, CURRENT_DATE) AS end_date
        FROM comp.idxcst_his i
        JOIN crsp.ccmxpf_lnkhist c ON i.gvkey = c.gvkey
        WHERE i.gvkeyx = '000003'
          AND c.linktype IN ('LU', 'LC')
          AND c.linkprim IN ('P', 'C')
          AND c.lpermno IS NOT NULL
        ORDER BY c.lpermno, i."from"
        """
        membership = db.raw_sql(membership_q)
        print(f"[WRDS] Got {len(membership)} membership rows from comp.idxcst_his")

    # Get all permnos that were ever in the S&P 500
    sp500_permnos = membership["permno"].unique().tolist()
    permno_str = ",".join(str(int(p)) for p in sp500_permnos)

    print(f"[WRDS] Found {len(sp500_permnos)} unique S&P 500 permnos. Pulling prices...")
    # Use CRSP cumulative factor (cfacpr) for proper split/dividend adjustment
    # abs(prc) because CRSP uses negative prices for bid/ask average
    # shrout is in thousands — multiply by 1000 for actual shares outstanding
    # crsp.dsf columns: prc, vol, ret, shrout, cfacpr (no dlret in dsf)
    # shrout is in thousands — multiply by 1000 for actual shares outstanding
    # Delisting returns come from crsp.dsedelist, joined separately
    prices_q = f"""
    SELECT d.date, d.permno,
           ABS(d.prc) / d.cfacpr AS adj_close,
           d.vol AS volume,
           d.ret AS ret_daily,
           d.shrout * 1000 AS shares_out
    FROM crsp.dsf d
    WHERE d.permno IN ({permno_str})
      AND d.date >= '{start_date}'
    ORDER BY d.permno, d.date
    """
    prices = db.raw_sql(prices_q)

    # Normalize prices date before any merges
    prices["date"] = pd.to_datetime(prices["date"]).dt.normalize()

    # Pull delisting returns separately
    print("[WRDS] Pulling delisting returns...")
    try:
        delist_q = f"""
        SELECT permno, dlstdt AS date, dlret AS delist_ret
        FROM crsp.dsedelist
        WHERE permno IN ({permno_str})
          AND dlstdt >= '{start_date}'
          AND dlret IS NOT NULL
        """
        delists = db.raw_sql(delist_q)
        if not delists.empty:
            delists["date"] = pd.to_datetime(delists["date"]).dt.normalize()
            prices = prices.merge(delists, on=["permno", "date"], how="left")
            print(f"[WRDS] Got {len(delists)} delisting return rows")
        else:
            print("[WRDS] No delisting returns found")
    except Exception as exc:
        print(f"[WRDS] Delisting query failed ({exc}), skipping")

    print("[WRDS] Pulling SPY benchmark...")
    benchmark_q = f"""
    SELECT d.date, ABS(d.prc) / d.cfacpr AS spy_adj_close
    FROM crsp.dsf d
    WHERE d.permno = 84398
      AND d.date >= '{start_date}'
    ORDER BY d.date
    """
    benchmark = db.raw_sql(benchmark_q)

    # Fallback: if permno 84398 (SPY) doesn't work, try ticker lookup
    if benchmark.empty:
        print("[WRDS] SPY permno lookup failed, trying ticker...")
        benchmark_q = f"""
        SELECT d.date, ABS(d.prc) / d.cfacpr AS spy_adj_close
        FROM crsp.dsf d
        JOIN crsp.stocknames n ON d.permno = n.permno
        WHERE UPPER(n.ticker) = 'SPY'
          AND d.date >= '{start_date}'
        ORDER BY d.date
        """
        benchmark = db.raw_sql(benchmark_q)

    print("[WRDS] Pulling GICS sectors from Compustat...")
    sectors_q = """
    SELECT DISTINCT a.lpermno AS permno, b.gsector
    FROM crsp.ccmxpf_lnkhist a
    JOIN comp.company b ON a.gvkey = b.gvkey
    WHERE a.linktype IN ('LU', 'LC')
      AND a.linkprim IN ('P', 'C')
      AND b.gsector IS NOT NULL
    """
    try:
        sectors_raw = db.raw_sql(sectors_q)
        sectors = sectors_raw.rename(columns={"gsector": "sector"})[["permno", "sector"]]
        sectors = sectors.drop_duplicates("permno", keep="last")
    except Exception as exc:
        print(f"[WRDS] Sector query failed ({exc}), using Unknown")
        sectors = pd.DataFrame({"permno": sp500_permnos, "sector": "Unknown"})

    print("[WRDS] Pulling permno-to-ticker mapping...")
    try:
        ticker_q = f"""
        SELECT DISTINCT permno, ticker
        FROM crsp.stocknames
        WHERE permno IN ({permno_str})
          AND ticker IS NOT NULL
        """
        ticker_map = db.raw_sql(ticker_q)
    except Exception:
        ticker_map = pd.DataFrame()

    # --- Compustat quarterly fundamentals ---
    print("[WRDS] Pulling Compustat quarterly fundamentals...")
    fundamentals = pd.DataFrame()
    try:
        fund_q = f"""
        SELECT DISTINCT a.lpermno AS permno, b.datadate AS date,
               b.epspxq AS eps, b.saleq AS revenue, b.ceqq AS book_equity,
               b.atq AS total_assets, b.ltq AS total_liabilities,
               b.niq AS net_income, b.oibdpq AS ebitda,
               b.cshoq AS shares_outstanding
        FROM crsp.ccmxpf_lnkhist a
        JOIN comp.fundq b ON a.gvkey = b.gvkey
        WHERE a.linktype IN ('LU', 'LC')
          AND a.linkprim IN ('P', 'C')
          AND a.lpermno IN ({permno_str})
          AND b.datadate >= '{start_date}'
          AND b.indfmt = 'INDL' AND b.datafmt = 'STD'
          AND b.popsrc = 'D' AND b.consol = 'C'
        ORDER BY a.lpermno, b.datadate
        """
        fundamentals = db.raw_sql(fund_q)
        print(f"[WRDS] Got {len(fundamentals)} Compustat fundamental rows")
    except Exception as exc:
        print(f"[WRDS] Compustat query failed ({exc}), skipping fundamentals")

    # --- IBES analyst EPS estimates ---
    print("[WRDS] Pulling IBES analyst estimates...")
    ibes_estimates = pd.DataFrame()
    try:
        ibes_q = f"""
        SELECT a.lpermno AS permno, b.statpers AS date,
               b.meanest AS eps_mean_est, b.medest AS eps_median_est,
               b.numest AS num_analysts, b.stdev AS eps_dispersion,
               b.fpedats AS fiscal_period_end
        FROM crsp.ccmxpf_lnkhist a
        JOIN crsp.stocknames s ON a.lpermno = s.permno
        JOIN ibes.statsum_epsus b ON s.ticker = b.ticker
        WHERE a.linktype IN ('LU', 'LC')
          AND a.lpermno IN ({permno_str})
          AND b.statpers >= '{start_date}'
          AND b.fpi = '1'
        ORDER BY a.lpermno, b.statpers
        """
        ibes_estimates = db.raw_sql(ibes_q)
        print(f"[WRDS] Got {len(ibes_estimates)} IBES estimate rows")
    except Exception as exc:
        print(f"[WRDS] IBES query failed ({exc}), skipping analyst estimates")

    db.close()

    # --- Post-processing ---
    membership["start_date"] = pd.to_datetime(membership["start_date"]).dt.normalize()
    membership["end_date"] = pd.to_datetime(membership["end_date"]).dt.normalize()
    # prices["date"] already normalized above (before delist merge)
    benchmark["date"] = pd.to_datetime(benchmark["date"]).dt.normalize()
    sectors["sector"] = sectors["sector"].fillna("Unknown").astype(str)

    # Incorporate delisting returns: when a stock delists, its last return
    # should include the delisting return to avoid survivorship bias
    if "delist_ret" in prices.columns:
        has_delist = prices["delist_ret"].notna()
        n_delist = has_delist.sum()
        if n_delist > 0:
            print(f"[WRDS] Incorporating {n_delist} delisting returns")
            # Compound daily return with delisting return
            prices.loc[has_delist, "ret_daily"] = (
                (1 + prices.loc[has_delist, "ret_daily"].fillna(0))
                * (1 + prices.loc[has_delist, "delist_ret"])
                - 1
            )

    # Drop helper columns
    prices = prices.drop(columns=["ret_daily", "delist_ret"], errors="ignore")

    membership = membership[["permno", "start_date", "end_date"]]
    price_cols = ["date", "permno", "adj_close", "volume"]
    if "shares_out" in prices.columns:
        price_cols.append("shares_out")
    prices = prices[price_cols]
    benchmark = benchmark[["date", "spy_adj_close"]]
    sectors = sectors[["permno", "sector"]]

    # Post-process fundamentals
    if not fundamentals.empty:
        fundamentals["date"] = pd.to_datetime(fundamentals["date"]).dt.normalize()
        for col in ["eps", "revenue", "book_equity", "total_assets", "total_liabilities",
                     "net_income", "ebitda", "shares_outstanding"]:
            if col in fundamentals.columns:
                fundamentals[col] = pd.to_numeric(fundamentals[col], errors="coerce")

    # Post-process IBES
    if not ibes_estimates.empty:
        ibes_estimates["date"] = pd.to_datetime(ibes_estimates["date"]).dt.normalize()
        if "fiscal_period_end" in ibes_estimates.columns:
            ibes_estimates["fiscal_period_end"] = pd.to_datetime(
                ibes_estimates["fiscal_period_end"], errors="coerce"
            ).dt.normalize()
        for col in ["eps_mean_est", "eps_median_est", "num_analysts", "eps_dispersion"]:
            if col in ibes_estimates.columns:
                ibes_estimates[col] = pd.to_numeric(ibes_estimates[col], errors="coerce")

    # Drop rows with NaN adj_close
    prices = prices.dropna(subset=["adj_close"])

    print(f"[WRDS] Saving: {len(prices)} price rows, {len(membership)} membership rows")
    membership.to_parquet(out / "membership_intervals.parquet", index=False)
    prices.to_parquet(out / "prices_daily.parquet", index=False)
    sectors.to_parquet(out / "sectors.parquet", index=False)
    benchmark.to_parquet(out / "benchmark_daily.parquet", index=False)

    # Save permno-to-ticker mapping for earnings date lookups
    if not ticker_map.empty:
        ticker_map.drop_duplicates("permno", keep="last").to_parquet(
            out / "permno_ticker.parquet", index=False
        )
        print(f"[WRDS] Saved {len(ticker_map)} permno-to-ticker mappings")

    # Save Compustat fundamentals (rename date→quarter_date for schema compat)
    if not fundamentals.empty:
        fundamentals = fundamentals.rename(columns={"date": "quarter_date"})
        fundamentals.to_parquet(out / "fundamentals_quarterly.parquet", index=False)
        print(f"[WRDS] Saved {len(fundamentals)} Compustat fundamental rows")

    # Save IBES estimates
    if not ibes_estimates.empty:
        ibes_estimates.to_parquet(out / "ibes_estimates.parquet", index=False)
        print(f"[WRDS] Saved {len(ibes_estimates)} IBES estimate rows")

    pull_date = default_pull_date_utc()
    digests = [
        summarize_table("membership_intervals", membership, "start_date"),
        summarize_table("prices_daily", prices, "date"),
        summarize_table("sectors", sectors.assign(_d=pull_date), "_d"),
        summarize_table("benchmark_daily", benchmark, "date"),
    ]
    data_version_id = compute_data_version_id(pull_date=pull_date, digests=digests)
    write_manifest(out / "data_manifest.json", pull_date, digests, data_version_id)
    print(f"[WRDS] Done! data_version_id={data_version_id}")
    return data_version_id
