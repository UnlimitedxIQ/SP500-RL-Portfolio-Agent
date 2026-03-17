"""
SEC EDGAR 8-K Item 2.02 earnings date pull.

Fetches all 8-K filings tagged with Item 2.02 ("Results of Operations") for a
given list of tickers and caches the filing dates to a parquet file.

Usage (standalone):
    python -m sp500_rl.data.edgar_pull --tickers AAPL MSFT GOOGL
    python -m sp500_rl.data.edgar_pull  # uses default universe tickers

Rate limit: 10 req/sec per SEC EDGAR fair-access policy.  We sleep 0.11 s
between requests to stay safely under the limit.
"""
from __future__ import annotations

import argparse
import logging
import time
from pathlib import Path

import pandas as pd
import requests

logger = logging.getLogger(__name__)

_SEC_TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"
_SEC_SUBMISSIONS_URL = "https://data.sec.gov/submissions/CIK{cik:010d}.json"
_SEC_SUBMISSIONS_MORE_URL = "https://data.sec.gov{path}"

# The SEC EDGAR user-agent policy requires a real contact identifier.
_HEADERS = {
    "User-Agent": "sp500-rl-portfolio-agent research@example.com",
    "Accept-Encoding": "gzip, deflate",
}
_SLEEP_BETWEEN_REQUESTS = 0.11  # seconds — keeps us at ~9 req/sec


def _get_json(url: str, session: requests.Session) -> dict:
    resp = session.get(url, headers=_HEADERS, timeout=30)
    resp.raise_for_status()
    time.sleep(_SLEEP_BETWEEN_REQUESTS)
    return resp.json()


def _build_ticker_cik_map(session: requests.Session) -> dict[str, int]:
    """Return {ticker_upper: cik_int} mapping from SEC company_tickers.json."""
    data = _get_json(_SEC_TICKERS_URL, session)
    # The JSON is {idx: {cik_str, ticker, title}, ...}
    mapping: dict[str, int] = {}
    for entry in data.values():
        ticker = str(entry.get("ticker", "")).upper()
        cik = int(entry.get("cik_str", 0))
        if ticker and cik:
            mapping[ticker] = cik
    return mapping


def _extract_8k_dates_from_filings(filings: dict) -> list[str]:
    """Extract filingDate values for 8-K forms that contain Item 2.02."""
    dates: list[str] = []
    recent = filings.get("recent", {})
    forms = recent.get("form", [])
    items = recent.get("items", [])
    filing_dates = recent.get("filingDate", [])
    for form, item_str, date in zip(forms, items, filing_dates):
        if form == "8-K" and "2.02" in str(item_str):
            dates.append(date)
    return dates


def _fetch_all_filings_for_cik(cik: int, session: requests.Session) -> list[str]:
    """
    Fetch all 8-K Item 2.02 filing dates for a given CIK.

    SEC returns a `files` list when there are >1000 historical filings.
    We follow each additional file and merge results.
    """
    url = _SEC_SUBMISSIONS_URL.format(cik=cik)
    try:
        data = _get_json(url, session)
    except Exception as e:
        logger.warning("CIK %d: submissions fetch failed — %s", cik, e)
        return []

    dates = _extract_8k_dates_from_filings(data.get("filings", {}))

    # Follow paginated filing files if present
    for extra_file in data.get("filings", {}).get("files", []):
        path = extra_file.get("name", "")
        if not path:
            continue
        extra_url = _SEC_SUBMISSIONS_MORE_URL.format(path=f"/submissions/{path}")
        try:
            extra_data = _get_json(extra_url, session)
        except Exception as e:
            logger.warning("CIK %d: extra filings page %s failed — %s", cik, path, e)
            continue
        dates.extend(_extract_8k_dates_from_filings(extra_data))

    return dates


def pull_edgar_earnings_dates(
    universe_tickers: list[str],
    cache_path: str | Path = "data/edgar/earnings_dates.parquet",
    force_refresh: bool = False,
) -> pd.DataFrame:
    """
    Pull 8-K Item 2.02 filing dates for all tickers and return/cache as parquet.

    Parameters
    ----------
    universe_tickers : list[str]
        List of ticker symbols (will be upper-cased).
    cache_path : str | Path
        Where to write/read the parquet cache.
    force_refresh : bool
        If True, ignore existing cache and re-pull from SEC.

    Returns
    -------
    pd.DataFrame
        Columns: [ticker, date] where date is pd.Timestamp (normalized).
        Sorted by (ticker, date) ascending.
    """
    cache_path = Path(cache_path)
    if cache_path.exists() and not force_refresh:
        logger.info("Loading earnings dates from cache: %s", cache_path)
        return pd.read_parquet(cache_path)

    logger.info(
        "Pulling SEC EDGAR earnings dates for %d tickers …", len(universe_tickers)
    )
    session = requests.Session()

    logger.info("Fetching ticker→CIK mapping …")
    try:
        ticker_cik = _build_ticker_cik_map(session)
    except Exception as e:
        logger.error("Failed to fetch ticker→CIK map: %s", e)
        return pd.DataFrame(columns=["ticker", "date"])

    rows: list[dict[str, object]] = []
    tickers_upper = [t.upper() for t in universe_tickers]
    n = len(tickers_upper)

    for i, ticker in enumerate(tickers_upper, 1):
        cik = ticker_cik.get(ticker)
        if cik is None:
            logger.debug("Ticker %s: no CIK found in SEC mapping, skipping", ticker)
            continue

        if i % 50 == 0 or i == 1:
            logger.info("  [%d/%d] %s (CIK %d) …", i, n, ticker, cik)

        filing_dates = _fetch_all_filings_for_cik(cik, session)
        for d in filing_dates:
            try:
                ts = pd.Timestamp(d).normalize()
                rows.append({"ticker": ticker, "date": ts})
            except Exception:
                pass

    df = pd.DataFrame(rows, columns=["ticker", "date"])
    df = df.drop_duplicates().sort_values(["ticker", "date"]).reset_index(drop=True)

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(cache_path, index=False)
    logger.info("Saved %d earnings-date rows to %s", len(df), cache_path)

    return df


# ---------------------------------------------------------------------------
# CLI entry-point
# ---------------------------------------------------------------------------

def _default_universe() -> list[str]:
    """Try to infer universe tickers from data/membership_intervals.parquet."""
    # Lazy import to avoid hard dependency when called as a library
    try:
        import json
        from pathlib import Path as _Path
        cfg_path = _Path("configs/alpha_v3.json")
        data_dir = "data"
        if cfg_path.exists():
            cfg = json.loads(cfg_path.read_text())
            data_dir = cfg.get("data_dir", "data")
        membership_path = _Path(data_dir) / "membership_intervals.parquet"
        if membership_path.exists():
            mem = pd.read_parquet(membership_path)
            # membership_intervals typically has a 'ticker' column
            if "ticker" in mem.columns:
                return sorted(mem["ticker"].dropna().unique().tolist())
    except Exception as e:
        logger.warning("Could not infer universe tickers: %s", e)

    # Fallback: a representative subset of S&P 500 names
    return [
        "AAPL", "MSFT", "AMZN", "GOOGL", "META", "NVDA", "TSLA", "BRK-B", "JPM",
        "JNJ", "V", "PG", "MA", "UNH", "HD", "DIS", "PYPL", "BAC", "ADBE", "CMCSA",
        "XOM", "VZ", "NFLX", "INTC", "CRM", "ABT", "PEP", "T", "CVX", "MRK",
    ]


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s — %(message)s",
    )

    parser = argparse.ArgumentParser(description="Pull SEC EDGAR 8-K earnings dates")
    parser.add_argument(
        "--tickers",
        nargs="*",
        default=None,
        help="Ticker symbols to pull (default: infer from universe)",
    )
    parser.add_argument(
        "--cache-path",
        default="data/edgar/earnings_dates.parquet",
        help="Output parquet path (default: data/edgar/earnings_dates.parquet)",
    )
    parser.add_argument(
        "--force-refresh",
        action="store_true",
        help="Ignore existing cache and re-pull from SEC",
    )
    args = parser.parse_args()

    tickers = args.tickers if args.tickers else _default_universe()
    df = pull_edgar_earnings_dates(
        universe_tickers=tickers,
        cache_path=args.cache_path,
        force_refresh=args.force_refresh,
    )
    print(f"Done. {len(df)} rows, {df['ticker'].nunique()} tickers.")
    if not df.empty:
        print(df.groupby("ticker").size().sort_values(ascending=False).head(10).to_string())
