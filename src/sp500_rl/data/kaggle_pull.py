from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from ..constants import GICS_11
from .versioning import (
    compute_data_version_id,
    default_pull_date_utc,
    summarize_table,
    write_manifest,
)

BENCHMARK_SYMBOLS = ("SPY", "^GSPC", "SPX")

_SECTOR_LOOKUP = {"".join(ch for ch in name.lower() if ch.isalnum()): name for name in GICS_11}


def _normalize_key(value: str) -> str:
    return "".join(ch for ch in value.lower().strip() if ch.isalnum())


def _pick_column(columns: list[str], aliases: tuple[str, ...]) -> str | None:
    keyed = {_normalize_key(col): col for col in columns}
    for alias in aliases:
        found = keyed.get(_normalize_key(alias))
        if found:
            return found
    return None


def _normalize_sector(value: object) -> str:
    if value is None:
        return "Unknown"
    text = str(value).strip()
    if not text:
        return "Unknown"
    return _SECTOR_LOOKUP.get(_normalize_key(text), "Unknown")


def _require_kaggle_api():
    try:
        from kaggle.api.kaggle_api_extended import KaggleApi  # type: ignore
    except Exception as exc:  # pragma: no cover - dependency gating
        raise RuntimeError(
            "kaggle package is required for Kaggle pulls. Install with: pip install kaggle"
        ) from exc
    api = KaggleApi()
    try:
        api.authenticate()
    except Exception as exc:  # pragma: no cover - external auth
        raise RuntimeError(
            "Kaggle credentials are not configured. Place kaggle.json under ~/.kaggle/"
            " (or %USERPROFILE%\\.kaggle\\ on Windows)."
        ) from exc
    return api


def _score_price_preview(df: pd.DataFrame) -> int:
    cols = [str(c) for c in df.columns]
    has_date = _pick_column(cols, ("date", "datetime", "timestamp")) is not None
    has_symbol = _pick_column(cols, ("symbol", "ticker", "name", "security")) is not None
    has_close = _pick_column(cols, ("adj_close", "adj close", "close", "price")) is not None
    has_volume = _pick_column(cols, ("volume", "vol")) is not None
    return (4 if has_date else 0) + (4 if has_symbol else 0) + (4 if has_close else 0) + (
        2 if has_volume else 0
    )


def _score_constituents_preview(df: pd.DataFrame) -> int:
    cols = [str(c) for c in df.columns]
    has_symbol = _pick_column(cols, ("symbol", "ticker", "name", "security")) is not None
    has_sector = _pick_column(cols, ("sector", "gics sector", "gics_sector")) is not None
    return (4 if has_symbol else 0) + (2 if has_sector else 0)


def _select_best_csv(csv_paths: list[Path], score_fn) -> Path | None:
    best_path: Path | None = None
    best_score = -1
    for path in csv_paths:
        try:
            preview = pd.read_csv(path, nrows=250)
        except Exception:
            continue
        score = score_fn(preview)
        if score > best_score:
            best_score = score
            best_path = path
    return best_path


def standardize_price_table(raw: pd.DataFrame) -> pd.DataFrame:
    cols = [str(c) for c in raw.columns]
    date_col = _pick_column(cols, ("date", "datetime", "timestamp"))
    symbol_col = _pick_column(cols, ("symbol", "ticker", "name", "security"))
    close_col = _pick_column(cols, ("adj_close", "adj close", "close", "price"))
    volume_col = _pick_column(cols, ("volume", "vol"))
    if not date_col or not symbol_col or not close_col:
        raise ValueError("Unable to map Kaggle price columns to date/symbol/close schema.")

    out = pd.DataFrame(
        {
            "date": pd.to_datetime(raw[date_col], errors="coerce").dt.normalize(),
            "symbol": raw[symbol_col].astype(str).str.strip().str.upper(),
            "adj_close": pd.to_numeric(raw[close_col], errors="coerce"),
            "volume": pd.to_numeric(raw[volume_col], errors="coerce") if volume_col else 0.0,
        }
    )
    out = out.dropna(subset=["date", "symbol", "adj_close"]).copy()
    out = out[out["adj_close"] > 0].copy()
    out["volume"] = out["volume"].fillna(0.0).clip(lower=0.0).astype("float64")
    out = out.drop_duplicates(subset=["date", "symbol"], keep="last")
    out = out.sort_values(["symbol", "date"]).reset_index(drop=True)
    return out


def standardize_constituents_table(raw: pd.DataFrame) -> pd.DataFrame:
    cols = [str(c) for c in raw.columns]
    symbol_col = _pick_column(cols, ("symbol", "ticker", "name", "security"))
    sector_col = _pick_column(cols, ("sector", "gics sector", "gics_sector"))
    if not symbol_col:
        raise ValueError("Unable to map constituents symbol column from Kaggle dataset.")

    out = pd.DataFrame({"symbol": raw[symbol_col].astype(str).str.strip().str.upper()})
    if sector_col:
        out["sector"] = raw[sector_col].map(_normalize_sector).fillna("Unknown")
    else:
        out["sector"] = "Unknown"
    out = out[out["symbol"] != ""].drop_duplicates(subset=["symbol"], keep="first").reset_index(drop=True)
    return out


def _build_proxy_benchmark(price_table: pd.DataFrame) -> pd.DataFrame:
    temp = price_table.sort_values(["symbol", "date"]).copy()
    temp["ret"] = temp.groupby("symbol", sort=False)["adj_close"].pct_change()
    daily_ret = temp.groupby("date", sort=True)["ret"].mean().fillna(0.0)
    level = (1.0 + daily_ret).cumprod() * 100.0
    bench = level.rename("spy_adj_close").reset_index()
    return bench


def build_canonical_from_frames(
    prices_raw: pd.DataFrame,
    constituents_raw: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, str]:
    prices = standardize_price_table(prices_raw)
    if prices.empty:
        raise ValueError("Kaggle price table is empty after normalization.")

    benchmark_symbol = ""
    available_symbols = set(prices["symbol"].unique())
    for symbol in BENCHMARK_SYMBOLS:
        if symbol in available_symbols:
            benchmark_symbol = symbol
            break

    if benchmark_symbol:
        benchmark = (
            prices[prices["symbol"] == benchmark_symbol][["date", "adj_close"]]
            .rename(columns={"adj_close": "spy_adj_close"})
            .sort_values("date")
            .drop_duplicates(subset=["date"], keep="last")
            .reset_index(drop=True)
        )
        asset_prices = prices[prices["symbol"] != benchmark_symbol].copy()
    else:
        benchmark = _build_proxy_benchmark(prices)
        asset_prices = prices.copy()

    if asset_prices.empty:
        raise ValueError("No tradable symbols found after benchmark extraction.")

    symbols = sorted(asset_prices["symbol"].dropna().unique().tolist())
    symbol_to_permno = {symbol: i + 1 for i, symbol in enumerate(symbols)}
    asset_prices["permno"] = asset_prices["symbol"].map(symbol_to_permno).astype("int64")

    prices_canonical = asset_prices[["date", "permno", "adj_close", "volume"]].copy()
    prices_canonical = prices_canonical.sort_values(["date", "permno"]).reset_index(drop=True)

    membership = (
        prices_canonical.groupby("permno", sort=True)["date"]
        .agg(start_date="min", end_date="max")
        .reset_index()
        .astype({"permno": "int64"})
    )

    if constituents_raw is None:
        sectors_lookup: dict[str, str] = {}
    else:
        constituents = standardize_constituents_table(constituents_raw)
        sectors_lookup = dict(zip(constituents["symbol"], constituents["sector"], strict=False))

    sectors = pd.DataFrame(
        {
            "permno": [symbol_to_permno[s] for s in symbols],
            "sector": [sectors_lookup.get(s, "Unknown") for s in symbols],
        }
    )
    sectors["permno"] = sectors["permno"].astype("int64")
    sectors["sector"] = sectors["sector"].map(_normalize_sector)

    benchmark["date"] = pd.to_datetime(benchmark["date"]).dt.normalize()
    benchmark["spy_adj_close"] = pd.to_numeric(benchmark["spy_adj_close"], errors="coerce")
    benchmark = benchmark.dropna(subset=["date", "spy_adj_close"]).copy()
    benchmark = benchmark.sort_values("date").drop_duplicates(subset=["date"], keep="last")
    benchmark = benchmark.reset_index(drop=True)

    benchmark_source = benchmark_symbol if benchmark_symbol else "proxy_equal_weight"
    return membership, prices_canonical, sectors, benchmark, benchmark_source


def extract_fundamentals(
    raw_dir: Path,
    symbol_to_permno: dict[str, int],
) -> pd.DataFrame | None:
    """Extract market cap, EBITDA, revenue growth, index weight from sp500_companies.csv.

    Returns DataFrame with columns: permno, market_cap, ebitda, revenue_growth, index_weight
    or None if the companies CSV is not found.
    """
    candidates = sorted(raw_dir.rglob("*compan*.csv")) + sorted(raw_dir.rglob("*sp500_companies*.csv"))
    if not candidates:
        return None

    companies_path = candidates[0]
    try:
        raw = pd.read_csv(companies_path, low_memory=False)
    except Exception:
        return None

    cols = [str(c) for c in raw.columns]
    symbol_col = _pick_column(cols, ("symbol", "ticker"))
    mcap_col = _pick_column(cols, ("marketcap", "market_cap"))
    ebitda_col = _pick_column(cols, ("ebitda",))
    revgrowth_col = _pick_column(cols, ("revenuegrowth", "revenue_growth"))
    weight_col = _pick_column(cols, ("weight", "index_weight"))

    if not symbol_col or not mcap_col:
        return None

    rows = []
    for _, row in raw.iterrows():
        sym = str(row[symbol_col]).strip().upper()
        permno = symbol_to_permno.get(sym)
        if permno is None:
            continue
        mcap = pd.to_numeric(row.get(mcap_col), errors="coerce") if mcap_col else np.nan
        ebitda_val = pd.to_numeric(row.get(ebitda_col), errors="coerce") if ebitda_col else np.nan
        revgrowth = pd.to_numeric(row.get(revgrowth_col), errors="coerce") if revgrowth_col else np.nan
        weight = pd.to_numeric(row.get(weight_col), errors="coerce") if weight_col else np.nan

        rows.append({
            "permno": int(permno),
            "market_cap": float(mcap) if not np.isnan(mcap) else np.nan,
            "ebitda": float(ebitda_val) if not np.isnan(ebitda_val) else np.nan,
            "revenue_growth": float(revgrowth) if not np.isnan(revgrowth) else np.nan,
            "index_weight": float(weight) if not np.isnan(weight) else np.nan,
        })

    if not rows:
        return None

    df = pd.DataFrame(rows)
    df["permno"] = df["permno"].astype("int64")
    # Compute log market cap for more normal distribution
    df["log_market_cap"] = np.log1p(df["market_cap"].clip(lower=0))
    return df.drop_duplicates(subset=["permno"], keep="first").reset_index(drop=True)


def pull_kaggle_canonical(
    out_dir: str | Path,
    *,
    dataset: str = "andrewmvd/sp-500-stocks",
    raw_dir: str | Path | None = None,
    force_download: bool = False,
    skip_download: bool = False,
) -> str:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    raw = Path(raw_dir) if raw_dir else out / "raw_kaggle"
    raw.mkdir(parents=True, exist_ok=True)

    existing_csv = sorted(raw.rglob("*.csv"))
    should_download = not skip_download and (force_download or not existing_csv)
    if should_download:
        api = _require_kaggle_api()
        api.dataset_download_files(dataset=dataset, path=str(raw), unzip=True, force=force_download)

    csv_paths = sorted(raw.rglob("*.csv"))
    if not csv_paths:
        raise RuntimeError(
            f"No CSV files found under {raw}. Run with download enabled or provide extracted files."
        )

    price_path = _select_best_csv(csv_paths, _score_price_preview)
    if price_path is None:
        raise RuntimeError("Unable to identify a Kaggle price CSV in downloaded files.")
    constituent_candidates = [p for p in csv_paths if p != price_path]
    constituents_path = _select_best_csv(constituent_candidates, _score_constituents_preview)

    prices_raw = pd.read_csv(price_path, low_memory=False)
    constituents_raw = pd.read_csv(constituents_path, low_memory=False) if constituents_path else None
    membership, prices, sectors, benchmark, benchmark_source = build_canonical_from_frames(
        prices_raw=prices_raw,
        constituents_raw=constituents_raw,
    )

    membership.to_parquet(out / "membership_intervals.parquet", index=False)
    prices.to_parquet(out / "prices_daily.parquet", index=False)
    sectors.to_parquet(out / "sectors.parquet", index=False)
    benchmark.to_parquet(out / "benchmark_daily.parquet", index=False)

    # Extract fundamentals (market cap, EBITDA, revenue growth, index weight)
    # Rebuild symbol_to_permno from the standardized data
    _prices_std = standardize_price_table(prices_raw)
    _asset_prices = _prices_std[~_prices_std["symbol"].isin(BENCHMARK_SYMBOLS)].copy()
    _symbols = sorted(_asset_prices["symbol"].dropna().unique().tolist())
    _sym_to_permno = {symbol: i + 1 for i, symbol in enumerate(_symbols)}
    fundamentals = extract_fundamentals(raw, _sym_to_permno)
    if fundamentals is not None:
        fundamentals.to_parquet(out / "fundamentals_static.parquet", index=False)
    # Also save permno_ticker mapping for cross-referencing
    permno_ticker = pd.DataFrame([
        {"permno": pno, "ticker": sym} for sym, pno in _sym_to_permno.items()
    ])
    permno_ticker.to_parquet(out / "permno_ticker.parquet", index=False)

    pull_date = default_pull_date_utc()
    digests = [
        summarize_table("membership_intervals", membership, "start_date"),
        summarize_table("prices_daily", prices, "date"),
        summarize_table("sectors", sectors.assign(_d=pull_date), "_d"),
        summarize_table("benchmark_daily", benchmark, "date"),
    ]
    data_version_id = compute_data_version_id(pull_date=pull_date, digests=digests)
    manifest_path = out / "data_manifest.json"
    write_manifest(manifest_path, pull_date, digests, data_version_id)

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["source"] = "kaggle"
    manifest["kaggle_dataset"] = dataset
    manifest["kaggle_price_file"] = str(price_path)
    manifest["kaggle_constituents_file"] = str(constituents_path) if constituents_path else ""
    manifest["benchmark_source"] = benchmark_source
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    return data_version_id
