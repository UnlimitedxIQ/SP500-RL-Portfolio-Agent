from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from ..constants import REQUIRED_TABLES
from .schemas import (
    DataBundle,
    validate_benchmark,
    validate_fundamentals,
    validate_fundamentals_quarterly,
    validate_macro,
    validate_membership,
    validate_prices,
    validate_sectors,
)


def _read_table(path: Path) -> pd.DataFrame:
    if path.suffix.lower() == ".parquet":
        return pd.read_parquet(path)
    if path.suffix.lower() == ".csv":
        return pd.read_csv(path)
    raise ValueError(f"Unsupported table format: {path}")


def load_canonical_data(data_dir: str | Path, require_manifest: bool = True) -> DataBundle:
    root = Path(data_dir)
    for table in REQUIRED_TABLES:
        table_path = root / table
        if not table_path.exists():
            raise FileNotFoundError(f"Missing required canonical table: {table_path}")

    membership = validate_membership(_read_table(root / "membership_intervals.parquet"))
    prices = validate_prices(_read_table(root / "prices_daily.parquet"))
    sectors = validate_sectors(_read_table(root / "sectors.parquet"))
    benchmark = validate_benchmark(_read_table(root / "benchmark_daily.parquet"))

    manifest_path = root / "data_manifest.json"
    if require_manifest and not manifest_path.exists():
        raise FileNotFoundError("Missing data_manifest.json required for data_version_id")
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        data_version_id = str(manifest.get("data_version_id", "unknown"))
    else:
        data_version_id = "unknown"

    fundamentals = None
    fundamentals_path = root / "fundamentals_static.parquet"
    if fundamentals_path.exists():
        fundamentals = validate_fundamentals(_read_table(fundamentals_path))

    macro = None
    macro_path = root / "macro_daily.parquet"
    if macro_path.exists():
        macro = validate_macro(_read_table(macro_path))

    fundamentals_quarterly = None
    fq_path = root / "fundamentals_quarterly.parquet"
    if fq_path.exists():
        fundamentals_quarterly = validate_fundamentals_quarterly(_read_table(fq_path))

    ibes_estimates = None
    ibes_path = root / "ibes_estimates.parquet"
    if ibes_path.exists():
        ibes_estimates = _read_table(ibes_path)
        ibes_estimates["date"] = pd.to_datetime(ibes_estimates["date"], errors="coerce").dt.normalize()

    return DataBundle(
        membership=membership,
        prices=prices,
        sectors=sectors,
        benchmark=benchmark,
        data_version_id=data_version_id,
        fundamentals=fundamentals,
        macro=macro,
        fundamentals_quarterly=fundamentals_quarterly,
        ibes_estimates=ibes_estimates,
    )
