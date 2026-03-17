from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd


@dataclass(frozen=True)
class TableDigest:
    table_name: str
    rows: int
    min_date: str
    max_date: str


def summarize_table(table_name: str, df: pd.DataFrame, date_col: str) -> TableDigest:
    if df.empty:
        min_date = ""
        max_date = ""
    else:
        min_date = str(pd.to_datetime(df[date_col]).min().date())
        max_date = str(pd.to_datetime(df[date_col]).max().date())
    return TableDigest(
        table_name=table_name,
        rows=int(len(df)),
        min_date=min_date,
        max_date=max_date,
    )


def compute_data_version_id(pull_date: str, digests: list[TableDigest]) -> str:
    payload = {
        "pull_date": pull_date,
        "tables": [
            {
                "table_name": d.table_name,
                "rows": d.rows,
                "min_date": d.min_date,
                "max_date": d.max_date,
            }
            for d in sorted(digests, key=lambda x: x.table_name)
        ],
    }
    blob = json.dumps(payload, sort_keys=True).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()[:20]


def default_pull_date_utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d")


def write_manifest(
    out_path: str | Path,
    pull_date: str,
    digests: list[TableDigest],
    data_version_id: str,
) -> None:
    payload: dict[str, Any] = {
        "pull_date": pull_date,
        "data_version_id": data_version_id,
        "tables": [
            {
                "table_name": d.table_name,
                "rows": d.rows,
                "min_date": d.min_date,
                "max_date": d.max_date,
            }
            for d in digests
        ],
    }
    Path(out_path).write_text(json.dumps(payload, indent=2), encoding="utf-8")
