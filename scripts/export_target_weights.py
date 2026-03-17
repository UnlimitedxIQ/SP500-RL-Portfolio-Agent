from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export symbol-level target weights from run artifacts")
    parser.add_argument("--weights-csv", required=True, help="Path to weights_monthly.csv")
    parser.add_argument(
        "--mapping",
        default="data/permno_ticker.parquet",
        help="Path to permno->ticker parquet mapping",
    )
    parser.add_argument("--date", default=None, help="Rebalance date to export (defaults to latest)")
    parser.add_argument(
        "--out",
        default="tmp/latest_target_weights.csv",
        help="Output CSV with symbol,target_weight,date,source_permno",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    weights = pd.read_csv(args.weights_csv)
    mapping = pd.read_parquet(args.mapping)

    required_weights = {"date", "permno", "weight"}
    required_mapping = {"permno", "ticker"}
    if required_weights - set(weights.columns):
        raise ValueError(f"weights file missing columns: {sorted(required_weights - set(weights.columns))}")
    if required_mapping - set(mapping.columns):
        raise ValueError(f"mapping file missing columns: {sorted(required_mapping - set(mapping.columns))}")

    export_date = args.date or str(pd.to_datetime(weights["date"]).max().date())
    selected = weights.loc[weights["date"] == export_date, ["date", "permno", "weight"]].copy()
    if selected.empty:
        raise ValueError(f"no rows found for date={export_date}")

    merged = selected.merge(mapping[["permno", "ticker"]], on="permno", how="left")
    missing = merged["ticker"].isna()
    if bool(missing.any()):
        unresolved = merged.loc[missing, "permno"].astype(int).tolist()
        raise ValueError(f"missing ticker mapping for permnos: {unresolved[:10]}")

    merged["symbol"] = merged["ticker"].astype(str).str.upper().str.strip()
    out_df = (
        merged.groupby(["date", "symbol"], as_index=False)
        .agg(target_weight=("weight", "sum"), source_permno=("permno", "first"))
        .sort_values(["target_weight", "symbol"], ascending=[False, True], kind="stable")
    )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(out_path, index=False)
    print(f"wrote {out_path} with {len(out_df)} symbols for date {export_date}")


if __name__ == "__main__":
    main()
