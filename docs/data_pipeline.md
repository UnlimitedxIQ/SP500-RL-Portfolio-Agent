# Data Pipeline

Canonical tables (PRD 1.2) in `data/`:

- `membership_intervals.parquet`
- `prices_daily.parquet`
- `sectors.parquet`
- `benchmark_daily.parquet`
- `data_manifest.json`

Pull command:

```powershell
# Default (Kaggle)
python scripts/pull_kaggle_data.py --out-dir data --dataset andrewmvd/sp-500-stocks

# Optional (WRDS/CRSP)
python scripts/pull_wrds_data.py --out-dir data
```

The manifest includes pull date, row counts, min/max dates, and `data_version_id`.
