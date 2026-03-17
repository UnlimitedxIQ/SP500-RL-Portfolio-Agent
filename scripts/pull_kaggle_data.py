from __future__ import annotations

import argparse

from sp500_rl.data.kaggle_pull import pull_kaggle_canonical


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Pull canonical tables from a Kaggle S&P 500 dataset.")
    parser.add_argument("--out-dir", default="data", help="Output directory for canonical tables.")
    parser.add_argument(
        "--dataset",
        default="andrewmvd/sp-500-stocks",
        help="Kaggle dataset slug in owner/name form.",
    )
    parser.add_argument(
        "--raw-dir",
        default="data/raw/kaggle",
        help="Directory for downloaded/extracted Kaggle CSV files.",
    )
    parser.add_argument(
        "--force-download",
        action="store_true",
        help="Force redownload even if files already exist in raw-dir.",
    )
    parser.add_argument(
        "--skip-download",
        action="store_true",
        help="Skip Kaggle API download and only transform CSVs already in raw-dir.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data_version_id = pull_kaggle_canonical(
        out_dir=args.out_dir,
        dataset=args.dataset,
        raw_dir=args.raw_dir,
        force_download=args.force_download,
        skip_download=args.skip_download,
    )
    print(f"data_version_id={data_version_id}")


if __name__ == "__main__":
    main()
