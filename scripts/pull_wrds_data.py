from __future__ import annotations

import argparse

from sp500_rl.data.wrds_pull import pull_wrds_canonical


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Pull canonical WRDS/CRSP tables for PRD V1.")
    parser.add_argument("--out-dir", default="data", help="Output directory for canonical tables.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data_version_id = pull_wrds_canonical(out_dir=args.out_dir)
    print(f"data_version_id={data_version_id}")


if __name__ == "__main__":
    main()
