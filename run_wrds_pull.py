#!/usr/bin/env python
"""Helper script to run WRDS pull with interactive credential prompt."""

import os
import getpass
from sp500_rl.data.wrds_pull import pull_wrds_canonical

def main():
    # Get credentials
    username = input("Enter WRDS username [brysonsmith]: ").strip() or "brysonsmith"
    password = getpass.getpass("Enter WRDS password: ")

    # Set environment variables
    os.environ["WRDS_USERNAME"] = username
    os.environ["WRDS_PASSWORD"] = password
    os.environ["WRDS_ALLOW_INTERACTIVE"] = "1"

    print(f"\nStarting WRDS pull for {username}...")
    print("Pulling: CRSP prices, membership, sectors, Compustat fundamentals, IBES estimates...")

    try:
        pull_wrds_canonical("data/wrds", "2000-01-01")
        print("\n✓ WRDS pull complete!")
        print("  - data/wrds/prices_daily.parquet")
        print("  - data/wrds/membership_intervals.parquet")
        print("  - data/wrds/sectors.parquet")
        print("  - data/wrds/fundamentals_quarterly.parquet")
        print("  - data/wrds/ibes_estimates.parquet")
        print("  - data/wrds/benchmark_daily.parquet")
    except Exception as e:
        print(f"\n✗ WRDS pull failed: {e}")
        raise

if __name__ == "__main__":
    main()
