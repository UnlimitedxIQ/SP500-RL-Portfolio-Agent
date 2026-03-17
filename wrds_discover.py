#!/usr/bin/env python
"""Discover what WRDS libraries and tables are accessible."""

import os

import wrds

# Monkey-patch to skip prompts — credentials come from WRDS_USERNAME / WRDS_PASSWORD env vars
original_get_creds = wrds.sql.Connection._Connection__get_user_credentials
def patched_get_creds(self):
    username = os.getenv('WRDS_USERNAME')
    password = os.getenv('WRDS_PASSWORD')
    if username and password:
        return username, password
    return original_get_creds(self)
wrds.sql.Connection._Connection__get_user_credentials = patched_get_creds

print("Connecting to WRDS...")
db = wrds.Connection()
print("Connected!\n")

# List all available libraries
print("=" * 60)
print("AVAILABLE WRDS LIBRARIES")
print("=" * 60)
try:
    libs = db.list_libraries()
    libs_sorted = sorted(libs)
    print(f"Total: {len(libs_sorted)} libraries\n")
    for lib in libs_sorted:
        print(f"  {lib}")
except Exception as e:
    print(f"Error listing libraries: {e}")

# Check specific libraries we care about
print("\n" + "=" * 60)
print("TABLES IN KEY LIBRARIES")
print("=" * 60)

key_libs = ['crsp', 'crsp_a_stock', 'crsp_a_indexes', 'comp', 'compa', 'comp_na_daily_all',
            'ibes', 'ff', 'frb', 'contrib_general']

for lib in key_libs:
    print(f"\n--- {lib} ---")
    try:
        tables = db.list_tables(library=lib)
        if tables:
            for t in sorted(tables):
                print(f"  {t}")
        else:
            print("  (no tables or no access)")
    except Exception as e:
        print(f"  ACCESS DENIED or not available: {type(e).__name__}")

# Try specific queries we need
print("\n" + "=" * 60)
print("QUERY ACCESS TESTS")
print("=" * 60)

test_queries = [
    ("S&P 500 membership (crsp.dsp500list)", "SELECT COUNT(*) as n FROM crsp.dsp500list"),
    ("CRSP daily stock file (crsp.dsf)", "SELECT COUNT(*) as n FROM crsp.dsf WHERE date > '2024-01-01'"),
    ("CRSP stock header (crsp.dsenames)", "SELECT COUNT(*) as n FROM crsp.dsenames"),
    ("CRSP monthly stock (crsp.msf)", "SELECT COUNT(*) as n FROM crsp.msf WHERE date > '2024-01-01'"),
    ("Compustat fundq (comp.fundq)", "SELECT COUNT(*) as n FROM comp.fundq WHERE datadate > '2024-01-01'"),
    ("Compustat funda (comp.funda)", "SELECT COUNT(*) as n FROM comp.funda WHERE datadate > '2024-01-01'"),
    ("CCM link (crsp.ccmxpf_lnkhist)", "SELECT COUNT(*) as n FROM crsp.ccmxpf_lnkhist"),
    ("CRSP stock names (crsp.stocknames)", "SELECT COUNT(*) as n FROM crsp.stocknames"),
    ("IBES statsum (ibes.statsum_epsus)", "SELECT COUNT(*) as n FROM ibes.statsum_epsus WHERE statpers > '2024-01-01'"),
    ("IBES actuals (ibes.actu_epsus)", "SELECT COUNT(*) as n FROM ibes.actu_epsus"),
    ("Fama-French factors (ff.fivefactors_daily)", "SELECT COUNT(*) as n FROM ff.fivefactors_daily"),
    ("SPY benchmark (crsp.dsf permno=84398)", "SELECT COUNT(*) as n FROM crsp.dsf WHERE permno = 84398 AND date > '2024-01-01'"),
]

for name, query in test_queries:
    try:
        result = db.raw_sql(query)
        count = result.iloc[0, 0] if len(result) > 0 else 0
        print(f"  OK  {name}: {count:,} rows")
    except Exception as e:
        err_msg = str(e).split('\n')[0][:80]
        print(f"  NO  {name}: {err_msg}")

db.close()
print("\nDone.")
