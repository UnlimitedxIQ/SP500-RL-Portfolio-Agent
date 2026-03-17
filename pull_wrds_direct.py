#!/usr/bin/env python
"""Direct WRDS pull bypassing interactive prompts."""

import os
import sys
from pathlib import Path

# Credentials come from WRDS_USERNAME / WRDS_PASSWORD env vars

# Monkey-patch wrds to skip interactive prompts
import io
import wrds  # type: ignore

original_get_creds = wrds.sql.Connection._Connection__get_user_credentials

def patched_get_creds(self):
    """Return credentials from environment, skip interactive prompt."""
    username = os.getenv('WRDS_USERNAME', '')
    password = os.getenv('WRDS_PASSWORD', '')
    if password:
        return username, password
    return original_get_creds(self)

wrds.sql.Connection._Connection__get_user_credentials = patched_get_creds

# Now run the pull
from sp500_rl.data.wrds_pull import pull_wrds_canonical

print('Starting WRDS pull...')
print('Pulling: CRSP prices + shares_out, Compustat quarterly, IBES estimates, membership, sectors, benchmark')
print()

try:
    pull_wrds_canonical('data/wrds', '2000-01-01')
    print('\n✓ WRDS data pull complete!')
    print('\nFiles created in data/wrds/:')
    for f in sorted(os.listdir('data/wrds')):
        if f.endswith(('.parquet', '.json')):
            size_mb = os.path.getsize(f'data/wrds/{f}') / 1024 / 1024
            print(f'  - {f:40s} {size_mb:8.1f} MB')
except Exception as e:
    print(f'\n✗ Error: {e}', file=sys.stderr)
    sys.exit(1)
