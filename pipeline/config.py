"""Shared settings for the data pipeline."""
from pathlib import Path
import os

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
CACHE = ROOT / "data" / "cache"
OUT = ROOT / "data"            # processed parquet files the app reads
for p in (RAW, CACHE, OUT):
    p.mkdir(parents=True, exist_ok=True)

# SEC asks automated clients for a descriptive User-Agent.  Override with
# the SEC_USER_AGENT environment variable if you want your own contact.
SEC_UA = os.environ.get("SEC_USER_AGENT", "ACCT3343 Student Screener admin@example.com")

# Course rule (Ch 10): form portfolios on 1 July, hold 12 months.
FIRST_FORMATION_YEAR = 2015
LAST_FORMATION_YEAR = 2026          # 2026 formation is a partial (year-to-date) holding period
PRICE_START = "2013-06-01"

# Firms must be at least this large on a formation date to enter the
# pipeline's stored universe (the app lets the user raise the floor).
MIN_STORED_MCAP = 300e6
