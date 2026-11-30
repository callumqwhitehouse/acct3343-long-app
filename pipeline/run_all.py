"""Rebuild every data file the app reads (about 30 minutes).

1. Download the SEC bulk XBRL file first:
     curl -A "Your Name you@example.com" -o data/raw/companyfacts.zip \
          https://www.sec.gov/Archives/edgar/daily-index/xbrl/companyfacts.zip
     curl -A "Your Name you@example.com" -o data/raw/company_tickers_exchange.json \
          https://www.sec.gov/files/company_tickers_exchange.json
2. python pipeline/run_all.py
"""
import runpy
from pathlib import Path

HERE = Path(__file__).parent
# step5 runs twice: first to find today's universe, then again to merge today's market signals
for step in ["step1_fundamentals", "step2_prices", "step3_submissions", "step5_features",
             "step4_market_signals", "step5_features"]:
    print(f"==== {step}")
    runpy.run_path(str(HERE / f"{step}.py"), run_name="__main__")
