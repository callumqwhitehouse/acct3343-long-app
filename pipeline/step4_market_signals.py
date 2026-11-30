"""Step 4: today's market signals from Yahoo Finance (Ch 8 'searching for signals').

Short interest and insider net buying are only published as current snapshots,
so they are used in today's screen but not in the historical backtest.

Yahoo rate-limits aggressive clients, so this step is slow and polite: one
request stream, a pause between tickers, checkpoints every 50 tickers, and it
resumes where it left off if re-run.

Output: data/cache/market_signals.parquet
"""
import sys
import time
import warnings

import pandas as pd
import yfinance as yf

from config import CACHE, OUT

warnings.filterwarnings("ignore")
FIELDS = ["marketCap", "sharesOutstanding", "sharesShort", "sharesPercentSharesOut",
          "shortPercentOfFloat", "shortRatio", "heldPercentInsiders",
          "heldPercentInstitutions", "beta", "industry"]
PATH = CACHE / "market_signals.parquet"


class RateLimited(Exception):
    pass


def one(t):
    tk = yf.Ticker(t)
    try:
        info = tk.info or {}
    except Exception as ex:
        if "Rate" in str(ex) or "429" in str(ex) or "Crumb" in str(ex) or "Unauthorized" in str(ex):
            raise RateLimited(str(ex))
        info = {}
    row = {"ticker": t, **{f: info.get(f) for f in FIELDS}}
    try:
        ip = tk.insider_purchases
        if ip is not None and len(ip):
            lab = ip.iloc[:, 0].astype(str)
            def get(pattern, col):
                m = ip[lab.str.contains(pattern, case=False, regex=True)]
                return float(m[col].iloc[0]) if len(m) and pd.notna(m[col].iloc[0]) else None
            row["insider_buy_shares"] = get("^Purchases", "Shares")
            row["insider_sell_shares"] = get("^Sales", "Shares")
            row["insider_net_shares"] = get("^Net Shares", "Shares")
            row["insider_buy_trans"] = get("^Purchases", "Trans")
            row["insider_sell_trans"] = get("^Sales", "Trans")
    except Exception:
        pass
    return row


def main(min_mcap=1e9, pause=0.7):
    f = pd.read_parquet(OUT / "features.parquet", columns=["formation", "ticker", "mcap"])
    tickers = f[(f["formation"] == "current") & (f["mcap"] >= min_mcap)].sort_values("mcap", ascending=False)["ticker"]
    done = pd.read_parquet(PATH) if PATH.exists() else pd.DataFrame(columns=["ticker"])
    done = done[done.get("marketCap", pd.Series(dtype=float)).notna()] if len(done) else done
    todo = [t for t in tickers if t not in set(done["ticker"])]
    print(f"{len(tickers)} tickers, {len(todo)} to fetch")
    rows, strikes = [], 0
    for i, t in enumerate(todo):
        try:
            rows.append(one(t))
            strikes = 0
        except RateLimited:
            strikes += 1
            print(f"rate limited at {t}; cooling down ({strikes})", flush=True)
            if strikes >= 4:
                break
            time.sleep(90 * strikes)
            continue
        time.sleep(pause)
        if (i + 1) % 50 == 0 or i == len(todo) - 1:
            done = pd.concat([done, pd.DataFrame(rows)], ignore_index=True).drop_duplicates("ticker", keep="last")
            done.to_parquet(PATH, index=False)
            rows = []
            print(f"{i + 1}/{len(todo)} saved ({len(done)} total)", flush=True)
    if rows:
        done = pd.concat([done, pd.DataFrame(rows)], ignore_index=True).drop_duplicates("ticker", keep="last")
        done.to_parquet(PATH, index=False)
    print("with short data:", done["sharesPercentSharesOut"].notna().sum() if "sharesPercentSharesOut" in done else 0)


if __name__ == "__main__":
    main(*(float(a) for a in sys.argv[1:]))
