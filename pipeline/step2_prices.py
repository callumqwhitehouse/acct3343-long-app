"""Step 2: daily prices from Yahoo Finance -> monthly price file.

For each ticker we keep, at every month end:
  close      split-adjusted close (used with share counts for market cap)
  adj_close  split- and dividend-adjusted close (total return)
  vol3m      annualised std. dev. of daily returns over the prior 63 trading days
and a table of stock splits so historical market caps can be rebuilt.

Outputs: data/cache/prices_monthly.parquet, data/cache/splits.parquet,
         data/cache/benchmarks.parquet
"""
import time
import warnings

import numpy as np
import pandas as pd
import yfinance as yf

from config import CACHE, PRICE_START

warnings.filterwarnings("ignore")
CHUNK = 80


def download(tickers, **kw):
    for attempt in range(4):
        try:
            return yf.download(tickers, start=PRICE_START, interval="1d", auto_adjust=False,
                               actions=True, group_by="column", threads=True, progress=False, **kw)
        except Exception as ex:  # transient Yahoo errors / rate limits
            print("retry", attempt, ex)
            time.sleep(10 * (attempt + 1))
    return pd.DataFrame()


def summarise(raw, tickers):
    monthly, splits = [], []
    if raw is None or raw.empty:
        return monthly, splits
    for t in tickers:
        try:
            c = raw["Close"][t].dropna()
            a = raw["Adj Close"][t].dropna()
        except KeyError:
            continue
        if len(c) < 30:
            continue
        r = c.pct_change()
        vol = r.rolling(63, min_periods=40).std() * np.sqrt(252)
        m = pd.DataFrame({"close": c, "adj_close": a, "vol3m": vol}).resample("ME").last()
        m = m.dropna(subset=["close"])
        m["ticker"] = t
        monthly.append(m.reset_index(names="date"))
        if "Stock Splits" in raw:
            s = raw["Stock Splits"][t]
            s = s[(s > 0) & s.notna()]
            for d, v in s.items():
                splits.append({"ticker": t, "date": d, "ratio": float(v)})
    return monthly, splits


def main():
    uni = pd.read_parquet(CACHE / "universe.parquet")
    tickers = sorted(uni["ticker"].unique())
    print("tickers:", len(tickers))
    monthly, splits = [], []
    for i in range(0, len(tickers), CHUNK):
        chunk = tickers[i:i + CHUNK]
        raw = download(chunk)
        m, s = summarise(raw, chunk)
        monthly += m
        splits += s
        print(f"{i + len(chunk)}/{len(tickers)}  ok={len(m)}")
        time.sleep(1)
    pm = pd.concat(monthly, ignore_index=True)
    pm["date"] = pd.to_datetime(pm["date"]).dt.tz_localize(None)
    pm.to_parquet(CACHE / "prices_monthly.parquet", index=False)
    sp = pd.DataFrame(splits, columns=["ticker", "date", "ratio"])
    sp["date"] = pd.to_datetime(sp["date"]).dt.tz_localize(None)
    sp.to_parquet(CACHE / "splits.parquet", index=False)

    # Benchmarks: S&P 500 total return, S&P 500 price, 13-week T-bill yield (risk-free)
    b = yf.download(["^SP500TR", "^GSPC", "^IRX"], start=PRICE_START, interval="1d",
                    auto_adjust=False, progress=False)["Close"]
    bm = b.resample("ME").last()
    bm.index = bm.index.tz_localize(None)
    bm = bm.rename(columns={"^GSPC": "sp500_price", "^IRX": "rf_yield", "^SP500TR": "sp500_tr"})
    bm.reset_index(names="date").to_parquet(CACHE / "benchmarks.parquet", index=False)
    print("tickers with prices:", pm["ticker"].nunique())


if __name__ == "__main__":
    main()
