"""Backtest (Ch 10): form portfolios every 1 July from information already filed,
hold for 12 months, measure returns against the S&P 500 total-return index.

Portfolios are equal-weighted at formation and then buy-and-hold for the year
(no monthly rebalancing).  A stock with no price after formation (e.g. acquired)
is treated as cash for the rest of that year.
"""
import numpy as np
import pandas as pd


def formation_date(label):
    return pd.Timestamp(f"{label[:4]}-07-01")


def holding_months(rets_index, label):
    d0 = formation_date(label)
    d1 = d0 + pd.DateOffset(years=1)
    return rets_index[(rets_index > d0) & (rets_index <= d1)]


def portfolio_returns(rets, tickers, months):
    tickers = [t for t in tickers if t in rets.columns]
    if not tickers or len(months) == 0:
        return pd.Series(0.0, index=months)
    R = rets.loc[months, tickers].fillna(0.0).to_numpy(dtype="float64")
    G = np.cumprod(1 + R, axis=0)
    V = G.mean(axis=1)
    prev = np.concatenate([[1.0], V[:-1]])
    return pd.Series(V / prev - 1, index=months)


def forward_returns(rets, labels):
    """12-month buy-and-hold total return for every stock after each formation date."""
    out = {}
    for L in labels:
        m = holding_months(rets.index, L)
        if len(m) == 0:
            continue
        out[L] = (1 + rets.loc[m].fillna(0.0)).prod() - 1
    return out


def run(scored, rets, bench, top_n=0):
    labels = sorted(l for l in scored["formation"].unique() if l != "current")
    series = {"BUY": [], "SELL": [], "Universe (equal-weight)": []}
    yearly = []
    for L in labels:
        months = holding_months(rets.index, L)
        if len(months) == 0:
            continue
        d = scored[scored["formation"] == L]
        b = d[d["signal"] == "BUY"].sort_values("buy_score", ascending=False)
        s = d[d["signal"] == "SELL"].sort_values(["speculative", "sell_score"], ascending=[True, False])
        if top_n:
            b, s = b.head(top_n), s.head(top_n)
        rb = portfolio_returns(rets, b["ticker"], months)
        rs = portfolio_returns(rets, s["ticker"], months)
        ru = portfolio_returns(rets, d["ticker"], months)
        series["BUY"].append(rb); series["SELL"].append(rs); series["Universe (equal-weight)"].append(ru)
        bm = bench.set_index("date").reindex(months)
        yearly.append({
            "formation": L, "months": len(months), "n_buy": len(b), "n_sell": len(s), "n_universe": len(d),
            "BUY": (1 + rb).prod() - 1, "SELL": (1 + rs).prod() - 1,
            "Universe (equal-weight)": (1 + ru).prod() - 1,
            "S&P 500": (1 + bm["sp500_ret"].fillna(0)).prod() - 1,
        })
    monthly = pd.DataFrame({k: pd.concat(v) for k, v in series.items()})
    bm = bench.set_index("date").reindex(monthly.index)
    monthly["S&P 500"] = bm["sp500_ret"].fillna(0).values
    monthly["Long BUY / short SELL"] = monthly["BUY"] - monthly["SELL"]
    monthly["rf"] = bm["rf_month"].fillna(0).values
    yearly = pd.DataFrame(yearly)
    yearly["Long BUY / short SELL"] = yearly["BUY"] - yearly["SELL"]
    yearly["BUY vs S&P 500"] = yearly["BUY"] - yearly["S&P 500"]
    return monthly, yearly


def stats(r, rf, mkt):
    """Course performance measures (Ch 7): CAGR, Sharpe, Sortino, CAPM alpha/beta, drawdowns."""
    r = pd.Series(r).astype(float)
    n = len(r)
    if n < 3:
        return {}
    ex = r - rf
    wealth = (1 + r).cumprod()
    cagr = wealth.iloc[-1] ** (12 / n) - 1
    vol = r.std() * np.sqrt(12)
    sharpe = ex.mean() / ex.std() * np.sqrt(12) if ex.std() > 0 else np.nan
    downside = np.sqrt((np.minimum(ex, 0) ** 2).mean()) * np.sqrt(12)
    sortino = ex.mean() * 12 / downside if downside > 0 else np.nan
    dd = wealth / wealth.cummax() - 1
    mex = mkt - rf
    X = np.column_stack([np.ones(n), mex])
    coef, res, *_ = np.linalg.lstsq(X, ex, rcond=None)
    resid = ex - X @ coef
    s2 = (resid ** 2).sum() / max(n - 2, 1)
    cov = s2 * np.linalg.inv(X.T @ X)
    t_alpha = coef[0] / np.sqrt(cov[0, 0]) if cov[0, 0] > 0 else np.nan
    return {
        "CAGR": cagr, "Volatility": vol, "Sharpe": sharpe, "Sortino": sortino,
        "CAPM alpha (annual)": coef[0] * 12, "Alpha t-stat": t_alpha, "Beta": coef[1],
        "Max drawdown": dd.min(), "Best month": r.max(), "Worst month": r.min(),
        "Profitable months": (r > 0).mean(), "Growth of $10,000": 10000 * wealth.iloc[-1],
    }


def stats_table(monthly, cols):
    rows = {}
    for c in cols:
        rows[c] = stats(monthly[c], monthly["rf"], monthly["S&P 500"])
    return pd.DataFrame(rows)


def drawdowns(monthly, cols):
    w = (1 + monthly[cols]).cumprod()
    return w / w.cummax() - 1


def bucket_returns(scored, fwd, metric, q=10, ascending=True):
    """Average 12-month return by quantile bucket of `metric` for each formation.

    Bucket 1 = lowest metric value, bucket q = highest.  Returns a DataFrame
    (formation x bucket) of equal-weighted returns.
    """
    rows = []
    for L, d in scored.groupby("formation"):
        if L not in fwd:
            continue
        x = d[["ticker", metric]].dropna()
        if len(x) < q * 5:
            continue
        b = pd.qcut(x[metric].rank(method="first"), q, labels=range(1, q + 1))
        r = fwd[L].reindex(x["ticker"]).values
        g = pd.Series(r, index=x.index).groupby(b, observed=True).mean()
        g.name = L
        rows.append(g)
    return pd.DataFrame(rows)


def cagr_from_yearly(yr):
    """Compound a column of yearly returns into an annual rate (partial years weighted)."""
    yr = yr.dropna()
    if yr.empty:
        return np.nan
    return (1 + yr).prod() ** (1 / len(yr)) - 1
