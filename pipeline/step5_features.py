"""Step 5: point-in-time features for every formation date.

For each formation date (1 July 2015 ... 1 July 2026, plus today) and each firm,
compute every course metric using ONLY 10-K data filed before that date and the
market price on that date.  Percentile ranks are left to the app, because they
depend on the universe and filters the user picks.

Outputs (read by the app):
  data/features.parquet        one row per (formation date, firm)
  data/returns_monthly.parquet monthly total returns, firms x months
  data/benchmarks.parquet      S&P 500 total return + risk-free rate, monthly
  data/fundamentals.parquet    annual history used by the company deep-dive page
"""
import numpy as np
import pandas as pd
from scipy.stats import norm

from config import CACHE, OUT, FIRST_FORMATION_YEAR, LAST_FORMATION_YEAR, MIN_STORED_MCAP

# Approximate U.S. GDP deflator (2017 = 100) for Ohlson's size term (base 1968 = 21.6)
DEFLATOR = {2008: 87.6, 2009: 88.0, 2010: 89.1, 2011: 91.0, 2012: 92.7, 2013: 94.2, 2014: 95.9,
            2015: 96.7, 2016: 97.8, 2017: 100.0, 2018: 102.3, 2019: 104.0, 2020: 105.4,
            2021: 110.2, 2022: 118.0, 2023: 122.3, 2024: 125.2, 2025: 128.0, 2026: 131.0}


def sector_from_sic(sic):
    try:
        s = int(sic)
    except (TypeError, ValueError):
        return "Other"
    if 100 <= s < 1000: return "Consumer Staples"
    if 1000 <= s < 1300 or 1400 <= s < 1500: return "Materials"
    if 1300 <= s < 1400 or 2900 <= s < 3000: return "Energy"
    if 1500 <= s < 1800: return "Industrials"
    if 2000 <= s < 2200: return "Consumer Staples"
    if 2200 <= s < 2400: return "Consumer Discretionary"
    if 2400 <= s < 2500 or 2600 <= s < 2700: return "Materials"
    if 2500 <= s < 2600: return "Consumer Discretionary"
    if 2700 <= s < 2800: return "Communication Services"
    if 2830 <= s < 2837: return "Health Care"
    if 2840 <= s < 2845: return "Consumer Staples"
    if 2800 <= s < 2900: return "Materials"
    if 3100 <= s < 3200: return "Consumer Discretionary"
    if 3000 <= s < 3400: return "Materials"
    if 3570 <= s < 3580 or 3600 <= s < 3700 and not (3630 <= s < 3640 or s == 3651): return "Information Technology"
    if 3630 <= s < 3640 or s == 3651: return "Consumer Discretionary"
    if 3710 <= s < 3720 or s == 3751: return "Consumer Discretionary"
    if 3400 <= s < 3800: return "Industrials"
    if 3840 <= s < 3852: return "Health Care"
    if 3800 <= s < 3900: return "Information Technology"
    if 3900 <= s < 4000: return "Consumer Discretionary"
    if 4000 <= s < 4800: return "Industrials"
    if 4800 <= s < 4900: return "Communication Services"
    if 4900 <= s < 5000: return "Utilities"
    if 5120 <= s < 5130: return "Health Care"
    if 5140 <= s < 5150 or 5400 <= s < 5500 or s == 5912: return "Consumer Staples"
    if 5000 <= s < 5200: return "Industrials"
    if 5200 <= s < 6000: return "Consumer Discretionary"
    if s == 6798 or 6500 <= s < 6600: return "Real Estate"
    if 6000 <= s < 6800: return "Financials"
    if 7370 <= s < 7380: return "Information Technology"
    if 7800 <= s < 7990 or s == 7812: return "Communication Services"
    if 7000 <= s < 7300 or 7990 <= s < 8000 or 8200 <= s < 8300: return "Consumer Discretionary"
    if 8000 <= s < 8100: return "Health Care"
    if 7300 <= s < 7800 or 8700 <= s < 8800: return "Industrials"
    return "Other"


def sdiv(a, b):
    a = np.asarray(a, dtype="float64"); b = np.asarray(b, dtype="float64")
    with np.errstate(divide="ignore", invalid="ignore"):
        out = a / b
    out[~np.isfinite(out)] = np.nan
    return out


def prepare_fundamentals(f):
    f = f.sort_values(["cik", "fye"]).copy()
    f["gross_profit"] = f["gross_profit"].fillna(f["revenue"] - f["cogs"])
    f["cogs"] = f["cogs"].fillna(f["revenue"] - f["gross_profit"])
    f["ebit"] = f["ebit"].fillna(f["pretax"] + f["interest_exp"].fillna(0))
    f["total_liabilities"] = f["total_liabilities"].fillna(
        f["total_assets"] - f["equity"] - f["minority"].fillna(0))
    for c in ["lt_debt", "st_debt", "lease_liab", "minority", "preferred", "st_investments",
              "dividends", "buybacks", "issuance", "capex", "rnd"]:
        f[c + "_0"] = f[c].fillna(0)
    f["total_debt"] = f["lt_debt_0"] + f["st_debt_0"]
    f["fcf"] = f["cfo"] - f["capex_0"]
    return f


def history_features(sub):
    """Per-firm metrics from the annual rows available on a formation date."""
    sub = sub.sort_values(["cik", "fye"]).copy()
    g = sub.groupby("cik")
    prev = g.shift(1)
    gap = (sub["fye"] - prev["fye"]).dt.days
    ok = gap.between(300, 430)
    prev = prev.where(ok, np.nan)

    ta, ta0 = sub["total_assets"], prev["total_assets"]
    open_ta = ta0.fillna(ta)
    sub["roa_y"] = sdiv(sub["net_income"], open_ta)
    sub["fcfa_y"] = sdiv(sub["fcf"], open_ta)
    nwc = sub["current_assets"] - sub["current_liabilities"]
    sub["roc_y"] = sdiv(sub["ebit"], (nwc.clip(lower=0).fillna(0) + sub["ppe"]))
    sub["gm_y"] = sdiv(sub["gross_profit"], sub["revenue"])

    # rolling 8-year (min 3) franchise-power inputs
    def geo(x):
        x = np.clip(x, -0.99, None)
        return np.expm1(np.log1p(x).mean())
    roll = sub.groupby("cik")
    sub["roa8"] = roll["roa_y"].transform(lambda s: s.rolling(8, min_periods=3).apply(geo, raw=True))
    sub["roc8"] = roll["roc_y"].transform(lambda s: s.clip(-1, 5).rolling(8, min_periods=3).apply(geo, raw=True))
    sub["fcf_sum8"] = roll["fcf"].transform(lambda s: s.rolling(8, min_periods=3).sum())
    sub["ebit_avg8"] = roll["ebit"].transform(lambda s: s.rolling(8, min_periods=3).mean())
    sub["ni_avg8"] = roll["net_income"].transform(lambda s: s.rolling(8, min_periods=3).mean())
    gm_g = roll["gm_y"].transform(lambda s: s / s.shift(1) - 1)
    sub["_gmg"] = gm_g
    sub["mg8"] = sub.groupby("cik")["_gmg"].transform(lambda s: s.rolling(7, min_periods=2).apply(geo, raw=True))
    sub["ms8"] = roll["gm_y"].transform(
        lambda s: s.rolling(8, min_periods=3).mean() / s.rolling(8, min_periods=3).std())
    sub["hist_years"] = roll.cumcount() + 1
    sub["hist_years"] = sub["hist_years"].clip(upper=8)

    tail_idx = sub.groupby("cik").tail(1).index
    last = sub.loc[tail_idx].set_index("cik")
    p = prev.loc[tail_idx]
    p.index = last.index
    return last, p


def fscore(c, p):
    """Piotroski F_SCORE (9 binary signals). Returns score, number computable, detail."""
    roa = sdiv(c["net_income"], p["total_assets"].fillna(c["total_assets"]))
    roa_p = sdiv(p["net_income"], p["total_assets"])
    cfo_ta = sdiv(c["cfo"], p["total_assets"].fillna(c["total_assets"]))
    lev = sdiv(c["lt_debt_0"], c["total_assets"]); lev_p = sdiv(p["lt_debt_0"], p["total_assets"])
    cr = sdiv(c["current_assets"], c["current_liabilities"]); cr_p = sdiv(p["current_assets"], p["current_liabilities"])
    gm = sdiv(c["gross_profit"], c["revenue"]); gm_p = sdiv(p["gross_profit"], p["revenue"])
    at = sdiv(c["revenue"], p["total_assets"].fillna(c["total_assets"]))
    at_p = sdiv(p["revenue"], p["total_assets"])
    sh = c["diluted_shares"].values; sh_p = p["diluted_shares"].values
    tests = {
        "f_roa": roa > 0,
        "f_cfo": cfo_ta > 0,
        "f_droa": roa > roa_p,
        "f_accrual": cfo_ta > roa,
        "f_dlever": lev <= lev_p,
        "f_dliquid": cr > cr_p,
        "f_eq_offer": sh <= sh_p * 1.005,
        "f_dmargin": gm > gm_p,
        "f_dturn": at > at_p,
    }
    avail = {
        "f_roa": np.isfinite(roa), "f_cfo": np.isfinite(cfo_ta), "f_droa": np.isfinite(roa) & np.isfinite(roa_p),
        "f_accrual": np.isfinite(cfo_ta) & np.isfinite(roa), "f_dlever": np.isfinite(lev) & np.isfinite(lev_p),
        "f_dliquid": np.isfinite(cr) & np.isfinite(cr_p), "f_eq_offer": np.isfinite(sh) & np.isfinite(sh_p),
        "f_dmargin": np.isfinite(gm) & np.isfinite(gm_p), "f_dturn": np.isfinite(at) & np.isfinite(at_p),
    }
    out = pd.DataFrame(index=c.index)
    for k in tests:
        out[k] = np.where(avail[k], tests[k].astype(float), np.nan)
    n = out.notna().sum(axis=1)
    raw = out.sum(axis=1)
    out["f_avail"] = n
    out["f_score"] = np.where(n >= 7, np.round(raw / n.replace(0, np.nan) * 9), np.nan)
    return out


def beneish(c, p):
    sales, sales_p = c["revenue"], p["revenue"]
    comps = {}
    comps["m_dsri"] = sdiv(sdiv(c["receivables"], sales), sdiv(p["receivables"], sales_p))
    gm, gm_p = sdiv(c["gross_profit"], sales), sdiv(p["gross_profit"], sales_p)
    comps["m_gmi"] = sdiv(gm_p, gm)
    aq = 1 - sdiv(c["current_assets"] + c["ppe"], c["total_assets"])
    aq_p = 1 - sdiv(p["current_assets"] + p["ppe"], p["total_assets"])
    comps["m_aqi"] = sdiv(aq, aq_p)
    comps["m_sgi"] = sdiv(sales, sales_p)
    dep = sdiv(c["dep_amort"], c["dep_amort"] + c["ppe"]); dep_p = sdiv(p["dep_amort"], p["dep_amort"] + p["ppe"])
    comps["m_depi"] = sdiv(dep_p, dep)
    comps["m_sgai"] = sdiv(sdiv(c["sga"], sales), sdiv(p["sga"], sales_p))
    lv = sdiv(c["current_liabilities"] + c["lt_debt_0"], c["total_assets"])
    lv_p = sdiv(p["current_liabilities"] + p["lt_debt_0"], p["total_assets"])
    comps["m_lvgi"] = sdiv(lv, lv_p)
    comps["m_tata"] = sdiv(c["net_income"] - c["cfo"], c["total_assets"])
    df = pd.DataFrame(comps, index=c.index)
    # Clip extreme index values (tiny denominators) to keep the score interpretable
    for k in df.columns:
        if k != "m_tata":
            df[k] = df[k].clip(0, 5)
    n = df.notna().sum(axis=1)
    filled = df.fillna({k: (0.0 if k == "m_tata" else 1.0) for k in df.columns})
    m = (-4.84 + 0.920 * filled["m_dsri"] + 0.528 * filled["m_gmi"] + 0.404 * filled["m_aqi"]
         + 0.892 * filled["m_sgi"] + 0.115 * filled["m_depi"] - 0.172 * filled["m_sgai"]
         + 4.679 * filled["m_tata"] - 0.327 * filled["m_lvgi"])
    df["m_score"] = np.where((n >= 5) & df["m_tata"].notna(), m, np.nan)
    df["probm"] = norm.cdf(df["m_score"])
    return df


def montier(c, p):
    """Montier C-Score: six 'cooking the books' warning signs (0 = clean, 6 = worst)."""
    t = {}
    t["c_ni_cfo"] = (c["net_income"] - c["cfo"]) > (p["net_income"] - p["cfo"])
    t["c_dso"] = sdiv(c["receivables"], c["revenue"]) > sdiv(p["receivables"], p["revenue"])
    t["c_dsi"] = sdiv(c["inventory"], c["cogs"]) > sdiv(p["inventory"], p["cogs"])
    oca = c["current_assets"] - c["cash"].fillna(0) - c["receivables"].fillna(0) - c["inventory"].fillna(0) - c["st_investments_0"]
    oca_p = p["current_assets"] - p["cash"].fillna(0) - p["receivables"].fillna(0) - p["inventory"].fillna(0) - p["st_investments_0"]
    t["c_oca"] = sdiv(oca, c["revenue"]) > sdiv(oca_p, p["revenue"])
    t["c_dep"] = sdiv(c["dep_amort"], c["ppe"]) < sdiv(p["dep_amort"], p["ppe"])
    t["c_growth"] = sdiv(c["total_assets"], p["total_assets"]) > 1.10
    avail = {
        "c_ni_cfo": (c["net_income"] - c["cfo"]).notna() & (p["net_income"] - p["cfo"]).notna(),
        "c_dso": np.isfinite(sdiv(c["receivables"], c["revenue"])) & np.isfinite(sdiv(p["receivables"], p["revenue"])),
        "c_dsi": np.isfinite(sdiv(c["inventory"], c["cogs"])) & np.isfinite(sdiv(p["inventory"], p["cogs"])),
        "c_oca": np.isfinite(sdiv(oca, c["revenue"])) & np.isfinite(sdiv(oca_p, p["revenue"])),
        "c_dep": np.isfinite(sdiv(c["dep_amort"], c["ppe"])) & np.isfinite(sdiv(p["dep_amort"], p["ppe"])),
        "c_growth": np.isfinite(sdiv(c["total_assets"], p["total_assets"])),
    }
    out = pd.DataFrame(index=c.index)
    for k in t:
        out[k] = np.where(avail[k], np.asarray(t[k], dtype=float), np.nan)
    out["c_avail"] = out.notna().sum(axis=1)
    out["c_score"] = np.where(out["c_avail"] >= 4, out[list(t)].sum(axis=1), np.nan)
    return out


def features_for_date(D, label, fund, shares, splits_f, px, bm, act, profiles, is_current=False):
    sub = fund[fund["filed"] <= D]
    last, p = history_features(sub)
    fresh = (D - last["fye"]).dt.days <= 548
    last, p = last[fresh], p[fresh]
    c = last

    # ---- price and point-in-time market cap
    pxD = px[px["date"] < D] if not is_current else px
    lastpx = pxD.sort_values("date").groupby("ticker").tail(1).set_index("ticker")
    if not is_current:
        lastpx = lastpx[lastpx["date"] >= D - pd.Timedelta(days=40)]
    tick = profiles.set_index("cik")["ticker"]
    c = c[c.index.isin(tick.index)].copy()
    c["ticker"] = tick.reindex(c.index).values
    c = c[c["ticker"].isin(lastpx.index)]
    p = p.loc[c.index]
    c["price"] = lastpx.loc[c["ticker"], "close"].values
    c["vol3m"] = lastpx.loc[c["ticker"], "vol3m"].values

    shD = shares[(shares["filed"] <= D) & (shares["end"] >= D - pd.Timedelta(days=460))]
    shD = shD.sort_values(["cik", "filed", "end"]).groupby("cik").tail(1).set_index("cik")
    c["shares_raw"] = shD["shares"].reindex(c.index)
    c["shares_date"] = shD["end"].reindex(c.index)
    # fall back to diluted weighted-average shares from the 10-K
    use_dil = c["shares_raw"].isna()
    c.loc[use_dil, "shares_raw"] = c.loc[use_dil, "diluted_shares"]
    c.loc[use_dil, "shares_date"] = c.loc[use_dil, "fye"]
    # split factor after the share-count date converts the count into today's split basis
    fac = []
    for t, d in zip(c["ticker"], c["shares_date"]):
        s = splits_f.get(t)
        fac.append(1.0 if s is None or pd.isna(d) else float(s[s.index > d].prod()) if len(s) else 1.0)
    c["mcap"] = c["price"] * c["shares_raw"] * np.array(fac)
    c = c[c["mcap"] >= MIN_STORED_MCAP]
    p = p.loc[c.index]

    out = pd.DataFrame(index=c.index)
    out["ticker"] = c["ticker"]
    out["fye"] = c["fye"]; out["filed"] = c["filed"]
    out["mcap"] = c["mcap"]; out["price"] = c["price"]
    for k in ["revenue", "gross_profit", "ebit", "net_income", "cfo", "fcf", "total_assets", "equity",
              "total_liabilities", "cash", "total_debt"]:
        out[k] = c[k]

    tev = c["mcap"] + c["total_debt"] + c["lease_liab_0"] + c["preferred_0"] + c["minority_0"] - c["cash"].fillna(0)
    tev = tev.where(tev > 0)
    out["tev"] = tev
    # ---- Ch 7 price ratios (yields: higher = cheaper)
    out["earnings_yield"] = sdiv(c["net_income"], c["mcap"])
    out["ebit_tev"] = sdiv(c["ebit"], tev)
    out["fcf_tev"] = sdiv(c["fcf"], tev)
    out["gp_tev"] = sdiv(c["gross_profit"], tev)
    out["book_to_market"] = sdiv(c["equity"], c["mcap"])
    out["sales_tev"] = sdiv(c["revenue"], tev)
    # ---- Ch 8 normalized
    out["norm_ebit_tev"] = sdiv(c["ebit_avg8"], tev)
    out["norm_earnings_yield"] = sdiv(c["ni_avg8"], c["mcap"])
    # ---- Ch 8 signals: share actions
    out["dividend_yield"] = sdiv(c["dividends_0"], c["mcap"])
    out["buyback_yield"] = sdiv(c["buybacks_0"] - c["issuance_0"], c["mcap"])
    out["shareholder_yield"] = out["dividend_yield"] + out["buyback_yield"]
    out["share_change"] = sdiv(c["diluted_shares"], p["diluted_shares"]) - 1

    # ---- Ch 3: earnings manipulation / accruals
    out["sta"] = sdiv(c["net_income"] - c["cfo"], c["total_assets"])
    oa = c["total_assets"] - c["cash"].fillna(0) - c["st_investments_0"]
    ol = c["total_assets"] - c["st_debt_0"] - c["lt_debt_0"] - c["minority_0"] - c["preferred_0"] - c["equity"]
    out["snoa"] = sdiv(oa - ol, c["total_assets"])
    out = out.join(beneish(c, p)).join(montier(c, p))

    # ---- Ch 4: financial distress
    wc = c["current_assets"] - c["current_liabilities"]
    tl = c["total_liabilities"]
    out["altman_z"] = (1.2 * sdiv(wc, c["total_assets"]) + 1.4 * sdiv(c["retained_earnings"], c["total_assets"])
                       + 3.3 * sdiv(c["ebit"], c["total_assets"]) + 0.6 * sdiv(c["mcap"], tl)
                       + 1.0 * sdiv(c["revenue"], c["total_assets"]))
    out["z_wc"] = sdiv(wc, c["total_assets"]); out["z_re"] = sdiv(c["retained_earnings"], c["total_assets"])
    out["z_ebit"] = sdiv(c["ebit"], c["total_assets"]); out["z_mve"] = sdiv(c["mcap"], tl)
    out["z_sales"] = sdiv(c["revenue"], c["total_assets"])
    # Campbell-Hilscher-Szilagyi probability of financial distress (QV version)
    mta = c["mcap"] + tl
    nimta = sdiv(c["net_income"] / 4.0, mta)
    tlmta = sdiv(tl, mta)
    cashmta = sdiv(c["cash"].fillna(0) + c["st_investments_0"], mta)
    book = c["equity"] + 0.1 * (c["mcap"] - c["equity"])
    mb = sdiv(mta, book.where(book > 0))
    # excess return vs S&P 500 over the prior 12 months, and relative size
    hist = px[(px["date"] < (D if not is_current else D + pd.Timedelta(days=1)))
              & (px["date"] >= D - pd.Timedelta(days=380))]
    r12 = hist.sort_values("date").groupby("ticker")["adj_close"].agg(lambda s: s.iloc[-1] / s.iloc[0] - 1)
    bmD = bm[(bm["date"] < D + pd.Timedelta(days=1)) & (bm["date"] >= D - pd.Timedelta(days=380))]
    sp12 = bmD["sp500_tr"].iloc[-1] / bmD["sp500_tr"].iloc[0] - 1 if len(bmD) > 2 else 0.0
    ret12 = r12.reindex(c["ticker"]).values
    out["ret_12m"] = ret12
    exret = (np.log1p(np.clip(ret12, -0.99, None)) - np.log1p(sp12)) / 12.0
    sp_level = bmD["sp500_price"].iloc[-1] if len(bmD) else np.nan
    # scale today's ~$57T S&P 500 total value by the index level on date D
    total_sp_mcap = 57e12 * sp_level / bm["sp500_price"].dropna().iloc[-1]
    rsize = np.log(sdiv(c["mcap"], total_sp_mcap))
    price_term = np.log(np.clip(c["price"].values, None, 15))
    lpfd = (-20.26 * nimta + 1.42 * tlmta - 7.13 * exret + 1.41 * c["vol3m"].values - 0.045 * rsize
            - 2.13 * cashmta + 0.075 * mb - 0.058 * price_term - 9.16)
    out["pfd"] = 1 / (1 + np.exp(-lpfd))
    # Ohlson O-score
    yr = min(max(D.year, 2008), 2026)
    # total assets ($ thousands) deflated by a GNP price index with 1968 = 100
    size = np.log(sdiv(c["total_assets"] / 1e3, DEFLATOR[yr] / 21.6 * 100))
    o = (-1.32 - 0.407 * size + 6.03 * sdiv(tl, c["total_assets"]) - 1.43 * sdiv(wc, c["total_assets"])
         + 0.0757 * sdiv(c["current_liabilities"], c["current_assets"]) - 1.72 * (tl > c["total_assets"]).astype(float)
         - 2.37 * sdiv(c["net_income"], c["total_assets"]) - 1.83 * sdiv(c["cfo"], tl)
         + 0.285 * ((c["net_income"] < 0) & (p["net_income"] < 0)).astype(float)
         - 0.521 * sdiv(c["net_income"] - p["net_income"], c["net_income"].abs() + p["net_income"].abs()))
    out["o_score"] = o
    out["o_prob"] = 1 / (1 + np.exp(-o))

    # ---- Ch 5: quality / franchise power
    out["roa"] = c["roa_y"]; out["cfoa"] = sdiv(c["cfo"], p["total_assets"].fillna(c["total_assets"]))
    out["gpa"] = sdiv(c["gross_profit"], c["total_assets"])
    out["gross_margin"] = c["gm_y"]
    out["op_margin"] = sdiv(c["ebit"], c["revenue"])
    out["liab_assets"] = sdiv(tl, c["total_assets"])
    out["asset_growth"] = sdiv(c["total_assets"], p["total_assets"]) - 1
    out["sales_growth"] = sdiv(c["revenue"], p["revenue"]) - 1
    out["roa8"] = c["roa8"]; out["roc8"] = c["roc8"]
    out["fcfa8"] = sdiv(c["fcf_sum8"], c["total_assets"])
    out["mg8"] = c["mg8"]; out["ms8"] = c["ms8"]
    out["hist_years"] = c["hist_years"]
    # DuPont
    avg_eq = (c["equity"] + p["equity"].fillna(c["equity"])) / 2
    out["roe"] = sdiv(c["net_income"], avg_eq.where(avg_eq > 0))
    out["dp_margin"] = sdiv(c["net_income"], c["revenue"])
    out["dp_turnover"] = sdiv(c["revenue"], (c["total_assets"] + p["total_assets"].fillna(c["total_assets"])) / 2)
    out["dp_leverage"] = sdiv((c["total_assets"] + p["total_assets"].fillna(c["total_assets"])) / 2,
                              avg_eq.where(avg_eq > 0))
    # ---- Ch 6: financial strength
    out = out.join(fscore(c, p))

    # ---- Ch 8: activism (Schedule 13D in the prior 12 months, filed before D)
    a = act[(act["date"] <= D) & (act["date"] > D - pd.Timedelta(days=365))]
    out["activist_13d"] = a.groupby("cik").size().reindex(out.index).fillna(0)

    out["date"] = D
    out["formation"] = label
    return out.reset_index()


def main():
    fund = prepare_fundamentals(pd.read_parquet(CACHE / "fundamentals.parquet"))
    shares = pd.read_parquet(CACHE / "shares.parquet").dropna()
    shares = shares[shares["shares"] > 0]
    px = pd.read_parquet(CACHE / "prices_monthly.parquet")
    splits = pd.read_parquet(CACHE / "splits.parquet")
    splits_f = {t: g.set_index("date")["ratio"] for t, g in splits.groupby("ticker")}
    bm = pd.read_parquet(CACHE / "benchmarks.parquet").sort_values("date")
    act = pd.read_parquet(CACHE / "activism.parquet")
    uni = pd.read_parquet(CACHE / "universe.parquet")
    prof = pd.read_parquet(CACHE / "profiles.parquet")
    profiles = uni.merge(prof, on="cik", how="left")
    profiles["sector"] = profiles["sic"].map(sector_from_sic)

    feats = []
    for y in range(FIRST_FORMATION_YEAR, LAST_FORMATION_YEAR + 1):
        D = pd.Timestamp(f"{y}-07-01")
        f = features_for_date(D, f"{y}-07", fund, shares, splits_f, px, bm, act, profiles)
        print(D.date(), len(f))
        feats.append(f)
    today = px["date"].max()
    f = features_for_date(pd.Timestamp.today().normalize(), "current", fund, shares, splits_f, px, bm, act,
                          profiles, is_current=True)
    print("current", len(f))
    feats.append(f)
    feats = pd.concat(feats, ignore_index=True)
    feats = feats.merge(profiles[["cik", "name", "exchange", "sic", "sic_desc", "sector"]], on="cik", how="left")

    # Today's market signals (short interest, insider net buying)
    try:
        ms = pd.read_parquet(CACHE / "market_signals.parquet")
        keep = ["ticker", "marketCap", "sharesPercentSharesOut", "shortPercentOfFloat", "shortRatio",
                "heldPercentInsiders", "heldPercentInstitutions", "beta", "industry",
                "insider_buy_shares", "insider_sell_shares", "insider_net_shares",
                "insider_buy_trans", "insider_sell_trans"]
        ms = ms[[k for k in keep if k in ms.columns]]
        cur = feats["formation"] == "current"
        add = feats.loc[cur, ["ticker"]].merge(ms, on="ticker", how="left")
        for k in ms.columns:
            if k != "ticker":
                feats.loc[cur, k] = add[k].values
        # Prefer Yahoo's live market cap for today's screen when the two disagree badly
        yc = feats.loc[cur, "marketCap"]
        bad = cur & feats["marketCap"].notna() & ((feats["mcap"] / feats["marketCap"] - 1).abs() > 0.5)
        print("current mcaps replaced by Yahoo:", int(bad.sum()))
        feats.loc[bad, "mcap"] = feats.loc[bad, "marketCap"]
    except FileNotFoundError:
        print("no market signals file; skipping")

    float_cols = feats.select_dtypes("number").columns
    feats[float_cols] = feats[float_cols].astype("float32")
    feats["cik"] = feats["cik"].astype("int64")
    feats.to_parquet(OUT / "features.parquet", index=False)

    # Monthly total returns for every firm that ever appears (for the backtest)
    tick = feats["ticker"].unique()
    w = px[px["ticker"].isin(tick) & (px["date"] >= f"{FIRST_FORMATION_YEAR}-05-31")]
    w = w.pivot(index="date", columns="ticker", values="adj_close").sort_index()
    rets = w.pct_change(fill_method=None).iloc[1:]
    rets = rets.clip(-0.95, 5.0).astype("float32")
    rets.index.name = "date"
    rets.reset_index().to_parquet(OUT / "returns_monthly.parquet", index=False)

    b = bm.copy()
    b["sp500_ret"] = b["sp500_tr"].pct_change()
    b["rf_month"] = (b["rf_yield"] / 100.0) / 12.0
    b[["date", "sp500_ret", "rf_month", "sp500_tr", "sp500_price"]].dropna(subset=["sp500_ret"]) \
        .to_parquet(OUT / "benchmarks.parquet", index=False)

    # Annual history for the company deep-dive page (current universe only)
    cur_ciks = feats.loc[feats["formation"] == "current", "cik"].unique()
    hcols = ["cik", "fye", "filed", "revenue", "gross_profit", "ebit", "net_income", "cfo", "fcf", "capex",
             "total_assets", "equity", "total_liabilities", "total_debt", "cash", "dividends", "buybacks",
             "diluted_shares", "current_assets", "current_liabilities", "receivables", "inventory", "ppe"]
    h = fund[fund["cik"].isin(cur_ciks) & (fund["fye"] >= "2012-01-01")][hcols]
    num = h.select_dtypes("number").columns.drop("cik")
    h[num] = h[num].astype("float32")
    h.to_parquet(OUT / "fundamentals.parquet", index=False)
    print("done:", feats.shape, rets.shape)


if __name__ == "__main__":
    main()
