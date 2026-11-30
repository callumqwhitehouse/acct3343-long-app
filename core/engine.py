"""Screening engine: turns raw point-in-time metrics into ranks, flags and signals.

Everything is computed per formation date (groupby "formation"), so the same
rules run on today's data and on every historical July 1 in the backtest.
Percentile convention: higher = better for an investor (cheaper, safer,
cleaner, higher quality), unless the column name ends in "_risk".
"""
from dataclasses import dataclass, field, asdict

import numpy as np
import pandas as pd

VALUE_RATIOS = {
    "ebit_tev": "EBIT / TEV (enterprise yield)",
    "norm_ebit_tev": "Normalized EBIT / TEV (8-yr avg)",
    "fcf_tev": "FCF / TEV",
    "gp_tev": "Gross profit / TEV",
    "earnings_yield": "Earnings yield (E / M)",
    "norm_earnings_yield": "Normalized earnings yield (8-yr)",
    "book_to_market": "Book-to-market",
    "sales_tev": "Sales / TEV",
}

DEFAULT_SECTORS_EXCLUDED = ["Financials", "Real Estate"]


@dataclass
class Settings:
    # universe
    min_mcap_b: float = 1.0
    sectors: tuple = ()
    # step 1: manipulation (Ch 3)
    accrual_cut: float = 0.05          # exclude worst X% on COMBOACCRUAL
    use_mscore: bool = True
    m_thresh: float = -1.78
    use_cscore: bool = False
    c_max: int = 5
    # step 2: distress (Ch 4)
    pfd_cut: float = 0.05              # exclude worst X% on PFD
    use_altman: bool = False
    z_min: float = 1.81
    use_ohlson: bool = False
    o_max: float = 0.50
    # step 3: value (Ch 7-8)
    value_measure: str = "ebit_tev"    # one ratio key or "composite"
    composite: tuple = ("ebit_tev", "fcf_tev", "gp_tev", "earnings_yield", "book_to_market")
    cheap_cut: float = 0.10            # cheapest X% = value candidates
    expensive_cut: float = 0.10        # most expensive X% = SELL candidates
    # step 4: quality (Ch 5-6)
    quality_keep: float = 0.50         # keep top X% quality among cheap, clean firms
    min_fscore: int = 5
    # step 5: signals (Ch 8)
    require_buybacks: bool = False
    max_short_pct: float = 0.20        # exclude BUYs with short interest above this (today only)
    require_insider_buying: bool = False
    # SELL
    min_red_flags: int = 2
    include_speculative: bool = True
    # portfolio construction for the backtest
    top_n: int = 0                     # 0 = hold every candidate, else top N by rank

    def key(self):
        return tuple(sorted((k, tuple(v) if isinstance(v, (list, tuple)) else v)
                            for k, v in asdict(self).items()))


PRESETS = {
    "Course default (Quantitative Value)": {},
    "Deep value": dict(value_measure="composite", cheap_cut=0.05, quality_keep=0.6, min_fscore=4),
    "Quality first": dict(cheap_cut=0.20, quality_keep=0.30, min_fscore=7, use_altman=True),
    "Forensic / strict": dict(accrual_cut=0.15, use_cscore=True, c_max=4, pfd_cut=0.10,
                              use_altman=True, use_ohlson=True, min_red_flags=3),
}

RED_FLAGS = {
    "rf_accruals": "Poor accrual quality (worst 20% STA + SNOA)",
    "rf_mscore": "Beneish M-score above −1.78",
    "rf_cscore": "Montier C-score of 4+ / 6",
    "rf_distress": "Altman Z in the distress zone (< 1.81)",
    "rf_fscore": "Weak financial strength (F_SCORE ≤ 3)",
    "rf_franchise": "Weak franchise (bottom 20% franchise power)",
    "rf_fcf": "Negative free cash flow",
    "rf_dilution": "Share count up more than 5% in a year",
    "rf_growth": "Asset growth in the top 10% (empire building)",
    "rf_short": "Short interest above 10% of shares (today only)",
}


def _pr(df, col, ascending=True):
    """Percentile rank within each formation date (NaN stays NaN)."""
    return df.groupby("formation")[col].rank(pct=True, ascending=ascending)


def _rank_mean(df, cols, min_count=1):
    m = df[cols].mean(axis=1, skipna=True)
    m[df[cols].notna().sum(axis=1) < min_count] = np.nan
    tmp = df[["formation"]].assign(_m=m)
    return tmp.groupby("formation")["_m"].rank(pct=True)


def score(feats: pd.DataFrame, s: Settings) -> pd.DataFrame:
    df = feats[(feats["mcap"] >= s.min_mcap_b * 1e9)]
    if s.sectors:
        df = df[df["sector"].isin(s.sectors)]
    df = df.copy()

    # ---------------- value (Ch 7-8): higher pct = cheaper
    for r in VALUE_RATIOS:
        df["p_" + r] = _pr(df, r)
    if s.value_measure == "composite":
        cols = ["p_" + r for r in (s.composite or ("ebit_tev",))]
        df["cheap_pct"] = _rank_mean(df, cols, min_count=max(1, len(cols) // 2))
    else:
        df["cheap_pct"] = df["p_" + s.value_measure]

    # ---------------- manipulation (Ch 3): higher = more risk
    df["p_sta_risk"] = _pr(df, "sta")
    df["p_snoa_risk"] = _pr(df, "snoa")
    df["accrual_risk"] = _rank_mean(df, ["p_sta_risk", "p_snoa_risk"])
    df["probm_risk"] = _pr(df, "probm")
    # ---------------- distress (Ch 4)
    df["pfd_risk"] = _pr(df, "pfd")

    # ---------------- quality (Ch 5-6): franchise power + financial strength
    for c in ["roa8", "roc8", "fcfa8", "mg8", "ms8", "f_score", "gpa", "roa", "cfoa"]:
        df["p_" + c] = _pr(df, c)
    df["p_mm"] = df[["p_mg8", "p_ms8"]].max(axis=1)
    df["franchise_pct"] = _rank_mean(df, ["p_roa8", "p_roc8", "p_fcfa8", "p_mm"], min_count=3)
    df["quality_pct"] = _rank_mean(df, ["franchise_pct", "p_f_score"], min_count=1)

    # ---------------- step filters
    df["fail_accruals"] = df["accrual_risk"] > 1 - s.accrual_cut
    df["fail_mscore"] = s.use_mscore & (df["m_score"] > s.m_thresh)
    df["fail_cscore"] = s.use_cscore & (df["c_score"] >= s.c_max)
    df["fail_manip"] = df["fail_accruals"] | df["fail_mscore"] | df["fail_cscore"]
    df["fail_pfd"] = df["pfd_risk"] > 1 - s.pfd_cut
    df["fail_altman"] = s.use_altman & (df["altman_z"] < s.z_min)
    df["fail_ohlson"] = s.use_ohlson & (df["o_prob"] > s.o_max)
    df["fail_distress"] = df["fail_pfd"] | df["fail_altman"] | df["fail_ohlson"]

    df["is_cheap"] = df["cheap_pct"] >= 1 - s.cheap_cut
    # Loss-makers always look "most expensive" on yield ratios, so profitable firms are
    # ranked for overvaluation only against other profitable firms.
    df["speculative"] = ~(df["ebit"] > 0)
    prof_cheap = df["cheap_pct"].where(~df["speculative"])
    df["exp_pct"] = df[["formation"]].assign(c=prof_cheap).groupby("formation")["c"].rank(pct=True)
    df["is_expensive"] = df["exp_pct"] <= s.expensive_cut
    clean = df["is_cheap"] & ~df["fail_manip"] & ~df["fail_distress"]
    q_within = df["quality_pct"].where(clean)
    df["quality_rank_in_cheap"] = df[["formation"]].assign(q=q_within).groupby("formation")["q"].rank(pct=True)
    df["pass_quality"] = (df["quality_rank_in_cheap"] > 1 - s.quality_keep) & (df["f_score"] >= s.min_fscore)

    # ---------------- signals (Ch 8)
    sig_ok = pd.Series(True, index=df.index)
    if s.require_buybacks:
        sig_ok &= ~(df["share_change"] > 0.0)
    if "sharesPercentSharesOut" in df:
        sig_ok &= ~(df["sharesPercentSharesOut"] > s.max_short_pct)
        if s.require_insider_buying:
            cur = df["formation"] == "current"
            sig_ok &= ~cur | (df["insider_net_shares"] > 0)
    df["pass_signals"] = sig_ok

    # ---------------- red flags for SELL
    df["franchise_low"] = df["franchise_pct"] <= 0.20
    df["rf_accruals"] = df["accrual_risk"] >= 0.80
    df["rf_mscore"] = df["m_score"] > -1.78
    df["rf_cscore"] = df["c_score"] >= 4
    df["rf_distress"] = df["altman_z"] < 1.81
    df["rf_fscore"] = df["f_score"] <= 3
    df["rf_franchise"] = df["franchise_low"]
    df["rf_fcf"] = df["fcf"] < 0
    df["rf_dilution"] = df["share_change"] > 0.05
    df["rf_growth"] = _pr(df, "asset_growth") >= 0.90
    df["rf_short"] = df.get("sharesPercentSharesOut", pd.Series(np.nan, index=df.index)) > 0.10
    df["red_flags"] = df[list(RED_FLAGS)].fillna(False).astype(int).sum(axis=1)

    # ---------------- final signal
    buy = clean & df["pass_quality"] & df["pass_signals"]
    avoid = df["is_cheap"] & (df["fail_manip"] | df["fail_distress"])
    sell = df["is_expensive"] & (df["red_flags"] >= s.min_red_flags)
    # Speculative shorts: loss-making, no multi-year record of profits, valued anyway, many red flags
    spec = (df["speculative"] & ~(df["roa8"] > 0) & (df["red_flags"] >= s.min_red_flags + 1))
    if s.include_speculative:
        sell |= spec
    df["signal"] = np.select([buy, sell, avoid], ["BUY", "SELL", "AVOID"], "HOLD")
    df["buy_score"] = df[["cheap_pct", "quality_pct"]].mean(axis=1)
    df["sell_score"] = df["red_flags"] + (1 - df["exp_pct"].fillna(1))
    return df


def funnel(df_cur: pd.DataFrame, s: Settings):
    """Counts left after each step of the course process (today's data)."""
    n0 = len(df_cur)
    a = df_cur[~df_cur["fail_manip"]]
    b = a[~a["fail_distress"]]
    c = b[b["is_cheap"]]
    d = c[c["pass_quality"]]
    e = d[d["pass_signals"]]
    return [
        ("Universe", n0),
        ("Pass manipulation tests", len(a)),
        ("Pass distress tests", len(b)),
        ("Cheapest on value", len(c)),
        ("High quality", len(d)),
        ("Pass market signals = BUY", len(e)),
    ]


def pick(df, side, n):
    """Top-n ideas for one side, ranked the way the Recommendations page explains."""
    if side == "BUY":
        x = df[df["signal"] == "BUY"].sort_values("buy_score", ascending=False)
    else:
        # profitable overvalued firms first; speculative loss-makers after them
        x = df[df["signal"] == "SELL"].sort_values(["speculative", "sell_score"], ascending=[True, False])
    return x.head(n) if n else x
