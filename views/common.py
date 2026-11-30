"""Helpers shared by the pages."""
import numpy as np
import pandas as pd
import streamlit as st

from core import data, backtest


def settings():
    return st.session_state["settings"]


def scored_all():
    return data.scored(settings().key())


def current():
    sc = scored_all()
    return sc[sc["formation"] == "current"]


def medians(df):
    cols = ["ebit_tev", "gpa", "sta", "snoa", "m_score", "altman_z", "f_score", "book_to_market", "roa8",
            "earnings_yield", "fcf_tev", "gp_tev", "gross_margin", "roe"]
    return df[cols].median(numeric_only=True)


def bt(top_n=None):
    s = settings()
    return data.backtest_run(s.key(), s.top_n if top_n is None else top_n)


def headline(monthly):
    st_ = backtest.stats_table(monthly, ["BUY", "SELL", "S&P 500", "Long BUY / short SELL", "Universe (equal-weight)"])
    return st_


def open_company(ticker):
    """Jump to the deep-dive page for one ticker (call from an `if st.button(...)` block)."""
    st.session_state["company_ticker"] = ticker
    st.switch_page(st.session_state["_pages"]["company"])


def page(name):
    return st.session_state["_pages"][name]


def fmt_table(df, cols):
    """Format a stats table (rows = measures) into display strings."""
    pct_rows = {"CAGR", "Volatility", "CAPM alpha (annual)", "Max drawdown", "Best month", "Worst month",
                "Profitable months"}
    out = df.copy().astype(object)
    for r in df.index:
        for c in cols:
            v = df.loc[r, c]
            if v is None or (isinstance(v, float) and not np.isfinite(v)):
                out.loc[r, c] = "n/a"
            elif r in pct_rows:
                out.loc[r, c] = f"{v:.1%}"
            elif r == "Growth of $10,000":
                out.loc[r, c] = f"${v:,.0f}"
            else:
                out.loc[r, c] = f"{v:.2f}"
    return out[cols]
