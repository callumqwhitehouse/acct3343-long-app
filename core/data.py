"""Cached data access for the app."""
from dataclasses import asdict
from pathlib import Path

import pandas as pd
import streamlit as st

from core import engine, backtest

DATA = Path(__file__).resolve().parents[1] / "data"


@st.cache_data(show_spinner=False)
def features():
    f = pd.read_parquet(DATA / "features.parquet")
    f["name"] = f["name"].fillna(f["ticker"])
    f["sector"] = f["sector"].fillna("Other")
    return f


@st.cache_data(show_spinner=False)
def returns():
    r = pd.read_parquet(DATA / "returns_monthly.parquet").set_index("date").sort_index()
    return r


@st.cache_data(show_spinner=False)
def bench():
    return pd.read_parquet(DATA / "benchmarks.parquet").sort_values("date")


@st.cache_data(show_spinner=False)
def history():
    return pd.read_parquet(DATA / "fundamentals.parquet")


@st.cache_data(show_spinner=False)
def prices_for(ticker):
    r = returns()
    if ticker not in r.columns:
        return pd.DataFrame(columns=["date", "adj_close"])
    s = (1 + r[ticker].dropna()).cumprod()
    return s.rename("adj_close").reset_index()


@st.cache_data(show_spinner=False)
def forward():
    f = features()
    labels = sorted(l for l in f["formation"].unique() if l != "current")
    return backtest.forward_returns(returns(), labels)


@st.cache_data(show_spinner=False, max_entries=24)
def scored(settings_key):
    s = engine.Settings(**dict(settings_key))
    return engine.score(features(), s)


@st.cache_data(show_spinner=False, max_entries=24)
def backtest_run(settings_key, top_n):
    sc = scored(settings_key)
    return backtest.run(sc, returns(), bench(), top_n=top_n)


def meta():
    f = features()
    cur = f[f["formation"] == "current"]
    return {
        "n_firms": len(cur),
        "asof": cur["date"].max(),
        "fye_min": cur["fye"].min(), "fye_max": cur["fye"].max(),
        "labels": sorted(l for l in f["formation"].unique() if l != "current"),
    }
