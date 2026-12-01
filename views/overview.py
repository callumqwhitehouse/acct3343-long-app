import numpy as np
import pandas as pd
import streamlit as st

from core import charts, data, engine, ui, backtest
from views import common

G = ui.GLOSSARY


def _start_here():
    """Four plain-language entry points for first-time visitors."""
    cards = [
        ("ideas", "⭐", "See today's best ideas", "The top BUY and SELL picks, each with a short written reason."),
        ("company", "🏢", "Look up one company", "Every test the app runs, explained for a single firm."),
        ("backtest", "📈", "Would it have worked?", "The same rules applied every July since 2015, vs the market."),
        ("lab", "🧪", "Build your own rule", "Pick the signals you trust and test them yourself."),
    ]
    cols = st.columns(4)
    for col, (pg, ic, title, text) in zip(cols, cards):
        with col.container(border=True):
            st.markdown(f"**{ic} {title}**")
            st.caption(text)
            st.page_link(common.page(pg), label="Open →")


def render():
    s = common.settings()
    cur = common.current()
    m = data.meta()
    monthly, yearly = common.bt()

    st.markdown(f"<div class='byline'>{ui.AUTHOR} · {ui.COURSE}</div>", unsafe_allow_html=True)
    ui.page_header(
        "Quantitative Value Lab",
        f"Finds stocks that look <b>overvalued (SELL)</b> or <b>cheap and high-quality (BUY)</b> among "
        f"{m['n_firms']:,} U.S. companies using the ACCT 3343 financial-statement tests, then checks whether "
        f"<b>the same rules would have worked every year since 2015</b>. Data: SEC 10-K filings "
        f"(fiscal years to {m['fye_max']:%b %Y}) and prices to {m['asof']:%d %b %Y}.",
        tip="change a setting in the sidebar on the left. Every number, chart and backtest on every page updates.",
        charts_hint=False)
    _start_here()
    ui.screen_line(s)

    counts = cur["signal"].value_counts()
    c = st.columns(5)
    c[0].metric("Firms screened", f"{len(cur):,}", border=True, help="Companies that pass the size and sector filters.")
    for i, sig in enumerate(["BUY", "SELL", "AVOID", "HOLD"], 1):
        c[i].metric(f"{charts.SHAPE_GLYPH[sig]} {sig}", int(counts.get(sig, 0)), border=True, help=G[sig])

    # ---- backtest headline
    stt = backtest.stats_table(monthly, ["BUY", "SELL", "S&P 500", "Long BUY / short SELL", "Universe (equal-weight)"])
    yrs = len(monthly) / 12
    uni = stt.loc["CAGR", "Universe (equal-weight)"]
    c = st.columns(4)
    c[0].metric("BUY return / year", ui.pct(stt.loc["CAGR", "BUY"]),
                delta=f"{(stt.loc['CAGR', 'BUY'] - uni) * 100:+.1f} pts vs all firms",
                border=True, help=f"Over {yrs:.0f} years. " + G["CAGR"] + " Compared with " + G["Equal-weight universe"].lower())
    c[1].metric("SELL return / year", ui.pct(stt.loc["CAGR", "SELL"]),
                delta=f"{(stt.loc['CAGR', 'SELL'] - uni) * 100:+.1f} pts vs all firms",
                delta_color="inverse", border=True,
                help="Lower is better here: SELL candidates should do worse than the market.")
    c[2].metric("Long/short return / year", ui.pct(stt.loc["CAGR", "Long BUY / short SELL"]), border=True,
                help="Buy the BUY list and short the SELL list each year: earns the gap between them.")
    beat = (yearly["BUY"] > yearly["S&P 500"]).sum()
    c[3].metric("Years BUY beat the S&P 500", f"{beat} of {len(yearly)}", border=True)

    st.subheader("Today's screen at a glance")
    st.caption(ui.CHART_HINT)
    ui.signal_legend()
    top = pd.concat([engine.pick(cur, "BUY", 5), engine.pick(cur, "SELL", 5)])
    ui.chart(charts.value_quality_map(cur, s.cheap_cut, s.expensive_cut, highlight=top),
             table=pd.DataFrame({"Signal": top["signal"], "Ticker": top["ticker"], "Company": top["name"],
                                 "Cheapness percentile": (100 * top["cheap_pct"]).round(0),
                                 "Quality percentile": (100 * top["quality_pct"]).round(0)}),
             note="the 10 labelled firms")
    nb, ns = int(counts.get("BUY", 0)), int(counts.get("SELL", 0))
    ui.takeaway(f"BUY candidates (▲) cluster top-right: cheap <i>and</i> high quality. SELL candidates (▼) sit to the "
                f"left (expensive) and low (weak quality). Labelled firms are today's top 5 on each side. "
                f"Under the current settings {nb} firms are BUY and {ns} are SELL.")

    a, b = st.columns(2)
    steps = engine.funnel(cur, s)
    with a:
        ui.chart(charts.funnel_chart(steps), table=pd.DataFrame(steps, columns=["Step", "Firms left"]))
    with b:
        sec = cur[cur["signal"] != "HOLD"].pivot_table(index="sector", columns="signal", values="ticker",
                                                       aggfunc="count", fill_value=0).reset_index()
        ui.chart(charts.sector_signals(cur[cur["signal"] != "HOLD"]), table=sec.rename(columns={"sector": "Sector"}))

    st.subheader("Would this screen have worked?")
    cols = ["BUY", "Universe (equal-weight)", "S&P 500", "SELL"]
    g = (1 + monthly[cols]).prod() * 10000
    ui.chart(charts.growth_chart(monthly, cols, title="Growth of $10,000 since July 2015"),
             table=yearly[["formation", "BUY", "SELL", "Universe (equal-weight)", "S&P 500"]]
             .assign(formation=lambda d: "Jul " + d["formation"].str[:4])
             .rename(columns={"formation": "Holding year"})
             .round(3), note="return in each holding year")
    ui.takeaway(f"$10,000 in the BUY portfolio, refreshed every July, grew to <b>${g['BUY']:,.0f}</b>, vs "
                f"<b>${g['Universe (equal-weight)']:,.0f}</b> for holding every screened firm equally (the fair "
                f"comparison) and ${g['S&P 500']:,.0f} for the S&P 500, which was carried by a handful of mega-cap "
                f"tech stocks. The SELL list grew to only <b>${g['SELL']:,.0f}</b>"
                f"{', so shorting it would have paid' if g['SELL'] < min(g['S&P 500'], g['Universe (equal-weight)']) else ''}.")
    st.page_link(common.page("backtest"), label="Open the full backtest →", icon="📈")

    st.subheader("Today's top ideas")
    a, b = st.columns(2)
    for col, side in ((a, "BUY"), (b, "SELL")):
        with col:
            st.markdown(f"{ui.badge(side)} &nbsp; top 5", unsafe_allow_html=True)
            t = engine.pick(cur, side, 5)
            show = pd.DataFrame({
                "Ticker": t["ticker"], "Company": t["name"], "Sector": t["sector"],
                "Mkt cap": t["mcap"].map(charts.money), "EBIT/TEV": t["ebit_tev"],
                "F_SCORE": t["f_score"], "Red flags": t["red_flags"],
            })
            st.dataframe(show, hide_index=True, width="stretch",
                         column_config={"EBIT/TEV": st.column_config.NumberColumn(format="percent", help=G["EBIT/TEV"]),
                                        "F_SCORE": st.column_config.NumberColumn(format="%d", help=G["F_SCORE"]),
                                        "Red flags": st.column_config.NumberColumn(help=G["Red flags"])})
    st.page_link(common.page("ideas"), label="Read the reasoning behind every idea →", icon="⭐")
