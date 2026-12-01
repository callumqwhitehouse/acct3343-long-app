import numpy as np
import pandas as pd
import streamlit as st

from core import charts, data, engine, skins, ui, backtest
from views import common

G = ui.GLOSSARY


def render():
    s = common.settings()
    cur = common.current()
    m = data.meta()
    monthly, yearly = common.bt()

    stt = backtest.stats_table(monthly, ["BUY", "SELL", "S&P 500", "Universe (equal-weight)"])
    skins.hero(m, cur, monthly, yearly, stt)
    ui.screen_line(s)

    counts = cur["signal"].value_counts()
    st.subheader("Today's screen")
    st.caption(ui.CHART_HINT)
    top = pd.concat([engine.pick(cur, "BUY", 5), engine.pick(cur, "SELL", 5)])
    ui.chart(charts.value_quality_map(cur, s.cheap_cut, s.expensive_cut, highlight=top),
             table=pd.DataFrame({"Signal": top["signal"], "Ticker": top["ticker"], "Company": top["name"],
                                 "Cheapness percentile": (100 * top["cheap_pct"]).round(0),
                                 "Quality percentile": (100 * top["quality_pct"]).round(0)}),
             note="the 10 labelled firms")
    ui.takeaway("▲ BUY sit top-right (cheap and high quality); ▼ SELL sit left (expensive). "
                "Labelled: today's top 5 on each side.")

    a, b = st.columns(2)
    steps = engine.funnel(cur, s)
    with a:
        ui.chart(charts.funnel_chart(steps), table=pd.DataFrame(steps, columns=["Step", "Firms left"]))
    with b:
        sec = cur[cur["signal"] != "HOLD"].pivot_table(index="sector", columns="signal", values="ticker",
                                                       aggfunc="count", fill_value=0).reset_index()
        ui.chart(charts.sector_signals(cur[cur["signal"] != "HOLD"]), table=sec.rename(columns={"sector": "Sector"}))

    st.subheader("Would it have worked?")
    cols = ["BUY", "Universe (equal-weight)", "S&P 500", "SELL"]
    g = (1 + monthly[cols]).prod() * 10000
    ui.chart(charts.growth_chart(monthly, cols, title="Growth of $10,000 since July 2015"),
             table=yearly[["formation", "BUY", "SELL", "Universe (equal-weight)", "S&P 500"]]
             .assign(formation=lambda d: "Jul " + d["formation"].str[:4])
             .rename(columns={"formation": "Holding year"})
             .round(3), note="return in each holding year")
    verdict = ("BUY beat the equal-weight market" if g["BUY"] > g["Universe (equal-weight)"]
               else "BUY trailed the equal-weight market")
    verdict += ("; SELL lagged it, so shorting paid." if g["SELL"] < g["Universe (equal-weight)"]
                else "; SELL beat it, so shorting lost money.")
    ui.takeaway(verdict)

    st.subheader("Today's top ideas")
    a, b = st.columns(2)
    for col, side in ((a, "BUY"), (b, "SELL")):
        with col:
            st.markdown(ui.badge(side), unsafe_allow_html=True)
            t = engine.pick(cur, side, 5)
            show = pd.DataFrame({
                "Ticker": t["ticker"], "Company": t["name"], "EBIT/TEV": t["ebit_tev"],
                "F_SCORE": t["f_score"], "Red flags": t["red_flags"],
            })
            st.dataframe(show, hide_index=True, width="stretch",
                         column_config={"EBIT/TEV": st.column_config.NumberColumn(format="percent", help=G["EBIT/TEV"]),
                                        "F_SCORE": st.column_config.NumberColumn(format="%d", help=G["F_SCORE"]),
                                        "Red flags": st.column_config.NumberColumn(help=G["Red flags"])})
    st.page_link(common.page("ideas"), label="Why these ideas →", icon="⭐")
