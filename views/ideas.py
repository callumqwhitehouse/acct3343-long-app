import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from core import charts, engine, ui, backtest, data
from views import common


def _card(r, med, side, rank):
    with st.container(border=True):
        h1, h2 = st.columns([5, 1])
        with h1:
            st.markdown(f"#### {rank}. {r['ticker']} · {r['name']}")
            label = "SHORT" if side == "SELL" else "LONG"
            extra = " · speculative (loss-making)" if side == "SELL" and r["ebit"] <= 0 else ""
            st.markdown(f"{ui.badge(side)} &nbsp;<span class='small'>{label}{extra} · {r['sector']} · "
                        f"market cap {charts.money(r['mcap'])}</span>", unsafe_allow_html=True)
        with h2:
            if st.button("Deep dive →", key=f"dd_{side}_{r['ticker']}", width="stretch"):
                common.open_company(r["ticker"])
        c = st.columns(5)
        c[0].metric("EBIT/TEV", ui.pct(r["ebit_tev"]), help=ui.GLOSSARY["EBIT/TEV"])
        c[1].metric("F_SCORE", ui.num(r["f_score"], 0) + "/9", help=ui.GLOSSARY["F_SCORE"])
        c[2].metric("Altman Z", ui.num(r["altman_z"]), help=ui.GLOSSARY["Altman Z"])
        c[3].metric("M-score", ui.num(r["m_score"]), help=ui.GLOSSARY["M-score"])
        if side == "BUY":
            c[4].metric("Quality pct", ui.pct(r["quality_pct"], 0))
        else:
            c[4].metric("Red flags", int(r["red_flags"]), help=ui.GLOSSARY["Red flags"])
        for line in ui.thesis(r, med, side):
            st.markdown("- " + line)


def _basket_profile(cur, buys, sells):
    rows = [("EBIT/TEV", "ebit_tev", "{:.1%}"), ("Book-to-market", "book_to_market", "{:.2f}"),
            ("F_SCORE", "f_score", "{:.1f}"), ("Gross profits / assets", "gpa", "{:.2f}"),
            ("8-yr ROA", "roa8", "{:.1%}"), ("STA (accruals)", "sta", "{:.1%}"), ("SNOA", "snoa", "{:.0%}"),
            ("Beneish M-score", "m_score", "{:.2f}"), ("Altman Z", "altman_z", "{:.2f}"),
            ("Red flags", "red_flags", "{:.1f}")]
    out = []
    for lab, k, f in rows:
        out.append({"Measure": lab,
                    "▲ BUY basket": f.format(buys[k].median()) if len(buys) else "n/a",
                    "All firms": f.format(cur[k].median()),
                    "▼ SELL basket": f.format(sells[k].median()) if len(sells) else "n/a"})
    return pd.DataFrame(out)


def render():
    s = common.settings()
    cur = common.current()
    med = common.medians(cur)
    ui.page_header("⭐ Top ideas",
                   "The strongest BUY (long) and SELL (short) candidates under the current settings, each with a "
                   "short written reason built from its own numbers.",
                   tip="open a card's <b>Deep dive</b> to see every test for that company.")
    ui.screen_line(s)
    n = st.slider("Ideas per side", 3, 10, 5)
    buys, sells = engine.pick(cur, "BUY", n), engine.pick(cur, "SELL", 0)
    prof = sells[sells["ebit"] > 0].head(n)
    spec = sells[sells["ebit"] <= 0].head(max(3, n // 2))

    # backtest of exactly this rule (top n per side)
    monthly, yearly = common.bt(top_n=n)
    stt = backtest.stats_table(monthly, ["BUY", "SELL", "S&P 500"])
    ui.takeaway(
        f"<b>Backtest of this exact rule</b> (top {n} per side, re-formed every 1 July since 2015): longs compounded at "
        f"<b>{ui.pct(stt.loc['CAGR', 'BUY'])}</b> a year vs <b>{ui.pct(stt.loc['CAGR', 'S&P 500'])}</b> for the "
        f"S&P 500; the shorted stocks compounded at {ui.pct(stt.loc['CAGR', 'SELL'])} "
        f"({'a gain for the short side' if stt.loc['CAGR', 'SELL'] < stt.loc['CAGR', 'S&P 500'] else 'they beat the market — shorts lost money'}).")

    with st.expander("Median profile of each basket vs all firms", expanded=True):
        st.dataframe(_basket_profile(cur, buys, prof), hide_index=True, width="stretch")

    t1, t2, t3 = st.tabs([f"▲ Top {len(buys)} BUY ideas", f"▼ Top {len(prof)} SELL ideas (profitable)",
                          f"▼ Speculative SELLs ({len(spec)})"])
    with t1:
        if buys.empty:
            st.info("No BUY candidates under these settings — loosen a filter in the sidebar.")
        for i, (_, r) in enumerate(buys.iterrows(), 1):
            _card(r, med, "BUY", i)
    with t2:
        if prof.empty:
            st.info("No profitable SELL candidates under these settings.")
        for i, (_, r) in enumerate(prof.iterrows(), 1):
            _card(r, med, "SELL", i)
    with t3:
        ui.warn("Loss-making firms priced on hope. They can jump sharply on news, so they suit only small positions.")
        for i, (_, r) in enumerate(spec.iterrows(), 1):
            _card(r, med, "SELL", i)
    st.caption("Ranking: longs by the average of cheapness and quality percentiles; shorts by number of red flags, "
               "then by how expensive they are. Screening output from public financial statements, not investment advice.")
