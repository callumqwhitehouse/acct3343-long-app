import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from core import charts, engine, ui, backtest, data
from views import common


def _card(r, med, side, rank):
    with st.container(border=True):
        h1, h2 = st.columns([6, 1])
        with h1:
            spec = " · loss-making" if side == "SELL" and r["ebit"] <= 0 else ""
            st.markdown(f"**{rank}. {r['ticker']}** · {r['name']} &nbsp;{ui.badge(side)} "
                        f"<span class='small'>{r['sector']} · {charts.money(r['mcap'])}{spec}</span>",
                        unsafe_allow_html=True)
            last = (f"Quality {ui.pct(r['quality_pct'], 0)}" if side == "BUY" else f"Red flags {int(r['red_flags'])}")
            st.markdown(f"<span class='chip'>EBIT/TEV {ui.pct(r['ebit_tev'])}</span>"
                        f"<span class='chip'>F_SCORE {ui.num(r['f_score'], 0)}/9</span>"
                        f"<span class='chip'>Altman Z {ui.num(r['altman_z'])}</span>"
                        f"<span class='chip'>M-score {ui.num(r['m_score'])}</span><span class='chip'>{last}</span>",
                        unsafe_allow_html=True)
        with h2:
            if st.button("Deep dive →", key=f"dd_{side}_{r['ticker']}", width="stretch"):
                common.open_company(r["ticker"])
        st.markdown("\n".join("- " + line for line in ui.thesis(r, med, side)))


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
    ui.page_header("⭐ Top ideas", "The best BUY and SELL candidates, each with a reason built from its own numbers.",
                   charts_hint=False)
    ui.screen_line(s)
    c1, c2 = st.columns([1, 2.4], vertical_alignment="bottom")
    n = c1.slider("Ideas per side", 3, 10, 5)
    buys, sells = engine.pick(cur, "BUY", n), engine.pick(cur, "SELL", 0)
    prof = sells[sells["ebit"] > 0].head(n)
    spec = sells[sells["ebit"] <= 0].head(max(3, n // 2))

    # backtest of exactly this rule (top n per side)
    monthly, yearly = common.bt(top_n=n)
    stt = backtest.stats_table(monthly, ["BUY", "SELL", "S&P 500"])
    with c2:
        ui.takeaway(f"Backtest of the top {n} since 2015: BUY <b>{ui.pct(stt.loc['CAGR', 'BUY'])}</b>/yr · "
                    f"SELL <b>{ui.pct(stt.loc['CAGR', 'SELL'])}</b>/yr · S&P 500 {ui.pct(stt.loc['CAGR', 'S&P 500'])}/yr")

    with st.expander("Compare the BUY and SELL baskets with all firms"):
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
        ui.warn("Loss-making firms priced on hope: very volatile, so small positions only.")
        for i, (_, r) in enumerate(spec.iterrows(), 1):
            _card(r, med, "SELL", i)
