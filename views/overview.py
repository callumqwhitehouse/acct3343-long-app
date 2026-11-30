import numpy as np
import pandas as pd
import streamlit as st

from core import charts, data, engine, ui, backtest
from views import common


def render():
    s = common.settings()
    cur = common.current()
    m = data.meta()
    monthly, yearly = common.bt()

    st.markdown(f"<div class='byline'>{ui.AUTHOR} · {ui.COURSE}</div>", unsafe_allow_html=True)
    st.title("Quantitative Value Lab")
    st.markdown(
        f"<div class='lede'>Finds <b>overvalued stocks to SELL</b> and <b>undervalued, high-quality stocks to BUY</b> "
        f"among {m['n_firms']:,} U.S.-listed companies by applying the course's financial-statement techniques "
        f"(accruals, Beneish M-score, Montier C-score, Altman Z, Ohlson O, probability of distress, franchise power, "
        f"F_SCORE, price-ratio horse race, normalized & composite value, share actions, insider, activist and short "
        f"signals), then <b>backtests the exact same rules every 1 July since 2015</b>. "
        f"Fundamentals: SEC EDGAR 10-Ks (fiscal years ending {m['fye_min']:%b %Y}–{m['fye_max']:%b %Y}); "
        f"prices to {m['asof']:%d %b %Y}.</div>", unsafe_allow_html=True)

    with st.expander("👋 How to use this app (30 seconds)"):
        st.markdown(
            "1. **Change the screen in the sidebar.** Each section is one step of the course process. "
            "Every page re-runs instantly, including the 10-year backtest.\n"
            "2. **⭐ Top ideas** gives the best BUY and SELL candidates with a written, number-backed thesis.\n"
            "3. **🔎 Screener** shows what each step removes and lets you sort and download every firm.\n"
            "4. **🏢 Company deep dive** opens any firm's scorecard, forensic tests, DuPont, history and "
            "what the screen said about it every July.\n"
            "5. **📈 Backtest** asks: *would these rules have worked?* — CAGR, Sharpe, Sortino, CAPM alpha, "
            "drawdowns and the Ch 7 horse race. **🧪 Strategy lab** lets you build and test your own rule.\n\n"
            "**Signals:** 🟢 BUY = cheap, clean, high quality · 🔴 SELL = expensive with red flags · "
            "🟠 AVOID = cheap but failed the manipulation/distress tests (value trap) · ⚪ HOLD = no signal.")

    counts = cur["signal"].value_counts()
    c = st.columns(5)
    c[0].metric("Firms screened", f"{len(cur):,}", border=True)
    c[1].metric("🟢 BUY", int(counts.get("BUY", 0)), border=True)
    c[2].metric("🔴 SELL", int(counts.get("SELL", 0)), border=True)
    c[3].metric("🟠 AVOID", int(counts.get("AVOID", 0)), border=True)
    c[4].metric("⚪ HOLD", int(counts.get("HOLD", 0)), border=True)

    # ---- backtest headline
    full = monthly[monthly.index <= monthly.index.max()]
    stt = backtest.stats_table(full, ["BUY", "SELL", "S&P 500", "Long BUY / short SELL", "Universe (equal-weight)"])
    yrs = len(full) / 12
    c = st.columns(4)
    c[0].metric(f"BUY portfolio CAGR ({yrs:.1f} yrs)", ui.pct(stt.loc["CAGR", "BUY"]),
                delta=f"{(stt.loc['CAGR', 'BUY'] - stt.loc['CAGR', 'Universe (equal-weight)']) * 100:+.1f} pts vs universe",
                border=True)
    c[1].metric("SELL basket CAGR", ui.pct(stt.loc["CAGR", "SELL"]),
                delta=f"{(stt.loc['CAGR', 'SELL'] - stt.loc['CAGR', 'S&P 500']) * 100:+.1f} pts vs S&P 500",
                delta_color="inverse", border=True)
    c[2].metric("Long BUY / short SELL CAGR", ui.pct(stt.loc["CAGR", "Long BUY / short SELL"]), border=True)
    beat = (yearly["BUY"] > yearly["S&P 500"]).sum()
    c[3].metric("Years BUY beat the S&P 500", f"{beat} of {len(yearly)}", border=True)

    st.plotly_chart(charts.value_quality_map(cur, s.cheap_cut, s.expensive_cut,
                                             highlight=engine.pick(cur, "BUY", 5).pipe(
                                                 lambda d: pd.concat([d, engine.pick(cur, "SELL", 5)]))),
                    width="stretch")
    nb, ns = int(counts.get("BUY", 0)), int(counts.get("SELL", 0))
    ui.takeaway(f"BUY candidates cluster in the top-right (cheap <i>and</i> high quality); SELL candidates sit toward the "
                f"left (expensive) and low (weak quality) — outlined dots are today's top 5 on each side. Under the current settings "
                f"{nb} firms qualify as BUY and {ns} as SELL.")

    a, b = st.columns(2)
    with a:
        st.plotly_chart(charts.funnel_chart(engine.funnel(cur, s)), width="stretch")
    with b:
        st.plotly_chart(charts.sector_signals(cur[cur["signal"] != "HOLD"]), width="stretch")

    cols = ["BUY", "Universe (equal-weight)", "S&P 500", "SELL"]
    st.plotly_chart(charts.growth_chart(monthly, cols,
                                        title="Would this screen have worked? Growth of $10,000 since July 2015"),
                    width="stretch")
    g = (1 + monthly[cols]).prod() * 10000
    ui.takeaway(f"$10,000 in the BUY portfolio every July grew to <b>${g['BUY']:,.0f}</b> vs <b>${g['Universe (equal-weight)']:,.0f}</b> "
                f"for an equal-weighted holding of every screened firm (the like-for-like benchmark) and ${g['S&P 500']:,.0f} "
                f"for the cap-weighted S&P 500, which was carried by a handful of mega-cap tech stocks. The SELL basket "
                f"grew to only <b>${g['SELL']:,.0f}</b>"
                f"{' — it lagged both benchmarks, so shorting it would have paid' if g['SELL'] < min(g['S&P 500'], g['Universe (equal-weight)']) else ''}.")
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
                         column_config={"EBIT/TEV": st.column_config.NumberColumn(format="percent"),
                                        "F_SCORE": st.column_config.NumberColumn(format="%d")})
    st.page_link(common.page("ideas"), label="Full theses for every idea →", icon="⭐")
