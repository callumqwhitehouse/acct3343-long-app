import numpy as np
import pandas as pd
import streamlit as st

from core import charts, data, engine, ui, backtest
from views import common

SIGNAL_SORTS = {
    "cheap_pct": "Cheapness (your value measure)", "quality_pct": "Quality (franchise power + F_SCORE)",
    "f_score": "F_SCORE", "franchise_pct": "Franchise power", "gpa": "Gross profits / assets",
    "accrual_risk": "COMBOACCRUAL risk (STA + SNOA)", "sta": "STA (scaled total accruals)", "m_score": "Beneish M-score",
    "c_score": "Montier C-score", "altman_z": "Altman Z", "pfd": "Probability of distress", "o_prob": "Ohlson O-score",
    "share_change": "Change in share count", "shareholder_yield": "Shareholder yield", "asset_growth": "Asset growth",
    "red_flags": "Number of red flags",
}


def render():
    s = common.settings()
    ui.page_header("📈 Backtest", "Your sidebar rules, applied every 1 July since 2015 using only data available "
                   "then, held 12 months.")
    ui.screen_line(s)

    a, b, c = st.columns([1.1, 1.6, 0.9], vertical_alignment="bottom")
    size = a.selectbox("Portfolio size", ["Every candidate", "Top 10", "Top 25", "Top 50"],
                       help="Top N uses the Top ideas ranking on each formation date.")
    top_n = {"Every candidate": 0, "Top 10": 10, "Top 25": 25, "Top 50": 50}[size]
    monthly, yearly = common.bt(top_n=top_n)
    yrs = sorted({d.year for d in monthly.index})
    rng = b.select_slider("Period", options=yrs, value=(yrs[0], yrs[-1]))
    log = c.toggle("Log scale", value=True)
    show_univ = c.toggle("All firms line", value=True, help="Every screened firm, equal-weighted: the fair benchmark.")
    mm = monthly[(monthly.index.year >= rng[0]) & (monthly.index.year <= rng[1])]
    yy = yearly[yearly["formation"].str[:4].astype(int).between(rng[0], rng[1])]

    cols = ["BUY", "SELL", "S&P 500", "Long BUY / short SELL"] + (["Universe (equal-weight)"] if show_univ else [])
    stt = backtest.stats_table(mm, cols)
    k = st.columns(5)
    uni = backtest.stats(mm["Universe (equal-weight)"], mm["rf"], mm["S&P 500"])["CAGR"]
    k[0].metric("BUY CAGR", help=ui.GLOSSARY["CAGR"], value=ui.pct(stt.loc["CAGR", "BUY"]),
                delta=f"{(stt.loc['CAGR', 'BUY'] - uni) * 100:+.1f} pts vs all firms", border=True)
    k[1].metric("S&P 500 CAGR", ui.pct(stt.loc['CAGR', 'S&P 500']), delta=f"all firms: {ui.pct(uni)}",
                delta_color="off", border=True,
                help="Cap-weighted S&P 500 total return · every screened firm, equal-weighted")
    k[2].metric("BUY Sharpe", help=ui.GLOSSARY["Sharpe"], value=ui.num(stt.loc["Sharpe", "BUY"]),
                delta=f"{stt.loc['Sharpe', 'BUY'] - stt.loc['Sharpe', 'S&P 500']:+.2f} vs S&P", border=True)
    k[3].metric("BUY CAPM alpha", help=ui.GLOSSARY["Alpha"], value=ui.pct(stt.loc["CAPM alpha (annual)", "BUY"]),
                delta=f"t = {stt.loc['Alpha t-stat', 'BUY']:.2f}", delta_color="off", border=True)
    k[4].metric("Long/short CAGR", help="Return from buying the BUY list and shorting the SELL list.", value=ui.pct(stt.loc["CAGR", "Long BUY / short SELL"]), border=True)

    ui.chart(charts.growth_chart(mm, [c_ for c_ in cols if c_ != "Long BUY / short SELL"], log=log),
                    width="stretch")
    st.markdown("#### Performance scorecard")
    show = common.fmt_table(stt, cols)
    show.index.name = "Measure"
    st.dataframe(show, width="stretch", height=35 * (len(show) + 1) + 3)
    with st.expander("What do these measures mean?"):
        st.markdown(
            "- **CAGR** — the constant yearly growth rate from start to end value: (end / start)^(1/years) − 1.\n"
            "- **Sharpe** — return above the risk-free rate (13-week T-bill) per unit of total volatility.\n"
            "- **Sortino** — like Sharpe but only penalizes downside volatility.\n"
            "- **CAPM alpha / beta** — regression of monthly excess returns on the market's: "
            "R<sub>p</sub> − R<sub>f</sub> = α + β (R<sub>m</sub> − R<sub>f</sub>) + ε. Alpha is return not explained by "
            "market exposure; |t| > 2 is usually called significant. Positive alpha is not proof of skill.\n"
            "- **Max drawdown / best & worst month / profitable months** — absolute risk.\n"
            "- **Long BUY / short SELL** — monthly BUY return minus SELL return (a self-financing spread, before "
            "borrowing costs).", unsafe_allow_html=True)

    t1, t2, t3, t4, t5 = st.tabs(["Year by year", "Drawdowns", "Monthly heatmap", "Does each signal sort returns?",
                                  "Price-ratio horse race"])
    with t1:
        ui.chart(charts.yearly_bars(yy, ["BUY", "S&P 500", "SELL"]), width="stretch")
        tb = yy[["formation", "n_universe", "n_buy", "n_sell", "BUY", "SELL", "S&P 500", "BUY vs S&P 500",
                 "Long BUY / short SELL"]].copy()
        tb["formation"] = "1 Jul " + tb["formation"].str[:4] + np.where(yy["months"] < 12, " (partial)", "")
        tb.columns = ["Formed", "Universe", "# BUY", "# SELL", "BUY", "SELL", "S&P 500", "BUY − S&P", "Long/short"]
        st.dataframe(tb, hide_index=True, width="stretch",
                     column_config={c_: st.column_config.NumberColumn(format="percent")
                                    for c_ in ["BUY", "SELL", "S&P 500", "BUY − S&P", "Long/short"]})
        beat = (yy["BUY"] > yy["S&P 500"]).sum()
        shorts = (yy["SELL"] < yy["S&P 500"]).sum()
        ui.takeaway(f"BUY beat the S&P 500 in <b>{beat} of {len(yy)}</b> years; SELL lagged it in "
                    f"<b>{shorts} of {len(yy)}</b>.")
    with t2:
        _dd = backtest.drawdowns(mm, ["BUY", "SELL", "S&P 500"])
        ui.chart(charts.drawdown_chart(_dd), table=_dd.min().rename("Worst drawdown").round(3).reset_index()
                 .rename(columns={"index": "Portfolio"}),
                        width="stretch")
    with t3:
        which = st.radio("Strategy", ["BUY", "SELL", "Long BUY / short SELL", "S&P 500"], horizontal=True)
        _hm = mm[which].to_frame("r").assign(Year=lambda d: d.index.year, Month=lambda d: d.index.strftime("%b"))
        ui.chart(charts.monthly_heatmap(mm[which], f"{which}: month by month"),
                 table=_hm.pivot(index="Year", columns="Month", values="r").round(3).reset_index(),
                 note="monthly returns")
    with t4:
        a, b = st.columns([2, 1])
        metric = a.selectbox("Sort firms by", list(SIGNAL_SORTS), format_func=lambda k: SIGNAL_SORTS[k])
        q = b.radio("Buckets", [5, 10], horizontal=True, format_func=lambda x: "Quintiles" if x == 5 else "Deciles")
        sc = common.scored_all()
        sc = sc[sc["formation"] != "current"]
        sc = sc[sc["formation"].str[:4].astype(int).between(rng[0], rng[1])]
        br = backtest.bucket_returns(sc, data.forward(), metric, q=q)
        if br.empty:
            st.info("Not enough data for this measure.")
        else:
            cagr = br.apply(backtest.cagr_from_yearly)
            ui.chart(table=pd.DataFrame({"Bucket": cagr.index, "Annual return": cagr.round(4).values}),
                     fig=charts.bucket_chart(cagr, f"Annual return by {SIGNAL_SORTS[metric].lower()} bucket",
                                                f"Bucket 1 = lowest value, {q} = highest · equal-weighted · "
                                                f"{len(br)} formation years", "Bucket (low → high)"),
                            width="stretch")
            spread = cagr.iloc[-1] - cagr.iloc[0]
            mono = np.corrcoef(np.arange(len(cagr)), cagr.values)[0, 1]
            ui.takeaway(f"Top bucket minus bottom: <b>{spread * 100:+.1f} pts a year</b>.")
    with t5:
        sc = common.scored_all()
        sc = sc[sc["formation"] != "current"]
        sc = sc[sc["formation"].str[:4].astype(int).between(rng[0], rng[1])]
        rows = []
        for k_, lab in engine.VALUE_RATIOS.items():
            br = backtest.bucket_returns(sc, data.forward(), k_, q=10)
            if br.empty:
                continue
            cg = br.apply(backtest.cagr_from_yearly)
            rows.append({"Ratio": lab, "Value (top decile)": cg.iloc[-1], "Glamour (bottom decile)": cg.iloc[0],
                         "Spread": cg.iloc[-1] - cg.iloc[0]})
        hr = pd.DataFrame(rows)
        if len(hr):
            ui.chart(charts.horse_race(hr), table=hr.sort_values("Spread", ascending=False).round(4))
            win = hr.sort_values("Value (top decile)").iloc[-1]
            ui.takeaway(f"Best ratio here: <b>{win['Ratio']}</b> ({ui.pct(win['Value (top decile)'])}/yr for the "
                        f"cheapest 10%).")

    st.markdown("#### First half vs second half")
    mid = (rng[0] + rng[1]) // 2
    halves = []
    for lab, sel in ((f"{rng[0]}–{mid}", mm.index.year <= mid), (f"{mid + 1}–{rng[1]}", mm.index.year > mid)):
        part = mm[sel]
        if len(part) > 6:
            st2 = backtest.stats_table(part, ["BUY", "SELL", "S&P 500"])
            halves.append({"Period": lab, "BUY CAGR": st2.loc["CAGR", "BUY"], "SELL CAGR": st2.loc["CAGR", "SELL"],
                           "S&P 500 CAGR": st2.loc["CAGR", "S&P 500"], "BUY Sharpe": st2.loc["Sharpe", "BUY"],
                           "S&P Sharpe": st2.loc["Sharpe", "S&P 500"]})
    if halves:
        st.dataframe(pd.DataFrame(halves), hide_index=True, width="stretch",
                     column_config={c_: st.column_config.NumberColumn(format="percent")
                                    for c_ in ["BUY CAGR", "SELL CAGR", "S&P 500 CAGR"]} |
                                   {c_: st.column_config.NumberColumn(format="%.2f") for c_ in ["BUY Sharpe", "S&P Sharpe"]})
    ui.warn("Caveats: firms delisted before 2026 are missing (survivorship bias), short-interest and insider data "
            "exist only for today, trading costs are ignored, and 11 years is a short sample.")
