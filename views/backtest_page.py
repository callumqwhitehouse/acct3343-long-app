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
    ui.page_header("📈 Backtest: would these rules have worked?",
                   "Your sidebar rules are applied on <b>every 1 July from 2015 to 2026</b>, using only the 10-Ks "
                   "already filed by that date. Each portfolio is held for 12 months, equal-weighted, with dividends "
                   "reinvested, and compared with the market.",
                   tip="change a sidebar setting and watch the growth chart and scorecard below update.")
    ui.screen_line(s)
    st.markdown(
        "<div class='clock'><div class='step'><b>1 · READ</b>Latest 10-K filed before 1 July</div><div class='arrow'>→</div>"
        "<div class='step'><b>2 · RANK</b>Apply your sidebar screen to that year's universe</div><div class='arrow'>→</div>"
        "<div class='step'><b>3 · BUY / SHORT</b>Equal weights on 1 July</div><div class='arrow'>→</div>"
        "<div class='step'><b>4 · TEST</b>Measure the next 12 months vs the S&P 500</div></div>",
        unsafe_allow_html=True)

    a, b, c = st.columns([1.3, 1, 1])
    size = a.radio("Portfolio size", ["Every candidate", "Top 10", "Top 25", "Top 50"], horizontal=True,
                   help="Top N uses the Top ideas ranking on each formation date.")
    top_n = {"Every candidate": 0, "Top 10": 10, "Top 25": 25, "Top 50": 50}[size]
    log = b.toggle("Log scale", value=True)
    show_univ = c.toggle("Show equal-weight universe", value=True, help="Every screened firm, equal-weighted: the like-for-like benchmark for equal-weighted portfolios.")
    monthly, yearly = common.bt(top_n=top_n)
    yrs = sorted({d.year for d in monthly.index})
    rng = st.select_slider("Period", options=yrs, value=(yrs[0], yrs[-1]))
    mm = monthly[(monthly.index.year >= rng[0]) & (monthly.index.year <= rng[1])]
    yy = yearly[yearly["formation"].str[:4].astype(int).between(rng[0], rng[1])]

    cols = ["BUY", "SELL", "S&P 500", "Long BUY / short SELL"] + (["Universe (equal-weight)"] if show_univ else [])
    stt = backtest.stats_table(mm, cols)
    k = st.columns(5)
    uni = backtest.stats(mm["Universe (equal-weight)"], mm["rf"], mm["S&P 500"])["CAGR"]
    k[0].metric("BUY CAGR", help=ui.GLOSSARY["CAGR"], value=ui.pct(stt.loc["CAGR", "BUY"]),
                delta=f"{(stt.loc['CAGR', 'BUY'] - uni) * 100:+.1f} pts vs equal-weight universe", border=True)
    k[1].metric("S&P 500 · universe CAGR", f"{ui.pct(stt.loc['CAGR', 'S&P 500'])} · {ui.pct(uni)}", border=True,
                help="Cap-weighted S&P 500 total return · every screened firm, equal-weighted")
    k[2].metric("BUY Sharpe", help=ui.GLOSSARY["Sharpe"], value=ui.num(stt.loc["Sharpe", "BUY"]),
                delta=f"{stt.loc['Sharpe', 'BUY'] - stt.loc['Sharpe', 'S&P 500']:+.2f} vs S&P", border=True)
    k[3].metric("BUY CAPM alpha", help=ui.GLOSSARY["Alpha"], value=ui.pct(stt.loc["CAPM alpha (annual)", "BUY"]),
                delta=f"t = {stt.loc['Alpha t-stat', 'BUY']:.2f}", delta_color="off", border=True)
    k[4].metric("Long/short CAGR", help="Return from buying the BUY list and shorting the SELL list.", value=ui.pct(stt.loc["CAGR", "Long BUY / short SELL"]), border=True)

    ui.chart(charts.growth_chart(mm, [c_ for c_ in cols if c_ != "Long BUY / short SELL"], log=log),
                    width="stretch")
    w = (1 + mm[["BUY", "SELL", "S&P 500"]]).prod()
    better = stt.loc["CAGR", "BUY"] > stt.loc["CAGR", "S&P 500"]
    ui.takeaway(
        f"From {mm.index[0]:%b %Y} to {mm.index[-1]:%b %Y} the BUY portfolio turned $10,000 into "
        f"<b>${10000 * w['BUY']:,.0f}</b> vs ${10000 * w['S&P 500']:,.0f} for the S&P 500 — "
        f"{'beating' if better else 'trailing'} the index by {abs(stt.loc['CAGR', 'BUY'] - stt.loc['CAGR', 'S&P 500']) * 100:.1f} "
        f"points a year, and {'beating' if stt.loc['CAGR', 'BUY'] > uni else 'trailing'} the equal-weighted universe "
        f"({ui.pct(uni)} a year), its like-for-like benchmark. The SELL basket returned {ui.pct(stt.loc['CAGR', 'SELL'])} a year, "
        f"{'so shorting it added value' if stt.loc['CAGR', 'SELL'] < stt.loc['CAGR', 'S&P 500'] else 'so shorting it would have hurt'}.")

    st.markdown("#### Performance scorecard (Ch 7 measures)")
    show = common.fmt_table(stt, cols)
    show.index.name = "Measure"
    st.dataframe(show, width="stretch", height=460)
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
        ui.takeaway(f"BUY beat the S&P 500 in <b>{beat} of {len(yy)}</b> holding years; the SELL basket lagged the "
                    f"index (a winning short) in <b>{shorts} of {len(yy)}</b>. Consistency across years matters more "
                    f"than one big year (Ch 10: 'would it work again?').")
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
            ui.takeaway(f"Highest bucket minus lowest: <b>{spread * 100:+.1f} points a year</b>. Correlation "
                        f"between bucket number and return: {mono:+.2f} (close to ±1 = the signal sorts returns cleanly).")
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
            ui.chart(charts.horse_race(hr), width="stretch")
            win = hr.sort_values("Value (top decile)").iloc[-1]
            ui.takeaway(f"In this universe and period the winning ratio was <b>{win['Ratio']}</b> "
                        f"({ui.pct(win['Value (top decile)'])} a year for the cheapest decile). In Quantitative Value "
                        f"(Ch 7) EBIT/TEV won the 1964–2011 race.")
            st.dataframe(hr.sort_values("Spread", ascending=False), hide_index=True, width="stretch",
                         column_config={c_: st.column_config.NumberColumn(format="percent")
                                        for c_ in ["Value (top decile)", "Glamour (bottom decile)", "Spread"]})

    st.markdown("#### Robustness: is it one lucky stretch?")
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
    ui.warn("<b>Read with care.</b> (1) <i>Survivorship bias:</i> the firm list comes from companies listed today, so "
            "firms that went bankrupt or were acquired before 2026 are missing — this flatters cheap and distressed "
            "stocks most. (2) Short interest and insider data exist only for today, so those filters are not applied "
            "historically. (3) 11 years is a short sample and value has had decade-long droughts; Ch 10's 'Bangladeshi "
            "butter' warns that a great historical fit can be coincidence. (4) No trading costs or short-borrow fees.")
