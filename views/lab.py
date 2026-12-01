"""Strategy lab: build your own reproducible rule and backtest it."""
import numpy as np
import pandas as pd
import streamlit as st

from core import charts, data, ui, backtest
from views import common

SIGNALS = {
    # key: (label, group, default weight)  weight > 0 = prefer high values, < 0 = prefer low values
    "gpa": ("Gross profits / assets", "Accounting signals", 1),
    "sta": ("STA: earnings vs cash flow", "Accounting signals", 0),
    "roa": ("ROA on opening assets", "Accounting signals", 0),
    "cfoa": ("CFO on opening assets", "Accounting signals", 0),
    "gross_margin": ("Gross margin", "Accounting signals", 0),
    "liab_assets": ("Liabilities / assets", "Accounting signals", 0),
    "asset_growth": ("Asset growth", "Accounting signals", 0),
    "ebit_tev": ("EBIT / TEV", "Value", 1),
    "book_to_market": ("Book-to-market", "Value", 0),
    "fcf_tev": ("FCF / TEV", "Value", 0),
    "norm_ebit_tev": ("Normalized EBIT / TEV", "Value", 0),
    "f_score": ("F_SCORE", "Quality & safety", 1),
    "altman_z": ("Altman Z", "Quality & safety", 0),
    "m_score": ("Beneish M-score", "Quality & safety", 0),
    "shareholder_yield": ("Shareholder yield", "Market signals", 0),
    "ret_12m": ("Past 12-month return (momentum)", "Market signals", 0),
}


@st.cache_data(show_spinner=False, max_entries=32)
def run_rule(settings_key, weights, n):
    sc = data.scored(settings_key)
    df = sc[["formation", "ticker", "name", "sector", "mcap"] + list(SIGNALS)].copy()
    score = pd.Series(0.0, index=df.index)
    wsum = 0
    for k, w in weights:
        if w == 0:
            continue
        p = df.groupby("formation")[k].rank(pct=True, ascending=w > 0).fillna(0.5)
        score += abs(w) * p
        wsum += abs(w)
    df["lab_score"] = score / max(wsum, 1)
    rets, bench = data.returns(), data.bench()
    series, uni, yearly, picks = [], [], [], {}
    for L, d in df.groupby("formation"):
        top = d.sort_values("lab_score", ascending=False)
        top = top.head(n) if n > 0 else top.head(max(1, len(top) // 10))
        picks[L] = top
        if L == "current":
            continue
        m = backtest.holding_months(rets.index, L)
        if len(m) == 0:
            continue
        r = backtest.portfolio_returns(rets, top["ticker"], m)
        series.append(r)
        uni.append(backtest.portfolio_returns(rets, d["ticker"], m))
        spr = (1 + bench.set_index("date")["sp500_ret"].reindex(m).fillna(0)).prod() - 1
        yearly.append({"formation": L, "months": len(m), "Strategy": (1 + r).prod() - 1, "S&P 500": spr})
    monthly = pd.DataFrame({"Strategy": pd.concat(series), "Universe (equal-weight)": pd.concat(uni)})
    b = bench.set_index("date").reindex(monthly.index)
    monthly["S&P 500"] = b["sp500_ret"].fillna(0).values
    monthly["rf"] = b["rf_month"].fillna(0).values
    return monthly, pd.DataFrame(yearly), picks


def render():
    s = common.settings()
    ui.page_header("🧪 Strategy lab", "Weight the signals you trust; the lab buys the top-ranked firms every 1 July "
                   "and tests them. Starting rule: cheap (EBIT/TEV) + healthy (F_SCORE) + profitable (GP/assets).")

    with st.container(border=True):
        st.markdown("**Signal weights** <span class='small'>(+ high is better · − low is better · 0 off)</span>",
                    unsafe_allow_html=True)
        acct = [k for k, v in SIGNALS.items() if v[1] == "Accounting signals"]
        layout = [("Accounting signals", acct[:4]), ("", acct[4:]),
                  ("Value", [k for k, v in SIGNALS.items() if v[1] == "Value"]),
                  ("Quality & safety", [k for k, v in SIGNALS.items() if v[1] == "Quality & safety"]),
                  ("Market signals", [k for k, v in SIGNALS.items() if v[1] == "Market signals"])]
        weights = []
        cols = st.columns(len(layout))
        for col, (title, keys) in zip(cols, layout):
            with col:
                st.markdown(f"<span class='small'><b>{title.upper() or '&nbsp;'}</b></span>", unsafe_allow_html=True)
                for k in keys:
                    weights.append((k, st.slider(SIGNALS[k][0], -2, 2, SIGNALS[k][2], key=f"lab_{k}")))
        with cols[-1]:
            n = st.select_slider("Stocks held each year", [5, 10, 20, 30, 50, 0], value=20,
                                 format_func=lambda v: "Top 10%" if v == 0 else str(v))
    if all(w == 0 for _, w in weights):
        st.info("Give at least one signal a non-zero weight.")
        return
    monthly, yearly, picks = run_rule(s.key(), tuple(weights), n)
    stt = backtest.stats_table(monthly, ["Strategy", "S&P 500"])
    c = st.columns(4)
    u = backtest.stats(monthly["Universe (equal-weight)"], monthly["rf"], monthly["S&P 500"])["CAGR"]
    c[0].metric("Your rule CAGR", help=ui.GLOSSARY["CAGR"], value=ui.pct(stt.loc["CAGR", "Strategy"]),
                delta=f"{(stt.loc['CAGR', 'Strategy'] - u) * 100:+.1f} pts vs all firms", border=True)
    c[1].metric("Sharpe", help=ui.GLOSSARY["Sharpe"], value=ui.num(stt.loc["Sharpe", "Strategy"]),
                delta=f"{stt.loc['Sharpe', 'Strategy'] - stt.loc['Sharpe', 'S&P 500']:+.2f} vs S&P", border=True)
    c[2].metric("Max drawdown", help=ui.GLOSSARY["Max drawdown"], value=ui.pct(stt.loc["Max drawdown", "Strategy"]),
                border=True)
    beat = (yearly["Strategy"] > yearly["S&P 500"]).sum()
    c[3].metric("Years beating S&P", f"{beat} of {len(yearly)}", border=True)

    left, right = st.columns([1.7, 1])
    with left:
        ui.chart(charts.growth_chart(monthly, ["Strategy", "Universe (equal-weight)", "S&P 500"],
                                     title="Your rule vs the market", subtitle="Equal-weighted, re-formed every 1 July"))
    with right:
        split = st.slider("Out-of-sample test: design on years before…", 2017, 2024, 2021,
                          help="Pretend you designed the rule using only the earlier years. Does it still work after?")
        ins = monthly[monthly.index < pd.Timestamp(f"{split}-07-01")]
        oos = monthly[monthly.index >= pd.Timestamp(f"{split}-07-01")]
        rows = []
        for lab, part in ((f"Before Jul {split}", ins), (f"From Jul {split}", oos)):
            if len(part) > 6:
                t = backtest.stats_table(part, ["Strategy", "S&P 500"])
                rows.append({"Period": lab, "Rule": t.loc["CAGR", "Strategy"], "S&P 500": t.loc["CAGR", "S&P 500"],
                             "Gap": t.loc["CAGR", "Strategy"] - t.loc["CAGR", "S&P 500"]})
        if rows:
            st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch",
                         column_config={k: st.column_config.NumberColumn(format="percent")
                                        for k in ["Rule", "S&P 500", "Gap"]})
            if len(rows) == 2:
                held = rows[1]["Gap"] > 0
                ui.takeaway("The edge <b>held up</b> in the later years." if held else
                            "The edge <b>did not hold</b> in the later years: a sign of over-fitting.")

    a, b = st.columns(2)
    with a:
        ui.chart(charts.yearly_bars(yearly, ["Strategy", "S&P 500"]), width="stretch")
    with b:
        cur = picks.get("current")
        if cur is not None:
            st.markdown("##### Today's picks under your rule")
            st.dataframe(pd.DataFrame({"Ticker": cur["ticker"], "Company": cur["name"], "Sector": cur["sector"],
                                       "Score": cur["lab_score"], "Mkt cap": cur["mcap"].map(charts.money)}),
                         hide_index=True, width="stretch", height=360,
                         column_config={"Score": st.column_config.ProgressColumn(format="%.2f", min_value=0, max_value=1)})
