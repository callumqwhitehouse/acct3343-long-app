import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from core import charts, engine, ui
from views import common

METRICS = {
    "ebit_tev": ("EBIT / TEV", ".1%"), "norm_ebit_tev": ("Normalized EBIT / TEV", ".1%"),
    "fcf_tev": ("FCF / TEV", ".1%"), "gp_tev": ("Gross profit / TEV", ".1%"),
    "earnings_yield": ("Earnings yield", ".1%"), "book_to_market": ("Book-to-market", ".2f"),
    "f_score": ("F_SCORE", ".0f"), "gpa": ("Gross profits / assets", ".2f"), "roa8": ("8-yr geometric ROA", ".1%"),
    "roe": ("Return on equity", ".1%"), "sta": ("STA (scaled total accruals)", ".1%"), "snoa": ("SNOA", ".0%"),
    "m_score": ("Beneish M-score", ".2f"), "c_score": ("Montier C-score", ".0f"), "altman_z": ("Altman Z", ".2f"),
    "o_prob": ("Ohlson O-score probability", ".0%"), "pfd": ("Probability of distress (PFD)", ".2%"),
    "share_change": ("Change in share count", ".1%"), "shareholder_yield": ("Shareholder yield", ".1%"),
    "asset_growth": ("Asset growth", ".1%"), "ret_12m": ("Past 12-month return", ".0%"),
}


def _signal_box(df, metric):
    lab, fmt = METRICS[metric]
    fig = go.Figure()
    lo, hi = df[metric].quantile(0.02), df[metric].quantile(0.98)
    for sig in ["BUY", "HOLD", "AVOID", "SELL"]:
        v = df.loc[df["signal"] == sig, metric].dropna().clip(lo, hi)
        if v.empty:
            continue
        fig.add_trace(go.Box(x=v, name=f"{charts.SIGNAL_ICON[sig]} {sig} ({len(v)})", orientation="h",
                             marker=dict(color=charts.SIGNAL[sig], size=4, opacity=0.5),
                             line=dict(color=charts.SIGNAL[sig] if sig != "HOLD" else charts.MUTED, width=2),
                             fillcolor="rgba(0,0,0,0.03)", boxpoints="outliers",
                             hovertemplate="%{x:" + fmt + "}<extra></extra>"))
    charts.base(fig, height=330, title=f"{lab} by signal",
                subtitle="Box = middle 50% of firms, line = median (extremes clipped at 2nd/98th percentile)",
                legend=False, xfmt=fmt)
    fig.update_yaxes(gridcolor="rgba(0,0,0,0)", tickfont=dict(color=charts.INK))
    fig.update_xaxes(showgrid=True, gridcolor=charts.GRID)
    return fig


def _step_table(cur):
    n = len(cur)
    rows = [
        ("Step 1 · Manipulation", "Worst COMBOACCRUAL (STA + SNOA)", int(cur["fail_accruals"].sum())),
        ("Step 1 · Manipulation", "Beneish M-score above threshold", int(cur["fail_mscore"].sum())),
        ("Step 1 · Manipulation", "Montier C-score too high", int(cur["fail_cscore"].sum())),
        ("Step 2 · Distress", "Highest probability of distress (PFD)", int(cur["fail_pfd"].sum())),
        ("Step 2 · Distress", "Altman Z below floor", int(cur["fail_altman"].sum())),
        ("Step 2 · Distress", "Ohlson O-score probability too high", int(cur["fail_ohlson"].sum())),
        ("Step 3 · Value", "Not in the cheapest group", int((~cur["is_cheap"]).sum())),
        ("Step 4 · Quality", "Cheap & clean but low quality / F_SCORE", int((cur["is_cheap"] & ~cur["fail_manip"] &
                                                                       ~cur["fail_distress"] & ~cur["pass_quality"]).sum())),
        ("Step 5 · Signals", "Failed share-count / short / insider filter", int((cur["is_cheap"] & ~cur["fail_manip"] &
                                                                         ~cur["fail_distress"] & cur["pass_quality"] &
                                                                         ~cur["pass_signals"]).sum())),
    ]
    t = pd.DataFrame(rows, columns=["Step", "Test", "Firms failing"])
    t["Share"] = t["Firms failing"] / n
    return t


def render():
    s = common.settings()
    cur = common.current()
    ui.page_header("🔎 Screener",
                   "The course process step by step: remove likely manipulators and distressed firms, keep the "
                   "cheapest, then keep the highest quality. Expensive firms with several red flags become SELLs.",
                   tip="use <b>All results</b> to search for a company, sort any column, or download the list.")
    ui.screen_line(s)

    t1, t2, t3, t4 = st.tabs(["Step by step", "All results", "Compare signals", "Red flags"])
    with t1:
        a, b = st.columns([1, 1.15])
        with a:
            ui.chart(charts.funnel_chart(engine.funnel(cur, s)), width="stretch")
        with b:
            st.markdown("##### What each test removes")
            st.dataframe(_step_table(cur), hide_index=True, width="stretch",
                         column_config={"Share": st.column_config.ProgressColumn(
                             format="percent", min_value=0.0, max_value=1.0)})
        ui.takeaway("A firm can fail more than one test, so the counts overlap. Steps 1 and 2 are the course's "
                    "'avoid permanent loss of capital' stage; steps 3 and 4 are 'find cheap, high-quality firms'.")
        av = cur[cur["signal"] == "AVOID"].sort_values("cheap_pct", ascending=False).head(10)
        if len(av):
            st.markdown("##### ◆ Value traps the screen avoided (AVOID)")
            st.caption("Cheap on price, but failed the manipulation or distress tests.")
            reasons = []
            for _, r in av.iterrows():
                why = [lab for k, lab in [("fail_accruals", "accruals"), ("fail_mscore", "M-score"),
                                          ("fail_cscore", "C-score"), ("fail_pfd", "PFD"),
                                          ("fail_altman", "Altman Z"), ("fail_ohlson", "O-score")] if r[k]]
                reasons.append(", ".join(why))
            st.dataframe(pd.DataFrame({"Ticker": av["ticker"], "Company": av["name"], "EBIT/TEV": av["ebit_tev"],
                                       "Failed": reasons, "M-score": av["m_score"], "Altman Z": av["altman_z"]}),
                         hide_index=True, width="stretch",
                         column_config={"EBIT/TEV": st.column_config.NumberColumn(format="percent"),
                                        "M-score": st.column_config.NumberColumn(format="%.2f"),
                                        "Altman Z": st.column_config.NumberColumn(format="%.2f")})

    with t2:
        a, b, c = st.columns([1.2, 1.2, 1])
        sigs = a.multiselect("Signal", ["BUY", "SELL", "AVOID", "HOLD"], default=["BUY", "SELL", "AVOID"])
        secs = b.multiselect("Sector", sorted(cur["sector"].unique()))
        q = c.text_input("Search ticker or name")
        d = cur[cur["signal"].isin(sigs)]
        if secs:
            d = d[d["sector"].isin(secs)]
        if q:
            d = d[d["ticker"].str.contains(q.upper()) | d["name"].str.upper().str.contains(q.upper())]
        order = {"BUY": 0, "SELL": 1, "AVOID": 2, "HOLD": 3}
        d = d.assign(_o=d["signal"].map(order)).sort_values(["_o", "buy_score"], ascending=[True, False])
        show = pd.DataFrame({
            "Signal": d["signal"].map(lambda x: f"{charts.SIGNAL_ICON[x]} {x}"), "Ticker": d["ticker"],
            "Company": d["name"], "Sector": d["sector"], "Mkt cap $B": d["mcap"] / 1e9,
            "Cheapness": 100 * d["cheap_pct"], "Quality": 100 * d["quality_pct"], "EBIT/TEV": d["ebit_tev"],
            "FCF/TEV": d["fcf_tev"], "B/M": d["book_to_market"], "F_SCORE": d["f_score"],
            "STA": d["sta"], "M-score": d["m_score"], "C-score": d["c_score"], "Altman Z": d["altman_z"],
            "Red flags": d["red_flags"], "Short %": d.get("sharesPercentSharesOut"),
        })
        st.caption(f"{len(show):,} firms")
        cfg = {
            "Mkt cap $B": st.column_config.NumberColumn(format="%.1f"),
            "Cheapness": st.column_config.ProgressColumn(format="%.0f", min_value=0, max_value=100,
                                                         help="Percentile: cheaper than this % of the universe"),
            "Quality": st.column_config.ProgressColumn(format="%.0f", min_value=0, max_value=100,
                                                       help="Percentile on franchise power + F_SCORE"),
            "EBIT/TEV": st.column_config.NumberColumn(format="percent"),
            "FCF/TEV": st.column_config.NumberColumn(format="percent"),
            "B/M": st.column_config.NumberColumn(format="%.2f"),
            "F_SCORE": st.column_config.NumberColumn(format="%d"),
            "STA": st.column_config.NumberColumn(format="percent"),
            "M-score": st.column_config.NumberColumn(format="%.2f"),
            "C-score": st.column_config.NumberColumn(format="%d"),
            "Altman Z": st.column_config.NumberColumn(format="%.2f"),
            "Short %": st.column_config.NumberColumn(format="percent"),
        }
        st.dataframe(show, hide_index=True, width="stretch", height=520, column_config=cfg)
        st.download_button("⬇ Download these results (CSV)", show.to_csv(index=False).encode(),
                           "screen_results.csv", "text/csv")

    with t3:
        mkey = st.selectbox("Measure", list(METRICS), format_func=lambda k: METRICS[k][0])
        ui.chart(_signal_box(cur, mkey), width="stretch")
        med = cur.groupby("signal")[mkey].median()
        parts = [f"{k} median {format(med[k], METRICS[mkey][1])}" for k in ["BUY", "SELL", "AVOID", "HOLD"] if k in med]
        ui.takeaway(" · ".join(parts) + ". If the screen works as designed, BUY and SELL boxes should sit apart on "
                    "value, quality and accrual measures.")

    with t4:
        rf = pd.DataFrame({"Red flag": list(engine.RED_FLAGS.values()),
                           "All firms": [cur[k].fillna(False).mean() for k in engine.RED_FLAGS],
                           "SELL": [cur.loc[cur["signal"] == "SELL", k].fillna(False).mean() for k in engine.RED_FLAGS],
                           "BUY": [cur.loc[cur["signal"] == "BUY", k].fillna(False).mean() for k in engine.RED_FLAGS]})
        rf = rf.sort_values("All firms")
        fig = go.Figure()
        for col, color in (("BUY", charts.SIGNAL["BUY"]), ("All firms", charts.MUTED), ("SELL", charts.SIGNAL["SELL"])):
            fig.add_trace(go.Bar(y=rf["Red flag"], x=rf[col], orientation="h", name=col,
                                 marker=dict(color=color, line=dict(color=charts.SURFACE, width=2)),
                                 hovertemplate="%{y}<br>" + col + ": %{x:.0%}<extra></extra>"))
        charts.base(fig, height=520, title="How often each red flag appears",
                    subtitle="Share of firms with the flag: BUY candidates vs all firms vs SELL candidates", xfmt=".0%")
        fig.update_layout(barmode="group", bargap=0.3)
        fig.update_yaxes(gridcolor="rgba(0,0,0,0)", tickfont=dict(color=charts.INK))
        fig.update_xaxes(showgrid=True, gridcolor=charts.GRID)
        ui.chart(fig, width="stretch")
        ui.takeaway("SELL candidates must be expensive <i>and</i> carry at least "
                    f"{s.min_red_flags} red flags. BUY candidates should carry few, since they passed the forensic tests.")
