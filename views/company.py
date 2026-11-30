import numpy as np
import pandas as pd
import streamlit as st

from core import charts, data, engine, ui, backtest
from views import common

# Beneish (1999) average index values for manipulators: above these = warning
BENEISH_WARN = {"m_dsri": 1.465, "m_gmi": 1.193, "m_aqi": 1.254, "m_sgi": 1.607, "m_depi": 1.077,
                "m_sgai": 1.041, "m_lvgi": 1.111}
BENEISH_LAB = {"m_dsri": "DSRI receivables", "m_gmi": "GMI gross margin", "m_aqi": "AQI asset quality",
               "m_sgi": "SGI sales growth", "m_depi": "DEPI depreciation", "m_sgai": "SGAI SG&A",
               "m_lvgi": "LVGI leverage"}
FSCORE_LAB = {
    "f_roa": "Profitable (ROA > 0)", "f_cfo": "Positive operating cash flow", "f_droa": "ROA improved",
    "f_accrual": "Cash flow exceeds net income", "f_dlever": "Leverage fell (LT debt / assets)",
    "f_dliquid": "Liquidity improved (current ratio)", "f_eq_offer": "No net share issuance",
    "f_dmargin": "Gross margin improved", "f_dturn": "Asset turnover improved",
}
CSCORE_LAB = {
    "c_ni_cfo": "Gap between net income and cash flow widened", "c_dso": "Days sales outstanding rose",
    "c_dsi": "Days sales of inventory rose", "c_oca": "Other current assets rose vs revenue",
    "c_dep": "Depreciation fell relative to PP&E", "c_growth": "Total assets grew more than 10%",
}


def _check(v):
    if v is None or not np.isfinite(v):
        return "➖ n/a"
    return "✅ pass" if v >= 0.5 else "❌ fail"


def _flag(v):
    if v is None or not np.isfinite(v):
        return "➖ n/a"
    return "🚩 yes" if v >= 0.5 else "✅ no"


def render():
    cur = common.current()
    allsc = common.scored_all()
    opts = cur.sort_values(["signal", "mcap"], ascending=[True, False])
    tick = list(opts["ticker"])
    default = st.session_state.get("company_ticker")
    if default not in tick:
        b = engine.pick(cur, "BUY", 1)
        default = b["ticker"].iloc[0] if len(b) else tick[0]
    lab = dict(zip(opts["ticker"], opts["ticker"] + " · " + opts["name"] + "  (" + opts["signal"] + ")"))
    t = st.selectbox("Choose a company (type to search)", tick, index=tick.index(default), format_func=lambda x: lab[x])
    st.session_state["company_ticker"] = t
    r = cur[cur["ticker"] == t].iloc[0]
    med = common.medians(cur)
    sec = cur[cur["sector"] == r["sector"]]

    st.markdown(f"## {r['name']} ({t})")
    st.markdown(f"{ui.badge(r['signal'])} &nbsp;<span class='small'>{r['sector']} · {r.get('sic_desc') or ''} · "
                f"{r.get('exchange') or ''} · latest 10-K: fiscal year ended {r['fye']:%d %b %Y}, filed "
                f"{r['filed']:%d %b %Y}</span>", unsafe_allow_html=True)
    c = st.columns(6)
    c[0].metric("Market cap", charts.money(r["mcap"]), border=True)
    c[1].metric("EBIT / TEV", ui.pct(r["ebit_tev"]), border=True,
                help=f"Universe median {ui.pct(med['ebit_tev'])}")
    c[2].metric("F_SCORE", help=ui.GLOSSARY["F_SCORE"], value=f"{ui.num(r['f_score'], 0)}/9", border=True)
    c[3].metric("Altman Z", help=ui.GLOSSARY["Altman Z"], value=ui.num(r["altman_z"]), border=True)
    c[4].metric("Beneish M", help=ui.GLOSSARY["M-score"], value=ui.num(r["m_score"]), border=True)
    c[5].metric("Red flags", help=ui.GLOSSARY["Red flags"], value=int(r["red_flags"]), border=True)
    if r["signal"] in ("BUY", "SELL"):
        with st.container(border=True):
            for line in ui.thesis(r, med, r["signal"]):
                st.markdown("- " + line)
    elif r["signal"] == "AVOID":
        ui.warn("Cheap on price, but it failed the manipulation or distress tests, so the screen treats it as a "
                "possible value trap.")

    tabs = st.tabs(["Scorecard", "Earnings quality", "Distress", "Quality & DuPont", "Financial history",
                    "Price & signal history", "Point-in-time walkthrough"])

    # ---------------- scorecard
    with tabs[0]:
        def p(col, higher_better=True):
            v = cur[col].rank(pct=True, ascending=higher_better)
            x = v[cur["ticker"] == t]
            return float(x.iloc[0]) if len(x) else np.nan
        items = [
            ("Cheapness (value measure)", r["cheap_pct"], ui.pct(r["cheap_pct"], 0)),
            ("EBIT / TEV", p("ebit_tev"), ui.pct(r["ebit_tev"])),
            ("FCF / TEV", p("fcf_tev"), ui.pct(r["fcf_tev"])),
            ("Gross profit / TEV", p("gp_tev"), ui.pct(r["gp_tev"])),
            ("Book-to-market", p("book_to_market"), ui.num(r["book_to_market"])),
            ("Quality (overall)", r["quality_pct"], ui.pct(r["quality_pct"], 0)),
            ("Franchise power", r["franchise_pct"], ui.pct(r["franchise_pct"], 0)),
            ("F_SCORE", p("f_score"), ui.num(r["f_score"], 0)),
            ("Gross profits / assets", p("gpa"), ui.num(r["gpa"])),
            ("Clean accruals (low STA+SNOA)", 1 - r["accrual_risk"], f"STA {ui.pct(r['sta'])}"),
            ("Low manipulation risk (M-score)", 1 - r["probm_risk"], ui.num(r["m_score"])),
            ("Low distress risk (PFD)", 1 - r["pfd_risk"], ui.pct(r["pfd"], 2)),
            ("Altman Z", p("altman_z"), ui.num(r["altman_z"])),
            ("Shareholder yield", p("shareholder_yield"), ui.pct(r["shareholder_yield"])),
        ]
        ui.chart(charts.percentile_profile(items),
                 table=pd.DataFrame({"Measure": [i[0] for i in items],
                                     "Percentile (100 = best)": [round(100 * i[1]) if np.isfinite(i[1]) else None
                                                                 for i in items],
                                     "Value": [i[2] for i in items]}))
        st.markdown(f"##### vs the {r['sector']} sector ({len(sec)} firms)")
        rows = [("EBIT / TEV", "ebit_tev", "{:.1%}"), ("Earnings yield", "earnings_yield", "{:.1%}"),
                ("Book-to-market", "book_to_market", "{:.2f}"), ("Gross margin", "gross_margin", "{:.1%}"),
                ("ROE", "roe", "{:.1%}"), ("8-yr ROA", "roa8", "{:.1%}"), ("F_SCORE", "f_score", "{:.0f}"),
                ("Altman Z", "altman_z", "{:.2f}"), ("STA", "sta", "{:.1%}"), ("Sales growth", "sales_growth", "{:.1%}")]
        tb = pd.DataFrame([{"Measure": a, "This firm": (f.format(r[k]) if np.isfinite(r[k]) else "n/a"),
                            "Sector median": f.format(sec[k].median()), "All firms median": f.format(cur[k].median())}
                           for a, k, f in rows])
        st.dataframe(tb, hide_index=True, width="stretch")

    # ---------------- earnings quality
    with tabs[1]:
        a, b = st.columns(2)
        with a:
            st.metric("STA = (net income − CFO) / assets", ui.pct(r["sta"]),
                      help="Positive = earnings not backed by cash. Worse than {:.0%} of firms.".format(r["p_sta_risk"]))
            st.metric("SNOA = net operating assets / assets", ui.pct(r["snoa"], 0),
                      help="Bloated operating assets can signal past earnings management.")
            st.metric("COMBOACCRUAL risk percentile", ui.pct(r["accrual_risk"], 0),
                      help="Average of STA and SNOA percentiles, re-ranked. Higher = worse.")
        with b:
            ui.chart(charts.histogram_with_marker(cur["sta"], r["sta"], "Scaled total accruals (STA), all firms",
                                                         xfmt=".0%", xlabel="STA", ref=0, ref_label="cash = earnings"),
                            width="stretch")
        comp = {BENEISH_LAB[k]: (r[k], np.isfinite(r[k]) and r[k] > BENEISH_WARN[k]) for k in BENEISH_WARN}
        ui.chart(charts.index_bars(comp, f"Beneish M-score components · M = {ui.num(r['m_score'])} "
                                                f"({'above' if r['m_score'] > -1.78 else 'below'} the −1.78 warning line)",
                                          "Each index compares this year with last year (1.0 = no change). Red = above "
                                          "the average for known manipulators."), width="stretch")
        st.markdown(f"##### Montier C-score: {ui.num(r['c_score'], 0)} / 6 warning signs")
        st.dataframe(pd.DataFrame({"Warning sign": list(CSCORE_LAB.values()),
                                   "Present?": [_flag(r[k]) for k in CSCORE_LAB]}),
                     hide_index=True, width="stretch")

    # ---------------- distress
    with tabs[2]:
        parts = [("1.2 × WC/TA", 1.2 * r["z_wc"]), ("1.4 × RE/TA", 1.4 * r["z_re"]),
                 ("3.3 × EBIT/TA", 3.3 * r["z_ebit"]), ("0.6 × MVE/TL", 0.6 * r["z_mve"]),
                 ("1.0 × Sales/TA", 1.0 * r["z_sales"])]
        parts = [(n, v if np.isfinite(v) else 0.0) for n, v in parts]
        ui.chart(charts.contribution_chart(
            parts, "Altman Z", thresholds=[(1.81, "distress < 1.81", charts.BAD_TEXT), (2.99, "safe > 2.99", charts.GOOD_TEXT)],
            title="Altman Z-score, built up from its five ratios",
            subtitle="Working capital, retained earnings, EBIT, market value of equity / liabilities, and sales"),
            width="stretch")
        c = st.columns(3)
        c[0].metric("Probability of distress (CHS / QV)", ui.pct(r["pfd"], 2),
                    help=f"Riskier than {r['pfd_risk']:.0%} of firms")
        c[1].metric("Ohlson O-score probability", ui.pct(r["o_prob"], 0))
        c[2].metric("Liabilities / assets", ui.pct(r["liab_assets"], 0))
        ui.takeaway("Three independent distress models: Altman uses accounting ratios plus market value; Ohlson adds "
                    "size and recent losses; PFD (Campbell, Hilscher & Szilagyi, used in Quantitative Value) adds "
                    "stock-market information: past excess return, volatility and price.")

    # ---------------- quality & dupont
    with tabs[3]:
        a, b = st.columns([1, 1])
        with a:
            st.markdown(f"##### F_SCORE {ui.num(r['f_score'], 0)} / 9")
            st.dataframe(pd.DataFrame({"Signal": list(FSCORE_LAB.values()),
                                       "Result": [_check(r[k]) for k in FSCORE_LAB]}),
                         hide_index=True, width="stretch", height=360)
        with b:
            st.markdown(f"##### Franchise power ({int(r['hist_years']) if np.isfinite(r['hist_years']) else 0} yrs of history)")
            fp = pd.DataFrame({
                "Input": ["8-yr geometric ROA", "8-yr geometric return on capital", "8-yr FCF / assets",
                          "Margin growth (gross)", "Margin stability (mean/std)"],
                "Value": [ui.pct(r["roa8"]), ui.pct(r["roc8"]), ui.num(r["fcfa8"]), ui.pct(r["mg8"]), ui.num(r["ms8"])],
                "Percentile": [r["p_roa8"], r["p_roc8"], r["p_fcfa8"], r["p_mg8"], r["p_ms8"]],
            })
            st.dataframe(fp, hide_index=True, width="stretch",
                         column_config={"Percentile": st.column_config.ProgressColumn(format="percent", min_value=0, max_value=1)})
            st.caption("Franchise power = average percentile of ROA, ROC, FCF/assets and the better of margin growth "
                       "or stability (Ch 5).")
        rows = [("ROE", r["roe"], sec["roe"].median(), "{:.1%}"),
                ("Net margin", r["dp_margin"], sec["dp_margin"].median(), "{:.1%}"),
                ("Asset turnover", r["dp_turnover"], sec["dp_turnover"].median(), "{:.2f}×"),
                ("Equity multiplier", r["dp_leverage"], sec["dp_leverage"].median(), "{:.2f}×")]
        rows = [(a_, float(v) if v is not None else np.nan, float(m_), f) for a_, v, m_, f in rows]
        ui.chart(charts.dupont_bars(rows), table=pd.DataFrame(
            {"Measure": [x[0] for x in rows], "This firm": [x[3].format(x[1]) if np.isfinite(x[1]) else "n/a" for x in rows],
             "Sector median": [x[3].format(x[2]) if np.isfinite(x[2]) else "n/a" for x in rows]}))
        if np.isfinite(r["roe"]):
            drivers = []
            for a_, v, m_, f in rows[1:]:
                if np.isfinite(v) and np.isfinite(m_) and m_ != 0:
                    drivers.append((abs(v / m_ - 1), a_, v > m_))
            if drivers:
                d = max(drivers)
                ui.takeaway(f"ROE of {ui.pct(r['roe'])} vs a sector median of {ui.pct(sec['roe'].median())}. The biggest "
                            f"difference from the sector is <b>{d[1].lower()}</b> "
                            f"({'higher' if d[2] else 'lower'} than the median).")

    # ---------------- financial history
    with tabs[4]:
        h = data.history()
        h = h[h["cik"] == r["cik"]].sort_values("fye")
        if h.empty:
            st.info("No annual history available.")
        else:
            a, b = st.columns(2)
            with a:
                ui.chart(charts.trend_lines(h, [("revenue", "Revenue"), ("gross_profit", "Gross profit"),
                                                       ("ebit", "EBIT")], "Revenue and profit",
                                                   "Annual, from each 10-K"), width="stretch")
            with b:
                ui.chart(charts.trend_lines(h, [("net_income", "Net income"), ("cfo", "Operating cash flow"),
                                                       ("fcf", "Free cash flow")], "Earnings vs cash flow",
                                                   "When net income runs above cash flow, accruals are building"),
                                width="stretch")
            hh = h.assign(gm=h["gross_profit"] / h["revenue"], om=h["ebit"] / h["revenue"],
                          nm=h["net_income"] / h["revenue"], roa=h["net_income"] / h["total_assets"])
            a, b = st.columns(2)
            with a:
                ui.chart(charts.trend_lines(hh, [("gm", "Gross margin"), ("om", "Operating margin"),
                                                        ("nm", "Net margin")], "Margins", "Stable or rising margins "
                                                   "signal franchise power (Ch 5)", fmt="%"), width="stretch")
            with b:
                hh = hh.assign(shr=h["diluted_shares"])
                hh["shr_chg"] = hh["shr"].pct_change()
                ui.chart(charts.trend_lines(hh, [("roa", "Return on assets"), ("shr_chg", "Change in share count")],
                                                   "ROA and share count", "Falling share count = net buybacks (Ch 8)",
                                                   fmt="%"), width="stretch")

    # ---------------- price & signal history
    with tabs[5]:
        px = data.prices_for(t)
        hist = allsc[(allsc["ticker"] == t) & (allsc["formation"] != "current")][["formation", "date", "signal",
                                                                                     "cheap_pct", "quality_pct", "red_flags"]]
        if px.empty:
            st.info("No price history.")
        else:
            ui.chart(charts.stock_vs_market(px, data.bench(), hist), width="stretch")
        fwd = data.forward()
        bm = data.bench().set_index("date")
        rows = []
        for _, h_ in hist.iterrows():
            L = h_["formation"]
            m = backtest.holding_months(data.returns().index, L)
            spr = (1 + bm["sp500_ret"].reindex(m).fillna(0)).prod() - 1
            rows.append({"Formed": f"1 Jul {L[:4]}", "Signal": f"{charts.SIGNAL_ICON[h_['signal']]} {h_['signal']}",
                         "Cheapness": h_["cheap_pct"], "Quality": h_["quality_pct"], "Red flags": h_["red_flags"],
                         "Next 12m return": fwd.get(L, pd.Series(dtype=float)).get(t, np.nan), "S&P 500": spr})
        if rows:
            tb = pd.DataFrame(rows)
            tb["vs S&P 500"] = tb["Next 12m return"] - tb["S&P 500"]
            st.dataframe(tb, hide_index=True, width="stretch",
                         column_config={k: st.column_config.NumberColumn(format="percent")
                                        for k in ["Cheapness", "Quality", "Next 12m return", "S&P 500", "vs S&P 500"]})
            st.caption("Each row uses only the 10-K data filed before that 1 July. Years missing = the firm was below "
                       "the size floor, outside the selected sectors, or lacked a recent 10-K.")

    # ---------------- point-in-time walkthrough
    with tabs[6]:
        hist2 = allsc[(allsc["ticker"] == t) & (allsc["formation"] != "current")]
        if hist2.empty:
            st.info("This firm was not in the historical universe under the current settings.")
        else:
            L = st.select_slider("Formation year", list(hist2["formation"]), value=list(hist2["formation"])[-1],
                                 format_func=lambda x: f"1 Jul {x[:4]}")
            h_ = hist2[hist2["formation"] == L].iloc[0]
            m = backtest.holding_months(data.returns().index, L)
            end = m.max() if len(m) else None
            st.markdown(
                "<div class='clock'>"
                f"<div class='step'><b>REPORTING</b>Fiscal year ended {h_['fye']:%d %b %Y}<br>"
                f"<span class='small'>10-K filed {h_['filed']:%d %b %Y}</span></div><div class='arrow'>→</div>"
                f"<div class='step'><b>FORMATION</b>Decision on 1 Jul {L[:4]}<br>"
                f"<span class='small'>Screen said {h_['signal']}</span></div><div class='arrow'>→</div>"
                f"<div class='step'><b>OUTCOME</b>Hold to {end:%d %b %Y}<br>"
                f"<span class='small'>{len(m)} months of returns</span></div></div>" if end is not None else "",
                unsafe_allow_html=True)
            c = st.columns(4)
            c[0].metric("Revenue (as filed)", charts.money(h_["revenue"]))
            c[1].metric("Net income", charts.money(h_["net_income"]))
            c[2].metric("Operating cash flow", charts.money(h_["cfo"]))
            c[3].metric("Market cap on 1 July", charts.money(h_["mcap"]))
            c = st.columns(4)
            c[0].metric("Gross profits / assets", ui.num(h_["gpa"]))
            c[1].metric("STA", ui.pct(h_["sta"]))
            c[2].metric("ROA on opening assets", ui.pct(h_["roa"]))
            c[3].metric("EBIT / TEV", ui.pct(h_["ebit_tev"]))
            fr = data.forward().get(L, pd.Series(dtype=float)).get(t, np.nan)
            bm = data.bench().set_index("date")
            spr = (1 + bm["sp500_ret"].reindex(m).fillna(0)).prod() - 1
            c = st.columns(3)
            c[0].metric("Stock return, next 12 months", ui.pct(fr))
            c[1].metric("S&P 500, same dates", ui.pct(spr))
            c[2].metric("Difference", f"{(fr - spr) * 100:+.1f} pts" if np.isfinite(fr) else "n/a")
            ui.takeaway("A backtest is credible only if the rule could have been followed on that date: the decision "
                        "uses the 10-K already filed, and returns are measured afterwards (Ch 10).")
