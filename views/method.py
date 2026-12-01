import pandas as pd
import streamlit as st

from core import data, ui


def render():
    m = data.meta()
    ui.page_header("📚 Methodology",
                   "Every formula the app uses, mapped to the course chapter it comes from, plus a plain-language "
                   "glossary, the data sources and where the analysis can go wrong.", charts_hint=False)

    st.markdown("#### The process")
    st.markdown(
        "<div class='clock'>"
        "<div class='step'><b>Step 1 · CH 3</b>Avoid manipulators<br><span class='small'>COMBOACCRUAL, M-score, C-score</span></div>"
        "<div class='arrow'>→</div><div class='step'><b>Step 2 · CH 4</b>Avoid distress<br><span class='small'>PFD, Altman Z, Ohlson O</span></div>"
        "<div class='arrow'>→</div><div class='step'><b>Step 3 · CH 7–8</b>Find the cheapest<br><span class='small'>EBIT/TEV, normalized, composite</span></div>"
        "<div class='arrow'>→</div><div class='step'><b>Step 4 · CH 5–6</b>Keep high quality<br><span class='small'>Franchise power, F_SCORE</span></div>"
        "<div class='arrow'>→</div><div class='step'><b>Step 5 · CH 8</b>Check signals<br><span class='small'>Buybacks, insiders, 13D, short interest</span></div>"
        "<div class='arrow'>→</div><div class='step'><b>CH 10</b>Backtest<br><span class='small'>Point-in-time, 1 July</span></div>"
        "</div>", unsafe_allow_html=True)

    t = st.tabs(["Glossary", "Manipulation", "Distress", "Value", "Quality", "Signals", "SELL rule", "Backtest", "Data & limits"])
    with t[0]:
        st.markdown("Plain-language definitions of the terms used across the app. The same text appears "
                    "when you hover the ⓘ icon next to a number.")
        st.dataframe(pd.DataFrame({"Term": list(ui.GLOSSARY), "Meaning": list(ui.GLOSSARY.values())}),
                     hide_index=True, width="stretch", height=640)
    t = t[1:]
    with t[0]:
        st.markdown("**Scaled total accruals** — earnings not backed by cash:")
        st.latex(r"STA = \frac{\text{Net income} - \text{Cash flow from operations}}{\text{Total assets}}")
        st.markdown("**Scaled net operating assets** — accumulated past accruals:")
        st.latex(r"SNOA = \frac{(\text{TA} - \text{Cash \& ST inv.}) - (\text{TA} - \text{Debt} - \text{Minority} - \text{Preferred} - \text{Equity})}{\text{TA}}")
        st.markdown("**COMBOACCRUAL** = average of the STA and SNOA percentiles, re-ranked. The sidebar removes the "
                    "worst X%.")
        st.markdown("**Beneish M-score** (8 variables, each comparing year t with t−1):")
        st.latex(r"M = -4.84 + 0.920\,DSRI + 0.528\,GMI + 0.404\,AQI + 0.892\,SGI + 0.115\,DEPI - 0.172\,SGAI + 4.679\,TATA - 0.327\,LVGI")
        st.markdown("M above −1.78 suggests a likely manipulator; PROBM = Φ(M). Missing components are set to their "
                    "neutral value (1, or 0 for TATA); at least 5 of 8 must be available.")
        st.markdown("**Montier C-score** (0–6), one point each for: widening gap between net income and CFO; rising days "
                    "sales outstanding; rising days sales of inventory; rising other current assets / revenue; falling "
                    "depreciation relative to PP&E; total asset growth above 10%.")
    with t[1]:
        st.markdown("**Altman Z-score** (original manufacturing model):")
        st.latex(r"Z = 1.2\frac{WC}{TA} + 1.4\frac{RE}{TA} + 3.3\frac{EBIT}{TA} + 0.6\frac{MVE}{TL} + 1.0\frac{Sales}{TA}")
        st.markdown("Zones: below 1.81 distress · 1.81–2.99 grey · above 2.99 safe.")
        st.markdown("**Probability of financial distress** (Campbell, Hilscher & Szilagyi, as used in Quantitative Value):")
        st.latex(r"LPFD = -20.26\,NIMTA - 7.13\,EXRET + 1.42\,TLMTA + 1.41\,SIGMA - 0.045\,RSIZE - 2.13\,CASHMTA + 0.075\,MB - 0.058\,PRICE - 9.16")
        st.latex(r"PFD = \frac{1}{1+e^{-LPFD}}")
        st.markdown("MTA = market value of equity + total liabilities. NIMTA uses annual net income / 4; EXRET is the "
                    "average monthly log excess return over the S&P 500 for the past 12 months; SIGMA is the annualized "
                    "volatility of daily returns over the past 3 months; PRICE is log(min(price, $15)).")
        st.markdown("**Ohlson O-score**:")
        st.latex(r"O = -1.32 - 0.407\log\tfrac{TA}{GNP\ index} + 6.03\tfrac{TL}{TA} - 1.43\tfrac{WC}{TA} + 0.0757\tfrac{CL}{CA} - 1.72X - 2.37\tfrac{NI}{TA} - 1.83\tfrac{FFO}{TL} + 0.285Y - 0.521\,\Delta NI")
        st.markdown("X = 1 if liabilities exceed assets; Y = 1 if net loss in both of the last two years; "
                    "probability = e^O / (1 + e^O).")
    with t[2]:
        st.markdown("**Price ratios as yields** (Ch 7) — flip the multiple so that higher = cheaper:")
        st.latex(r"\text{Earnings yield} = \frac{\text{Net income}}{\text{Market cap}} \qquad \frac{EBIT}{TEV} \qquad \frac{FCF}{TEV} \qquad \frac{GP}{TEV} \qquad \frac{\text{Book equity}}{\text{Market cap}}")
        st.latex(r"TEV = \text{Market cap} + \text{Debt (LT + current)} + \text{Lease obligations} + \text{Preferred} + \text{Minority} - \text{Cash}")
        st.latex(r"FCF = \text{CFO} - \text{CapEx} \qquad GP = \text{Revenue} - \text{COGS}")
        st.markdown("**Normalized** (Ch 8): the numerator is the average of up to 8 years of EBIT (or earnings), so one "
                    "unusually good or bad year does not decide the ranking.\n\n**Composite** (Ch 8): rank each chosen "
                    "ratio → average the ranks → re-rank.")
    with t[3]:
        st.markdown("**Franchise power** (Ch 5) — average percentile of:")
        st.latex(r"\text{8-yr geometric ROA} = \Big(\prod_{i}(1+ROA_i)\Big)^{1/n} - 1 \qquad \text{8-yr geometric ROC},\ ROC = \frac{EBIT}{NWC + \text{Net PP\&E}}")
        st.latex(r"\frac{\sum_{8\,yrs} FCF}{TA} \qquad MM = \max\big(\text{pct(margin growth)},\ \text{pct(margin stability)}\big),\ \ MS = \frac{\overline{GM}}{\sigma_{GM}}")
        st.markdown("Where fewer than 8 years exist (XBRL starts around 2009–2011), the available years (minimum 3) are used.")
        st.markdown("**F_SCORE** (Ch 6), 9 binary tests: ROA > 0; CFO > 0; ΔROA > 0; CFO > net income; long-term "
                    "leverage fell; current ratio rose; no net share issuance; gross margin rose; asset turnover rose. "
                    "If one or two tests cannot be computed the score is rescaled to 9.")
        st.markdown("**Quality** = average of the franchise-power and F_SCORE percentiles, re-ranked. **GP/A** "
                    "(gross profits / assets) and **DuPont** (ROE = margin × turnover × equity multiplier) are shown "
                    "on the deep-dive page.")
    with t[4]:
        st.markdown(
            "| Signal (Ch 8) | Indicator | Source | How it is used |\n|---|---|---|---|\n"
            "| Share actions | YoY change in diluted shares; buybacks − issuance as % of market cap | 10-K cash-flow statement | Optional BUY filter + dilution red flag — also in the backtest |\n"
            "| Insider trades | Net shares bought by insiders, last 6 months | Yahoo Finance (Form 4) | Optional BUY filter — today only |\n"
            "| Activism | Schedule 13D filed about the company in the past year | SEC EDGAR | Noted in theses as a possible catalyst |\n"
            "| Short selling | Shares short ÷ shares outstanding | Yahoo Finance | BUY cap + SELL red flag — today only |")
    with t[5]:
        st.markdown("A firm is a **SELL** candidate when it is in the most expensive X% on the chosen value measure "
                    "**and** carries at least N red flags (sidebar). Red flags: worst-20% accruals; M-score > −1.78; "
                    "C-score ≥ 4; Altman Z < 1.81; F_SCORE ≤ 3; bottom-20% franchise power; negative FCF; share count "
                    "up > 5%; top-10% asset growth; short interest > 10%. Loss-making SELLs are labelled "
                    "*speculative*. **AVOID** = cheap but failed step Step 1 · or Step 2 · (a likely value trap).")
    with t[6]:
        st.markdown(
            f"- **Formation dates:** 1 July each year, {m['labels'][0][:4]}–{m['labels'][-1][:4]} (the last is a partial year).\n"
            "- **No look-ahead:** a 10-K is used only if its SEC filing date is before the formation date, and the "
            "fiscal year must have ended within the prior 18 months. Values are taken *as originally filed*, not restated.\n"
            "- **Market cap on the formation date** = cover-page share count from the latest filing before that date × "
            "the month-end price, adjusted for any stock splits in between.\n"
            "- **Returns:** dividend-adjusted, equal-weighted at formation, then buy-and-hold for 12 months. A stock "
            "that stops trading is held as cash for the rest of that year.\n"
            "- **Benchmark:** S&P 500 total-return index; risk-free = 13-week T-bill yield.\n"
            "- **Measures:** CAGR, volatility, Sharpe, Sortino, CAPM α and β (OLS on monthly excess returns), maximum "
            "drawdown, best/worst month, % profitable months, value–glamour decile spreads.")
    with t[7]:
        st.markdown(
            "- **Fundamentals:** SEC EDGAR XBRL company facts (all 10-K filings), standard us-gaap tags with "
            "fallbacks for common alternatives.\n"
            "- **Prices, splits, short interest, insider summary:** Yahoo Finance via `yfinance`.\n"
            "- **Sectors:** mapped from SEC SIC codes to 11 GICS-style sectors.\n"
            "- **Universe:** NYSE- and Nasdaq-listed companies that file 10-Ks (foreign 20-F filers excluded), "
            "market cap ≥ $300M stored; the sidebar sets the working floor.")
        ui.warn("**Limitations.** Survivorship bias (only companies listed today have price histories); XBRL tagging "
                "differs across firms, so some line items are missing or approximated; the PFD and O-score use annual "
                "rather than quarterly inputs; insider and short-interest data are current snapshots only; no trading "
                "costs or short-borrow fees. Treat the backtest as evidence about how the screen behaves, not proof.")
        st.markdown("**Refreshing the data:** run `python pipeline/run_all.py` (about 30 minutes), then redeploy.")
