"""Quantitative Value Lab — ACCT 3343 analysis app (long version).

Run locally:  streamlit run streamlit_app.py
"""
import streamlit as st

st.set_page_config(page_title="Quantitative Value Lab · ACCT 3343", page_icon="📊", layout="wide",
                   initial_sidebar_state="expanded")

from core import charts, data, skins, ui  # noqa: E402
from views import overview, ideas, screener, company, backtest_page, lab, method  # noqa: E402

feats = data.features()
sectors = sorted(feats["sector"].dropna().unique())
st.session_state["settings"] = ui.sidebar(sectors)
# One design for everyone: the "Neon Terminal" dark skin (see core/skins.py)
_skin = skins.active()
_cvd, _large = st.session_state.get("ui_cvd", False), st.session_state.get("ui_large", False)
charts.use_theme("dark", cvd=_cvd, large=_large, skin=_skin)
ui.style("dark", cvd=_cvd, large=_large)
skins.inject(_skin, cvd=_cvd)

pages = [
    st.Page(overview.render, title="Dashboard", icon="📊", default=True),
    st.Page(ideas.render, title="Top ideas", icon="⭐", url_path="ideas"),
    st.Page(screener.render, title="Screener", icon="🔎", url_path="screener"),
    st.Page(company.render, title="Company deep dive", icon="🏢", url_path="company"),
    st.Page(backtest_page.render, title="Backtest", icon="📈", url_path="backtest"),
    st.Page(lab.render, title="Strategy lab", icon="🧪", url_path="lab"),
    st.Page(method.render, title="Methodology", icon="📚", url_path="methodology"),
]
st.session_state["_pages"] = {(p.url_path or "dashboard"): p for p in pages}
nav = st.navigation(pages, position="top")
nav.run()

st.divider()
st.caption(f"{ui.AUTHOR} · {ui.COURSE} · Data: SEC EDGAR XBRL 10-K filings and Yahoo Finance prices. "
           "Screening output for a course project — not investment advice.")
