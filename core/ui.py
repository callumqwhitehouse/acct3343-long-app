"""Shared UI pieces: styling, sidebar controls, formatting, written theses."""
from dataclasses import asdict, fields

import numpy as np
import pandas as pd
import streamlit as st

from core import engine
from core import charts
from core.charts import money

AUTHOR = "Callum Whitehouse"
COURSE = "ACCT 3343 · Financial Accounting Analysis"

THEME_VARS = {
    "light": "--ink:#0b0b0b; --ink2:#52514e; --muted:#6f6e69; --line:#e1e0d9; --card:#fcfcfb; --chip:#f0efec;"
             "--accent:#2a78d6; --take-bg:#f5f8fd; --warn-bg:#fdf6f2; --focus:#1c5cab;",
    "dark": "--ink:#f0efec; --ink2:#c3c2b7; --muted:#a3a29b; --line:#2f2f2c; --card:#1a1a19; --chip:#262624;"
            "--accent:#5598e7; --take-bg:#14202f; --warn-bg:#2a1c15; --focus:#86b6ef;",
}
SIGNAL_VARS = {
    False: "--buy:#0ca30c; --sell:#d03b3b; --avoid:#ec835a; --hold:#6f6e69; --avoid-ink:#fff;",
    True: "--buy:#2a78d6; --sell:#eb6834; --avoid:#eda100; --hold:#6f6e69; --avoid-ink:#0b0b0b;",
}
LARGE_CSS = """
html { font-size: 18px; }
.lede { font-size: 1.08rem !important; }
.small, .takeaway, .warnbox { font-size: 1rem !important; }
"""

CSS = """
<style>
:root { __VARS__ }
/* visible keyboard focus for every interactive element */
a:focus-visible, button:focus-visible, [role="tab"]:focus-visible, input:focus-visible,
[role="slider"]:focus-visible, [role="combobox"]:focus-visible { outline: 3px solid var(--focus) !important;
  outline-offset: 2px; }
.page-tip { color: var(--ink2); font-size: 0.92rem; margin: -0.3rem 0 0.8rem 0; }
.page-tip b { color: var(--ink); }
.screen-line { border: 1px solid var(--line); background: var(--card); border-radius: 8px; padding: 6px 12px;
  color: var(--ink2); font-size: 0.86rem; margin: 0 0 1rem 0; }
.legend-row { display:flex; flex-wrap: wrap; gap: 14px; margin: 0.2rem 0 0.8rem 0; color: var(--ink2); font-size: 0.9rem; }
.legend-row span b { color: var(--ink); }
.block-container { padding-top: 3.2rem; padding-bottom: 3rem; max-width: 1280px; }
h1 { font-weight: 750 !important; letter-spacing: -0.02em; }
h2, h3 { letter-spacing: -0.01em; }
div[data-testid="stMetric"] { background: var(--card); }
div[data-testid="stMetricLabel"] p { color: var(--ink2); font-size: 0.82rem; }
.byline { color: var(--ink2); font-size: 0.9rem; margin-bottom: -0.6rem; }
.lede { color: var(--ink2); font-size: 1.02rem; line-height: 1.55; max-width: 980px; }
.badge { display:inline-block; padding: 2px 10px; border-radius: 999px; font-weight: 650; font-size: 0.8rem;
         letter-spacing: .02em; color: white; vertical-align: middle; }
.badge.BUY { background: var(--buy); } .badge.SELL { background: var(--sell); }
.badge.AVOID { background: var(--avoid); color: var(--avoid-ink); } .badge.HOLD { background: var(--hold); }
.chip { display:inline-block; padding: 1px 8px; margin: 2px 4px 2px 0; border-radius: 6px; font-size: 0.8rem;
        background: var(--chip); color: var(--ink2); }
.takeaway { border-left: 3px solid var(--accent); padding: 6px 12px; background: var(--take-bg); color: var(--ink);
            border-radius: 0 6px 6px 0; margin: 0.2rem 0 1.2rem 0; font-size: 0.95rem; }
.warnbox { border-left: 3px solid #ec835a; padding: 6px 12px; background: var(--warn-bg); color: var(--ink);
           border-radius: 0 6px 6px 0; margin: 0.2rem 0 1rem 0; font-size: 0.92rem; }
.clock { display:flex; gap: 10px; align-items: stretch; margin: 6px 0 14px 0; flex-wrap: wrap; }
.clock .step { flex: 1; min-width: 130px; border: 1px solid var(--line); border-radius: 10px; padding: 10px 14px;
               background: var(--card); color: var(--ink); }
.clock .step b { display:block; font-size: 0.78rem; letter-spacing: .06em; color: var(--accent); }
.clock .arrow { align-self: center; color: var(--muted); font-size: 1.3rem; }
.small { color: var(--ink2); font-size: 0.85rem; }
section[data-testid="stSidebar"] .stExpander summary p { font-weight: 600; }
</style>
"""


def theme_kind():
    """The viewer's active theme ('light' or 'dark'), following Streamlit's settings menu."""
    try:
        return "dark" if st.context.theme.type == "dark" else "light"
    except Exception:
        return "light"


def style(kind="light", cvd=False, large=False):
    css = CSS.replace("__VARS__", THEME_VARS[kind] + SIGNAL_VARS[bool(cvd)])
    if large:
        css = css.replace("</style>", LARGE_CSS + "</style>")
    st.markdown(css, unsafe_allow_html=True)


def badge(sig):
    return f"<span class='badge {sig}'>{charts.SHAPE_GLYPH.get(sig, '')} {sig}</span>"


def icon(sig):
    """Coloured dot for a signal in plain-text labels (blue/orange when colorblind mode is on)."""
    return charts.SIGNAL_ICON.get(sig, "")


def label(sig):
    return f"{icon(sig)} {sig}"


# ------------------------------------------------------------------ plain-language help
GLOSSARY = {
    "BUY": "Cheap on the value measure, passed the manipulation and distress tests, and high quality.",
    "SELL": "Expensive versus other profitable firms and carrying several accounting or risk red flags "
            "(or loss-making and priced on hope).",
    "AVOID": "Looks cheap but failed the manipulation or distress tests: a likely value trap.",
    "HOLD": "No signal under the current settings.",
    "CAGR": "Compound annual growth rate: the steady yearly return that turns the starting value into the "
            "ending value.",
    "Sharpe": "Return above the risk-free rate per unit of volatility. Higher is better; the S&P 500 is "
              "usually 0.5 to 1.",
    "Sortino": "Like Sharpe, but only counts downside volatility.",
    "Alpha": "Return left over after accounting for market exposure (CAPM). Positive = beat the market's "
             "risk-adjusted return. |t| above 2 is usually called significant.",
    "Beta": "How much the portfolio moves when the market moves 1%.",
    "Max drawdown": "The largest fall from a previous peak: the worst loss an investor would have sat through.",
    "EBIT/TEV": "Operating profit divided by total enterprise value (market cap + debt − cash). Higher = cheaper. "
                "Historically the strongest single value ratio in the price-ratio horse race.",
    "F_SCORE": "Piotroski's 9-point checklist of improving profitability, liquidity and efficiency. "
               "7–9 strong, 0–3 weak.",
    "Altman Z": "Bankruptcy-risk score from five ratios. Below 1.81 = distress zone, above 2.99 = safe.",
    "M-score": "Beneish's earnings-manipulation score. Above −1.78 = more likely to be manipulating earnings.",
    "C-score": "Montier's six warning signs of aggressive accounting. 0 = clean, 6 = worst.",
    "STA": "Scaled total accruals: (net income − operating cash flow) / assets. Positive = earnings not backed "
           "by cash.",
    "Red flags": "Count of warnings: poor accruals, high M-score or C-score, distress, low F_SCORE, weak "
                 "franchise, negative FCF, dilution, rapid asset growth, high short interest.",
    "Equal-weight universe": "Every screened firm held in equal amounts: the like-for-like benchmark for "
                             "equal-weighted portfolios.",
}


def page_header(title, lede, tip=None, charts_hint=True):
    """Consistent page top: title, one-sentence purpose, what to try first, and how charts respond."""
    st.title(title)
    st.markdown(f"<div class='lede'>{lede}</div>", unsafe_allow_html=True)
    if tip:
        st.markdown(f"<div class='page-tip'>👉 <b>Try this:</b> {tip}</div>", unsafe_allow_html=True)
    if charts_hint:
        st.caption(CHART_HINT)


def screen_line(s):
    st.markdown(f"<div class='screen-line'>🎛️ <b>Current screen:</b> {settings_summary(s)}</div>",
                unsafe_allow_html=True)


SHORT_MEANING = {"BUY": "cheap, clean and high quality", "SELL": "expensive with red flags",
                 "AVOID": "cheap but risky (value trap)", "HOLD": "no signal"}


def signal_legend():
    parts = [f"<span>{charts.SHAPE_GLYPH[k]} <b>{k}</b> = {SHORT_MEANING[k]}</span>" for k in SHORT_MEANING]
    st.markdown("<div class='legend-row'>" + "".join(parts) + "</div>", unsafe_allow_html=True)


PLOTLY_CONFIG = {
    "displaylogo": False,
    # Scroll wheel zooms where the mouse is; click-and-drag moves the view; double-click resets.
    "scrollZoom": True,
    "doubleClick": "reset",
    # The mouse does the zooming and moving, so the toolbar keeps only "save as PNG".
    "modeBarButtonsToRemove": ["zoom2d", "pan2d", "zoomIn2d", "zoomOut2d", "autoScale2d", "resetScale2d",
                               "lasso2d", "select2d", "toggleSpikelines", "hoverClosestCartesian",
                               "hoverCompareCartesian"],
    "toImageButtonOptions": {"format": "png", "scale": 2},
}

CHART_HINT = ("🖱️ **Using the charts:** hover over a point for details · scroll to zoom in and out · "
              "click and drag to move around · double-click to reset")


def chart(fig, table=None, note=None, key=None, **_):
    """Render a chart with a standard toolbar and an optional 'Show the numbers' table underneath."""
    fig.update_layout(dragmode="pan")
    st.plotly_chart(fig, width="stretch", config=PLOTLY_CONFIG, key=key)
    if table is not None and len(table):
        with st.expander("📋 Show the numbers" + (f": {note}" if note else "")):
            st.dataframe(table, hide_index=True, width="stretch")


def takeaway(text):
    st.markdown(f"<div class='takeaway'>💡 {text}</div>", unsafe_allow_html=True)


def warn(text):
    st.markdown(f"<div class='warnbox'>⚠️ {text}</div>", unsafe_allow_html=True)


def pct(x, d=1, sign=False):
    if x is None or not np.isfinite(x):
        return "n/a"
    return f"{x:+.{d}%}" if sign else f"{x:.{d}%}"


def num(x, d=2):
    if x is None or not np.isfinite(x):
        return "n/a"
    return f"{x:,.{d}f}"


# ------------------------------------------------------------------ sidebar
PCT_FIELDS = {"accrual_cut", "pfd_cut", "cheap_cut", "expensive_cut", "quality_keep", "max_short_pct", "o_max"}
MCAP_STEPS = [0.3, 0.5, 1.0, 2.0, 5.0, 10.0, 25.0, 50.0]


def _defaults(preset):
    s = engine.Settings()
    for k, v in engine.PRESETS.get(preset, {}).items():
        setattr(s, k, v)
    return s


def _to_widget(s, all_sectors):
    """Settings object -> dict of widget values (percent fields as whole numbers)."""
    out = {}
    for f in fields(s):
        v = getattr(s, f.name)
        if f.name in PCT_FIELDS:
            v = int(round(v * 100))
        if f.name == "sectors":
            v = [x for x in all_sectors if x not in engine.DEFAULT_SECTORS_EXCLUDED]
        if f.name == "composite":
            v = list(v)
        out[f.name] = v
    return out


def _apply(s, all_sectors):
    """Load a preset into the persistent store and into every widget."""
    vals = _to_widget(s, all_sectors)
    st.session_state["cfg"] = dict(vals)
    for k, v in vals.items():
        st.session_state["w_" + k] = v


SIMPLE_HELP = {
    "min_mcap_b": "Smaller firms are harder to trade; the course drops the smallest firms.",
    "cheap_cut": "How deep into the cheapest firms the BUY screen looks.",
    "min_fscore": "F_SCORE counts 9 signs of improving financial health. Higher = stricter.",
    "min_red_flags": "How many accounting or risk warnings an expensive firm needs before it is a SELL.",
}


def sidebar(all_sectors):
    ss = st.session_state
    if "cfg" not in ss:
        ss["w_preset"] = "Course default (Quantitative Value)"
        _apply(_defaults(ss["w_preset"]), all_sectors)
    # Hidden widgets (simple mode) lose their state in Streamlit, so every value is mirrored
    # in ss["cfg"]: take the latest widget value if it exists, otherwise re-seed the widget.
    for k in list(ss["cfg"]):
        if "w_" + k in ss:
            ss["cfg"][k] = ss["w_" + k]
        else:
            ss["w_" + k] = ss["cfg"][k]

    def on_preset():
        _apply(_defaults(ss["w_preset"]), all_sectors)

    with st.sidebar:
        st.markdown("### 🎛️ Screen controls")
        st.caption("Every page (ideas, charts and the 10-year backtest) updates as soon as you change these.")
        st.selectbox("Start from a preset", list(engine.PRESETS), key="w_preset", on_change=on_preset,
                     help="A preset sets every control. Then fine-tune anything.")
        advanced = st.toggle("Show every control (all 5 course steps)", key="ui_advanced",
                             help="Off: the four settings that matter most. On: every test in the screen.")

        if not advanced:
            with st.container(border=True):
                st.select_slider("Smallest company to include", MCAP_STEPS, key="w_min_mcap_b",
                                 format_func=lambda v: f"${v:g}B market cap", help=SIMPLE_HELP["min_mcap_b"])
                st.slider("BUY: look at the cheapest …", 5, 40, key="w_cheap_cut", format="%d%% of firms",
                          help=SIMPLE_HELP["cheap_cut"])
                st.slider("BUY: minimum financial-health score (F_SCORE)", 0, 9, key="w_min_fscore",
                          help=SIMPLE_HELP["min_fscore"])
                st.slider("SELL: red flags needed", 1, 6, key="w_min_red_flags", help=SIMPLE_HELP["min_red_flags"])
        else:
            with st.expander("🌐 Universe", expanded=False):
                st.select_slider("Minimum market cap ($B)", MCAP_STEPS, key="w_min_mcap_b",
                                 format_func=lambda v: f"${v:g}B",
                                 help="The course horse race drops the smallest 40% of firms for liquidity.")
                st.multiselect("Sectors", all_sectors, key="w_sectors",
                               help="Quantitative Value excludes banks, insurers and REITs: their balance sheets "
                                    "break accrual, distress and EBIT/TEV logic.")

            with st.expander("Step 1 · Avoid manipulation", expanded=False):
                st.slider("Exclude worst % on COMBOACCRUAL (STA + SNOA)", 0, 30, key="w_accrual_cut", format="%d%%",
                          help="Firms whose earnings run furthest ahead of cash flow.")
                st.toggle("Exclude Beneish M-score above threshold", key="w_use_mscore")
                st.slider("M-score threshold", -3.0, -1.0, step=0.01, key="w_m_thresh",
                          disabled=not ss["w_use_mscore"],
                          help="Beneish's cut-off is -1.78; higher = more likely manipulator.")
                st.toggle("Exclude high Montier C-score", key="w_use_cscore")
                st.slider("Exclude C-score at or above", 3, 6, key="w_c_max", disabled=not ss["w_use_cscore"])

            with st.expander("Step 2 · Avoid financial distress", expanded=False):
                st.slider("Exclude worst % on probability of distress (PFD)", 0, 30, key="w_pfd_cut", format="%d%%")
                st.toggle("Require Altman Z above floor", key="w_use_altman")
                st.slider("Altman Z floor", 0.0, 3.0, step=0.05, key="w_z_min", disabled=not ss["w_use_altman"],
                          help="< 1.81 distress zone · 1.81 to 2.99 grey · > 2.99 safe")
                st.toggle("Cap Ohlson O-score bankruptcy probability", key="w_use_ohlson")
                st.slider("Max O-score probability", 5, 95, key="w_o_max", format="%d%%",
                          disabled=not ss["w_use_ohlson"])

            with st.expander("Step 3 · Find cheap stocks", expanded=True):
                opts = list(engine.VALUE_RATIOS) + ["composite"]
                st.selectbox("Value measure", opts, key="w_value_measure",
                             format_func=lambda k: "Composite (rank → sum → re-rank)" if k == "composite"
                             else engine.VALUE_RATIOS[k],
                             help="EBIT/TEV has historically been the strongest single value ratio. Normalized (8-yr) "
                                  "and composite measures smooth out one unusual year.")
                if ss["w_value_measure"] == "composite":
                    st.multiselect("Ratios in the composite", list(engine.VALUE_RATIOS), key="w_composite",
                                   format_func=lambda k: engine.VALUE_RATIOS[k])
                st.slider("BUY side: cheapest % of universe", 5, 40, key="w_cheap_cut", format="%d%%")
                st.slider("SELL side: most expensive % of profitable firms", 5, 40, key="w_expensive_cut",
                          format="%d%%")

            with st.expander("Step 4 · Find high quality", expanded=True):
                st.slider("Keep top % on quality among cheap firms", 10, 100, key="w_quality_keep", format="%d%%",
                          help="Quality = average of franchise power (8-yr ROA, ROC, FCF, margins) and F_SCORE "
                               "percentiles.")
                st.slider("Minimum F_SCORE (0–9)", 0, 9, key="w_min_fscore")

            with st.expander("Step 5 · Market signals", expanded=False):
                st.toggle("BUY only if share count did not rise (no dilution)", key="w_require_buybacks")
                st.slider("BUY only if short interest ≤", 2, 50, key="w_max_short_pct", format="%d%%",
                          help="Short % of shares outstanding (Yahoo). Today's screen only; no history exists.")
                st.toggle("BUY only if insiders were net buyers (6 months)", key="w_require_insider_buying",
                          help="Today's screen only.")

            with st.expander("SELL rule", expanded=False):
                st.slider("Minimum red flags for SELL", 1, 6, key="w_min_red_flags",
                          help="Red flags: poor accruals, high M-score, high C-score, distress, low F_SCORE, weak "
                               "franchise, negative FCF, dilution, rapid asset growth, high short interest.")
                st.toggle("Include loss-making (speculative) shorts", key="w_include_speculative")

        st.button("↺ Reset to preset", on_click=on_preset, width="stretch")

        with st.expander("♿ Display & accessibility", expanded=False):
            st.toggle("Colorblind-friendly colors", key="ui_cvd",
                      help="BUY becomes blue and SELL orange instead of green and red. Shapes (▲ BUY, ▼ SELL, "
                           "◆ AVOID) are always used as well, so color is never the only cue.")
            st.toggle("Larger text", key="ui_large")
            st.caption("Light or dark mode follows your device setting. Every chart has a "
                       "“Show the numbers” table underneath for screen readers and exact values.")

    for k in list(ss["cfg"]):
        if "w_" + k in ss:
            ss["cfg"][k] = ss["w_" + k]
    s = engine.Settings()
    for f in fields(s):
        v = ss["cfg"].get(f.name, getattr(s, f.name))
        if f.name in PCT_FIELDS:
            v = v / 100.0
        if f.name in ("sectors", "composite"):
            v = tuple(v)
        setattr(s, f.name, v)
    if not s.composite:
        s.composite = ("ebit_tev",)
    return s


def settings_summary(s):
    """One readable line describing the active screen."""
    vm = "composite" if s.value_measure == "composite" else engine.VALUE_RATIOS[s.value_measure].split(" (")[0]
    parts = [
        f"Firms ≥ ${s.min_mcap_b:g}B",
        f"{len(s.sectors)} sectors" if s.sectors else "all sectors",
        f"value measure: {vm}",
        f"BUY = cheapest {s.cheap_cut:.0%} · top {s.quality_keep:.0%} quality · F_SCORE ≥ {s.min_fscore}",
        f"SELL = priciest {s.expensive_cut:.0%} of profitable firms + {s.min_red_flags}+ red flags",
    ]
    return " · ".join(parts)


# ------------------------------------------------------------------ written analysis
def thesis(r, med, side):
    """Number-backed bullet points for one company."""
    out = []
    ev = r["ebit_tev"]
    mult = (1 / ev) if np.isfinite(ev) and ev > 0 else np.nan
    if side == "BUY":
        out.append(f"**Cheap:** cheaper than {r['cheap_pct']:.0%} of screened firms. EBIT/TEV {pct(ev)} vs a "
                   f"{pct(med['ebit_tev'])} median" + (f" — about {mult:.0f}× operating profit." if np.isfinite(mult) else "."))
        fp = r.get("franchise_pct")
        q = f"**Quality:** F_SCORE {r['f_score']:.0f}/9"
        if np.isfinite(fp):
            q += f"; franchise power better than {fp:.0%} of firms (8-yr ROA {pct(r['roa8'])})"
        q += f"; gross profits/assets {num(r['gpa'])} vs {num(med['gpa'])} median."
        out.append(q)
        out.append(f"**Earnings quality:** STA {pct(r['sta'])} "
                   f"({'cash flow above earnings' if r['sta'] < 0 else 'earnings above cash flow'}); "
                   f"Beneish M {num(r['m_score'])} (warning above −1.78); C-score {num(r['c_score'], 0)}/6.")
        z = r["altman_z"]
        zone = "safe" if z > 2.99 else "grey" if z >= 1.81 else "distress"
        out.append(f"**Balance sheet:** Altman Z {num(z)} ({zone} zone); probability of distress lower than "
                   f"{1 - r['pfd_risk']:.0%} of screened firms.")
        sig = []
        if np.isfinite(r.get("buyback_yield", np.nan)) and r["buyback_yield"] > 0.01:
            sig.append(f"net buybacks of {pct(r['buyback_yield'])} of market cap")
        if np.isfinite(r.get("insider_net_shares", np.nan)) and r["insider_net_shares"] > 0:
            sig.append("insiders were net buyers over 6 months")
        if r.get("activist_13d", 0) and r["activist_13d"] > 0:
            sig.append(f"{int(r['activist_13d'])} Schedule 13D (activist) filing(s) in the past year")
        if sig:
            out.append("**Signals:** " + "; ".join(sig) + ".")
        risks = []
        if zone != "safe":
            risks.append(f"Altman Z in the {zone} zone")
        if np.isfinite(r.get("sales_growth", np.nan)) and r["sales_growth"] < -0.05:
            risks.append(f"sales fell {pct(-r['sales_growth'], 0)} last year")
        risks.append("cheap stocks can stay cheap; check the latest quarter for one-offs")
        out.append("**Risks:** " + "; ".join(risks) + ".")
    else:
        flags = [engine.RED_FLAGS[k] for k in engine.RED_FLAGS if bool(r.get(k)) is True]
        if r["ebit"] <= 0:
            out.append(f"**Priced on hope:** operating loss of {money(-r['ebit'])} last year, yet valued at {money(r['mcap'])}.")
        else:
            out.append(f"**Expensive:** pricier than {1 - r['exp_pct']:.0%} of profitable screened firms. EBIT/TEV {pct(ev)} vs "
                       f"{pct(med['ebit_tev'])} median" + (f" — about {mult:.0f}× operating profit." if np.isfinite(mult) else "."))
        out.append(f"**Red flags ({len(flags)}):** " + "; ".join(flags) + ".")
        out.append(f"**Detail:** STA {pct(r['sta'])}, SNOA {pct(r['snoa'], 0)}, M-score {num(r['m_score'])}, "
                   f"F_SCORE {num(r['f_score'], 0)}/9, Altman Z {num(r['altman_z'])}, FCF {money(r['fcf'])}.")
        risks = []
        if np.isfinite(r.get("sales_growth", np.nan)) and r["sales_growth"] > 0.25:
            risks.append(f"sales grew {pct(r['sales_growth'], 0)} — it may grow into the price")
        risks.append("expensive stocks can keep rising and a short's loss is unlimited, so size positions small")
        out.append("**Risks to the short:** " + "; ".join(risks) + ".")
    return out
