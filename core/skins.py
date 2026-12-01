"""The app's visual design ("Deep Ocean"): background, fonts, colours, cards, hero banner, chart palette.

Navy gradient with slow-moving light glows and flowing waves, electric-blue accents, grid-lined panels,
Manrope for text and IBM Plex Mono for numbers and labels. All animation is slow and stops for viewers
who ask their system to reduce motion.
"""
import html
import re

import numpy as np
import pandas as pd
import streamlit as st

SKINS = {"ocean": "Deep Ocean"}
DEFAULT = "ocean"

# ------------------------------------------------------------------ chart palettes (merged into core.charts)
CHART = {
    "ocean": dict(
        FONT="Manrope, system-ui, sans-serif",
        INK="#e8f1fb", INK2="#9db4cc", MUTED="#6f86a0", GRID="rgba(46,197,255,0.08)", AXIS="rgba(46,197,255,0.24)",
        SURFACE="#050b16", HOVER_BG="#0b1626", LABEL_BG="rgba(5,11,22,0.85)",
        SOFT="#1d5b8c", SOFT_RED="#9f2d4a", BLUE="#2ec5ff", ORANGE="#f5a524",
        GOOD="#34d399", BAD="#fb7185", GOOD_TEXT="#34d399", BAD_TEXT="#fb7185",
        SIGNAL={"BUY": "#34d399", "SELL": "#fb7185", "AVOID": "#f5a524", "HOLD": "#24344a"},
        SERIES={"BUY": "#34d399", "SELL": "#fb7185", "S&P 500": "#2ec5ff", "Universe (equal-weight)": "#7d93ab",
                "Long BUY / short SELL": "#f5a524", "Strategy": "#34d399"},
        CAT=["#2ec5ff", "#f5a524", "#34d399", "#c084fc", "#fb7185", "#a3e635", "#60a5fa", "#f97316"],
        RAMP=["#0b2a4a", "#0e3a66", "#124a82", "#155e9e", "#1873b8", "#1d8bd4", "#2ec5ff", "#6fd6ff", "#a3e5ff", "#d2f3ff"],
        DIVERGING=[[0.0, "#fb7185"], [0.25, "#7a2a3d"], [0.5, "#16233a"], [0.75, "#155e9e"], [1.0, "#2ec5ff"]],
    ),
}

# ------------------------------------------------------------------ CSS
FONTS = {
    "ocean": "https://fonts.googleapis.com/css2?family=Manrope:wght@400;500;600;700;800&family=IBM+Plex+Mono:wght@400;500;600&display=swap",
}

VARS = {
    "ocean": """
  --qv-font: 'Manrope', system-ui, sans-serif; --qv-font-head: 'Manrope', system-ui, sans-serif;
  --qv-font-mono: 'IBM Plex Mono', ui-monospace, monospace; --qv-head-track: -0.045em;
  --qv-bg: linear-gradient(180deg, #030812 0%, #06101e 45%, #050b16 100%); --qv-sidebar: rgba(4,10,20,0.94);
  --qv-panel: rgba(8,18,32,0.72); --qv-panel-border: rgba(120,170,220,0.18);
  --qv-text: #eef5fd; --qv-text2: #9fb6cf; --qv-muted: #6d859f;
  --qv-accent: #2ec5ff; --qv-accent2: #1d8bd4; --qv-accent3: #f5a524; --qv-glow: rgba(46,197,255,0.35);
  --qv-take-bg: rgba(46,197,255,0.06); --qv-ticker-bg: rgba(8,18,32,0.6);
  --qv-card-shadow: 0 18px 50px -30px rgba(46,197,255,0.45);
  --qv-tint-1: linear-gradient(160deg, rgba(46,197,255,0.14), rgba(8,18,32,0.7));
  --qv-tint-2: linear-gradient(160deg, rgba(46,197,255,0.10), rgba(8,18,32,0.7));
  --qv-tint-3: linear-gradient(160deg, rgba(245,165,36,0.14), rgba(8,18,32,0.7));
  --qv-tint-4: linear-gradient(160deg, rgba(52,211,153,0.12), rgba(8,18,32,0.7));
  --buy:#059669; --sell:#e11d48; --avoid:#d97706; --hold:#334155; --avoid-ink:#fff;
""",
}

# Slow-moving background layer for each skin (rendered on .stApp::before / ::after)
BACKDROP = {
    "ocean": """
.stApp::before { background:
   radial-gradient(45% 50% at 85% 18%, rgba(46,197,255,0.16), transparent 70%),
   radial-gradient(30% 35% at 92% 70%, rgba(245,165,36,0.08), transparent 70%),
   radial-gradient(35% 40% at 5% 95%, rgba(29,139,212,0.12), transparent 70%); }
.stApp::after { background-image:
   linear-gradient(rgba(120,170,220,0.045) 1px, transparent 1px),
   linear-gradient(90deg, rgba(120,170,220,0.045) 1px, transparent 1px);
   background-size: 56px 56px; opacity: .7;
   mask-image: radial-gradient(70% 60% at 70% 20%, #000, transparent 85%); }
""",
}

BASE_CSS = """
@import url('__FONTS__');
:root { __VARS__ }
.stApp { background: var(--qv-bg) !important; color: var(--qv-text); isolation: isolate; }
.stApp::before, .stApp::after { content: ""; position: fixed; inset: -10%; pointer-events: none; z-index: -1; }
.stApp::before { animation: qvDrift 38s ease-in-out infinite alternate; }
[data-testid="stAppViewContainer"], [data-testid="stMain"], .main { background: transparent !important; }
header[data-testid="stHeader"] { background: rgba(0,0,0,0.25) !important; backdrop-filter: blur(10px);
  border-bottom: 1px solid var(--qv-panel-border); }
section[data-testid="stSidebar"] > div:first-child { background: var(--qv-sidebar) !important;
  border-right: 1px solid var(--qv-panel-border); backdrop-filter: blur(14px); }

/* typography: sharper fonts, tighter headings; icons keep their own font */
.stApp, .stApp p, .stApp li, .stApp label, .stApp input, .stApp textarea, .stApp button,
.stApp [data-testid="stMarkdownContainer"], .stApp [data-testid="stCaptionContainer"], .stApp .lede,
.stApp [data-testid="stMetricLabel"] { font-family: var(--qv-font) !important; }
.stApp h1, .stApp h2, .stApp h3, .stApp h4, .stApp h5 { font-family: var(--qv-font-head) !important;
  letter-spacing: var(--qv-head-track) !important; color: var(--qv-text) !important; }
.stApp h3 { font-weight: 700 !important; }
.stApp .lede, .stApp .page-tip, .stApp .small { color: var(--qv-text2) !important; }
[data-testid="stMetricValue"] { font-family: var(--qv-font-mono) !important; color: var(--qv-text) !important;
  text-shadow: 0 0 18px var(--qv-glow); }
[data-testid="stMetricDelta"] { font-family: var(--qv-font-mono) !important; }

/* cards and panels */
div[data-testid="stMetric"] { background: var(--qv-panel) !important; border: 1px solid var(--qv-panel-border) !important;
  border-radius: 16px !important; box-shadow: var(--qv-card-shadow); backdrop-filter: blur(12px);
  transition: border-color .25s, transform .25s; }
div[data-testid="stMetric"]:hover { border-color: var(--qv-accent) !important; transform: translateY(-2px); }
div[data-testid="stVerticalBlockBorderWrapper"] { border-color: var(--qv-panel-border) !important; border-radius: 16px !important;
  background: var(--qv-panel); box-shadow: var(--qv-card-shadow); backdrop-filter: blur(12px); }
div[data-testid="stVerticalBlockBorderWrapper"]:has(.qv-tint-1) { background: var(--qv-tint-1) !important; }
div[data-testid="stVerticalBlockBorderWrapper"]:has(.qv-tint-2) { background: var(--qv-tint-2) !important; }
div[data-testid="stVerticalBlockBorderWrapper"]:has(.qv-tint-3) { background: var(--qv-tint-3) !important; }
div[data-testid="stVerticalBlockBorderWrapper"]:has(.qv-tint-4) { background: var(--qv-tint-4) !important; }
div[data-testid="stVerticalBlockBorderWrapper"]:has(.qv-tint) { transition: transform .25s, border-color .25s; }
div[data-testid="stVerticalBlockBorderWrapper"]:has(.qv-tint):hover { transform: translateY(-3px);
  border-color: var(--qv-accent) !important; }
.qv-tint { display: none; }
[data-testid="stExpander"] details { background: var(--qv-panel) !important; border-color: var(--qv-panel-border) !important;
  border-radius: 14px !important; }
.stApp .screen-line { background: var(--qv-panel) !important; border-color: var(--qv-panel-border) !important;
  color: var(--qv-text2) !important; backdrop-filter: blur(10px); }
.stApp .takeaway { background: var(--qv-take-bg) !important; border-left: 3px solid var(--qv-accent) !important;
  color: var(--qv-text) !important; }
.stApp .clock .step { background: var(--qv-panel) !important; border-color: var(--qv-panel-border) !important; }
.stApp .clock .step b { color: var(--qv-accent) !important; font-family: var(--qv-font-mono) !important; }

/* controls */
.stButton button, [data-testid="stBaseButton-secondary"] { background: var(--qv-panel) !important;
  border: 1px solid var(--qv-panel-border) !important; border-radius: 10px !important; }
.stButton button:hover { border-color: var(--qv-accent) !important; color: var(--qv-accent) !important;
  box-shadow: 0 0 18px -4px var(--qv-glow); }
[data-testid="stPageLink"] a { border-radius: 10px; }
[data-testid="stPageLink"] a span, [data-testid="stPageLink"] a p { color: var(--qv-accent) !important; font-weight: 600; }
button[role="tab"][aria-selected="true"] p { color: var(--qv-accent) !important; }
[data-baseweb="tab-highlight"] { background: linear-gradient(90deg, var(--qv-accent), var(--qv-accent2)) !important; height: 3px !important; }
[data-testid="stSlider"] [role="slider"] { background: var(--qv-accent) !important; box-shadow: 0 0 0 4px rgba(255,255,255,0.06), 0 0 16px var(--qv-glow) !important; }
header a[data-testid="stTopNavLink"] p, header [data-testid="stNavLink"] span { font-family: var(--qv-font) !important; }

/* ---------------- hero ---------------- */
.qv-hero { position: relative; display: grid; grid-template-columns: 1.25fr 1fr; gap: 34px; align-items: center;
  margin: 0.2rem 0 1.2rem 0; padding: 10px 0 8px 0; }
.qv-eyebrow { font-family: var(--qv-font-mono); font-size: .78rem; letter-spacing: .22em; text-transform: uppercase;
  color: var(--qv-text2); display: flex; align-items: center; gap: 10px; }
.qv-eyebrow i { width: 7px; height: 7px; border-radius: 50%; background: var(--qv-accent);
  box-shadow: 0 0 12px var(--qv-accent); animation: qvPulse 2.4s ease-in-out infinite; }
.qv-title { font-family: var(--qv-font-head); font-weight: 800; line-height: .98; margin: 14px 0 16px 0;
  font-size: clamp(2.6rem, 5.4vw, 4.6rem); letter-spacing: var(--qv-head-track); }
.qv-title span { display: block; }
.qv-sub { color: var(--qv-text2); font-size: 1.08rem; line-height: 1.6; max-width: 640px; }
.qv-sub b { color: var(--qv-text); }
.qv-chips { display: flex; gap: 10px; margin-top: 18px; flex-wrap: wrap; }
.qv-chip { font-family: var(--qv-font-mono); font-size: .76rem; letter-spacing: .08em; text-transform: uppercase;
  padding: 7px 12px; border-radius: 999px; border: 1px solid var(--qv-panel-border); color: var(--qv-text2);
  background: var(--qv-panel); }
.qv-chip b { color: var(--qv-accent); }

/* signal panel */
.qv-panel { position: relative; border: 1px solid var(--qv-panel-border); border-radius: 18px; padding: 16px 18px 14px;
  background: var(--qv-panel); backdrop-filter: blur(14px); box-shadow: var(--qv-card-shadow); overflow: hidden; }
.qv-panel-head { display: flex; justify-content: space-between; font-family: var(--qv-font-mono); font-size: .72rem;
  letter-spacing: .14em; text-transform: uppercase; color: var(--qv-muted); }
.qv-live { color: #4ade80; } .qv-live::before { content: "● "; animation: qvPulse 2s infinite; }
.qv-spark { width: 100%; height: 118px; display: block; margin: 8px 0 4px 0; }
.qv-spark .qv-line { fill: none; stroke: var(--qv-accent); stroke-width: 2.4; filter: drop-shadow(0 0 6px var(--qv-glow));
  stroke-dasharray: 1400; stroke-dashoffset: 1400; animation: qvDraw 3.2s ease-out forwards; }
.qv-spark .qv-line2 { fill: none; stroke: var(--qv-muted); stroke-width: 1.4; stroke-dasharray: 4 4; opacity: .8; }
.qv-spark .qv-area { fill: url(#qvArea); opacity: .9; }
.qv-spark .qv-dot { fill: var(--qv-accent); filter: drop-shadow(0 0 6px var(--qv-accent)); animation: qvPulse 2.2s infinite; }
.qv-spark .qv-gridl { stroke: var(--qv-panel-border); stroke-width: 1; }
.qv-legend { display: flex; gap: 16px; font-size: .74rem; color: var(--qv-muted); font-family: var(--qv-font-mono); }
.qv-legend .a { color: var(--qv-accent); }
.qv-bars { display: grid; gap: 9px; margin: 12px 0 10px 0; }
.qv-bar-row { display: grid; grid-template-columns: 78px 1fr 46px; align-items: center; gap: 10px;
  font-family: var(--qv-font-mono); font-size: .78rem; color: var(--qv-text2); }
.qv-bar-row b { color: var(--qv-text); text-align: right; }
.qv-bar { height: 9px; border-radius: 99px; background: rgba(255,255,255,0.06); overflow: hidden; }
.qv-bar i { display: block; height: 100%; width: var(--w); border-radius: 99px;
  background: linear-gradient(90deg, var(--c1), var(--c2), var(--c1)); background-size: 200% 100%;
  box-shadow: 0 0 12px var(--c1); animation: qvGrow 1.8s cubic-bezier(.2,.8,.2,1) both, qvFlow 5s linear infinite; }
.qv-panel-foot { display: grid; grid-template-columns: repeat(3, 1fr); border-top: 1px solid var(--qv-panel-border);
  padding-top: 10px; margin-top: 4px; }
.qv-panel-foot div { font-family: var(--qv-font-mono); font-size: .68rem; letter-spacing: .12em; text-transform: uppercase;
  color: var(--qv-muted); }
.qv-panel-foot div b { display: block; font-size: 1.05rem; letter-spacing: 0; color: var(--qv-text); margin-top: 3px;
  font-family: var(--qv-font-mono); }
.qv-panel-foot div b.up { color: var(--buy-text, #4ade80); }

/* ticker tape: slowly scrolling top ideas */
.qv-ticker { position: relative; overflow: hidden; border-top: 1px solid var(--qv-panel-border);
  border-bottom: 1px solid var(--qv-panel-border); background: var(--qv-ticker-bg); margin: 6px 0 22px 0;
  -webkit-mask-image: linear-gradient(90deg, transparent, #000 5%, #000 95%, transparent);
          mask-image: linear-gradient(90deg, transparent, #000 5%, #000 95%, transparent); }
.qv-track { display: inline-flex; gap: 44px; white-space: nowrap; padding: 11px 0; animation: qvScroll 70s linear infinite; }
.qv-ticker:hover .qv-track { animation-play-state: paused; }
.qv-tick { font-family: var(--qv-font-mono); font-size: .86rem; color: var(--qv-text2); }
.qv-tick b { color: var(--qv-text); letter-spacing: .04em; margin-right: 8px; }
.qv-tick .sig { font-size: .7rem; padding: 2px 7px; border-radius: 6px; margin-right: 8px; }
.qv-tick .sig.BUY { color: #4ade80; background: rgba(34,197,94,0.12); }
.qv-tick .sig.SELL { color: #f87171; background: rgba(239,68,68,0.12); }
.qv-tick .up { color: #4ade80; } .qv-tick .down { color: #f87171; }

@keyframes qvDrift { 0% { transform: translate3d(0,0,0) scale(1); } 50% { transform: translate3d(-3%,2%,0) scale(1.06); }
  100% { transform: translate3d(3%,-2%,0) scale(1.02); } }
@keyframes qvScroll { from { transform: translateX(0); } to { transform: translateX(-50%); } }
@keyframes qvGrow { from { width: 0; } to { width: var(--w); } }
@keyframes qvFlow { from { background-position: 0% 0; } to { background-position: 200% 0; } }
@keyframes qvDraw { to { stroke-dashoffset: 0; } }
@keyframes qvPulse { 0%,100% { opacity: 1; } 50% { opacity: .35; } }
@keyframes qvSheen { from { background-position: 100% 0; } to { background-position: -200% 0; } }
@keyframes qvEq { 0%,100% { transform: scaleY(.25); } 50% { transform: scaleY(1); } }
@keyframes qvWave { from { transform: translateX(0); } to { transform: translateX(-50%); } }
@media (max-width: 900px) { .qv-hero { grid-template-columns: 1fr; } }
@media (prefers-reduced-motion: reduce) { .stApp *, .stApp::before, .stApp::after { animation: none !important; transition: none !important; }
  .qv-spark .qv-line { stroke-dashoffset: 0; } }
"""

SKIN_CSS = {
    # ---------- Deep Ocean: left hero, white + electric-blue title, flowing light waves, grid panels
    "ocean": """
.qv-title { font-weight: 700; }
.qv-title .t1 { color: #f2f7fd; font-size: .78em; }
.qv-title .t2 { color: #2ec5ff; text-shadow: 0 0 30px rgba(46,197,255,0.35); }
.qv-panel { background: linear-gradient(rgba(120,170,220,0.05) 1px, transparent 1px) 0 0/100% 22px,
  linear-gradient(90deg, rgba(120,170,220,0.05) 1px, transparent 1px) 0 0/22px 100%, rgba(6,14,26,0.82); }
.qv-waves { position: absolute; right: -8%; top: -40px; width: 70%; height: 340px; pointer-events: none; z-index: -1;
  overflow: hidden; opacity: .85; -webkit-mask-image: linear-gradient(90deg, transparent, #000 30%);
  mask-image: linear-gradient(90deg, transparent, #000 30%); }
.qv-waves svg { width: 200%; height: 100%; animation: qvWave 40s linear infinite; }
.qv-waves path { fill: none; stroke-width: 1.4; }
""",
}


def active():
    return DEFAULT


CVD_VARS = "--buy:#2563eb; --sell:#ea580c; --avoid:#ca8a04; --avoid-ink:#0b0b0b;"


def inject(skin, cvd=False):
    css = BASE_CSS.replace("__FONTS__", FONTS[skin]).replace("__VARS__", VARS[skin] + (CVD_VARS if cvd else ""))
    css += BACKDROP[skin] + SKIN_CSS[skin]
    st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


# ------------------------------------------------------------------ hero
def _spark(series, bench, w=320, h=110):
    """SVG paths for a growth line (and a dashed benchmark) scaled into the panel."""
    s = np.log(series.values)
    b = np.log(bench.values)
    lo, hi = min(s.min(), b.min()), max(s.max(), b.max())
    def pts(v):
        x = np.linspace(4, w - 8, len(v))
        y = h - 8 - (v - lo) / (hi - lo + 1e-9) * (h - 22)
        return x, y
    x, y = pts(s)
    xb, yb = pts(b)
    line = "M" + " L".join(f"{a:.1f},{c:.1f}" for a, c in zip(x, y))
    line2 = "M" + " L".join(f"{a:.1f},{c:.1f}" for a, c in zip(xb, yb))
    area = line + f" L{x[-1]:.1f},{h} L{x[0]:.1f},{h} Z"
    return line, line2, area, x[-1], y[-1]


def hero(m, cur, monthly, yearly, stats):
    """Banner with title, signal panel (growth sparkline + animated signal bars) and a ticker tape."""
    skin = active()
    counts = cur["signal"].value_counts()
    n = max(len(cur), 1)
    g = (1 + monthly[["BUY", "Universe (equal-weight)"]]).cumprod()
    line, line2, area, ex, ey = _spark(g["BUY"], g["Universe (equal-weight)"])
    buy_cagr = stats.loc["CAGR", "BUY"]
    edge = buy_cagr - stats.loc["CAGR", "Universe (equal-weight)"]
    beat = int((yearly["BUY"] > yearly["S&P 500"]).sum())

    bars = ""
    colors = {"BUY": ("#34d399", "#a7f3d0"), "SELL": ("#fb7185", "#fecdd3"), "AVOID": ("#f5a524", "#fde68a")}
    if st.session_state.get("ui_cvd"):
        colors = {"BUY": ("#3b82f6", "#93c5fd"), "SELL": ("#f97316", "#fdba74"), "AVOID": ("#eab308", "#fde047")}
    glyph = {"BUY": "▲", "SELL": "▼", "AVOID": "◆"}
    for sig in ("BUY", "SELL", "AVOID"):
        c = int(counts.get(sig, 0))
        wpct = max(3, min(100, 100 * c / max(counts.get("SELL", 1), counts.get("BUY", 1), 1)))
        c1, c2 = colors[sig]
        bars += (f"<div class='qv-bar-row'><span>{glyph[sig]} {sig}</span>"
                 f"<div class='qv-bar'><i style='--w:{wpct:.0f}%;--c1:{c1};--c2:{c2}'></i></div><b>{c}</b></div>")

    # ticker tape: today's top ideas with their past-12-month price move
    from core import engine
    picks = pd.concat([engine.pick(cur, "BUY", 10), engine.pick(cur, "SELL", 10)])
    items = []
    for _, r in picks.iterrows():
        ret = r.get("ret_12m", np.nan)
        cls = "up" if (np.isfinite(ret) and ret >= 0) else "down"
        rtxt = f"{ret:+.1%}" if np.isfinite(ret) else "n/a"
        items.append(f"<span class='qv-tick'><b>{html.escape(str(r['ticker']))}</b>"
                     f"<span class='sig {r['signal']}'>{glyph.get(r['signal'], '')} {r['signal']}</span>"
                     f"<span class='{cls}'>{rtxt}</span> <span style='opacity:.6'>12-mo</span></span>")
    tape = "".join(items) * 2

    deco = ""
    if skin == "ocean":
        waves = ""
        for i, (col, op) in enumerate([("#2ec5ff", .55), ("#7dd3fc", .35), ("#f5a524", .35), ("#2ec5ff", .25),
                                       ("#a5f3fc", .2)]):
            amp, off = 34 + i * 10, 120 + i * 22
            d = f"M0,{off} " + " ".join(
                f"Q{200 + 400 * k},{off - amp if k % 2 == 0 else off + amp} {400 + 400 * k},{off}" for k in range(8))
            waves += f"<path d='{d}' stroke='{col}' stroke-opacity='{op}'/>"
        deco = f"<div class='qv-waves'><svg viewBox='0 0 3200 340' preserveAspectRatio='none'>{waves}</svg></div>"
    eq_html = ""

    t1, t2 = ("Quantitative", "Value Lab")
    html_out = f"""
<div class='qv-hero'>
  {deco}
  <div>
    <div class='qv-eyebrow'><i></i>ACCT 3343 · Quantitative value research</div>
    <div class='qv-title'><span class='t1'>{t1}</span><span class='t2'>{t2}</span></div>
    <div class='qv-sub'>Finds stocks that look <b>overvalued (SELL)</b> or <b>cheap and high-quality (BUY)</b> among
      <b>{m['n_firms']:,}</b> U.S. companies using forensic accounting, distress and value tests, then checks whether
      the same rules would have worked <b>every year since 2015</b>.</div>
    <div class='qv-chips'><span class='qv-chip'>SEC 10-K data to <b>{m['fye_max']:%b %Y}</b></span>
      <span class='qv-chip'>Prices to <b>{m['asof']:%d %b %Y}</b></span>
      <span class='qv-chip'><b>11</b> yr point-in-time backtest</span></div>
    {eq_html}
  </div>
  <div class='qv-panel'>
    <div class='qv-panel-head'><span>QV / Screen signal</span><span class='qv-live'>Live</span></div>
    <svg class='qv-spark' viewBox='0 0 320 110' preserveAspectRatio='none'>
      <defs><linearGradient id='qvArea' x1='0' y1='0' x2='0' y2='1'>
        <stop offset='0%' style='stop-color:var(--qv-accent);stop-opacity:0.35'/>
        <stop offset='100%' style='stop-color:var(--qv-accent);stop-opacity:0'/></linearGradient></defs>
      <line class='qv-gridl' x1='0' x2='320' y1='30' y2='30'/><line class='qv-gridl' x1='0' x2='320' y1='60' y2='60'/>
      <line class='qv-gridl' x1='0' x2='320' y1='90' y2='90'/>
      <path class='qv-area' d='{area}'/><path class='qv-line2' d='{line2}'/><path class='qv-line' d='{line}'/>
      <circle class='qv-dot' cx='{ex:.1f}' cy='{ey:.1f}' r='4'/>
    </svg>
    <div class='qv-legend'><span class='a'>━ BUY portfolio</span><span>┅ all firms, equal-weight</span></div>
    <div class='qv-bars'>{bars}</div>
    <div class='qv-panel-foot'>
      <div>BUY / year<b>{buy_cagr:.1%}</b></div>
      <div>vs all firms<b class='up'>{edge * 100:+.1f} pts</b></div>
      <div>Years beat S&amp;P<b>{beat} / {len(yearly)}</b></div>
    </div>
  </div>
</div>
<div class='qv-ticker' aria-label='Top ideas today'><div class='qv-track'>{tape}</div></div>
"""
    st.markdown(re.sub(r"\n\s*", " ", html_out), unsafe_allow_html=True)
