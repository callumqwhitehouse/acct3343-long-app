"""The app's visual design ("Neon Terminal"): background, fonts, colours, cards, hero banner, chart palette.

Near-black with slow-drifting teal/cyan glows and a faint dot grid, grey + cyan gradient title,
Inter for text and JetBrains Mono for numbers and labels. All animation is slow and stops for viewers
who ask their system to reduce motion.
"""
import html
import re

import numpy as np
import pandas as pd
import streamlit as st

SKINS = {"neon": "Neon Terminal"}
DEFAULT = "neon"

# ------------------------------------------------------------------ chart palettes (merged into core.charts)
CHART = {
    "neon": dict(
        FONT="Inter, system-ui, sans-serif",
        INK="#e6f1f3", INK2="#9fb3b8", MUTED="#6b7f84", GRID="rgba(34,211,238,0.10)", AXIS="rgba(34,211,238,0.28)",
        SURFACE="#07090c", HOVER_BG="#0f1519", LABEL_BG="rgba(7,9,12,0.85)",
        SOFT="#0e7490", SOFT_RED="#9f1239", BLUE="#22d3ee", ORANGE="#f59e0b",
        GOOD="#22c55e", BAD="#ef4444", GOOD_TEXT="#4ade80", BAD_TEXT="#f87171",
        SIGNAL={"BUY": "#22c55e", "SELL": "#ef4444", "AVOID": "#f59e0b", "HOLD": "#334349"},
        SERIES={"BUY": "#22c55e", "SELL": "#ef4444", "S&P 500": "#22d3ee", "Universe (equal-weight)": "#8aa0a6",
                "Long BUY / short SELL": "#a78bfa", "Strategy": "#22c55e"},
        CAT=["#22d3ee", "#f59e0b", "#22c55e", "#a78bfa", "#f472b6", "#84cc16", "#60a5fa", "#ef4444"],
        RAMP=["#083344", "#0e4a5c", "#155e75", "#0e7490", "#0891b2", "#06b6d4", "#22d3ee", "#67e8f9", "#a5f3fc", "#cffafe"],
        DIVERGING=[[0.0, "#ef4444"], [0.25, "#7f1d1d"], [0.5, "#1c262a"], [0.75, "#155e75"], [1.0, "#22d3ee"]],
    ),
}

# ------------------------------------------------------------------ CSS
FONTS = {
    "neon": "https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;800;900&family=JetBrains+Mono:wght@500;700&display=swap",
}

VARS = {
    "neon": """
  --qv-font: 'Inter', system-ui, sans-serif; --qv-font-head: 'Inter', system-ui, sans-serif;
  --qv-font-mono: 'JetBrains Mono', ui-monospace, monospace; --qv-head-track: -0.035em;
  --qv-bg: #07090c; --qv-sidebar: rgba(10,13,17,0.92); --qv-panel: rgba(16,20,24,0.78);
  --qv-panel-border: rgba(34,211,238,0.16); --qv-text: #eef6f7; --qv-text2: #a9bcc1; --qv-muted: #6f8389;
  --qv-accent: #22d3ee; --qv-accent2: #0ea5b7; --qv-accent3: #5eead4; --qv-glow: rgba(34,211,238,0.35);
  --qv-take-bg: rgba(34,211,238,0.07); --qv-ticker-bg: rgba(255,255,255,0.025);
  --qv-card-shadow: 0 0 0 1px rgba(34,211,238,0.06), 0 12px 40px -18px rgba(34,211,238,0.35);
  --qv-tint-1: linear-gradient(150deg, rgba(37,99,235,0.30), rgba(15,23,42,0.55));
  --qv-tint-2: linear-gradient(150deg, rgba(147,51,234,0.30), rgba(24,14,40,0.55));
  --qv-tint-3: linear-gradient(150deg, rgba(217,119,6,0.30), rgba(36,22,6,0.55));
  --qv-tint-4: linear-gradient(150deg, rgba(16,185,129,0.28), rgba(6,30,22,0.55));
  --buy:#16a34a; --sell:#dc2626; --avoid:#d97706; --hold:#475569; --avoid-ink:#fff;
""",
}

# Slow-moving background layer for each skin (rendered on .stApp::before / ::after)
BACKDROP = {
    "neon": """
.stApp::before { background:
   radial-gradient(38% 42% at 82% 12%, rgba(20,184,166,0.20), transparent 70%),
   radial-gradient(30% 34% at 8% 88%, rgba(34,211,238,0.14), transparent 70%),
   radial-gradient(26% 30% at 50% 55%, rgba(37,99,235,0.07), transparent 70%); }
.stApp::after { background-image: radial-gradient(rgba(255,255,255,0.045) 1px, transparent 1px);
   background-size: 26px 26px; opacity: .6; }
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
.qv-hero { position: relative; display: grid; grid-template-columns: 1.2fr 1fr; gap: 28px; align-items: center;
  margin: 0 0 0.6rem 0; padding: 0; }
.qv-eyebrow { font-family: var(--qv-font-mono); font-size: .78rem; letter-spacing: .22em; text-transform: uppercase;
  color: var(--qv-text2); display: flex; align-items: center; gap: 10px; }
.qv-eyebrow i { width: 7px; height: 7px; border-radius: 50%; background: var(--qv-accent);
  box-shadow: 0 0 12px var(--qv-accent); animation: qvPulse 2.4s ease-in-out infinite; }
.qv-title { font-family: var(--qv-font-head); font-weight: 800; line-height: .98; margin: 8px 0 10px 0;
  font-size: clamp(2.1rem, 3.8vw, 3.3rem); letter-spacing: var(--qv-head-track); }
.qv-title span { display: block; }
.qv-sub { color: var(--qv-text2); font-size: 1rem; line-height: 1.5; max-width: 560px; }
.qv-sub b { color: var(--qv-text); }
.qv-chips { display: flex; gap: 10px; margin-top: 18px; flex-wrap: wrap; }
.qv-chip { font-family: var(--qv-font-mono); font-size: .76rem; letter-spacing: .08em; text-transform: uppercase;
  padding: 7px 12px; border-radius: 999px; border: 1px solid var(--qv-panel-border); color: var(--qv-text2);
  background: var(--qv-panel); }
.qv-chip b { color: var(--qv-accent); }

/* signal panel */
.qv-panel { position: relative; border: 1px solid var(--qv-panel-border); border-radius: 18px; padding: 12px 16px 10px;
  background: var(--qv-panel); backdrop-filter: blur(14px); box-shadow: var(--qv-card-shadow); overflow: hidden; }
.qv-panel-head { display: flex; justify-content: space-between; font-family: var(--qv-font-mono); font-size: .72rem;
  letter-spacing: .14em; text-transform: uppercase; color: var(--qv-muted); }
.qv-live { color: #4ade80; } .qv-live::before { content: "● "; animation: qvPulse 2s infinite; }
.qv-spark { width: 100%; height: 84px; display: block; margin: 6px 0 2px 0; }
.qv-spark .qv-line { fill: none; stroke: var(--qv-accent); stroke-width: 2.4; filter: drop-shadow(0 0 6px var(--qv-glow));
  stroke-dasharray: 1400; stroke-dashoffset: 1400; animation: qvDraw 3.2s ease-out forwards; }
.qv-spark .qv-line2 { fill: none; stroke: var(--qv-muted); stroke-width: 1.4; stroke-dasharray: 4 4; opacity: .8; }
.qv-spark .qv-area { fill: url(#qvArea); opacity: .9; }
.qv-spark .qv-dot { fill: var(--qv-accent); filter: drop-shadow(0 0 6px var(--qv-accent)); animation: qvPulse 2.2s infinite; }
.qv-spark .qv-gridl { stroke: var(--qv-panel-border); stroke-width: 1; }
.qv-legend { display: flex; gap: 16px; font-size: .74rem; color: var(--qv-muted); font-family: var(--qv-font-mono); }
.qv-legend .a { color: var(--qv-accent); }
.qv-bars { display: grid; gap: 7px; margin: 8px 0 8px 0; }
.qv-bar-row { display: grid; grid-template-columns: 78px 1fr 46px; align-items: center; gap: 10px;
  font-family: var(--qv-font-mono); font-size: .78rem; color: var(--qv-text2); }
.qv-bar-row b { color: var(--qv-text); text-align: right; }
.qv-bar { height: 9px; border-radius: 99px; background: rgba(255,255,255,0.06); overflow: hidden; }
.qv-bar i { display: block; height: 100%; width: var(--w); border-radius: 99px;
  background: linear-gradient(90deg, var(--c1), var(--c2), var(--c1)); background-size: 200% 100%;
  box-shadow: 0 0 12px var(--c1); animation: qvGrow 1.8s cubic-bezier(.2,.8,.2,1) both, qvFlow 5s linear infinite; }
.qv-panel-foot { display: grid; grid-template-columns: repeat(4, 1fr); border-top: 1px solid var(--qv-panel-border);
  padding-top: 10px; margin-top: 4px; }
.qv-panel-foot div { font-family: var(--qv-font-mono); font-size: .68rem; letter-spacing: .12em; text-transform: uppercase;
  color: var(--qv-muted); }
.qv-panel-foot div b { display: block; font-size: 1.05rem; letter-spacing: 0; color: var(--qv-text); margin-top: 3px;
  font-family: var(--qv-font-mono); }
.qv-panel-foot div b.up { color: var(--buy-text, #4ade80); }

/* ticker tape: slowly scrolling top ideas */
.qv-ticker { position: relative; overflow: hidden; border-top: 1px solid var(--qv-panel-border);
  border-bottom: 1px solid var(--qv-panel-border); background: var(--qv-ticker-bg); margin: 2px 0 14px 0;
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
    # Neon Terminal: grey + cyan gradient title with a soft glow
    "neon": """
.qv-title .t1 { color: #b9c0c4; }
.qv-title .t2 { background: linear-gradient(90deg, #22d3ee, #14b8a6 55%, #0e7490); -webkit-background-clip: text;
  background-clip: text; color: transparent; filter: drop-shadow(0 0 22px rgba(34,211,238,0.35)); }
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
    uni_cagr = stats.loc["CAGR", "Universe (equal-weight)"]
    sell_cagr = stats.loc["CAGR", "SELL"] if "SELL" in stats.columns else float("nan")
    beat = int((yearly["BUY"] > yearly["S&P 500"]).sum())

    bars = ""
    colors = {"BUY": ("#22c55e", "#86efac"), "SELL": ("#ef4444", "#fca5a5"), "AVOID": ("#f59e0b", "#fde68a")}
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

    t1, t2 = ("Quantitative", "Value Lab")
    html_out = f"""
<div class='qv-hero'>
  {deco}
  <div>
    <div class='qv-eyebrow'><i></i>ACCT 3343 · Data to {m['asof']:%d %b %Y}</div>
    <div class='qv-title'><span class='t1'>{t1}</span><span class='t2'>{t2}</span></div>
    <div class='qv-sub'>Screens <b>{len(cur):,}</b> U.S. stocks for <b>BUY</b> (cheap, high quality) and
      <b>SELL</b> (overvalued, red flags) ideas, and backtests the rules every year since 2015.</div>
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
    <div class='qv-legend'><span class='a'>━ BUY portfolio</span><span>┅ all firms</span></div>
    <div class='qv-bars'>{bars}</div>
    <div class='qv-panel-foot'>
      <div>BUY / yr<b>{buy_cagr:.1%}</b></div>
      <div>SELL / yr<b>{sell_cagr:.1%}</b></div>
      <div>Market / yr<b>{uni_cagr:.1%}</b></div>
      <div>Beat S&amp;P<b>{beat}/{len(yearly)} yrs</b></div>
    </div>
  </div>
</div>
<div class='qv-ticker' aria-label='Top ideas today'><div class='qv-track'>{tape}</div></div>
"""
    st.markdown(re.sub(r"\n\s*", " ", html_out), unsafe_allow_html=True)
