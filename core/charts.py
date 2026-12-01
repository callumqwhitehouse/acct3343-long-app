"""Plotly chart builders with one consistent, accessible visual system.

Colour roles
  signals (status meaning, always shown with a label): BUY green, SELL red,
  AVOID orange, HOLD grey.
  series (identity): S&P 500 blue, long/short violet, universe grey.
  ordered buckets (deciles): one blue ramp, faint -> prominent.
  returns heatmap: diverging red <-> grey <-> blue.

Every colour comes from a LIGHT or DARK palette.  The app calls use_theme()
at the start of each run with the viewer's active Streamlit theme; the choice
is stored per thread, so concurrent viewers with different themes never mix.
"""
import threading

import numpy as np
import pandas as pd
import plotly.graph_objects as go

FONT = 'system-ui, -apple-system, "Segoe UI", Roboto, sans-serif'
# Shapes and dash patterns are a second channel, so meaning never depends on colour alone.
SYMBOL = {"BUY": "triangle-up", "SELL": "triangle-down", "AVOID": "diamond", "HOLD": "circle"}
SHAPE_GLYPH = {"BUY": "▲", "SELL": "▼", "AVOID": "◆", "HOLD": "●"}
DASH = {"SELL": "dash", "Universe (equal-weight)": "dot", "Long BUY / short SELL": "dashdot"}

_STATUS = {"BUY": "#0ca30c", "SELL": "#d03b3b", "AVOID": "#ec835a"}

LIGHT = dict(
    INK="#0b0b0b", INK2="#52514e", MUTED="#898781", GRID="#e1e0d9", AXIS="#c3c2b7", SURFACE="#fcfcfb",
    HOVER_BG="#ffffff", LABEL_BG="rgba(252,252,251,0.85)",
    SOFT="#86b6ef", SOFT_RED="#e88a8a", BLUE="#2a78d6", ORANGE="#eb6834",
    GOOD_TEXT="#006300", BAD_TEXT="#b02c2c", GOOD="#0ca30c", BAD="#d03b3b",
    SIGNAL_ICON={"BUY": "🟢", "SELL": "🔴", "AVOID": "🟠", "HOLD": "⚪"},
    SIGNAL={**_STATUS, "HOLD": "#c3c2b7"},
    SERIES={"BUY": "#0ca30c", "SELL": "#d03b3b", "S&P 500": "#2a78d6", "Universe (equal-weight)": "#898781",
            "Long BUY / short SELL": "#6250d6", "Strategy": "#0ca30c"},
    CAT=["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"],
    RAMP=["#86b6ef", "#6da7ec", "#5598e7", "#3987e5", "#2a78d6", "#256abf", "#1c5cab", "#184f95", "#104281", "#0d366b"],
    DIVERGING=[[0.0, "#b02c2c"], [0.25, "#e88a8a"], [0.5, "#f0efec"], [0.75, "#86b6ef"], [1.0, "#1c5cab"]],
)
DARK = dict(
    INK="#f0efec", INK2="#c3c2b7", MUTED="#898781", GRID="#2c2c2a", AXIS="#45453f", SURFACE="#121211",
    HOVER_BG="#262624", LABEL_BG="rgba(18,18,17,0.85)",
    SOFT="#256abf", SOFT_RED="#b04a4a", BLUE="#3987e5", ORANGE="#d95926",
    GOOD_TEXT="#0ca30c", BAD_TEXT="#e66767", GOOD="#0ca30c", BAD="#d03b3b",
    SIGNAL_ICON={"BUY": "🟢", "SELL": "🔴", "AVOID": "🟠", "HOLD": "⚪"},
    SIGNAL={**_STATUS, "HOLD": "#5c5b56"},
    SERIES={"BUY": "#0ca30c", "SELL": "#e66767", "S&P 500": "#3987e5", "Universe (equal-weight)": "#898781",
            "Long BUY / short SELL": "#9085e9", "Strategy": "#0ca30c"},
    CAT=["#3987e5", "#d95926", "#199e70", "#c98500", "#d55181", "#0ca30c", "#9085e9", "#e66767"],
    RAMP=["#184f95", "#1c5cab", "#256abf", "#2a78d6", "#3987e5", "#5598e7", "#6da7ec", "#86b6ef", "#9ec5f4", "#b7d3f6"],
    DIVERGING=[[0.0, "#e66767"], [0.25, "#8a3b3b"], [0.5, "#383835"], [0.75, "#2a5f9e"], [1.0, "#5598e7"]],
)

# Colorblind-friendly overrides: blue / orange / yellow instead of green / red / orange.
CVD = {
    "light": dict(
        GOOD_TEXT="#1c5cab", BAD_TEXT="#b4521f", GOOD="#2a78d6", BAD="#eb6834",
        SIGNAL_ICON={"BUY": "🔵", "SELL": "🟠", "AVOID": "🟡", "HOLD": "⚪"},
        SIGNAL={"BUY": "#2a78d6", "SELL": "#eb6834", "AVOID": "#eda100", "HOLD": "#c3c2b7"},
        SERIES={"BUY": "#2a78d6", "SELL": "#eb6834", "S&P 500": "#52514e", "Universe (equal-weight)": "#898781",
                "Long BUY / short SELL": "#1baf7a", "Strategy": "#2a78d6"},
    ),
    "dark": dict(
        GOOD_TEXT="#5598e7", BAD_TEXT="#eb8a5f", GOOD="#3987e5", BAD="#d95926",
        SIGNAL_ICON={"BUY": "🔵", "SELL": "🟠", "AVOID": "🟡", "HOLD": "⚪"},
        SIGNAL={"BUY": "#3987e5", "SELL": "#d95926", "AVOID": "#c98500", "HOLD": "#5c5b56"},
        SERIES={"BUY": "#3987e5", "SELL": "#d95926", "S&P 500": "#c3c2b7", "Universe (equal-weight)": "#898781",
                "Long BUY / short SELL": "#199e70", "Strategy": "#3987e5"},
    ),
}

_local = threading.local()


def use_theme(kind, cvd=False, large=False, skin=None):
    """Select this viewer's palette: light/dark, optional visual skin, colorblind-friendly, larger text."""
    pal = dict(DARK if kind == "dark" else LIGHT)
    if skin:
        from core import skins
        pal.update(skins.CHART[skin])
    if cvd:
        pal.update(CVD["dark" if kind == "dark" else "light"])
    pal["SCALE"] = 1.18 if large else 1.0
    pal["KIND"] = kind
    _local.palette = pal


def is_dark():
    return getattr(_local, "palette", LIGHT).get("KIND") == "dark"


class _Palette:
    def __getattr__(self, name):
        pal = getattr(_local, "palette", LIGHT)
        return pal.get(name, 1.0 if name == "SCALE" else None)


C = _Palette()


def __getattr__(name):
    # lets other modules keep using charts.INK, charts.SIGNAL, ... for the active theme
    pal = getattr(_local, "palette", LIGHT)
    if name in pal:
        return pal[name]
    raise AttributeError(name)


def base(fig, height=380, title=None, subtitle=None, legend=True, yfmt=None, xfmt=None):
    k = C.SCALE or 1.0
    t = None
    if title:
        t = dict(text=f"<b>{title}</b>" + (f"<br><span style='font-size:{12 * k:.0f}px;color:{C.INK2}'>{subtitle}</span>"
                                           if subtitle else ""),
                 x=0, xanchor="left", xref="paper", yref="container", y=1, yanchor="top", pad=dict(t=14),
                 font=dict(size=15 * k, color=C.INK))
    fig.update_layout(
        title=t, height=int(height * (1 + (k - 1) * 0.6)), font=dict(family=C.FONT or FONT, size=12.5 * k, color=C.INK2),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=8, r=16, t=int((64 if title else 16) * k), b=8),
        hoverlabel=dict(bgcolor=C.HOVER_BG, bordercolor=C.AXIS, font=dict(family=C.FONT or FONT, color=C.INK, size=13 * k)),
        legend=dict(orientation="h", yanchor="bottom", y=1.0, x=0, xanchor="left", bgcolor="rgba(0,0,0,0)",
                    font=dict(size=12 * k, color=C.INK2), title=None) if legend else None,
        showlegend=legend,
    )
    fig.update_xaxes(showgrid=False, linecolor=C.AXIS, tickcolor=C.AXIS, ticks="outside", ticklen=4,
                     tickfont=dict(color=C.INK2), zeroline=False, title_font=dict(color=C.INK2, size=12))
    fig.update_yaxes(gridcolor=C.GRID, gridwidth=1, linecolor=C.AXIS, zeroline=False, tickfont=dict(color=C.INK2),
                     title_font=dict(color=C.INK2, size=12))
    if yfmt:
        fig.update_yaxes(tickformat=yfmt)
    if xfmt:
        fig.update_xaxes(tickformat=xfmt)
    if title and legend:
        fig.update_layout(margin=dict(t=int(92 * k)), legend=dict(y=1.02))
    return fig


def bound_time_axis(fig, start, end, pad_months=20):
    """Keep scroll-zoom and drag inside the data's dates (plus room for end-of-line labels)."""
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    fig.update_xaxes(minallowed=start - pd.DateOffset(months=1), maxallowed=end + pd.DateOffset(months=pad_months))
    return fig

def money(x):
    if pd.isna(x):
        return "n/a"
    a = abs(x)
    if a >= 1e12: return f"${x / 1e12:.2f}T"
    if a >= 1e9: return f"${x / 1e9:.2f}B"
    if a >= 1e6: return f"${x / 1e6:.0f}M"
    return f"${x:,.0f}"


# ------------------------------------------------------------------ overview
def value_quality_map(df, cheap_cut, expensive_cut, highlight=None):
    fig = go.Figure()
    x0, x1 = 100 * (1 - cheap_cut), 100 * expensive_cut
    fig.add_vrect(x0=x0, x1=100, fillcolor=C.GOOD, opacity=0.06, line_width=0)
    for sig in ["HOLD", "AVOID", "SELL", "BUY"]:
        d = df[df["signal"] == sig]
        if d.empty:
            continue
        size = np.clip(np.sqrt(d["mcap"] / 1e9) * 2.2 + 5, 6, 26) if sig != "HOLD" else 6
        fig.add_trace(go.Scattergl(
            x=100 * d["cheap_pct"], y=100 * d["quality_pct"], mode="markers",
            name=f"{SHAPE_GLYPH[sig]} {sig} ({len(d)})",
            marker=dict(color=C.SIGNAL[sig], size=size, opacity=0.35 if sig == "HOLD" else 0.85, symbol=SYMBOL[sig],
                        line=dict(color=C.SURFACE, width=1)),
            customdata=np.stack([d["ticker"], d["name"].fillna(""), d["sector"].fillna(""),
                                 d["mcap"].map(money), d["ebit_tev"], d["f_score"], d["red_flags"]], axis=1),
            hovertemplate="<b>%{customdata[0]}</b> · %{customdata[1]}<br>%{customdata[2]} · %{customdata[3]}"
                          "<br>Cheaper than %{x:.0f}% · quality pct %{y:.0f}"
                          "<br>EBIT/TEV %{customdata[4]:.1%} · F_SCORE %{customdata[5]:.0f}"
                          " · red flags %{customdata[6]}<extra></extra>",
        ))
    if highlight is not None and len(highlight):
        h = highlight
        fig.add_trace(go.Scatter(x=100 * h["cheap_pct"], y=100 * h["quality_pct"], mode="markers+text",
                                 text=h["ticker"], textposition="top center", showlegend=False,
                                 textfont=dict(color=C.INK, size=11),
                                 marker=dict(size=10, color="rgba(0,0,0,0)", line=dict(color=C.INK, width=1.5)),
                                 hoverinfo="skip"))
    fig.add_annotation(x=(x0 + 100) / 2, y=-1, text="BUY zone", showarrow=False, yanchor="bottom",
                       font=dict(color=C.GOOD_TEXT, size=11.5))
    fig.add_annotation(x=1, y=-1, text="← expensive (loss-makers at far left)", showarrow=False,
                       font=dict(color=C.INK2, size=11.5), xanchor="left", yanchor="bottom")
    base(fig, height=520, title="Where every company sits: cheapness vs quality",
         subtitle="Each dot is a firm (size = market cap). Right = cheaper than more of the universe; up = higher quality.")
    fig.update_xaxes(title="Cheapness percentile (100 = cheapest)", range=[-2, 102])
    fig.update_yaxes(title="Quality percentile (franchise power + F_SCORE)", range=[-2, 106])
    # keep scroll-zoom and drag inside the 0-100 percentile box
    fig.update_xaxes(minallowed=-4, maxallowed=104)
    fig.update_yaxes(minallowed=-4, maxallowed=108)
    return fig


def funnel_chart(steps):
    labels = [s_[0] for s_ in steps][::-1]
    vals = [s_[1] for s_ in steps][::-1]
    n0 = steps[0][1] or 1
    colors = [C.RAMP[min(9, 2 + i)] for i in range(len(steps))][::-1]
    fig = go.Figure(go.Bar(y=labels, x=vals, orientation="h", marker=dict(color=colors, line=dict(color=C.SURFACE, width=2)),
                           text=[f"<b>{v:,}</b>  ({v / n0:.0%})" for v in vals], textposition="outside",
                           textfont=dict(color=C.INK, size=12), cliponaxis=False,
                           hovertemplate="%{y}: %{x:,} firms<extra></extra>"))
    base(fig, height=340, title="The screen as a funnel",
         subtitle="Firms left after each step of the course process (today's data)", legend=False)
    fig.update_yaxes(gridcolor="rgba(0,0,0,0)", tickfont=dict(color=C.INK, size=12.5))
    fig.update_xaxes(showgrid=True, gridcolor=C.GRID, range=[0, n0 * 1.25], title="Firms remaining")
    fig.update_layout(bargap=0.3)
    return fig


def sector_signals(df):
    order = df.groupby("sector").size().sort_values().index.tolist()
    fig = go.Figure()
    for sig in ["BUY", "SELL", "AVOID"]:
        c = df[df["signal"] == sig].groupby("sector").size().reindex(order).fillna(0)
        fig.add_trace(go.Bar(y=order, x=c.values, orientation="h", name=f"{C.SIGNAL_ICON[sig]} {sig}",
                             marker=dict(color=C.SIGNAL[sig], line=dict(color=C.SURFACE, width=2)),
                             hovertemplate="%{y}: %{x} " + sig + "<extra></extra>"))
    base(fig, height=420, title="Signals by sector", subtitle="Number of candidates in each sector")
    fig.update_layout(barmode="stack", bargap=0.35)
    fig.update_yaxes(gridcolor="rgba(0,0,0,0)", tickfont=dict(color=C.INK))
    fig.update_xaxes(showgrid=True, gridcolor=C.GRID, title="Firms")
    return fig


def histogram_with_marker(values, marker=None, title="", xfmt=None, xlabel="", ref=None, ref_label=None):
    v = pd.Series(values).dropna()
    lo, hi = v.quantile(0.01), v.quantile(0.99)
    v = v.clip(lo, hi)
    fig = go.Figure(go.Histogram(x=v, nbinsx=40, marker=dict(color=C.SOFT, line=dict(color=C.SURFACE, width=1)),
                                 hovertemplate="%{x}: %{y} firms<extra></extra>", name="All firms"))
    if ref is not None:
        fig.add_vline(x=ref, line=dict(color=C.MUTED, width=1.5))
        fig.add_annotation(x=ref, y=1, yref="paper", text=ref_label or "", showarrow=False, yanchor="bottom",
                           font=dict(color=C.INK2, size=11))
    if marker is not None and np.isfinite(marker):
        m = float(np.clip(marker, lo, hi))
        fig.add_vline(x=m, line=dict(color=C.INK, width=2))
        fig.add_annotation(x=m, y=0.92, yref="paper", text="<b>this firm</b>", showarrow=False, xanchor="left",
                           xshift=4, font=dict(color=C.INK, size=11.5))
    base(fig, height=260, title=title, legend=False, xfmt=xfmt)
    fig.update_xaxes(title=xlabel)
    fig.update_yaxes(title="Firms")
    return fig


# ------------------------------------------------------------------ backtest
def growth_chart(monthly, cols, start_value=10000, log=True, title="Growth of $10,000",
                 subtitle=None):
    w = start_value * (1 + monthly[cols]).cumprod()
    first = w.index[0] - pd.offsets.MonthEnd(1)
    w.loc[first] = start_value
    w = w.sort_index()
    fig = go.Figure()
    for c in cols:
        fig.add_trace(go.Scatter(x=w.index, y=w[c], name=c, mode="lines",
                                 line=dict(color=C.SERIES.get(c, C.CAT[0]), dash=DASH.get(c, "solid"),
                                           width=2.5 if c != "Universe (equal-weight)" else 2),
                                 hovertemplate=c + ": $%{y:,.0f}<extra></extra>"))

    # end-of-line value labels, nudged apart so they never overlap
    ends = sorted(((w[c].iloc[-1], c) for c in cols), reverse=True)
    span = np.log10(w[cols].max().max() / w[cols].min().min()) if log else (w[cols].max().max() - w[cols].min().min())
    last_pos = None
    for val, c in ends:
        pos = np.log10(val) if log else val
        if last_pos is not None and last_pos - pos < span * 0.045:
            pos = last_pos - span * 0.045
        last_pos = pos
        fig.add_annotation(x=w.index[-1], y=pos, text=f"<b>${val:,.0f}</b>", showarrow=False, xanchor="left",
                           xshift=6, font=dict(color=C.SERIES.get(c, C.INK) if c != "Universe (equal-weight)" else C.INK2,
                                               size=11.5))
    for y in sorted({d.year for d in w.index}):
        d = pd.Timestamp(f"{y}-07-01")
        if w.index[0] < d < w.index[-1]:
            fig.add_vline(x=d, line=dict(color=C.GRID, width=1))
    base(fig, height=460, title=title,
         subtitle=subtitle or "Portfolios re-formed every 1 July (thin vertical lines) · log scale · dividends included",
         yfmt="$,.0f")
    fig.update_layout(hovermode="x unified", margin=dict(r=80))
    if log:
        fig.update_yaxes(type="log")
    bound_time_axis(fig, w.index[0], w.index[-1])
    return fig


def drawdown_chart(dd):
    fig = go.Figure()
    for c in dd.columns:
        fig.add_trace(go.Scatter(x=dd.index, y=dd[c], name=c, mode="lines",
                                 line=dict(color=C.SERIES.get(c, C.CAT[0]), width=2, dash=DASH.get(c, "solid")),
                                 hovertemplate=c + ": %{y:.1%}<extra></extra>"))
    base(fig, height=320, title="Drawdowns: how far below its previous peak",
         subtitle="The worst point is the maximum drawdown (absolute risk)", yfmt=".0%")
    fig.update_layout(hovermode="x unified")
    bound_time_axis(fig, dd.index[0], dd.index[-1], pad_months=2)
    return fig


def yearly_bars(yearly, cols):
    fig = go.Figure()
    x = [f"Jul {L[:4]}" + ("*" if m < 12 else "") for L, m in zip(yearly["formation"], yearly["months"])]
    for c in cols:
        fig.add_trace(go.Bar(x=x, y=yearly[c], name=c, marker=dict(color=C.SERIES.get(c, C.CAT[0]),
                                                                    line=dict(color=C.SURFACE, width=2)),
                             hovertemplate=c + ": %{y:.1%}<extra></extra>"))
    base(fig, height=380, title="Return in each holding year",
         subtitle="12 months from each 1 July formation date (* = year still in progress)", yfmt=".0%")
    fig.update_layout(barmode="group", bargap=0.25, bargroupgap=0.05, hovermode="x unified")
    fig.add_hline(y=0, line=dict(color=C.AXIS, width=1))
    return fig


def monthly_heatmap(r, title):
    df = pd.DataFrame({"r": r})
    df["Year"] = df.index.year
    df["Month"] = df.index.strftime("%b")
    months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    p = df.pivot(index="Year", columns="Month", values="r").reindex(columns=months)
    lim = float(np.nanpercentile(np.abs(p.values), 95)) if np.isfinite(p.values).any() else 0.1
    fig = go.Figure(go.Heatmap(z=p.values, x=months, y=p.index.astype(str), colorscale=C.DIVERGING,
                               zmin=-lim, zmax=lim, xgap=2, ygap=2,
                               text=[[("" if not np.isfinite(v) else f"{v:+.1%}") for v in row] for row in p.values],
                               texttemplate="%{text}", textfont=dict(size=10.5, color=C.INK),
                               colorbar=dict(tickformat=".0%", thickness=10, outlinewidth=0),
                               hovertemplate="%{x} %{y}: %{z:.2%}<extra></extra>"))
    base(fig, height=40 + 34 * len(p), title=title, subtitle="Monthly total return; blue = gain, red = loss",
         legend=False)
    fig.update_yaxes(autorange="reversed", gridcolor="rgba(0,0,0,0)")
    return fig


def bucket_chart(cagr, title, subtitle, xlabel):
    n = len(cagr)
    ramp = C.RAMP if n == 10 else [C.RAMP[i] for i in np.linspace(0, 9, n).round().astype(int)]
    fig = go.Figure(go.Bar(x=[str(i) for i in cagr.index], y=cagr.values,
                           marker=dict(color=ramp, line=dict(color=C.SURFACE, width=2)),
                           text=[f"{v:.1%}" for v in cagr.values], textposition="outside",
                           textfont=dict(color=C.INK, size=11),
                           hovertemplate="Bucket %{x}: %{y:.1%} a year<extra></extra>"))
    base(fig, height=340, title=title, subtitle=subtitle, legend=False, yfmt=".0%")
    fig.update_layout(bargap=0.45)
    fig.update_xaxes(title=xlabel)
    fig.add_hline(y=0, line=dict(color=C.AXIS, width=1))
    return fig


def horse_race(df):
    """Dumbbell: value (top decile) vs glamour (bottom decile) CAGR for each price ratio."""
    d = df.sort_values("Value (top decile)")
    fig = go.Figure()
    for _, r in d.iterrows():
        fig.add_trace(go.Scatter(x=[r["Glamour (bottom decile)"], r["Value (top decile)"]], y=[r["Ratio"]] * 2,
                                 mode="lines", line=dict(color=C.AXIS, width=2), showlegend=False, hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=d["Glamour (bottom decile)"], y=d["Ratio"], mode="markers", name="Glamour (most expensive 10%)",
                             marker=dict(color=C.ORANGE, size=12, line=dict(color=C.SURFACE, width=2)),
                             hovertemplate="%{y}<br>Glamour: %{x:.1%} a year<extra></extra>"))
    fig.add_trace(go.Scatter(x=d["Value (top decile)"], y=d["Ratio"], mode="markers+text", name="Value (cheapest 10%)",
                             text=[f"{v:.1%}" for v in d["Value (top decile)"]],
                             textposition=["middle right" if v >= g else "middle left"
                                           for v, g in zip(d["Value (top decile)"], d["Glamour (bottom decile)"])],
                             textfont=dict(color=C.INK, size=11),
                             marker=dict(color=C.BLUE, size=12, line=dict(color=C.SURFACE, width=2)),
                             hovertemplate="%{y}<br>Value: %{x:.1%} a year<extra></extra>"))
    base(fig, height=90 + 46 * len(d), title="The price-ratio horse race",
         subtitle="Annual return of the cheapest vs most expensive 10% on each ratio, equal-weighted",
         xfmt=".0%")
    fig.update_yaxes(gridcolor="rgba(0,0,0,0)", tickfont=dict(color=C.INK))
    fig.update_xaxes(showgrid=True, gridcolor=C.GRID, title="Compound annual return")
    return fig


# ------------------------------------------------------------------ company
def percentile_profile(items):
    """items: list of (label, percentile 0-1, display value, group)."""
    items = [i for i in items if i[1] is not None and np.isfinite(i[1])][::-1]
    labels = [i[0] for i in items]
    vals = [100 * i[1] for i in items]
    colors = [C.GOOD if v >= 70 else C.BAD if v <= 30 else C.SOFT for v in vals]
    fig = go.Figure()
    fig.add_trace(go.Bar(y=labels, x=vals, orientation="h", marker=dict(color=colors, line=dict(color=C.SURFACE, width=2)),
                         customdata=[i[2] for i in items],
                         text=[i[2] for i in items], textposition="outside", textfont=dict(color=C.INK2, size=11),
                         hovertemplate="%{y}<br>Better than %{x:.0f}% of firms · value %{customdata}<extra></extra>"))
    fig.add_vline(x=50, line=dict(color=C.MUTED, width=1))
    base(fig, height=60 + 30 * len(items), title="Scorecard vs every screened firm",
         subtitle="Bar = percentile (100 = best for an investor). Strong ≥ 70, weak ≤ 30; label = actual value",
         legend=False)
    fig.update_xaxes(range=[0, 118], showgrid=True, gridcolor=C.GRID, title="Percentile (100 = best)",
                     tickvals=[0, 25, 50, 75, 100], minallowed=0, maxallowed=118)
    fig.update_yaxes(gridcolor="rgba(0,0,0,0)", tickfont=dict(color=C.INK))
    fig.update_layout(bargap=0.3)
    return fig


def contribution_chart(parts, total_label, thresholds=None, title="", subtitle=""):
    """Waterfall of components adding up to a score (Altman Z, Beneish M)."""
    names = [p[0] for p in parts] + [total_label]
    vals = [p[1] for p in parts]
    fig = go.Figure(go.Waterfall(
        x=names, y=vals + [None], measure=["relative"] * len(parts) + ["total"],
        increasing=dict(marker=dict(color=C.SOFT)), decreasing=dict(marker=dict(color=C.SOFT_RED)),
        totals=dict(marker=dict(color=C.BLUE)), connector=dict(line=dict(color=C.AXIS, width=1)),
        text=[f"{v:+.2f}" for v in vals] + [f"{sum(vals):.2f}"], textposition="outside",
        textfont=dict(color=C.INK, size=11), hovertemplate="%{x}: %{y:.2f}<extra></extra>"))
    for val, lab, col in (thresholds or []):
        fig.add_hline(y=val, line=dict(color=col, width=1.5))
        fig.add_annotation(x=0, xref="paper", y=val, text=f"<b>{lab}</b>", showarrow=False, xanchor="left",
                           yanchor="bottom", bgcolor=C.LABEL_BG, font=dict(color=col, size=11))
    base(fig, height=360, title=title, subtitle=subtitle, legend=False)
    return fig


def index_bars(comp, title, subtitle, neutral=1.0):
    """Beneish-style index bars around a neutral value of 1.0."""
    names = list(comp.keys())
    vals = [comp[k][0] for k in names]
    warn = [comp[k][1] for k in names]
    colors = [C.BAD if w else C.SOFT for w in warn]
    fig = go.Figure(go.Bar(x=names, y=vals, marker=dict(color=colors, line=dict(color=C.SURFACE, width=2)),
                           text=[("n/a" if not np.isfinite(v) else f"{v:.2f}") for v in vals], textposition="outside",
                           textfont=dict(color=C.INK, size=11),
                           hovertemplate="%{x}: %{y:.2f}<extra></extra>"))
    fig.add_hline(y=neutral, line=dict(color=C.MUTED, width=1.5))
    base(fig, height=320, title=title, subtitle=subtitle, legend=False)
    return fig


def trend_lines(h, cols, title, subtitle, fmt="$", height=320):
    fig = go.Figure()
    for i, (c, lab) in enumerate(cols):
        if c not in h or h[c].isna().all():
            continue
        fig.add_trace(go.Scatter(x=h["fye"], y=h[c], name=lab, mode="lines+markers",
                                 line=dict(color=C.CAT[i], width=2), marker=dict(size=7, line=dict(color=C.SURFACE, width=1.5)),
                                 hovertemplate=lab + ": %{y:" + (",.3s" if fmt == "$" else ".1%") + "}<extra></extra>"))
    base(fig, height=height, title=title, subtitle=subtitle, yfmt="$.3s" if fmt == "$" else ".0%")
    fig.update_layout(hovermode="x unified")
    fig.add_hline(y=0, line=dict(color=C.AXIS, width=1))
    bound_time_axis(fig, h["fye"].min(), h["fye"].max(), pad_months=6)
    return fig


def stock_vs_market(px, bench, signals=None, title="Growth of $100: stock vs S&P 500"):
    s = px.set_index("date")["adj_close"].dropna()
    b = bench.set_index("date")["sp500_tr"].reindex(s.index).ffill()
    s = 100 * s / s.iloc[0]
    b = 100 * b / b.dropna().iloc[0]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=b.index, y=b, name="S&P 500", line=dict(color=C.SERIES["S&P 500"], width=2),
                             hovertemplate="S&P 500: $%{y:.0f}<extra></extra>"))
    fig.add_trace(go.Scatter(x=s.index, y=s, name="This stock", line=dict(color=C.INK, width=2.5),
                             hovertemplate="Stock: $%{y:.0f}<extra></extra>"))
    if signals is not None and len(signals):
        for sig in ["BUY", "SELL", "AVOID", "HOLD"]:
            d = signals[signals["signal"] == sig]
            if d.empty:
                continue
            y = s.reindex(d["date"], method="ffill")
            fig.add_trace(go.Scatter(x=d["date"], y=y.values, mode="markers", name=f"{SHAPE_GLYPH[sig]} screen said {sig}",
                                     marker=dict(color=C.SIGNAL[sig], size=13, symbol=SYMBOL[sig],
                                                 line=dict(color=C.SURFACE, width=2)),
                                     hovertemplate="1 Jul %{x|%Y}: screen said " + sig + "<extra></extra>"))
    base(fig, height=380, title=title,
         subtitle="Total return incl. dividends · markers (▲ BUY ▼ SELL ◆ AVOID ● HOLD) = what the screen said each 1 July",
         yfmt="$,.0f")
    fig.update_layout(hovermode="x unified")
    bound_time_axis(fig, s.index[0], s.index[-1], pad_months=2)
    return fig


def dupont_bars(rows):
    """rows: list of (label, firm value, sector median, fmt)."""
    fig = go.Figure()
    labels = [r[0] for r in rows]
    fig.add_trace(go.Bar(x=labels, y=[r[1] for r in rows], name="This firm", marker=dict(color=C.INK, line=dict(color=C.SURFACE, width=2)),
                         text=[r[3].format(r[1]) if np.isfinite(r[1]) else "n/a" for r in rows], textposition="outside",
                         textfont=dict(color=C.INK, size=11)))
    fig.add_trace(go.Bar(x=labels, y=[r[2] for r in rows], name="Sector median", marker=dict(color=C.SOFT, line=dict(color=C.SURFACE, width=2)),
                         text=[r[3].format(r[2]) if np.isfinite(r[2]) else "n/a" for r in rows], textposition="outside",
                         textfont=dict(color=C.INK2, size=11)))
    base(fig, height=320, title="DuPont: what drives return on equity",
         subtitle="ROE = net margin × asset turnover × equity multiplier")
    fig.update_layout(barmode="group", bargap=0.35)
    return fig
