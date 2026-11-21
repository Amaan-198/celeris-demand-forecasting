"""Reusable chart builders (Plotly) on the shared visual system."""

from __future__ import annotations

import re

import numpy as np
import pandas as pd
import plotly.graph_objects as go

import theme as T

LOST = "rgba(214,69,65,0.28)"


def monthly(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    m = df.groupby("Date")[cols].sum().reset_index()
    m["Date"] = pd.to_datetime(m["Date"])
    return m.sort_values("Date")


def _range_buttons() -> dict:
    return dict(
        buttons=[
            dict(count=3, label="3Y", step="year", stepmode="backward"),
            dict(count=5, label="5Y", step="year", stepmode="backward"),
            dict(step="all", label="All"),
        ],
        x=0,
        y=1.02,
        yanchor="bottom",
        bgcolor=T.GRID,
        activecolor="#cfdcf0",
        font=dict(size=11, color=T.INK2),
        bordercolor="#e6eae8",
    )


def add_projection_zone(
    fig: go.Figure,
    dates: pd.Series,
    top: float,
    row=None,
    col=None,
    bottom: float = 0.0,
    label: str = "Forecast",
    label_inside: bool = True,
) -> None:
    """Hatched band behind the forecast months (drafting convention for a projection).
    Drawn as bars so it can carry a fill pattern; it sits below the lines. ``bottom`` lets the
    band cover negative values (growth rates)."""
    kw = dict(row=row, col=col) if row else {}
    dates = pd.to_datetime(pd.Series(dates))
    fig.add_trace(
        go.Bar(
            x=dates,
            y=[top - bottom] * len(dates),
            base=bottom,
            marker=dict(
                color="rgba(0,0,0,0)",
                line=dict(width=0),
                pattern=dict(shape="/", fgcolor=T.HATCH, size=7, solidity=0.12),
            ),
            width=31 * 24 * 3600 * 1000,
            hoverinfo="skip",
            showlegend=False,
            name="forecast window",
        ),
        **kw,
    )
    if label:  # narrow zones: label sits just left of the band
        fig.add_annotation(
            x=dates.min(),
            y=top,
            text=label,
            showarrow=False,
            yanchor="top",
            yshift=-2,
            xanchor="left" if label_inside else "right",
            xshift=-8 if label_inside else -18,
            font=dict(color=T.FORECAST, size=11.5),
            **kw,
        )
    fig.update_layout(barmode="overlay")


def zone_to_back(fig: go.Figure) -> None:
    """Move the projection band behind every other trace."""
    zone = [t for t in fig.data if t.name == "forecast window"]
    fig.data = tuple(zone + [t for t in fig.data if t.name != "forecast window"])


def add_backtest_paths(
    fig: go.Figure, bt: pd.DataFrame, col: str = "pred", max_h: int = 12, anchor: pd.Series | None = None
) -> None:
    """Overlay what the method forecast from each backtest origin on the history timeline.
    Origins are a year apart, so the first ``max_h`` = 12 months of each tile without overlap.
    ``anchor`` (history by month) starts each path at the actual value in its origin month, so a
    path reads as "forecast made here" rather than as a gap in the line."""
    bt = bt[bt["h"] <= max_h]
    if bt.empty:
        return
    a = bt.groupby(["origin", "Date"])[col].sum().reset_index()
    for i, (o, d) in enumerate(a.groupby("origin")):
        x, y = pd.to_datetime(d["Date"]).tolist(), d[col].tolist()
        t0 = pd.Timestamp(o)
        if anchor is not None and t0 in anchor.index:
            x, y = [t0, *x], [float(anchor[t0]), *y]
        fig.add_trace(
            go.Scatter(
                x=x,
                y=y,
                mode="lines",
                legendgroup="bt",
                name="Backtest forecasts",
                showlegend=i == 0,
                line=dict(color=T.FORECAST, width=1.3, dash="dot"),
                hovertemplate="%{y:,.0f}<extra>forecast made " + str(o) + "</extra>",
            )
        )


def ranked_bars(
    v: pd.Series,
    title: str = "",
    color=T.STEEL,
    text=None,
    hover: str = "%{y}: %{x:,}",
    xfmt: str = "",
    signed: bool = False,
    height: int | None = None,
    sort: bool = True,
) -> go.Figure:
    """Horizontal bars, largest at the top, labelled at the bar end. One colour: the axis
    labels already name the categories. ``signed`` draws bars both sides of a zero rule.
    With ``sort=False`` the given order is kept (first item at the bottom)."""
    v = v.sort_values() if sort else v
    text = [f"{x:,}" for x in v.values] if text is None else list(text)
    fig = go.Figure(
        go.Bar(
            x=v.values,
            y=[str(i) for i in v.index],
            orientation="h",
            text=text,
            textposition="outside",
            cliponaxis=False,
            marker=dict(color=color, line=dict(width=0)),
            textfont=dict(color=T.INK2, size=11.5),
            hovertemplate=hover + "<extra></extra>",
        )
    )
    if signed:
        lim = max(abs(v.min()), abs(v.max()), 1e-9) * 1.3
        lo, hi = (-lim, lim * 0.15) if v.max() <= 0 else (-lim * 0.15, lim) if v.min() >= 0 else (-lim, lim)
        xa = dict(
            range=[lo, hi],
            tickformat=xfmt,
            showspikes=False,
            zeroline=True,
            zerolinecolor=T.INK2,
            zerolinewidth=1,
            showgrid=True,
            gridcolor=T.GRID,
        )
    else:
        xa = dict(visible=False, range=[0, max(v.max(), 1e-9) * 1.03])
    # bar-end labels hang into the right margin, sized to the longest label (a range-based gap is
    # too small when the chart is narrow, e.g. at 150 % zoom, and the labels get cut off)
    label_px = 14 + 7 * max((len(re.sub(r"<[^>]+>", "", str(x))) for x in text), default=0)
    fig.update_layout(
        title=title,
        height=height or (56 + 28 * len(v)) + (24 if title else 0),
        hovermode="closest",
        bargap=0.32,
        xaxis=xa,
        yaxis=dict(ticksuffix="  ", showgrid=False),
        margin=dict(t=44 if title else 8, l=12, r=12 if signed else max(12, label_px), b=24 if signed else 8),
    )
    return fig


def log_axis(title: str = "") -> dict:
    """Log axis with ticks at powers of ten only (no '2 5' minor labels)."""
    return dict(type="log", dtick=1, title=title, showspikes=False, showgrid=True, gridcolor=T.GRID)


def timeline(
    hist_m: pd.DataFrame,
    fc_m: pd.DataFrame,
    value: str = "units",
    title: str = "",
    height: int = 400,
    show_lost: bool = True,
) -> go.Figure:
    """History -> forecast on one continuous timeline, forecast window shaded.

    History is unconstrained demand; where stockouts held shipments below demand, the gap
    between shipped and demand is shaded (lost or back-ordered units).
    """
    fig = go.Figure()
    units = value == "units"
    hy = "Demand" if units else "Revenue_USD"
    fy = "P50" if units else "Revenue"
    fmt = ",.0f"
    if units and show_lost and "Units_Sold" in hist_m and (hist_m["Demand"] - hist_m["Units_Sold"]).abs().sum() > 0:
        fig.add_trace(
            go.Scatter(
                x=hist_m["Date"],
                y=hist_m["Units_Sold"],
                mode="lines",
                line=dict(width=0),
                hoverinfo="skip",
                showlegend=False,
            )
        )
        fig.add_trace(
            go.Scatter(
                x=hist_m["Date"],
                y=hist_m["Demand"],
                fill="tonexty",
                fillcolor=LOST,
                mode="lines",
                line=dict(width=0),
                name="Stockout shortfall",
                customdata=hist_m["Demand"] - hist_m["Units_Sold"],
                hovertemplate="%{customdata:,.0f} short<extra>Stockouts</extra>",
            )
        )
    if len(fc_m) and units and {"P10", "P90"} <= set(fc_m.columns):
        fig.add_trace(
            go.Scatter(
                x=fc_m["Date"],
                y=fc_m["P90"],
                mode="lines",
                line=dict(width=0),
                showlegend=False,
                hovertemplate="%{y:,.0f}<extra>P90</extra>",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=fc_m["Date"],
                y=fc_m["P10"],
                fill="tonexty",
                fillcolor=T.BAND,
                mode="lines",
                line=dict(width=0),
                name="P10–P90",
                hovertemplate="%{y:,.0f}<extra>P10</extra>",
            )
        )
    fig.add_trace(
        go.Scatter(
            x=hist_m["Date"],
            y=hist_m[hy],
            name="History" + (" (demand)" if units else ""),
            mode="lines",
            line=dict(color=T.HISTORY, width=1.8),
            hovertemplate="%{y:" + fmt + "}<extra>History</extra>",
        )
    )
    if len(fc_m):
        bridge = (
            pd.concat([hist_m[["Date", hy]].tail(1).rename(columns={hy: fy}), fc_m[["Date", fy]]])
            if len(hist_m)
            else fc_m
        )
        fig.add_trace(
            go.Scatter(
                x=bridge["Date"],
                y=bridge[fy],
                name="Forecast (P50)",
                mode="lines",
                line=dict(color=T.FORECAST, width=2.4),
                hovertemplate="%{y:" + fmt + "}<extra>Forecast</extra>",
            )
        )
        add_projection_zone(
            fig,
            fc_m["Date"],
            max(
                hist_m[hy].max() if len(hist_m) else 0,
                fc_m["P90"].max() if "P90" in fc_m and units else 0,
                fc_m[fy].max(),
            )
            * 1.08,
        )
    zone_to_back(fig)
    fig.update_layout(
        title=title,
        height=height,
        yaxis=dict(title=None, rangemode="tozero", ticksuffix=" " if units else ""),
        xaxis=dict(type="date", rangeselector=_range_buttons()),
        margin=dict(t=64 if title else 48, l=14, r=16, b=30),
    )
    return fig


def mix_bars(hist: pd.DataFrame, fc: pd.DataFrame, by: str, title: str) -> go.Figure:
    """Share of the forecast window by category, labelled with the change in average
    monthly demand versus the history given (e.g. the last 12 months)."""
    a = hist.groupby(by)["Demand"].sum() / max(hist["Date"].nunique(), 1)
    b = fc.groupby(by)["P50"].sum() / max(fc["Date"].nunique(), 1)
    d = pd.DataFrame({"now": a, "fc": b}).fillna(0)
    d["share"] = d["fc"] / d["fc"].sum()
    d["chg"] = d["fc"] / d["now"].replace(0, np.nan) - 1
    d = d.sort_values("share")
    lab = [
        f"{s_:.1%}  <span style='color:{T.MUTED}'>{'new' if pd.isna(c) else f'{c:+.1%}'}</span>"
        for s_, c in zip(d["share"], d["chg"])
    ]
    fig = ranked_bars(d["share"], title, color=T.FORECAST, text=lab)
    fig.update_traces(
        customdata=np.c_[d["now"], d["fc"], d["chg"].fillna(0)],
        hovertemplate="<b>%{y}</b><br>share of forecast %{x:.1%}<br>%{customdata[0]:,.0f} → "
        "%{customdata[1]:,.0f} units/month (%{customdata[2]:+.1%})<extra></extra>",
    )
    return fig


def fmt(x: float, unit: str = "") -> str:
    if pd.isna(x):
        return "–"
    a = abs(x)
    s = (
        f"{x / 1e9:.2f}B"
        if a >= 1e9
        else f"{x / 1e6:.2f}M"
        if a >= 1e6
        else f"{x / 1e3:.1f}k"
        if a >= 1e3
        else f"{x:,.0f}"
    )
    return (unit + s) if unit == "$" else s + (f" {unit}" if unit else "")
