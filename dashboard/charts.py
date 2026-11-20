"""Reusable chart builders (Plotly) on the shared visual system."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go

import theme as T

FORECAST_START = "2026-11"
LOST = "rgba(214,69,65,0.28)"


def aggregate_band(bt: pd.DataFrame, f_month: pd.DataFrame) -> pd.DataFrame:
    """P10/P90 for an *aggregate* forecast, coherent with the filter level.

    Row-level quantiles do not add up (a sum of P90s is far too wide). Instead take the
    backtest rows for the same filter, aggregate truth and forecast per origin x month,
    and use the 10th/90th percentile of truth/forecast at that aggregate level.
    """
    out = f_month.copy()
    if len(bt):
        a = bt.groupby(["origin", "Date"])[["truth", "pred"]].sum()
        a = a[a["pred"] > 0]
        if len(a) >= 12:
            r = a["truth"] / a["pred"]
            out["P10"] = out["P50"] * r.quantile(0.1)
            out["P90"] = out["P50"] * r.quantile(0.9)
            out["band_method"] = "aggregate backtest errors"
            return out
    out["band_method"] = "sum of row quantiles"
    return out


def monthly(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    m = df.groupby("Date")[cols].sum().reset_index()
    m["Date"] = pd.to_datetime(m["Date"])
    return m.sort_values("Date")


def _range_buttons() -> dict:
    return dict(buttons=[dict(count=3, label="3Y", step="year", stepmode="backward"),
                         dict(count=5, label="5Y", step="year", stepmode="backward"),
                         dict(step="all", label="All")],
                x=0, y=1.02, yanchor="bottom", bgcolor="#e6eae8", activecolor="#cfdcf0",
                font=dict(size=11, color=T.INK2), bordercolor="#e6eae8")


def add_projection_zone(fig: go.Figure, dates: pd.Series, top: float, row=None, col=None) -> None:
    """Hatched band behind the forecast months (drafting convention for a projection).
    Drawn as bars so it can carry a fill pattern; it sits below the lines."""
    kw = dict(row=row, col=col) if row else {}
    fig.add_trace(go.Bar(x=dates, y=[top] * len(dates), marker=dict(
        color="rgba(0,0,0,0)", line=dict(width=0),
        pattern=dict(shape="/", fgcolor=T.HATCH, size=7, solidity=0.12)),
        width=31 * 24 * 3600 * 1000, hoverinfo="skip", showlegend=False, name="forecast window"), **kw)
    fig.add_annotation(x=dates.min(), y=top, text="Forecast", showarrow=False, xanchor="left", yanchor="top",
                       xshift=-8, yshift=-2, font=dict(color=T.FORECAST, size=11.5), **kw)
    fig.update_layout(barmode="overlay")


def timeline(hist_m: pd.DataFrame, fc_m: pd.DataFrame, value: str = "units", title: str = "",
             height: int = 400, show_lost: bool = True) -> go.Figure:
    """History -> forecast on one continuous timeline, forecast window shaded.

    History is unconstrained demand; where stockouts held shipments below demand, the gap
    between shipped and demand is shaded (lost or back-ordered units).
    """
    fig = go.Figure()
    units = value == "units"
    hy = "Demand" if units else "Revenue_USD"
    fy = "P50" if units else "Revenue"
    fmt = ",.0f"
    unit = "units" if units else "USD"
    if units and show_lost and "Units_Sold" in hist_m and (hist_m["Demand"] - hist_m["Units_Sold"]).abs().sum() > 0:
        fig.add_trace(go.Scatter(x=hist_m["Date"], y=hist_m["Units_Sold"], mode="lines", line=dict(width=0),
                                 hoverinfo="skip", showlegend=False))
        fig.add_trace(go.Scatter(x=hist_m["Date"], y=hist_m["Demand"], fill="tonexty", fillcolor=LOST, mode="lines",
                                 line=dict(width=0), name="Stockout shortfall",
                                 customdata=hist_m["Demand"] - hist_m["Units_Sold"],
                                 hovertemplate="%{customdata:,.0f} short<extra>Stockouts</extra>"))
    if len(fc_m) and units and {"P10", "P90"} <= set(fc_m.columns):
        fig.add_trace(go.Scatter(x=fc_m["Date"], y=fc_m["P90"], mode="lines", line=dict(width=0), showlegend=False,
                                 hovertemplate="%{y:,.0f}<extra>P90</extra>"))
        fig.add_trace(go.Scatter(x=fc_m["Date"], y=fc_m["P10"], fill="tonexty", fillcolor=T.BAND, mode="lines",
                                 line=dict(width=0), name="P10–P90",
                                 hovertemplate="%{y:,.0f}<extra>P10</extra>"))
    fig.add_trace(go.Scatter(x=hist_m["Date"], y=hist_m[hy], name="History" + (" (demand)" if units else ""), mode="lines",
                             line=dict(color=T.HISTORY, width=1.8),
                             hovertemplate="%{y:" + fmt + "}<extra>History</extra>"))
    if len(fc_m):
        bridge = pd.concat([hist_m[["Date", hy]].tail(1).rename(columns={hy: fy}), fc_m[["Date", fy]]]) \
            if len(hist_m) else fc_m
        fig.add_trace(go.Scatter(x=bridge["Date"], y=bridge[fy], name="Forecast (P50)", mode="lines",
                                 line=dict(color=T.FORECAST, width=2.4),
                                 hovertemplate="%{y:" + fmt + "}<extra>Forecast</extra>"))
        add_projection_zone(fig, fc_m["Date"], max(hist_m[hy].max() if len(hist_m) else 0,
                                                   fc_m["P90"].max() if "P90" in fc_m and units else 0,
                                                   fc_m[fy].max()) * 1.08)
    zone = [t for t in fig.data if t.name == "forecast window"]
    fig.data = tuple(zone + [t for t in fig.data if t.name != "forecast window"])
    fig.update_layout(title=title, height=height, yaxis=dict(title=None, rangemode="tozero", ticksuffix=" " if units else ""),
                      xaxis=dict(type="date", rangeselector=_range_buttons()),
                      margin=dict(t=64 if title else 48, l=14, r=16, b=30))
    return fig


def mix_bars(hist: pd.DataFrame, fc: pd.DataFrame, by: str, title: str) -> go.Figure:
    """Share of the forecast window by category, labelled with the change in average
    monthly demand vs the last 12 months. Colour = the category's fixed slot."""
    a = hist.groupby(by)["Demand"].sum() / 12
    b = fc.groupby(by)["P50"].sum() / 19
    d = pd.DataFrame({"now": a, "fc": b}).fillna(0).sort_values("fc")
    d["share"] = d["fc"] / d["fc"].sum()
    d["chg"] = d["fc"] / d["now"].replace(0, np.nan) - 1
    lab = [f"{s_:.1%}   <span style='color:{T.MUTED}'>{'new' if pd.isna(c) else f'{c:+.1%}'}</span>"
           for s_, c in zip(d["share"], d["chg"])]
    fig = go.Figure(go.Bar(
        x=d["share"], y=d.index, orientation="h", text=lab, textposition="outside", cliponaxis=False,
        marker=dict(color=[T.COLOR.get(c, T.FORECAST) for c in d.index], line=dict(width=0)),
        customdata=np.c_[d["now"], d["fc"], d["chg"].fillna(0)],
        hovertemplate="<b>%{y}</b><br>share of forecast %{x:.1%}<br>%{customdata[0]:,.0f} → "
                      "%{customdata[1]:,.0f} units/month (%{customdata[2]:+.1%})<extra></extra>"))
    fig.update_layout(title=title, height=64 + 30 * len(d), hovermode="closest", bargap=0.35,
                      xaxis=dict(visible=False, range=[0, d["share"].max() * 1.75]),
                      yaxis=dict(showgrid=False, ticksuffix="  ", tickfont=dict(color=T.INK2, size=12)),
                      margin=dict(t=44, l=12, r=12, b=8))
    return fig


def fmt(x: float, unit: str = "") -> str:
    if pd.isna(x):
        return "–"
    a = abs(x)
    s = f"{x / 1e9:.2f}B" if a >= 1e9 else f"{x / 1e6:.2f}M" if a >= 1e6 else \
        f"{x / 1e3:.1f}k" if a >= 1e3 else f"{x:,.0f}"
    return (unit + s) if unit == "$" else s + (f" {unit}" if unit else "")


def wape(y, f) -> float:
    y, f = np.asarray(y, float), np.asarray(f, float)
    return float(np.abs(y - f).sum() / max(y.sum(), 1e-9))


def bias(y, f) -> float:
    y, f = np.asarray(y, float), np.asarray(f, float)
    return float((f - y).sum() / max(y.sum(), 1e-9))
