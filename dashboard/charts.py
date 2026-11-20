"""Reusable chart builders (Plotly) on the shared visual system."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go

import theme as T

FORECAST_START = "2026-11"


def aggregate_band(bt: pd.DataFrame, f_month: pd.DataFrame) -> pd.DataFrame:
    """P10/P90 for an *aggregate* forecast, coherent with the filter level.

    Row-level quantiles do not add up (sum of P90s is too wide). Instead we take the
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
            out["band_method"] = "aggregate backtest"
            return out
    out["band_method"] = "sum of row quantiles"
    return out


def timeline(hist_m: pd.DataFrame, fc_m: pd.DataFrame, value: str = "units",
             title: str = "", show_demand: bool = True, height: int = 380) -> go.Figure:
    """History -> forecast on one continuous timeline, forecast clearly marked."""
    fig = go.Figure()
    if value == "units":
        hy, fy, unit = "Units_Sold", "P50", "units"
    else:
        hy, fy, unit = "Revenue_USD", "Revenue", "USD"
    if {"P10", "P90"} <= set(fc_m.columns) and value == "units":
        fig.add_trace(go.Scatter(x=list(fc_m["Date"]) + list(fc_m["Date"][::-1]),
                                 y=list(fc_m["P90"]) + list(fc_m["P10"][::-1]),
                                 fill="toself", fillcolor=T.BAND, line=dict(width=0),
                                 hoverinfo="skip", name="P10–P90 range"))
    fig.add_trace(go.Scatter(x=hist_m["Date"], y=hist_m[hy], name="History (shipped)",
                             line=dict(color=T.HISTORY, width=2),
                             hovertemplate="%{y:,.0f} " + unit + "<extra>History</extra>"))
    if show_demand and value == "units" and "Demand" in hist_m:
        diff = (hist_m["Demand"] - hist_m["Units_Sold"]).abs().sum()
        if diff > 0:
            fig.add_trace(go.Scatter(x=hist_m["Date"], y=hist_m["Demand"],
                                     name="Unconstrained demand", line=dict(color=T.SERIES[1], width=1.5,
                                                                            dash="dot"),
                                     hovertemplate="%{y:,.0f}<extra>Demand</extra>"))
    # connect last history point to the forecast so the line is continuous
    if len(hist_m) and len(fc_m):
        bridge = pd.concat([hist_m[["Date", hy]].tail(1).rename(columns={hy: fy}), fc_m[["Date", fy]]])
    else:
        bridge = fc_m
    fig.add_trace(go.Scatter(x=bridge["Date"], y=bridge[fy], name="Forecast (P50)",
                             line=dict(color=T.FORECAST, width=2.5),
                             hovertemplate="%{y:,.0f} " + unit + "<extra>Forecast</extra>"))
    if len(fc_m):
        fig.add_vrect(x0=FORECAST_START, x1=fc_m["Date"].max(), fillcolor="#f0efec", opacity=0.45,
                      line_width=0, layer="below")
        fig.add_annotation(x=FORECAST_START, y=1.02, yref="paper", text="Forecast →",
                           showarrow=False, xanchor="left", font=dict(color=T.INK2, size=12))
    fig.update_layout(title=title, height=height, yaxis_title=unit,
                      xaxis=dict(type="date"))
    return fig


def monthly(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    m = df.groupby("Date")[cols].sum().reset_index()
    m["Date"] = pd.to_datetime(m["Date"])
    return m.sort_values("Date")


def stacked_share(df: pd.DataFrame, by: str, value: str, title: str, height: int = 300) -> go.Figure:
    """100% horizontal bar: history vs forecast mix (one bar each)."""
    fig = go.Figure()
    order = [c for c in T.FAMILIES + T.REGIONS + T.CHANNELS if c in set(df[by])]
    tot = df.groupby("period")[value].sum()
    for cat in order:
        d = df[df[by] == cat].groupby("period")[value].sum().reindex(tot.index).fillna(0)
        fig.add_trace(go.Bar(y=d.index, x=d / tot * 100, name=cat, orientation="h",
                             marker=dict(color=T.COLOR.get(cat), line=dict(color=T.SURFACE, width=2)),
                             hovertemplate=f"{cat}: " + "%{x:.1f}%<extra></extra>"))
    fig.update_layout(barmode="stack", title=title, height=height, xaxis=dict(ticksuffix="%",
                      range=[0, 100]), yaxis=dict(autorange="reversed"), hovermode="closest",
                      legend=dict(y=-0.3))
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
