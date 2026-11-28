"""Reusable chart builders (Plotly) on the shared visual system."""

from __future__ import annotations

import re

import numpy as np
import pandas as pd
import plotly.graph_objects as go

import theme as T

LOST = T.rgba(T.RED, 0.30)


def end_label(fig: go.Figure, x, y, text: str, color: str, row=None, col=None, xshift: int = 6, **kw) -> None:
    """Direct label at the end of a line (G2): the series name and/or its last value, in its colour. Pass
    ``xanchor="right"`` with a negative ``xshift`` to label the start of a line."""
    rc = dict(row=row, col=col) if row else {}
    kw = {"xanchor": "left", "align": "left", **kw}
    fig.add_annotation(
        x=x,
        y=y,
        text=text,
        showarrow=False,
        xshift=xshift,
        font=dict(size=11.5, color=color, family=T.FONT),
        **kw,
        **rc,
    )


def callout(
    fig: go.Figure, x, y, text: str, ax: float = 30, ay: float = -36, color: str = T.INK2, row=None, col=None, **kw
) -> None:
    """One callout on the moment that matters (G3): short text joined to the point by a thin leader line.
    ``ax`` / ``ay`` place the text in pixels from the point."""
    rc = dict(row=row, col=col) if row else {}
    fig.add_annotation(
        x=x,
        y=y,
        text=text,
        showarrow=True,
        arrowhead=0,
        arrowwidth=0.8,
        arrowcolor=T.INK2,
        ax=ax,
        ay=ay,
        standoff=3,
        align="left",
        xanchor="left" if ax >= 0 else "right",
        font=dict(size=11.5, color=color, family=T.FONT),
        bgcolor=T.rgba(T.PAPER, 0.85),
        **kw,
        **rc,
    )


def tint_period(fig: go.Figure, start: str, end: str, row=None, col=None) -> None:
    """Peach background tint over a highlighted period (palette role 9), whole months."""
    rc = dict(row=row, col=col) if row else {}
    a, b = pd.Period(start, "M"), pd.Period(end, "M")
    fig.add_vrect(
        x0=a.start_time - pd.Timedelta(days=15),
        x1=b.start_time + pd.Timedelta(days=15),
        fillcolor=T.PEACH,
        opacity=0.45,
        line_width=0,
        layer="below",
        **rc,
    )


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
        bgcolor=T.SURFACE,
        activecolor=T.BAND_SOLID,
        font=dict(size=11, color=T.INK2),
        bordercolor=T.RULE,
        borderwidth=1,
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
                hovertemplate="%{y:,.0f}<extra>forecast made " + pd.Period(o, "M").strftime("%b %Y") + "</extra>",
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
    between shipped and demand is shaded (lost or backordered units).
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


MONTH_LETTERS = ["J", "F", "M", "A", "M", "J", "J", "A", "S", "O", "N", "D"]
CAL_RANGE = (0.3, 1.1)  # calendar index shown from 0.3x (darkest) to 1.1x (lightest)
CAL_GREY = [[i / 7, c] for i, c in enumerate(reversed(T.SEQ_GREY))]  # history
CAL_BLUE = [[i / 7, c] for i, c in enumerate(reversed([T.PAPER, *T.SEQ[1:]]))]  # forecast


def calendar_heatmap(cal: pd.DataFrame, groups: list[str], by: str = "Region", cols: int = 3) -> go.Figure:
    """Year x month grid of demand against a normal month (``analysis.discoveries.calendar_index``),
    one panel per group. Darker = lower than usual. History is grey, forecast months blue, on
    the same scale (``CAL_RANGE``; higher values show as the lightest step)."""
    from plotly.subplots import make_subplots

    rows = int(np.ceil(len(groups) / cols))
    years = list(range(int(cal["year"].min()), int(cal["year"].max()) + 1))
    fig = make_subplots(
        rows=rows,
        cols=cols,
        subplot_titles=groups,
        horizontal_spacing=0.035,
        vertical_spacing=0.16 if rows > 1 else 0.1,
    )
    lo, hi = CAL_RANGE
    for i, g in enumerate(groups):
        r, c = i // cols + 1, i % cols + 1
        d = cal[cal[by] == g]
        for part, scale in [(False, CAL_GREY), (True, CAL_BLUE)]:
            z = d[d["forecast"] == part].pivot(index="year", columns="month", values="index")
            z = z.reindex(index=years, columns=range(1, 13))
            note = pd.DataFrame("", index=years, columns=range(1, 13))  # calendar event behind each cell, if any
            if "event" in d:
                ev = d[d["forecast"] == part].pivot(index="year", columns="month", values="event")
                note = ev.reindex(index=years, columns=range(1, 13)).astype(object).fillna("")
            when = [[pd.Timestamp(y, m, 1).strftime("%b %Y") for m in range(1, 13)] for y in years]
            fig.add_trace(
                go.Heatmap(
                    z=z.values,
                    x=list(range(1, 13)),
                    y=years,
                    zmin=lo,
                    zmax=hi,
                    colorscale=scale,
                    showscale=False,  # the scale is drawn as swatches under the chart (calendar_legend)
                    xgap=1.5,
                    ygap=1.5,
                    customdata=np.dstack([np.array(when), note.values]),
                    hovertemplate="<b>%{customdata[0]}</b>"
                    + (" (forecast)" if part else "")
                    + "<br>%{z:.2f}× a normal month<br>%{customdata[1]}<extra></extra>",  # panel title names g
                    hoverongaps=False,
                ),
                r,
                c,
            )
        fig.update_xaxes(
            tickvals=list(range(1, 13)),
            ticktext=MONTH_LETTERS,
            showspikes=False,
            ticks="",
            tickfont=dict(size=10),
            row=r,
            col=c,
        )
        fig.update_yaxes(
            autorange="reversed",
            tickvals=years,
            showticklabels=c == 1,
            ticks="",
            showgrid=False,
            tickfont=dict(size=10),
            row=r,
            col=c,
        )
    for a in fig.layout.annotations:  # panel titles: left-aligned, ink
        a.update(x=a.x - 0.5 / cols + 0.01, xanchor="left", font=dict(size=12.5, color=T.INK, family=T.FONT))
    fig.update_layout(
        height=60 + rows * (24 + 18 * len(years)), hovermode="closest", margin=dict(t=46, l=10, r=10, b=10)
    )
    return fig


def calendar_legend(forecast: bool = True) -> str:
    """HTML scale for ``calendar_heatmap``: the steps in grey (history) and, with ``forecast``, in blue."""
    from plotly.colors import sample_colorscale

    vals = [0.4, 0.55, 0.7, 0.85, 1.0]
    pos = [(v - CAL_RANGE[0]) / (CAL_RANGE[1] - CAL_RANGE[0]) for v in vals]
    sw = lambda c: f"<span style='display:inline-block;width:14px;height:11px;background:{c};margin:0 1px'></span>"  # noqa: E731
    grey, blue = ("".join(map(sw, sample_colorscale(sc, pos))) for sc in (CAL_GREY, CAL_BLUE))
    return (
        f"History {grey} &nbsp; "
        + (f"forecast {blue} &nbsp; " if forecast else "")
        + "from 0.4× a normal month (darkest) to 1× or more (lightest). Hover a cell for the month and its value"
        + (" and the calendar event." if forecast else ".")
    )


def stockout_gap(s: pd.DataFrame, events: pd.DataFrame, height: int = 340) -> go.Figure:
    """Requested against shipped units, summed over recorded stockout months (red requested, grey shipped,
    the gap shaded), with the supply-constraint periods from the events calendar as grey bands. The caller's
    headline names the two lines in their colours (G1), so there is no legend."""
    m = s.groupby("Date")[["Requested_Units", "Shipped_Units"]].sum().reset_index()
    m["dt"] = pd.to_datetime(m["Date"])
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=m["dt"],
            y=m["Shipped_Units"],
            name="Shipped",
            mode="lines",
            line=dict(color=T.HISTORY, width=1.6),
            hovertemplate="%{y:,.0f} shipped<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=m["dt"],
            y=m["Requested_Units"],
            name="Requested",
            mode="lines",
            fill="tonexty",
            fillcolor=LOST,
            line=dict(color=T.RED, width=1.6),
            hovertemplate="%{y:,.0f} requested<extra></extra>",
        )
    )
    for e in events.query("Event_Type == 'Supply Constraint'").itertuples():
        a, b = pd.Period(e.Start_Month, "M"), pd.Period(e.End_Month, "M")
        fig.add_vrect(x0=a.start_time, x1=b.end_time, fillcolor=T.GRID, opacity=0.8, line_width=0, layer="below")
        fig.add_annotation(  # top left of the band
            x=a.start_time,
            y=1,
            yref="paper",
            showarrow=False,
            xanchor="right",
            yanchor="top",
            xshift=-6,
            text=f"{e.Scope_Value}<br>supply allocation<br>{a.strftime('%b %Y')} – {b.strftime('%b %Y')}",
            align="right",
            font=dict(size=11, color=T.INK2),
        )
    fig.update_layout(height=height, showlegend=False, yaxis=dict(rangemode="tozero"), xaxis=dict(type="date"))
    return fig


MOVER_MIN = 0.05  # smallest change in monthly demand that mix_change highlights


def mix_change(hist: pd.DataFrame, fc: pd.DataFrame, dims: list[tuple[str, str, dict]]) -> go.Figure:
    """Forecast mix and how it moves: one small panel per dimension (family, region, ...). Bars are the
    average monthly forecast units of each category (forecast blue), the grey tick its average
    month in ``hist`` (e.g. the last 12 months), the label the change between them."""
    from plotly.subplots import make_subplots

    fig = make_subplots(rows=1, cols=len(dims), subplot_titles=[t for _, t, _ in dims], horizontal_spacing=0.09)
    n_h, n_f = max(hist["Date"].nunique(), 1), max(fc["Date"].nunique(), 1)
    for c, (by, _, short) in enumerate(dims, 1):
        b = fc.groupby(by)["P50"].sum() / n_f
        a = (hist.groupby(by)["Demand"].sum() / n_h).reindex(b.index)
        d = pd.DataFrame({"fc": b, "now": a}).sort_values("fc")
        d["chg"] = d["fc"] / d["now"].where(d["now"] > 0) - 1
        d["share"] = d["fc"] / d["fc"].sum()
        names = [short.get(k, k) for k in d.index]
        text = ["new" if pd.isna(x) else "0%" if abs(x) < 0.005 else f"{x:+.0%}" for x in d["chg"]]
        # the panel's biggest change, only when it is a real move (G4): +3% against +2% is noise
        mover = d["chg"].abs().idxmax() if d["chg"].notna().any() else None
        if mover is not None and abs(d.at[mover, "chg"]) < MOVER_MIN:
            mover = None
        fig.add_trace(
            go.Bar(
                x=d["fc"],
                y=names,
                orientation="h",
                marker=dict(
                    color=[T.FORECAST_FILL if k == mover else T.HISTORY_LIGHT for k in d.index], line=dict(width=0)
                ),
                text=text,
                textposition="outside",
                cliponaxis=False,
                textfont=dict(size=11, color=T.INK2),
                showlegend=False,
                customdata=np.c_[d.index, d["share"], d["now"].fillna(0), d["chg"].fillna(0)],
                hovertemplate="<b>%{customdata[0]}</b><br>%{customdata[1]:.1%} of forecast units<br>"
                "%{customdata[2]:,.0f} → %{x:,.0f} units a month (%{customdata[3]:+.1%})<extra></extra>",
            ),
            1,
            c,
        )
        fig.add_trace(
            go.Scatter(
                x=d["now"],
                y=names,
                mode="markers",
                marker=dict(symbol="line-ns", size=16, line=dict(width=2, color=T.INK2)),
                showlegend=False,
                hoverinfo="skip",
            ),
            1,
            c,
        )
        top = max(d["fc"].max(), d["now"].max())  # each panel on its own scale: compare within a panel
        fig.update_xaxes(range=[0, top * 1.35], row=1, col=c)
    fig.update_xaxes(visible=False)
    fig.update_yaxes(ticksuffix=" ", showgrid=False, tickfont=dict(size=11.5))
    for ann in fig.layout.annotations:  # panel titles left-aligned, ink
        ann.update(xanchor="left", x=ann.x - 0.5 / len(dims) + 0.02, font=dict(size=12.5, color=T.INK, family=T.FONT))
    n = max(fc[by].nunique() for by, _, _ in dims)
    fig.update_layout(height=80 + 26 * n, hovermode="closest", bargap=0.35, margin=dict(t=40, l=10, r=10, b=8))
    return fig


INDICATOR_SHORT = {
    "ISM_Manufacturing_PMI": "PMI",
    "Auto_Production_YoY_Pct": "auto production",
    "Vehicle_Inventory_Days": "vehicle inventory",
    "Raw_Material_Cost_Index": "raw material cost",
    "New_Vehicle_Orders_Index": "new vehicle orders",
    "Industrial_Util_Rate_Pct": "industrial utilisation",
    "Fuel_Price_Index": "fuel price",
    "EV_Adoption_Index": "EV adoption",
}


def pair_chart(
    pc: pd.DataFrame, corr: dict[str, float], family: str, indicator: str, lead: int, title: str, height: int = 320
) -> go.Figure:
    """A family's 12-month demand change against an indicator's (``analysis.discoveries.pair_changes``,
    both scaled), with each period of ``corr`` shaded and labelled with its correlation."""
    from celeris.analysis.insights import PERIODS

    fig = go.Figure()
    for k, (name, (a, b)) in enumerate(PERIODS.items()):
        fig.add_vrect(
            x0=pd.Timestamp(a),
            x1=pd.Timestamp(b) + pd.offsets.MonthEnd(0),
            fillcolor=T.GRID if k % 2 == 0 else T.PAPER,
            opacity=0.55,
            line_width=0,
            layer="below",
        )
        fig.add_annotation(
            x=pd.Timestamp(a),
            y=1,
            yref="paper",
            xanchor="left",
            yanchor="top",
            xshift=6,
            showarrow=False,
            text=f"<b>{name.replace('-', '–')}</b>: correlation {corr.get(name, float('nan')):+.2f}",
            font=dict(size=11.5, color=T.INK2),
        )
    dt = pd.to_datetime(pc["Date"])
    ind = INDICATOR_SHORT.get(indicator, indicator)
    when = f"{lead} month{'s' if lead != 1 else ''} earlier" if lead else "same month"
    for col, name, color in [
        ("demand", f"{family} demand", T.INK),
        ("indicator", f"{ind}, {when}", T.INDICATOR),
    ]:
        fig.add_trace(
            go.Scatter(
                x=dt,
                y=pc[col],
                name=name,
                mode="lines",
                line=dict(color=color, width=1.8),
                hovertemplate="%{x|%b %Y}: %{y:+.1f}<extra>" + name + "</extra>",
            )
        )
    fig.add_hline(y=0, line=dict(color=T.AXIS, width=1))
    fig.update_layout(
        title=title,
        height=height,
        hovermode="x unified",
        showlegend=not title,  # with a headline, the headline names the two lines (G1)
        xaxis=dict(type="date"),
        yaxis=dict(title=None),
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
        else f"{x / 1e3:.0f}k"  # same rounding as findings.units_text: 182k, 48k, 5.6k
        if a >= 1e4
        else f"{x / 1e3:.1f}k"
        if a >= 1e3
        else f"{x:,.0f}"
    )
    return (unit + s) if unit == "$" else s + (f" {unit}" if unit else "")
