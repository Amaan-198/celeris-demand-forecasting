import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import charts as CH
import data as D
import theme as T
import ui
from celeris.features.drivers import PRICE_INCREASE
from celeris.planning import scenarios as SC

f = D.apply(D.forecast())
if f.empty:
    st.info("No forecast for this selection. Clear a filter to see more series.")
    st.stop()
if f["P50"].sum() <= 0:
    st.info("The selected series have zero forecast demand. There is no positive base for a scenario comparison.")
    st.stop()
w = D.window()
el = D.elasticities()
card = D.model_card()
macro = D.macro().set_index("Date")
NAMES = {
    "ISM_Manufacturing_PMI": "PMI",
    "New_Vehicle_Orders_Index": "New vehicle orders",
    "Auto_Production_YoY_Pct": "Auto production growth",
    "Industrial_Util_Rate_Pct": "Industrial utilisation",
    "Vehicle_Inventory_Days": "Vehicle inventory days",
    "Raw_Material_Cost_Index": "Raw material cost",
    "Fuel_Price_Index": "Fuel price",
}
RECENT, EARLY = "2023-2026", "2019-2022"

kind = (
    st.segmented_control(
        "Scenario",
        ["Economic indicator", "EV adoption", "Price increase"],
        default="Economic indicator",
        label_visibility="collapsed",
    )
    or "Economic indicator"
)
months = sorted(f["Date"].unique())
scen = {}  # scenario name -> log effect per forecast row
if kind == "Economic indicator":
    c1, c2, c3 = st.columns([1.4, 1, 1], gap="medium")
    ind = c1.selectbox("Indicator", list(NAMES), format_func=NAMES.get)
    base_level = float(macro[ind].loc[w.last_actual])
    shock = c2.number_input(
        "Change in points", value=-3.0 if ind == "ISM_Manufacturing_PMI" else -5.0, step=0.5, format="%.1f"
    )
    start = c3.selectbox("From", months, format_func=w.label)
    for period, label in [(RECENT, "if demand responds as in 2023–26"), (EARLY, "if it responds as in 2019–22")]:
        scen[label] = SC.indicator_log_effect(f, el[period], ind, shock, base_level, start)
    what = f"{NAMES[ind]} {base_level:.1f} → {base_level + shock:.1f} from {w.label(start)}"

    def per_period(rule) -> str:
        found = {per: rule(el[per], ind) for per in (RECENT, EARLY)}
        return "; ".join(f"{', '.join(fams)} ({per.replace('-20', '–')})" for per, fams in found.items() if fams)

    dropped_txt, weak_txt = per_period(SC.implausible), per_period(SC.weak)
    how = (
        "The range comes from two estimates of each family's response, one from 2019–22 and one from 2023–26; "
        "neither is in the point forecast. A family at zero has no usable link in that period"
        + (f": too weak (correlation below {SC.MIN_CORR}) for {weak_txt}" if weak_txt else "")
        + (f"; the wrong economic direction for {dropped_txt}" if dropped_txt else "")
        + "."
    )
    method = (
        "Response = each family's year-over-year sensitivity (regression slope) at its strongest lead of 0–6 "
        f"months; links weaker than |r| = {SC.MIN_CORR} count as no effect, and so do links whose sign "
        "contradicts economics (demand rising as PMI, production, orders or utilisation fall, or as vehicle "
        "inventories rise). The 2019–22 half is dominated by the 2020–21 collapse and rebound, so it reacts "
        "more strongly."
    )
elif kind == "EV adoption":
    c1, c2, _ = st.columns([1, 1, 1.4], gap="medium")
    shock = c1.number_input("Change in index points", value=-5.0, step=1.0, format="%.1f")
    start = c2.selectbox("From", months, format_func=w.label)
    coef = card.get("ev_coef_per_EVI_point", {})
    scen["scenario"] = SC.ev_log_effect(f, coef, shock, start)
    what = f"EV adoption index {shock:+.0f} points from {w.label(start)}"
    how = "Uses the forecast model's own fitted EV effect; universal parts do not respond."
    method = (
        f"Effect per index point: EV parts {coef.get('EV', 0):+.1%}, ICE parts {coef.get('ICE', 0):+.1%}, "
        "fitted on latent monthly demand inside the structural model."
    )
else:
    pb = card["prebuy_log_per_pct"]
    jan = next((m for m in months if m.endswith("-01") and m > months[0]), months[-1])
    c1, c2 = st.columns([1, 1.4], gap="large")
    announced = PRICE_INCREASE.get(int(jan[:4]), 0.0)  # what the base forecast assumes
    pct = c1.slider(
        f"Price increase on 1 January {jan[:4]} (%)",
        0.0,
        12.0,
        announced,
        0.5,
        help=f"Announced in the events calendar as about {announced:.1f}%.",
    )
    min_pct = card.get("prebuy_min_pct", 0.0)  # the forecast model's own rule
    win = D.discoveries()["winters"]
    hist_w = win[~win["forecast"]]
    spike = hist_w.loc[(hist_w["dec"] - hist_w["jan"]).idxmax()]
    rest = hist_w[hist_w["increase"] != spike["increase"]]["increase"]
    with c2:
        ui.note(
            f"In the history only the {spike['increase']:g}% increase of January {int(spike['year'])} moved orders "
            f"(December up, January down); {rest.min():g}–{rest.max():g}% increases did not. So the model expects "
            + (
                f"pre-buying only from {min_pct:g}% up, scaled by the size of the increase; between "
                f"{rest.max():g}% and {spike['increase']:g}% the history cannot tell."
                if min_pct > 0
                else "pre-buying in proportion to every increase."
            )
        )
    scen["scenario"] = SC.price_log_effect(f, pb, pct, announced, jan, min_pct)
    what = f"{pct:.1f}% increase on 1 January {jan[:4]} instead of {announced:.1f}%"
    how = f"Uses the pre-buying the forecast model learned from the {int(spike['year'])} increase" + (
        f"; below {min_pct:g}% nothing changes." if min_pct > 0 else "."
    )
    method = (
        f"Learned effect per percentage point of an increase of at least {min_pct:g}%: Nov {pb['Nov']:+.1%}, "
        f"Dec {pb['Dec']:+.1%}, Jan {pb['Jan']:+.1%}, Feb {pb['Feb']:+.1%} (log change in monthly demand)."
    )

for name, eff in scen.items():
    f[name] = f["P50"] * np.exp(eff)
a = f.groupby("Date")[["P50", *scen]].sum().reset_index()
a["dt"] = pd.to_datetime(a["Date"])
base = a["P50"].sum()
tot = {n: a[n].sum() for n in scen}
names = list(scen)
ui.summary(
    f"The base forecast is <b>{CH.fmt(base)} units</b>. Change an assumption to see its planning effect; "
    "economic indicator responses are a range because their historical links do not hold consistently."
)
if len(names) == 2:
    lo, hi = sorted(tot.values())
    ui.kpis(
        [
            (f"Base forecast, {w.months} months", CH.fmt(base) + "<small>units</small>", "P50"),
            ("Scenario", f"{CH.fmt(lo)} – {CH.fmt(hi)}", what),
            (
                "Difference",
                f"{lo / base - 1:+.1%} to {hi / base - 1:+.1%}",
                f"{tot[names[0]] / base - 1:+.1%} {names[0]}",
            ),
        ]
    )
else:
    d = tot[names[0]] - base
    ui.kpis(
        [
            (f"Base forecast, {w.months} months", CH.fmt(base) + "<small>units</small>", "P50"),
            ("Scenario", CH.fmt(tot[names[0]]) + "<small>units</small>", what),
            ("Difference", f"{d / base:+.1%}", f"{d:+,.0f} units"),
        ]
    )

fig = go.Figure()
if len(names) == 2:
    fig.add_trace(
        go.Scatter(
            x=a["dt"],
            y=a[names[1]],
            mode="lines",
            name=names[1].capitalize(),
            line=dict(color=T.SCENARIO, width=1.2, dash="dot"),
            hovertemplate="%{y:,.0f}<extra>" + names[1] + "</extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=a["dt"],
            y=a[names[0]],
            mode="lines",
            fill="tonexty",
            name=names[0].capitalize(),
            fillcolor=T.rgba(T.SCENARIO, 0.15),
            line=dict(color=T.SCENARIO, width=2, dash="dash"),
            hovertemplate="%{y:,.0f}<extra>" + names[0] + "</extra>",
        )
    )
else:
    fig.add_trace(
        go.Scatter(
            x=a["dt"],
            y=a[names[0]],
            name="Scenario",
            mode="lines",
            line=dict(color=T.SCENARIO, width=2.2, dash="dash"),
            hovertemplate="%{y:,.0f}<extra>scenario</extra>",
        )
    )
fig.add_trace(
    go.Scatter(
        x=a["dt"],
        y=a["P50"],
        name="Base forecast",
        mode="lines",
        line=dict(color=T.FORECAST, width=2.2),
        hovertemplate="%{y:,.0f}<extra>base</extra>",
    )
)
last = a.iloc[-1]
CH.end_label(fig, last["dt"], last["P50"], f"Base {CH.fmt(last['P50'])}", T.FORECAST, yshift=14)
for i, n in enumerate(names):
    # A label beside the last affected month also works for a price timing shift that ends before the horizon.
    affected = a[(a[n] - a["P50"]).abs() > 1e-6]
    point = affected.iloc[-1] if len(affected) else last
    # the same period names as the cards above ("if demand responds as in 2023–26")
    label = (
        (f"As in {RECENT.replace('-20', '–')}" if i == 0 else f"As in {EARLY.replace('-20', '–')}")
        if len(names) == 2
        else "Scenario"
    )
    CH.end_label(
        fig,
        point["dt"],
        point[n],
        f"{label}<br>{CH.fmt(point[n])}",
        T.SCENARIO,
        yshift=-10 if len(affected) else -24 - 30 * i,
    )
fig.add_annotation(
    x=0,
    y=1.08,
    xref="paper",
    yref="paper",
    xanchor="left",
    showarrow=False,
    text=f"Window total: {min(tot.values()) / base - 1:+.1%} to {max(tot.values()) / base - 1:+.1%} vs base"
    if len(names) == 2
    else f"Window total: {tot[names[0]] / base - 1:+.1%} vs base",
    font=dict(color=T.SCENARIO, size=11.5),
)
fig.update_layout(
    height=380,
    showlegend=False,
    title=f"{T.span('Base', T.FORECAST)} and {T.span('scenario', T.SCENARIO)} · {what}",
    xaxis=dict(type="date", range=[a["dt"].min() - pd.Timedelta(days=10), a["dt"].max() + pd.Timedelta(days=10)]),
    margin=dict(t=70, r=130),
)
ui.chart(fig)
ui.source(
    "Source: detailed forecast and scenario calculations. Olive dashed/dotted paths are assumptions, "
    "not prediction ranges."
)

g = f.groupby("Product_Family")[["P50", *names]].sum()
imp = g[names].div(g["P50"], axis=0) - 1
imp = imp.loc[imp.min(axis=1).sort_values(ascending=False).index]
if len(names) == 2:
    fig = go.Figure()
    for fam, r in imp.iterrows():
        fig.add_trace(
            go.Scatter(
                x=[r[names[0]], r[names[1]]],
                y=[fam, fam],
                mode="lines",
                line=dict(color=T.tint(T.SCENARIO, 0.6), width=6),
                hoverinfo="skip",
                showlegend=False,
            )
        )
    for n, sym in zip(names, ["circle", "circle-open"]):
        fig.add_trace(
            go.Scatter(
                x=imp[n],
                y=imp.index,
                mode="markers+text",
                name=n,
                marker=dict(size=11, color=T.SCENARIO, symbol=sym, line=dict(width=2)),
                text=[f"{v:+.1%}" for v in imp[n]],
                textposition="top center" if sym == "circle" else "bottom center",
                textfont=dict(size=10, color=T.SCENARIO),
                hovertemplate="%{y}: %{x:+.1%}<extra>" + n + "</extra>",
            )
        )
    lim = max(imp.abs().max().max() * 1.25, 0.01)
    fig.add_vline(x=0, line=dict(color=T.INK2, width=1))
    fig.update_layout(
        title="Impact by family",
        height=90 + 48 * len(imp),
        hovermode="closest",
        xaxis=dict(
            tickformat="+.0%",
            range=[-lim, lim * 0.4 if imp.max().max() <= 0 else lim],
            showgrid=True,
            gridcolor=T.GRID,
            showspikes=False,
        ),
        yaxis=dict(ticksuffix="  ", autorange="reversed"),
        showlegend=False,
    )
else:
    fig = CH.ranked_bars(
        imp[names[0]],
        "Impact by family",
        color=T.SCENARIO,
        signed=True,
        xfmt="+.0%",
        text=[f"{v:+.1%}" for v in imp[names[0]].sort_values()],
        hover="%{y}: %{x:+.1%}",
    )
if imp.abs().to_numpy().max() > 1e-12:
    ui.chart(fig)
    ui.source(
        "Source: scenario totals by family. Filled dots: demand responds as in 2023–26; open dots: as in 2019–22."
        if len(names) == 2
        else "Source: scenario totals by family; bars show the percentage change from the base forecast."
    )
else:
    st.info("No family changes under this scenario: the scenario matches the base forecast.")
ui.note(how)
ui.method(method)
