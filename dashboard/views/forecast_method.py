import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

import charts as CH
import data as D
import theme as T
import ui
from celeris.data import panel as P
from celeris.evaluation.backtest import wape
from celeris.features.drivers import PRICE_INCREASE

KEY = ["SKU_ID", "Region"]
w = D.window()
h = D.apply(D.history())
f = D.apply(D.forecast())
if h.empty or f.empty:
    st.info("No series with both history and a forecast in this selection. Clear a filter to see more.")
    st.stop()

# ---------------------------------------------------------------- pick a series
last = h.sort_values("Date").groupby(KEY).tail(1).set_index(KEY)
lo, hi = w.recent(12)
vol = h[h["Date"].between(lo, hi)].groupby(KEY)["Demand"].sum()
ok = f.groupby(KEY).agg(lost=("lost_account", "any"), new=("new_series", "any"))
cand = last.join(vol.rename("vol")).join(ok, how="inner")
cand = cand[~cand["lost"] & ~cand["new"] & (cand["vol"] > 0)]
cand["cycle"] = cand["regime"].map(P.regime_name)
CYCLES = ["quarterly", "every 2nd month", "2 of every 3 months", "monthly"]
present = [c for c in CYCLES if (cand["cycle"] == c).any()]
if not present:
    st.info("No series with recent orders in this selection.")
    st.stop()
c1, c2 = st.columns([2.3, 1.3], gap="large", vertical_alignment="bottom")
cycle = c1.segmented_control("Ordering cycle", present, default=present[0], format_func=str.capitalize) or present[0]
pool = cand[cand["cycle"] == cycle].sort_values("vol", ascending=False)
sel = c2.selectbox(
    "SKU and region (largest first)",
    list(pool.index),
    format_func=lambda k: f"{k[0]}, {k[1]}  ({pool.at[k, 'Customer_Name']})",
)

s = h[(h["SKU_ID"] == sel[0]) & (h["Region"] == sel[1])].sort_values("Date")
fs = f[(f["SKU_ID"] == sel[0]) & (f["Region"] == sel[1])].sort_values("Date")
lat = D.load("latent_demand")
ls = lat[(lat["SKU_ID"] == sel[0]) & (lat["Region"] == sel[1])].sort_values("t")
ls = ls.assign(Date=P.index_to_month(ls["t"].to_numpy()))
bt = D.backtest()[0]
bs = bt[(bt["SKU_ID"] == sel[0]) & (bt["Region"] == sel[1])]

# ---------------------------------------------------------------- readout
regime = str(last.at[sel, "regime"])
order_months = [
    pd.Timestamp(2000, m, 1).strftime("%b")
    for m in range(1, 13)
    if P.on_mask(regime, P.month_index(pd.Series([f"{w.last_actual[:4]}-{m:02d}"])))[0]
]
level = ls[ls["Date"].between(lo, hi)]["latent"].mean()
ui.summary(
    f"<b>{last.at[sel, 'Customer_Name']}</b> orders <b>{sel[0]} in {sel[1]}</b> <b>{cycle}</b>. "
    f"Its underlying demand averages <b>{level:,.0f} units a month</b>; the forecast restores its order cycle."
)
ui.kpis(
    [
        (
            "Ordering cycle",
            cycle.capitalize(),
            "orders in " + ", ".join(order_months) if regime != "M" else "every month",
        ),
        (
            "Demand behind the orders",
            f"{level:,.0f}<small>units / month</small>",
            f"average, {w.label(lo)} – {w.label(hi)}",
        ),
        dict(
            label=f"Forecast, {w.months} months",
            value=f"{fs['P50'].sum():,.0f}<small>units</small>",
            sub=f"P10–P90 {fs['P10'].sum():,.0f} – {fs['P90'].sum():,.0f}",
            lead=True,
            spark=ui.spark(fs["P50"], [True] * len(fs)),
        ),
        (
            "Backtest error, this SKU and region",
            f"{wape(bs.truth, bs.pred):.0%}" if len(bs) else "–",
            f"repeating last year: {wape(bs.truth, bs.pred_seasonal_naive):.0%}" if len(bs) else "no backtest history",
        ),
    ]
)

# ---------------------------------------------------------------- the three steps
ui.section(
    f"{T.span('Orders', T.HISTORY)} become monthly demand, then {T.span('forecast orders', T.FORECAST)}",
    f"The {w.months}-month forecast totals {fs['P50'].sum():,.0f} units. "
    "Grey is observed history; blue is the forecast, with ranges on each order month.",
)
x0 = pd.Timestamp(w.shift(-36))
sd, ld, fd = (pd.to_datetime(d["Date"]) for d in (s, ls, fs))
s, ls, sd, ld = s[sd >= x0], ls[ld >= x0], sd[sd >= x0], ld[ld >= x0]
top = max(s["Demand"].max(), fs["P90"].max()) * 1.25  # headroom for labels above the whiskers
on = (fs["Units_Sold_Forecast"] > 0).to_numpy()  # months with a submitted order (rounded) get a bar
fo = fs[on]
fig = make_subplots(
    rows=3,
    cols=1,
    shared_xaxes=True,
    vertical_spacing=0.09,
    subplot_titles=[
        "1  Orders as recorded",
        "2  The monthly demand behind them, and its forecast",
        "3  The forecast turned back into orders",
    ],
)
fig.add_trace(
    go.Bar(
        x=sd,
        y=s["Demand"],
        marker=dict(color=T.HISTORY),
        name="Orders",
        hovertemplate="%{x|%b %Y}: %{y:,.0f} ordered<extra></extra>",
        showlegend=False,
    ),
    1,
    1,
)
fig.add_trace(
    go.Bar(x=sd, y=s["Demand"], marker=dict(color=T.tint(T.HISTORY, 0.82)), showlegend=False, hoverinfo="skip"), 2, 1
)
fig.add_trace(
    go.Scatter(
        x=ld,
        y=ls["latent"],
        mode="lines",
        line=dict(color=T.HISTORY, width=2, shape="hv"),
        name="Monthly demand",
        showlegend=False,
        hovertemplate="%{x|%b %Y}: %{y:,.0f} a month<extra>demand behind the orders</extra>",
    ),
    2,
    1,
)
fig.add_trace(
    go.Scatter(
        x=fd,
        y=fs["latent_demand"],
        mode="lines",
        line=dict(color=T.FORECAST, width=2.4, shape="hv"),
        showlegend=False,
        hovertemplate="%{x|%b %Y}: %{y:,.0f} a month<extra>forecast</extra>",
    ),
    2,
    1,
)
fig.add_trace(
    go.Bar(
        x=sd,
        y=s["Demand"],
        marker=dict(color=T.tint(T.HISTORY, 0.6)),
        showlegend=False,
        hovertemplate="%{x|%b %Y}: %{y:,.0f} ordered<extra></extra>",
    ),
    3,
    1,
)
fig.add_trace(
    go.Bar(
        x=fd[on],
        y=fo["P50"],
        marker=dict(color=T.FORECAST),
        showlegend=False,
        error_y=dict(
            type="data",
            symmetric=False,
            array=fo["P90"] - fo["P50"],
            arrayminus=fo["P50"] - fo["P10"],
            color=T.INK2,
            thickness=1,
            width=3,
        ),
        customdata=np.c_[fo["P10"], fo["P90"]],
        hovertemplate="%{x|%b %Y}: %{y:,.0f} (P10 %{customdata[0]:,.0f} – P90 %{customdata[1]:,.0f})"
        "<extra>forecast orders</extra>",
    ),
    3,
    1,
)
for r in (2, 3):
    CH.add_projection_zone(fig, fd, top, row=r, col=1, label="Forecast" if r == 2 else "")
CH.zone_to_back(fig)
fig.update_annotations(selector=dict(text="1  Orders as recorded"), x=0, xanchor="left")
for a in fig.layout.annotations:
    if a.text and a.text[0] in "123":
        a.update(x=0, xanchor="left", font=dict(size=14, color=T.INK, family=T.SERIF, weight=600))
example = s[s["Demand"] > 0].iloc[-1]  # the space after the last actual is empty in this panel
CH.callout(
    fig,
    pd.Timestamp(example["Date"]),
    example["Demand"],
    "One order covers the gap<br>since the previous order"
    if regime != "M"
    else "Monthly buyer: one order<br>covers one month",
    ax=28,
    ay=-28,
    row=1,
    col=1,
)
CH.end_label(
    fig,
    fd.iloc[-1],
    fs["latent_demand"].iloc[-1],
    f"{fs['latent_demand'].iloc[-1]:,.0f} / month",
    T.FORECAST,
    row=2,
    col=1,
    xanchor="right",
    xshift=-4,
    yshift=16,
)
if len(fo):
    peak_order = fo.loc[fo["P90"].idxmax()]
    CH.callout(
        fig,
        pd.Timestamp(peak_order["Date"]),
        peak_order["P90"],
        "One planned order with P10–P90",
        ax=-20,
        ay=-16,
        row=3,
        col=1,
    )
fig.update_yaxes(rangemode="tozero", range=[0, top], nticks=4)
fig.update_xaxes(
    type="date",
    range=[x0 - pd.DateOffset(days=20), fd.max() + pd.DateOffset(days=20)],
    dtick="M6",
    tickformat="%b %Y",
    showspikes=False,
)
fig.update_layout(height=720, barmode="overlay", bargap=0.25, hovermode="closest", margin=dict(t=36, l=14, r=16, b=30))
ui.chart(fig)
ui.source(
    "Source: pipeline history, reconstructed latent demand and detailed forecast for the selected SKU and region."
)

# ---------------------------------------------------------------- what moves this forecast
facts = []
if regime != "M":
    facts.append(
        f"<b>Lumps are spread back.</b> A {cycle} buyer's order covers the months since the last one, so "
        "step 2 divides each order over those months; the forecast is made on that steady monthly level "
        "and step 3 re-collects it into the order months."
    )
min_pct = D.model_card().get("prebuy_min_pct", 0.0)
in_window = {y: v for y, v in PRICE_INCREASE.items() if w.start <= f"{y}-01" <= w.end}  # Januaries in the window
triggered = [y for y, v in in_window.items() if v >= min_pct]
facts.append(
    "<b>Level.</b> Recent months count most and one-off orders are capped. The month-of-year season is shared "
    "across all SKUs and regions. "
    + (
        f"Pre-buying applies only to January price increases of at least {min_pct:g}%"
        + (
            f": {', '.join(f'{in_window[y]:g}% in {y}' for y in triggered)}."
            if triggered
            else f", so none in the window ({', '.join(f'{v:g}% in {y}' for y, v in in_window.items())})."
        )
        if min_pct > 0
        else "Pre-buying scales with the size of each January price increase."
    )
)
hol = fs[fs["holiday_effect"] < 0.99]
if len(hol):
    facts.append(
        "<b>Holidays.</b> Lower demand in "
        + ", ".join(pd.Period(m, "M").strftime("%b %Y") for m in hol["Date"])
        + " (regional shutdowns)."
    )
if fs["customer_event"].any():
    facts.append(
        "<b>Customer event.</b> "
        + ", ".join(pd.Period(m, "M").strftime("%b %Y") for m in fs.loc[fs["customer_event"], "Date"])
        + " follow a planned customer shutdown, scaled by how past events played out."
    )
if fs["after_eol"].any():
    facts.append(
        f"<b>End of life.</b> Nothing after {pd.Period(fs.loc[fs['after_eol'], 'Date'].min(), 'M').strftime('%b %Y')}; "
        "demand fades in the months before."
    )
pt = fs["Powertrain"].iloc[0]
if pt in ("EV", "ICE"):
    coef = D.model_card().get("ev_coef_per_EVI_point", {}).get(pt, 0)
    facts.append(f"<b>{pt} part.</b> Demand moves {coef:+.1%} per point of the EV adoption index.")
wt = D.model_card().get("model_info", {}).get("weights", {})
if wt:
    facts.append(
        f"<b>Blend.</b> The final orders are {wt.get('structural', 0):.0%} this structural forecast and "
        f"{wt.get('lgbm', 0):.0%} a LightGBM model trained across all SKUs and regions; where an event or lifecycle "
        "rule applies, the structural forecast is used alone."
    )
ui.section("What shapes this forecast")
st.markdown("".join(f"<div class='lede'>{t}</div>" for t in facts), unsafe_allow_html=True)
