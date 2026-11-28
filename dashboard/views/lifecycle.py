import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import charts as CH
import data as D
import theme as T
import ui

sk = D.sku_master()
h = D.history()
f = D.forecast()
card = D.model_card()

pairs = sk[sk["Replaces_SKU"].notna()][["SKU_ID", "Replaces_SKU", "Launch_Date"]].copy()
pairs["EOL_old"] = pairs["Replaces_SKU"].map(sk.set_index("SKU_ID")["EOL_Date"])
w = D.window()
pairs["future"] = pairs["Launch_Date"] >= w.start
pairs = pairs.sort_values(["future", "Launch_Date"], ascending=[False, False])
ramp = np.exp(np.array(card["launch_ramp_log"]))
fade = np.exp(np.array(card["eol_fade_log"]))
fut = pairs[pairs["future"]]
new_units = f[f["SKU_ID"].isin(fut["SKU_ID"])]["P50"].sum()
eol_skus = sk[sk["EOL_Date"].between(w.start, w.end)]["SKU_ID"]
mature = int(np.argmax(ramp > 0.95)) if (ramp > 0.95).any() else len(ramp)
ui.summary(
    f"<b>{len(fut)} launches</b> and <b>{len(eol_skus)} end-of-life SKUs</b> fall in the forecast window. "
    "Plan successors as new products: the predecessor's customer mix and volume are poor starting points."
)

ui.kpis(
    [
        (
            "Launches in the forecast window",
            f"{len(fut)}",
            ", ".join(fut.sort_values("Launch_Date")["SKU_ID"]),
        ),
        ("End-of-life in the window", f"{len(eol_skus)}", ", ".join(eol_skus)),
        (
            "Forecast units from launches",
            CH.fmt(new_units),
            "no history: regional launch level × ramp",
            True,
        ),
        ("Months to reach mature volume", f"{mature}", f"starting at {ramp[0]:.0%} of the mature level"),
    ]
)

lab = {
    i: f"{r.Replaces_SKU} → {r.SKU_ID}" + ("" if r.future else f" (launched {r.Launch_Date})")
    for i, r in enumerate(pairs.itertuples())
}
i = st.selectbox("Transition", list(lab), format_func=lab.get)
r = pairs.iloc[i]
OLD, NEW = T.HISTORY, T.FORECAST
ui.section(
    f"{T.span(r.Replaces_SKU, OLD)} hands over to {T.span(r.SKU_ID, NEW)}",
    f"Launch: {pd.Period(r.Launch_Date, 'M'):%b %Y}. "
    "Solid lines are observed demand; dashed lines are forecasts, summed across regions.",
)
fig = go.Figure()
top = 0
lines = []
for sku_id, color, role in [(r.Replaces_SKU, OLD, "predecessor"), (r.SKU_ID, NEW, "successor")]:
    hh = h[h["SKU_ID"] == sku_id].groupby("Date")["Demand"].sum()
    ff = f[f["SKU_ID"] == sku_id].groupby("Date")["P50"].sum()
    # draw the forecast only while the SKU is on sale (no line of zeros before launch / after end of life)
    launch, eol = sk.set_index("SKU_ID").loc[sku_id, ["Launch_Date", "EOL_Date"]]
    if isinstance(launch, str):
        ff = ff[ff.index >= launch]
    if isinstance(eol, str):
        ff = ff[ff.index <= eol]
    if len(hh) and len(ff) and pd.Period(hh.index[-1], "M") + 1 == pd.Period(ff.index[0], "M"):
        ff = pd.concat([hh.iloc[-1:], ff])  # start the dashed line at the last actual month
    top = max(top, hh.max() if len(hh) else 0, ff.max() if len(ff) else 0)
    lines.append((sku_id, color, role, hh, ff))
CH.add_projection_zone(fig, pd.Series(pd.date_range(w.start, w.end, freq="MS")), top * 1.12)
endpoints = sorted(((ff if len(ff) else hh).iloc[-1], sku_id) for sku_id, _, _, hh, ff in lines if len(hh) or len(ff))
label_shift = {sku_id: (i - (len(endpoints) - 1) / 2) * 28 for i, (_, sku_id) in enumerate(endpoints)}
for sku_id, color, role, hh, ff in lines:
    if len(hh):
        fig.add_trace(
            go.Scatter(
                x=pd.to_datetime(hh.index),
                y=hh.values,
                name=f"{sku_id} ({role})",
                mode="lines",
                line=dict(color=color, width=2),
                hovertemplate="%{y:,.0f}<extra>" + sku_id + "</extra>",
            )
        )
    end = ff if len(ff) else hh
    if len(end):
        CH.end_label(
            fig,
            pd.Timestamp(end.index[-1]),
            end.iloc[-1],
            f"{sku_id} {CH.fmt(end.iloc[-1])}",
            color,
            xshift=6,  # just after the line's last point, not on top of the line
            yshift=label_shift[sku_id],
            bgcolor=T.rgba(T.PAPER, 0.9),
        )
    if len(ff):
        fig.add_trace(
            go.Scatter(
                x=pd.to_datetime(ff.index),
                y=ff.values,
                name=f"{sku_id} forecast",
                mode="lines",
                line=dict(color=color, width=2, dash="dash"),
                hovertemplate="%{y:,.0f}<extra>" + sku_id + " forecast</extra>",
            )
        )
marks = sorted(
    [(r.Launch_Date, f"{r.SKU_ID} launch"), (r.EOL_old, f"{r.Replaces_SKU} end of life")],
    key=lambda m: str(m[0]),
)
marks = [m for m in marks if isinstance(m[0], str)]
for i, (x, t) in enumerate(marks):  # the earlier label sits left of its line, the later one right
    later = i == len(marks) - 1 and len(marks) > 1
    fig.add_shape(
        type="line",
        x0=pd.Timestamp(x),
        x1=pd.Timestamp(x),
        y0=0,
        y1=0.9,
        yref="paper",
        line=dict(color=T.INK2, dash="dot", width=1),
    )
    fig.add_annotation(
        x=pd.Timestamp(x),
        y=0.9,
        yref="paper",
        text=f"{t}<br>{pd.Period(x, 'M').strftime('%b %Y')}",
        showarrow=False,
        yanchor="bottom",
        align="left" if later else "right",
        xanchor="left" if later else "right",
        xshift=3 if later else -3,
        font=dict(size=11, color=T.INK2),
        bgcolor=T.PAPER,
    )
fig.update_layout(
    height=400,
    showlegend=False,
    title="Units per month, all regions",
    yaxis=dict(rangemode="tozero"),
    margin=dict(r=90),  # room for the later event label, right of its line near the end of the window
    xaxis=dict(
        range=[
            pd.Timestamp(h["Date"].min() if not r.future else w.shift(-36)),
            pd.Timestamp(w.end) + pd.DateOffset(days=25),
        ]
    ),
)
ui.chart(fig)
ui.source("Source: SKU master, pipeline demand and detailed forecast. Vertical labels mark launch and end of life.")
ui.note(
    "A launch without history starts from the usual launch level in its region, not from its predecessor's "
    "volume: successors are sold to different customers, and in testing the regional level gave half the error."
)

ui.section(
    f"New SKUs start at {ramp[0]:.0%} of their mature volume and reach it after {mature} months; old ones fade to "
    f"{fade[0]:.0%} by their end-of-life month",
    "Both shapes are learned from past launches and phase-outs; the forecast applies them to every launch and "
    "end of life in the window.",
)
c1, c2 = st.columns(2, gap="large")
with c1:
    fig = go.Figure(
        go.Bar(
            x=np.arange(len(ramp)),
            y=ramp,
            marker=dict(color=NEW),
            hovertemplate="month %{x} after launch: %{y:.0%} of mature level<extra></extra>",
        )
    )
    fig.add_hline(y=1, line=dict(color=T.INK2, width=1, dash="dot"))
    fig.update_layout(
        height=270,
        title="Launch ramp",
        hovermode="closest",
        xaxis=dict(title="months since launch", dtick=1, showspikes=False),
        yaxis=dict(tickformat=".0%", range=[0, 1.1]),
    )
    ui.chart(fig)
    ui.source(f"Source: model card launch ramp; month 0 starts at {ramp[0]:.0%} of the mature level.")
with c2:
    fig = go.Figure(
        go.Bar(
            x=-np.arange(len(fade)),
            y=fade,
            marker=dict(color=OLD),
            hovertemplate="%{x} months to end of life: %{y:.0%} of normal level<extra></extra>",
        )
    )
    fig.add_hline(y=1, line=dict(color=T.INK2, width=1, dash="dot"))
    fig.update_layout(
        height=270,
        title="Phase-out before end of life",
        hovermode="closest",
        xaxis=dict(title="months relative to the end-of-life month", dtick=1, showspikes=False),
        yaxis=dict(tickformat=".0%", range=[0, 1.1]),
    )
    ui.chart(fig)
    ui.source(f"Source: model card phase-out; the end-of-life month retains {fade[0]:.0%}, then demand is zero.")
ui.method(
    "A launch has no history, so its mature level is the typical mature level of recent launches in the same "
    "region, scaled by the learned ramp. The predecessor's volume is a poor guide, because successors are sold "
    "to different customers and partly in different regions. Launch and phase-out shapes are fitted from "
    "historical transitions. All effects shown above come from the current model card."
)
