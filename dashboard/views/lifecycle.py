import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import data as D
import theme as T

st.title("Lifecycle: launches & end-of-life")
st.markdown("<div class='cap'>Successor SKUs (via <code>Replaces_SKU</code>) ramp up while predecessors "
            "fade out before their EOL date; nothing sells after EOL or before launch.</div>",
            unsafe_allow_html=True)

sk = D.sku_master()
h = D.history()
f = D.forecast()
card = D.model_card()

pairs = sk[sk["Replaces_SKU"].notna()][["SKU_ID", "Replaces_SKU", "Launch_Date"]].copy()
pairs["EOL_old"] = pairs["Replaces_SKU"].map(sk.set_index("SKU_ID")["EOL_Date"])
pairs["window"] = np.where(pairs["Launch_Date"] >= "2026-11", "in forecast window", "historical")
pairs = pairs.sort_values("Launch_Date", ascending=False)

st.dataframe(sk[sk["Lifecycle_Status"] != "Active"][["SKU_ID", "Product_Family", "Lifecycle_Status", "Launch_Date",
                                                      "EOL_Date", "Replaces_SKU", "Powertrain_Application"]]
             .sort_values("Lifecycle_Status"), hide_index=True, width="stretch")

lab = [f"{r.Replaces_SKU} → {r.SKU_ID}  ({r.window}, launch {r.Launch_Date})" for r in pairs.itertuples()]
i = st.selectbox("Transition", range(len(pairs)), format_func=lambda j: lab[j])
r = pairs.iloc[i]
fig = go.Figure()
for sku_id, color, name in [(r.Replaces_SKU, T.SERIES[1], "predecessor"), (r.SKU_ID, T.SERIES[0], "successor")]:
    hh = h[h["SKU_ID"] == sku_id].groupby("Date")["Demand"].sum()
    ff = f[f["SKU_ID"] == sku_id].groupby("Date")["P50"].sum()
    fig.add_trace(go.Scatter(x=hh.index, y=hh.values, name=f"{sku_id} history ({name})",
                             line=dict(color=color, width=2)))
    if len(ff):
        fig.add_trace(go.Scatter(x=ff.index, y=ff.values, name=f"{sku_id} forecast",
                                 line=dict(color=color, width=2, dash="dash")))
for x, t in [(r.Launch_Date, f"launch {r.SKU_ID}"), (r.EOL_old, f"EOL {r.Replaces_SKU}")]:
    if isinstance(x, str):
        fig.add_shape(type="line", x0=x, x1=x, y0=0, y1=1, yref="paper", line=dict(color=T.MUTED, dash="dot"))
        fig.add_annotation(x=x, y=1.02, yref="paper", text=t, showarrow=False, font=dict(size=11))
fig.add_vrect(x0="2026-11", x1="2028-05", fillcolor="#f0efec", opacity=0.45, line_width=0, layer="below")
fig.update_layout(height=380, title="Units per month, all regions", xaxis=dict(type="category", nticks=14,
                  categoryorder="category ascending"))
st.plotly_chart(fig, width="stretch")

c1, c2 = st.columns(2)
ramp = np.exp(np.array(card["launch_ramp_log"]))
fig = go.Figure(go.Bar(x=np.arange(len(ramp)), y=ramp, marker=dict(color=T.SERIES[0]),
                       hovertemplate="month %{x} after launch: %{y:.0%} of mature level<extra></extra>"))
fig.add_hline(y=1, line=dict(color=T.AXIS))
fig.update_layout(height=280, title="Learned launch ramp", xaxis_title="months since launch",
                  yaxis=dict(tickformat=".0%"), hovermode="closest")
c1.plotly_chart(fig, width="stretch")
fade = np.exp(np.array(card["eol_fade_log"]))
fig = go.Figure(go.Bar(x=-np.arange(len(fade)), y=fade, marker=dict(color=T.SERIES[1]),
                       hovertemplate="%{x} months to EOL: %{y:.0%} of normal level<extra></extra>"))
fig.add_hline(y=1, line=dict(color=T.AXIS))
fig.update_layout(height=280, title="Learned phase-out before EOL", xaxis_title="months relative to EOL month",
                  yaxis=dict(tickformat=".0%"), hovermode="closest")
c2.plotly_chart(fig, width="stretch")
st.markdown("""
**How launches without history are forecast.** Successors are sold to *different customers* (and partly
different regions) than their predecessors, so the predecessor's own volume is a poor guide (tested: median
error 0.40 in log terms). A better prior is the typical mature level of recent launches in the **same
region** (median error 0.20), shaped by the learned ramp above, calibrated in a backtest on every series
that started after an origin (WAPE 1.00 → 0.74 vs forecasting zero). Phase-out and ramp profiles are learned
from the six historical transitions.
""")
