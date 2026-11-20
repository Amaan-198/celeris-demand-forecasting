import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import charts as CH
import data as D
import theme as T

st.title("Demand explorer")
st.markdown(f"<div class='cap'>Drill down family → SKU → region → customer with the sidebar filters "
            f"(they cascade). Current: {D.filter_caption()}</div>", unsafe_allow_html=True)

h = D.apply(D.history())
if h.empty:
    st.info("No history for this filter.")
    st.stop()

# ---------------------------------------------------------------- drill-down map
level = st.radio("Break down by", ["Product_Family", "SKU_ID", "Region", "Customer_Name", "Sales_Channel"],
                 horizontal=True, format_func=lambda c: D.LABELS[c])
recent = h[h["Date"] >= "2025-11"]
tm = recent.groupby(["Product_Family", level] if level != "Product_Family" else ["Product_Family"])["Demand"] \
    .sum().reset_index()
path = ["Product_Family"] + ([level] if level != "Product_Family" else [])
fig = px.treemap(tm, path=path, values="Demand", color="Product_Family", color_discrete_map=T.COLOR)
fig.update_traces(hovertemplate="%{label}<br>%{value:,.0f} units (last 12 months)<extra></extra>",
                  marker=dict(line=dict(color=T.SURFACE, width=2)))
fig.update_layout(height=320, margin=dict(t=10, l=0, r=0, b=0))
st.plotly_chart(fig, width="stretch")
st.caption("Area = unconstrained demand over the last 12 months (2025-11 → 2026-10).")

# ---------------------------------------------------------------- series
hm = CH.monthly(h, ["Units_Sold", "Demand"])
fig = CH.timeline(hm, pd.DataFrame(columns=["Date", "P50"]), "units", "Monthly demand", height=320)
sk = D.sku_master().set_index("SKU_ID")
skus = h["SKU_ID"].unique()
if len(skus) == 1:
    s = sk.loc[skus[0]]
    for lab, col in [("Launch", "Launch_Date"), ("EOL", "EOL_Date")]:
        if isinstance(s[col], str) and "2019-01" <= s[col] <= "2026-10":
            fig.add_vline(x=pd.to_datetime(s[col]).timestamp() * 1000, line=dict(color=T.MUTED, dash="dash"))
            fig.add_annotation(x=s[col], y=1, yref="paper", text=lab, showarrow=False, yanchor="bottom")
st.plotly_chart(fig, width="stretch")

c1, c2 = st.columns(2)
# ---------------------------------------------------------------- seasonality
with c1:
    st.subheader("Seasonality")
    d = h[h["Date"] >= "2022-01"].copy()
    d["month"] = d["Date"].str[5:].astype(int)
    d["year"] = d["Date"].str[:4]
    m = d.groupby(["year", "month"])["Demand"].sum().unstack()
    prof = (m.div(m.mean(axis=1), axis=0)).mean()
    fig = go.Figure(go.Bar(x=[pd.Timestamp(2000, i, 1).strftime("%b") for i in prof.index], y=prof.values,
                           marker=dict(color=np.where(prof.values >= 1, T.SERIES[0], T.SERIES[1]),
                                       line=dict(color=T.SURFACE, width=2)),
                           hovertemplate="%{x}: %{y:.2f}× average month<extra></extra>"))
    fig.add_hline(y=1, line=dict(color=T.AXIS, width=1))
    fig.update_layout(height=300, yaxis_title="× average month", hovermode="closest")
    st.plotly_chart(fig, width="stretch")
    st.caption("Demand index by calendar month (2022+, each year scaled to its own average). Includes "
               "order cycles, holiday shutdowns (EU Aug, NA Jul, LNY, Ramadan) and pre-buying before "
               "January price increases.")

# ---------------------------------------------------------------- zero months
with c2:
    st.subheader("Zero months")
    z = h.assign(zero=(h["Units_Sold"] == 0).astype(float), year=h["Date"].str[:4],
                 month=h["Date"].str[5:].astype(int))
    zm = z.groupby(["year", "month"])["zero"].mean().unstack()
    fig = go.Figure(go.Heatmap(z=zm.values * 100, x=[pd.Timestamp(2000, i, 1).strftime("%b") for i in zm.columns],
                               y=zm.index, colorscale=[[i / 6, c] for i, c in enumerate(T.SEQ)],
                               colorbar=dict(title="% zero", ticksuffix="%"),
                               hovertemplate="%{y} %{x}: %{z:.0f}% of rows are zero orders<extra></extra>"))
    fig.update_layout(height=300, yaxis=dict(autorange="reversed"), hovermode="closest")
    st.plotly_chart(fig, width="stretch")
    st.caption("Share of rows with a zero order. Off-cycle months of bi-monthly/quarterly buyers and "
               "plant shutdowns are zeros; a missing row is not a zero.")

# ---------------------------------------------------------------- lifecycle & ordering pattern
st.subheader("Lifecycle and ordering pattern")
last = h.sort_values("Date").groupby(["SKU_ID", "Region"]).tail(1)
ic = D.insights("intermittency.csv")
tab = last.merge(ic, on=["SKU_ID", "Region"], how="left", suffixes=("", "_ic"))
tab = tab.join(sk[["Lifecycle_Status", "Replaces_SKU"]], on="SKU_ID")
names = {"M": "monthly", "B0": "every 2nd month", "B1": "every 2nd month", "Q0": "quarterly",
         "Q1": "quarterly", "Q2": "quarterly", "T0": "2 of 3 months", "T1": "2 of 3 months",
         "T2": "2 of 3 months"}
tab["ordering cycle"] = tab["regime"].map(names)
c1, c2 = st.columns(2)
for col, by, title in [(c1, "ordering cycle", "Ordering cycle (series)"), (c2, "sbc_class", "Intermittency class (SBC)")]:
    v = tab[by].value_counts()
    fig = go.Figure(go.Bar(x=v.values, y=v.index, orientation="h",
                           marker=dict(color=T.SERIES[0], line=dict(color=T.SURFACE, width=2)),
                           hovertemplate="%{y}: %{x} series<extra></extra>"))
    fig.update_layout(title=title, height=220, hovermode="closest", yaxis=dict(autorange="reversed"))
    col.plotly_chart(fig, width="stretch")
st.dataframe(tab[["SKU_ID", "Region", "Customer_Name", "Sales_Channel", "Powertrain", "Launch_Date", "EOL_Date",
                  "Lifecycle_Status", "Replaces_SKU", "ordering cycle", "sbc_class", "ADI", "CV2"]]
             .rename(columns={"sbc_class": "SBC class"}).sort_values(["SKU_ID", "Region"]),
             width="stretch", hide_index=True, height=300)
st.caption("SBC = Syntetos-Boylan-Croston classification from the last 36 months: ADI (average interval "
           "between orders) and CV² of order sizes. The ordering cycle is detected with a Viterbi pass "
           "over 9 phase-locked cycle states.")
