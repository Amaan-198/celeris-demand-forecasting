import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import data as D
import theme as T

st.title("Stockouts & lost sales")
st.markdown("<div class='cap'>Months where Celeris could not ship what customers requested. Shipments "
            "understate demand there, so the model learns from <b>requested</b> units. The stockout file "
            "is incomplete; suspected unlisted months come from the anomaly register.</div>",
            unsafe_allow_html=True)

s = D.stockouts().copy()
sk = D.sku_master().set_index("SKU_ID")
s["Product_Family"] = s["SKU_ID"].map(sk["Product_Family"])
meta = D.history().drop_duplicates(["SKU_ID", "Region"], keep="last").set_index(["SKU_ID", "Region"])
s = s.join(meta[["Customer_Name", "Sales_Channel"]], on=["SKU_ID", "Region"])
s = D.apply(s)
reg = D.apply(D.register())
sus = reg[reg["type"] == "stockout_suspected"]

if s.empty:
    st.info("No listed stockouts for this filter.")
    st.stop()

k = st.columns(5)
k[0].metric("Stockout months listed", f"{len(s):,}")
k[1].metric("Requested units", f"{s['Requested_Units'].sum():,.0f}")
k[2].metric("Fill rate", f"{s['Shipped_Units'].sum() / (s['Requested_Units'] + s['Carried_In_Units']).sum():.1%}")
k[3].metric("Lost units (never shipped)", f"{s['Lost_Units'].sum():,.0f}")
k[4].metric("Suspected unlisted months", f"{len(sus):,}")

m = s.groupby("Date")[["Requested_Units", "Shipped_Units", "Lost_Units", "Backordered_Units"]].sum().reset_index()
fig = go.Figure()
fig.add_trace(go.Scatter(x=m["Date"], y=m["Requested_Units"], name="Requested (true demand)",
                         line=dict(color=T.SERIES[0], width=2)))
fig.add_trace(go.Scatter(x=m["Date"], y=m["Shipped_Units"], name="Shipped", line=dict(color=T.HISTORY, width=2)))
fig.update_layout(height=320, title="Requested vs shipped in stockout months", xaxis=dict(type="category", nticks=16))
st.plotly_chart(fig, width="stretch")

fig = go.Figure()
fig.add_trace(go.Bar(x=m["Date"], y=m["Lost_Units"], name="Lost", marker=dict(color=T.SERIES[7])))
fig.add_trace(go.Bar(x=m["Date"], y=m["Backordered_Units"], name="Backordered (shipped next month)",
                     marker=dict(color=T.SERIES[3])))
fig.update_layout(barmode="stack", height=280, title="Shortfall: lost vs backordered units",
                  xaxis=dict(type="category", nticks=16))
st.plotly_chart(fig, width="stretch")

c1, c2 = st.columns(2)
r = s.groupby("Reason").agg(months=("Date", "size"), lost=("Lost_Units", "sum"),
                            fill=("Fill_Rate_Pct", "mean")).sort_values("lost")
fig = go.Figure(go.Bar(x=r["lost"], y=r.index, orientation="h", marker=dict(color=T.SERIES[7]),
                       customdata=r[["months", "fill"]],
                       hovertemplate="%{y}<br>%{x:,.0f} lost units · %{customdata[0]} months · "
                                     "avg fill %{customdata[1]:.0f}%<extra></extra>"))
fig.update_layout(height=260, title="Lost units by reason", hovermode="closest")
c1.plotly_chart(fig, width="stretch")
fam = s.groupby("Product_Family")["Lost_Units"].sum().sort_values()
fig = go.Figure(go.Bar(x=fam.values, y=fam.index, orientation="h",
                       marker=dict(color=[T.COLOR.get(f) for f in fam.index]),
                       hovertemplate="%{y}: %{x:,.0f} lost units<extra></extra>"))
fig.update_layout(height=260, title="Lost units by family", hovermode="closest")
c2.plotly_chart(fig, width="stretch")
st.caption("The 2021-03 → 2022-09 semiconductor allocation (events calendar EV-019) dominates: Electrical "
           "Assemblies. The forecast window has no supply limits, so the forecast is unconstrained demand.")

st.subheader("Listed stockout months")
st.dataframe(s.sort_values(["Date", "SKU_ID"]), hide_index=True, width="stretch", height=300)
if len(sus):
    st.subheader("Suspected unlisted stockouts")
    st.dataframe(sus[["Date_From", "SKU_ID", "Region", "observed", "expected", "reason"]],
                 hide_index=True, width="stretch", height=250)
