import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import charts as CH
import data as D
import theme as T
import ui

s = D.stockouts().copy()
sk = D.sku_master().set_index("SKU_ID")
s["Product_Family"] = s["SKU_ID"].map(sk["Product_Family"])
meta = D.history().drop_duplicates(["SKU_ID", "Region"], keep="last").set_index(["SKU_ID", "Region"])
s = s.join(meta[["Customer_Name", "Sales_Channel"]], on=["SKU_ID", "Region"])
s = D.apply(s)
reg = D.apply(D.register())
sus = reg[reg["type"] == "stockout_suspected"]
if s.empty:
    st.info("No recorded stockouts for this selection.")
    st.stop()

req = s["Requested_Units"].sum() + s["Carried_In_Units"].sum()
ui.kpis([
    ("Stockout months recorded", f"{len(s):,}", f"plus <b>{len(sus)}</b> suspected but unrecorded"),
    ("Fill rate in those months", f"{s['Shipped_Units'].sum() / req:.1%}", "shipped ÷ (requested + carried in)", True),
    ("Units never shipped", CH.fmt(s["Lost_Units"].sum()), f"{s['Lost_Units'].sum() / req:.1%} of what was asked for"),
    ("Units back-ordered", CH.fmt(s["Backordered_Units"].sum()), "shipped a month late"),
])

m = s.groupby("Date")[["Requested_Units", "Shipped_Units", "Lost_Units", "Backordered_Units"]].sum().reset_index()
m["dt"] = pd.to_datetime(m["Date"])
ui.section("Requested against shipped", "Only months with a recorded stockout. The gap is demand the "
                                        "shipments do not show; the forecast is trained on the requested line.")
fig = go.Figure()
fig.add_trace(go.Scatter(x=m["dt"], y=m["Shipped_Units"], name="Shipped", mode="lines",
                         line=dict(color=T.HISTORY, width=1.6), hovertemplate="%{y:,.0f} shipped<extra></extra>"))
fig.add_trace(go.Scatter(x=m["dt"], y=m["Requested_Units"], name="Requested", mode="lines", fill="tonexty",
                         fillcolor="rgba(214,69,65,0.18)", line=dict(color=T.STATUS["critical"], width=1.6),
                         hovertemplate="%{y:,.0f} requested<extra></extra>"))
fig.add_vrect(x0="2021-03-01", x1="2022-09-30", fillcolor=T.GRID, opacity=0.7, line_width=0, layer="below")
fig.add_annotation(x="2021-03-01", y=1, yref="paper", text="Semiconductor allocation, Mar 2021 – Sep 2022", showarrow=False,
                   xanchor="left", yanchor="top", xshift=4, font=dict(size=11, color=T.INK2))
fig.update_layout(height=340, yaxis=dict(rangemode="tozero"))
ui.chart(fig)

c1, c2 = st.columns(2, gap="large")
with c1:
    r = s.groupby("Reason").agg(months=("Date", "size"), lost=("Lost_Units", "sum"), bo=("Backordered_Units", "sum")) \
        .sort_values("lost")
    fig = go.Figure()
    fig.add_trace(go.Bar(x=r["lost"], y=r.index, orientation="h", name="Lost", marker=dict(color=T.STATUS["critical"]),
                         customdata=r["months"], hovertemplate="%{y}<br>%{x:,.0f} lost units in %{customdata} "
                                                               "months<extra></extra>"))
    fig.add_trace(go.Bar(x=r["bo"], y=r.index, orientation="h", name="Back-ordered", marker=dict(color=T.SOFT),
                         hovertemplate="%{y}<br>%{x:,.0f} back-ordered units<extra></extra>"))
    fig.update_layout(title="Shortfall by cause", barmode="stack", height=280, hovermode="closest",
                      yaxis=dict(ticksuffix="  "), legend=dict(traceorder="normal"))
    ui.chart(fig)
with c2:
    fam = s.groupby("Product_Family")["Lost_Units"].sum()
    ui.chart(CH.ranked_bars(fam, "Lost units by family", text=[CH.fmt(v) for v in fam.sort_values()],
                            hover="%{y}: %{x:,.0f} lost units"))
ui.note("The forecast window has no supply limits, so the forecast is unconstrained demand: what customers "
        "will request, not what can be shipped.")

ui.section("Recorded stockout months",
           f"{int((s['Requested_Units'] + s['Carried_In_Units'] == 0).sum()):,} records fall in months with nothing "
           "requested (off-cycle months of non-monthly buyers); they have no fill rate.")
tab = s.sort_values(["Date", "SKU_ID"]).drop(columns=["Customer_Name", "Sales_Channel", "Fill_Rate_Pct"])
asked = tab["Requested_Units"] + tab["Carried_In_Units"]
tab.insert(tab.columns.get_loc("Lost_Units") + 1, "fill", 100 * tab["Shipped_Units"] / asked.where(asked > 0))
num = lambda label: st.column_config.NumberColumn(label, format="localized")  # noqa: E731
ui.table(tab, 10,
             column_config={"Date": "month", "SKU_ID": "SKU", "Region": "region", "Product_Family": "family",
                            "Requested_Units": num("requested"), "Carried_In_Units": num("carried in"),
                            "Shipped_Units": num("shipped"), "Backordered_Units": num("back-ordered"),
                            "Lost_Units": num("lost"), "Stockout_Days": num("days out"), "Reason": "reason",
                            "fill": st.column_config.ProgressColumn("fill rate", format="%.0f%%",
                                                                    min_value=0, max_value=100)})
if len(sus):
    ui.section("Suspected, not recorded", "A shortfall followed by a catch-up the next month during a supply "
                                          "constraint, but missing from the stockout file (which is known to be "
                                          "incomplete).")
    ui.table(sus[["Date_From", "SKU_ID", "Region", "Customer_Name", "observed", "expected", "reason"]], 8,
                 column_config={"Date_From": "month", "SKU_ID": "SKU", "Region": "region",
                                "Customer_Name": "customer",
                                "observed": st.column_config.NumberColumn("shipped", format="%.0f"),
                                "expected": st.column_config.NumberColumn("usual level", format="%.0f"),
                                "reason": st.column_config.TextColumn("reason", width="large")})
