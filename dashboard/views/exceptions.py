import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import data as D
import theme as T
import ui

h = D.apply(D.history())
f = D.apply(D.forecast())
reg = D.apply(D.register())
key = ["SKU_ID", "Region"]

run = h[h["Date"] >= "2025-11"].groupby(key)["Demand"].mean()   # months on record (new SKUs have fewer)
fc = f.groupby(key).agg(fc=("P50", "sum"), customer=("Customer_Name", "first"), channel=("Sales_Channel", "first"),
                        family=("Product_Family", "first"), lost=("lost_account", "any"), new=("new_series", "any"),
                        eol=("after_eol", "any"), event=("customer_event", "any"))
fc["fc_month"] = fc["fc"] / 19
x = fc.join(run.rename("run_rate"))
x["change"] = x["fc_month"] / x["run_rate"] - 1
recent_cycle = reg[(reg["type"] == "ordering_cycle_change") & (reg["Date_From"] >= "2026-05")].set_index(key).index
switch = reg[(reg["type"] == "customer_switch") & (reg["Date_From"] >= "2025-11")].set_index(key).index
oneoff = reg[(reg["type"] == "one_off_order") & (reg["Date_From"] >= "2025-11")].groupby(key).size()

RULES = {
    "Lost account, forecast set to zero": x["lost"],
    "New launch without history": x["new"],
    "End of life in the window": x["eol"],
    "Customer event in the window": x["event"],
    "Ordering cycle changed in the last 6 months": x.index.isin(recent_cycle),
    "Customer changed in the last 12 months": x.index.isin(switch),
    "One-off order in the last 12 months": x.index.isin(oneoff.index),
    "Forecast at least 30% above recent demand": (x["change"] >= 0.3) & ~x["new"],
    "Forecast at least 30% below recent demand": (x["change"] <= -0.3) & ~x["lost"] & ~x["eol"],
}
flags = pd.DataFrame({k: np.asarray(v, bool) for k, v in RULES.items()}, index=x.index)
x["reasons"] = flags.apply(lambda r: "; ".join(c for c in flags.columns if r[c]), axis=1)
x["at_stake"] = (x["fc"] - x["run_rate"].fillna(0) * 19).abs()
ex = x[flags.any(axis=1)].sort_values("at_stake", ascending=False)

ui.kpis([
    ("Series to review", f"{len(ex):,}", f"of {len(x):,} in this selection", True),
    ("Units at stake", f"{ex['at_stake'].sum():,.0f}", "|forecast − recent run-rate| over 19 months"),
    ("Lost accounts", f"{int(flags.iloc[:, 0].sum())}", "forecast set to zero"),
    ("Large moves", f"{int((flags.iloc[:, -2] | flags.iloc[:, -1]).sum())}", "forecast ±30% vs the last 12 months"),
])

cnt = flags.loc[ex.index].sum().sort_values()
cnt = cnt[cnt > 0]
fig = go.Figure(go.Bar(x=cnt.values, y=cnt.index, orientation="h", marker=dict(color=T.AMBER),
                       text=[f"{v:,}" for v in cnt.values], textposition="outside", cliponaxis=False,
                       hovertemplate="%{y}: %{x:,} series<extra></extra>"))
fig.update_layout(title="Why series are flagged", height=60 + 30 * len(cnt), hovermode="closest",
                  xaxis=dict(visible=False, range=[0, cnt.max() * 1.15]), yaxis=dict(ticksuffix="  "))
ui.chart(fig)

pick = st.pills("Filter by reason", list(cnt.index[::-1]), selection_mode="multi")
view = ex if not pick else ex[flags.loc[ex.index, pick].any(axis=1)]
out = view.reset_index()[["SKU_ID", "Region", "customer", "channel", "family", "run_rate", "fc_month", "change",
                          "at_stake", "reasons"]]
st.dataframe(out, hide_index=True, width="stretch", height=480,
             column_config={"SKU_ID": "SKU", "Region": "region",
                            "run_rate": st.column_config.NumberColumn("monthly, last 12 months", format="%.1f"),
                            "fc_month": st.column_config.NumberColumn("monthly, forecast", format="%.1f"),
                            "change": st.column_config.NumberColumn("change", format="percent"),
                            "at_stake": st.column_config.NumberColumn("units at stake", format="%d"),
                            "reasons": st.column_config.TextColumn("why", width="large")})
st.download_button("Download the list (CSV)", out.to_csv(index=False).encode(), "planner_exceptions.csv", "text/csv")
