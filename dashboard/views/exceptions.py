import numpy as np
import pandas as pd
import streamlit as st

import data as D

st.title("Planner exceptions")
st.markdown("<div class='cap'>Series where the forecast departs from recent history or rests on a "
            "judgement the planner should confirm. Sorted by units at stake.</div>", unsafe_allow_html=True)

h = D.apply(D.history())
f = D.apply(D.forecast())
reg = D.apply(D.register())
key = ["SKU_ID", "Region"]

run = h[h["Date"] >= "2025-11"].groupby(key)["Demand"].sum() / 12
fc = f.groupby(key).agg(fc=("P50", "sum"), customer=("Customer_Name", "first"), channel=("Sales_Channel", "first"),
                        family=("Product_Family", "first"), lost=("lost_account", "any"), new=("new_series", "any"),
                        eol=("after_eol", "any"), event=("customer_event", "any"), regime=("regime", "first"))
fc["fc_month"] = fc["fc"] / 19
x = fc.join(run.rename("run_rate"))
x["change"] = x["fc_month"] / x["run_rate"] - 1
recent_cycle = reg[(reg["type"] == "ordering_cycle_change") & (reg["Date_From"] >= "2026-05")] \
    .set_index(key).index
switch = reg[(reg["type"] == "customer_switch") & (reg["Date_From"] >= "2025-11")].set_index(key).index
oneoff = reg[(reg["type"] == "one_off_order") & (reg["Date_From"] >= "2025-11")].groupby(key).size()

rules = {
    "Lost account → forecast 0": x["lost"],
    "New launch, no history": x["new"],
    "EOL phase-out in window": x["eol"],
    "Customer event in window": x["event"],
    "Ordering cycle changed in last 6 months": x.index.isin(recent_cycle),
    "Customer switched in last 12 months": x.index.isin(switch),
    "One-off order in last 12 months": x.index.isin(oneoff.index),
    "Forecast ≥ 30% above run-rate": (x["change"] >= 0.3) & ~x["new"],
    "Forecast ≥ 30% below run-rate": (x["change"] <= -0.3) & ~x["lost"] & ~x["eol"],
}
flags = pd.DataFrame({k: np.asarray(v, bool) for k, v in rules.items()}, index=x.index)
x["reasons"] = flags.apply(lambda r: " · ".join(c for c in flags.columns if r[c]), axis=1)
x["at_stake"] = (x["fc"] - x["run_rate"].fillna(0) * 19).abs()
ex = x[flags.any(axis=1)].sort_values("at_stake", ascending=False)

k = st.columns(4)
k[0].metric("Series flagged", f"{len(ex):,}", f"of {len(x):,}", delta_color="off")
k[1].metric("Units at stake (19 months)", f"{ex['at_stake'].sum():,.0f}")
k[2].metric("Lost accounts", f"{int(flags['Lost account → forecast 0'].sum())}")
k[3].metric("Big moves (±30%)", f"{int((flags.iloc[:, -2] | flags.iloc[:, -1]).sum())}")

pick = st.multiselect("Show reasons", list(rules), default=[])
view = ex if not pick else ex[flags.loc[ex.index, pick].any(axis=1)]
out = view.reset_index()[["SKU_ID", "Region", "customer", "channel", "family", "run_rate", "fc_month", "change",
                          "at_stake", "reasons"]]
st.dataframe(out.style.format({"run_rate": "{:,.1f}", "fc_month": "{:,.1f}", "change": "{:+.0%}",
                               "at_stake": "{:,.0f}"}, na_rep="–"),
             hide_index=True, width="stretch", height=520,
             column_config={"run_rate": "monthly last 12m", "fc_month": "monthly forecast",
                            "at_stake": "units at stake"})
st.download_button("Download exceptions (CSV)", out.to_csv(index=False).encode(), "planner_exceptions.csv",
                   "text/csv")
