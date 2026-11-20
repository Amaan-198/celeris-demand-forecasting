import pandas as pd
import streamlit as st

import charts as CH
import data as D

st.title("Executive overview")
st.markdown(f"<div class='cap'>{D.filter_caption()}</div>", unsafe_allow_html=True)

h = D.apply(D.history())
f = D.apply(D.forecast())
bt, _ = D.backtest()
bt = D.apply(bt)
if h.empty and f.empty:
    st.info("No data for this filter.")
    st.stop()

hm = CH.monthly(h, ["Units_Sold", "Demand", "Revenue_USD"])
fm = f.groupby("Date")[["P50", "P10", "P90", "Revenue_Forecast_USD"]].sum().reset_index()
fm = CH.aggregate_band(bt, fm.rename(columns={"Revenue_Forecast_USD": "Revenue"}))
fm["Date"] = pd.to_datetime(fm["Date"])

# ---------------------------------------------------------------- headline KPIs
f_units, f_rev = fm["P50"].sum(), fm["Revenue"].sum()
last19 = hm[hm["Date"] > hm["Date"].max() - pd.DateOffset(months=19)]
h_units, h_rev = last19["Demand"].sum(), last19["Revenue_USD"].sum()
k = st.columns(4)
k[0].metric("19-month forecast (units, P50)", CH.fmt(f_units),
            f"{(f_units / h_units - 1) * 100:+.1f}% vs last 19 months" if h_units else None)
k[1].metric("19-month forecast revenue", CH.fmt(f_rev, "$"),
            f"{(f_rev / h_rev - 1) * 100:+.1f}% vs last 19 months" if h_rev else None)
k[2].metric("Range (P10 – P90, units)", f"{CH.fmt(fm['P10'].sum())} – {CH.fmt(fm['P90'].sum())}",
            help="Aggregate range from backtest errors at this filter level "
                 f"({fm['band_method'].iloc[0]}).")
if len(bt):
    k[3].metric("Backtest WAPE (19-month horizon)", f"{CH.wape(bt.truth, bt.pred):.1%}",
                f"bias {CH.bias(bt.truth, bt.pred):+.1%}", delta_color="off",
                help="Rolling-origin backtest: 4 October origins (2022-2025), forecasting 19 months "
                     "ahead, scored against unconstrained demand.")
else:
    k[3].metric("Backtest WAPE", "–", help="No backtest history for this selection (new series).")

# ---------------------------------------------------------------- timelines
st.plotly_chart(CH.timeline(hm, fm, "units", "Units: history → forecast"), width="stretch")
st.plotly_chart(CH.timeline(hm, fm, "revenue", "Revenue (USD): history → forecast", height=300),
                width="stretch")
st.caption("Grey = shipped history; dotted = unconstrained demand where stockouts were corrected; "
           "blue = P50 forecast with its P10–P90 range. Revenue forecast = P50 units × list price "
           "with the announced 1-January increases (+4.5% 2027, +4.0% 2028).")

# ---------------------------------------------------------------- mix
st.subheader("Mix: last 12 months vs forecast window")
hh = h[h["Date"] > (pd.to_datetime(h["Date"]).max() - pd.DateOffset(months=12)).strftime("%Y-%m")]
mix = pd.concat([hh.assign(period="Last 12 months", value=hh["Demand"]),
                 f.assign(period="Forecast 19 months", value=f["P50"])])
c = st.columns(3)
for col, by, name in zip(c, ["Product_Family", "Region", "Sales_Channel"], ["family", "region", "channel"]):
    col.plotly_chart(CH.stacked_share(mix, by, "value", f"By {name}", height=260),
                     width="stretch")

# ---------------------------------------------------------------- what changes
st.subheader("What moves in the forecast window")
g = []
for by in ["Product_Family", "Region", "Powertrain"]:
    a = hh.groupby(by)["Demand"].sum() / 12
    b = f.groupby(by)["P50"].sum() / 19
    d = pd.DataFrame({"monthly now": a, "monthly forecast": b}).dropna()
    d["change"] = d["monthly forecast"] / d["monthly now"] - 1
    d.index = [f"{by.replace('_', ' ').replace('Product ', '')}: {i}" for i in d.index]
    g.append(d)
g = pd.concat(g).sort_values("change")
st.dataframe(g.style.format({"monthly now": "{:,.0f}", "monthly forecast": "{:,.0f}", "change": "{:+.1%}"})
             .background_gradient(subset=["change"], cmap="RdBu", vmin=-0.3, vmax=0.3),
             width="stretch", height=min(38 * len(g) + 40, 520))
st.caption("Average monthly demand: last 12 months vs the 19-month forecast. EV parts grow with the EV "
           "adoption index; ICE parts decline slowly; launches/EOLs and lost accounts shift SKUs.")
