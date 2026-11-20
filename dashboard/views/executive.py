import pandas as pd
import streamlit as st

import charts as CH
import data as D
import theme as T
import ui

h = D.apply(D.history())
f = D.apply(D.forecast())
bt, metrics = D.backtest()
bt = D.apply(bt)
if h.empty and f.empty:
    st.info("No data for this selection.")
    st.stop()

hm = CH.monthly(h, ["Units_Sold", "Demand", "Revenue_USD"])
fm = f.groupby("Date")[["P50", "P10", "P90", "Revenue_Forecast_USD"]].sum().reset_index()
fm = CH.aggregate_band(bt, fm.rename(columns={"Revenue_Forecast_USD": "Revenue"}))
fm["Date"] = pd.to_datetime(fm["Date"])

# ---------------------------------------------------------------- headline
f_units, f_rev = fm["P50"].sum(), fm["Revenue"].sum()
last19 = hm[hm["Date"] > hm["Date"].max() - pd.DateOffset(months=19)]
h_units, h_rev = last19["Demand"].sum(), last19["Revenue_USD"].sum()
chg = lambda a, b: f"<b>{(a / b - 1) * 100:+.1f}%</b> vs previous 19 months" if b else "no history"  # noqa: E731
acc = (f"bias <b>{CH.bias(bt.truth, bt.pred) * 100:+.1f}%</b>; seasonal naive scores "
       f"{CH.wape(bt.truth, bt.pred_seasonal_naive) * 100:.1f}%") if len(bt) else "no backtest history"
ui.kpis([
    ("Forecast demand, Nov 2026 – May 2028", CH.fmt(f_units) + "<small>units</small>", chg(f_units, h_units), True),
    ("Forecast revenue", CH.fmt(f_rev, "$"), chg(f_rev, h_rev)),
    ("Likely range (P10 – P90)", f"{CH.fmt(fm['P10'].sum())} – {CH.fmt(fm['P90'].sum())}",
     f"from {fm['band_method'].iloc[0]}"),
    ("Backtest error (WAPE)", f"{CH.wape(bt.truth, bt.pred) * 100:.1f}%" if len(bt) else "–", acc),
])

# ---------------------------------------------------------------- timeline
measure = st.segmented_control("Measure", ["Units", "Revenue"], default="Units", label_visibility="collapsed")
ui.chart(CH.timeline(hm, fm, "units" if measure != "Revenue" else "revenue", height=420))
ui.note("History is unconstrained demand (requested units where a stockout was recorded); the red sliver "
        "below it is what shipments missed. Revenue forecast = P50 units × list price including the "
        "announced 1-January increases (+4.5% in 2027, +4.0% in 2028).")

# ---------------------------------------------------------------- mix
ui.section("Mix of the forecast window",
           "Share of forecast units by category, and the change in average monthly demand versus the last "
           "12 months.")
h_last = h[h["Date"] >= "2025-11"]
c1, c2, c3 = st.columns([1.15, 1, 0.9], gap="medium")
with c1:
    ui.chart(CH.mix_bars(h_last, f, "Product_Family", "Product family"))
with c2:
    ui.chart(CH.mix_bars(h_last, f, "Region", "Region"))
with c3:
    ui.chart(CH.mix_bars(h_last, f, "Sales_Channel", "Channel"))
    ui.chart(CH.mix_bars(h_last, f, "Powertrain", "Powertrain"))
ui.note("EV-only parts follow the EV adoption index, which flattens in the forecast window; ICE parts "
        "decline slowly. Launches, end-of-life and lost accounts move individual series.")
