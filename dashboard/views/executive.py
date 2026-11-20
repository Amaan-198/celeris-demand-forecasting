import pandas as pd
import streamlit as st

import charts as CH
import data as D
import ui
from celeris.analysis import findings as FD
from celeris.evaluation.backtest import bias, wape
from celeris.evaluation.intervals import aggregate_band
from celeris.planning import exceptions as EX

w = D.window()
h = D.apply(D.history())
f = D.apply(D.forecast())
bt = D.apply(D.backtest()[0])
if h.empty and f.empty:
    st.info("No data for this selection. Clear a filter to see more series.")
    st.stop()

hm = CH.monthly(h, ["Units_Sold", "Demand", "Revenue_USD"])
fm = f.groupby("Date")[["P50", "P10", "P90", "Revenue_Forecast_USD"]].sum().reset_index()
fm = aggregate_band(bt, fm.rename(columns={"Revenue_Forecast_USD": "Revenue"}))
fm["Date"] = pd.to_datetime(fm["Date"])

# ---------------------------------------------------------------- headline
f_units, f_rev = fm["P50"].sum(), fm["Revenue"].sum()
prev = hm[hm["Date"] > hm["Date"].max() - pd.DateOffset(months=w.months)]
chg = lambda a, b: f"<b>{(a / b - 1) * 100:+.1f}%</b> vs the previous {w.months} months" if b else "no history"  # noqa: E731
ui.kpis(
    [
        (
            f"Forecast demand, {w.label()} – {w.label(w.end)}",
            CH.fmt(f_units) + "<small>units</small>",
            chg(f_units, prev["Demand"].sum()),
            True,
        ),
        ("Forecast revenue", CH.fmt(f_rev, "$"), chg(f_rev, prev["Revenue_USD"].sum())),
        (
            "Likely range (P10 – P90)",
            f"{CH.fmt(fm['P10'].sum())} – {CH.fmt(fm['P90'].sum())}",
            f"from {fm['band_method'].iloc[0]}",
        ),
        (
            "Backtest error (WAPE)",
            f"{wape(bt.truth, bt.pred):.1%}" if len(bt) else "–",
            f"bias <b>{bias(bt.truth, bt.pred):+.1%}</b>; repeating last year scores "
            f"{wape(bt.truth, bt.pred_seasonal_naive):.1%}"
            if len(bt)
            else "no backtest history",
        ),
    ]
)

measure = st.segmented_control("Measure", ["Units", "Revenue"], default="Units", label_visibility="collapsed")
ui.chart(CH.timeline(hm, fm, "revenue" if measure == "Revenue" else "units", height=400))
ui.note(
    "History is unconstrained demand: requested units where a stockout was recorded (the red sliver is what "
    "shipments missed). Revenue = P50 units × list price with the announced 1-January increases."
)

# ---------------------------------------------------------------- findings
_, ex = EX.exception_list(h, f, D.apply(D.register()), w)
card = D.model_card()
price = f_rev / f_units if f_units else 0.0
items = [
    x
    for x in [
        FD.error_avoided(bt, price),
        FD.prebuy(card["prebuy_log_per_pct"], w),
        FD.ev_shift(h, f, w),
        FD.customer_events(f, D.events()),
        FD.hidden_demand(D.apply(D.stockouts_with_meta())),
        FD.review_list(len(ex), f.groupby(["SKU_ID", "Region"]).ngroups, ex["at_stake"].sum()),
    ]
    if x is not None
]
if items:
    scope = "the selected series" if any(D.active_filters().values()) else "all series"
    ui.section("Key findings", f"Computed for {scope}. Each links to the page with the evidence.")
    ui.findings(items)

# ---------------------------------------------------------------- mix
ui.section(
    "Where the forecast volume is",
    "Share of forecast units, and the change in average monthly demand versus the last 12 months.",
)
lo, hi = w.recent(12)
h_last = h[h["Date"].between(lo, hi)]
c1, c2, c3 = st.columns([1.15, 1, 0.9], gap="medium")
with c1:
    ui.chart(CH.mix_bars(h_last, f, "Product_Family", "Product family"))
with c2:
    ui.chart(CH.mix_bars(h_last, f, "Region", "Region"))
with c3:
    ui.chart(CH.mix_bars(h_last, f, "Sales_Channel", "Channel"))
    ui.chart(CH.mix_bars(h_last, f, "Powertrain", "Powertrain"))
