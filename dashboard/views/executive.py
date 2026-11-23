import pandas as pd
import streamlit as st

import charts as CH
import data as D
import ui
from celeris.analysis import findings as FD
from celeris.evaluation.backtest import bias, wape
from celeris.evaluation.intervals import aggregate_band
from celeris.planning import exceptions as EX

FAMILY_SHORT = {
    "Brake & Safety Systems": "Brake & Safety",
    "Chassis & Structural": "Chassis",
    "Electrical Assemblies": "Electrical",
    "Hydraulic Systems": "Hydraulic",
    "Powertrain Components": "Powertrain",
    "Precision Machined Parts": "Precision",
    "Thermal Management": "Thermal",
}
REGION_SHORT = {"North America": "N. America", "Middle East & Africa": "ME & Africa", "Latin America": "Latin Am."}

w = D.window()
h = D.apply(D.history())
f = D.apply(D.forecast())
bt = D.apply(D.backtest()[0])
if h.empty and f.empty:
    st.info("No data for this selection. Clear a filter to see more series.")
    st.stop()
if f.empty:  # e.g. a SKU replaced before the forecast window: history only
    st.info("No forecast for this selection: these series ended before the forecast window.")
    ui.chart(CH.timeline(CH.monthly(h, ["Units_Sold", "Demand", "Revenue_USD"]), pd.DataFrame(), "units", height=400))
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
    "History is requested demand: the red sliver is what stockouts kept from shipping. Revenue = P50 units × "
    "list price, including the announced 1-January increases."
)

# ---------------------------------------------------------------- findings
_, ex = EX.exception_list(h, f, D.apply(D.register()), w)
ev = D.events()
found = [
    x
    for x in [
        FD.ordering_cycles(h),
        FD.shutdowns(h, ev),
        FD.hidden_demand(D.apply(D.stockouts_with_meta())),
    ]
    if x is not None
]
means = [
    x
    for x in [
        FD.error_avoided(bt),
        FD.ev_shift(h, f, w),
        FD.customer_events(f, ev),
        FD.review_list(len(ex), f.groupby(["SKU_ID", "Region"]).ngroups, ex["at_stake"].sum()),
    ]
    if x is not None
]
if found:
    ui.section("What the data hides")
    ui.findings(found, key="found")
if means:
    ui.section(f"What it means for the next {w.months} months")
    ui.findings(means, key="means")

# ---------------------------------------------------------------- mix
lo, hi = w.recent(12)
h_last = h[h["Date"].between(lo, hi)]
dims = [
    ("Product_Family", "Family", FAMILY_SHORT),
    ("Region", "Region", REGION_SHORT),
    ("Sales_Channel", "Channel", {"Tier-1 Distributor": "Tier-1 Dist."}),
    ("Powertrain", "Powertrain", {}),
]
mover = FD.biggest_mover(h_last, f, [d for d, _, _ in dims])
ui.section(
    "Where the forecast volume is"
    + (
        f": the biggest mover is {mover[0]}, {mover[1]:+.0%} in monthly demand against the last 12 months"
        if mover
        else ""
    ),
    "Blue bars: average monthly units in the forecast window; black ticks: the last 12 months; the label is the "
    "change. Each panel has its own scale. Hover a bar for its share of the forecast.",
)
ui.chart(CH.mix_change(h_last, f, dims))
