import pandas as pd
import streamlit as st

import charts as CH
import data as D
import theme as T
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
pct = lambda a, b: f"{(a / b - 1) * 100:+.1f}%" if b else ""  # noqa: E731
vs = f" vs the previous {w.months} months"
ui.summary(
    f"Customers are expected to need <b>{CH.fmt(f_units)} units</b> from {w.label()} to {w.label(w.end)}, "
    + (f"<b>{pct(f_units, prev['Demand'].sum())}</b> on the previous {w.months} months, " if len(prev) else "")
    + f"likely between {CH.fmt(fm['P10'].sum())} and {CH.fmt(fm['P90'].sum())}."
)
hist_months = prev["Demand"].tolist()
cards = [
    dict(
        label=f"Forecast demand, next {w.months} months",  # one line, like the other cards; dates are in the summary
        value=CH.fmt(f_units) + "<small>units</small>",
        delta=(pct(f_units, prev["Demand"].sum()) + vs) if len(prev) else "",
        sub="P50: the middle forecast, as likely to be above as below",
        lead=True,
        spark=ui.spark(hist_months + fm["P50"].tolist(), [False] * len(hist_months) + [True] * len(fm)),
    ),
    dict(
        label="Forecast revenue",
        value=CH.fmt(f_rev, "$"),
        delta=(pct(f_rev, prev["Revenue_USD"].sum()) + vs) if len(prev) else "",
        sub="P50 units × list price, with the announced January increases",
    ),
    dict(
        label="Likely range (P10 – P90)",
        value=f"{CH.fmt(fm['P10'].sum())} – {CH.fmt(fm['P90'].sum())}",
        sub="8 in 10 outcomes fall in this range, judged on past forecast errors of the same total",
    ),
]
if len(bt):
    e, en = wape(bt.truth, bt.pred), wape(bt.truth, bt.pred_seasonal_naive)
    cards.append(
        dict(
            label="Backtest error (WAPE)",
            value=f"{e:.1%}",
            delta=f"{(e - en) * 100:+.1f} pts vs repeating last year ({en:.1%})",
            sub=f"WAPE: the average miss as a share of demand, on past years replayed; bias <b>"
            f"{bias(bt.truth, bt.pred):+.1%}</b> (negative means the forecast runs low)",
        )
    )
ui.kpis(cards)

measure = st.segmented_control("Measure", ["Units", "Revenue"], default="Units", label_visibility="collapsed")
units = measure != "Revenue"
fig = CH.timeline(hm, fm, "units" if units else "revenue", height=420)
if units:  # the moments that explain the line (G3), placed on the selection's own values
    hd = hm.set_index("Date")["Demand"]

    def at(month: str):
        t = pd.Timestamp(month)
        return (t, float(hd[t])) if t in hd.index else None

    covid = hd[(hd.index >= "2020-03-01") & (hd.index <= "2020-06-01")]
    if len(covid) and covid.min() < 0.8 * hd[(hd.index >= "2019-01-01") & (hd.index < "2020-03-01")].mean():
        CH.callout(fig, covid.idxmin(), covid.min(), "COVID-19 lockdowns", ax=30, ay=24)
    gap = (hm.set_index("Date")["Demand"] - hm.set_index("Date")["Units_Sold"]).fillna(0)
    if gap.max() > 0.03 * hd.mean():
        t = gap.idxmax()
        CH.callout(fig, t, hd[t], "stockouts: red is demand<br>that could not be shipped", ax=-60, ay=-70)
    winters = D.discoveries()["winters"]
    winters = winters[~winters["forecast"]]
    early = winters.loc[(winters["dec"] - winters["jan"]).idxmax()]
    pre_month = pd.Timestamp(int(early["year"]) - 1, 12, 1)
    pre = at(str(pre_month.date()))
    if pre:
        CH.callout(
            fig,
            pre[0],
            pre[1],
            f"{pre_month:%b %Y}: early orders<br>before a {early['increase']:g}% price rise",
            ax=10,
            ay=-60,
        )
    ev_rows = f[f["customer_event"]]
    if len(ev_rows):
        t = pd.Timestamp(sorted(ev_rows["Date"].unique())[0])
        row = fm.set_index("Date").loc[t]
        cust = ev_rows["Customer_Name"].iloc[0].split()[0]
        # text below the whole P10–P90 band (in data units, so it clears the band at any filter and height),
        # with the leader line up to the P50 line
        below = float(fm["P10"].min()) - 0.06 * float(fm["P90"].max())
        CH.callout(fig, t, float(row["P50"]), f"{cust} retooling", ax=-10, ay=max(below, 0), ayref="y", yanchor="top")
    last = fm.iloc[-1]
    CH.end_label(fig, last["Date"], last["P50"], f"<b>{CH.fmt(last['P50'])}</b>", T.FORECAST)
    fig.update_layout(margin=dict(r=56))
else:
    last = fm.iloc[-1]
    CH.end_label(fig, last["Date"], last["Revenue"], CH.fmt(last["Revenue"], "$"), T.FORECAST)
    fig.update_layout(showlegend=False, margin=dict(r=105))
    start = hm["Date"].min() if len(hm) else fm["Date"].min()
    fig.update_xaxes(range=[start - pd.Timedelta(days=15), last["Date"] + pd.Timedelta(days=15)])
ui.chart(fig)
ui.source(
    "History is what customers requested (unshipped demand in red). Blue: the forecast (P50) with its P10–P90 "
    "range; hatched: the forecast window."
    if units
    else "Grey: historical revenue. Blue: forecast revenue = P50 units × list price, including the announced January "
    "increases. Hatched: the forecast window."
)

# ---------------------------------------------------------------- findings
_, ex = EX.exception_list(h, f, D.apply(D.register()), w)
ev = D.events()
found = [
    x
    for x in [
        FD.ordering_cycles(h),
        FD.hidden_demand(D.apply(D.stockouts_with_meta())),
        FD.lost_accounts(f, D.story()["losses"]["warning"]),
        FD.shutdowns(h, ev),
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
    f"Bars: average monthly units in the forecast window; blue: a panel's largest change, where it is at least "
    f"{CH.MOVER_MIN:.0%}; ticks: the "
    "last 12 months; the label is the change. Each panel has its own scale.",
)
ui.chart(CH.mix_change(h_last, f, dims))
