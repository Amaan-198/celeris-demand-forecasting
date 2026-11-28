import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import charts as CH
import data as D
import theme as T
import ui
from celeris.evaluation.intervals import aggregate_ratio
from celeris.planning import procurement as PR


@st.cache_data(show_spinner=False)
def ratio_quantiles(version: tuple):
    return PR.ratio_quantiles(D.backtest()[0])


f = D.apply(D.forecast())
if f.empty:
    st.info("No forecast for this selection. Clear a filter to see more series.")
    st.stop()
if f["P50"].sum() <= 0:
    st.info("The selected series have zero forecast demand, so there are no procurement releases to plan.")
    st.stop()
w = D.window()
c1, c2, _ = st.columns([1.2, 1.2, 1], gap="large")
level = c1.select_slider(
    "Service level",
    options=list(PR.LEVELS),
    value=0.9,
    format_func=lambda v: f"P{int(v * 100)}",
    help="The plan covers demand in this share of months, judged on past forecast errors.",
)
lead = c2.slider("Supplier lead time (months)", 0, 6, 2)

q = ratio_quantiles(D.version("backtest_rows"))
s = PR.plan(f, q, level, lead)
ui.summary(
    f"Plan <b>{CH.fmt(s['plan'].sum())} units</b> to <b>P{int(level * 100)}</b>, "
    f"including <b>{CH.fmt(s['buffer'].sum())}</b> above expected demand. "
    + (
        f"Release orders <b>{lead} months</b> before delivery and expedite the overdue releases."
        if lead
        else "Release orders in the delivery month; no releases are overdue."
    )
)
ui.kpis(
    [
        dict(
            label=f"Planned units, {w.months} months",
            value=CH.fmt(s["plan"].sum()) + "<small>units</small>",
            delta=f"{s['plan'].sum() / s['P50'].sum() - 1:+.1%} vs expected demand",
            sub=f"to P{int(level * 100)}",
            lead=True,
        ),
        (
            "Buffer above expected demand",
            CH.fmt(s["buffer"].sum()),
            f"<b>{s['buffer'].sum() / s['P50'].sum():+.1%}</b> on top of P50",
        ),
        ("Plan value at selling price", CH.fmt(s["plan_value"].sum(), "$"), "list prices incl. announced increases"),
        ("SKUs planned", f"{s.loc[s['plan'] > 0, 'SKU_ID'].nunique():,}", "regions and customers pooled"),
    ]
)
r_total = aggregate_ratio(D.apply(D.backtest()[0]), level)
if r_total is not None:
    ui.note(
        f"The plan applies P{int(level * 100)} to each SKU's monthly demand. The P{int(level * 100)} of total "
        f"demand, estimated separately from aggregate backtest errors, is {CH.fmt(f['P50'].sum() * r_total)} units. "
        "These need not match: SKU errors can offset in a total, but stock must cover each SKU on its own."
    )

m = s.groupby("release")[["P50", "buffer"]].sum().reset_index()
late = (m["release"] < w.start).to_numpy()
ui.section(
    f"{int(late.sum())} release months are overdue at the planning date",
    f"{T.span('Expected demand', T.FORECAST)} plus a light-blue buffer to P{int(level * 100)}; "
    + ("amber frames mark orders to expedite." if late.any() else "no orders need expediting at this lead time."),
)
fig = go.Figure()
fig.add_trace(
    go.Bar(
        x=m["release"],
        y=m["P50"],
        name="Expected demand (P50)",
        marker=dict(color=T.FORECAST),
        hovertemplate="%{x}: %{y:,.0f} units<extra>expected</extra>",
    )
)
fig.add_trace(
    go.Bar(
        x=m["release"],
        y=m["buffer"],
        name=f"Buffer to P{int(level * 100)}",
        marker=dict(color=T.SOFT),
        hovertemplate="%{x}: %{y:,.0f} units<extra>buffer</extra>",
    )
)
for i in np.flatnonzero(late):  # amber frame = late release, expedite
    fig.add_shape(
        type="rect",
        x0=i - 0.46,
        x1=i + 0.46,
        y0=0,
        y1=m["P50"].iloc[i] + m["buffer"].iloc[i],
        line=dict(color=T.AMBER, width=2.5),
        fillcolor="rgba(0,0,0,0)",
        layer="above",
    )
if late.any():
    CH.callout(
        fig,
        x=(late.sum() - 1) / 2,
        y=(m["P50"] + m["buffer"])[late].max(),
        text="Overdue: expedite these releases",
        ax=20,
        ay=-35,
        color=T.AMBER,
    )
fig.update_layout(
    barmode="stack",
    height=360,
    title=f"Purchase releases by month ({lead} months before delivery)",
    xaxis=dict(
        type="category",
        showspikes=False,
        tickmode="array",
        tickvals=m["release"].iloc[::2],
        ticktext=[w.label(x) for x in m["release"].iloc[::2]],
    ),
    legend=dict(traceorder="normal"),
    showlegend=False,
    bargap=0.2,
)
ui.chart(fig)
ui.source("Source: procurement plan from detailed P50 and SKU-level backtest errors; dates are release months.")
if late.any():
    n_late = int(late.sum())
    ui.note(
        f"With a {lead}-month lead time, orders for the first {n_late} forecast month{'s' * (n_late > 1)} "
        f"should already have been placed before the planning date ({w.label()}). Framed bars are late "
        "releases to expedite."
    )

ui.section("Plan by SKU: units to release per month, largest SKUs first")
top_n = st.number_input("SKUs shown", 10, 600, 25, step=5, width=180)
piv = s.pivot_table(index=["SKU_ID", "Product_Family"], columns="release", values="plan", aggfunc="sum").fillna(0)
piv.insert(0, "total", piv.sum(axis=1))
piv = piv.sort_values("total", ascending=False).head(int(top_n)).round(0).reset_index()
ui.table(
    piv,
    12,
    column_config={
        "SKU_ID": st.column_config.TextColumn("SKU", pinned=True, width=80),
        "Product_Family": st.column_config.TextColumn("family", pinned=True, width=180),
        "total": st.column_config.NumberColumn("total", format="localized", pinned=True),
        **{
            c: st.column_config.NumberColumn(pd.Period(c, "M").strftime("%b %Y"), format="localized")
            for c in piv.columns[3:]
        },  # same month style as the chart; the CSV keeps YYYY-MM
    },
)
st.download_button("Download the full plan (CSV)", s.to_csv(index=False).encode(), "procurement_plan.csv", "text/csv")
ui.note("Buffer from backtest errors at SKU × month; pooling regions makes it tighter than summed P90s.")
ui.method(
    f"Plan = P50 × the chosen quantile of actual ÷ forecast at SKU × month level in the backtest, by forecast "
    f"size ({PR.multiplier_text(q, level)}). The release month is the delivery month minus the lead time."
)
