import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import data as D
import theme as T
import ui
from celeris.analysis import anomalies as AN

reg = D.apply(D.register())
h = D.apply(D.history())

CAT = {
    "data_error": ("Data error, fixed", T.AMBER, "x"),
    "real_event": ("Real event, modelled", T.HISTORY, "circle"),
    "statistical": ("Outlier, kept", T.INK, "diamond"),
    "master_data": ("Master-data conflict", T.AMBER, "square"),
}
NICE = lambda t: t.replace("_", " ")  # noqa: E731
KEY = ["SKU_ID", "Region"]

fixed_rows = (
    reg[reg["category"] == "data_error"].dropna(subset=["Date_From"]).drop_duplicates(["Date_From", *KEY]).shape[0]
)
ui.summary(
    f"<b>{len(reg):,} register entries</b> distinguish faulty records from real events. "
    f"Data repairs touch <b>{fixed_rows:,} rows</b>; unusual orders stay in the history "
    "unless there is evidence of an error."
)
ui.kpis(
    [
        (CAT[c][0], f"{(reg['category'] == c).sum():,}", sub)
        for c, sub in [
            ("data_error", f"register entries, on {fixed_rows:,} rows"),
            ("real_event", "stockouts, cycle changes, one-offs, events"),
            ("statistical", "unusual but no error evidence"),
            ("master_data", "SKU master contradicts transactions"),
        ]
    ]
)

# ---------------------------------------------------------------- series view
ui.section(
    "Flagged points on one SKU in one region",
    "Crosses (✕) are data errors that were fixed, dots (●) real events that were modelled, diamonds (◆) unusual "
    "months kept as they are; the legend gives the colours. The SKU and region shown first needed the most kinds of "
    "correction.",
)
series_reg = reg.dropna(subset=["SKU_ID", "Region", "Date_From"])
rank = (
    series_reg[series_reg["category"] != "data_error"].groupby(["SKU_ID", "Region"]).size().sort_values(ascending=False)
)
all_series = sorted(set(zip(h["SKU_ID"], h["Region"])))
if not all_series:
    st.info("No series for this selection. Clear a filter to see more.")
    st.stop()
fixed = AN.correction_rank(reg)  # opens on the series that needed the most kinds of correction
show = [k for k in fixed.index if k in set(all_series)]
default = show[0] if show else (rank.index[0] if len(rank) else all_series[0])
c1, _ = st.columns([1.3, 2])
sel = c1.selectbox(
    "SKU and region",
    all_series,
    index=all_series.index(default),
    format_func=lambda k: f"{k[0]}, {k[1]} ({fixed['fixes'].get(k, 0)} fixes, {rank.get(k, 0)} events)",
)
cats = list(CAT)  # the chart legend toggles categories

s = h[(h["SKU_ID"] == sel[0]) & (h["Region"] == sel[1])].sort_values("Date")
# full monthly range, so a month with no units breaks the line instead of being bridged (missing is not zero)
months = pd.period_range(s["Date"].min(), s["Date"].max(), freq="M").astype(str)
s = s.set_index("Date").reindex(months).rename_axis("Date").reset_index()
s["stockout"] = s["stockout"].fillna(False).astype(bool)
s = s.assign(dt=pd.to_datetime(s["Date"]))
gap = s.loc[s["Units_Sold"].isna() & ~s["stockout"], "Date"]
a = series_reg[(series_reg["SKU_ID"] == sel[0]) & (series_reg["Region"] == sel[1])]
n_series = int(((reg["SKU_ID"] == sel[0]) & (reg["Region"] == sel[1])).sum())  # incl. entries without a month
top = float(s["Demand"].max()) if s["Demand"].notna().any() else 1.0
fig = go.Figure()
if len(gap):  # light band per missing month, with the register's reason on hover
    why = a[a["Date_From"].isin(gap)].groupby("Date_From")["reason"].first()
    fig.add_trace(
        go.Bar(
            x=pd.to_datetime(gap),
            y=[top * 1.06] * len(gap),
            width=28 * 24 * 3600 * 1000,
            marker=dict(color=T.GRID, line=dict(width=0)),
            name="Units missing (not zero)",
            customdata=gap.map(why).astype(object).fillna("no record for this month"),
            hovertemplate="%{x|%b %Y}: units missing<br>%{customdata}<extra></extra>",
        )
    )
fig.add_trace(
    go.Scatter(
        x=s["dt"],
        y=s["Units_Sold"],
        name="Shipped",
        mode="lines",
        line=dict(color=T.HISTORY, width=1.6),
        hovertemplate="%{y:,.0f} shipped<extra></extra>",
    )
)
if s["stockout"].any():
    req = s["Demand"].where(
        s["stockout"] | s["stockout"].shift(-1, fill_value=False) | s["stockout"].shift(1, fill_value=False)
    )
    fig.add_trace(
        go.Scatter(
            x=s["dt"],
            y=req,
            name="Requested (stockout months)",
            mode="lines",
            line=dict(color=T.STATUS["critical"], width=1.3, dash="dot"),
            hovertemplate="%{y:,.0f} requested<extra></extra>",
        )
    )
yv = s.set_index("Date")["Demand"]
ru = D.raw_units()
ru = ru[(ru["SKU_ID"] == sel[0]) & (ru["Region"] == sel[1])].set_index("Date")["raw"]
for c in cats:
    d = a[a["category"] == c].copy()
    d["y"] = d["Date_From"].map(yv)
    recorded = d["Date_From"].map(ru)
    d["action"] = d["action"].fillna("") + recorded.where(recorded.notna() & d["type"].str.startswith("units"), "").map(
        lambda v: f" (recorded as {v})" if v else ""
    )
    d = d.dropna(subset=["y"])  # entries in missing months are explained by the band, not drawn at 0
    if d.empty:
        continue
    fig.add_trace(
        go.Scatter(
            x=pd.to_datetime(d["Date_From"]),
            y=d["y"],
            mode="markers",
            name=CAT[c][0],
            cliponaxis=False,
            marker=dict(size=10, color=CAT[c][1], symbol=CAT[c][2], line=dict(color="white", width=1.5)),
            customdata=d[["type", "reason", "action"]].fillna("").map(lambda v: str(v).replace("_", " ")),
            hovertemplate="<b>%{customdata[0]}</b><br>%{customdata[1]}<br>Action: %{customdata[2]}<extra></extra>",
        )
    )
fig.update_layout(
    height=380,
    hovermode="closest",
    title=f"{sel[0]} in {sel[1]}",
    xaxis=dict(type="date"),
    yaxis=dict(range=[-top * 0.05, top * 1.08]),  # room below zero: markers at 0 sit above the axis line
    barmode="overlay",
)
ui.chart(fig)
ui.source(
    "Source: anomaly register and cleaned history. "
    + (
        f"{len(a):,} entries for this SKU and region; "
        if len(a) == n_series
        else f"{len(a):,} of its {n_series:,} entries have a month and are marked; "
    )
    + "marker shape identifies the category."
)
facts = reg[
    (reg["SKU_ID"] == sel[0])
    & (reg["Region"] == sel[1])
    & reg["type"].isin(["holiday_shutdown", "lost_account", "ordering_cycle_change", "customer_switch"])
]
if len(facts):
    st.markdown(
        "".join(
            f"<div class='attn' style='margin-bottom:6px'><b>{NICE(t).capitalize()}"
            + (f", {pd.Period(d, 'M'):%b %Y}" if isinstance(d, str) and t != "lost_account" else "")
            # the bold label already names the kind; do not repeat it ("Ordering cycle changed: ...")
            + f".</b> {str(r).removeprefix('Ordering cycle changed: ')}</div>"
            for t, r, d in zip(facts["type"], facts["reason"], facts["Date_From"])
        ),
        unsafe_allow_html=True,
    )

# ---------------------------------------------------------------- how each kind was told apart
ev = AN.evidence_table(reg)
n_err = int(ev.loc[ev["category"] == "data_error", "entries"].sum())
n_real = int(ev.loc[ev["category"] != "data_error", "entries"].sum())
ui.section(
    f"Errors were fixed; {n_real:,} real or unusual points were kept and modelled, not cleaned away",
    "How each kind of flag was recognised and what was done with it. Data errors are one row here; Data health "
    "shows each kind with a real before-and-after record.",
)
ev["category"] = ev["category"].map(lambda c: CAT.get(c, (c,))[0])
ev["entries"] = ev["entries"].map("{:,}".format)
ui.text_table(
    ev[["kind", "category", "entries", "how", "action"]].rename(
        columns={"how": "how it was recognised", "action": "what was done"}
    ),
    align={"entries": "right"},
    widths={"kind": "15%", "category": "13%", "entries": "6%", "how it was recognised": "38%"},
)

# ---------------------------------------------------------------- register
ui.section("Anomaly register")
scope = st.segmented_control(
    "Rows", ["This SKU and region", "Whole register"], default="This SKU and region", label_visibility="collapsed"
)
view = reg[(reg["SKU_ID"] == sel[0]) & (reg["Region"] == sel[1])] if scope != "Whole register" else reg
types = st.multiselect("Type", sorted(view["type"].unique()), format_func=NICE, placeholder="All types")
if types:
    view = view[view["type"].isin(types)]
cols = [
    "anomaly_id",
    "category",
    "type",
    "Date_From",
    "Date_To",
    "SKU_ID",
    "Region",
    "Customer_Name",
    "observed",
    "expected",
    "reason",
    "action",
    "file",
]
tab = view[cols].head(5000)
tab = ui.drop_empty(tab).assign(
    category=lambda d: d["category"].map(lambda c: CAT.get(c, (c,))[0]),
    type=lambda d: d["type"].map(NICE),
)
for c in ("observed", "expected"):
    if c in tab:
        tab[c] = ui.num_text(tab[c])
if "Date_To" in tab and (tab["Date_To"] == tab["Date_From"]).all():
    tab = tab.drop(columns="Date_To")
right = st.column_config.TextColumn(alignment="right", width=80)
ui.table(
    ui.dashes(tab),
    12,
    column_config={
        "anomaly_id": st.column_config.TextColumn("id", width=90),
        "category": st.column_config.TextColumn(width=130),
        "type": st.column_config.TextColumn(width=120),
        "observed": right,
        "expected": right,
        "Date_From": st.column_config.TextColumn("from" if "Date_To" in tab else "month", width=70),
        "Date_To": st.column_config.TextColumn("to", width=70),
        "SKU_ID": st.column_config.TextColumn("SKU", width=75),
        "Region": "region",
        "Customer_Name": "customer",
        "reason": st.column_config.TextColumn("reason", width=420),
        "action": st.column_config.TextColumn("action", width=260),
        "file": st.column_config.TextColumn("file", width=110),
    },
)
ui.note(
    f"{len(view):,} entries"
    + (" (first 5,000 shown; download the full file on the Data download page)." if len(view) > 5000 else ".")
    + " Columns with no values for these entries are hidden."
)
