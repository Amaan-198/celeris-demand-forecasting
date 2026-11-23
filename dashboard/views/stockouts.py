import plotly.graph_objects as go
import streamlit as st

import charts as CH
import data as D
import theme as T
import ui

s = D.apply(D.stockouts_with_meta())
reg = D.apply(D.register())
sus = reg[reg["type"] == "stockout_suspected"]
if s.empty:
    st.info("No recorded stockouts for this selection.")
    st.stop()

req = s["Requested_Units"].sum() + s["Carried_In_Units"].sum()
ui.kpis(
    [
        ("Stockout months recorded", f"{len(s):,}", f"plus <b>{len(sus)}</b> suspected but unrecorded"),
        (
            "Fill rate in those months",
            f"{s['Shipped_Units'].sum() / req:.1%}",
            "shipped ÷ (requested + carried in)",
        ),
        (
            "Units never shipped",
            CH.fmt(s["Lost_Units"].sum()),
            f"{s['Lost_Units'].sum() / req:.1%} of what was asked for",
        ),
        ("Units back-ordered", CH.fmt(s["Backordered_Units"].sum()), "shipped a month late"),
    ]
)

ui.section(
    f"Stockouts hid {s['Lost_Units'].sum() / req:.0%} of requested units; the forecast learns from requests",
    "Months with a recorded stockout only. Grey bands: supply constraints from the events calendar.",
)
ui.chart(CH.stockout_gap(s, D.events()))

r = (
    s.groupby("Reason")
    .agg(months=("Date", "size"), lost=("Lost_Units", "sum"), bo=("Backordered_Units", "sum"))
    .sort_values("lost")
)
top = r["lost"].idxmax() if len(r) else None
c1, c2 = st.columns([1.4, 1], gap="large", vertical_alignment="center")
with c1:
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=r["lost"],
            y=r.index,
            orientation="h",
            name="Never shipped",
            marker=dict(color=T.STATUS["critical"]),
            customdata=r["months"],
            hovertemplate="%{y}<br>%{x:,.0f} units never shipped, in %{customdata} months<extra></extra>",
        )
    )
    fig.add_trace(
        go.Bar(
            x=r["bo"],
            y=r.index,
            orientation="h",
            name="Shipped a month late",
            marker=dict(color=T.SOFT),
            hovertemplate="%{y}<br>%{x:,.0f} units shipped a month late<extra></extra>",
        )
    )
    fig.update_layout(
        title="Shortfall by recorded cause",
        barmode="stack",
        height=260,
        hovermode="closest",
        yaxis=dict(ticksuffix="  "),
        legend=dict(traceorder="normal"),
    )
    ui.chart(fig)
with c2:
    if top is not None and r["lost"].sum() > 0:
        fam = s.groupby("Product_Family")["Lost_Units"].sum().sort_values(ascending=False)
        late = r["bo"].sum() / (r["bo"].sum() + r["lost"].sum())
        text = (
            f"<b>{top}</b> accounts for {r.at[top, 'lost'] / r['lost'].sum():.0%} of the units never shipped"
            if len(r) > 1
            else f"Every stockout in this selection was recorded as <b>{top}</b>"
        )
        if len(fam) > 1:
            text += f", and <b>{fam.index[0]}</b> for {fam.iloc[0] / fam.sum():.0%} by family"
        text += f". Of the shortfall, {late:.0%} was shipped a month late; the rest was never shipped."
        st.markdown(f"<div class='lede'>{text}</div>", unsafe_allow_html=True)

tab = s.sort_values(["Lost_Units", "Backordered_Units", "Date"], ascending=[False, False, True]).drop(
    columns=["Customer_Name", "Sales_Channel", "Fill_Rate_Pct"]
)
asked = tab["Requested_Units"] + tab["Carried_In_Units"]
tab.insert(tab.columns.get_loc("Lost_Units") + 1, "fill", 100 * tab["Shipped_Units"] / asked.where(asked > 0))
num = lambda label: st.column_config.NumberColumn(label, format="localized")  # noqa: E731
with st.expander(f"All {len(s):,} recorded stockout months, largest shortfall first"):
    ui.table(
        tab,
        12,
        column_config={
            "Date": "month",
            "SKU_ID": "SKU",
            "Region": "region",
            "Product_Family": "family",
            "Requested_Units": num("requested"),
            "Carried_In_Units": num("carried in"),
            "Shipped_Units": num("shipped"),
            "Backordered_Units": num("back-ordered"),
            "Lost_Units": num("lost"),
            "Stockout_Days": num("days out"),
            "Reason": "reason",
            "fill": st.column_config.ProgressColumn(
                "fill rate", format="%.0f%%", min_value=0, max_value=100, color=T.STEEL
            ),
        },
    )
    ui.note(
        f"{int((s['Requested_Units'] + s['Carried_In_Units'] == 0).sum()):,} records fall in months the customer "
        "does not order in (its ordering cycle), so nothing was requested and there is no fill rate."
    )

if len(sus):
    reasons = sus["reason"].dropna().unique()
    ids = sorted(set(sus["reason"].str.extract(r"during (EV-\d+)", expand=False).dropna()))
    desc = D.events().set_index("Event_ID")["Description"]
    during = [desc.get(e, e).split(" - ")[0].lower() for e in ids]
    ui.section(
        f"The stockout file is incomplete: {len(sus)} more months look like stockouts",
        "Not listed, but each falls inside a supply constraint"
        + (f" ({', '.join(during)})" if during else "")
        + ": units dropped below 0.6× the usual level and the next month caught up above 1.3×, the signature of a "
        "back-order. They are flagged in the anomaly register; a one-month shortfall and its catch-up net out in the "
        "level the forecast uses.",
    )
    cols = ["Date_From", "SKU_ID", "Region", "Customer_Name", "observed", "expected"]
    with st.expander(f"The {len(sus)} suspected months"):
        ui.table(
            sus.sort_values("Date_From")[cols + (["reason"] if len(reasons) > 1 else [])],
            12,
            column_config={
                "Date_From": "month",
                "SKU_ID": "SKU",
                "Region": "region",
                "Customer_Name": "customer",
                "observed": st.column_config.NumberColumn("shipped", format="%.0f"),
                "expected": st.column_config.NumberColumn("usual level", format="%.0f"),
                "reason": st.column_config.TextColumn("reason", width="large"),
            },
        )
