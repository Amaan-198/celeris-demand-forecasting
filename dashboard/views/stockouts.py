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
if req <= 0:
    st.info("The selected stockout records have no requested or carried-in units, so there is no fill rate to report.")
    st.stop()
ui.summary(
    f"<b>{CH.fmt(s['Lost_Units'].sum())} units</b> were never shipped "
    f"across <b>{len(s):,} recorded stockout months</b>. "
    "Use requests to estimate demand and lost units to value the supply risk."
)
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
            f"{s['Lost_Units'].sum() / req:.0%} of what was asked for",
        ),
        ("Units backordered", CH.fmt(s["Backordered_Units"].sum()), "shipped a month late"),
    ]
)

r = (
    s.groupby("Reason")
    .agg(months=("Date", "size"), lost=("Lost_Units", "sum"), bo=("Backordered_Units", "sum"))
    .sort_values("lost")
)
top = r["lost"].idxmax() if len(r) else None
ui.section(
    f"{T.span('Lost units', T.RED)} are {s['Lost_Units'].sum() / req:.0%} of requests in recorded stockout months",
    f"{T.span('Red: never shipped', T.RED)}; {T.span('grey: shipped a month late', T.HISTORY)}. "
    "The story page shows requested versus shipped over time; here the causes and families show where to act.",
)
c1, c2 = st.columns([1.4, 1], gap="large", vertical_alignment="center")
with c1:
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=r["lost"],
            y=r.index,
            orientation="h",
            name="Never shipped",
            marker=dict(color=T.RED),
            text=[CH.fmt(v) for v in r["lost"]],
            textposition="inside",
            insidetextanchor="end",
            textfont=dict(color=T.SURFACE, size=11.5),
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
            marker=dict(color=T.HISTORY_LIGHT),
            text=[CH.fmt(v) if v > 0 else "none late" for v in r["bo"]],
            textposition="outside",  # always after the bar end, also where this segment is empty
            cliponaxis=False,
            textfont=dict(color=T.INK2, size=11.5),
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
        showlegend=False,
        uniformtext=dict(minsize=11, mode="show"),  # same label size in every bar
        xaxis=dict(range=[0, (r["lost"] + r["bo"]).max() * 1.15]),  # room for the end labels
    )
    ui.chart(fig)
    ui.source("Source: cleaned stockout file; requested + carried in = shipped + backordered + lost.")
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

fam = s.groupby("Product_Family")["Lost_Units"].sum()
ui.chart(  # unit labels in the same form as the chart above (55k, 7.1k)
    CH.ranked_bars(
        fam, "Units never shipped, by product family", color=T.RED, text=[CH.fmt(v) for v in fam.sort_values()]
    )
)
ui.source("Source: recorded stockout months only; these are lost units, excluding backorders.")

# ---------------------------------------------------------------- accounting finding (whole data set)
bo = D.story()["backorders"]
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
            "Backordered_Units": num("backordered"),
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

ui.section(f"The demand reconstruction counts {CH.fmt(bo['twice'])} backordered units twice")
ui.wwd(
    f"Across the full data set, <b>{bo['share']:.2%} of reconstructed demand</b> is counted twice when a "
    "backorder is shipped in a following month that is absent from the stockout file.",
    "Replacing shipments with requested units fixes the stockout month, but the following sales row still "
    "includes the delayed units. Adding both overstates demand slightly.",
    "Subtract that carry-over in the next model version. The current forecast and backtest "
    "retain the same truth definition.",
)
ui.method(
    f"Source: full pipeline panel and cleaned stockout file, independent of page filters. "
    f"The file balances in {bo['identity_rows']:,} of {bo['rows']:,} rows: requested + carried in = "
    "shipped + backordered + lost. For an unlisted next month, the double count is the lesser of the "
    "previous backorder and that month's shipped units; missing next-month units contribute zero."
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
        "backorder. They are flagged in the anomaly register; a one-month shortfall and its catch-up net out in the "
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
