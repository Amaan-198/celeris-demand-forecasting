import pandas as pd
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

m = s.groupby("Date")[["Requested_Units", "Shipped_Units", "Lost_Units", "Backordered_Units"]].sum().reset_index()
m["dt"] = pd.to_datetime(m["Date"])
ui.section(
    f"Stockouts hid {s['Lost_Units'].sum() / req:.0%} of requested units; the forecast learns from requests",
    "Months with a recorded stockout only. The shaded gap is demand the shipments do not show.",
)
fig = go.Figure()
fig.add_trace(
    go.Scatter(
        x=m["dt"],
        y=m["Shipped_Units"],
        name="Shipped",
        mode="lines",
        line=dict(color=T.HISTORY, width=1.6),
        hovertemplate="%{y:,.0f} shipped<extra></extra>",
    )
)
fig.add_trace(
    go.Scatter(
        x=m["dt"],
        y=m["Requested_Units"],
        name="Requested",
        mode="lines",
        fill="tonexty",
        fillcolor="rgba(214,69,65,0.18)",
        line=dict(color=T.STATUS["critical"], width=1.6),
        hovertemplate="%{y:,.0f} requested<extra></extra>",
    )
)
for e in D.events().query("Event_Type == 'Supply Constraint'").itertuples():  # from the events calendar
    a, b = pd.Period(e.Start_Month, "M"), pd.Period(e.End_Month, "M")
    fig.add_vrect(x0=a.start_time, x1=b.end_time, fillcolor=T.GRID, opacity=0.7, line_width=0, layer="below")
    fig.add_annotation(  # bottom of the band: the lines run through its upper part
        x=a.start_time,
        y=0,
        yref="paper",
        showarrow=False,
        xanchor="left",
        yanchor="bottom",
        xshift=4,
        yshift=4,
        text=f"{e.Scope_Value}<br>supply allocation<br>{a.strftime('%b %Y')} – {b.strftime('%b %Y')}",
        align="left",
        font=dict(size=11, color=T.INK2),
    )
fig.update_layout(height=340, yaxis=dict(rangemode="tozero"))
ui.chart(fig)

c1, c2 = st.columns(2, gap="large")
with c1:
    r = (
        s.groupby("Reason")
        .agg(months=("Date", "size"), lost=("Lost_Units", "sum"), bo=("Backordered_Units", "sum"))
        .sort_values("lost")
    )
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=r["lost"],
            y=r.index,
            orientation="h",
            name="Lost",
            marker=dict(color=T.STATUS["critical"]),
            customdata=r["months"],
            hovertemplate="%{y}<br>%{x:,.0f} lost units in %{customdata} months<extra></extra>",
        )
    )
    fig.add_trace(
        go.Bar(
            x=r["bo"],
            y=r.index,
            orientation="h",
            name="Back-ordered",
            marker=dict(color=T.SOFT),
            hovertemplate="%{y}<br>%{x:,.0f} back-ordered units<extra></extra>",
        )
    )
    fig.update_layout(
        title="Shortfall by cause",
        barmode="stack",
        height=280,
        hovermode="closest",
        yaxis=dict(ticksuffix="  "),
        legend=dict(traceorder="normal"),
    )
    ui.chart(fig)
with c2:
    fam = s.groupby("Product_Family")["Lost_Units"].sum()
    ui.chart(
        CH.ranked_bars(
            fam, "Lost units by family", text=[CH.fmt(v) for v in fam.sort_values()], hover="%{y}: %{x:,.0f} lost units"
        )
    )
ui.note(
    "The forecast window has no supply limits, so the forecast is unconstrained demand: what customers "
    "will request, not what can be shipped."
)

ui.section("Recorded stockout months, largest shortfall first")
tab = s.sort_values(["Lost_Units", "Backordered_Units", "Date"], ascending=[False, False, True]).drop(
    columns=["Customer_Name", "Sales_Channel", "Fill_Rate_Pct"]
)
asked = tab["Requested_Units"] + tab["Carried_In_Units"]
tab.insert(tab.columns.get_loc("Lost_Units") + 1, "fill", 100 * tab["Shipped_Units"] / asked.where(asked > 0))
num = lambda label: st.column_config.NumberColumn(label, format="localized")  # noqa: E731
ui.table(
    tab,
    10,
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
    f"{int((s['Requested_Units'] + s['Carried_In_Units'] == 0).sum()):,} records fall in off-cycle months with "
    "nothing requested; they have no fill rate."
)
if len(sus):
    reasons = sus["reason"].dropna().unique()
    during = sorted(set(sus["reason"].str.extract(r"during ([^;,]+)", expand=False).dropna()))
    ui.section(
        f"{len(sus)} more stockouts are suspected but missing from the stockout file",
        "Each is a shortfall followed by a catch-up the next month"
        + (f", during supply constraint {', '.join(during)}" if during else "")
        + ". The stockout file is known to be incomplete.",
    )
    cols = ["Date_From", "SKU_ID", "Region", "Customer_Name", "observed", "expected"]
    ui.table(
        sus.sort_values("Date_From")[cols + (["reason"] if len(reasons) > 1 else [])],
        8,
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
