import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import charts as CH
import data as D
import theme as T
import ui
from celeris.data.panel import regime_name

h = D.apply(D.history())
if h.empty:
    st.info("No history for this selection. Clear a filter to see more series.")
    st.stop()
sk = D.sku_master().set_index("SKU_ID")
w = D.window()
lo, hi = w.recent(12)
recent = h[h["Date"].between(lo, hi)]
hist_keys = h.groupby(["SKU_ID", "Region"]).size().index
n_series = len(hist_keys)
n_ended = int((~hist_keys.isin(D.apply(D.forecast()).groupby(["SKU_ID", "Region"]).size().index)).sum())
ui.kpis(
    [
        (
            "Demand, last 12 months",
            CH.fmt(recent["Demand"].sum()) + "<small>units</small>",
            f"{w.label(lo)} to {w.label(hi)}",
        ),
        (
            "Series with history",
            f"{n_series:,}",
            f"incl. {n_ended} ended before the forecast" if n_ended > 0 else f"{h['SKU_ID'].nunique():,} SKUs",
        ),
        ("Customers", f"{h['Customer_Name'].nunique()}", f"{h['Sales_Channel'].nunique()} channels"),
        (
            "Zero-order months",
            f"{(recent['Units_Sold'] == 0).mean():.0%}" if len(recent) else "–",
            "of series-months in the last year",
        ),
    ]
)

# ---------------------------------------------------------------- drill-down
ui.section(
    "Where the volume is",
    "Area is demand over the last 12 months. Click a family to open it; click the bar at the top to go back.",
)
level = st.segmented_control(
    "Break down by",
    ["Region", "Sales_Channel", "Customer_Name", "SKU_ID"],
    default="Region",
    format_func=lambda c: D.LABELS[c],
    label_visibility="collapsed",
)
level = level or "Region"
tm = recent.groupby(["Product_Family", level])["Demand"].sum().reset_index()
tm = tm[tm["Demand"] > 0]
fam = tm.groupby("Product_Family")["Demand"].sum()
ids = ["all"] + [f"f/{f}" for f in fam.index] + [f"f/{a}/{b}" for a, b in zip(tm["Product_Family"], tm[level])]
fig = go.Figure(
    go.Treemap(
        ids=ids,
        labels=["All families", *fam.index, *tm[level]],
        parents=["", *["all"] * len(fam), *[f"f/{a}" for a in tm["Product_Family"]]],
        values=[fam.sum(), *fam.values, *tm["Demand"]],
        branchvalues="total",
        marker=dict(
            colors=[
                T.PAPER,
                *[T.COLOR.get(f, T.STEEL) for f in fam.index],
                *[T.tint(T.COLOR.get(f, T.STEEL), 0.78) for f in tm["Product_Family"]],
            ],
            line=dict(color=T.PAPER, width=1.5),
        ),
        texttemplate="%{label}<br>%{value:,.0f}",
        textfont=dict(family=T.FONT, size=12, color=[T.PAPER, *["white"] * len(fam), *[T.INK] * len(tm)]),
        tiling=dict(pad=2),
        maxdepth=2 if level == "SKU_ID" else 3,  # ~600 SKU tiles only show inside the clicked family
        root=dict(color=T.PAPER),
        pathbar=dict(visible=True, textfont=dict(family=T.FONT, color=T.INK2), thickness=22),
        hovertemplate="<b>%{label}</b><br>%{value:,.0f} units<br>%{percentRoot:.1%} of total<extra></extra>",
    )
)
fig.update_layout(height=460, margin=dict(t=30, l=0, r=0, b=0))
ui.chart(fig)

# ---------------------------------------------------------------- series
hm = CH.monthly(h, ["Units_Sold", "Demand"])
fig = CH.timeline(hm, pd.DataFrame(columns=["Date", "P50"]), "units", "Monthly demand", height=340)
skus = h["SKU_ID"].unique()
if len(skus) == 1:
    s = sk.loc[skus[0]]
    for lab, col in [("Launch", "Launch_Date"), ("End of life", "EOL_Date")]:
        if isinstance(s[col], str) and h["Date"].min() <= s[col] <= w.last_actual:
            x = pd.Timestamp(s[col])
            fig.add_shape(type="line", x0=x, x1=x, y0=0, y1=1, yref="paper", line=dict(color=T.INK2, dash="dot"))
            fig.add_annotation(
                x=x,
                y=1,
                yref="paper",
                text=lab,
                showarrow=False,
                xanchor="left",
                xshift=4,
                font=dict(size=11, color=T.INK2),
            )
ui.chart(fig)

c1, c2 = st.columns(2, gap="large")
with c1:
    ui.section("Seasonality: each month against the year's average, 2022 onwards")
    # 2022 onwards: after the 2020-21 swing
    d = h[h["Date"] >= "2022-01"].assign(
        month=lambda x: x["Date"].str[5:].astype(int), year=lambda x: x["Date"].str[:4]
    )
    m = d.groupby(["year", "month"])["Demand"].sum().unstack()
    prof = m.div(m.mean(axis=1), axis=0).mean()
    months = [pd.Timestamp(2000, i, 1).strftime("%b") for i in prof.index]
    fig = go.Figure(
        go.Bar(
            x=months,
            y=prof.values - 1,
            base=1,
            marker=dict(color=[T.HISTORY if v >= 1 else T.STEEL for v in prof.values]),
            hovertemplate="%{x}: %{y:.2f}× an average month<extra></extra>",
        )
    )
    fig.add_hline(y=1, line=dict(color=T.INK2, width=1))
    span = max(abs(prof.values - 1).max() * 1.2, 0.05)
    fig.update_layout(
        height=290,
        hovermode="closest",
        yaxis=dict(tickformat=".2f", ticksuffix="×", range=[1 - span, 1 + span]),
        xaxis=dict(showspikes=False),
    )
    ui.chart(fig)
    ui.note(
        "Order cycles, plant shutdowns (EU August, NA July, Lunar New Year, Ramadan) and pre-buying "
        "before January price increases all shape this profile."
    )
with c2:
    ui.section("Zero-order months: share of series that ordered nothing")
    z = h.assign(zero=(h["Units_Sold"] == 0).astype(float), year=h["Date"].str[:4], month=h["Date"].str[5:].astype(int))
    zm = z.groupby(["year", "month"])["zero"].mean().unstack()
    fig = go.Figure(
        go.Heatmap(
            z=zm.values,
            x=[pd.Timestamp(2000, i, 1).strftime("%b") for i in zm.columns],
            y=zm.index,
            colorscale=[[i / 7, c] for i, c in enumerate(T.SEQ_GREY)],
            xgap=2,
            ygap=2,
            colorbar=dict(tickformat=".0%", thickness=10, outlinewidth=0),
            hovertemplate="%{x} %{y}: %{z:.0%} of series ordered nothing<extra></extra>",
        )
    )
    fig.update_layout(
        height=290,
        yaxis=dict(autorange="reversed"),
        hovermode="closest",
        xaxis=dict(showspikes=False, tickangle=0, tickfont=dict(size=10.5)),  # months stay horizontal when narrow
    )
    ui.chart(fig)
    ui.note("Off-cycle months of bi-monthly and quarterly buyers are zeros. A missing row is not a zero.")

# ---------------------------------------------------------------- lifecycle & ordering pattern
last = h.sort_values("Date").groupby(["SKU_ID", "Region"]).tail(1)
ic = D.insights("intermittency.csv")
tab = last.merge(ic, on=["SKU_ID", "Region"], how="left", suffixes=("", "_ic"))
tab = tab.join(sk[["Lifecycle_Status", "Replaces_SKU"]], on="SKU_ID")
tab["cycle"] = tab["regime"].map(regime_name)
monthly = (tab["cycle"] == "monthly").mean()
ui.section(
    f"{1 - monthly:.0%} of series do not order every month",
    "Detected ordering cycle, and intermittency class (Syntetos–Boylan, last 36 months).",
)
c1, c2 = st.columns(2, gap="large")
for col, by_, title, order in [
    (c1, "cycle", "Ordering cycle", ["monthly", "every 2nd month", "quarterly", "2 of every 3 months"]),
    (c2, "sbc_class", "Intermittency class", ["smooth", "intermittent", "erratic", "lumpy", "insufficient"]),
]:
    v = tab[by_].value_counts().reindex(order[::-1]).dropna().astype(int)
    fig = CH.ranked_bars(v, title, hover="%{y}: %{x:,} series", sort=False)
    with col:
        ui.chart(fig)
show = tab[
    [
        "SKU_ID",
        "Region",
        "Customer_Name",
        "Sales_Channel",
        "Powertrain",
        "cycle",
        "sbc_class",
        "ADI",
        "CV2",
        "Launch_Date",
        "EOL_Date",
        "Lifecycle_Status",
        "Replaces_SKU",
    ]
].sort_values(["SKU_ID", "Region"])
show["CV2"] = ui.num_text(show["CV2"], "{:.2f}")  # too few orders: dash, not "None"
ui.table(
    ui.dashes(show),
    10,
    column_config={
        "SKU_ID": st.column_config.TextColumn("SKU", width=75),
        "Region": st.column_config.TextColumn("region", width=130),
        "Customer_Name": st.column_config.TextColumn("customer", width=150),
        "Sales_Channel": st.column_config.TextColumn("channel", width=110),
        "Powertrain": st.column_config.TextColumn("powertrain", width=80),
        "cycle": st.column_config.TextColumn("ordering cycle", width=115),
        "sbc_class": st.column_config.TextColumn("class", width=80),
        "ADI": st.column_config.NumberColumn("ADI", format="%.2f", help="average months between orders", width=50),
        "CV2": st.column_config.TextColumn("CV²", alignment="right", help="variability of order sizes", width=50),
        "Launch_Date": st.column_config.TextColumn("launch", width=70),
        "EOL_Date": st.column_config.TextColumn("end of life", width=75),
        "Lifecycle_Status": st.column_config.TextColumn("status", width=65),
        "Replaces_SKU": st.column_config.TextColumn("replaces", width=75),
    },
)
