import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import charts as CH
import data as D
import theme as T
import ui
from celeris.analysis import discoveries as X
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
previous = h[h["Date"].between(w.shift(-24), w.shift(-13))]["Demand"].sum()
recent_months = CH.monthly(recent, ["Demand"])
ui.summary(
    f"<b>{CH.fmt(recent['Demand'].sum())} units</b> of demand in the last year across <b>{n_series:,} SKU-region "
    "pairs</b>. "
    "Check order cycles and missing months before treating a quiet month as falling demand."
)
ui.kpis(
    [
        dict(
            label="Demand, last 12 months",
            value=CH.fmt(recent["Demand"].sum()) + "<small>units</small>",
            delta=f"{recent['Demand'].sum() / previous - 1:+.1%} vs the previous year" if previous else "",
            sub=f"{w.label(lo)} to {w.label(hi)}",
            spark=ui.spark(
                recent_months["Demand"], [False] * max(len(recent_months) - 1, 0) + [True], color=T.HISTORY
            ),  # history: the latest month in dark grey, not forecast blue
        ),
        (
            "SKU-region pairs with history",
            f"{n_series:,}",
            f"incl. {n_ended} ended before the forecast" if n_ended > 0 else f"{h['SKU_ID'].nunique():,} SKUs",
        ),
        ("Customers", f"{h['Customer_Name'].nunique()}", f"{h['Sales_Channel'].nunique()} channels"),
        (
            "Zero-order months",
            f"{(recent['Units_Sold'] == 0).mean():.0%}" if len(recent) else "–",
            "of SKU-region months in the last year",
        ),
    ]
)

# ---------------------------------------------------------------- drill-down
ui.section(
    f"{CH.fmt(recent['Demand'].sum())} units of demand: drill from family to customer",
    "Area = demand over the last 12 months. Click a family to open it, the top bar to go back.",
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
fig.update_layout(height=440, margin=dict(t=6, l=0, r=0, b=0))  # the path bar is the top line
ui.chart(fig)
ui.source("Source: reconstructed demand in the pipeline history, last 12 months; family colours stay fixed.")

# ---------------------------------------------------------------- one SKU's lifecycle
# the selection's monthly total is on the Executive overview; here the line only adds the SKU's lifecycle
skus = h["SKU_ID"].unique()
if len(skus) == 1:
    s = sk.loc[skus[0]]
    ui.section(
        f"{skus[0]}: monthly demand between launch and end of life",
        f"Launched {s['Launch_Date']}"
        + (f", end of life {s['EOL_Date']}" if isinstance(s["EOL_Date"], str) else ", no end of life planned")
        + f" ({s['Lifecycle_Status'].lower()}).",
    )
    hm = CH.monthly(h, ["Units_Sold", "Demand"])
    fig = CH.timeline(hm, pd.DataFrame(columns=["Date", "P50"]), "units", height=300)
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
    ui.source("Source: SKU master and reconstructed monthly demand. A gap is missing data, not zero demand.")
else:
    ui.note("Select one SKU to see its monthly demand between launch and end of life.")

# ---------------------------------------------------------------- calendar and zero months
zm = D.apply(D.zero_months())
ui.section(
    "Seasonality: each month against a normal month",
    "Darker cells are months below the selection's usual level: plant shutdowns, holidays, the 2020 lockdowns. "
    "What the data hides compares all six regions.",
)
cal = X.calendar_index(
    h.rename(columns={"Demand": "value"}).assign(sel="Selection")[["Date", "sel", "value"]], by="sel"
)
if len(cal) >= 12:
    fig = CH.calendar_heatmap(cal, ["Selection"], by="sel", cols=1)
    fig.update_layout(annotations=[], margin=dict(t=30))
    c1, c2 = st.columns([1.5, 1], gap="large", vertical_alignment="center")
    with c1:
        ui.chart(fig)
    with c2:
        dip = X.deepest_months(cal, by="sel")
        if len(dip) and dip["index"].iloc[0] < 0.9:
            m = pd.Timestamp(2000, int(dip["month"].iloc[0]), 1).strftime("%B")
            st.markdown(
                f"<div class='lede'>Lowest month in the last four years: <b>{m}</b>, typically "
                f"<b>{dip['index'].iloc[0]:.2f}×</b> a normal month.</div>",
                unsafe_allow_html=True,
            )
        ui.note(CH.calendar_legend(forecast=False))
    ui.source(
        "Source: pipeline demand indexed against each series' usual level; seasonal ratios, not raw order totals."
    )
else:
    st.info("Too little history in this selection for a calendar.")

if len(zm):
    share = zm["cause"].value_counts(normalize=True).reindex(X.ZERO_CAUSES).fillna(0)
    ui.section(
        f"{1 - share[X.ZERO_CAUSES[-1]]:.0%} of zero-order months are explained: "
        + ", ".join(
            f"{c} {v:.0%}" for c, v in share.drop(X.ZERO_CAUSES[-1]).sort_values(ascending=False).items() if v >= 0.005
        ),
        "A zero is a month with a row and no units (a missing row is not a zero). Most zeros are the months a "
        "customer does not order in by its cycle, or a plant shutdown; they are forecast as zero too.",
    )
    zy = zm.assign(year=zm["Date"].str[:4]).groupby(["year", "cause"]).size().unstack(fill_value=0)
    zy = zy.reindex(columns=X.ZERO_CAUSES, fill_value=0)
    colors = {
        "off-cycle month": T.HISTORY,
        "plant shutdown": T.HISTORY_LIGHT,
        "lost account": T.INK,
        "no order (unexplained)": T.AMBER,
    }
    fig = go.Figure()
    for c in ["off-cycle month", "plant shutdown", "lost account", "no order (unexplained)"]:
        if zy[c].sum():
            fig.add_trace(
                go.Bar(
                    x=zy.index,
                    y=zy[c],
                    name=c[0].upper() + c[1:],
                    marker=dict(color=colors[c], line=dict(color=T.PAPER, width=1)),
                    hovertemplate="%{x}: %{y:,} zero months<extra>" + c + "</extra>",
                )
            )
    fig.update_layout(
        barmode="stack",
        height=280,
        hovermode="closest",
        xaxis=dict(showspikes=False),
        yaxis=dict(tickformat="~s"),  # 4k, like the other axes
        bargap=0.35,
    )
    ui.chart(fig)
    ui.source(
        f"Source: pipeline panel and anomaly register; {len(zm):,} observed zero-order months "
        "across the selected history."
    )

# ---------------------------------------------------------------- ordering pattern & lifecycle
last = h.sort_values("Date").groupby(["SKU_ID", "Region"]).tail(1)
ic = D.insights("intermittency.csv")
tab = last.merge(ic, on=["SKU_ID", "Region"], how="left", suffixes=("", "_ic"))
tab = tab.join(sk[["Lifecycle_Status", "Replaces_SKU"]], on="SKU_ID")
tab["cycle"] = tab["regime"].map(regime_name)
monthly = (tab["cycle"] == "monthly").mean()
ui.section(f"{1 - monthly:.0%} of SKU-region pairs do not order every month")
c1, c2 = st.columns([1.3, 1], gap="large", vertical_alignment="center")
order = ["monthly", "every 2nd month", "quarterly", "2 of every 3 months"]
v = tab["cycle"].value_counts().reindex(order[::-1]).dropna().astype(int)
with c1:
    ui.chart(CH.ranked_bars(v, "Current ordering cycle", hover="%{y}: %{x:,} SKU-region pairs", sort=False))
    ui.source(f"Source: latest detected cycle for {len(tab):,} SKU-region pairs in the pipeline history.")
with c2:
    glyph = {"monthly": "■■■■■■", "every 2nd month": "■□■□■□", "quarterly": "■□□■□□", "2 of every 3 months": "■■□■■□"}
    st.markdown(
        "<div class='lede'>What a cycle looks like over six months (■ order, □ none):</div>"
        + "".join(
            f"<div class='lede' style='margin:0'><span style='font-family:monospace;letter-spacing:2px'>{glyph[c]}"
            f"</span>&nbsp; {c}</div>"
            for c in order
        )
        + "<div class='note' style='margin-top:0.6rem'>Each order covers the months since the previous one. "
        "Cycles are detected per SKU and region and can change over time.</div>",
        unsafe_allow_html=True,
    )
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
        "Region": st.column_config.TextColumn("region", width=150),
        "Customer_Name": st.column_config.TextColumn("customer", width=185),
        "Sales_Channel": st.column_config.TextColumn("channel", width=130),
        "Powertrain": st.column_config.TextColumn("powertrain", width=80),
        "cycle": st.column_config.TextColumn("ordering cycle", width=115),
        "sbc_class": st.column_config.TextColumn(
            "demand class", width=95, help="Syntetos–Boylan: smooth, intermittent, erratic or lumpy (last 36 months)"
        ),
        "ADI": st.column_config.NumberColumn("ADI", format="%.2f", help="average months between orders", width=50),
        "CV2": st.column_config.TextColumn("CV²", alignment="right", help="variability of order sizes", width=50),
        "Launch_Date": st.column_config.TextColumn("launch", width=70),
        "EOL_Date": st.column_config.TextColumn("end of life", width=75),
        "Lifecycle_Status": st.column_config.TextColumn("status", width=65),
        "Replaces_SKU": st.column_config.TextColumn("replaces", width=75),
    },
)
ui.note(
    "One row per series. ADI: average months between orders (1 = every month). CV²: how much order sizes vary "
    "(squared coefficient of variation). Demand class combines the two (Syntetos–Boylan): smooth, erratic, "
    "intermittent or lumpy. Scroll sideways for launch, end of life and status; click a header to sort."
)
