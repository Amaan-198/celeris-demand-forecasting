import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import charts as CH
import data as D
import theme as T
import ui


@st.cache_data(show_spinner=False)
def sku_ratio_quantiles() -> pd.DataFrame:
    """Quantiles of actual / forecast at SKU x month level (regions pooled), by forecast size."""
    bt, _ = D.backtest()
    a = bt.groupby(["origin", "Date", "SKU_ID"])[["truth", "pred"]].sum()
    a = a[a["pred"] > 0.5]
    a["bin"] = pd.qcut(a["pred"], 5, labels=False, duplicates="drop")
    edges = a.groupby("bin")["pred"].max()
    q = a.groupby("bin").apply(lambda d: (d["truth"] / d["pred"]).quantile([0.5, 0.8, 0.9, 0.95]))
    if isinstance(q, pd.Series):
        q = q.unstack()
    q["upper"] = edges
    return q


f = D.apply(D.forecast())
if f.empty:
    st.info("No forecast for this selection. Clear a filter to see more series.")
    st.stop()
c1, c2, c3 = st.columns([1.3, 1.3, 1])
level = c1.select_slider("Service level", options=[0.5, 0.8, 0.9, 0.95], value=0.9,
                         format_func=lambda v: f"P{int(v * 100)}",
                         help="The plan covers demand in this share of months, judged on past forecast errors.")
lead = c2.slider("Supplier lead time (months)", 0, 6, 2)
top_n = c3.number_input("SKUs in the table", 10, 600, 25, step=5)

q = sku_ratio_quantiles()
s = f.groupby(["SKU_ID", "Product_Family", "Date"]).agg(P50=("P50", "sum"),
                                                        revenue=("Revenue_Forecast_USD", "sum")).reset_index()
b = np.searchsorted(q["upper"].to_numpy()[:-1], s["P50"].to_numpy())
s["plan"] = np.where(s["P50"] > 0.5, s["P50"] * q[level].to_numpy()[b], 0.0)
s["buffer"] = s["plan"] - s["P50"]
s["release"] = (pd.PeriodIndex(s["Date"], freq="M") - lead).astype(str)
price = (s["revenue"] / s["P50"].where(s["P50"] > 0)).groupby(s["SKU_ID"]).transform("median")
s["plan_value"] = s["plan"] * price.fillna(0)

ui.kpis([
    ("Planned units, 19 months", CH.fmt(s["plan"].sum()) + "<small>units</small>", f"to P{int(level * 100)}", True),
    ("Buffer above expected demand", CH.fmt(s["buffer"].sum()),
     f"<b>{s['buffer'].sum() / s['P50'].sum():+.1%}</b> on top of P50"),
    ("Plan value at selling price", CH.fmt(s["plan_value"].sum(), "$"), "list prices incl. announced increases"),
    ("SKUs planned", f"{s.loc[s['plan'] > 0, 'SKU_ID'].nunique():,}", "regions and customers pooled"),
])

m = s.groupby("release")[["P50", "buffer"]].sum().reset_index()
PLAN_DATE = CH.FORECAST_START                       # first month without actuals
late = m["release"] < PLAN_DATE
fig = go.Figure()
fig.add_trace(go.Bar(x=m["release"], y=m["P50"], name="Expected demand (P50)", marker=dict(color=T.FORECAST),
                     hovertemplate="%{x}: %{y:,.0f} units<extra>expected</extra>"))
fig.add_trace(go.Bar(x=m["release"], y=m["buffer"], name=f"Buffer to P{int(level * 100)}",
                     marker=dict(color=T.SOFT), hovertemplate="%{x}: %{y:,.0f} units<extra>buffer</extra>"))
for i in np.flatnonzero(late):                      # amber frame = late release, expedite
    fig.add_shape(type="rect", x0=i - 0.46, x1=i + 0.46, y0=0, y1=m["P50"].iloc[i] + m["buffer"].iloc[i],
                  line=dict(color=T.AMBER, width=2.5), fillcolor="rgba(0,0,0,0)", layer="above")
if late.any():
    fig.add_annotation(x=(late.sum() - 1) / 2, y=(m["P50"] + m["buffer"])[late].max(), yshift=6,
                       text="Overdue", showarrow=False, xanchor="center", yanchor="bottom",
                       font=dict(size=11.5, color=T.INK))
fig.update_layout(barmode="stack", height=360, title=f"Purchase releases by month ({lead} months before delivery)",
                  xaxis=dict(type="category", showspikes=False), legend=dict(traceorder="normal"), bargap=0.2)
ui.chart(fig)
if late.any():
    n_late = int(late.sum())
    ui.note(f"With a {lead}-month lead time, orders for the first {n_late} forecast month{'s' * (n_late > 1)} "
            f"should already have been placed before the planning date "
            f"({pd.Period(PLAN_DATE, 'M').strftime('%b %Y')}). Framed bars are late releases to expedite.")

ui.section("Plan by SKU", "Units to release per month, largest SKUs first.")
piv = s.pivot_table(index=["SKU_ID", "Product_Family"], columns="release", values="plan", aggfunc="sum").fillna(0)
piv.insert(0, "total", piv.sum(axis=1))
piv = piv.sort_values("total", ascending=False).head(int(top_n)).round(0).reset_index()
ui.table(piv, 12,
             column_config={"SKU_ID": st.column_config.TextColumn("SKU", pinned=True),
                            "Product_Family": st.column_config.TextColumn("family", pinned=True),
                            "total": st.column_config.NumberColumn("total", format="localized", pinned=True),
                            **{c: st.column_config.NumberColumn(c, format="localized") for c in piv.columns[3:]}})
st.download_button("Download the full plan (CSV)", s.to_csv(index=False).encode(), "procurement_plan.csv", "text/csv")
ui.note("Plan = P50 × the chosen quantile of actual ÷ forecast at SKU × month level in the backtest, by forecast "
        "size (" + ", ".join(f"up to {u:,.0f} units: ×{v:.2f}" for u, v in zip(q["upper"][:-1], q[level][:-1]))
        + f", larger: ×{q[level].iloc[-1]:.2f}). Pooling regions cancels part of the noise, so this is tighter than "
        "summing row-level P90s.")
