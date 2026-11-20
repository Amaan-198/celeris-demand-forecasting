import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import charts as CH
import data as D
import theme as T

st.title("Procurement plan")
st.markdown("<div class='cap'>Plan supply at SKU level (all customers and regions pooled) to a chosen "
            "service level. The upper quantile comes from backtest errors <b>at SKU level</b> — pooling "
            "regions cancels part of the noise, so it is tighter than summing row-level P90s.</div>",
            unsafe_allow_html=True)


@st.cache_data(show_spinner=False)
def sku_ratio_quantiles() -> pd.DataFrame:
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
    st.info("No forecast for this filter.")
    st.stop()
c1, c2, c3 = st.columns(3)
level = c1.select_slider("Service level", options=[0.5, 0.8, 0.9, 0.95], value=0.9,
                         format_func=lambda v: f"P{int(v * 100)}")
lead = c2.slider("Supplier lead time (months)", 0, 6, 2,
                 help="Orders are booked 2–3 months before the requested delivery month.")
top_n = c3.slider("SKUs shown", 10, 100, 25, step=5)

q = sku_ratio_quantiles()
s = f.groupby(["SKU_ID", "Product_Family", "Date"]).agg(P50=("P50", "sum"),
                                                        revenue=("Revenue_Forecast_USD", "sum")).reset_index()
b = np.searchsorted(q["upper"].to_numpy()[:-1], s["P50"].to_numpy())
s["plan"] = np.where(s["P50"] > 0.5, s["P50"] * q[level].to_numpy()[b], 0.0)
s["buffer"] = s["plan"] - s["P50"]
s["release"] = (pd.PeriodIndex(s["Date"], freq="M") - lead).astype(str)
price = (s["revenue"] / s["P50"].where(s["P50"] > 0)).groupby(s["SKU_ID"]).transform("median")
s["plan_value"] = s["plan"] * price.fillna(0)

k = st.columns(4)
k[0].metric("Planned units (19 months)", CH.fmt(s["plan"].sum()))
k[1].metric("of which buffer above P50", CH.fmt(s["buffer"].sum()), f"{s['buffer'].sum() / s['P50'].sum():+.1%} vs P50",
            delta_color="off")
k[2].metric("Plan value (selling price)", CH.fmt(s["plan_value"].sum(), "$"))
k[3].metric("SKUs", f"{s['SKU_ID'].nunique():,}")

m = s.groupby("release")[["P50", "buffer"]].sum().reset_index()
fig = go.Figure()
fig.add_trace(go.Bar(x=m["release"], y=m["P50"], name="Expected demand (P50)", marker=dict(color=T.SERIES[0])))
fig.add_trace(go.Bar(x=m["release"], y=m["buffer"], name=f"Buffer to P{int(level * 100)}", marker=dict(color="#9ec5f4")))
fig.update_layout(barmode="stack", height=320, title=f"Purchase releases by month (delivery month − {lead})",
                  xaxis=dict(type="category"))
st.plotly_chart(fig, width="stretch")

st.subheader("Plan by SKU")
piv = s.pivot_table(index=["SKU_ID", "Product_Family"], columns="release", values="plan", aggfunc="sum").fillna(0)
piv.insert(0, "total", piv.sum(axis=1))
piv = piv.sort_values("total", ascending=False).head(top_n).round(0)
st.dataframe(piv, width="stretch", height=420)
st.download_button("Download full plan (CSV)", s.to_csv(index=False).encode(), "procurement_plan.csv", "text/csv")
st.caption("Quantiles of actual/forecast at SKU × month level from the rolling backtest, by forecast size: "
           + ", ".join(f"≤{u:,.0f} units → P90 ×{v:.2f}" for u, v in zip(q["upper"], q[0.9])) + ".")
