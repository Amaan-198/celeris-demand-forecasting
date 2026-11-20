import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import data as D
import theme as T

st.title("Anomaly monitor")
st.markdown("<div class='cap'>Every flagged point with its type, reason and the action taken. "
            "<b>Data errors</b> were fixed; <b>real events</b> were modelled or excluded; "
            "<b>statistical</b> outliers have no error evidence and were kept. Source: "
            "<code>outputs/anomalies/anomaly_register.csv</code>.</div>", unsafe_allow_html=True)

reg = D.apply(D.register())
h = D.apply(D.history())

CAT_COLOR = {"data_error": T.STATUS["critical"], "real_event": T.SERIES[0],
             "statistical": T.STATUS["warning"], "master_data": T.SERIES[6]}
CAT_LABEL = {"data_error": "Data error (fixed)", "real_event": "Real event (modelled)",
             "statistical": "Statistical outlier (kept)", "master_data": "Master-data conflict"}

k = st.columns(4)
for i, c in enumerate(["data_error", "real_event", "statistical", "master_data"]):
    k[i].metric(CAT_LABEL[c], f"{(reg['category'] == c).sum():,}")

# ---------------------------------------------------------------- series picker
series_reg = reg.dropna(subset=["SKU_ID", "Region", "Date_From"])
ev = series_reg[series_reg["category"] != "data_error"]
rank = ev.groupby(["SKU_ID", "Region"]).size().sort_values(ascending=False)
all_series = sorted(set(zip(h["SKU_ID"], h["Region"])))
if not all_series:
    st.info("No series for this filter.")
    st.stop()
default = rank.index[0] if len(rank) else all_series[0]
c1, c2 = st.columns([2, 3])
sel = c1.selectbox("Series (SKU · region)", all_series, index=all_series.index(default),
                   format_func=lambda k: f"{k[0]} · {k[1]}  ({rank.get(k, 0)} events)")
cats = c2.multiselect("Show", list(CAT_LABEL), default=["real_event", "statistical", "master_data", "data_error"],
                      format_func=CAT_LABEL.get)

s = h[(h["SKU_ID"] == sel[0]) & (h["Region"] == sel[1])].sort_values("Date")
a = series_reg[(series_reg["SKU_ID"] == sel[0]) & (series_reg["Region"] == sel[1]) & series_reg["category"].isin(cats)]
fig = go.Figure()
fig.add_trace(go.Scatter(x=s["Date"], y=s["Units_Sold"], name="Shipped (clean)", mode="lines",
                         line=dict(color=T.HISTORY, width=2)))
if s["stockout"].any():
    fig.add_trace(go.Scatter(x=s["Date"], y=s["Demand"], name="Unconstrained demand", mode="lines",
                             line=dict(color=T.SERIES[1], width=1.5, dash="dot")))
yv = s.set_index("Date")["Demand"]
for c in cats:
    d = a[a["category"] == c].copy()
    if d.empty:
        continue
    d["y"] = d["Date_From"].map(yv).fillna(0)
    fig.add_trace(go.Scatter(
        x=d["Date_From"], y=d["y"], mode="markers", name=CAT_LABEL[c],
        marker=dict(size=11, color=CAT_COLOR[c], line=dict(color="white", width=2),
                    symbol={"data_error": "x", "real_event": "circle", "statistical": "diamond",
                            "master_data": "square"}[c]),
        customdata=d[["type", "reason", "action"]].fillna(""),
        hovertemplate="<b>%{customdata[0]}</b><br>%{customdata[1]}<br><i>Action:</i> %{customdata[2]}<extra></extra>"))
fig.update_layout(height=380, hovermode="closest", title=f"{sel[0]} · {sel[1]}",
                  xaxis=dict(type="category", nticks=16))
st.plotly_chart(fig, width="stretch")

# series-level facts (shutdowns, lost account, cycle)
facts = reg[(reg["SKU_ID"] == sel[0]) & (reg["Region"] == sel[1]) &
            reg["type"].isin(["holiday_shutdown", "lost_account", "ordering_cycle_change", "customer_switch"])]
if len(facts):
    st.markdown("**Series facts:** " + " · ".join(f"<span class='pill'>{t}</span> {r}"
                for t, r in zip(facts["type"], facts["reason"])), unsafe_allow_html=True)

# ---------------------------------------------------------------- summary
st.subheader("What was flagged")
c1, c2 = st.columns([2, 3])
summ = reg.groupby(["category", "type"]).agg(entries=("anomaly_id", "size"),
                                            rows=("rows_affected", "sum")).reset_index()
summ["category"] = summ["category"].map(CAT_LABEL)
c1.dataframe(summ.sort_values(["category", "entries"], ascending=[True, False]), hide_index=True,
             width="stretch", height=420)
ev_t = reg[reg["category"].isin(["real_event", "statistical"])].dropna(subset=["Date_From"])
m = ev_t.groupby([ev_t["Date_From"].str[:7], "type"]).size().unstack(fill_value=0)
top = ev_t["type"].value_counts().index[:7]
fig = go.Figure()
for i, t in enumerate(top):
    if t in m:
        fig.add_trace(go.Bar(x=m.index, y=m[t], name=t, marker=dict(color=T.SERIES[i])))
fig.update_layout(barmode="stack", height=420, title="Real events & outliers over time",
                  legend=dict(y=-0.25), xaxis=dict(type="category", nticks=12))
c2.plotly_chart(fig, width="stretch")

# ---------------------------------------------------------------- register
st.subheader("Anomaly register")
c1, c2 = st.columns(2)
fc = c1.multiselect("Category", sorted(reg["category"].unique()), format_func=CAT_LABEL.get)
ft = c2.multiselect("Type", sorted(reg["type"].unique()))
view = reg
if fc:
    view = view[view["category"].isin(fc)]
if ft:
    view = view[view["type"].isin(ft)]
st.dataframe(view.drop(columns=["Sales_Channel"]).head(5000), hide_index=True, width="stretch", height=360)
st.caption(f"{len(view):,} entries (first 5,000 shown) · full file on the Data download page.")
