import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import charts as CH
import data as D
import theme as T

st.title("Data health")
st.markdown("<div class='cap'>What was wrong in the raw ERP extract, how many rows it touched, and "
            "what the pipeline did. Source: <code>reports/data_quality.json</code> and the anomaly "
            "register.</div>", unsafe_allow_html=True)

dq = D.dq_report()
iss = pd.DataFrame(dq["issues"])
raw = D.raw_train_profile()
clean = D.history()
s = dq["summary"]

k = st.columns(4)
k[0].metric("Raw train rows", f"{s['raw_train_rows']:,}")
k[1].metric("Clean rows (one per Date·SKU·Region)", f"{s['clean_train_rows']:,}",
            f"{s['clean_train_rows'] - s['raw_train_rows']:+,}", delta_color="off")
err = iss[iss["severity"] == "error"]
k[2].metric("Issue types fixed", f"{len(err)}", help="Distinct issue types across all files")
k[3].metric("Series (SKU × region)", f"{s['series']:,}")

# ---------------------------------------------------------------- issues by type and file
st.subheader("Issues by type and file")
e = err.copy()
e["label"] = e["issue"].str.slice(0, 60)
e = e.sort_values("rows")
fig = go.Figure()
files = list(dict.fromkeys(e["file"]))
for i, fl in enumerate(files):
    d = e[e["file"] == fl]
    fig.add_trace(go.Bar(y=d["label"], x=d["rows"], name=fl, orientation="h",
                         marker=dict(color=T.SERIES[i], line=dict(color=T.SURFACE, width=1)),
                         customdata=d[["action"]],
                         hovertemplate="%{y}<br>%{x:,} rows<br>Action: %{customdata[0]}<extra></extra>"))
fig.update_layout(height=34 * len(e) + 80, hovermode="closest", xaxis=dict(type="log", title="rows affected (log scale)"),
                  margin=dict(l=8, r=8, t=10, b=8), legend=dict(y=-0.04))
st.plotly_chart(fig, width="stretch")
with st.expander("Full issue table (machine-readable report)"):
    st.dataframe(iss, width="stretch", hide_index=True)

# ---------------------------------------------------------------- before vs after
st.subheader("Before vs after cleaning")
cmap = {"Region": "Region", "Sales_Channel": "Sales_Channel", "Customer_Name": "Customer_Name",
        "SKU_ID": "SKU_ID", "Date": "Date"}
rows = []
for c, cc in cmap.items():
    rows.append({"field": c, "distinct values (raw)": raw["columns"][c]["distinct"],
                 "distinct values (clean)": clean[cc].nunique(),
                 "missing (raw)": raw["columns"][c]["missing"],
                 "missing (clean)": int(clean[cc].isna().sum())})
ba = pd.DataFrame(rows)
c1, c2 = st.columns([3, 2])
c1.dataframe(ba, hide_index=True, width="stretch")
c2.markdown(f"""
- **{raw['dup_record_ids']:,}** duplicate Record_IDs (reloads) → latest `Load_Timestamp` kept
- **{raw['units_missing']:,}** missing `Units_Sold` → recovered from revenue ÷ price where possible,
  otherwise treated as a *missing row* (never as zero)
- Dates in 7 formats + `2062` typo → one `YYYY-MM` format
- Prices: ×10 / ×100 / currency errors → SKU-year list price; revenue recomputed
- Macro: PMI ×0.1, auto production stored as fraction, duplicate month, gaps → fixed
""")

# ---------------------------------------------------------------- flagged rows over time
st.subheader("Where the errors sit in time")
reg = D.register()
de = reg[reg["category"] == "data_error"].dropna(subset=["Date_From"])
de = D.apply(de)
top = de["type"].value_counts().index[:6]
de = de[de["type"].isin(top)]
m = de.groupby([de["Date_From"].str[:4], "type"]).size().unstack(fill_value=0)
fig = go.Figure()
for i, t in enumerate(top):
    if t in m:
        fig.add_trace(go.Bar(x=m.index, y=m[t], name=t, marker=dict(color=T.SERIES[i],
                      line=dict(color=T.SURFACE, width=2))))
fig.update_layout(barmode="stack", height=300, yaxis_title="flagged rows", hovermode="x unified")
st.plotly_chart(fig, width="stretch")
st.caption("Row-level flags from the cleaning stage (filters apply). Errors are spread across years: "
           "they are extract/load problems, not business events.")

# ---------------------------------------------------------------- macro before/after
st.subheader("Macro indicators: raw vs clean")
rawm = pd.read_csv(D.ROOT / "data/raw/macro_indicators.csv")
cm = D.macro()
ind = st.selectbox("Indicator", [c for c in cm.columns if c not in ("Date", "Year", "Month")], index=1)
fig = go.Figure()
fig.add_trace(go.Scatter(x=rawm["Date"].astype(str), y=pd.to_numeric(rawm[ind], errors="coerce"),
                         name="raw", mode="lines+markers", line=dict(color=T.SERIES[1], width=1.5),
                         marker=dict(size=5)))
fig.add_trace(go.Scatter(x=cm["Date"], y=cm[ind], name="clean", line=dict(color=T.SERIES[0], width=2)))
fig.update_layout(height=300)
st.plotly_chart(fig, width="stretch")
