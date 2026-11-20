import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import data as D
import theme as T
import ui

dq = D.dq_report()
iss = pd.DataFrame(dq["issues"])
raw = D.raw_train_profile()
clean = D.history()
reg = D.register()
s = dq["summary"]

GROUPS = [  # (group, keywords in the issue text)
    ("Dates", ["Date", "Year/Month"]),
    ("Duplicates", ["duplicate", "reloaded"]),
    ("Labels and keys", ["label", "Region", "Business_Unit"]),
    ("Missing values", ["missing", "placeholder"]),
    ("Units", ["Units_Sold", "units"]),
    ("Prices and revenue", ["Price", "Revenue"]),
]


def group_of(r) -> str:
    if r["file"] == "macro_indicators.csv":
        return "Macro indicators"
    for g, kws in GROUPS:
        if any(k.lower() in r["issue"].lower() for k in kws):
            return g
    return "Other"


err = iss[(iss["severity"] == "error") | iss["issue"].str.contains("reloaded|placeholder")].copy()
err["group"] = err.apply(group_of, axis=1)
touched = reg[reg["category"] == "data_error"].dropna(subset=["Date_From"]) \
    .drop_duplicates(["Date_From", "SKU_ID", "Region"]).shape[0]

ui.kpis([
    ("Raw rows in the extract", f"{s['raw_train_rows']:,}", "train.csv as delivered"),
    ("Clean rows", f"{s['clean_train_rows']:,}", "one per month × SKU × region", True),
    ("Rows corrected", f"{touched:,}", f"<b>{touched / s['clean_train_rows']:.1%}</b> of clean rows had a fix"),
    ("Issue types found", f"{len(err)}", f"across {err['file'].nunique()} files"),
])

# ---------------------------------------------------------------- taxonomy
ui.section("Issues by kind", "Each issue, how many rows it touched, and what the pipeline did about it. "
                             "Source: reports/data_quality.json (machine-readable).")
gt = err.groupby("group")["rows"].sum().sort_values()
if True:
    fig = go.Figure(go.Bar(x=gt.values, y=gt.index, orientation="h", marker=dict(color=T.FORECAST),
                           text=[f"{v:,}" for v in gt.values], textposition="outside", cliponaxis=False,
                           hovertemplate="%{y}: %{x:,} rows<extra></extra>"))
    fig.update_layout(title="Rows affected by kind", height=280, hovermode="closest",
                      xaxis=dict(visible=False, range=[0, gt.max() * 1.3]), yaxis=dict(ticksuffix="  "))
    ui.chart(fig)
if True:
    tab = err.sort_values(["group", "rows"], ascending=[True, False])[["group", "issue", "file", "rows", "action"]]
    st.dataframe(tab, hide_index=True, width="stretch", height=420,
                 column_config={"group": st.column_config.TextColumn("kind", width=140),
                                "issue": st.column_config.TextColumn("issue", width=380),
                                "file": st.column_config.TextColumn("file", width=150),
                                "rows": st.column_config.ProgressColumn("rows", format="%d", min_value=0,
                                                                        max_value=int(tab["rows"].max())),
                                "action": st.column_config.TextColumn("action taken", width=330)})

# ---------------------------------------------------------------- before / after
ui.section("Before and after", "Distinct values per field in the raw extract and after cleaning (log scale). "
                               "Every extra value was a spelling, format or typo variant of a real one.")
fields = [("Date", "Date"), ("SKU_ID", "SKU_ID"), ("Customer_Name", "Customer_Name"),
          ("Region", "Region"), ("Sales_Channel", "Sales_Channel")]
ba = pd.DataFrame([{"field": f.replace("_", " "), "raw": raw["columns"][f]["distinct"],
                    "clean": clean[c].nunique(), "missing_raw": raw["columns"][f]["missing"]} for f, c in fields])
c1, c2 = st.columns([2.2, 1], gap="large")
with c1:
    fig = go.Figure()
    for r in ba.itertuples():
        fig.add_trace(go.Scatter(x=[r.clean, r.raw], y=[r.field] * 2, mode="lines",
                                 line=dict(color=T.RULE, width=3), hoverinfo="skip", showlegend=False))
    fig.add_trace(go.Scatter(x=ba["raw"], y=ba["field"], mode="markers+text", name="raw extract",
                             marker=dict(size=11, color=T.AMBER, line=dict(color="white", width=1.5)),
                             text=[f"{v:,}" for v in ba["raw"]], textposition="middle right",
                             textfont=dict(color=T.INK2, size=11.5),
                             hovertemplate="%{y}: %{x:,} distinct values in the raw extract<extra></extra>"))
    fig.add_trace(go.Scatter(x=ba["clean"], y=ba["field"], mode="markers+text", name="clean",
                             marker=dict(size=11, color=T.FORECAST, line=dict(color="white", width=1.5)),
                             text=[f"{v:,}" for v in ba["clean"]], textposition="middle left",
                             textfont=dict(color=T.INK, size=11.5),
                             hovertemplate="%{y}: %{x:,} distinct values after cleaning<extra></extra>"))
    fig.update_layout(height=290, hovermode="closest", xaxis=dict(type="log", title="distinct values",
                      range=[np.log10(2), np.log10(6000)], showspikes=False), yaxis=dict(ticksuffix="  "))
    ui.chart(fig)
with c2:
    st.markdown(f"""
<div class='lede' style='margin-top:1.2rem'>
<b>{raw['dup_record_ids']:,}</b> rows were loaded twice; the latest load wins.<br><br>
<b>{raw['units_missing']:,}</b> rows had no units. Where revenue and price were known the units were
recovered; otherwise the row is treated as <i>missing</i>, never as a zero order.<br><br>
<b>{raw['columns']['Region']['missing']:,}</b> rows had no region; it was inferred from the SKU and customer.
</div>""", unsafe_allow_html=True)

# ---------------------------------------------------------------- time
ui.section("When the errors happened", "Corrected rows per year by kind. Errors are spread evenly over time — "
                                       "they come from the extract and load, not from business events.")
de = D.apply(reg[reg["category"] == "data_error"].dropna(subset=["Date_From"]))
KIND = {"date_format": "Dates", "date_typo": "Dates", "year_month_mismatch": "Dates",
        "label_variant": "Labels and keys", "master_conflict": "Labels and keys",
        "missing_value": "Missing values", "units_missing": "Missing values",
        "units_format": "Units", "units_sign": "Units", "units_scale": "Units",
        "price_error": "Prices and revenue", "revenue_mismatch": "Prices and revenue",
        "revenue_scale": "Prices and revenue"}
de["kind"] = de["type"].map(KIND).fillna("Other")
m = de.groupby([de["Date_From"].str[:4], "kind"]).size().unstack(fill_value=0)
order = ["Labels and keys", "Dates", "Missing values", "Prices and revenue", "Units"]
fig = go.Figure()
for i, k in enumerate([k for k in order if k in m]):
    fig.add_trace(go.Bar(x=m.index, y=m[k], name=k, marker=dict(color=T.SERIES[i], line=dict(color=T.PAPER, width=1.5)),
                         hovertemplate="%{x}: %{y:,} rows<extra>" + k + "</extra>"))
fig.update_layout(barmode="stack", height=320, yaxis=dict(title=None), xaxis=dict(showspikes=False),
                  legend=dict(traceorder="normal"))
ui.chart(fig)

# ---------------------------------------------------------------- macro
ui.section("Macro indicators", "Clean series (line) with the raw values that were corrected (amber).")
rawm = pd.read_csv(D.ROOT / "data/raw/macro_indicators.csv")
cm = D.macro()
ind = st.selectbox("Indicator", [c for c in cm.columns if c not in ("Date", "Year", "Month")], index=1,
                   format_func=lambda c: c.replace("_", " "))
r = rawm.assign(raw=pd.to_numeric(rawm[ind], errors="coerce"))[["Date", "raw"]]
j = cm[["Date", ind]].merge(r.drop_duplicates("Date"), on="Date", how="left")
diff = j[((j["raw"] - j[ind]).abs() > 1e-6 * (1 + j[ind].abs())) | j["raw"].isna()]
fig = go.Figure()
fig.add_trace(go.Scatter(x=cm["Date"], y=cm[ind], name="clean", mode="lines", line=dict(color=T.HISTORY, width=1.8)))
fig.add_trace(go.Scatter(x=diff["Date"], y=diff["raw"].fillna(diff[ind]), name="raw value corrected",
                         mode="markers", marker=dict(size=9, color=T.AMBER, symbol="circle-open", line=dict(width=2)),
                         customdata=np.c_[diff[ind]],
                         hovertemplate="%{x}: raw %{y} → clean %{customdata[0]:.2f}<extra></extra>"))
fig.add_vrect(x0="2026-11", x1=cm["Date"].max(), fillcolor="#e6ecf6", opacity=0.5, line_width=0, layer="below")
fig.update_layout(height=300, xaxis=dict(type="category", nticks=12))
ui.chart(fig)
ui.note(f"{len(diff)} corrected values for this indicator. Indicators are given for the forecast window "
        "(shaded) and are used for scenarios, not in the point forecast.")
