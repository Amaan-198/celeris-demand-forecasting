import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import charts as CH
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
fixes = reg[reg["category"] == "data_error"]
touched = fixes.dropna(subset=["Date_From"]).drop_duplicates(["Date_From", "SKU_ID", "Region"]).shape[0]
n_hist = len(clean)

ui.kpis(
    [
        ("Raw rows in the extract", f"{s['raw_train_rows']:,}", "train.csv as delivered"),
        ("Clean rows", f"{s['clean_train_rows']:,}", "one per month × SKU × region"),
        ("Rows corrected", f"{touched:,}", f"<b>{len(fixes):,}</b> fixes in the anomaly register"),
        ("Issue types found", f"{len(err)}", f"across {err['file'].nunique()} files"),
    ]
)
ui.note(
    "Clean rows drop reloaded duplicates (the latest load wins). The history used for forecasting has "
    f"{n_hist:,} rows: clean rows minus those whose units could not be recovered (kept as missing, never as "
    "zero), plus stockout months that have no sales row."
)

# ---------------------------------------------------------------- taxonomy
top = err.groupby("group")["rows"].sum().sort_values(ascending=False)
ui.section(
    f"Most fixes concern {top.index[0].lower()} ({top.iloc[0] / top.sum():.0%}), then {top.index[1].lower()} "
    f"({top.iloc[1] / top.sum():.0%})",
    "Source: reports/data_quality.json (machine-readable).",
)
tab = err.sort_values(["group", "rows"], ascending=[True, False])[["group", "issue", "file", "rows", "action"]]
ui.table(
    tab,
    column_config={
        "group": st.column_config.TextColumn("kind", width=120),
        "issue": st.column_config.TextColumn("issue", width=330),
        "file": st.column_config.TextColumn("file", width=140),
        "rows": st.column_config.ProgressColumn(
            "rows", format="%d", min_value=0, width=130, max_value=int(tab["rows"].max()), color=T.STEEL
        ),
        "action": st.column_config.TextColumn("action taken", width=400),
    },
)

# ---------------------------------------------------------------- before / after
fields = [
    ("Date", "Date"),
    ("SKU_ID", "SKU_ID"),
    ("Customer_Name", "Customer_Name"),
    ("Region", "Region"),
    ("Sales_Channel", "Sales_Channel"),
]
ba = pd.DataFrame(
    [
        {
            "field": f.replace("_", " "),
            "raw": raw["columns"][f]["distinct"],
            "clean": clean[c].nunique(),
            "missing_raw": raw["columns"][f]["missing"],
        }
        for f, c in fields
    ]
)
ui.section(
    f"Cleaning collapsed {ba['raw'].sum():,} distinct labels to {ba['clean'].sum():,}",
    "Every extra value was a spelling, format or typo variant of a real one.",
)
c1, c2 = st.columns([2.2, 1], gap="large")
with c1:
    fig = go.Figure()
    for r in ba.itertuples():
        fig.add_trace(
            go.Scatter(
                x=[r.clean, r.raw],
                y=[r.field] * 2,
                mode="lines",
                line=dict(color=T.RULE, width=3),
                hoverinfo="skip",
                showlegend=False,
            )
        )
    fig.add_trace(
        go.Scatter(
            x=ba["raw"],
            y=ba["field"],
            mode="markers+text",
            name="raw extract",
            marker=dict(size=11, color=T.AMBER, line=dict(color="white", width=1.5)),
            text=[f"{v:,}" for v in ba["raw"]],
            textposition="middle right",
            textfont=dict(color=T.INK2, size=11.5),
            hovertemplate="%{y}: %{x:,} distinct values in the raw extract<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=ba["clean"],
            y=ba["field"],
            mode="markers+text",
            name="clean",
            marker=dict(size=11, color=T.INK, line=dict(color="white", width=1.5)),
            text=[f"{v:,}" for v in ba["clean"]],
            textposition="middle left",
            textfont=dict(color=T.INK, size=11.5),
            hovertemplate="%{y}: %{x:,} distinct values after cleaning<extra></extra>",
        )
    )
    fig.update_layout(
        height=290,
        hovermode="closest",
        yaxis=dict(ticksuffix="  "),
        xaxis={**CH.log_axis("distinct values (log scale)"), "range": [np.log10(2), np.log10(6000)]},
    )
    ui.chart(fig)
with c2:
    st.markdown(
        f"""
<div class='lede' style='margin-top:1.2rem'>
<b>{raw["dup_record_ids"]:,}</b> rows were loaded twice; the latest load wins.<br><br>
<b>{raw["units_missing"]:,}</b> rows had no units. Where revenue and price were known the units were
recovered; otherwise the row is treated as <i>missing</i>, never as a zero order.<br><br>
<b>{raw["columns"]["Region"]["missing"]:,}</b> rows had no region; it was inferred from the SKU and customer.
</div>""",
        unsafe_allow_html=True,
    )

# ---------------------------------------------------------------- raw vs clean
gal = D.cleaning_gallery()
if len(gal):
    flags = D.apply(D.load("train_clean"))["dq_flags"].fillna("")
    n_units = int(flags.str.contains("units_scale_error|units_negative|units_comma|units_recovered").sum())
    ui.section(
        f"Raw vs clean, one real record per error: {n_units:,} rows had wrong or missing units, "
        "each one a distorted demand point"
    )
    ui.table(
        gal.drop(columns="field"),
        max_rows=len(gal),
        column_config={
            "error": st.column_config.TextColumn("error", width=280),
            "rows": st.column_config.ProgressColumn(
                "rows", format="%d", min_value=0, max_value=int(gal["rows"].max()), width=120, color=T.STEEL
            ),
            "raw": st.column_config.TextColumn("raw extract", width=190),
            "clean": st.column_config.TextColumn("clean", width=250),
            "record": st.column_config.TextColumn("record", width=110),
        },
    )
    ui.note(
        "Each row is a real record from the extract (loaded once, so the raw value is unambiguous). Quotes mark "
        "stray spaces. Rows count every clean row with that fix; one row can have several."
    )

# ---------------------------------------------------------------- macro
ui.section("Macro indicators: clean series (line) and the raw values that were corrected (amber)")
rawm = pd.read_csv(D.A.path("macro_raw"))
cm = D.macro()
ind = st.selectbox(
    "Indicator",
    [c for c in cm.columns if c not in ("Date", "Year", "Month")],
    index=1,
    format_func=lambda c: c.replace("_", " "),
)
r = rawm.assign(raw=pd.to_numeric(rawm[ind], errors="coerce"))[["Date", "raw"]]
j = cm[["Date", ind]].merge(r.drop_duplicates("Date"), on="Date", how="left")
diff = j[((j["raw"] - j[ind]).abs() > 1e-6 * (1 + j[ind].abs())) | j["raw"].isna()]
dates = pd.to_datetime(cm["Date"])
fig = go.Figure()
fig.add_trace(
    go.Scatter(
        x=dates,
        y=cm[ind],
        name="clean",
        mode="lines",
        line=dict(color=T.HISTORY, width=1.8),
        hovertemplate="%{x|%b %Y}: %{y:.2f}<extra>clean</extra>",
    )
)
fig.add_trace(
    go.Scatter(
        x=pd.to_datetime(diff["Date"]),
        y=diff["raw"].fillna(diff[ind]),
        name="raw value corrected",
        mode="markers",
        marker=dict(size=9, color=T.AMBER, symbol="circle-open", line=dict(width=2)),
        customdata=np.c_[diff[ind], diff["raw"].isna()],
        hovertemplate="%{x|%b %Y}: raw %{y:.2f} → clean %{customdata[0]:.2f}<extra></extra>",
    )
)
lo, hi = float(np.nanmin([cm[ind].min(), diff["raw"].min()])), float(np.nanmax([cm[ind].max(), diff["raw"].max()]))
pad = (hi - lo) * 0.08
CH.add_projection_zone(
    fig,
    dates[dates >= pd.Timestamp(D.window().start)],
    hi + pad,
    bottom=min(lo - pad, 0) if lo < 0 else 0,
    label="Given for the forecast window",
    label_inside=False,
)
CH.zone_to_back(fig)
fig.update_layout(
    height=300,
    yaxis=dict(title=None),
    xaxis=dict(type="date", range=[dates.min(), dates.max() + pd.DateOffset(days=20)]),
)
ui.chart(fig)
ui.note(f"{len(diff)} corrected values for this indicator. Indicators drive scenarios, not the point forecast.")
