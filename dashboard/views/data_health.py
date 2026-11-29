import re
from textwrap import fill

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import charts as CH
import data as D
import theme as T
import ui
from celeris.analysis import cleaning_examples as CE
from celeris.data import clean as CL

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
ui.summary(
    f"The extract has <b>{s['raw_train_rows']:,} rows</b>; cleaning leaves <b>{s['clean_train_rows']:,}</b>. "
    "Repair the records before reading changes in orders as changes in demand."
)

ui.kpis(
    [
        ("Raw rows in the extract", f"{s['raw_train_rows']:,}", "train.csv as delivered"),
        dict(
            label="Clean rows",
            value=f"{s['clean_train_rows']:,}",
            delta=f"{s['clean_train_rows'] - s['raw_train_rows']:+,} vs the delivered extract",
            sub=f"one per month × SKU × region; {raw['dup_record_ids']:,} reloaded duplicates dropped"
            + (
                f", {s['raw_train_rows'] - s['clean_train_rows'] - raw['dup_record_ids']:,} rows whose region "
                "could not be inferred"
                if s["raw_train_rows"] - s["clean_train_rows"] > raw["dup_record_ids"]
                else ""
            ),
        ),
        ("Rows corrected", f"{touched:,}", f"<b>{len(fixes):,}</b> fixes in the anomaly register"),
        ("Issue types found", f"{len(err)}", f"across {err['file'].nunique()} files"),
    ]
)
ui.note(
    "Clean rows drop reloaded duplicates (the latest load wins). The history used for forecasting has "
    f"{n_hist:,} rows: clean rows minus those whose units could not be recovered (kept as missing, never as "
    "zero), plus stockout months that have no sales row."
)

# ---------------------------------------------------------------- one series, as delivered and clean
flags = D.apply(D.load("train_clean"))["dq_flags"].fillna("")
n_units = int(flags.str.contains("units_scale_error|units_negative|units_comma|units_recovered").sum())
ru = D.raw_units()
keys = set(zip(clean["SKU_ID"], clean["Region"]))
rank = [k for k in CE.unit_fix_series(D.apply(D.load("train_clean")), ru).index if k in keys]
if rank:
    ui.section(
        f"{n_units:,} rows had wrong or missing units: "
        f"{T.span('as delivered', T.AMBER)} and {T.span('clean', T.HISTORY)} tell different stories",
        "One SKU in one region as the extract delivered it and after cleaning. Units were checked against revenue ÷ "
        "list price: "
        "a power-of-ten slip, a sign error or a blank that revenue can fill is fixed; a value that reconciles is "
        "kept, however unusual.",
    )
    c1, _ = st.columns([1.3, 2])
    pick = c1.selectbox(
        "SKU and region with fixed units (most kinds of fix first)", rank, format_func=lambda k: f"{k[0]}, {k[1]}"
    )
    tc = D.load("train_clean")
    cs = tc[(tc["SKU_ID"] == pick[0]) & (tc["Region"] == pick[1])].sort_values("Date")
    rs = ru[(ru["SKU_ID"] == pick[0]) & (ru["Region"] == pick[1])]
    delivered = CE.as_delivered(cs, rs)
    x = pd.to_datetime(cs["Date"])
    fixed = cs["Date"].isin(rs["Date"]).to_numpy()
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=x,
            y=delivered.to_numpy(),
            name="As delivered",
            mode="lines",
            line=dict(color=T.AMBER, width=1.4),
            connectgaps=False,
            hovertemplate="%{x|%b %Y}: %{y:,.0f} in the extract<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=x,
            y=cs["Units_Sold"],
            name="Clean",
            mode="lines",
            line=dict(color=T.HISTORY, width=1.8),
            hovertemplate="%{x|%b %Y}: %{y:,.0f} after cleaning<extra></extra>",
        )
    )
    why = (
        cs["dq_flags"]
        .fillna("")
        .map(lambda f: "; ".join(CL.describe_flag(c) for c in f.split(";") if c.startswith("units")))
    )
    raw_txt = cs["Date"].map(rs.set_index("Date")["raw"]).fillna("")
    fig.add_trace(
        go.Scatter(
            x=x[fixed],
            y=cs["Units_Sold"][fixed],
            name="Fixed",
            mode="markers",
            marker=dict(size=9, color=T.AMBER, symbol="circle-open", line=dict(width=2)),
            customdata=np.c_[raw_txt[fixed], why[fixed]],
            hovertemplate="%{x|%b %Y}: recorded as %{customdata[0]}, clean %{y:,.0f}<br>%{customdata[1]}"
            "<extra></extra>",
        )
    )
    fig.add_hline(y=0, line=dict(color=T.AXIS, width=1))
    low = min(delivered.min(), cs["Units_Sold"].min(), 0)
    high = max(delivered.max(), cs["Units_Sold"].max(), 1)
    spread = high - low
    repairs = cs.assign(reason=why).loc[fixed].drop_duplicates("reason").head(2)
    for i, r in enumerate(repairs.itertuples()):
        label_date = x.min() + (x.max() - x.min()) * (0.22 + i * 0.46)
        fig.add_annotation(
            x=pd.Timestamp(r.Date),
            y=r.Units_Sold,
            ax=label_date,
            ay=high + spread * 0.35,
            axref="x",
            ayref="y",
            text=fill(r.reason, width=28).replace("\n", "<br>"),
            showarrow=True,
            arrowhead=0,
            arrowwidth=0.8,
            arrowcolor=T.INK2,
            xanchor="center",
            align="left",
            font=dict(size=11.5, color=T.INK2),
        )
    fig.update_layout(
        height=400,
        showlegend=False,
        hovermode="closest",
        xaxis=dict(type="date"),
        yaxis=dict(title=None, range=[low - spread * 0.05, high + spread * 0.7]),
    )
    ui.chart(fig)
    ui.source(
        "Amber: the extract as delivered (a break where units were blank). Grey: after cleaning. Circles mark "
        "the fixed months; hover one for the recorded value and the fix."
    )
    ui.method(
        "Source: cleaned sales and raw unit records. Unit repairs require agreement with revenue ÷ list price; "
        "unusual values that reconcile are retained. Callouts mark two of the repaired months."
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
    f"Cleaning collapsed {T.span(f'{ba.raw.sum():,} raw labels', T.AMBER)} "
    f"to {T.span(f'{ba.clean.sum():,} clean labels', T.HISTORY)}",  # amber as delivered, grey clean, as above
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
            marker=dict(size=11, color=T.HISTORY, line=dict(color="white", width=1.5)),
            text=[f"{v:,}" for v in ba["clean"]],
            textposition="middle left",
            textfont=dict(color=T.INK2, size=11.5),
            hovertemplate="%{y}: %{x:,} distinct values after cleaning<extra></extra>",
        )
    )
    fig.update_layout(
        height=290,
        showlegend=False,
        hovermode="closest",
        yaxis=dict(ticksuffix="  "),
        xaxis={**CH.log_axis("distinct values (log scale)"), "range": [np.log10(2), np.log10(6000)]},
    )
    ui.chart(fig)
    ui.source("Source: raw extract profile and cleaned sales. Both ends are labelled; the axis is logarithmic.")
# counts after removing reloaded duplicates, so they add up with the register and the table below
miss = reg[reg["type"] == "units_missing"]["reason"].fillna("")
n_unrec = int(miss.str.contains("not recoverable").sum())
n_rec = len(miss) - n_unrec
n_region = int((reg["reason"].fillna("") == "Region missing").sum())
n_noregion = max(s["raw_train_rows"] - s["clean_train_rows"] - raw["dup_record_ids"], 0)  # dropped: no region
with c2:
    st.markdown(
        f"""
<div class='lede' style='margin-top:1.2rem'>
<b>{raw["dup_record_ids"]:,}</b> rows were loaded twice; the latest load wins.<br><br>
<b>{n_rec + n_unrec:,}</b> rows had no units (blank or a "-" placeholder). {n_rec:,} were recovered as
revenue ÷ list price; the other {n_unrec:,} stay <i>missing</i>, never a zero order.<br><br>
<b>{n_region + n_noregion:,}</b> rows had no region: {n_region:,} were inferred from the SKU and customer
{f"and {n_noregion:,} could not be placed" if n_noregion else ""}.
</div>""",
        unsafe_allow_html=True,
    )

# ---------------------------------------------------------------- missing units: one closed ERP incident
missing = D.story()["unrecoverable"]
if len(missing):
    total = int(missing["rows"].sum())
    dates = sorted(missing["Date"].unique())
    regions = ", ".join(sorted(missing["Region"].unique()))
    channels = ", ".join(sorted(missing["Sales_Channel"].unique()))
    ui.section(f"All {total:,} unrecoverable rows belong to one ERP migration")
    ui.wwd(
        f"The missing units are confined to <b>{regions}</b>, <b>{channels}</b>, "
        f"from <b>{pd.Period(dates[0], 'M'):%b %Y}</b> to <b>{pd.Period(dates[-1], 'M'):%b %Y}</b>.",
        "A missing transaction would create a false demand collapse if it were read as a zero order.",
        "Keep these units missing. The incident ends with the migration; do not project a recurring dip.",
        "One documented data incident.",
    )
    erp = missing.pivot_table(index="Sales_Channel", columns="Date", values="rows", aggfunc="sum").fillna(0).astype(int)
    erp.columns = [pd.Period(c, "M").strftime("%b %Y") for c in erp.columns]
    erp["Total"] = erp.sum(axis=1)
    ui.text_table(
        erp.rename_axis("Channel").reset_index(),
        align={c: "right" for c in erp.columns},
        widths={"Channel": "40%"},
    )
    ui.source("Rows whose units were missing and could not be recovered; whole data set, independent of filters.")
    ui.method(
        "Rows present in the extract whose units cannot be recovered are counted here. Deleted rows are a "
        "separate issue and are excluded. The dates and scope match the ERP migration in the events calendar."
    )

# ---------------------------------------------------------------- raw vs clean
gal = D.cleaning_gallery()
if len(gal):
    ui.section(
        f"Raw vs clean: one real record for each of the {len(gal)} kinds of error in the sales extract",
        "Largest first. Labels and formats would have split one product or customer into several; units, prices "
        "and revenue would have distorted demand and value.",
    )
    ui.table(
        gal.drop(columns="field"),
        max_rows=len(gal),
        column_config={
            "error": st.column_config.TextColumn("error", width=280),
            "rows": st.column_config.ProgressColumn(
                "rows", format="localized", min_value=0, max_value=int(gal["rows"].max()), width=120, color=T.STEEL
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

# ---------------------------------------------------------------- taxonomy
top = err.groupby("group")["rows"].sum().sort_values(ascending=False)
exp = st.expander(
    f"All {len(err)} issue types by file: most fixes concern {top.index[0].lower()} ({top.iloc[0] / top.sum():.0%}), "
    f"then {top.index[1].lower()} ({top.iloc[1] / top.sum():.0%}). Source: reports/data_quality.json"
)
tab = err.sort_values(["group", "rows"], ascending=[True, False])[["group", "issue", "file", "rows", "action"]]
exp.dataframe(
    tab,
    hide_index=True,
    width="stretch",
    row_height=ui.ROW,
    height=ui.ROW * (len(tab) + 1) + 3,
    column_config={
        "group": st.column_config.TextColumn("kind", width=120),
        "issue": st.column_config.TextColumn("issue", width=330),
        "file": st.column_config.TextColumn("file", width=140),
        "rows": st.column_config.ProgressColumn(
            "rows", format="localized", min_value=0, width=130, max_value=int(tab["rows"].max()), color=T.STEEL
        ),
        "action": st.column_config.TextColumn("action taken", width=400),
    },
)

# ---------------------------------------------------------------- macro file
macro_issues = iss[iss["file"] == "macro_indicators.csv"]
if len(macro_issues):
    ui.note(
        f"Macro indicators: {int(macro_issues['rows'].sum())} values corrected ("
        # the cleaning log writes multipliers as "x100"; show them with the multiplication sign like the rest
        + re.sub(
            r"\bx(?=\d)", "×", "; ".join(f"{r.issue.replace('_', ' ')}: {r.action}" for r in macro_issues.itertuples())
        )
        + "). They feed the what-if scenarios, not the point forecast."
    )
