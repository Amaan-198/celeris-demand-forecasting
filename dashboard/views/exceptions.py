from textwrap import fill

import streamlit as st

import charts as CH
import data as D
import theme as T
import ui
from celeris.planning import exceptions as EX

w = D.window()
table, ex = EX.exception_list(D.apply(D.history()), D.apply(D.forecast()), D.apply(D.register()), w)
if table.empty:
    st.info("No forecast for this selection. Clear a filter to see more series.")
    st.stop()
ui.summary(
    f"Review <b>{len(ex):,} of {len(table):,} SKU-region pairs</b>, with <b>{CH.fmt(ex['at_stake'].sum())} units at "
    "stake</b>. "
    "Confirm customer changes and planning assumptions before releasing the orders."
)

ui.kpis(
    [
        ("SKU-region pairs to review", f"{len(ex):,}", f"of {len(table):,} in this selection"),
        ("Units at stake", CH.fmt(ex["at_stake"].sum()), f"forecast vs run-rate, {w.months} months"),
        ("Lost accounts", f"{int(table[EX.LOST].sum())}", "forecast set to zero"),
        ("Large moves", f"{int((table[EX.UP] | table[EX.DOWN]).sum())}", "forecast ±30% vs the last 12 months"),
    ]
)

cnt = table.loc[ex.index, EX.RULES].sum()
cnt = cnt[cnt > 0].astype(int)
fig = CH.ranked_bars(
    cnt, "Why SKU-region pairs are flagged", color=T.AMBER, hover="%{y}: %{x:,} pairs", height=70 + 40 * len(cnt)
)
fig.update_yaxes(
    tickmode="array",
    tickvals=cnt.index,
    ticktext=[fill(s, width=32).replace("\n", "<br>") for s in cnt.index],
    ticksuffix="",
    ticklabelstandoff=14,
)
event = ui.chart(fig, key="reasons", select=True)
ui.source(
    "Source: planner exception rules applied to pipeline history, forecast and anomaly register. "
    "A SKU-region pair can have several flags."
)
picked = sorted({p["y"] for p in (event.selection.points if event else [])})
view = ex if not picked else ex[table.loc[ex.index, picked].any(axis=1)]
ui.note(
    f"Showing the {len(view):,} SKU-region pairs flagged for: {'; '.join(picked).lower()}. Double-click the chart to "
    "show all."
    if picked
    else "Click a bar to list only those SKU-region pairs. Largest units at stake first."
)

out = view.reset_index()[
    ["SKU_ID", "Region", "customer", "at_stake", "change", "run_rate", "fc_month", "tags", "family", "channel"]
]
out["at_stake"] = out["at_stake"].round().astype(int)
csv = out.copy()  # the download keeps plain numbers
# launches have no recent demand: show a dash, not "None" (st.dataframe prints a missing number as None)
out["change"] = ui.num_text(out["change"] * 100, "{:+.1f}%")  # one decimal: -29.6% is not a 30% move
out["run_rate"] = ui.num_text(out["run_rate"], "{:,.1f}")
ui.table(
    # Keep the reason and units at stake visible before the secondary context on narrower screens.
    out[["SKU_ID", "Region", "customer", "tags", "at_stake", "change", "run_rate", "fc_month", "family"]],
    14,
    column_config={
        "SKU_ID": st.column_config.TextColumn("SKU", width=75),
        "Region": st.column_config.TextColumn("region", width=145),
        "customer": st.column_config.TextColumn(width=165),
        "at_stake": st.column_config.NumberColumn("units at stake", format="localized", width=95),
        "change": st.column_config.TextColumn("change", alignment="right", width=65),
        "run_rate": st.column_config.TextColumn(
            "recent / month", alignment="right", help="average of the last 12 months", width=110
        ),
        "fc_month": st.column_config.NumberColumn("forecast / month", format="%.1f", width=120),
        "tags": st.column_config.TextColumn("why", width=180),
        "family": st.column_config.TextColumn(width=190),
    },
)
st.download_button("Download this list (CSV)", csv.to_csv(index=False).encode(), "planner_exceptions.csv", "text/csv")
ui.method(
    "Units at stake = the absolute difference between the window's forecast and recent monthly demand "
    "extended over the same window. It is a review priority, not an estimate of avoidable loss. "
    "Launches have no recent run-rate; their change is left blank."
)
