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

ui.kpis(
    [
        ("Series to review", f"{len(ex):,}", f"of {len(table):,} in this selection", True),
        (
            "Units at stake",
            f"{ex['at_stake'].sum():,.0f}",
            f"gap between forecast and recent run-rate, {w.months} months",
        ),
        ("Lost accounts", f"{int(table[EX.LOST].sum())}", "forecast set to zero"),
        ("Large moves", f"{int((table[EX.UP] | table[EX.DOWN]).sum())}", "forecast ±30% vs the last 12 months"),
    ]
)

cnt = table.loc[ex.index, EX.RULES].sum()
cnt = cnt[cnt > 0].astype(int)
event = ui.chart(
    CH.ranked_bars(cnt, "Why series are flagged", color=T.AMBER, hover="%{y}: %{x:,} series"),
    key="reasons",
    select=True,
)
picked = sorted({p["y"] for p in (event.selection.points if event else [])})
view = ex if not picked else ex[table.loc[ex.index, picked].any(axis=1)]
ui.note(
    f"Showing the {len(view):,} series flagged for: {'; '.join(picked).lower()}. Double-click the chart to show all."
    if picked
    else "Click a bar to list only those series. Largest units at stake first."
)

out = view.reset_index()[
    ["SKU_ID", "Region", "customer", "at_stake", "change", "run_rate", "fc_month", "reasons", "family", "channel"]
]
out["change"] = out["change"] * 100
ui.table(
    out,
    14,
    column_config={
        "SKU_ID": "SKU",
        "Region": "region",
        "reasons": st.column_config.TextColumn("why", width=380),
        "run_rate": st.column_config.NumberColumn("last 12 months, per month", format="%.1f"),
        "fc_month": st.column_config.NumberColumn("forecast, per month", format="%.1f"),
        "change": st.column_config.NumberColumn("change", format="%+.0f%%"),
        "at_stake": st.column_config.NumberColumn("units at stake", format="localized"),
    },
)
st.download_button("Download this list (CSV)", out.to_csv(index=False).encode(), "planner_exceptions.csv", "text/csv")
