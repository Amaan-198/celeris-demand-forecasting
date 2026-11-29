import streamlit as st

import data as D
import ui


@st.cache_data(show_spinner=False, max_entries=16)
def csv_bytes(name: str, filt: tuple) -> bytes:
    return ITEMS[name][1]().to_csv(index=False).encode()


ITEMS = {
    "forecast_detailed.csv": (
        "Forecast with P10/P50/P90, revenue and explanation flags",
        lambda: D.apply(D.forecast()),
    ),
    "submission.csv": (
        "Submission file: Date, SKU_ID, Region, Units_Sold_Forecast",
        lambda: D.apply(D.forecast())[["Date", "SKU_ID", "Region", "Units_Sold_Forecast"]],
    ),
    "history_clean.csv": (
        "Clean history with requested demand (unconstrained by stockouts)",
        lambda: D.apply(D.history()),
    ),
    "anomaly_register.csv": ("Anomaly register", lambda: D.apply(D.register())),
    "backtest_rows.csv": ("Backtest forecasts and actuals, all methods", lambda: D.apply(D.backtest()[0])),
    "leadlag.csv": ("Macro lead/lag correlations", lambda: D.insights("leadlag.csv")),
    "intermittency.csv": (
        "Ordering cycle and intermittency class per SKU and region",
        lambda: D.insights("intermittency.csv"),
    ),
}
ui.summary(
    f"<b>{len(ITEMS)} CSV extracts</b> and the data-quality report make the planning evidence available for review. "
    "Forecast and history extracts follow the filters; macro correlations and intermittency cover the full data set."
)

st.markdown(
    f"<div class='lede'>Selection: {D.filter_caption()}. Files are generated when you click.</div>",
    unsafe_allow_html=True,
)
filt = tuple((k, tuple(v)) for k, v in D.active_filters().items())
for name, (label, fn) in ITEMS.items():
    c1, c2 = st.columns([5, 1], vertical_alignment="center")
    c1.markdown(f"**{label}**  \n<span class='note'>{name}, {len(fn()):,} rows</span>", unsafe_allow_html=True)
    c2.download_button("Download", lambda n=name: csv_bytes(n, filt), name, "text/csv", key=name, width="stretch")
c1, c2 = st.columns([5, 1], vertical_alignment="center")
c1.markdown("**Data-quality report**  \n<span class='note'>data_quality.json</span>", unsafe_allow_html=True)
c2.download_button(
    "Download", D.A.path("dq_report").read_bytes(), "data_quality.json", "application/json", width="stretch"
)
