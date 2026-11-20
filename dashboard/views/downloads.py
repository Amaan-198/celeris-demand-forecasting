import streamlit as st

import data as D

st.title("Data download")
st.markdown(f"<div class='cap'>Filtered extracts follow the sidebar filters ({D.filter_caption()}). "
            "Full files are the pipeline outputs on disk.</div>", unsafe_allow_html=True)

items = [
    ("Forecast with P10/P50/P90, flags and revenue", lambda: D.apply(D.forecast()), "forecast_detailed.csv"),
    ("Submission (Date, SKU_ID, Region, Units_Sold_Forecast)",
     lambda: D.apply(D.forecast())[["Date", "SKU_ID", "Region", "Units_Sold_Forecast"]], "submission.csv"),
    ("Clean history incl. unconstrained demand", lambda: D.apply(D.history()), "history_clean.csv"),
    ("Anomaly register", lambda: D.apply(D.register()), "anomaly_register.csv"),
    ("Backtest rows (all models)", lambda: D.apply(D.backtest()[0]), "backtest_rows.csv"),
    ("Macro lead/lag table", lambda: D.insights("leadlag.csv"), "leadlag.csv"),
    ("Series intermittency & ordering cycle", lambda: D.insights("intermittency.csv"), "intermittency.csv"),
]
for label, fn, name in items:
    c1, c2 = st.columns([4, 1])
    df = fn()
    c1.markdown(f"**{label}**  \n<span class='cap'>{len(df):,} rows · `{name}`</span>", unsafe_allow_html=True)
    c2.download_button("Download", df.to_csv(index=False).encode(), name, "text/csv", key=name,
                       width="stretch")
st.download_button("Data-quality report (JSON)", (D.REPORTS / "data_quality.json").read_bytes(),
                   "data_quality.json", "application/json")
