"""Celeris Planning Control Tower - Streamlit app.

Run from the repository root (after the pipeline):
    .venv/Scripts/streamlit run dashboard/app.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).parent))

import data as D  # noqa: E402
import theme as T  # noqa: E402

st.set_page_config(page_title="Celeris Control Tower", page_icon="📦", layout="wide")
st.markdown(T.CSS, unsafe_allow_html=True)

missing = D.missing_outputs()
if missing:
    st.error("Pipeline outputs not found. Run `python -m celeris.pipeline` first.\n\nMissing: "
             + ", ".join(missing))
    st.stop()

V = "views/"
pages = {
    "Overview": [st.Page(V + "executive.py", title="Executive overview", icon="🧭", default=True)],
    "Training data (2019-01 → 2026-10)": [
        st.Page(V + "data_health.py", title="Data health", icon="🩺"),
        st.Page(V + "demand_explorer.py", title="Demand explorer", icon="🔎"),
        st.Page(V + "anomaly_monitor.py", title="Anomaly monitor", icon="⚠️"),
        st.Page(V + "stockouts.py", title="Stockouts & lost sales", icon="📉"),
        st.Page(V + "drivers.py", title="Macro drivers & EV shift", icon="🧪"),
    ],
    "Prediction (2026-11 → 2028-05)": [
        st.Page(V + "forecast_accuracy.py", title="Forecast & accuracy", icon="🎯"),
        st.Page(V + "lifecycle.py", title="Lifecycle: launches & EOL", icon="🔁"),
        st.Page(V + "what_if.py", title="What-if scenarios", icon="🎛️"),
    ],
    "Planning tools": [
        st.Page(V + "procurement.py", title="Procurement plan (P90)", icon="🏭"),
        st.Page(V + "exceptions.py", title="Planner exceptions", icon="🚩"),
        st.Page(V + "downloads.py", title="Data download", icon="⬇️"),
    ],
}
nav = st.navigation(pages)
D.sidebar_filters()
st.sidebar.divider()
st.sidebar.caption("All numbers are read from pipeline outputs "
                   "(`python -m celeris.pipeline`). Synthetic data; names are fictional.")
nav.run()
