"""Celeris Planning Control Tower - Streamlit app.

Run from the repository root (after the pipeline):
    .venv/Scripts/streamlit run dashboard/app.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).parent))

import importlib  # noqa: E402

import charts  # noqa: E402
import data as D  # noqa: E402
import theme as T  # noqa: E402
import ui  # noqa: E402

for _m in (T, charts, ui):          # pick up edits to the helper modules without a restart
    importlib.reload(_m)

st.set_page_config(page_title="Celeris · Planning Control Tower", page_icon=":material/insights:",
                   layout="wide", initial_sidebar_state="collapsed")
st.markdown(T.CSS, unsafe_allow_html=True)

missing = D.missing_outputs()
if missing:
    st.error("Pipeline outputs not found. Run `python -m celeris.pipeline` first.\n\nMissing: "
             + ", ".join(missing))
    st.stop()

# page registry: file, title, material icon, header subtitle, uses shared filters
PAGES = {
    "Overview": [
        ("executive", "Executive overview", "dashboard",
         "Demand history and the 19-month forecast on one timeline, with the mix that drives it.", True),
    ],
    "History": [
        ("data_health", "Data health", "fact_check",
         "What was wrong in the raw ERP extract, how many rows each issue touched, and what was done.", True),
        ("demand_explorer", "Demand explorer", "travel_explore",
         "Drill from family to SKU, region and customer. Seasonality, zero months, ordering cycles, lifecycle.", True),
        ("anomaly_monitor", "Anomaly monitor", "troubleshoot",
         "Every flagged point with its type, reason and the action taken. Errors were fixed; real events were modelled.", True),
        ("stockouts", "Stockouts & lost sales", "inventory_2",
         "Months where shipments fell short of what customers asked for. The forecast learns from requests.", True),
        ("drivers", "Macro drivers & EV shift", "query_stats",
         "Which indicator leads which family, at what lag — and whether that holds over time.", False),
    ],
    "Forecast": [
        ("forecast_accuracy", "Forecast & accuracy", "target",
         "The forecast against history, and how accurate the method was when replayed on past years.", True),
        ("lifecycle", "Launches & end-of-life", "autorenew",
         "Successor SKUs ramp up while predecessors fade out; nothing sells after EOL or before launch.", False),
        ("what_if", "What-if scenarios", "tune",
         "Shock an indicator or a price decision and see how the forecast responds.", True),
    ],
    "Planning": [
        ("procurement", "Procurement plan", "local_shipping",
         "Supply plan at SKU level to a chosen service level, released ahead of the delivery month.", True),
        ("exceptions", "Planner exceptions", "flag",
         "Series where the forecast departs from recent history or rests on a judgement to confirm.", True),
        ("downloads", "Data download", "download",
         "Filtered extracts of every pipeline output.", True),
    ],
}

meta = {}
nav_pages = {}
for section, items in PAGES.items():
    nav_pages[section] = []
    for f, title, icon, sub, filt in items:
        pg = st.Page(f"views/{f}.py", title=title, icon=f":material/{icon}:", url_path=f,
                     default=(f == "executive"))
        nav_pages[section].append(pg)
        meta[title] = (section, sub, filt)

nav = st.navigation(nav_pages, position="top")
section, sub, use_filters = meta[nav.title]
st.markdown(f"<div class='hdr'><div class='title'>{nav.title}</div><div class='sub'>{sub}</div></div>",
            unsafe_allow_html=True)
if use_filters:
    D.filter_bar()
nav.run()
