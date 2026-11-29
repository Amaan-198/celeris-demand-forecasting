"""Celeris demand planning dashboard (Streamlit).

Run from the repository root (after the pipeline):
    .venv/Scripts/streamlit run dashboard/app.py
"""

from __future__ import annotations

import streamlit as st

import data as D  # Streamlit puts this folder on sys.path and reloads edited modules
import menu as PG
import theme as T
import ui

st.set_page_config(
    page_title="Celeris demand planning",
    page_icon=":material/insights:",
    layout="wide",
    initial_sidebar_state="collapsed",
)
st.markdown(T.CSS, unsafe_allow_html=True)

missing = D.missing_outputs()
if missing:
    st.error("Pipeline outputs not found. Run `python -m celeris.pipeline` first.\n\nMissing: " + ", ".join(missing))
    st.stop()

nav = st.navigation(
    {
        group: [
            st.Page(p.path, title=p.title, icon=f":material/{p.icon}:", url_path=p.file, default=p.file == "executive")
            for p in pages
        ]
        for group, pages in PG.GROUPS.items()
    },
    position="top",
)
page = next(p for p in PG.BY_FILE.values() if p.title == nav.title)
st.session_state["_page"] = page.file
ui.HEADER = st.empty()  # a page may replace the subtitle with a computed summary (ui.summary)
ui.header(page.title, page.subtitle)
if page.filters:
    D.filter_bar()
nav.run()
ui.next_link(page.file)

# Hosted deployment: hand memory freed by this run back to the OS (glibc keeps it otherwise),
# so the app stays well inside the host's memory limit when several people browse at once.
try:
    import ctypes

    ctypes.CDLL("libc.so.6").malloc_trim(0)
except OSError:
    pass
