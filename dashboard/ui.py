"""Small HTML components shared by the pages."""

from __future__ import annotations

import html
import re

import streamlit as st

import menu
import theme as T


def kpis(items: list[tuple]) -> None:
    """Readout strip. Each item: (label, value, sub[, lead]). ``value`` may contain a <small>
    unit; ``sub`` is a one-line context (may contain <b>; cut with an ellipsis if too long).
    ``lead`` colours the figure forecast blue: use it only for a forecast figure."""
    cells = []
    for it in items:
        label, value, sub = it[0], it[1], it[2] if len(it) > 2 else ""
        lead = " lead" if len(it) > 3 and it[3] else ""
        tip = html.escape(re.sub("<[^>]+>", "", sub), quote=True)  # full text on hover if it is cut
        cells.append(
            f"<div class='cell{lead}'><div class='l'>{html.escape(label)}</div>"
            f"<div class='v'>{value}</div><div class='s' title='{tip}'>{sub}</div></div>"
        )
    st.markdown(f"<div class='readout'>{''.join(cells)}</div>", unsafe_allow_html=True)


def section(title: str, lede: str = "") -> None:
    st.markdown(f"### {title}")
    if lede:
        st.markdown(f"<div class='lede'>{lede}</div>", unsafe_allow_html=True)


def note(text: str) -> None:
    st.markdown(f"<div class='note'>{text}</div>", unsafe_allow_html=True)


def method(*paragraphs: str) -> None:
    """Method detail (formulas, multipliers, test scores) folded away under the chart it explains."""
    with st.expander("Method"):
        st.markdown(
            "".join(f"<div class='note' style='margin-bottom:0.5rem'>{t}</div>" for t in paragraphs),
            unsafe_allow_html=True,
        )


def num_text(s, fmt: str = "{:,.0f}"):
    """Numbers as text with an en dash where missing (st.dataframe shows a missing number as
    'None'). Pair with ``st.column_config.TextColumn(alignment="right")``."""
    import pandas as pd

    v = pd.to_numeric(s, errors="coerce")
    return v.map(lambda x: "–" if pd.isna(x) else fmt.format(x))


def drop_empty(df, keep: tuple = ()):
    """Drop columns with no values in the rows shown."""
    return df[[c for c in df.columns if c in keep or df[c].notna().any()]]


def chart(fig, key: str | None = None, select: bool = False):
    """Plotly chart on the shared chrome. With ``select`` (needs ``key``) a click selects points
    and the selection event is returned."""
    if fig.layout.title.text:
        fig.update_layout(
            title=dict(
                x=0.012, xanchor="left", xref="container", font=dict(size=13.5, color=T.INK, family=T.FONT, weight=600)
            )
        )
    kw = dict(on_select="rerun", selection_mode="points") if select else {}
    return st.plotly_chart(fig, width="stretch", config=T.PLOT_CONFIG, key=key, theme=None, **kw)


def signed(x: float, pct: bool = True, digits: int = 1) -> str:
    return f"{x * 100:+.{digits}f}%" if pct else f"{x:+,.{digits}f}"


def dashes(df):
    """Show missing text as an en dash (numeric columns keep their type and show blank)."""
    df = df.copy()
    obj = df.select_dtypes(exclude="number").columns
    df[obj] = df[obj].astype("object").where(df[obj].notna(), "–")
    return df


ROW = 34


def table(df, max_rows: int = 30, **kw) -> None:
    """st.dataframe sized to its content: up to ``max_rows`` rows show without an inner
    scrollbar (longer tables scroll). Row height is fixed so the sizing is exact."""
    rows = len(getattr(df, "data", df))  # a pandas Styler wraps the frame in .data
    st.dataframe(df, hide_index=True, width="stretch", row_height=ROW, height=ROW * (min(rows, max_rows) + 1) + 3, **kw)


def findings(items: list) -> None:
    """Numbered notes, as in the notes block of a drawing: the figure leads the sentence and the
    page holding the evidence is linked at the right."""
    outer = st.container(key="notes")
    for i, f in enumerate(items, 1):
        with outer.container(key=f"note-{i}"):
            n, body, link = st.columns([0.035, 0.73, 0.235], vertical_alignment="top")
            n.markdown(f"<div class='nnum'>{i}</div>", unsafe_allow_html=True)
            body.markdown(
                f"<div class='ntext'><b>{html.escape(f.figure)}</b>{' ' if f.text[:1].isalnum() else ''}"
                f"{html.escape(f.text)}</div>",
                unsafe_allow_html=True,
            )
            page = menu.BY_FILE[f.page]
            with link:
                st.page_link(page.path, label=page.title, icon=f":material/{page.icon}:")
