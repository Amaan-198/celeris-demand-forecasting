"""Small HTML components shared by the pages."""
from __future__ import annotations

import html

import streamlit as st

import theme as T


def kpis(items: list[tuple]) -> None:
    """Readout strip. Each item: (label, value, sub[, lead]). ``value`` may contain a <small>
    unit; ``sub`` is a short context line (may contain <b>). ``lead`` marks the key figure."""
    cells = []
    for it in items:
        label, value, sub = it[0], it[1], it[2] if len(it) > 2 else ""
        lead = " lead" if len(it) > 3 and it[3] else ""
        cells.append(f"<div class='cell{lead}'><div class='l'>{html.escape(label)}</div>"
                     f"<div class='v'>{value}</div><div class='s'>{sub}</div></div>")
    st.markdown(f"<div class='readout'>{''.join(cells)}</div>", unsafe_allow_html=True)


def section(title: str, lede: str = "") -> None:
    st.markdown(f"### {title}")
    if lede:
        st.markdown(f"<div class='lede'>{lede}</div>", unsafe_allow_html=True)


def note(text: str) -> None:
    st.markdown(f"<div class='note'>{text}</div>", unsafe_allow_html=True)


def chart(fig, key: str | None = None) -> None:
    if fig.layout.title.text:
        fig.update_layout(title=dict(x=0.012, xanchor="left", xref="container",
                                     font=dict(size=13.5, color=T.INK, family=T.FONT, weight=600)))
    st.plotly_chart(fig, width="stretch", config=T.PLOT_CONFIG, key=key, theme=None)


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
    st.dataframe(df, hide_index=True, width="stretch", row_height=ROW,
                 height=ROW * (min(len(df), max_rows) + 1) + 3, **kw)
