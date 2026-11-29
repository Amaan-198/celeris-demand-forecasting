"""Small HTML components shared by the pages."""

from __future__ import annotations

import html

import streamlit as st

import menu
import theme as T


def spark(
    values, highlight: list[bool] | None = None, width: int = 180, height: int = 30, color: str = T.FORECAST_FILL
) -> str:
    """Tiny inline bar chart for a KPI card (G6): grey bars, the highlighted ones in ``color``: forecast blue
    for forecast months (the default), a dark grey for the latest month of history."""
    import numpy as np

    v = np.asarray(values, dtype=float)
    if not len(v) or not np.isfinite(v).any():
        return ""
    v = np.nan_to_num(v)
    hl = highlight if highlight is not None else [False] * len(v)
    top = max(v.max(), 1e-9)
    w = width / len(v)
    bars = "".join(
        f"<rect x='{i * w + 0.5:.1f}' y='{height - h:.1f}' width='{max(w - 1, 0.6):.1f}' height='{h:.1f}' "
        f"fill='{color if on else T.HISTORY_LIGHT}'/>"
        for i, (x, on) in enumerate(zip(v, hl))
        for h in [max(height * x / top, 0.5)]
    )
    return f"<svg width='100%' height='{height}' viewBox='0 0 {width} {height}' preserveAspectRatio='none'>{bars}</svg>"


def kpis(items: list) -> None:
    """KPI cards (G6). Each item is a tuple (label, value, sub[, lead]) or a dict with keys label, value,
    and optionally delta (change against a baseline, e.g. '+3.9% vs the previous 19 months'; the arrow is
    added from its sign), sub (one context line, may contain <b>), lead (colours the value forecast blue:
    only for a forecast figure) and spark (HTML from ``spark``). ``value`` may contain a <small> unit."""
    cells = []
    for it in items:
        if not isinstance(it, dict):
            it = dict(label=it[0], value=it[1], sub=it[2] if len(it) > 2 else "", lead=len(it) > 3 and it[3])
        delta = it.get("delta") or ""
        arrow = "▲" if delta.lstrip()[:1] == "+" else "▼" if delta.lstrip()[:1] in "-−" else ""
        d = f"<div class='d'><span class='arr'>{arrow}</span>{delta}</div>" if delta else ""
        sub = f"<div class='s'>{it.get('sub', '')}</div>" if it.get("sub") else ""
        sp = f"<div class='spark'>{it['spark']}</div>" if it.get("spark") else ""
        cells.append(
            f"<div class='kpi{' lead' if it.get('lead') else ''}'><div class='l'>{html.escape(it['label'])}</div>"
            f"<div class='v'>{it['value']}</div>{d}{sub}{sp}</div>"
        )
    st.markdown(f"<div class='kpis'>{''.join(cells)}</div>", unsafe_allow_html=True)


HEADER = None  # placeholder for the page header, set by app.py before the page runs


def header(title: str, summary: str) -> None:
    """Page header (G7): title + one summary sentence with the key numbers in bold."""
    target = HEADER if HEADER is not None else st
    target.markdown(
        f"<div class='hdr'><div class='title'>{html.escape(title)}</div><div class='sub'>{summary}</div></div>",
        unsafe_allow_html=True,
    )


def summary(text: str) -> None:
    """Replace the page's static subtitle with a computed summary sentence (key numbers in <b>)."""
    import menu as M

    page = st.session_state.get("_page")
    if page in M.BY_FILE:
        header(M.BY_FILE[page].title, text)


def section(title: str, lede: str = "") -> None:
    """Section heading (states the finding) with an optional grey line. Without one, a spacer keeps the
    same gap below the heading (Streamlit's markdown has a negative bottom margin)."""
    st.markdown(f"### {title}", unsafe_allow_html=True)
    st.markdown(f"<div class='lede'>{lede}</div>" if lede else "<div class='after-h'></div>", unsafe_allow_html=True)


def chapter(kicker: str, title: str, summary: str = "", anchor: str = "") -> None:
    """Chapter opener on the story page: small-caps label, serif title, one sentence."""
    a = f" id='{anchor}'" if anchor else ""
    st.markdown(
        f"<div class='chapter anchor'{a}><div class='k'>{html.escape(kicker)}</div>"
        f"<div class='t'>{html.escape(title)}</div>"
        + (f"<div class='s'>{summary}</div>" if summary else "")
        + "</div>",
        unsafe_allow_html=True,
    )


def wwd(happens: str, matters: str, todo: str, honest: str = "") -> None:
    """A finding in three rows: what happens, why it matters, what to do (the last ruled in amber, the
    colour for "act on this"). ``honest`` adds a short caveat, e.g. that the finding rests on one event."""
    caveat = f" <span class='honest'>{honest}</span>" if honest else ""
    st.markdown(
        "<div class='wwd'>"
        f"<div class='k'>What happens</div><div>{happens}</div>"
        f"<div class='k'>Why it matters</div><div>{matters}</div>"
        f"<div class='k act-k'>What to do</div><div class='act'>{todo}{caveat}</div>"
        "</div>",
        unsafe_allow_html=True,
    )


def source(text: str) -> None:
    """Small source line under a chart (G5)."""
    st.markdown(f"<div class='source'>{text}</div>", unsafe_allow_html=True)


def next_link(current: str) -> None:
    """'Next: ...' link to the following page in menu order (G8)."""
    order = [p for pages in menu.GROUPS.values() for p in pages]
    i = next((k for k, p in enumerate(order) if p.file == current), None)
    if i is None:
        return
    nxt = order[(i + 1) % len(order)]
    with st.container(key="next"):
        st.page_link(nxt.path, label=f"Next: {nxt.title}  →", icon=f":material/{nxt.icon}:")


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


TOOLBAR_STRIP, LEGEND_ROW = 30, 34  # px: title + toolbar line; legend line just above the plot
LEGEND_GAP = "\u00a0" * 4  # extra space after each horizontal legend entry


def _top_legend(fig) -> bool:
    """Does the figure draw a legend in the top margin (the template's horizontal legend)?"""
    if fig.layout.showlegend is False:
        return False
    if fig.layout.legend.y is not None and fig.layout.legend.y < 1:
        return False
    items = [t for t in fig.data if t.type not in ("heatmap", "treemap") and t.showlegend is not False]
    return fig.layout.showlegend is True or any(t.showlegend for t in items) or len(items) > 1


def reserve_top(fig) -> None:
    """Keep the plot toolbar (top right, on hover) clear of the legend and the data: the top margin holds
    one line for the title and toolbar, plus one for the legend when there is one."""
    if fig.data and fig.data[0].type == "treemap":
        return  # the treemap's own path bar takes the top line
    t = fig.layout.margin.t if fig.layout.margin.t is not None else 44
    legend = _top_legend(fig)
    names = [str(tr.name or "") for tr in fig.data if tr.showlegend is not False and tr.name]
    short = sum(40 + 7 * len(n) for n in names) <= 420  # px estimate; must fit beside the toolbar at 150 % zoom
    if legend and short and not fig.layout.title.text and not fig.layout.xaxis.rangeselector.buttons:
        # no title: the legend takes the toolbar's line, on the left (the toolbar is on the right)
        fig.update_layout(legend=dict(x=0, xanchor="left"))
        need = LEGEND_ROW
    else:
        title = (fig.layout.title.text or "").replace("<br/>", "<br>").replace("<br />", "<br>")
        need = TOOLBAR_STRIP + 30 * title.count("<br>") + (LEGEND_ROW if legend else 0)
    if t < need:
        fig.update_layout(margin=dict(t=need))


def chart(fig, key: str | None = None, select: bool = False):
    """Plotly chart on the shared chrome. With ``select`` (needs ``key``) a click selects points
    and the selection event is returned."""
    if fig.layout.title.text:
        title = fig.layout.title.text.replace("<br/>", "<br>").replace("<br />", "<br>")
        breaks = title.count("<br>")
        # Plotly positions a multiline title partly above the SVG with Source Serif's ascent.
        # Place its baseline in pixels so the first line stays inside charts of different heights.
        position = dict(y=1 - (12 + 14 * breaks) / (fig.layout.height or 450), yanchor="top") if breaks else {}
        fig.update_layout(
            title=dict(
                x=0.012,
                xanchor="left",
                xref="container",
                font=dict(size=15, color=T.INK, family=T.SERIF, weight=600),
                **position,
            )
        )
    reserve_top(fig)
    if _top_legend(fig):
        # Plotly leaves only ~5 px between horizontal legend entries, so one entry's label runs into the next
        # entry's line symbol. Trailing no-break spaces (ordinary spaces collapse in SVG) open the gap.
        for tr in fig.data:
            if tr.name and not tr.name.endswith(LEGEND_GAP):
                tr.name += LEGEND_GAP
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


def text_table(df, align: dict | None = None, widths: dict | None = None) -> None:
    """A small static table whose cells wrap (st.dataframe cuts long text): hairline rows, header in the
    muted label style. ``align`` maps column -> 'right'; ``widths`` maps column -> CSS width."""
    align, widths = align or {}, widths or {}
    head = "".join(
        f"<th style='text-align:{align.get(c, 'left')};width:{widths.get(c, 'auto')}'>{html.escape(str(c))}</th>"
        for c in df.columns
    )
    body = "".join(
        "<tr>"
        + "".join(f"<td style='text-align:{align.get(c, 'left')}'>{html.escape(str(v))}</td>" for c, v in r.items())
        + "</tr>"
        for _, r in df.iterrows()
    )
    st.markdown(
        f"<table class='ttable'><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>", unsafe_allow_html=True
    )


def findings(items: list, key: str = "notes", start: int = 1) -> None:
    """Numbered notes, as in the notes block of a drawing: the figure leads the sentence and the
    page holding the evidence is linked at the right. ``key`` names the block (several per page)."""
    outer = st.container(key=f"notes-{key}")
    for i, f in enumerate(items, start):
        with outer.container(key=f"note-{key}-{i}"):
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
