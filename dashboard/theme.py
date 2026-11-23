"""Visual system: validated categorical palette, chart chrome, Plotly template, page CSS."""

from __future__ import annotations

import plotly.graph_objects as go
import plotly.io as pio

# Categorical slots in fixed order (CVD-validated adjacent order). Colour follows the
# entity, never its rank: families/regions/channels always get the same slot.
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
FAMILIES = [
    "Brake & Safety Systems",
    "Chassis & Structural",
    "Electrical Assemblies",
    "Hydraulic Systems",
    "Powertrain Components",
    "Precision Machined Parts",
    "Thermal Management",
]
REGIONS = ["North America", "Europe", "Asia Pacific", "India", "Latin America", "Middle East & Africa"]
CHANNELS = ["Direct OEM", "Tier-1 Distributor", "Aftermarket", "Export"]
POWERTRAINS = ["Universal", "ICE", "EV"]
COLOR = {
    **{f: SERIES[i] for i, f in enumerate(FAMILIES)},
    **{r: SERIES[i] for i, r in enumerate(REGIONS)},
    **{c: SERIES[i] for i, c in enumerate(CHANNELS)},
    **{p: SERIES[i] for i, p in enumerate(POWERTRAINS)},
}

# Design tokens: drafting-film paper, graphite ink, steel, rules; forecast blue; safety amber
# reserved for "needs a planner's attention".
PAPER, INK, INK2, MUTED = "#f3f5f4", "#1f252b", "#5c6873", "#8a949c"
RULE, GRID, AXIS, SURFACE, PAGE = "#d8dddb", "#e3e7e5", "#b9c1c4", "#f3f5f4", "#f3f5f4"
AMBER = "#e3a21a"
SCENARIO = "#6250d6"  # what-if scenario line (never amber: amber means "attention")
STEEL = "#7b8892"  # bars that count history or data (not forecast)
HISTORY = "#1f252b"  # history line (graphite)
FORECAST = "#2a6fd0"  # forecast line
BAND = "rgba(42,111,208,0.16)"
HATCH = "rgba(42,111,208,0.22)"
SOFT = "#a9c4ea"  # secondary / comparison bars
STATUS = {"good": "#0ca30c", "warning": "#fab219", "serious": "#ec835a", "critical": "#d03b3b"}
SEQ = ["#f1f6fd", "#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
SEQ_GREY = ["#f3f5f4", "#dde2e0", "#c3cacc", "#a3adb2", "#828e96", "#64717b", "#47535d", "#2c363f"]  # history
DIVERGING = [[0, "#c43c3c"], [0.5, "#eef1f0"], [1, "#2a78d6"]]
FONT = '"IBM Plex Sans", system-ui, -apple-system, "Segoe UI", sans-serif'
FONT_COND = '"IBM Plex Sans Condensed", "IBM Plex Sans", system-ui, sans-serif'


def tint(hex_color: str, amount: float) -> str:
    """Mix a colour toward white (amount 0 = unchanged, 1 = white)."""
    h = hex_color.lstrip("#")
    r, g, b = (int(h[i : i + 2], 16) for i in (0, 2, 4))
    mix = lambda c: round(c + (255 - c) * amount)  # noqa: E731
    return f"#{mix(r):02x}{mix(g):02x}{mix(b):02x}"


pio.templates["celeris"] = go.layout.Template(
    layout=go.Layout(
        font=dict(family=FONT, size=12.5, color=INK2),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        colorway=SERIES,
        margin=dict(l=14, r=14, t=44, b=30),
        title=dict(
            font=dict(size=13.5, color=INK, family=FONT),
            x=0,
            xref="paper",
            xanchor="left",
            y=0.975,
            yanchor="top",
            pad=dict(l=2),
        ),
        xaxis=dict(
            automargin=True,
            showgrid=False,
            zeroline=False,
            linecolor=AXIS,
            ticks="outside",
            tickcolor=AXIS,
            ticklen=4,
            tickfont=dict(color=MUTED),
            title=dict(font=dict(color=MUTED, size=11.5), standoff=8),
            showspikes=True,
            spikemode="across",
            spikesnap="cursor",
            spikecolor=AXIS,
            spikethickness=1,
            spikedash="solid",
        ),
        yaxis=dict(
            automargin=True,
            gridcolor=GRID,
            zeroline=False,
            linecolor=SURFACE,
            tickfont=dict(color=MUTED),
            title=dict(font=dict(color=MUTED, size=11.5)),
        ),
        legend=dict(
            orientation="h",
            y=1.02,
            yanchor="bottom",
            x=1,
            xanchor="right",
            font=dict(color=INK2, size=11.5),
            title=None,
            bgcolor="rgba(0,0,0,0)",
        ),
        hoverlabel=dict(bgcolor="white", font=dict(color=INK, family=FONT, size=12), bordercolor=RULE),
        hovermode="x unified",
        bargap=0.28,
    )
)
pio.templates.default = "celeris"

PLOT_CONFIG = {
    "displaylogo": False,
    # zoom, reset and download only: a short toolbar that fits beside a title
    "modeBarButtonsToRemove": ["lasso2d", "select2d", "autoScale2d", "pan2d", "zoomIn2d", "zoomOut2d"],
    "toImageButtonOptions": {"format": "png", "scale": 2},
}

CSS = """
<style>
/* fonts come from .streamlit/config.toml [theme]; never set font-family on [class*="st-"]:
   it overrides the Material Symbols icon font and icon names render as text */
.stApp { background: %(paper)s; color: %(ink)s; }
.block-container { padding-top: 4.4rem; padding-bottom: 5rem; max-width: 1280px; }
[data-testid="stSidebar"], [data-testid="stSidebarCollapsedControl"] { display: none; }
header[data-testid="stHeader"] { background: %(paper)s; border-bottom: 1px solid %(rule)s; }
h3 { font-size: 1.12rem !important; font-weight: 600 !important; color: %(ink)s; letter-spacing: 0;
     margin: 1.6rem 0 0.1rem 0 !important; padding: 0.9rem 0 0 0 !important; border-top: 1px solid %(rule)s; }

/* product mark in the top bar: a hatched swatch (the forecast-zone convention) + name */
[data-testid="stTopNav"]::before { content: "Celeris demand planning"; display: flex; align-items: center;
  font-family: %(cond)s; font-weight: 600; font-size: 0.98rem; color: %(ink)s; white-space: nowrap;
  padding: 0 22px 0 26px; margin-right: 10px; border-right: 1px solid %(rule)s; height: 1.6rem;
  background: repeating-linear-gradient(135deg, %(blue)s 0 1.5px, transparent 1.5px 5px)
              left center / 16px 16px no-repeat; }
[data-testid="stTopNavSection"] p { font-size: 0.92rem; }

/* page header */
.hdr { margin: 0 0 1.2rem 0; }
.hdr .title { font-family: %(cond)s; font-size: 2.05rem; font-weight: 600; color: %(ink)s;
              letter-spacing: -0.005em; line-height: 1.15; }
.hdr .sub { font-size: 0.95rem; color: %(ink2)s; margin-top: 0.3rem; max-width: 46rem; line-height: 1.5; }
.lede { font-size: 0.9rem; color: %(ink2)s; margin: 0 0 0.7rem 0; line-height: 1.55; max-width: 46rem; }
.after-h { height: 0.35rem; }  /* heading without a grey line: same gap below as with one */
.note { font-size: 0.82rem; color: %(muted)s; line-height: 1.5; margin: 0.2rem 0 0 0; max-width: 52rem; }

/* readout strip (title-block style): figures separated by rules, no boxes */
.readout { display: grid; grid-template-columns: repeat(auto-fit, minmax(190px, 1fr));
           border-top: 2px solid %(ink)s; border-bottom: 1px solid %(rule)s; margin: 0.2rem 0 1.4rem 0; }
.readout .cell { padding: 10px 18px 12px 0; }
.readout .cell + .cell { padding-left: 18px; border-left: 1px solid %(rule)s; }
.readout .l { font-size: 0.8rem; color: %(ink2)s; }
.readout .v { font-family: %(cond)s; font-size: 1.95rem; font-weight: 600; color: %(ink)s; line-height: 1.15;
              font-variant-numeric: tabular-nums; margin-top: 3px; white-space: nowrap; }
.readout .v small { font-family: %(font)s; font-size: 0.85rem; font-weight: 400; color: %(ink2)s; margin-left: 4px; }
.readout .s { font-size: 0.78rem; color: %(muted)s; margin-top: 2px; white-space: nowrap; overflow: hidden;
              text-overflow: ellipsis; }
.readout .s b { color: %(ink)s; font-weight: 500; }
.readout .cell.lead .v { color: %(blue)s; }
/* narrow screens / high zoom: 2 x 2 strip so labels and figures keep one line and stay aligned */
@media (max-width: 1100px) {  /* four-figure strips only; three figures still fit on one row */
  .readout:has(.cell:nth-child(4)) { grid-template-columns: repeat(2, 1fr); }
  .readout:has(.cell:nth-child(4)) .cell:nth-child(odd) { padding-left: 0; border-left: none; }
  .readout:has(.cell:nth-child(4)) .cell:nth-child(n+3) { border-top: 1px solid %(rule)s; }
}

[data-testid="stExpander"] summary p { font-size: 0.82rem; color: %(ink2)s; }
[data-testid="stExpander"] details { border-color: %(rule)s; }

/* charts sit on the paper; no boxes */
.stPlotlyChart { background: transparent; }
@media (prefers-reduced-motion: reduce) { * { animation: none !important; transition: none !important; } }

div[data-testid="stMultiSelect"] label p, div[data-testid="stSelectbox"] label p { font-size: 0.8rem; color: %(ink2)s; }
.pill { display: inline-block; padding: 1px 9px; border-radius: 3px; font-size: 0.78rem;
        background: #e6ecf6; color: #234f8f; margin: 0 4px 4px 0; }
/* key findings as a drawing's notes block: numbered, ruled rows */
/* rows bleed 8px past the text on both sides (hover tint); the rule is drawn inset so it lines up
   with the page's other hairlines */
[class*="st-key-notes-"] [class*="st-key-note-"] { width: calc(100%% + 16px); max-width: none; flex: 0 0 auto; }
[class*="st-key-note-"] { padding: 11px 8px 10px 8px; margin-left: -8px;
                          position: relative; cursor: pointer; transition: background-color 150ms ease; }
[class*="st-key-note-"]::before { content: ""; position: absolute; top: 0; left: 8px; right: 8px;
                                  border-top: 1px solid %(rule)s; }
[class*="st-key-notes-"] { border-bottom: 1px solid %(rule)s; gap: 0; }
/* the whole row is one link: the page link's ::after stretches over the row (only the row is
   positioned), so the anchor stays the single focusable element and Enter / client-side
   navigation (filters persist) work as for any page link */
[class*="st-key-note-"] [data-testid="stElementContainer"] { position: static; }
[class*="st-key-note-"] [data-testid="stPageLink"] a::after { content: ""; position: absolute; inset: 0; }
[class*="st-key-note-"] [data-testid="stPageLink"] a,
[class*="st-key-note-"] [data-testid="stPageLink"] a:hover { background: transparent; outline: none; }
[class*="st-key-note-"] [data-testid="stPageLink"] p::after { content: "→"; display: inline-block;
                                                              margin-left: 6px; transition: transform 150ms ease; }
[class*="st-key-note-"] .ntext b { transition: color 150ms ease; }
[class*="st-key-note-"]:hover { background: color-mix(in srgb, %(rule)s 35%%, %(paper)s); }
[class*="st-key-note-"]:active { background: color-mix(in srgb, %(rule)s 70%%, %(paper)s); }
[class*="st-key-note-"]:hover .ntext b { color: %(blue)s; }
[class*="st-key-note-"]:hover [data-testid="stPageLink"] p::after { transform: translateX(3px); }
[class*="st-key-note-"]:has(a:focus-visible) { outline: 2px solid %(blue)s; outline-offset: -2px; }
/* number, text and link share one line box (--nl) so they sit on one baseline, centred between the rules */
[class*="st-key-note-"] { --nl: calc(0.92rem * 1.55); }
/* Streamlit's own offsets (markdown -1rem bottom, page link -5.6px container / 1.9px anchor) collapse the row */
[class*="st-key-note-"] [data-testid="stMarkdownContainer"],
[class*="st-key-note-"] [data-testid="stElementContainer"],
[class*="st-key-note-"] [data-testid="stPageLink-NavLink"] { margin: 0; }
[class*="st-key-note-"] .nnum { font-family: %(cond)s; font-weight: 600; color: %(muted)s; font-size: 0.95rem;
                                line-height: var(--nl); }
[class*="st-key-note-"] .ntext { font-size: 0.92rem; color: %(ink2)s; line-height: var(--nl); text-wrap: pretty;
                                 margin: 0; }
[class*="st-key-note-"] .ntext b { color: %(ink)s; font-weight: 600; }
[class*="st-key-note-"] [data-testid="stPageLink"] a { padding: 0 4px 0 0; min-height: 0; justify-content: flex-end;
                                                       align-items: flex-start; }
[class*="st-key-note-"] [data-testid="stPageLink"] a span { overflow: visible; }  /* room for the arrow nudge */
[class*="st-key-note-"] [data-testid="stPageLink"] p { font-size: 0.84rem; color: %(blue)s; margin: 0;
                                                       line-height: var(--nl); }
/* What the data hides: contents block (numbered claims grouped in parts) and "In the forecast" lines */
.toc { border-top: 2px solid %(ink)s; border-bottom: 1px solid %(rule)s; margin: 0.2rem 0 0.6rem 0;
       padding-bottom: 6px; }
.toc .part { font-size: 0.8rem; color: %(ink2)s; margin: 12px 0 2px 0; }
.toc a { display: flex; gap: 12px; padding: 5px 8px; margin: 0 -8px; border-radius: 3px; color: %(ink)s;
         text-decoration: none; font-size: 0.95rem; line-height: 1.45; transition: background-color 150ms ease; }
.toc a .n { font-family: %(cond)s; font-weight: 600; color: %(muted)s; min-width: 1rem; }
.toc a:hover { background: color-mix(in srgb, %(rule)s 35%%, %(paper)s); color: %(blue)s; }
.toc a:focus-visible { outline: 2px solid %(blue)s; outline-offset: -2px; }
.anchor { scroll-margin-top: 4.5rem; }
.effect { border-left: 3px solid %(blue)s; padding: 3px 0 3px 12px; margin: 0.4rem 0 0.6rem 0; max-width: 52rem;
          color: %(ink)s; font-size: 0.9rem; line-height: 1.55; }
.effect b { color: %(blue)s; font-weight: 600; }
/* static text tables that wrap (ui.text_table) */
.ttable, .ttable th, .ttable td { border: none !important; }
.ttable { width: 100%%; border-collapse: collapse; font-size: 0.86rem; color: %(ink)s; margin: 0.2rem 0 0.4rem 0; }
.ttable th { font-weight: 400; color: %(ink2)s; font-size: 0.8rem; padding: 6px 10px 6px 0;
             border-bottom: 1px solid %(ink)s !important; vertical-align: bottom; background: transparent; }
.ttable td { padding: 7px 10px 7px 0; border-bottom: 1px solid %(rule)s !important; vertical-align: top;
             line-height: 1.45; font-variant-numeric: tabular-nums; }
.attn { border-left: 3px solid %(amber)s; padding: 2px 0 2px 10px; color: %(ink)s; font-size: 0.88rem; }
</style>
""" % dict(
    font=FONT, cond=FONT_COND, paper=PAPER, ink=INK, ink2=INK2, muted=MUTED, rule=RULE, blue=FORECAST, amber=AMBER
)
