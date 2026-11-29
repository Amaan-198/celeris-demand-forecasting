"""Visual system: palette with one fixed job per colour, chart chrome, Plotly
template, page CSS.

Light theme on cream, serif headlines (Source Serif 4) and a sans body (Inter), in a documentation
style. Any one chart uses greys plus at most two of the role colours below (rule G4).
"""

from __future__ import annotations

import plotly.graph_objects as go
import plotly.io as pio

# ---------------------------------------------------------------- palette (design plan, decision 6)
PAPER = "#F4F0E2"  # 1 background (cream)
INK = "#1F1E1D"  # 2 headline and body text
INK2 = "#5C5A54"  # 3 secondary text, axis labels
HISTORY = "#7D7A72"  # 4 history and orders lines
RULE = "#DCD6C4"  # 5 gridlines, dividers
FORECAST = "#2F6E99"  # 6 forecast line, accent text
FORECAST_FILL = "#619DC6"  # 7 forecast bars, fills
BAND_SOLID = "#A6C8E2"  # 8 P10-P90 band
PEACH = "#F4BAA3"  # 9 highlighted period (background tint only)
RED = "#B3402A"  # 10 stockout shortfall
AMBER = "#A86A12"  # 11 act on this, wrong data
SCENARIO = "#6B7A2E"  # 12 what-if scenarios (olive; never on a chart with red; lines dashed/dotted)

# derived tones (all from the palette above)
SURFACE = "#FAF7EE"  # cards and boxes: a lighter cream
GRID = "#E6E0CF"  # gridlines: fainter than the rule
AXIS = "#C9C2AE"  # axis and reference lines
MUTED = "#8A867C"  # third-level text (source lines); 3.3:1, never for body text
HISTORY_LIGHT = "#C3BEB1"  # context series and bars behind the story (rule G4: everything else grey)
STEEL = HISTORY  # bars that count history or data (not forecast)
SOFT = BAND_SOLID  # secondary / comparison bars next to the forecast
BAND = "rgba(166,200,226,0.55)"  # P10-P90 band over cream
HATCH = "rgba(47,110,153,0.20)"  # forecast-window hatching
PAGE = PAPER

# product families: a separate colour-blind-safe set sized to the seven families, muted to sit on
# cream next to the role colours (no pure blue, red or olive). Colour follows the family, never its rank.
FAMILIES = [
    "Brake & Safety Systems",
    "Chassis & Structural",
    "Electrical Assemblies",
    "Hydraulic Systems",
    "Powertrain Components",
    "Precision Machined Parts",
    "Thermal Management",
]
FAMILY_COLORS = ["#3F7F95", "#C7853A", "#7C5E9B", "#5E8C4A", "#B8615A", "#8C7A5B", "#4E5D7A"]
SERIES = FAMILY_COLORS  # categorical order used where a chart needs more than two categories
REGIONS = ["North America", "Europe", "Asia Pacific", "India", "Latin America", "Middle East & Africa"]
CHANNELS = ["Direct OEM", "Tier-1 Distributor", "Aftermarket", "Export"]
POWERTRAINS = ["Universal", "ICE", "EV"]
EV, ICE = "#5E8C4A", HISTORY  # EV parts in green (the story), ICE parts grey
INDICATOR = "#7C5E9B"  # an economic indicator against demand (ink): purple, never near the forecast blue
COLOR = {
    **dict(zip(FAMILIES, FAMILY_COLORS)),
    **dict(zip(REGIONS, FAMILY_COLORS)),
    **dict(zip(CHANNELS, FAMILY_COLORS)),
    "Universal": HISTORY_LIGHT,
    "ICE": ICE,
    "EV": EV,
}
STATUS = {"good": "#5E8C4A", "warning": AMBER, "serious": AMBER, "critical": RED}
SEQ = ["#F6F2E6", "#DCE8F1", "#C1D7E8", "#A6C8E2", "#7FAFD3", "#619DC6", "#3F81B0", "#2F6E99"]  # forecast
SEQ_GREY = ["#F4F0E2", "#E8E3D4", "#D6D0BF", "#BDB7A8", "#A29D90", "#878378", "#6B6860", "#4F4D47"]  # history
DIVERGING = [[0, AMBER], [0.5, "#F1EDE0"], [1, FORECAST]]  # red is reserved for stockout shortfall
FONT = '"Inter", system-ui, -apple-system, "Segoe UI", sans-serif'
SERIF = '"Source Serif 4", Georgia, "Times New Roman", serif'
FONT_COND = SERIF  # display figures and headings (kept name for older call sites)


def tint(hex_color: str, amount: float) -> str:
    """Mix a colour toward the cream paper (amount 0 = unchanged, 1 = paper)."""
    h, p = hex_color.lstrip("#"), PAPER.lstrip("#")
    c = [int(h[i : i + 2], 16) for i in (0, 2, 4)]
    q = [int(p[i : i + 2], 16) for i in (0, 2, 4)]
    return "#" + "".join(f"{round(a + (b - a) * amount):02x}" for a, b in zip(c, q))


def rgba(hex_color: str, alpha: float) -> str:
    h = hex_color.lstrip("#")
    r, g, b = (int(h[i : i + 2], 16) for i in (0, 2, 4))
    return f"rgba({r},{g},{b},{alpha})"


def span(text: str, color: str) -> str:
    """A headline word in its series colour: the headline is the legend (rule G1)."""
    return f"<span style='color:{color}'>{text}</span>"


pio.templates["celeris"] = go.layout.Template(
    layout=go.Layout(
        font=dict(family=FONT, size=12.5, color=INK2),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        colorway=[FORECAST, HISTORY, *FAMILY_COLORS],
        margin=dict(l=14, r=14, t=44, b=30),
        title=dict(
            font=dict(size=15, color=INK, family=SERIF),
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
            showline=True,
            linecolor=AXIS,
            ticks="outside",
            tickcolor=AXIS,
            ticklen=4,
            tickfont=dict(color=INK2),
            title=dict(font=dict(color=INK2, size=11.5), standoff=8),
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
            griddash="dot",
            zeroline=False,
            showline=False,
            ticks="",
            tickfont=dict(color=INK2),
            title=dict(font=dict(color=INK2, size=11.5)),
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
        hoverlabel=dict(bgcolor=SURFACE, font=dict(color=INK, family=FONT, size=12), bordercolor=RULE),
        hovermode="x unified",
        bargap=0.28,
        # reference lines and bands sit behind the data and its labels unless a chart says otherwise
        shapedefaults=dict(layer="below"),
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
.block-container { padding-top: 4.6rem; padding-bottom: 4rem; max-width: 1240px; }
[data-testid="stSidebar"], [data-testid="stSidebarCollapsedControl"] { display: none; }
header[data-testid="stHeader"] { background: %(paper)s; border-bottom: 1px solid %(rule)s; }
h3 { font-family: %(serif)s !important; font-size: 1.36rem !important; font-weight: 600 !important; color: %(ink)s;
     letter-spacing: -0.005em; line-height: 1.3 !important; text-wrap: balance;
     margin: 2.2rem 0 0.15rem 0 !important; padding: 1.4rem 0 0 0 !important; border-top: 1px solid %(rule)s; }
b, strong { font-weight: 600; }

/* product mark in the top bar: a hatched swatch (the forecast-window convention) + name */
[data-testid="stTopNav"]::before { content: "Celeris demand planning"; display: flex; align-items: center;
  font-family: %(serif)s; font-weight: 600; font-size: 1.02rem; color: %(ink)s; white-space: nowrap;
  padding: 0 22px 0 26px; margin-right: 10px; border-right: 1px solid %(rule)s; height: 1.6rem;
  background: repeating-linear-gradient(135deg, %(blue)s 0 1.5px, transparent 1.5px 5px)
              left center / 16px 16px no-repeat; }
[data-testid="stTopNavSection"] p { font-size: 0.92rem; }

/* page header (G7): title + one summary sentence, key numbers in bold */
.hdr { margin: 0 0 1.3rem 0; }
.hdr .title { font-family: %(serif)s; font-size: 2.3rem; font-weight: 600; color: %(ink)s;
              letter-spacing: -0.015em; line-height: 1.12; }
.hdr .sub { font-size: 1.02rem; color: %(ink2)s; margin-top: 0.45rem; max-width: 50rem; line-height: 1.55; }
.hdr .sub b { color: %(ink)s; }
.kicker { font-size: 0.74rem; letter-spacing: 0.09em; text-transform: uppercase; color: %(ink2)s;
          font-weight: 600; margin: 0 0 0.35rem 0; }
.lede { font-size: 0.95rem; color: %(ink2)s; margin: 0.15rem 0 0.8rem 0; line-height: 1.55; max-width: 50rem; }
.lede b { color: %(ink)s; }
.after-h { height: 0.35rem; }  /* heading without a lede: same gap below as with one */
.note { font-size: 0.82rem; color: %(ink2)s; line-height: 1.5; margin: 0.15rem 0 0.7rem 0; max-width: 54rem; }
.source { font-size: 0.78rem; color: %(muted)s; margin: -0.2rem 0 0.4rem 0; }

/* KPI cards (G6): label, value, change against a baseline, one context line, optional mini chart */
.kpis { display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr)); gap: 12px;
        margin: 0.2rem 0 1.5rem 0; }
.kpi { background: %(surface)s; border: 1px solid %(rule)s; border-radius: 8px; padding: 13px 16px 12px 16px;
       display: flex; flex-direction: column; min-width: 0; }
.kpi .l { font-size: 0.8rem; color: %(ink2)s; line-height: 1.3; }
.kpi .v { font-size: 1.85rem; font-weight: 600; color: %(ink)s; line-height: 1.15; margin-top: 4px;
          font-variant-numeric: tabular-nums; white-space: normal; letter-spacing: -0.01em; }
.kpi .v small { font-size: 0.85rem; font-weight: 400; color: %(ink2)s; margin-left: 5px; letter-spacing: 0; }
.kpi.lead .v { color: %(blue)s; }
.kpi .d { font-size: 0.82rem; color: %(ink)s; margin-top: 3px; font-variant-numeric: tabular-nums; }
.kpi .d .arr { color: %(ink2)s; margin-right: 3px; }
.kpi .s { font-size: 0.78rem; color: %(ink2)s; margin-top: 2px; line-height: 1.4; }
.kpi .s b { color: %(ink)s; font-weight: 600; }
.kpi .spark { margin-top: auto; padding-top: 8px; line-height: 0; }
@media (max-width: 1100px) { .kpis:has(.kpi:nth-child(4)) { grid-template-columns: repeat(2, minmax(0, 1fr)); } }
@media (max-width: 600px) { .kpis { grid-template-columns: 1fr !important; } }

/* chapters and findings (What the data hides): small-caps chapter label, headline, three rows */
.chapter { margin: 2.6rem 0 0 0; padding-top: 0.9rem; border-top: 2px solid %(ink)s; }
.chapter .k { font-size: 0.74rem; letter-spacing: 0.09em; text-transform: uppercase; color: %(ink2)s;
              font-weight: 600; }
.chapter .t { font-family: %(serif)s; font-size: 1.7rem; font-weight: 600; color: %(ink)s; margin-top: 0.2rem;
              letter-spacing: -0.01em; }
.chapter .s { font-size: 0.95rem; color: %(ink2)s; margin-top: 0.25rem; max-width: 50rem; line-height: 1.55; }
.chapter + div h3, .chapter ~ .first h3 { border-top: none; }
.wwd { display: grid; grid-template-columns: 8.2rem 1fr; gap: 6px 18px; max-width: 54rem;
       margin: 0.35rem 0 0.9rem 0; font-size: 0.93rem; line-height: 1.55; color: %(ink)s; }
.wwd .k { font-size: 0.72rem; letter-spacing: 0.08em; text-transform: uppercase; color: %(ink2)s;
          font-weight: 600; padding-top: 3px; }
.wwd .act { border-left: 3px solid %(amber)s; padding-left: 10px; margin-left: -13px; }
.wwd .k.act-k { color: %(amber)s; }
.honest { font-size: 0.82rem; color: %(ink2)s; font-style: italic; }
@media (max-width: 760px) { .wwd { grid-template-columns: 1fr; } .wwd .act { margin-left: 0; } }

[data-testid="stExpander"] summary p { font-size: 0.82rem; color: %(ink2)s; }
[data-testid="stExpander"] details { border-color: %(rule)s; background: transparent; }

/* charts sit on the paper; no boxes */
.stPlotlyChart { background: transparent; }
@media (prefers-reduced-motion: reduce) { * { animation: none !important; transition: none !important; } }

div[data-testid="stMultiSelect"] label p, div[data-testid="stSelectbox"] label p { font-size: 0.8rem; color: %(ink2)s; }
/* key findings as a numbered list with hairlines between rows only: the section rules above and below
   are the list's frame, so no line doubles them. The whole row is one link. */
[class*="st-key-notes-"] [class*="st-key-note-"] { width: calc(100%% + 16px); max-width: none; flex: 0 0 auto; }
[class*="st-key-note-"] { padding: 11px 8px 11px 8px; margin-left: -8px;
                          position: relative; cursor: pointer; transition: background-color 150ms ease; }
[class*="st-key-note-"]::before { content: ""; position: absolute; top: 0; left: 8px; right: 8px;
                                  border-top: 1px solid %(rule)s; }
[class*="st-key-notes-"] { gap: 0; }
[class*="st-key-notes-"] > [data-testid="stLayoutWrapper"]:first-child [class*="st-key-note-"]::before {
    display: none; }
/* the page link's ::after stretches over the row (only the row is positioned), so the anchor stays the
   single focusable element and Enter / client-side navigation (filters persist) work as for any link */
[class*="st-key-note-"] [data-testid="stElementContainer"] { position: static; }
[class*="st-key-note-"] [data-testid="stPageLink"] a::after { content: ""; position: absolute; inset: 0; }
[class*="st-key-note-"] [data-testid="stPageLink"] a,
[class*="st-key-note-"] [data-testid="stPageLink"] a:hover { background: transparent; outline: none; }
[class*="st-key-note-"] [data-testid="stPageLink"] p::after { content: "→"; display: inline-block;
                                                              margin-left: 6px; transition: transform 150ms ease; }
[class*="st-key-note-"] .ntext b { transition: color 150ms ease; }
[class*="st-key-note-"]:hover { background: %(surface)s; }
[class*="st-key-note-"]:active { background: color-mix(in srgb, %(rule)s 60%%, %(paper)s); }
[class*="st-key-note-"]:hover .ntext b { color: %(blue)s; }
[class*="st-key-note-"]:hover [data-testid="stPageLink"] p::after { transform: translateX(3px); }
[class*="st-key-note-"]:has(a:focus-visible) { outline: 2px solid %(blue)s; outline-offset: -2px; }
[class*="st-key-note-"] { --nl: calc(0.94rem * 1.55); }
/* Streamlit's own offsets (markdown -1rem bottom, page link -5.6px container / 1.9px anchor) collapse the row */
[class*="st-key-note-"] [data-testid="stMarkdownContainer"],
[class*="st-key-note-"] [data-testid="stElementContainer"],
[class*="st-key-note-"] [data-testid="stPageLink-NavLink"] { margin: 0; }
[class*="st-key-note-"] .nnum { font-family: %(serif)s; font-weight: 600; color: %(ink2)s; font-size: 1rem;
                                line-height: var(--nl); font-variant-numeric: lining-nums tabular-nums; }
[class*="st-key-note-"] .ntext { font-size: 0.94rem; color: %(ink2)s; line-height: var(--nl); text-wrap: pretty;
                                 margin: 0; }
[class*="st-key-note-"] .ntext b { color: %(ink)s; font-weight: 600; }
/* the destination sits flush with the row's right edge (Streamlit sizes the link to its text, so the
   column's block aligns it), icon centred on the first line of the note */
[class*="st-key-note-"] [data-testid="stColumn"]:last-child [data-testid="stVerticalBlock"] { align-items: flex-end; }
[class*="st-key-note-"] [data-testid="stPageLink"] a { padding: 0 4px 0 0; min-height: 0; justify-content: flex-end;
                                                       align-items: center; height: var(--nl); gap: 6px; }
[class*="st-key-note-"] [data-testid="stPageLink"] a span[data-testid="stIconMaterial"] { color: %(ink2)s;
                                                       font-size: 1rem; transition: color 150ms ease; }
[class*="st-key-note-"] [data-testid="stPageLink"] a span { overflow: visible; }  /* room for the arrow nudge */
[class*="st-key-note-"] [data-testid="stPageLink"] p { font-size: 0.84rem; color: %(ink2)s; margin: 0;
                                                       line-height: var(--nl); transition: color 150ms ease; }
/* quiet until the row is pointed at: the claim carries the row, the destination follows */
[class*="st-key-note-"]:hover [data-testid="stPageLink"] p,
[class*="st-key-note-"]:hover [data-testid="stPageLink"] a span[data-testid="stIconMaterial"] { color: %(blue)s; }
/* contents block (What the data hides): chapters with their numbered findings */
.toc { display: grid; grid-template-columns: repeat(auto-fit, minmax(380px, 1fr)); gap: 4px 40px;
       border-top: 2px solid %(ink)s; border-bottom: 1px solid %(rule)s; margin: 0.2rem 0 0.6rem 0;
       padding: 6px 0 12px 0; }
.toc .part { font-size: 0.72rem; letter-spacing: 0.09em; text-transform: uppercase; color: %(ink2)s;
             font-weight: 600; margin: 10px 0 2px 0; }
.toc a { display: flex; gap: 10px; padding: 4px 8px; margin: 0 -8px; border-radius: 4px; color: %(ink)s;
         text-decoration: none; font-size: 0.9rem; line-height: 1.4; transition: background-color 150ms ease; }
.toc a .n { font-family: %(serif)s; font-weight: 600; color: %(ink2)s; min-width: 1.1rem; }
.toc a:hover { background: %(surface)s; color: %(blue)s; }
.toc a:focus-visible { outline: 2px solid %(blue)s; outline-offset: -2px; }
.anchor { scroll-margin-top: 4.8rem; }
.effect { border-left: 3px solid %(blue)s; padding: 3px 0 3px 12px; margin: 0.5rem 0 0.7rem 0; max-width: 54rem;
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
/* "Next: ..." link at the foot of every page (G8) */
.st-key-next { margin-top: 3rem; padding-top: 1rem; border-top: 1px solid %(rule)s; }
.st-key-next [data-testid="stPageLink"] p { font-size: 0.95rem; color: %(blue)s; }
</style>
""" % dict(
    serif=SERIF,
    paper=PAPER,
    ink=INK,
    ink2=INK2,
    muted=MUTED,
    rule=RULE,
    blue=FORECAST,
    amber=AMBER,
    surface=SURFACE,
)
