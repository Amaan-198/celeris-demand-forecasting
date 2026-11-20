"""Visual system: validated categorical palette, chart chrome, Plotly template."""
from __future__ import annotations

import plotly.graph_objects as go
import plotly.io as pio

# Categorical slots in fixed order (CVD-validated adjacent order). Colour follows the
# entity, never its rank: families/regions/channels always get the same slot.
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
FAMILIES = ["Brake & Safety Systems", "Chassis & Structural", "Electrical Assemblies",
            "Hydraulic Systems", "Powertrain Components", "Precision Machined Parts",
            "Thermal Management"]
REGIONS = ["North America", "Europe", "Asia Pacific", "India", "Latin America",
           "Middle East & Africa"]
CHANNELS = ["Direct OEM", "Tier-1 Distributor", "Aftermarket", "Export"]
POWERTRAINS = ["Universal", "ICE", "EV"]
COLOR = {**{f: SERIES[i] for i, f in enumerate(FAMILIES)},
         **{r: SERIES[i] for i, r in enumerate(REGIONS)},
         **{c: SERIES[i] for i, c in enumerate(CHANNELS)},
         **{p: SERIES[i] for i, p in enumerate(POWERTRAINS)}}

INK, INK2, MUTED = "#0b0b0b", "#52514e", "#898781"
GRID, AXIS, SURFACE = "#e1e0d9", "#c3c2b7", "#fcfcfb"
HISTORY = "#52514e"          # history line (neutral ink)
FORECAST = "#2a78d6"         # forecast line (series blue)
BAND = "rgba(42,120,214,0.16)"
STATUS = {"good": "#0ca30c", "warning": "#fab219", "serious": "#ec835a", "critical": "#d03b3b"}
SEQ = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
DIVERGING = [[0, "#d03b3b"], [0.5, "#f0efec"], [1, "#2a78d6"]]

pio.templates["celeris"] = go.layout.Template(layout=go.Layout(
    font=dict(family='system-ui, -apple-system, "Segoe UI", sans-serif', size=13, color=INK2),
    paper_bgcolor=SURFACE, plot_bgcolor=SURFACE, colorway=SERIES,
    margin=dict(l=8, r=8, t=40, b=8),
    title=dict(font=dict(size=15, color=INK), x=0, xanchor="left"),
    xaxis=dict(showgrid=False, linecolor=AXIS, ticks="outside", tickcolor=AXIS,
               tickfont=dict(color=MUTED)),
    yaxis=dict(gridcolor=GRID, zeroline=False, linecolor=AXIS, tickfont=dict(color=MUTED)),
    legend=dict(orientation="h", y=-0.15, x=0, font=dict(color=INK2), title=None),
    hoverlabel=dict(bgcolor="white", font=dict(color=INK), bordercolor=GRID),
    hovermode="x unified",
))
pio.templates.default = "celeris"

CSS = """
<style>
.block-container {padding-top: 1.6rem; max-width: 1400px;}
div[data-testid="stMetric"] {background:#fcfcfb; border:1px solid rgba(11,11,11,0.08);
  border-radius:10px; padding:12px 16px;}
div[data-testid="stMetricLabel"] p {color:#52514e; font-size:0.82rem;}
.cap {color:#52514e; font-size:0.85rem; margin-top:-0.4rem;}
.pill {display:inline-block; padding:1px 8px; border-radius:999px; font-size:0.75rem;
  border:1px solid rgba(11,11,11,0.15); color:#52514e; margin-right:4px;}
</style>
"""
