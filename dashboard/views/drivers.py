import numpy as np
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

import charts as CH
import data as D
import theme as T
import ui
from celeris.analysis import discoveries as X
from celeris.analysis.insights import MAX_LEAD, PERIODS

stb = D.insights("leadlag_stability.csv")
periods = list(PERIODS)
p = stb.pivot_table(index=["Product_Family", "indicator"], columns="period", values=["lag", "corr"])
same_lag = int((p[("lag", periods[0])] == p[("lag", periods[1])]).sum())
flips = int((np.sign(p[("corr", periods[0])]) != np.sign(p[("corr", periods[1])])).sum())
mom = D.insights("leadlag_mom.csv")
mom = mom[mom["lag"] <= MAX_LEAD]
ec = D.model_card().get("ev_coef_per_EVI_point", {})
span = {k: k.replace("-", "–") for k in periods}
ui.summary(
    f"<b>{flips} of {len(p)} indicator links reverse direction</b> between periods; only <b>{same_lag}</b> "
    "keep their lead time. Use economic indicators for scenario ranges; "
    "the EV adoption index has a separate fitted effect."
)
ui.kpis(
    [
        ("Direction reverses", f"{flips} of {len(p)}", f"between {' and '.join(span.values())}"),
        ("Lead time unchanged", f"{same_lag} of {len(p)}", f"chance alone: about 1 in {MAX_LEAD + 1}"),
        ("Monthly demand changes explained", f"≤ {mom['corr'].abs().max() ** 2:.0%}", "by any indicator, since 2022"),
        (
            "EV parts per EV index point",
            f"{ec.get('EV', 0):+.1%}",
            f"ICE parts {ec.get('ICE', 0):+.1%}; the effect the forecast uses",
        ),
    ]
)

# ---------------------------------------------------------------- lead/lag map, two periods
ui.section(
    f"Indicator links don't hold: {flips} of {len(p)} reverse direction between the two periods",
    "Each cell is the strongest correlation between the change in a family's demand and the earlier change in an "
    f"indicator (lead 0–{MAX_LEAD} months; the small figure is the lead), measured separately in each period on "
    "12-month changes. A reliable leading indicator would keep its colour and its lead from left to right.",
)
short = {k: v[0].upper() + v[1:] for k, v in CH.INDICATOR_SHORT.items()}
fams = sorted(stb["Product_Family"].unique())
inds = [i for i in CH.INDICATOR_SHORT if i in set(stb["indicator"])]
fig = make_subplots(rows=2, cols=1, vertical_spacing=0.19, subplot_titles=[span[k] for k in periods])
for c, per in enumerate(periods, 1):
    d = stb[stb["period"] == per]
    corr = d.pivot(index="Product_Family", columns="indicator", values="corr").reindex(index=fams, columns=inds)
    lag = d.pivot(index="Product_Family", columns="indicator", values="lag").reindex(index=fams, columns=inds)
    txt = [
        [f"{v:+.2f}<br><span style='font-size:9.5px'>lead {int(g)}</span>" for v, g in zip(rv, rg)]
        for rv, rg in zip(corr.values, lag.values)
    ]
    fig.add_trace(
        go.Heatmap(
            z=corr.values,
            x=[short[i].replace(" ", "<br>") for i in inds],
            y=fams,
            zmin=-1,
            zmax=1,
            coloraxis="coloraxis",
            colorscale=T.DIVERGING,
            xgap=2,
            ygap=2,
            text=txt,
            texttemplate="%{text}",
            textfont=dict(size=10.5, family=T.FONT),
            showscale=False,
            colorbar=dict(thickness=9, outlinewidth=0, tickvals=[-1, 0, 1], len=0.8),
            hovertemplate="%{y} ← %{x}<br>%{text}<extra></extra>",  # the panel title names the period
        ),
        c,
        1,
    )
fig.update_xaxes(side="bottom", showspikes=False, tickangle=0, tickfont=dict(size=10))
fig.update_yaxes(autorange="reversed", ticksuffix="  ", showspikes=False, ticks="")
for a in fig.layout.annotations:
    a.update(font=dict(size=12.5, color=T.INK, family=T.FONT))
fig.update_layout(
    height=790,
    hovermode="closest",
    margin=dict(t=52, b=70),
    coloraxis=dict(
        cmin=-1,
        cmax=1,
        colorscale=T.DIVERGING,
        colorbar=dict(thickness=9, outlinewidth=0, tickvals=[-1, 0, 1], len=0.9),
    ),
)
ui.chart(fig)
ui.source("Source: pipeline lead/lag stability output. Each cell states the correlation and selected lead in months.")
ui.method(
    "Demand: each family's monthly demand index (series levels and month-of-year removed), as a 12-month change. "
    "Indicators: 12-month change (log change for indices). For every family × indicator pair the lead with the "
    f"largest absolute correlation between 0 and {MAX_LEAD} months is kept; leads near 12 months only mirror last "
    "year's change (the 2020 collapse echoing in 2021) and are left out. "
    "Even a perfect family-level index, known in advance, did not reduce backtest error, so indicators stay out "
    "of the point forecast and drive the what-if ranges."
)

# ---------------------------------------------------------------- one pair over time
ui.section(
    "See one pair over time",
    "Both lines are 12-month changes scaled to the same spread, so they share one axis; the indicator is shifted by "
    "its best lead over the whole history. Strong links mostly come from the shared 2020 collapse and rebound.",
)
ll = D.insights("leadlag.csv")
c1, c2, c3 = st.columns([1.3, 1.3, 1.4], vertical_alignment="bottom")
fam = c1.selectbox("Family", fams)
ind = c2.selectbox("Indicator", inds, format_func=short.get)
with c3:
    st.page_link("views/what_if.py", label="See an indicator shock as a range", icon=":material/tune:")
best = ll[(ll["Product_Family"] == fam) & (ll["indicator"] == ind) & (ll["lag"] <= MAX_LEAD)]
if best.empty:
    st.info("No lead/lag measurement for this pair.")
else:
    lead = int(best.loc[best["corr"].abs().idxmax(), "lag"])
    fi = D.load("family_index")
    fi = fi.set_index(fi.columns[0])
    pc = X.pair_changes(fi, D.macro(), fam, ind, lead)
    correlations = X.period_corr(pc, PERIODS)
    ui.chart(
        CH.pair_chart(
            pc,
            correlations,
            fam,
            ind,
            lead,
            f"{T.span(fam, T.INK)} and {T.span(short[ind], T.INDICATOR)} · lead {lead} months",
        )
    )
    ui.source("Source: pipeline family index and macro indicators; period correlations are written on the chart.")

# ---------------------------------------------------------------- EV
ui.section(
    f"{T.span('EV parts', T.EV)} move with the EV adoption index, {T.span('ICE parts', T.ICE)} against it",
    "Monthly demand of EV and ICE parts relative to universal parts (each SKU in each region against its own "
    "average, so new "
    "SKUs do not count as growth), plotted against the index for the same month. How this plays out over time and "
    "in the forecast window is on What the data hides.",
)
evi = D.insights("ev_index.csv")
c1, c2 = st.columns([1.4, 1], gap="large", vertical_alignment="center")
with c1:
    fig = go.Figure()
    for col, name, colr in [
        ("EV_vs_Universal", "EV parts", T.COLOR["EV"]),
        ("ICE_vs_Universal", "ICE parts", T.COLOR["ICE"]),
    ]:
        fig.add_trace(
            go.Scatter(
                x=evi["EV_Adoption_Index"],
                y=np.exp(evi[col]),
                mode="markers",
                name=name,
                marker=dict(size=7, color=colr, line=dict(color="white", width=0.8)),
                customdata=evi["Date"],
                hovertemplate="%{customdata}: index %{x:.1f}, demand %{y:.2f}× universal parts<extra>"
                + name
                + "</extra>",
            )
        )
    fig.update_layout(
        height=340,
        showlegend=False,
        hovermode="closest",
        xaxis=dict(title="EV adoption index", showspikes=False),
        yaxis=dict(
            title=None,
            type="log",
            tickvals=[0.4, 0.6, 0.8, 1, 1.25, 1.6],
            ticktext=["0.4×", "0.6×", "0.8×", "1×", "1.25×", "1.6×"],
        ),
    )
    last = evi.iloc[-1]
    for col, name, color in [("EV_vs_Universal", "EV", T.EV), ("ICE_vs_Universal", "ICE", T.ICE)]:
        CH.callout(
            fig,
            last["EV_Adoption_Index"],
            last[col] / np.log(10),
            f"{name} {np.exp(last[col]):.2f}× universal parts",
            ax=-28,
            ay=-30 if name == "EV" else 34,  # EV label above its cloud, ICE label below its cloud
            color=color,
        )
    ui.chart(fig)
    ui.source("Source: pipeline EV index analysis; each dot is one historical month, with the latest month labelled.")
with c2:
    st.markdown(
        f"<div class='lede'>The forecast uses this relation directly: EV parts {ec.get('EV', 0):+.1%} and ICE parts "
        f"{ec.get('ICE', 0):+.1%} for each point of the index, which is given through the forecast window. Because "
        "the index levels off, EV growth slows instead of compounding.</div>",
        unsafe_allow_html=True,
    )
    st.page_link("views/discoveries.py", label="What the data hides", icon=":material/lightbulb:")
