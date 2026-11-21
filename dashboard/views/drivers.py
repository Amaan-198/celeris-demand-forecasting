import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import charts as CH
import data as D
import theme as T
import ui
from celeris.analysis.insights import MAX_LEAD

stb = D.insights("leadlag_stability.csv")
p = stb.pivot_table(index=["Product_Family", "indicator"], columns="period", values=["lag", "corr"])
p.columns = [f"{a} {b}" for a, b in p.columns]
p = p.reset_index()
p["same lag"] = p["lag 2019-2022"] == p["lag 2023-2026"]
p["sign flips"] = np.sign(p["corr 2019-2022"]) != np.sign(p["corr 2023-2026"])
evi = D.insights("ev_index.csv")
r_ev = np.corrcoef(evi["EV_vs_Universal"], evi["EV_Adoption_Index"])[0, 1]
r_ice = np.corrcoef(evi["ICE_vs_Universal"], evi["EV_Adoption_Index"])[0, 1]
mom = D.insights("leadlag_mom.csv")
mom = mom[mom["lag"] <= MAX_LEAD]
ui.kpis(
    [
        ("EV parts vs EV adoption index", f"r = {r_ev:.3f}", f"monthly since 2021; ICE parts r = {r_ice:.3f}"),
        ("Lead time unchanged", f"{p['same lag'].sum()} of {len(p)}", "pairs, 2019–22 vs 2023–26"),
        ("Direction reverses", f"{p['sign flips'].sum()} of {len(p)}", "pairs, 2019–22 vs 2023–26"),
        ("Monthly demand changes explained", f"≤ {mom['corr'].abs().max() ** 2:.0%}", "by any indicator, since 2022"),
    ]
)

# ---------------------------------------------------------------- heatmap
ui.section(
    "Lead/lag map",
    f"Strongest correlation between the change in demand and the earlier change in the indicator, at a lead "
    f"of 0–{MAX_LEAD} months (small figure). Longer leads on 12-month changes mostly echo the year before.",
)
mode = st.segmented_control(
    "Change measured",
    ["Year over year, 2019–2026", "Month over month, 2022–2026"],
    default="Year over year, 2019–2026",
    label_visibility="collapsed",
)
ll = D.insights("leadlag_mom.csv" if mode and mode.startswith("Month") else "leadlag.csv")
lead = ll[ll["lag"] <= MAX_LEAD]
best = lead.loc[lead.groupby(["Product_Family", "indicator"])["corr"].apply(lambda s: s.abs().idxmax()).values]
corr = best.pivot(index="Product_Family", columns="indicator", values="corr")
lag = best.pivot(index="Product_Family", columns="indicator", values="lag")
short = {
    "ISM_Manufacturing_PMI": "PMI",
    "Auto_Production_YoY_Pct": "Auto production",
    "Vehicle_Inventory_Days": "Vehicle inventory",
    "Raw_Material_Cost_Index": "Raw material cost",
    "New_Vehicle_Orders_Index": "New vehicle orders",
    "Industrial_Util_Rate_Pct": "Industrial utilisation",
    "Fuel_Price_Index": "Fuel price",
    "EV_Adoption_Index": "EV adoption",
}
wrap = {k: v.replace(" ", "<br>", 1) for k, v in short.items()}
txt = [
    [f"{v:+.2f}<br><span style='font-size:10px'>lag {int(lg)}</span>" for v, lg in zip(rv, rl)]
    for rv, rl in zip(corr.values, lag.values)
]
fig = go.Figure(
    go.Heatmap(
        z=corr.values,
        x=[wrap.get(c, c) for c in corr.columns],
        y=corr.index,
        zmin=-1,
        zmax=1,
        colorscale=T.DIVERGING,
        xgap=3,
        ygap=3,
        text=txt,
        texttemplate="%{text}",
        textfont=dict(size=11.5, family=T.FONT),
        colorbar=dict(thickness=10, outlinewidth=0, tickvals=[-1, 0, 1]),
        hovertemplate="%{y} ← %{x}<br>%{text}<extra></extra>",
    )
)
fig.update_layout(
    height=430,
    hovermode="closest",
    xaxis=dict(side="top", showspikes=False, tickangle=0),
    yaxis=dict(autorange="reversed", ticksuffix="  "),
    margin=dict(t=40),
)
ui.chart(fig)

c1, c2 = st.columns([1, 2.2], gap="large", vertical_alignment="top")
with c1:
    fam = st.selectbox("Family", sorted(ll["Product_Family"].unique()))
    ind = st.selectbox("Indicator", list(short), index=4, format_func=short.get)
    st.markdown(
        "<div class='lede' style='margin-top:0.8rem'>Bars are correlations at each lag; the grey band "
        f"is what pure noise would produce (±2/√n). Leads beyond {MAX_LEAD} months (hatched) mostly mirror "
        "last year's change and are not used.</div>",
        unsafe_allow_html=True,
    )
with c2:
    d = ll[(ll["Product_Family"] == fam) & (ll["indicator"] == ind)]
    n = int(d["n"].max()) if len(d) else 1
    thr = 2 / np.sqrt(n)
    fig = go.Figure(
        go.Bar(
            x=d["lag"],
            y=d["corr"],
            marker=dict(
                color=[
                    (T.INK if abs(c) > thr else T.AXIS) if lg <= MAX_LEAD else T.RULE
                    for c, lg in zip(d["corr"], d["lag"])
                ]
            ),
            hovertemplate="lag %{x} months: r = %{y:+.2f}<extra></extra>",
        )
    )
    fig.add_hrect(y0=-thr, y1=thr, fillcolor=T.RULE, opacity=0.55, line_width=0, layer="below")
    if len(d) and d["lag"].max() > MAX_LEAD:  # hatched: base-effect leads, not used
        far = np.arange(MAX_LEAD + 1, int(d["lag"].max()) + 1)
        fig.add_trace(
            go.Bar(
                x=far,
                y=[2] * len(far),
                base=-1,
                width=1,
                marker=dict(color="rgba(0,0,0,0)", line=dict(width=0), pattern=dict(shape="/", fgcolor=T.RULE, size=7)),
                hoverinfo="skip",
                showlegend=False,
            )
        )
        fig.add_annotation(
            x=(far[0] + far[-1]) / 2,
            y=1,
            text="base effect",
            showarrow=False,
            yanchor="top",
            font=dict(size=11, color=T.MUTED),
        )
        fig.data = fig.data[-1:] + fig.data[:-1]  # hatch behind the bars
        fig.update_layout(barmode="overlay")
    fig.add_hline(y=0, line=dict(color=T.AXIS, width=1))
    fig.update_layout(
        height=280,
        title=f"{fam} and {short[ind].lower()}: correlation by lag",
        xaxis=dict(title="indicator leads by (months)", dtick=1, showspikes=False),
        yaxis=dict(range=[-1, 1]),
        hovermode="closest",
        showlegend=False,
    )
    ui.chart(fig)

# ---------------------------------------------------------------- stability
ui.section(
    f"Macro lead times don't hold: only {p['same lag'].sum()} of {len(p)} pairs keep their lag",
    "The strong links come from one shared shock, the 2020 collapse and 2021 rebound. Even a perfect family "
    "index did not reduce backtest error, so indicators stay out of the forecast and drive scenarios only.",
)
fig = go.Figure()
x0, x1 = p["lag 2019-2022"], p["lag 2023-2026"]
jit = (np.random.default_rng(0).random(len(p)) - 0.5) * 0.5
fig.add_trace(
    go.Scatter(
        x=x0 + jit,
        y=x1 + jit[::-1],
        mode="markers",
        marker=dict(
            size=9,
            color=np.where(p["sign flips"], T.INK, T.STEEL),  # open symbols draw their outline in marker.color
            symbol=np.where(p["sign flips"], "circle-open", "circle"),
            line=dict(color=np.where(p["sign flips"], T.INK, "white"), width=np.where(p["sign flips"], 1.8, 1)),
        ),
        customdata=np.c_[
            p["Product_Family"], p["indicator"].map(short), x0, x1, p["corr 2019-2022"], p["corr 2023-2026"]
        ],
        hovertemplate="%{customdata[0]} ← %{customdata[1]}<br>best lag %{customdata[2]} → "
        "%{customdata[3]} months<br>r %{customdata[4]:+.2f} → %{customdata[5]:+.2f}"
        "<extra></extra>",
        showlegend=False,
    )
)
fig.add_trace(
    go.Scatter(
        x=[-0.5, MAX_LEAD + 0.5],
        y=[-0.5, MAX_LEAD + 0.5],
        mode="lines",
        line=dict(color=T.INK2, dash="dot", width=1),
        hoverinfo="skip",
        showlegend=False,
    )
)
fig.add_annotation(
    x=MAX_LEAD * 0.55,
    y=MAX_LEAD * 0.5,
    text="same lag in both periods",
    showarrow=False,
    textangle=-38,
    font=dict(size=11, color=T.INK2),
    yshift=10,
)
fig.update_layout(
    height=420,
    hovermode="closest",
    xaxis=dict(title="best lead 2019–2022 (months)", range=[-0.8, MAX_LEAD + 0.8], dtick=1, showspikes=False),
    yaxis=dict(title="best lead 2023–2026 (months)", range=[-0.8, MAX_LEAD + 0.8], dtick=1),
)
c1, c2 = st.columns([1.3, 1], gap="large")
with c1:
    ui.chart(fig)
with c2:
    st.markdown(
        f"""<div class='lede' style='margin-top:1.2rem'>Each dot is one family × indicator pair ({len(p)}).
A stable link would sit on the dotted diagonal; <b>{p["same lag"].sum()}</b> do, little more than the
1 in {MAX_LEAD + 1} expected by chance. Hollow dots also reverse direction ({p["sign flips"].sum()} pairs).</div>""",
        unsafe_allow_html=True,
    )
    st.page_link("views/what_if.py", label="See a PMI shock as a range", icon=":material/tune:")

# ---------------------------------------------------------------- EV
ui.section(
    "EV parts grow in step with EV adoption; ICE parts lose ground more slowly",
    "The model uses the given adoption index for the forecast window instead of extrapolating a trend.",
)
card = D.model_card()
ec = card.get("ev_coef_per_EVI_point", {})
c1, c2 = st.columns(2, gap="large")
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
                hovertemplate="%{customdata}: index %{x:.1f}, demand %{y:.2f}× Universal<extra>" + name + "</extra>",
            )
        )
    fig.update_layout(
        title="Demand relative to Universal parts",
        height=340,
        hovermode="closest",
        xaxis=dict(title="EV adoption index", showspikes=False),
        yaxis=dict(
            title=None,
            type="log",
            tickvals=[0.4, 0.6, 0.8, 1, 1.25, 1.6],
            ticktext=["0.4×", "0.6×", "0.8×", "1×", "1.25×", "1.6×"],
        ),
    )
    ui.chart(fig)
with c2:
    m = D.macro()
    dates = pd.to_datetime(m["Date"])
    fig = go.Figure(
        go.Scatter(
            x=dates,
            y=m["EV_Adoption_Index"],
            mode="lines",
            line=dict(color=T.COLOR["EV"], width=2),
            name="EV adoption index",
            hovertemplate="%{x|%b %Y}: %{y:.1f}<extra></extra>",
        )
    )
    CH.add_projection_zone(
        fig,
        dates[dates >= pd.Timestamp(D.window().start)],
        m["EV_Adoption_Index"].max() * 1.06,
        label="Given for the forecast window",
        label_inside=False,
    )
    CH.zone_to_back(fig)
    fig.update_layout(
        title="EV adoption index",
        height=340,
        showlegend=False,
        yaxis=dict(rangemode="tozero"),
        xaxis=dict(type="date", range=[dates.min(), dates.max() + pd.DateOffset(days=20)]),
    )
    ui.chart(fig)
ui.note("The index flattens in the forecast window, so EV growth slows instead of compounding.")
ui.method(
    f"Fitted effect per index point: EV parts {ec.get('EV', 0) * 100:+.1f}%, ICE parts {ec.get('ICE', 0) * 100:+.1f}%. "
    "Per-SKU trend lines, which keep extrapolating, were tested and rejected (backtest WAPE 36–37%)."
)
