import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import charts as CH
import data as D
import theme as T
import ui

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
ui.kpis(
    [
        ("EV parts vs EV adoption index", f"r = {r_ev:.3f}", f"monthly, 2021 onwards; ICE parts r = {r_ice:.3f}", True),
        (
            "Best lag unchanged between periods",
            f"{p['same lag'].mean():.0%}",
            "of family × indicator pairs, 2019–22 vs 2023–26",
        ),
        ("Correlation sign flips", f"{p['sign flips'].mean():.0%}", "of pairs between the two periods"),
        ("Strongest month-to-month link", f"|r| = {mom['corr'].abs().max():.2f}", "after 2022, any family and lag"),
    ]
)

# ---------------------------------------------------------------- heatmap
ui.section(
    "Lead/lag map",
    "For each family and indicator, the strongest correlation between the change in demand "
    "and the earlier change in the indicator, and the lag (months) at which it occurs.",
)
mode = st.segmented_control(
    "Change measured",
    ["Year over year, 2019–2026", "Month over month, 2022–2026"],
    default="Year over year, 2019–2026",
    label_visibility="collapsed",
)
ll = D.insights("leadlag_mom.csv" if mode and mode.startswith("Month") else "leadlag.csv")
best = ll.loc[ll.groupby(["Product_Family", "indicator"])["corr"].apply(lambda s: s.abs().idxmax()).values]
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
        "<div class='lede' style='margin-top:0.8rem'>Bars are correlations at each lag; the shaded band "
        "is the range a pure-noise series would produce (±2/√n).</div>",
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
            marker=dict(color=[T.FORECAST if abs(c) > thr else T.SOFT for c in d["corr"]]),
            hovertemplate="lag %{x} months: r = %{y:+.2f}<extra></extra>",
        )
    )
    fig.add_hrect(y0=-thr, y1=thr, fillcolor=T.RULE, opacity=0.55, line_width=0, layer="below")
    fig.add_hline(y=0, line=dict(color=T.AXIS, width=1))
    fig.update_layout(
        height=280,
        title=f"{fam} and {short[ind].lower()}: correlation by lag",
        xaxis=dict(title="indicator leads by (months)", dtick=1, showspikes=False),
        yaxis=dict(range=[-1, 1]),
        hovermode="closest",
    )
    ui.chart(fig)

# ---------------------------------------------------------------- stability
ui.section(
    "Does the lag structure hold over time?",
    "No. Splitting the history in two, the best lag changes for almost every pair and signs flip. The strong "
    "year-over-year correlations come from one shared cycle — the 2020 collapse and 2021 rebound — that moves "
    "every indicator and every family together. In the backtest, even a perfect family-level macro index "
    "(oracle) did not reduce error, so indicators are kept out of the point forecast. Scenarios use them as a "
    "range: one estimate from each half of the history.",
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
        x=[-0.5, 12.5],
        y=[-0.5, 12.5],
        mode="lines",
        line=dict(color=T.INK2, dash="dot", width=1),
        hoverinfo="skip",
        showlegend=False,
    )
)
fig.add_annotation(
    x=6.4,
    y=6.0,
    text="same lag in both periods",
    showarrow=False,
    textangle=-38,
    font=dict(size=11, color=T.INK2),
    yshift=10,
)
fig.update_layout(
    height=420,
    hovermode="closest",
    xaxis=dict(title="best lag 2019–2022 (months)", range=[-0.8, 12.8], dtick=2, showspikes=False),
    yaxis=dict(title="best lag 2023–2026 (months)", range=[-0.8, 12.8], dtick=2),
)
c1, c2 = st.columns([1.3, 1], gap="large")
with c1:
    ui.chart(fig)
with c2:
    st.markdown(
        f"""<div class='lede' style='margin-top:1.2rem'>Each dot is one family × indicator pair (56).
If the lead/lag structure were stable, dots would sit on the dotted diagonal. Only
<b>{p["same lag"].sum()}</b> do. Hollow dots also change the <b>sign</b> of the relationship
({p["sign flips"].sum()} pairs).</div>""",
        unsafe_allow_html=True,
    )
    st.page_link("views/what_if.py", label="See a PMI shock as a range", icon=":material/tune:")

# ---------------------------------------------------------------- EV
ui.section(
    "The shift to electric vehicles",
    "EV parts gain on Universal parts in step with EV adoption, and ICE parts lose ground more slowly. "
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
ui.note(
    f"Fitted effect per index point: EV parts {ec.get('EV', 0) * 100:+.1f}%, ICE parts {ec.get('ICE', 0) * 100:+.1f}%. "
    "The index flattens in the forecast window, so EV growth slows. Per-SKU trend lines, which would keep "
    "extrapolating, were tested and rejected (WAPE 36–37%)."
)
