import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import data as D
import theme as T

st.title("Macro drivers & the EV shift")
st.markdown("<div class='cap'>Which indicator leads which product family, at what lag, and whether that "
            "holds over time. Demand index = de-lumped demand per family, net of series levels and "
            "month-of-year effects.</div>", unsafe_allow_html=True)

mode = st.radio("Change measured as", ["Year-over-year (2019 → 2026)", "Month-over-month (2022 → 2026)"],
                horizontal=True)
ll = D.insights("leadlag.csv" if mode.startswith("Year") else "leadlag_mom.csv")
best = ll.loc[ll.groupby(["Product_Family", "indicator"])["corr"].apply(lambda s: s.abs().idxmax()).values]
corr = best.pivot(index="Product_Family", columns="indicator", values="corr")
lag = best.pivot(index="Product_Family", columns="indicator", values="lag")
short = {c: c.replace("_Index", "").replace("_Pct", "").replace("_", " ") for c in corr.columns}
fig = go.Figure(go.Heatmap(z=corr.values, x=[short[c] for c in corr.columns], y=corr.index, zmin=-1, zmax=1,
                           colorscale=T.DIVERGING, colorbar=dict(title="corr"),
                           text=[[f"{v:+.2f}<br>lag {int(l)}" for v, l in zip(rv, rl)] for rv, rl in zip(corr.values, lag.values)],
                           texttemplate="%{text}", textfont=dict(size=11),
                           hovertemplate="%{y} ← %{x}<br>%{text}<extra></extra>", xgap=2, ygap=2))
fig.update_layout(height=420, title="Lead/lag heatmap: strongest correlation and its lag (months)",
                  hovermode="closest", xaxis=dict(tickangle=-20))
st.plotly_chart(fig, width="stretch")

c1, c2 = st.columns(2)
fam = c1.selectbox("Family", sorted(ll["Product_Family"].unique()))
ind = c2.selectbox("Indicator", sorted(ll["indicator"].unique()), index=4)
d = ll[(ll["Product_Family"] == fam) & (ll["indicator"] == ind)]
fig = go.Figure(go.Bar(x=d["lag"], y=d["corr"], marker=dict(color=[T.SERIES[0] if c > 0 else T.SERIES[7] for c in d["corr"]]),
                       hovertemplate="lag %{x}: %{y:+.2f}<extra></extra>"))
n = int(d["n"].max()) if len(d) else 0
thr = 2 / np.sqrt(max(n, 1))
fig.add_hrect(y0=-thr, y1=thr, fillcolor="#f0efec", opacity=0.6, line_width=0, layer="below")
fig.update_layout(height=280, title=f"{fam} ← {ind}: correlation by lag", xaxis_title="lag (months, indicator leads)",
                  yaxis=dict(range=[-1, 1]), hovermode="closest")
st.plotly_chart(fig, width="stretch")
st.caption(f"Grey band ≈ ±2/√n (n = {n}): correlations inside it are indistinguishable from noise.")

# ---------------------------------------------------------------- stability
st.subheader("Is the lag structure stable over time?")
stb = D.insights("leadlag_stability.csv")
p = stb.pivot_table(index=["Product_Family", "indicator"], columns="period", values=["lag", "corr"])
p.columns = [f"{a} {b}" for a, b in p.columns]
p = p.reset_index()
p["same lag"] = p["lag 2019-2022"] == p["lag 2023-2026"]
p["sign flips"] = np.sign(p["corr 2019-2022"]) != np.sign(p["corr 2023-2026"])
k = st.columns(3)
k[0].metric("Pairs with the same best lag", f"{p['same lag'].mean():.0%}")
k[1].metric("Pairs whose sign flips", f"{p['sign flips'].mean():.0%}")
k[2].metric("Verdict", "Not stable")
st.dataframe(p.style.format({c: "{:+.2f}" for c in p.columns if c.startswith("corr")}), hide_index=True,
             width="stretch", height=300)
st.markdown("""
**What this means for the forecast.** Year-over-year correlations look strong (|r| up to 0.9), but they
are driven by one shared cycle — the 2020 collapse and 2021 rebound — that moves every indicator and
every family together. Split the history in two and the best lags change for almost every pair, and
signs flip. Month-over-month after 2022 the links are weak (|r| ≤ 0.35). Measured in the backtest, even a
*perfect* family-level macro index (oracle) did not reduce error. So macro indicators are **not** in the
point forecast; they power the **what-if** page as scenario sensitivities.
""")

# ---------------------------------------------------------------- EV
st.subheader("The shift to electric vehicles")
ev = D.insights("ev_shift.csv")
card = D.model_card()
c1, c2 = st.columns(2)
fig = go.Figure()
for i, ptn in enumerate(T.POWERTRAINS):
    col = f"{ptn}_share"
    if col in ev:
        fig.add_trace(go.Bar(x=ev["year"], y=ev[col], name=ptn, marker=dict(color=T.COLOR[ptn],
                             line=dict(color=T.SURFACE, width=2))))
fig.update_layout(barmode="stack", height=300, title="Demand share by powertrain", yaxis=dict(tickformat=".0%"))
c1.plotly_chart(fig, width="stretch")
m = D.macro()
fig = go.Figure(go.Scatter(x=m["Date"], y=m["EV_Adoption_Index"], line=dict(color=T.SERIES[2], width=2),
                           name="EV adoption index"))
fig.add_vrect(x0="2026-11", x1="2028-05", fillcolor="#f0efec", opacity=0.5, line_width=0, layer="below")
fig.update_layout(height=300, title="EV adoption index (given for the forecast window)", xaxis=dict(type="category", nticks=10))
c2.plotly_chart(fig, width="stretch")
ec = card.get("ev_coef_per_EVI_point", {})
st.markdown(f"""
EV-only parts track the EV adoption index almost one-for-one (correlation ≈ 0.98 at family level). The model
uses it directly: **{ec.get('EV', 0) * 100:+.1f}% demand per index point for EV parts, {ec.get('ICE', 0) * 100:+.1f}% for
ICE parts**. The index flattens in the forecast window, so EV growth slows instead of being extrapolated —
which is why per-SKU trend lines (tested) over-forecast and were rejected.
""")
