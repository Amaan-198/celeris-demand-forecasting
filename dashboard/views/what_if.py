import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import charts as CH
import data as D
import theme as T

st.title("What-if scenarios")
st.markdown("<div class='cap'>Shock an indicator (e.g. PMI −3) or a price decision and see the forecast move. "
            "Sensitivities are estimated from history; they are <b>scenario tools</b>, not part of the "
            "base forecast (see Macro drivers for why).</div>", unsafe_allow_html=True)

f = D.apply(D.forecast())
if f.empty:
    st.info("No forecast for this filter.")
    st.stop()
el = D.elasticities()
card = D.model_card()
m = D.macro().set_index("Date")
LEVEL = {"Auto_Production_YoY_Pct"}

c1, c2, c3 = st.columns(3)
ind = c1.selectbox("Indicator", ["ISM_Manufacturing_PMI", "New_Vehicle_Orders_Index", "Auto_Production_YoY_Pct",
                                 "Industrial_Util_Rate_Pct", "Vehicle_Inventory_Days", "Raw_Material_Cost_Index",
                                 "Fuel_Price_Index", "EV_Adoption_Index"])
default = {"ISM_Manufacturing_PMI": -3.0, "EV_Adoption_Index": -5.0}.get(ind, -5.0)
shock = c2.number_input("Change (indicator points)", value=default, step=0.5)
start = c3.selectbox("From month", sorted(f["Date"].unique()), index=0)

base_level = m[ind].loc["2026-10"]
if ind == "EV_Adoption_Index":
    coef = card.get("ev_coef_per_EVI_point", {})
    eff = f["Powertrain"].map(lambda p: coef.get(p, 0.0) * shock).to_numpy()
    lag = np.zeros(len(f), dtype=int)
    how = "model coefficients per EV-index point (EV and ICE parts; Universal unaffected)"
else:
    dx = shock if ind in LEVEL else np.log((base_level + shock) / base_level)
    sl = f["Product_Family"].map(lambda fam: el.get(fam, {}).get(ind, {}).get("slope", 0.0))
    cr = f["Product_Family"].map(lambda fam: el.get(fam, {}).get(ind, {}).get("corr", 0.0))
    lag = f["Product_Family"].map(lambda fam: el.get(fam, {}).get(ind, {}).get("lag", 0)).astype(int).to_numpy()
    eff = (sl * dx * (cr.abs() >= 0.3)).to_numpy()   # ignore weak links
    how = "family elasticity at its best lead/lag (year-over-year regression); links with |r| < 0.3 ignored"

months = pd.PeriodIndex(f["Date"], freq="M")
start_p = pd.Period(start, freq="M")
active = (months - start_p).map(lambda x: x.n).to_numpy() >= lag
f = f.assign(scenario=f["P50"] * np.exp(np.where(active, eff, 0.0)))

# price decision: change the 2028 January increase -> pre-buy / dip via learned coefficients
with st.expander("Price decision: size of the 1-January-2028 increase"):
    pi = st.slider("Increase (%)", 0.0, 12.0, 4.0, 0.5)
    pb = card["prebuy_log_per_pct"]
    d = pi - 4.0
    adj = {"2027-11": pb["Nov"] * d, "2027-12": pb["Dec"] * d, "2028-01": pb["Jan"] * d, "2028-02": pb["Feb"] * d}
    f["scenario"] *= np.exp(f["Date"].map(adj).fillna(0.0))
    st.caption("Customers pre-buy in Nov–Dec and order less in Jan–Feb in proportion to the announced increase "
               f"(learned per % point: Nov {pb['Nov']:+.3f}, Dec {pb['Dec']:+.3f}, Jan {pb['Jan']:+.3f}, "
               f"Feb {pb['Feb']:+.3f} log).")

a = f.groupby("Date")[["P50", "scenario"]].sum().reset_index()
k = st.columns(3)
k[0].metric("Base forecast (19 months)", CH.fmt(a["P50"].sum()))
k[1].metric("Scenario", CH.fmt(a["scenario"].sum()), f"{a['scenario'].sum() / a['P50'].sum() - 1:+.2%}")
k[2].metric(f"{ind.replace('_', ' ')} at origin", f"{base_level:.1f} → {base_level + shock:.1f}")
fig = go.Figure()
fig.add_trace(go.Scatter(x=a["Date"], y=a["P50"], name="Base (P50)", line=dict(color=T.FORECAST, width=2)))
fig.add_trace(go.Scatter(x=a["Date"], y=a["scenario"], name="Scenario", line=dict(color=T.SERIES[1], width=2, dash="dash")))
fig.update_layout(height=340, title="Forecast under the scenario", xaxis=dict(type="category"))
st.plotly_chart(fig, width="stretch")
st.caption(f"Method: {how}.")

g = f.groupby("Product_Family")[["P50", "scenario"]].sum()
g["impact"] = g["scenario"] / g["P50"] - 1
fig = go.Figure(go.Bar(x=g["impact"], y=g.index, orientation="h",
                       marker=dict(color=[T.SERIES[0] if v >= 0 else T.SERIES[7] for v in g["impact"]]),
                       hovertemplate="%{y}: %{x:+.2%}<extra></extra>"))
fig.update_layout(height=280, title="Impact by family (19-month total)", xaxis=dict(tickformat="+.1%"),
                  hovermode="closest")
st.plotly_chart(fig, width="stretch")
