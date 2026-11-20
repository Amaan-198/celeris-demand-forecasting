import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import charts as CH
import data as D
import theme as T
import ui

f = D.apply(D.forecast())
if f.empty:
    st.info("No forecast for this selection. Clear a filter to see more series.")
    st.stop()
el = D.elasticities()
card = D.model_card()
m = D.macro().set_index("Date")
LEVEL = {"Auto_Production_YoY_Pct"}
NAMES = {"ISM_Manufacturing_PMI": "PMI", "New_Vehicle_Orders_Index": "New vehicle orders",
         "Auto_Production_YoY_Pct": "Auto production growth", "Industrial_Util_Rate_Pct": "Industrial utilisation",
         "Vehicle_Inventory_Days": "Vehicle inventory days", "Raw_Material_Cost_Index": "Raw material cost",
         "Fuel_Price_Index": "Fuel price", "EV_Adoption_Index": "EV adoption index"}

kind = st.segmented_control("Scenario", ["Indicator shock", "Price decision"], default="Indicator shock",
                            label_visibility="collapsed") or "Indicator shock"
f = f.assign(scenario=f["P50"].astype(float))
if kind == "Indicator shock":
    c1, c2, c3 = st.columns([1.4, 1, 1])
    ind = c1.selectbox("Indicator", list(NAMES), format_func=NAMES.get)
    base_level = float(m[ind].loc["2026-10"])
    shock = c2.number_input("Change in points", value=-3.0 if ind == "ISM_Manufacturing_PMI" else -5.0, step=0.5)
    start = c3.selectbox("Starting", sorted(f["Date"].unique()))
    if ind == "EV_Adoption_Index":
        coef = card.get("ev_coef_per_EVI_point", {})
        eff = f["Powertrain"].map(lambda p: coef.get(p, 0.0) * shock).to_numpy()
        lag = np.zeros(len(f), dtype=int)
        how = ("Uses the model's own coefficients per index point (EV and ICE parts move; Universal parts do "
               "not).")
    else:
        dx = shock if ind in LEVEL else np.log((base_level + shock) / base_level)
        get = lambda fam, k, d: el.get(fam, {}).get(ind, {}).get(k, d)  # noqa: E731
        sl = f["Product_Family"].map(lambda fam: get(fam, "slope", 0.0))
        cr = f["Product_Family"].map(lambda fam: get(fam, "corr", 0.0))
        lag = f["Product_Family"].map(lambda fam: get(fam, "lag", 0)).astype(int).to_numpy()
        eff = (sl * dx * (cr.abs() >= 0.3)).to_numpy()
        how = ("Uses each family's historical sensitivity at its strongest lead of 0–6 months (year-over-year regression); "
               "links weaker than |r| = 0.3 are ignored. The lag structure is unstable over time, so read this "
               "as an order of magnitude, not a prediction.")
    months = pd.PeriodIndex(f["Date"], freq="M")
    active = (months - pd.Period(start, freq="M")).map(lambda x: x.n).to_numpy() >= lag
    f["scenario"] = f["P50"] * np.exp(np.where(active, eff, 0.0))
    what = f"{NAMES[ind]} {base_level:.1f} → {base_level + shock:.1f} from {start}"
else:
    c1, c2 = st.columns([1.4, 2])
    pi = c1.slider("Price increase on 1 January 2028 (%)", 0.0, 12.0, 4.0, 0.5,
                   help="Announced in the events calendar as about 4.0%.")
    pb = card["prebuy_log_per_pct"]
    d = pi - 4.0
    adj = {"2027-11": pb["Nov"] * d, "2027-12": pb["Dec"] * d, "2028-01": pb["Jan"] * d, "2028-02": pb["Feb"] * d}
    f["scenario"] = f["P50"] * np.exp(f["Date"].map(adj).fillna(0.0))
    with c2:
        st.markdown(f"<div class='lede' style='margin-top:1.6rem'>Customers buy ahead in November–December and "
                    f"order less in January–February, in proportion to the announced increase. Learned effect per "
                    f"percentage point: Nov {pb['Nov'] * 100:+.1f}%, Dec {pb['Dec'] * 100:+.1f}%, "
                    f"Jan {pb['Jan'] * 100:+.1f}%, Feb {pb['Feb'] * 100:+.1f}%.</div>", unsafe_allow_html=True)
    how = "Uses the pre-buy effects learned from the 2019–2026 price increases (2% to 9%)."
    what = f"1-January-2028 increase of {pi:.1f}% instead of 4.0%"

a = f.groupby("Date")[["P50", "scenario"]].sum().reset_index()
a["dt"] = pd.to_datetime(a["Date"])
delta = a["scenario"].sum() / a["P50"].sum() - 1
ui.kpis([
    ("Base forecast, 19 months", CH.fmt(a["P50"].sum()) + "<small>units</small>", "P50"),
    ("Scenario", CH.fmt(a["scenario"].sum()) + "<small>units</small>", what, True),
    ("Difference", f"{delta * 100:+.2f}%", f"{a['scenario'].sum() - a['P50'].sum():+,.0f} units"),
])
fig = go.Figure()
fig.add_trace(go.Scatter(x=a["dt"], y=a["P50"], name="Base forecast", mode="lines",
                         line=dict(color=T.FORECAST, width=2.2), hovertemplate="%{y:,.0f}<extra>base</extra>"))
fig.add_trace(go.Scatter(x=a["dt"], y=a["scenario"], name="Scenario", mode="lines", fill="tonexty",
                         fillcolor="rgba(227,162,26,0.18)", line=dict(color=T.AMBER, width=2.2),
                         hovertemplate="%{y:,.0f}<extra>scenario</extra>"))
fig.update_layout(height=360, title="Monthly forecast, base and scenario")
ui.chart(fig)

g = f.groupby("Product_Family")[["P50", "scenario"]].sum()
g["impact"] = g["scenario"] / g["P50"] - 1
g = g.sort_values("impact")
fig = go.Figure(go.Bar(x=g["impact"], y=g.index, orientation="h",
                       marker=dict(color=[T.COLOR.get(x) for x in g.index]),
                       text=[f"{v:+.2%}" for v in g["impact"]], textposition="outside", cliponaxis=False,
                       hovertemplate="%{y}: %{x:+.2%}<extra></extra>"))
lim = max(g["impact"].abs().max() * 1.35, 0.002)
fig.add_vline(x=0, line=dict(color=T.INK2, width=1))
fig.update_layout(height=300, title="Impact by family over the 19 months", hovermode="closest",
                  xaxis=dict(tickformat="+.1%", range=[-lim, lim], showspikes=False), yaxis=dict(ticksuffix="  "))
ui.chart(fig)
ui.note(how)
