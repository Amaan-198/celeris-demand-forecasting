import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

import charts as CH
import data as D
import theme as T

st.title("Forecast & accuracy")
st.markdown(f"<div class='cap'>{D.filter_caption()}</div>", unsafe_allow_html=True)

h = D.apply(D.history())
f = D.apply(D.forecast())
bt_all, metrics = D.backtest()
bt = D.apply(bt_all)

hm = CH.monthly(h, ["Units_Sold", "Demand", "Revenue_USD"])
fm = f.groupby("Date")[["P50", "P10", "P90"]].sum().reset_index()
fm = CH.aggregate_band(bt, fm.assign(Revenue=0))
fm["Date"] = pd.to_datetime(fm["Date"])
st.plotly_chart(CH.timeline(hm, fm, "units", "Forecast vs history"), width="stretch")

# ---------------------------------------------------------------- model comparison
st.subheader("How good is it? Rolling-origin backtest")
st.markdown("4 origins in October (2022, 2023, 2024, 2025) — like the real origin (2026-10) — each "
            "forecasting the next **19 months** using only data available at the origin (ordering "
            "cycles re-estimated per fold). Scored against **unconstrained demand**. "
            "**WAPE** = Σ|actual − forecast| / Σ actual; **bias** = Σ(forecast − actual) / Σ actual.")
models = {"pred": "Final: structural + LightGBM ensemble", "pred_structural": "Structural (de-lump → drivers → re-render)",
          "pred_lgbm": "Global LightGBM (direct multi-horizon)", "pred_seasonal_naive": "Baseline: seasonal naive",
          "pred_tsb": "Intermittent: TSB", "pred_sba": "Intermittent: SBA (Croston, bias-corrected)",
          "pred_croston": "Intermittent: Croston", "pred_flat_mean_12": "Baseline: 12-month mean"}
rows = [{"model": n, "WAPE": CH.wape(bt.truth, bt[c]), "bias": CH.bias(bt.truth, bt[c])}
        for c, n in models.items() if c in bt]
mt = pd.DataFrame(rows).sort_values("WAPE")
c1, c2 = st.columns([3, 2])
fig = go.Figure(go.Bar(x=mt["WAPE"], y=mt["model"], orientation="h",
                       marker=dict(color=[T.SERIES[0] if m.startswith("Final") else "#9ec5f4" for m in mt["model"]],
                                   line=dict(color=T.SURFACE, width=2)),
                       text=[f"{w:.1%}" for w in mt["WAPE"]], textposition="outside",
                       hovertemplate="%{y}<br>WAPE %{x:.2%}<extra></extra>"))
fig.update_layout(height=330, xaxis=dict(tickformat=".0%", range=[0, mt["WAPE"].max() * 1.15]),
                  yaxis=dict(autorange="reversed"), hovermode="closest", margin=dict(t=10))
c1.plotly_chart(fig, width="stretch")
loo = metrics.get("ensemble_loo_origin", {})
c2.markdown(f"""
**Reading it**
- The final model cuts error by **{1 - mt.iloc[0]['WAPE'] / mt.set_index('model').loc['Baseline: seasonal naive', 'WAPE']:.0%}**
  vs seasonal naive at this filter level.
- Flat methods (12-month mean, Croston family) cannot place orders in the right months —
  quarterly buyers order 0, 0, 3× — so WAPE punishes them.
- Ensemble weight 0.3 on LightGBM; chosen leave-one-origin-out it scores
  **{loo.get('wape', float('nan')):.2%}** overall (honest, all series).
- Noise floor: month-to-month demand noise is ≈ 0.33 in log terms, so ~25% WAPE is close to
  the best achievable at SKU × region × month.
""")

# ---------------------------------------------------------------- by family / region / horizon
st.subheader("Where the error is")
model_col = st.radio("Model", ["pred", "pred_structural", "pred_lgbm", "pred_seasonal_naive"],
                     format_func=lambda c: models[c], horizontal=True)


def by(col):
    g = bt.groupby(col)
    return pd.DataFrame({"WAPE": g.apply(lambda d: CH.wape(d.truth, d[model_col])),
                         "bias": g.apply(lambda d: CH.bias(d.truth, d[model_col])),
                         "volume": g["truth"].sum()}).reset_index()


for col, title in [("Product_Family", "family"), ("Region", "region")]:
    d = by(col).sort_values("WAPE")
    fig = make_subplots(rows=1, cols=2, shared_yaxes=True, horizontal_spacing=0.04,
                        subplot_titles=("WAPE", "Bias"))
    fig.add_trace(go.Bar(x=d["WAPE"], y=d[col], orientation="h", marker=dict(color=[T.COLOR.get(v, T.SERIES[0]) for v in d[col]]),
                         hovertemplate="%{y}: WAPE %{x:.1%}<extra></extra>", showlegend=False), 1, 1)
    fig.add_trace(go.Bar(x=d["bias"], y=d[col], orientation="h",
                         marker=dict(color=[T.SERIES[0] if b > 0 else T.SERIES[7] for b in d["bias"]]),
                         hovertemplate="%{y}: bias %{x:+.1%}<extra></extra>", showlegend=False), 1, 2)
    fig.update_xaxes(tickformat=".0%", row=1, col=1)
    fig.update_xaxes(tickformat="+.0%", zeroline=True, zerolinecolor=T.AXIS, row=1, col=2)
    fig.update_layout(height=60 + 34 * len(d), hovermode="closest", title=f"By {title}", margin=dict(t=60))
    st.plotly_chart(fig, width="stretch")

d = by("h")
fig = make_subplots(rows=1, cols=2, horizontal_spacing=0.08, subplot_titles=("WAPE by horizon (months ahead)", "Bias by horizon"))
fig.add_trace(go.Scatter(x=d["h"], y=d["WAPE"], mode="lines+markers", line=dict(color=T.SERIES[0], width=2),
                         marker=dict(size=8), showlegend=False, hovertemplate="h=%{x}: %{y:.1%}<extra></extra>"), 1, 1)
fig.add_trace(go.Bar(x=d["h"], y=d["bias"], marker=dict(color=[T.SERIES[0] if b > 0 else T.SERIES[7] for b in d["bias"]]),
                     showlegend=False, hovertemplate="h=%{x}: %{y:+.1%}<extra></extra>"), 1, 2)
fig.update_yaxes(tickformat=".0%", rangemode="tozero", row=1, col=1)
fig.update_yaxes(tickformat="+.0%", row=1, col=2)
fig.update_layout(height=300, hovermode="closest", margin=dict(t=50))
st.plotly_chart(fig, width="stretch")
st.caption("Error barely grows with horizon: demand is a stable level plus noise, so a well-estimated "
           "level is as good at 19 months as at 1. Winter months (h≈2–4, 13–16) carry the pre-buy effect.")

# ---------------------------------------------------------------- backtest replay
st.subheader("Backtest replay: forecast made at each origin vs what happened")
a = bt.groupby(["origin", "Date"])[["truth", model_col, "pred_seasonal_naive"]].sum().reset_index()
fig = make_subplots(rows=1, cols=4, subplot_titles=[f"origin {o}" for o in sorted(a["origin"].unique())],
                    shared_yaxes=True, horizontal_spacing=0.02)
for i, o in enumerate(sorted(a["origin"].unique())):
    d = a[a["origin"] == o]
    fig.add_trace(go.Scatter(x=d["Date"], y=d["truth"], name="actual", line=dict(color=T.HISTORY, width=2),
                             showlegend=i == 0, legendgroup="a"), 1, i + 1)
    fig.add_trace(go.Scatter(x=d["Date"], y=d[model_col], name="forecast", line=dict(color=T.FORECAST, width=2),
                             showlegend=i == 0, legendgroup="f"), 1, i + 1)
    fig.add_trace(go.Scatter(x=d["Date"], y=d["pred_seasonal_naive"], name="seasonal naive",
                             line=dict(color=T.MUTED, width=1, dash="dot"), showlegend=i == 0, legendgroup="s"), 1, i + 1)
fig.update_xaxes(type="category", nticks=4)
fig.update_layout(height=320, margin=dict(t=50))
st.plotly_chart(fig, width="stretch")

# ---------------------------------------------------------------- hierarchy coherence
st.subheader("Forecasts add up across the hierarchy")
tot = f["P50"].sum()
chk = pd.DataFrame({
    "level": ["SKU × region × month (submission rows)", "Product family", "Region", "Channel", "Customer",
              "Business unit"],
    "sum of P50": [tot, f.groupby("Product_Family")["P50"].sum().sum(), f.groupby("Region")["P50"].sum().sum(),
                   f.groupby("Sales_Channel")["P50"].sum().sum(), f.groupby("Customer_Name")["P50"].sum().sum(),
                   f.groupby("Business_Unit")["P50"].sum().sum()]})
chk["difference vs rows"] = chk["sum of P50"] - tot
st.dataframe(chk.style.format({"sum of P50": "{:,.1f}", "difference vs rows": "{:+.2f}"}), hide_index=True,
             width="stretch")
st.caption("Bottom-up by construction: every aggregate is the sum of the row forecasts, so all levels are "
           "coherent. Ranges are not summed (a sum of P90s is far too wide); aggregate P10/P90 come from the "
           "backtest errors of the same aggregate.")
