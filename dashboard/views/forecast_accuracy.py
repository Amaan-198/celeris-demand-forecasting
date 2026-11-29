import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

import charts as CH
import data as D
import theme as T
import ui
from celeris.evaluation.backtest import bias, wape
from celeris.evaluation.intervals import aggregate_band
from celeris.features.drivers import PRICE_INCREASE

h = D.apply(D.history())
f = D.apply(D.forecast())
bt_all, metrics = D.backtest()
bt = D.apply(bt_all)


def pct0(x: float) -> str:
    """A signed percentage that never prints '+0%' or '-0%'."""
    return "about 0%" if abs(x) < 0.005 else f"{x:+.0%}"


MODELS = {
    "pred": "Final: structural + LightGBM",
    "pred_structural": "Structural model",
    "pred_lgbm": "Global LightGBM",
    "pred_seasonal_naive": "Seasonal naive",
    "pred_tsb": "TSB",
    "pred_sba": "SBA",
    "pred_croston": "Croston",
    "pred_flat_mean_12": "12-month mean",
}

hm = CH.monthly(h, ["Units_Sold", "Demand"])
fm = f.groupby("Date")[["P50", "P10", "P90"]].sum().reset_index()
fm = aggregate_band(bt, fm)
fm["Date"] = pd.to_datetime(fm["Date"])

# backtest design, from the backtest itself (not typed in)
ORIGINS = sorted(bt_all["origin"].unique())
HORIZON = int(metrics.get("horizon", bt_all["h"].max()))
N_WORD = {2: "two", 3: "three", 4: "four", 5: "five", 6: "six"}.get(len(ORIGINS), str(len(ORIGINS)))
SPAN = f"{ORIGINS[0][:4]}–{ORIGINS[-1][:4]}"
LAST_H = int(bt_all.loc[bt_all["origin"] == ORIGINS[-1], "h"].max())

if len(bt):
    w, b = wape(bt.truth, bt.pred), bias(bt.truth, bt.pred)
    wn = wape(bt.truth, bt.pred_seasonal_naive)
    loo = metrics.get("blend_weight_chosen_out_of_sample", {})
    ui.summary(
        f"The backtest misses by <b>{w:.1%} of demand (WAPE)</b>, against <b>{wn:.1%}</b> "
        f"for seasonal naive (repeating last year). Bias is <b>{b:+.1%}</b>: "
        "the signed error, showing whether the forecast runs high or low."
    )
    ui.kpis(
        [
            dict(
                label="Backtest error (WAPE)",
                value=f"{w:.1%}",
                delta=f"{(w - wn) * 100:+.1f} pts vs seasonal naive",
                sub="past years replayed; lower is better",
                lead=True,
                spark=ui.spark([wn, w], [False, True]),
            ),
            ("Bias", f"{b * 100:+.1f}%", "below actuals on average" if b < 0 else "above actuals on average"),
            ("Rows scored", f"{len(bt):,}", f"{len(ORIGINS)} origins × up to {HORIZON} months"),
            (
                "WAPE, blend weight out of sample",
                f"{loo['wape'] * 100:.1f}%" if "wape" in loo else "–",
                "whole data set; weight picked on the other origins"
                if any(D.active_filters().values())
                else "weight picked on the other origins",
            ),
        ]
    )
fig = CH.timeline(hm, fm, "units", height=380)
CH.add_backtest_paths(fig, bt, anchor=hm.set_index("Date")["Demand"])
ui.chart(fig)
ui.source(
    f"Source: pipeline history, forecast and backtest. Dotted: each October forecast ({SPAN}), "
    f"shown 12 months ahead. Scores use all {HORIZON} months."
)

# ---------------------------------------------------------------- method
ui.section(
    f"Validation: {N_WORD} October origins, {HORIZON} months ahead, nothing from the future",
    "Scored against requested demand."
    + (f" The {ORIGINS[-1][:4]} origin has {LAST_H} months of actuals so far." if LAST_H < HORIZON else ""),
)
ui.method(
    "WAPE = Σ|actual − forecast| ÷ Σ actual; bias = Σ(forecast − actual) ÷ Σ actual, over all scored rows. "
    "Ordering cycles, levels, holiday and lifecycle effects and the LightGBM model are all re-fitted inside "
    "each fold; truth is requested units where a stockout was recorded."
)

if bt.empty:
    st.info("No backtest history for this selection (series that start in the forecast window).")
    st.stop()

# ---------------------------------------------------------------- model comparison
rows = [(n, wape(bt.truth, bt[c]), bias(bt.truth, bt[c])) for c, n in MODELS.items() if c in bt]
ui.section(
    f"The final blend cuts WAPE by {(wn - w) * 100:.1f} points against repeating last year",
    "A backtest replays a forecast from a past date, using only information available then.",
)
mt = pd.DataFrame(rows, columns=["model", "wape", "bias"]).sort_values("wape", ascending=False)
c1, c2 = st.columns([3, 2], gap="medium")
with c1:
    final = mt["model"].str.startswith("Final")
    fig = go.Figure(
        go.Bar(
            x=mt["wape"],
            y=mt["model"],
            orientation="h",
            text=[f"{v:.1%}" for v in mt["wape"]],
            textposition="outside",
            cliponaxis=False,
            marker=dict(color=[T.FORECAST if x else T.HISTORY_LIGHT for x in final]),
            customdata=mt["bias"],
            hovertemplate="%{y}<br>WAPE %{x:.2%} · bias %{customdata:+.1%}<extra></extra>",
        )
    )
    fig.update_layout(
        title="Error by method (lower is better)",
        height=330,
        hovermode="closest",
        xaxis=dict(tickformat=".0%", range=[0, mt["wape"].max() * 1.18], showspikes=False),
        yaxis=dict(ticksuffix="  "),
    )
    ui.chart(fig)
    ui.source(
        "All methods are scored on the same backtest rows, against requested demand. Croston, SBA and TSB are "
        "standard methods for intermittent demand; they smooth orders into a flat monthly rate."
    )
wt = D.model_card().get("model_info", {}).get("weights", {"structural": 0.7, "lgbm": 0.3})
noise = D.discoveries()["noise_stats"]  # same measure as on What the data hides
with c2:
    st.markdown(
        f"""
<div class='lede' style='margin-top:0.6rem'>
<b>Flat methods lose</b> because they spread a quarterly order over every month; the structural model
puts it in the order month.<br><br>
<b>The blend</b> ({wt["structural"]:.0%} structural, {wt["lgbm"]:.0%} LightGBM) beats both: business rules
plus patterns learned across all SKUs and regions.<br><br>
<b>The floor:</b> a typical month is {noise["median_abs_pct"]:.0%} off its usual level at random. On monthly
buyers, a hindsight yardstick (the median of the six months either side) misses by {noise["bench_wape"]:.1%};
the blend, on the same rows, by {noise["forecast_wape"]:.1%}.
</div>""",
        unsafe_allow_html=True,
    )

# ---------------------------------------------------------------- where the error is
ui.section(
    f"The blend's {w:.1%} WAPE hides differences between families and regions",
    "WAPE (bars) and bias (dots: left = under-forecast, right = over-forecast).",
)
model_col = st.segmented_control(
    "Model",
    ["pred", "pred_structural", "pred_lgbm", "pred_seasonal_naive"],
    default="pred",
    format_func=lambda c: MODELS[c],
    label_visibility="collapsed",
)
model_col = model_col or "pred"


def by(col: str) -> pd.DataFrame:
    g = bt.groupby(col)
    return pd.DataFrame(
        {
            "wape": g.apply(lambda d: wape(d.truth, d[model_col])),
            "bias": g.apply(lambda d: bias(d.truth, d[model_col])),
            "volume": g["truth"].sum(),
        }
    ).reset_index()


def wape_bias(d: pd.DataFrame, col: str, title: str) -> go.Figure:
    d = d.sort_values("wape")
    fig = make_subplots(rows=1, cols=2, shared_yaxes=True, column_widths=[0.6, 0.4], horizontal_spacing=0.12)
    fig.add_trace(
        go.Bar(
            x=d["wape"],
            y=d[col],
            orientation="h",
            marker=dict(color=T.HISTORY_LIGHT),
            text=[f"{v:.1%}" for v in d["wape"]],
            textposition="inside",
            insidetextanchor="end",
            textfont=dict(color=T.INK, size=11),
            showlegend=False,
            customdata=d["volume"],
            hovertemplate="%{y}<br>WAPE %{x:.1%} · %{customdata:,.0f} units scored<extra></extra>",
        ),
        1,
        1,
    )
    lim = max(0.05, d["bias"].abs().max() * 1.25)
    t = 0.05 if lim < 0.1 else 0.1 if lim < 0.2 else 0.2
    for y, v in zip(d[col], d["bias"]):
        fig.add_trace(
            go.Scatter(
                x=[0, v], y=[y, y], mode="lines", line=dict(color=T.RULE, width=2), showlegend=False, hoverinfo="skip"
            ),
            1,
            2,
        )
    fig.add_trace(
        go.Scatter(
            x=d["bias"],
            y=d[col],
            mode="markers",
            marker=dict(size=9, color=T.INK2),
            showlegend=False,
            hovertemplate="%{y}<br>bias %{x:+.1%}<extra></extra>",
        ),
        1,
        2,
    )
    fig.add_vline(x=0, line=dict(color=T.AXIS, width=1), row=1, col=2)
    fig.update_xaxes(tickformat=".0%", rangemode="tozero", showspikes=False, row=1, col=1)
    fig.update_xaxes(tickformat=".0%", range=[-lim, lim], showspikes=False, tickvals=[-t, t], tickangle=0, row=1, col=2)
    fig.update_yaxes(ticksuffix="  ")
    fig.update_layout(title=title, height=70 + 34 * len(d), hovermode="closest", bargap=0.3)
    return fig


c1, c2 = st.columns(2, gap="medium")
with c1:
    ui.chart(wape_bias(by("Product_Family"), "Product_Family", "By product family"))
with c2:
    reg_ = by("Region")
    ui.chart(wape_bias(reg_, "Region", "By region"))
    MEA = "Middle East & Africa"  # the region entered most recently (first sales in 2022)
    if (reg_["Region"] == MEA).any() and reg_["Region"].nunique() > 1:
        ob = bt[bt["Region"] == MEA].groupby("origin").apply(lambda d: bias(d.truth, d[model_col]))
        opened = pd.Period(h.loc[h["Region"] == MEA, "Date"].min(), "M").strftime("%b %Y")
        st.markdown(
            "<div class='note' style='margin-bottom:1.6rem'>"
            + f"{MEA} opened in {opened} and was still ramping up at the early origins: bias "
            f"{pct0(ob.iloc[0])} in the forecast made in {pd.Period(ob.index[0], 'M'):%b %Y}, "
            f"{pct0(ob.iloc[-1])} in the one made in {pd.Period(ob.index[-1], 'M'):%b %Y}." + "</div>",
            unsafe_allow_html=True,
        )
d = by("h")
ui.source("Source: selected method in the pipeline backtest; bars are WAPE and the separate dot panels show bias.")
c1, c2 = st.columns(2, gap="medium")
for col, y, title, color, fmt_ in [
    (c1, "wape", "WAPE by months ahead", T.FORECAST, ".0%"),
    (c2, "bias", "Bias by months ahead", T.INK2, ".0%"),
]:
    fig = go.Figure(
        go.Scatter(
            x=d["h"],
            y=d[y],
            mode="lines+markers",
            line=dict(color=color, width=2),
            marker=dict(size=6),
            hovertemplate="%{x} months ahead: %{y:+.1%}<extra></extra>"
            if y == "bias"
            else "%{x} months ahead: %{y:.1%}<extra></extra>",
        )
    )
    if y == "bias":
        fig.add_hline(y=0, line=dict(color=T.INK2, width=1))
        lo = min(d[y].min() * 1.25, -0.02)
        fig.update_yaxes(range=[lo, max(d[y].max() * 1.25, -lo * 0.25)])
    else:
        fig.update_yaxes(range=[0, d[y].max() * 1.35])
    last = d.iloc[-1]
    CH.end_label(
        fig,
        last["h"],
        last[y],
        f"{last[y]:+.1%}" if y == "bias" else f"{last[y]:.1%}",
        color,
        xanchor="right",
        xshift=-5,
        yshift=15,
    )
    prebuy = bt[bt["Date"] == "2022-12"]
    if len(prebuy):
        ahead = int(prebuy["h"].iloc[0])
        point = d[d["h"] == ahead]
        if len(point):
            CH.callout(fig, ahead, point[y].iloc[0], "Dec 2022<br>pre-buy", ax=24, ay=-30)
    fig.update_layout(
        title=title,
        height=270,
        hovermode="closest",
        showlegend=False,
        xaxis=dict(title="months after the origin", dtick=3, showspikes=False),
        yaxis=dict(tickformat=fmt_),
    )
    with col:
        ui.chart(fig)
# the single largest monthly miss (selection total per origin x month), to explain the dips in the bias line
mm = bt.groupby(["origin", "Date"])[["truth", model_col]].sum()
mm = mm[mm["truth"] > 0]
worst_note = ""
if len(mm):
    o, d = ((mm[model_col] - mm["truth"]) / mm["truth"]).idxmin()
    miss = (mm.at[(o, d), model_col] - mm.at[(o, d), "truth"]) / mm.at[(o, d), "truth"]
    jan_year = int(d[:4]) + (d[5:] in ("11", "12"))
    pct = PRICE_INCREASE.get(jan_year, 0.0)
    big = pct >= D.model_card().get("prebuy_min_pct", 0.0) > 0 and d[5:] in ("11", "12", "01", "02")
    worst_note = (
        f" The largest single miss is {pd.Period(d, 'M'):%b %Y} ({miss:+.0%}, "
        f"forecast made in {pd.Period(o, 'M'):%b %Y})"
        + (
            f": customers pre-bought ahead of the {pct:g}% increase of January {jan_year}, "
            "which no earlier year showed."
            if big
            else "."
        )
    )
ui.note(
    "Error barely grows with the horizon: demand is a stable level plus noise, so a well-estimated level "
    "is about as good 19 months out as next month." + worst_note
)

# ---------------------------------------------------------------- replay (animated)
WHO = {"pred": "the final model", "pred_structural": "the structural model", "pred_lgbm": "LightGBM"}
per_origin = bt.groupby("origin").apply(lambda d: wape(d.truth, d[model_col]) < wape(d.truth, d.pred_seasonal_naive))
ui.section(
    "Backtest replay"
    if model_col == "pred_seasonal_naive"
    else f"Backtest replay: {WHO[model_col]} beats repeating last year at "
    + (
        f"all {len(per_origin)} origins"
        if per_origin.all()
        else f"{int(per_origin.sum())} of {len(per_origin)} origins"
    ),
    "Opens on the most recent origin; Play steps through all of them from the first, the slider picks one.",
)
cols = list(dict.fromkeys(["truth", model_col, "pred_seasonal_naive"]))  # the model may be seasonal naive itself
a = bt.groupby(["origin", "Date"])[cols].sum().reset_index()
a["x"] = a.groupby("origin").cumcount() + 1
origins = sorted(a["origin"].unique())
ymax = a[cols].max().max() * 1.06
ymin = a[cols].min().min() * 0.85


def traces(o):
    d = a[a["origin"] == o]
    lab = [f"{dt} (+{x})" for dt, x in zip(d["Date"], d["x"])]
    result = [
        go.Scatter(
            x=d["x"],
            y=d["truth"],
            name="Actual demand",
            mode="lines+markers",
            line=dict(color=T.HISTORY, width=2),
            marker=dict(size=5),
            customdata=lab,
            hovertemplate="%{customdata}<br>actual %{y:,.0f}<extra></extra>",
        ),
        go.Scatter(
            x=d["x"],
            y=d[model_col],
            name="Forecast",
            mode="lines+markers",
            line=dict(color=T.FORECAST, width=2.4),
            marker=dict(size=5),
            customdata=lab,
            hovertemplate="forecast %{y:,.0f}<extra></extra>",
        ),
        go.Scatter(
            x=d["x"],
            y=d["pred_seasonal_naive"],
            name="Seasonal naive",
            mode="lines",
            line=dict(color=T.MUTED, width=1.4, dash="dot"),
            hovertemplate="seasonal naive %{y:,.0f}<extra></extra>",
        ),
    ]
    return result[:2] if model_col == "pred_seasonal_naive" else result


def label(o):
    d = bt[bt["origin"] == o]
    return (
        f"Forecast made in {pd.Period(o, 'M'):%b %Y}: WAPE {wape(d.truth, d[model_col]):.1%}, "
        f"seasonal naive {wape(d.truth, d.pred_seasonal_naive):.1%}"
    )


first = origins[-1]  # opens on the most recent origin: the situation closest to the real forecast


def replay_labels(origin):
    last = a[a["origin"] == origin].iloc[-1]
    labels = [
        (last["truth"], "Actual", T.HISTORY),
        (last[model_col], "Forecast", T.FORECAST),
        (last["pred_seasonal_naive"], "Seasonal naive", T.INK2),
    ]
    if model_col == "pred_seasonal_naive":
        labels = labels[:2]
    labels.sort()
    temp = go.Figure()
    for i, (value, name, color) in enumerate(labels):
        CH.end_label(temp, last["x"], value, f"{name} {CH.fmt(value)}", color, yshift=(i - (len(labels) - 1) / 2) * 16)
    return temp.layout.annotations


fig = go.Figure(
    data=traces(first),
    frames=[
        go.Frame(data=traces(o), name=o, layout=go.Layout(title_text=label(o), annotations=replay_labels(o)))
        for o in origins
    ],
)
fig.update_layout(
    title=label(first),
    annotations=replay_labels(first),
    showlegend=False,
    height=400,
    yaxis=dict(range=[ymin, ymax]),
    xaxis=dict(title="months after the origin", range=[0.5, 19.5], dtick=1, showspikes=False),
    margin=dict(t=56, b=96, r=130),
    updatemenus=[
        dict(
            type="buttons",
            direction="left",
            x=0,
            y=-0.2,
            xanchor="left",
            yanchor="top",
            showactive=False,
            bgcolor="white",
            bordercolor=T.RULE,
            font=dict(size=12),
            buttons=[
                dict(
                    label="▶  Play",
                    method="animate",
                    args=[
                        None,
                        dict(
                            frame=dict(duration=1600, redraw=True),
                            fromcurrent=False,  # Play runs through every origin from the first
                            transition=dict(duration=650, easing="cubic-in-out"),
                        ),
                    ],
                ),
                dict(
                    label="❚❚  Pause",
                    method="animate",
                    args=[[None], dict(frame=dict(duration=0, redraw=False), mode="immediate")],
                ),
            ],
        )
    ],
    sliders=[
        dict(
            active=len(origins) - 1,
            x=0.2,
            len=0.8,
            y=-0.2,
            yanchor="top",
            currentvalue=dict(visible=False),
            font=dict(size=11, color=T.INK2),
            bgcolor=T.RULE,
            bordercolor=T.RULE,
            tickcolor=T.AXIS,
            steps=[
                dict(
                    label=pd.Period(o, "M").strftime("%b %Y"),
                    method="animate",
                    args=[
                        [o],
                        dict(
                            frame=dict(duration=650, redraw=True),
                            mode="immediate",
                            transition=dict(duration=500, easing="cubic-in-out"),
                        ),
                    ],
                )
                for o in origins
            ],
        )
    ],
)
ui.chart(fig, key="replay")
ui.source(
    "Source: pipeline backtest totals by origin and month. Grey: actual; blue: the selected forecast. "
    + (
        "Dotted grey: seasonal naive."
        if model_col != "pred_seasonal_naive"
        else "The selected forecast is seasonal naive."
    )
)

# ---------------------------------------------------------------- hierarchy coherence
# bottom-up: every total is a sum of submitted rows. The one real gap is rounding each row to an integer.
tot, sub = f["P50"].sum(), int(f["Units_Sold_Forecast"].sum())
ui.section(
    f"Forecasts are bottom-up: every total adds up to the {sub:,} units submitted"
    if len(f)
    else "Forecasts are bottom-up",
    "Every family, region, channel or customer total is a sum of the same SKU × region × month rows"
    + (
        f" (rounding each row to whole units moves the total by {ui.signed(sub - tot, pct=False, digits=0)} against "
        "the unrounded P50)"
        if len(f)
        else ""
    )
    + ". Ranges are not summed (a sum of P90s is far too wide): aggregate P10/P90 come from the backtest errors of "
    "the same aggregate.",
)
