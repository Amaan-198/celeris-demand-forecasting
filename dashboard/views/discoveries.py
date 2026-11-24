"""What the data hides: seven patterns in the sales history, the evidence for each, and what it
changed in the forecast. Whole data set (no filters); evidence from celeris/analysis/discoveries.py."""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

import charts as CH
import data as D
import theme as T
import ui
from celeris.analysis import discoveries as X
from celeris.analysis import findings as FD
from celeris.analysis.insights import MAX_LEAD
from celeris.data import panel as P

w = D.window()
E = D.discoveries()  # evidence tables (celeris/analysis/discoveries.py)
metrics = D.load("backtest_metrics")["models"]
card = D.model_card()
stock = D.stockouts()
reg = D.register()
stab = D.insights("leadlag_stability.csv")

# ---------------------------------------------------------------- the numbers each heading states
lumps = E["lumps"].set_index("gap")
not_monthly = 1 - (D.history().sort_values("Date").groupby(D.KEY)["regime"].last() == "M").mean()
cal = E["calendar"]
deep = FD.calendar_dips(cal)
ev_cal = D.events()
moving = FD.moving_holidays(ev_cal)
drift = FD.holiday_drift_days(ev_cal, "Ramadan") or 0.0
win = E["winters"]
hist_w = win[~win["forecast"]]
spike = hist_w.loc[(hist_w["dec"] - hist_w["jan"]).idxmax()]
normal = hist_w.drop(spike.name)
normal = normal[normal["increase"] != spike["increase"]]
asked = stock["Requested_Units"].sum() + stock["Carried_In_Units"].sum()
lost = stock["Lost_Units"].sum()
suspected = int((reg["type"] == "stockout_suspected").sum())
pt = FD.powertrain_change(D.history(), D.forecast(), w)
p = stab.pivot_table(index=["Product_Family", "indicator"], columns="period", values=["lag", "corr"])
periods = sorted(stab["period"].unique())
same_lag = int((p[("lag", periods[0])] == p[("lag", periods[1])]).sum())
flips = int((np.sign(p[("corr", periods[0])]) != np.sign(p[("corr", periods[1])])).sum())
mom = D.insights("leadlag_mom.csv")
mom_r2 = mom.loc[mom["lag"] <= MAX_LEAD, "corr"].abs().max() ** 2
ns = E["noise_stats"]
wape = {k: v["wape"] for k, v in metrics.items()}
metrics_h = D.load("backtest_metrics")["horizon"]
flat = min(wape.get(k, np.inf) for k in ("croston", "sba", "tsb", "flat_mean_12"))

TITLES = [
    (
        "d1",
        f"Orders are not demand: {not_monthly:.0%} of series order in lumps, and each lump is the demand since "
        "the last order",
    ),
    ("d2", f"Every region has its own shutdown calendar, and {FD.number_word(len(moving))} of them move every year"),
    ("d3", f"Stockouts hid {lost / asked:.0%} of what customers asked for in shortage months"),
    (
        "d4",
        f"Customers pre-bought only once: before the {spike['increase']:g}% price increase of January "
        f"{int(spike['year'])}",
    ),
    ("d5", "EV parts grow with EV adoption, and adoption levels off in the forecast window"),
    ("d6", f"Economic indicators do not lead demand reliably: {flips} of {len(p)} links reverse direction"),
    ("d7", f"What remains is noise: a month's surprise says nothing about the next (correlation {ns['corr']:+.2f})"),
]
PARTS = [("What the orders hide", 0, 4), ("What moves the level", 4, 6), ("What is left", 6, 7)]

# ---------------------------------------------------------------- contents
st.markdown(
    "<div class='toc'>"
    + "".join(
        f"<div class='part'>{name}</div>"
        + "".join(
            f"<a href='#{k}'><span class='n'>{i + 1}</span><span>{t}</span></a>"
            for i, (k, t) in enumerate(TITLES)
            if a <= i < b
        )
        for name, a, b in PARTS
    )
    + "</div>",
    unsafe_allow_html=True,
)


def heading(i: int, lede: str) -> None:
    k, t = TITLES[i]
    st.markdown(f"<div id='{k}' class='anchor'></div>", unsafe_allow_html=True)
    ui.section(f"{i + 1}. {t}", lede)


def effect(text: str) -> None:
    st.markdown(f"<div class='effect'><b>In the forecast.</b> {text}</div>", unsafe_allow_html=True)


# ---------------------------------------------------------------- 1 lumps
heading(
    0,
    "Customers order monthly, every second month, quarterly or two months in three, at fixed points in the "
    "calendar. Measured against each series' own average month, an order placed one month after the previous "
    f"one is {lumps.at[1, 'median']:.1f} months' worth, after two months {lumps.at[2, 'median']:.1f} and after "
    f"three {lumps.at[3, 'median']:.1f}: the order carries the demand of every month since the last one.",
)
c1, c2 = st.columns([1, 1.25], gap="large")
with c1:  # one real quarterly buyer: what the lumps look like
    h = D.history()
    lo, hi = w.recent(12)
    last = h.sort_values("Date").groupby(D.KEY).tail(1)
    q = last[last["regime"].str.startswith("Q", na=False)]
    vol = h[h["Date"].between(lo, hi)].groupby(D.KEY)["Demand"].sum()
    key = vol.reindex(list(zip(q["SKU_ID"], q["Region"]))).idxmax()
    s = h[(h["SKU_ID"] == key[0]) & (h["Region"] == key[1])]
    s = s[s["Date"] >= w.shift(-36)]
    lat = D.load("latent_demand")
    ls = lat[(lat["SKU_ID"] == key[0]) & (lat["Region"] == key[1])]
    ls = ls.assign(Date=P.index_to_month(ls["t"].to_numpy()))
    ls = ls[ls["Date"] >= w.shift(-36)]
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=pd.to_datetime(s["Date"]),
            y=s["Demand"],
            name="Orders",
            marker=dict(color=T.tint(T.HISTORY, 0.55)),
            hovertemplate="%{x|%b %Y}: %{y:,.0f} ordered<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=pd.to_datetime(ls["Date"]),
            y=ls["latent"],
            name="Monthly demand behind them",
            mode="lines",
            line=dict(color=T.HISTORY, width=2, shape="hv"),
            hovertemplate="%{x|%b %Y}: %{y:,.0f} a month<extra></extra>",
        )
    )
    fig.update_layout(
        title=f"A quarterly buyer: {key[0]}, {key[1]}",
        height=330,
        hovermode="closest",
        bargap=0.35,
        xaxis=dict(type="date", showspikes=False),
        yaxis=dict(rangemode="tozero"),
        legend=dict(x=0, xanchor="left"),
    )
    ui.chart(fig)
with c2:  # the proof over all series: ridgeline of order size / average month by gap
    hist = E["lump_hist"]
    gaps = sorted(hist["gap"].unique())
    fig = make_subplots(rows=len(gaps), cols=1, shared_xaxes=True, vertical_spacing=0.04)
    for i, g in enumerate(gaps, 1):
        d = hist[hist["gap"] == g]
        med = lumps.at[g, "median"]
        fig.add_trace(
            go.Scatter(
                x=d["x"],
                y=d["density"],
                mode="lines",
                fill="tozeroy",
                line=dict(color=T.HISTORY, width=1.6, shape="spline", smoothing=0.6),
                fillcolor=T.tint(T.HISTORY, 0.82),
                showlegend=False,
                hovertemplate=f"{g} month{'s' if g > 1 else ''} since the last order<br>"
                "order ≈ %{x:.1f}× an average month<extra></extra>",
            ),
            i,
            1,
        )
        fig.add_vline(x=g, line=dict(color=T.INK2, dash="dot", width=1), row=i, col=1)
        fig.add_annotation(  # row label in the left margin, beside its curve
            x=0,
            xref="paper",
            xshift=-12,
            y=0.5,
            yref=f"y{'' if i == 1 else i} domain",
            showarrow=False,
            xanchor="right",
            yanchor="middle",
            align="right",
            text=f"<b>{g} month{'s' if g > 1 else ''}</b> since the<br>last order: {lumps.at[g, 'share']:.0%} of<br>"
            f"orders, median {med:.1f}×",
            font=dict(size=11.5, color=T.INK2),
        )
    fig.update_yaxes(visible=False, rangemode="tozero")
    fig.update_xaxes(range=[0, 4.6], dtick=1, ticksuffix="×", showspikes=False)
    fig.update_xaxes(title="order size ÷ the series' average month (dotted: 1, 2, 3 months' worth)", row=len(gaps))
    fig.update_layout(title="All orders, 4 years", height=330, hovermode="closest", margin=dict(t=44, b=40, l=150))
    ui.chart(fig)
effect(
    "It forecasts the steady monthly demand behind the orders and collects it back into each customer's order "
    f"months. Error falls from {wape['seasonal_naive']:.0%} (repeating last year) and {flat:.0%} (smoothing "
    f"methods, which spread every lump over all months) to {wape['ensemble']:.0%}."
)
st.page_link(
    "views/forecast_method.py", label="See the method step by step on one series", icon=":material/conversion_path:"
)

# ---------------------------------------------------------------- 2 shutdown calendar
regions = [r for r in T.REGIONS if r in set(cal["Region"])]
top = deep.set_index("Region")
heading(
    1,
    "Each cell is one month's demand against a normal month for that region; darker is lower. "
    f"Europe drops to {top.at['Europe', 'index']:.1f}× every August and North America to "
    f"{top.at['North America', 'index']:.1f}× every July. Asia Pacific follows Lunar New Year between January "
    f"and February, and Middle East & Africa follows Ramadan, which comes about {abs(drift):.0f} days earlier each "
    "year. "
    f"Latin America slows to {top.at['Latin America', 'index']:.1f}× every December, which the events calendar "
    "does not list. The 2020 lockdowns show as a band across spring 2020.",
)
ui.chart(CH.calendar_heatmap(cal, regions))
ui.note(CH.calendar_legend())
# fixed dips: the deepest recurring month of regions without a moving holiday, history against the forecast
moving_regions = (
    set(ev_cal.loc[ev_cal["Description"].str.startswith(tuple(moving)), "Scope_Value"]) if moving else set()
)
fixed = X.dips_in_forecast(cal)
fixed = fixed[~fixed["Region"].isin(moving_regions) & (fixed["history"] < 0.85)].dropna(subset=["forecast"])
in_window = {n: FD.holiday_in_window(ev_cal, n, w) for n in moving}
effect(
    "The fixed dips are repeated in the window (blue cells): "
    + ", ".join(
        f"{r.Region} {pd.Timestamp(2000, int(r.month), 1):%B} {r.forecast:.2f}× (history {r.history:.2f}×)"
        for r in fixed.itertuples()
    )
    + ". The moving ones follow the calendar: "
    + "; ".join(f"{n} {', '.join(m)}" for n, m in in_window.items() if m)
    + "."
)

# ---------------------------------------------------------------- 3 stockouts
sc = ev_cal[ev_cal["Event_Type"] == "Supply Constraint"].sort_values("Start_Month")
allocation = (
    f"From {pd.Period(sc.iloc[0]['Start_Month'], 'M'):%b %Y} to {pd.Period(sc.iloc[0]['End_Month'], 'M'):%b %Y} "
    f"{sc.iloc[0]['Scope_Value']} were allocated ({sc.iloc[0]['Description'].split(' - ')[0].lower()}): shipments "
    "fell well short of what customers requested. "
    if len(sc)
    else ""
)
heading(
    2,
    allocation + "Sales records show shipments, so they understate demand; the stockout file "
    f"gives the requested units. The file is incomplete: {suspected} more months show the same shortfall-and-"
    "catch-up signature without being listed.",
)
ui.chart(CH.stockout_gap(stock, D.events(), height=300))
effect(
    f"The model is trained on requested units, not shipments: {FD.units_text(lost)} units of demand that the sales "
    "records alone would have hidden."
)
st.page_link("views/stockouts.py", label="Stockouts & lost sales", icon=":material/inventory_2:")

# ---------------------------------------------------------------- 4 pre-buying
fc_w = win[win["forecast"]]
heading(
    3,
    "December and January demand of monthly buyers against their October–November level. A normal winter dips "
    f"to about {normal['dec'].median():.2f}× in December and {normal['jan'].median():.2f}× in January. Before "
    f"the {spike['increase']:g}% increase (announced in November), December rose to {spike['dec']:.2f}× and "
    f"January fell to {spike['jan']:.2f}×; increases of {normal['increase'].min():g}–{normal['increase'].max():g}% "
    "left no visible swing.",
)
fig = go.Figure()
xlab = [f"{r.winter}<br><span style='font-size:10.5px'>+{r.increase:g}%</span>" for r in win.itertuples()]
for col, name, c_hist, c_fc in [("dec", "December", T.HISTORY, T.FORECAST), ("jan", "January", T.STEEL, T.SOFT)]:
    fig.add_trace(
        go.Bar(
            x=xlab,
            y=win[col] - 1,
            base=1,
            name=name,
            marker=dict(color=[c_fc if f else c_hist for f in win["forecast"]], line=dict(width=0)),
            customdata=np.c_[win[col], win["increase"]],
            hovertemplate=f"{name}: %{{customdata[0]:.2f}}× the autumn level<br>"
            "January price increase +%{customdata[1]:g}%<extra>%{x}</extra>",
        )
    )
fig.add_hline(y=1, line=dict(color=T.INK2, width=1))
fig.add_annotation(
    x=xlab[int(np.flatnonzero(win["year"] == spike["year"])[0])],
    y=spike["dec"],
    yshift=10,
    showarrow=False,
    text=f"{spike['increase']:g}% increase announced",
    font=dict(size=11, color=T.INK),
)
fig.update_layout(
    height=320,
    hovermode="closest",
    bargap=0.3,
    bargroupgap=0.08,
    yaxis=dict(range=[0.6, 1.15], tickformat=".1f", ticksuffix="×", title=None),
    xaxis=dict(showspikes=False, tickfont=dict(size=11)),
)
ui.chart(fig)
ui.note(
    "Winter (and the size of the 1-January price increase). Dark: December, grey: January; blue: the forecast. "
    "Each winter compares the same monthly buyers in all four months."
)
if len(fc_w):
    min_pct = card.get("prebuy_min_pct", 0.0)
    first = fc_w.iloc[0]  # the first forecast winter (its October is the last actual month)
    jan_holidays = ev_cal[
        (ev_cal["Event_Type"] == "Holiday")
        & ev_cal["Start_Month"].str.endswith("-01")
        & ev_cal["Start_Month"].between(w.start, w.end)
    ]
    text = (
        f"Pre-buying is applied only to increases of at least {min_pct:g}% (any threshold between "
        f"{normal['increase'].max():g}% and {spike['increase']:g}% fits the history equally), so no swing is "
        f"forecast for the {' and '.join(f'{r.increase:g}% of {r.year}' for r in fc_w.itertuples())}. "
        if min_pct > 0
        else "The model scales pre-buying with the size of every increase. "
    )
    text += (
        f"Against November, the first forecast winter's December and January are {first['dec_nov']:.2f}× and "
        f"{first['jan_nov']:.2f}×, as in a normal winter ({normal['dec_nov'].median():.2f}× and "
        f"{normal['jan_nov'].median():.2f}×); it looks deeper in the chart because its October, the last actual "
        f"month, ran high ({first['oct_nov']:.2f}× November against {normal['oct_nov'].median():.2f}× normally)."
    )
    if len(jan_holidays):
        names = sorted({d.replace(" holiday period", "") for d in jan_holidays["Description"]})
        years = sorted({m[:4] for m in jan_holidays["Start_Month"]})
        text += f" In {', '.join(years)} {' and '.join(names)} start in January, which lowers that January."
    effect(text)

# ---------------------------------------------------------------- 5 EV
ec = card.get("ev_coef_per_EVI_point", {})
heading(
    4,
    "Demand of EV and ICE parts relative to Universal parts, each series compared with its own average so that new "
    f"SKUs do not count as growth. EV parts gained about {ec.get('EV', 0):.1%} per point of the EV adoption index "
    f"and ICE parts lost {abs(ec.get('ICE', 0)):.1%}. The index is given for the forecast window and levels off.",
)
ev = E["powertrain"]
c1, c2 = st.columns(2, gap="large")
with c1:
    fig = go.Figure()
    for col, name in [("EV", "EV parts"), ("ICE", "ICE parts")]:
        for part in (False, True):
            d = ev[ev["forecast"] == part]
            if part:  # start the forecast line at the last actual month
                d = pd.concat([ev[~ev["forecast"]].tail(1), d])
            fig.add_trace(
                go.Scatter(
                    x=pd.to_datetime(d["Date"]),
                    y=np.exp(d[col]),
                    name=name,
                    legendgroup=name,
                    showlegend=not part,
                    mode="lines",
                    line=dict(color=T.COLOR[col], width=2, dash="dash" if part else "solid"),
                    hovertemplate="%{x|%b %Y}: %{y:.2f}× Universal parts"
                    + (" (forecast)" if part else "")
                    + f"<extra>{name}</extra>",
                )
            )
    fcd = pd.to_datetime(ev.loc[ev["forecast"], "Date"])
    CH.add_projection_zone(fig, fcd, 2.2)
    CH.zone_to_back(fig)
    fig.update_layout(
        title="Demand relative to Universal parts",
        height=330,
        hovermode="x unified",
        yaxis=dict(
            type="log",
            range=[np.log10(0.25), np.log10(2.2)],
            tickvals=[0.25, 0.5, 1, 2],
            ticktext=["0.25×", "0.5×", "1×", "2×"],
        ),
        xaxis=dict(type="date"),
    )
    ui.chart(fig)
with c2:
    m = D.macro()
    m = m[m["Date"] >= ev["Date"].min()]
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
    CH.add_projection_zone(fig, dates[dates >= pd.Timestamp(w.start)], 110, label="Given for the forecast window")
    CH.zone_to_back(fig)
    fig.update_layout(
        title="EV adoption index (given)",
        height=330,
        showlegend=False,
        yaxis=dict(range=[0, 110]),
        xaxis=dict(type="date"),
    )
    ui.chart(fig)
if pt:
    effect(
        f"EV parts {pt['EV']:+.0%} and ICE parts {pt['ICE']:+.0%} in monthly demand over the window against the last "
        "12 months, and EV growth follows the index instead of compounding. Per-SKU trend lines, which keep "
        "extrapolating, were tested and scored worse (backtest error 36–37%)."
    )

# ---------------------------------------------------------------- 6 macro
heading(
    5,
    "For each product family and indicator, the strongest correlation between demand changes and the indicator's "
    f"earlier changes (lead of 0–{MAX_LEAD} months) was measured in {periods[0].replace('-', '–')} and in "
    f"{periods[1].replace('-', '–')}. A real leading indicator would keep its direction and its lead: {flips} of "
    f"{len(p)} pairs reverse direction and only {same_lag} keep their lead. Month-to-month, no indicator explains "
    f"more than {mom_r2:.0%} of demand changes.",
)
if "pair" in E:
    fam, ind = E["pair"]
    pc = E["pair_changes"]
    r = E["pair_corr"]
    lead = E["pair_lead"]
    fig = CH.pair_chart(
        pc, r, fam, ind, lead, f"For example: {fam} and {CH.INDICATOR_SHORT.get(ind, ind)} (12-month changes, scaled)"
    )
    ui.chart(fig)
    ui.note(
        "Both lines are 12-month changes scaled to the same spread (standard deviations), so they share one axis. "
        "They move together through the 2020 collapse and rebound, then part."
    )
effect(
    "Indicators stay out of the point forecast: even a perfect family-level index, known in advance, did not "
    "reduce backtest error. They drive the what-if scenarios instead, reported as a range."
)
c1, c2, _ = st.columns([1, 1, 1.4])
c1.page_link("views/drivers.py", label="Lead/lag map", icon=":material/query_stats:")
c2.page_link("views/what_if.py", label="What-if scenarios", icon=":material/tune:")

# ---------------------------------------------------------------- 7 noise
heading(
    6,
    "Each dot is one month of a monthly buyer: how far demand was from its usual level (across), against the same "
    f"for the next month (up). The cloud is round: a typical month is {ns['median_abs_pct']:.0%} off its usual "
    f"level, and that miss tells nothing about the next month (correlation {ns['corr']:+.2f} over {ns['n']:,} "
    "pairs).",
)
c1, c2 = st.columns([1, 1.1], gap="large", vertical_alignment="center")
with c1:
    nz = E["noise"]
    ticks = [0.5, 0.75, 1, 1.33, 2]
    fig = go.Figure(
        go.Scattergl(
            x=nz["r"],
            y=nz["next"],
            mode="markers",
            marker=dict(size=5, color=T.HISTORY, opacity=0.28),
            customdata=np.c_[nz["SKU_ID"], nz["Region"], nz["Date"], np.exp(nz["r"]), np.exp(nz["next"])],
            hovertemplate="%{customdata[0]}, %{customdata[1]}, %{customdata[2]}<br>"
            "this month %{customdata[3]:.2f}× its usual level, next month %{customdata[4]:.2f}×<extra></extra>",
        )
    )
    axis = dict(
        range=[np.log(0.4), np.log(2.5)],
        tickvals=np.log(ticks),
        ticktext=[f"{t:g}×" for t in ticks],
        showspikes=False,
        zeroline=True,
        zerolinecolor=T.AXIS,
        showgrid=True,
        gridcolor=T.GRID,
    )
    fig.update_layout(
        height=360,
        hovermode="closest",
        xaxis={**axis, "title": "this month against its usual level"},
        yaxis={**axis, "title": "next month", "scaleanchor": "x"},
        margin=dict(t=30),
    )
    ui.chart(fig)
with c2:
    effect(
        "Chasing last month's number would add error, so the forecast estimates each series' level and structure "
        "(cycle, calendar, lifecycle) and leaves the noise alone. As a yardstick, setting each monthly buyer's "
        f"month to the median of the six months either side, which takes hindsight, misses by {ns['bench_wape']:.1%} "
        f"(WAPE). On the same backtest months the forecast, made 1 to {metrics_h} months ahead, misses by "
        f"{ns['forecast_wape']:.1%}."
    )
    st.page_link("views/forecast_accuracy.py", label="Forecast & accuracy", icon=":material/target:")
ui.method(
    "For the size of the noise, a month's usual level is the median of the six months before and the six after it, "
    "without the month itself. For the correlation, this month is measured against the six months before it and "
    "the next month against the six after it (on logs): the two never share a month, so pure noise would show a "
    "correlation of zero (a baseline containing the neighbouring month biases it below zero, a shared one above). "
    "Monthly buyers "
    f"since {E['since']}, shutdown months left out; the chart shows a random sample of {len(E['noise']):,} pairs. "
    f"The yardstick and the forecast are scored on the same {ns['bench_n']:,} backtest rows: monthly buyers, "
    "months with demand, no shutdown, both neighbours' windows available. On every series and every month, "
    f"zeros included, the forecast scores {wape['ensemble']:.1%}."
)
