"""What the data hides: the story of the sales history in four chapters around one idea, orders are not
demand. Each finding says what happens, why it matters and what to do, shows one chart of evidence and
keeps the technical detail in a Method box. Whole data set (no filters); evidence from
celeris/analysis/discoveries.py and celeris/analysis/customers.py."""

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
E = D.discoveries()  # evidence tables (discoveries.py)
S = D.story()  # evidence (customers.py)
metrics = D.load("backtest_metrics")["models"]
card = D.model_card()
stock = D.stockouts()
reg = D.register()
stab = D.insights("leadlag_stability.csv")
ev_cal = D.events()

# ---------------------------------------------------------------- the numbers the headlines state
lumps = E["lumps"].set_index("gap")
not_monthly = 1 - (D.history().sort_values("Date").groupby(D.KEY)["regime"].last() == "M").mean()
cal = E["calendar"]
deep = FD.calendar_dips(cal)
moving = FD.moving_holidays(ev_cal)
drift = FD.holiday_drift_days(ev_cal, "Ramadan") or 0.0
win = E["winters"]
hist_w = win[~win["forecast"]]
spike = hist_w.loc[(hist_w["dec"] - hist_w["jan"]).idxmax()]
normal = hist_w.drop(spike.name)
normal = normal[normal["increase"] != spike["increase"]]
asked = stock["Requested_Units"].sum() + stock["Carried_In_Units"].sum()
lost_units = stock["Lost_Units"].sum()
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

# findings evidence (customers.py)
pb = S["prebuy"]
pb_spike = pb[pb["year"] == spike["year"]].set_index("channel")
buyers = pb_spike[pb_spike["dec_vs_normal"] > 1.2].index.tolist()  # channels that pre-bought
others = [c for c in pb_spike.index if c not in buyers]
pb_dec = pb_spike.loc[buyers, "dec_vs_normal"]
pb_jan = pb_spike.loc[buyers, "jan_vs_normal"]
loss = S["losses"]
warn = loss["warning"].set_index("missed")
af = S["aftermath"]
succ = S["successions"]
tech_change = int((succ["old_tech"] != succ["new_tech"]).sum())
bias_rm = S["region_bias"]
lvl = S["level"]


def x_of_n(k: int, n: int) -> str:
    return f"{k} of {n}"


def month_name(m: int) -> str:
    return pd.Timestamp(2000, int(m), 1).strftime("%B")


def period_text(a: str, b: str) -> str:
    pa, pb_ = pd.Period(a, "M"), pd.Period(b, "M")
    return (
        pa.strftime("%b %Y")
        if pa == pb_
        else f"{pa:%b}–{pb_:%b %Y}"
        if pa.year == pb_.year
        else f"{pa:%b %Y}–{pb_:%b %Y}"
    )


# chapters: (anchor, kicker, title, summary, [(anchor, headline)])
F = {
    "lumps": "Orders arrive in lumps; the demand behind them is steady",
    "stockouts": f"Stockouts hid {lost_units / asked:.0%} of what customers asked for; "
    "no lasting demand drop is visible",
    "prebuy": "Before a large price increase, Aftermarket and Tier-1 Distributor buy early in December",
    "losses": "Accounts are lost suddenly, at full volume; two missed months are the warning",
    "events": "A customer's shutdown is demand lost, and its new capacity is demand gained at once",
    "successors": "A replacement part is a new product, not a relabelled old one",
    "calendar": f"Every region has its own calendar; {FD.number_word(len(moving))} holidays move every year and "
    "some seasons are not in the events calendar",
    "ev": "EV parts grow with EV adoption, and adoption levels off in the forecast window",
    "macro": f"Economic indicators do not lead demand reliably: {flips} of {len(p)} links reverse direction",
    "noise": "What remains is noise: no forecast can know a single month",
}
CHAPTERS = [
    (
        "c1",
        "Chapter 1",
        "Orders are not demand",
        "What a customer orders in a month is not what it needs that month. Three patterns separate the two.",
        ["lumps", "stockouts", "prebuy"],
    ),
    (
        "c2",
        "Chapter 2",
        "Customers change suddenly",
        "Accounts, plants and products change in steps, not trends. Each step shows up at full size from the first "
        "month.",
        ["losses", "events", "successors"],
    ),
    (
        "c3",
        "Chapter 3",
        "The calendar and the market",
        "What moves the level of demand over the year and over the years, and what does not.",
        ["calendar", "ev", "macro"],
    ),
    ("c4", "Chapter 4", "What is left", "How close the forecast can get, and why.", ["noise"]),
]
NUM = {k: i + 1 for i, k in enumerate(k for c in CHAPTERS for k in c[4])}

ui.summary(
    f"What customers order is not what they need. <b>{not_monthly:.0%}</b> of SKU-region pairs order in lumps, "
    "stockouts hid "
    f"<b>{lost_units / asked:.0%}</b> of requests in shortage months, and accounts stop at full volume. "
    f"{len(NUM)} findings in four chapters, each with what it means and what to do."
)

# ---------------------------------------------------------------- contents
st.markdown(
    "<div class='toc'>"
    + "".join(
        f"<div><div class='part'>{kick} · {title}</div>"
        + "".join(f"<a href='#{k}'><span class='n'>{NUM[k]}</span><span>{F[k]}</span></a>" for k in keys)
        + "</div>"
        for _, kick, title, _, keys in CHAPTERS
    )
    + "</div>",
    unsafe_allow_html=True,
)


def heading(k: str, lede: str = "") -> None:
    st.markdown(f"<div id='{k}' class='anchor'></div>", unsafe_allow_html=True)
    ui.section(f"{NUM[k]}. {F[k]}", lede)


def effect(text: str) -> None:
    st.markdown(f"<div class='effect'><b>In the forecast.</b> {text}</div>", unsafe_allow_html=True)


def chapter(i: int) -> None:
    a, kick, title, summ, _ = CHAPTERS[i]
    ui.chapter(kick, title, summ, a)


ratio_axis = dict(tickformat=".1f", ticksuffix="×", title=None)

# =============================================================== chapter 1: orders are not demand
chapter(0)

# ---------------------------------------------------------------- 1 lumps
heading("lumps")
ui.wwd(
    f"<b>{not_monthly:.0%}</b> of SKU-region pairs order every second month, quarterly or two months in three, at "
    "fixed "
    "points in the calendar. Each order carries the demand of every month since the last one: an order placed one "
    f"month after the previous is a median <b>{lumps.at[1, 'median']:.1f}</b> months' worth, after two months "
    f"<b>{lumps.at[2, 'median']:.1f}</b>, after three <b>{lumps.at[3, 'median']:.1f}</b>.",
    "Month-by-month orders swing between zero and a lump, so a forecast of orders misplaces or smears them: "
    f"repeating last year misses by {wape['seasonal_naive']:.0%} and smoothing methods by {flat:.0%}.",
    "Plan on the steady monthly demand behind the orders, then place it in each customer's order months.",
)
c1, c2 = st.columns([1, 1.25], gap="large")
with c1:  # one real quarterly buyer
    h = D.history()
    lo, hi = w.recent(12)
    last = h.sort_values("Date").groupby(D.KEY).tail(1)
    q = last[last["regime"].str.startswith("Q", na=False)]
    vol = h[h["Date"].between(lo, hi)].groupby(D.KEY)["Demand"].sum()
    key = vol.reindex(list(zip(q["SKU_ID"], q["Region"]))).idxmax()
    s = h[(h["SKU_ID"] == key[0]) & (h["Region"] == key[1])]
    s = s[s["Date"] >= w.shift(-30)]
    lat = D.load("latent_demand")
    ls = lat[(lat["SKU_ID"] == key[0]) & (lat["Region"] == key[1])]
    ls = ls.assign(Date=P.index_to_month(ls["t"].to_numpy()))
    ls = ls[ls["Date"] >= w.shift(-30)]
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=pd.to_datetime(s["Date"]),
            y=s["Demand"],
            name="Orders",
            marker=dict(color=T.HISTORY_LIGHT),
            hovertemplate="%{x|%b %Y}: %{y:,.0f} ordered<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=pd.to_datetime(ls["Date"]),
            y=ls["latent"],
            name="Monthly demand",
            mode="lines",
            line=dict(color=T.INK, width=2.2, shape="hv"),  # history: blue is kept for the forecast
            hovertemplate="%{x|%b %Y}: %{y:,.0f} a month<extra></extra>",
        )
    )
    orders = s[s["Demand"] > 0]
    typical = orders.iloc[(orders["Demand"] - orders["Demand"].median()).abs().argmin()]  # a median-sized order
    avg = ls["latent"].mean()
    CH.callout(
        fig,
        pd.Timestamp(typical["Date"]),
        typical["Demand"],
        f"a typical order<br>≈ {orders['Demand'].median() / avg:.1f} months of demand",
        ax=20,
        ay=-62,
    )
    fig.update_layout(
        title=f"{T.span('Orders', T.HISTORY)} arrive in lumps, {T.span('demand', T.INK)} doesn't",
        height=340,
        hovermode="closest",
        showlegend=False,
        bargap=0.35,
        xaxis=dict(
            type="date",
            showspikes=False,
            range=[
                pd.Timestamp(s["Date"].min()) - pd.Timedelta(days=15),
                pd.Timestamp(s["Date"].max()) + pd.Timedelta(days=15),
            ],
        ),
        yaxis=dict(range=[0, s["Demand"].max() * 1.3]),  # headroom for the callout
    )
    ui.chart(fig)
    ui.source(f"A quarterly buyer: {key[0]}, {key[1]}. Monthly demand = each order spread over the months it covers.")
with c2:  # the proof over all series: ridgeline of order size / average month by gap
    hist = E["lump_hist"]
    gaps = sorted(hist["gap"].unique())
    fig = make_subplots(rows=len(gaps), cols=1, shared_xaxes=True, vertical_spacing=0.05)
    for i, g in enumerate(gaps, 1):
        d = hist[hist["gap"] == g]
        med = lumps.at[g, "median"]
        fig.add_trace(
            go.Scatter(
                x=d["x"],
                y=d["density"],
                mode="lines",
                fill="tozeroy",
                line=dict(color=T.HISTORY, width=1.4, shape="spline", smoothing=0.6),
                fillcolor=T.tint(T.HISTORY, 0.7),
                showlegend=False,
                hovertemplate=f"{g} month{'s' if g > 1 else ''} since the last order<br>"
                "order ≈ %{x:.1f}× an average month<extra></extra>",
            ),
            i,
            1,
        )
        fig.add_vline(x=med, line=dict(color=T.INK, width=1.4), row=i, col=1)  # the median, named in the row label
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
            text=f"<b>{g} month{'s' if g > 1 else ''}</b> since the<br>last order ({lumps.at[g, 'share']:.0%}):<br>"
            f"median <b>{med:.1f}×</b>",
            font=dict(size=11.5, color=T.INK2),
        )
    fig.update_yaxes(visible=False, rangemode="tozero")
    fig.update_xaxes(range=[0, 4.6], dtick=1, ticksuffix="×", showspikes=False, showline=False)
    fig.update_xaxes(title="order size ÷ the series' average month", showline=True, row=len(gaps))
    fig.update_layout(
        title="The longer since the last order, the bigger the order",
        height=340,
        hovermode="closest",
        margin=dict(t=44, b=40, l=150),
    )
    ui.chart(fig)
    ui.source(f"All orders of series with three years of history, since {E['since']}.")
effect(
    "It forecasts the steady monthly demand behind the orders and collects it back into each customer's order "
    f"months. Error falls from {wape['seasonal_naive']:.0%} (repeating last year) and {flat:.0%} (smoothing "
    f"methods, which spread every lump over all months) to {wape['ensemble']:.0%}."
)
st.page_link("views/forecast_method.py", label="See the method on one series", icon=":material/conversion_path:")
ui.method(
    "Order size is compared with the series' plain average month (months without an order included), so the "
    "measure does not depend on the model it motivates. Ordering cycles are detected per series with a Viterbi "
    "pass over nine states (monthly, two bimonthly phases, three quarterly phases, three two-in-three phases)."
)

# ---------------------------------------------------------------- 2 stockouts
heading("stockouts")
ws, wo = af.loc["stockout"], af.loc["placebo"]
nxt = [c for c in af.columns if c not in ("during", "episodes")]
ui.wwd(
    f"When stock ran out, shipments fell short of requests: <b>{FD.units_text(lost_units)}</b> units, "
    f"{lost_units / asked:.0%} of what was asked for in those months, mostly in the "
    f"{ev_cal.loc[ev_cal['Event_Type'] == 'Supply Constraint', 'Scope_Value'].iloc[0]} allocation. "
    f"The stockout file is incomplete: {suspected} more months show the same shortfall and catch-up. "
    f"Customers kept asking for the full amount during a stockout and came back at their normal level afterwards.",
    "Sales records alone understate demand exactly when supply was tight. These isolated episodes show "
    "no lasting demand drop after the delayed backorders arrive.",
    "Forecast from what customers requested, not from what was shipped. Value safety stock by the units a "
    "stockout loses; these data show no lasting account damage to add to that cost.",
)
c1, c2 = st.columns([1.55, 1], gap="large")
with c1:
    fig = CH.stockout_gap(stock, ev_cal, height=320)
    fig.update_layout(
        title=f"{T.span('Requested', T.RED)} against {T.span('shipped', T.HISTORY)} units, stockout months",
        showlegend=False,
    )
    ui.chart(fig)
with c2:
    labels = {"during": "During the stockout", "1-1": "The next month", "2-7": "2 to 7 months later"}
    rows_ = [k for k in ("during", *nxt) if k in labels]
    fig = go.Figure()
    for kind, color, name in [("placebo", T.HISTORY, "normal months"), ("stockout", T.RED, "stockouts")]:
        v = af.loc[kind, rows_].to_numpy(dtype=float)
        fig.add_trace(
            go.Scatter(
                x=np.expm1(v),
                y=[labels[k] for k in rows_],
                mode="markers+text",
                cliponaxis=False,
                marker=dict(size=11, color=color),
                text=[
                    (f"about {round(x * 100, -1):+.0f}%" if abs(x) >= 0.05 else f"{x:+.1%}")
                    if kind == "stockout"
                    else ""
                    for x in np.expm1(v)
                ],
                textposition="middle right",  # beside the dot, clear of the zero line
                textfont=dict(color=T.INK, size=11.5),
                name=name,
                hovertemplate="%{y}: %{x:+.1%} " + name + "<extra></extra>",
            )
        )
    fig.add_vline(x=0, line=dict(color=T.AXIS, width=1))
    # direct label (G2) on the grey dot of the row where the red dot sits far away, so the two never touch;
    # an annotation, so its background keeps the zero line from running through the text
    grey_row = "1-1" if "1-1" in rows_ else rows_[0]
    fig.add_annotation(
        x=float(np.expm1(af.at["placebo", grey_row])),
        y=labels[grey_row],
        text="normal months",
        showarrow=False,
        yshift=15,
        font=dict(size=11.5, color=T.INK2),
        bgcolor=T.rgba(T.PAPER, 0.9),
    )
    fig.update_layout(
        title=f"Demand after a {T.span('stockout', T.RED)} against {T.span('normal months', T.HISTORY)}",
        height=320,
        hovermode="closest",
        showlegend=False,
        xaxis=dict(
            tickvals=[-0.05, 0, 0.1],
            ticktext=["−5%", "0", "+10%"],
            tickangle=0,
            range=[-0.08, 0.2],  # room for the labels right of the dots
            showspikes=False,
            title="demand against the same family and region",
        ),
        yaxis=dict(autorange="reversed", ticksuffix="  ", showgrid=False),
    )
    ui.chart(fig)
effect(
    f"The model is trained on requested units, not shipments: {FD.units_text(lost_units)} units of demand that the "
    "sales records alone would have hidden."
)
st.page_link("views/stockouts.py", label="Stockouts & lost sales", icon=":material/inventory_2:")
ui.method(
    f"Right chart: {int(ws['episodes'])} isolated stockout months of monthly buyers (no other stockout within seven "
    "months either side). Demand (requested units during the stockout) is compared with the series' own median "
    "of the 12 months before, minus the same for the other series of its product family and region in the same "
    f"months. Grey dots: the same measure on {int(wo['episodes']):,} random months without a stockout, the "
    "baseline for normal month-to-month movement. The next month runs high because backordered units are shipped "
    "then. "
    "The larger change is rounded to one significant figure in the label; hover gives the precise value."
)

# ---------------------------------------------------------------- 3 pre-buying
heading("prebuy")
fc_w = win[win["forecast"]]
min_pct = card.get("prebuy_min_pct", 0.0)
win_incr = " and ".join(f"{r.increase:g}% in {r.year}" for r in fc_w.itertuples())
ui.wwd(
    f"Before the {spike['increase']:g}% list-price increase of January {int(spike['year'])}, "
    f"{' and '.join(buyers)} customers ordered <b>{pb_dec.min():.1f}×</b> a normal December and about "
    f"<b>{pb_jan.mean():.1f}×</b> a normal January: the same parts, bought a month early. "
    f"{' and '.join(others)} did not show that December rise followed by a January fall. Smaller increases "
    f"({normal['increase'].min():g}–{normal['increase'].max():g}%) left no swing in any channel.",
    "A December spike from a price increase is a timing shift, not new demand. Read as growth, it inflates the "
    "next forecast; and the January dip that repays it looks like a lost customer.",
    f"For the next large increase, plan December orders about {round(pb_dec.min() - 1, 1):.0%} higher for "
    f"{' and '.join(buyers)}, with January lower by most of that. Move the supply plan with the orders; "
    "plan no change in total demand.",
    honest=f"Seen once: one large increase ({spike['increase']:g}%) in {len(hist_w)} winters.",
)
chs = sorted(pb["channel"].unique(), key=lambda c: (c not in buyers, c))
fig = make_subplots(
    rows=1,
    cols=2,
    shared_yaxes=True,
    horizontal_spacing=0.06,
    subplot_titles=["December, against a normal December", "January, against a normal January"],
)
for c, col in enumerate(["dec_vs_normal", "jan_vs_normal"], 1):
    hist_pb = pb[pb["year"] != spike["year"]]
    fig.add_trace(
        go.Scatter(
            x=hist_pb[col],
            y=hist_pb["channel"],
            mode="markers",
            marker=dict(size=9, color=T.HISTORY_LIGHT),
            customdata=np.c_[hist_pb["winter"], hist_pb["increase"]],
            hovertemplate="%{y}, winter %{customdata[0]} (+%{customdata[1]}%): %{x:.2f}×<extra></extra>",
            showlegend=False,
        ),
        1,
        c,
    )
    sp = pb[pb["year"] == spike["year"]]
    fig.add_trace(
        go.Scatter(
            x=sp[col],
            y=sp["channel"],
            mode="markers+text",
            marker=dict(size=12, color=T.INK),
            cliponaxis=False,
            text=[f"{v:.2f}×" for v in sp[col]],
            textposition="bottom center",
            textfont=dict(color=T.INK, size=11.5),
            hovertemplate="%{y}, winter " + spike["winter"] + ": %{x:.2f}×<extra></extra>",
            showlegend=False,
        ),
        1,
        c,
    )
    fig.add_vline(x=1, line=dict(color=T.AXIS, width=1), row=1, col=c)
fig.update_xaxes(
    range=[0.5, 1.65],
    dtick=0.25,
    tickformat=".2f",
    ticksuffix="×",
    showspikes=False,
    showgrid=True,
    gridcolor=T.GRID,
    griddash="dot",
)
fig.update_yaxes(
    categoryorder="array", categoryarray=chs[::-1], range=[-0.8, len(chs) - 0.1], ticksuffix="  ", showgrid=False
)
for a in fig.layout.annotations:
    a.update(x=a.x - 0.25, xanchor="left", font=dict(size=12.5, color=T.INK, family=T.FONT))
fig.update_layout(
    title=f"In winter {T.span(spike['winter'], T.INK)}, {' and '.join(buyers)} moved orders into December;"
    f"<br>{' and '.join(others)} did not; {T.span('other winters', T.HISTORY)} show no comparable shift",
    height=330,
    hovermode="closest",
    margin=dict(t=100),
)
ui.chart(fig)
ui.source(
    "Dark dots: the winter named in the headline; grey: comparison winters. "
    "Hover any dot for its channel, winter and measured ratio."
)
effect(
    f"Pre-buying is applied only to increases of at least {min_pct:g}% (any threshold between "
    f"{normal['increase'].max():g}% and {spike['increase']:g}% fits the history equally), so no swing is forecast "
    f"for {win_incr}."
    if min_pct > 0
    else "The model scales pre-buying with the size of every increase."
)
ui.method(
    "Each winter compares the same monthly buyers in October, November, December and January (so ordering cycles "
    "do not move units between months, and series that start or stop do not count as a swing): December and "
    "January against the October–November average. A normal December is the median of the channel's other "
    f"winters. All monthly buyers together: December {spike['dec']:.2f}× and January {spike['jan']:.2f}× the autumn "
    f"in {spike['winter']}, against {normal['dec'].median():.2f}× and {normal['jan'].median():.2f}× in a normal "
    "winter: the Aftermarket and Tier-1 Distributor swing, diluted by the channels that did not pre-buy. "
    "The current model uses this "
    "pooled effect, not separate channel effects."
)

# =============================================================== chapter 2: customers change suddenly
chapter(1)

# ---------------------------------------------------------------- 4 lost accounts
heading("losses")
w2, w3 = warn.loc[2], warn.loc[3]
ui.wwd(
    f"<b>{loss['accounts']}</b> accounts (one part, one region each) stopped ordering for good, all between "
    f"{pd.Period(loss['first_loss'], 'M'):%B %Y} and {pd.Period(loss['last_loss'], 'M'):%B %Y}. In their last year "
    f"they ordered {loss['level12']:.2f}× as much as the year before: no decline, no warning in volume. The warning "
    f"is a missed order: a monthly buyer that misses two months in a row never comes back in "
    f"<b>{x_of_n(int(w2['gone']), int(w2['runs']))}</b> cases, after three months in "
    f"<b>{x_of_n(int(w3['gone']), int(w3['runs']))}</b>.",
    "Watching volume trends finds lost accounts too late: there is no trend. Each lost account takes its full "
    "volume out of the plan at once.",
    "Call the customer after the second missed month. The forecast drops an account only after 9 months "
    "without an order (or its last 4 expected orders missed), so a planner can act months earlier.",
    honest=f"{loss['accounts']} losses, all in one year.",
)
c1, c2 = st.columns([1.3, 1], gap="large")
with c1:
    lp = S["loss_profile"]
    fig = go.Figure(
        go.Bar(
            x=lp["rel"],
            y=lp["index"],
            marker=dict(color=[T.HISTORY_LIGHT if r <= 0 else T.AMBER for r in lp["rel"]]),
            hovertemplate="%{x} months from the final order: %{y:.2f}× a month the year before<extra></extra>",
        )
    )
    fig.add_hline(y=1, line=dict(color=T.AXIS, width=1, dash="dot"))
    CH.callout(fig, 0, float(lp.loc[lp["rel"] == 0, "index"].iloc[0]), "final order, at full volume", ax=-30, ay=-40)
    fig.add_annotation(x=3.5, y=0.08, text="then nothing", showarrow=False, font=dict(size=11.5, color=T.AMBER))
    fig.update_layout(
        title="The lost accounts ordered at full volume until they stopped",
        height=320,
        hovermode="closest",
        bargap=0.2,
        xaxis=dict(title="months from the final order", dtick=6, showspikes=False),
        yaxis=dict(**ratio_axis, range=[0, 1.45]),
    )
    ui.chart(fig)
    ui.source("All lost accounts together; 1× = their average month a year earlier.")
with c2:
    ww = warn.loc[1:4]
    fig = go.Figure(
        go.Bar(
            x=[f"{m} month{'s' if m > 1 else ''}" for m in ww.index],
            y=ww["share"],
            marker=dict(color=[T.AMBER if m == 2 else T.HISTORY_LIGHT for m in ww.index]),
            text=[
                (f"{v:.0%}" if v >= 0.05 else f"{v:.1%}")
                + f"<br><span style='font-size:10.5px;color:{T.INK2}'>{g:,} of {n:,}</span>"
                for v, g, n in zip(ww["share"], ww["gone"], ww["runs"])
            ],
            textposition="outside",
            cliponaxis=False,
            textfont=dict(color=T.INK, size=12),
            hovertemplate="%{x} missed in a row: %{y:.0%} never ordered again<extra></extra>",
        )
    )
    fig.update_layout(
        title="Never ordered again, by months missed",
        height=320,
        hovermode="closest",
        bargap=0.35,
        xaxis=dict(showspikes=False, title="monthly buyer, months missed in a row"),
        yaxis=dict(visible=False, range=[0, 1.3]),
    )
    ui.chart(fig)
effect(f"The {loss['accounts']} lost accounts are forecast at zero.")
ui.method(
    "Lost accounts are the series the anomaly register marks as lost. Their last year and last three months are "
    "compared with the same months a year earlier, pooled over all of them "
    f"(last three months {loss['level3']:.2f}×). Warning: every run of zero months of a series that ordered every "
    "month is followed until the series orders again or the data ends; a run still open at the end counts as gone "
    "once it has lasted 9 months (the model's rule), and open runs shorter than that are left out because their "
    "outcome is not known yet. One missed month is common and harmless: only "
    f"{x_of_n(int(warn.loc[1, 'gone']), int(warn.loc[1, 'runs']))} single missed months were the end."
)

# ---------------------------------------------------------------- 5 customer events
heading("events")
sk_ = S.get("strike")
stp = S.get("step")
orion = ev_cal[(ev_cal["Event_Type"] == "Customer Event") & (ev_cal["Start_Month"] > w.last_actual)]
if len(orion):
    o_ = orion.iloc[0]
    orion_txt = f"{o_['Scope_Value'].split('|')[0].strip()} {period_text(o_['Start_Month'], o_['End_Month'])}"
else:
    orion_txt = "next planned"

if sk_ and stp:
    ui.wwd(
        f"During the {sk_['what'][0].lower() + sk_['what'][1:]} ({period_text(sk_['start'], sk_['end'])}), "
        f"the customer ordered <b>{min(sk_['during']):.2f}–{max(sk_['during']):.2f}×</b> its normal level, "
        f"{sk_['lost']:.1f} months of demand missing; the next {sk_['after']} months made up only "
        f"{max(sk_['made_up'], 0):.1f} of a month, within normal month-to-month variation. When "
        f"{stp['customer']} opened a second line in {stp['region']} ({pd.Period(stp['start'], 'M'):%b %Y}), its "
        f"orders rose <b>{stp['first'] - 1:+.0%}</b> in the first month and have averaged "
        f"<b>{stp['since']:.2f}×</b> the year before since.",
        "A shutdown at a customer is not deferred demand: what it does not build, it does not order later. "
        "Added capacity is not a ramp: it is a new level from the first month.",
        f"For the {orion_txt} retooling, plan the dip and no catch-up afterwards. After a permanent capacity "
        "change, re-baseline the customer at once instead of waiting for a trend.",
        honest="Each rests on one event.",
    )
    c1, c2 = st.columns(2, gap="large")
    for col, ev_, title, start, end, txt in [
        (
            c1,
            sk_,
            f"{sk_['customer'].split()[0]} ({sk_['region']}): the strike months were simply lost",
            sk_["start"],
            sk_["end"],
            f"{min(sk_['during']):.2f}× during the strike",
        ),
        (
            c2,
            stp,
            f"{stp['customer'].split()[0]} ({stp['region']}): a new line, a new level at once",
            stp["start"],
            stp["ratio"]["Date"].max(),
            f"{stp['first']:.2f}× in the first month",
        ),
    ]:
        r = ev_["ratio"]
        r = r[r["Date"] >= str(pd.Period(start, "M") - 15)]
        r = r[r["Date"] <= str(pd.Period(start, "M") + 14)]
        fig = go.Figure(
            go.Scatter(
                x=pd.to_datetime(r["Date"]),
                y=r["ratio"],
                mode="lines+markers",
                line=dict(color=T.INK2, width=1.8),
                marker=dict(size=4),
                hovertemplate="%{x|%b %Y}: %{y:.2f}× normal<extra></extra>",
            )
        )
        CH.tint_period(fig, start, end)
        fig.add_hline(y=1, line=dict(color=T.AXIS, width=1, dash="dot"))
        first = r[r["Date"] == start].iloc[0] if (r["Date"] == start).any() else r.iloc[0]
        lowest = r.loc[r["ratio"].idxmin()] if ev_ is sk_ else first
        CH.callout(
            fig,
            pd.Timestamp(lowest["Date"]),
            lowest["ratio"],
            txt,
            ax=40,
            ay=95 if ev_ is stp else 20,  # Helios: below the line, inside the shaded months
        )
        fig.update_layout(
            title=title,
            height=300,
            hovermode="closest",
            showlegend=False,
            xaxis=dict(type="date", showspikes=False),
            yaxis=dict(**ratio_axis, range=[0, 1.6]),
        )
        with col:
            ui.chart(fig)
    ui.source(
        "Each customer's demand against the other customers in its region, both against their own year before the "
        "event (1× = unchanged). Shaded: the event."
    )
    effect(
        "Customer events in the forecast window get a factor learned from past events and no catch-up; after a "
        "permanent break the level is re-estimated from the months since."
    )
    st.page_link("views/exceptions.py", label="Planner exceptions", icon=":material/flag:")

# ---------------------------------------------------------------- 6 successors
heading("successors")
fut = D.sku_master()
fut = fut[fut["Replaces_SKU"].notna() & (fut["Launch_Date"] > w.last_actual)].sort_values("Launch_Date")
ui.wwd(
    f"Of the {len(succ)} parts replaced so far, <b>{tech_change}</b> changed technology (an ICE part replaced by an "
    f"EV or universal one). Only <b>{succ['kept'].sum()} of {succ['old_series'].sum()}</b> of the old parts' "
    "region series continued with the same customer in the same region. A year after the launch, old and new "
    f"together sold <b>{succ['combined'].min():.2f}–{succ['combined'].max():.2f}×</b> the old part's volume. "
    f"The old part stops {succ['handover'].min()}–{succ['handover'].max()} months after the new one launches.",
    "A successor is sold to other customers in other regions, at a volume that cannot be read off its "
    "predecessor. Copying the old part's history to the new one puts the forecast in the wrong places.",
    f"Plan {', '.join(fut['SKU_ID'])} as launches (the usual launch level in each region and the launch ramp), "
    "not as copies of the parts they replace; expect the handover within a quarter.",
    honest=f"Based on {len(succ)} successions.",
)
d = succ.sort_values("combined")
fig = go.Figure(
    go.Scatter(
        x=d["combined"],
        y=[f"{r.old} → {r.new}" for r in d.itertuples()],
        mode="markers+text",
        marker=dict(size=11, color=T.INK2),
        text=[f"{v:.2f}×   {a} → {b}" for v, a, b in zip(d["combined"], d["old_tech"], d["new_tech"])],
        textposition="middle right",
        textfont=dict(size=11.5, color=T.INK2),
        customdata=np.c_[d["kept"], d["old_series"]],
        hovertemplate="%{y}: %{x:.2f}× the old part's volume<br>%{customdata[0]} of %{customdata[1]} region series "
        "kept the same customer<extra></extra>",
    )
)
fig.add_vline(x=1, line=dict(color=T.AXIS, width=1, dash="dot"))
fig.add_annotation(
    x=1,
    y=1,
    yref="paper",
    text="same as the old part",
    showarrow=False,
    yanchor="bottom",
    font=dict(size=11, color=T.INK2),
)
fig.update_layout(
    title="Old and new part together, a year after the launch, against the old part before it",
    height=80 + 34 * len(d),
    hovermode="closest",
    xaxis=dict(
        range=[0, max(3.2, d["combined"].max() * 1.35)],
        ticksuffix="×",
        showspikes=False,
        showgrid=True,
        gridcolor=T.GRID,
        griddash="dot",
    ),
    yaxis=dict(ticksuffix="  ", showgrid=False),
    margin=dict(t=56),
)
ui.chart(fig)
effect(
    "A launch without history starts from the usual launch level in its region and follows the learned launch "
    "ramp; the predecessor fades out before its end of life."
)
st.page_link("views/lifecycle.py", label="Launches & end-of-life", icon=":material/autorenew:")
ui.method(
    "Successions from Replaces_SKU in the SKU master, launched with at least a year of sales before the last actual "
    "month. Volume: both parts in the second year after the launch (months 12–23) against the old part in the 12 "
    "months before it. Same customer and region: (region, customer) pairs of the old part before the launch that "
    "the new part also sells to."
)

# =============================================================== chapter 3: the calendar and the market
chapter(2)

# ---------------------------------------------------------------- 7 calendar
regions = [r for r in T.REGIONS if r in set(cal["Region"])]
top = deep.set_index("Region")
br = bias_rm.pivot(index="Region", columns="month", values="bias").reindex(regions)
strong = bias_rm[bias_rm["bias"].abs() >= 0.06].sort_values("bias", key=abs, ascending=False)
heading("calendar")
ui.wwd(
    f"Europe drops to <b>{top.at['Europe', 'index']:.1f}×</b> a normal month every August and North America to "
    f"<b>{top.at['North America', 'index']:.1f}×</b> every July. Asia Pacific follows Lunar New Year (January or "
    f"February) and Middle East & Africa follows Ramadan, about {abs(drift):.0f} days earlier each year. Latin "
    f"America slows to {top.at['Latin America', 'index']:.1f}× every December, which the events calendar does not "
    "list. Smaller regional seasons are missing from it too; replaying past forecasts shows them as months that "
    "run high or low against the region's usual pattern: "
    + ", ".join(
        f"{r.bias:+.0%} in {r.Region} {pd.Timestamp(2000, int(r.month), 1):%B}" for r in strong.head(4).itertuples()
    )
    + ".",
    "A region's quiet month is not a drop in demand and its busy month is not growth. A calendar that lists only "
    "some seasons makes the others look like random swings.",
    "Expect each region's own dips in their months, including the seasons the events calendar leaves out: plan "
    "those months from the region's own history, not from the calendar alone.",
)
ui.chart(CH.calendar_heatmap(cal, regions))
ui.note(CH.calendar_legend())
fig = go.Figure(
    go.Heatmap(
        z=br.values,
        x=list(range(1, 13)),  # numbers: month letters repeat (J, M, A) and would merge columns
        y=br.index,
        zmin=-0.12,
        zmax=0.12,
        colorscale=[[0, T.AMBER], [0.5, T.SURFACE], [1, T.FORECAST]],
        xgap=2,
        ygap=2,
        text=[[f"{v:+.0%}" if abs(v) >= 0.05 else "" for v in row] for row in br.values],
        texttemplate="%{text}",
        textfont=dict(size=11, color=T.INK),
        showscale=False,
        customdata=[[month_name(m) for m in range(1, 13)]] * len(br),
        hovertemplate="%{y}, %{customdata}: forecast %{z:+.1%} against the region's average error<extra></extra>",
    )
)
fig.update_layout(
    title=f"Seasons beyond the events calendar: months that ran {T.span('high', T.FORECAST)} or "
    f"{T.span('low', T.AMBER)} in past forecasts",
    height=290,
    hovermode="closest",
    xaxis=dict(
        tickvals=list(range(1, 13)), ticktext=CH.MONTH_LETTERS, showspikes=False, side="top", showline=False, ticks=""
    ),
    yaxis=dict(autorange="reversed", ticksuffix="  ", showgrid=False),
    margin=dict(t=70),
)
ui.chart(fig)
moving_regions = (
    set(ev_cal.loc[ev_cal["Description"].str.startswith(tuple(moving)), "Scope_Value"]) if moving else set()
)
fixed = X.dips_in_forecast(cal)
fixed = fixed[~fixed["Region"].isin(moving_regions) & (fixed["history"] < 0.85)].dropna(subset=["forecast"])
in_window = {n: FD.holiday_in_window(ev_cal, n, w) for n in moving}
effect(
    "The fixed dips are repeated in the window (blue cells): "
    + ", ".join(
        f"{r.Region} {month_name(r.month)} {r.forecast:.2f}× (history {r.history:.2f}×)" for r in fixed.itertuples()
    )
    + ". The moving ones follow the calendar: "
    + "; ".join(f"{n} {', '.join(m)}" for n, m in in_window.items() if m)
    + "."
)
ui.method(
    "Calendar: each cell is the region's average demand per series in that month against a centred 13-month median "
    "of the same; the first six months after a region opens are left out. Error by month: backtest forecasts from "
    "every origin, bias = (forecast − actual) ÷ actual per region and calendar month, minus the region's overall "
    "bias, so a region that runs low all year does not show as a season. Figures shown from ±5%."
)

# ---------------------------------------------------------------- 8 EV
ec = card.get("ev_coef_per_EVI_point", {})
evp = E["powertrain"]
heading("ev")
ui.wwd(
    f"Demand for {T.span('EV parts', T.EV)} rose about <b>{ec.get('EV', 0):.1%}</b> for each point of the EV "
    f"adoption index and {T.span('ICE parts', T.ICE)} fell {abs(ec.get('ICE', 0)):.1%}, against parts that fit both. "
    "The index is given for the forecast window, and it levels off.",
    "EV growth is real but tied to adoption, so it slows when adoption slows. A straight trend line keeps "
    "climbing and over-forecasts the window.",
    (
        f"Expect EV parts {pt['EV']:+.0%} and ICE parts {pt['ICE']:+.0%} in monthly demand over the window against the "
        "last 12 months, not a continuing climb."
        if pt
        else "Expect EV growth to slow with the index."
    ),
)
c1, c2 = st.columns([1.6, 1], gap="large")
with c1:
    fig = go.Figure()
    for colname, name, color in [("EV", "EV parts", T.EV), ("ICE", "ICE parts", T.ICE)]:
        for part in (False, True):
            d = evp[evp["forecast"] == part]
            if part:  # start the forecast line at the last actual month
                d = pd.concat([evp[~evp["forecast"]].tail(1), d])
            fig.add_trace(
                go.Scatter(
                    x=pd.to_datetime(d["Date"]),
                    y=np.exp(d[colname]),
                    name=name,
                    showlegend=False,
                    mode="lines",
                    line=dict(color=color, width=2.2, dash="dash" if part else "solid"),
                    hovertemplate="%{x|%b %Y}: %{y:.2f}× universal parts"
                    + (" (forecast)" if part else "")
                    + f"<extra>{name}</extra>",
                )
            )
        dd = evp.dropna(subset=[colname])
        first, last_ = np.exp(dd[colname].iloc[0]), np.exp(dd[colname].iloc[-1])
        # annotations on a log axis take log10 coordinates
        CH.end_label(fig, pd.to_datetime(dd["Date"].iloc[-1]), np.log10(last_), f"{name} {last_:.2f}×", color)
        CH.end_label(
            fig,
            pd.to_datetime(dd["Date"].iloc[0]),
            np.log10(first),
            f"{first:.2f}×",
            color,
            xshift=0,
            yshift=11 if colname == "ICE" else -11,
        )  # start value just above the line's first point, inside the plot (not among the axis ticks)
    fcd = pd.to_datetime(evp.loc[evp["forecast"], "Date"])
    CH.add_projection_zone(fig, fcd, 2.2)
    CH.zone_to_back(fig)
    fig.update_layout(
        title=f"{T.span('EV parts', T.EV)} up, {T.span('ICE parts', T.ICE)} down",  # one line, like its neighbour
        height=330,
        hovermode="x unified",
        margin=dict(r=110, l=50),
        yaxis=dict(
            type="log",
            range=[np.log10(0.2), np.log10(2.2)],
            tickvals=[0.25, 0.5, 1, 2],
            ticktext=["0.25×", "0.5×", "1×", "2×"],
        ),
        xaxis=dict(
            type="date",
            range=[
                pd.Timestamp(evp["Date"].min()) - pd.DateOffset(months=1),
                pd.Timestamp(w.end) + pd.DateOffset(months=1),
            ],
        ),
    )
    ui.chart(fig)
    ui.source("Demand against parts that fit both (universal parts = 1×), each series against its own average.")
with c2:
    m = D.macro()
    m = m[m["Date"] >= evp["Date"].min()]
    dates = pd.to_datetime(m["Date"])
    fig = go.Figure(
        go.Scatter(
            x=dates,
            y=m["EV_Adoption_Index"],
            mode="lines",
            line=dict(color=T.INK2, width=2),
            name="EV adoption index",
            hovertemplate="%{x|%b %Y}: %{y:.1f}<extra></extra>",
        )
    )
    CH.add_projection_zone(fig, dates[dates >= pd.Timestamp(w.start)], 110, label="Given")
    CH.zone_to_back(fig)
    lastv = m.iloc[-1]
    CH.end_label(
        fig, pd.Timestamp(lastv["Date"]), lastv["EV_Adoption_Index"], f"{lastv['EV_Adoption_Index']:.0f}", T.INK2
    )
    fig.update_layout(
        title="The EV adoption index levels off",
        height=330,
        showlegend=False,
        yaxis=dict(range=[0, 110]),
        xaxis=dict(
            type="date", range=[dates.min() - pd.DateOffset(months=1), pd.Timestamp(w.end) + pd.DateOffset(months=1)]
        ),
        margin=dict(r=40),
    )
    ui.chart(fig)
effect(
    "EV and ICE demand follow the index instead of compounding. Per-SKU trend lines, which keep extrapolating, "
    "were tested and scored worse (WAPE 36–37%)."
)
ui.method(
    "Each series is compared with its own average (so launches of new SKUs do not count as growth), then EV and ICE "
    "parts against universal parts in the same month. The effect per index point is fitted on monthly demand "
    "inside the structural model. Dashed: the forecast."
)

# ---------------------------------------------------------------- 9 macro
ui_lead = f"0–{MAX_LEAD}"
heading("macro")
ui.wwd(
    f"For each product family and indicator, the strongest link between demand changes and earlier indicator "
    f"changes (lead {ui_lead} months) was measured in {periods[0].replace('-', '–')} and again in "
    f"{periods[1].replace('-', '–')}. <b>{flips} of {len(p)}</b> links reverse direction and only {same_lag} keep "
    f"their lead time. Month to month, no indicator explains more than {mom_r2:.0%} of demand changes.",
    "A leading indicator is only useful if it keeps leading. These do not, so a forecast built on them would "
    "follow last period's coincidence.",
    "Use indicators for what-if ranges (a PMI drop, an EV slowdown), not to move the base plan.",
)
if "pair" in E:
    fam, ind = E["pair"]
    pc = E["pair_changes"]
    ind_name = CH.INDICATOR_SHORT.get(ind, ind)
    fig = CH.pair_chart(
        pc,
        E["pair_corr"],
        fam,
        ind,
        E["pair_lead"],
        f"For example: {T.span(fam + ' demand', T.INK)} and {T.span(ind_name, T.INDICATOR)}, together and then apart",
    )
    ui.chart(fig)
    ui.source(
        "Both lines are 12-month changes scaled to the same spread (standard deviations), so they share one axis."
    )
effect(
    "Indicators stay out of the point forecast: even a perfect family-level index, known in advance, did not "
    "reduce backtest error. They drive the what-if scenarios instead, reported as a range."
)
c1, c2, _ = st.columns([1, 1, 1.4])
c1.page_link("views/drivers.py", label="Lead/lag map", icon=":material/query_stats:")
c2.page_link("views/what_if.py", label="What-if scenarios", icon=":material/tune:")

# =============================================================== chapter 4: what is left
chapter(3)

# ---------------------------------------------------------------- 10 noise
heading("noise")
ui.wwd(
    f"A typical month is <b>{ns['median_abs_pct']:.0%}</b> off its usual level, and that miss says nothing about "
    f"the next month (correlation {ns['corr']:+.2f} over {ns['n']:,} pairs). Even knowing in advance how much each "
    f"part would sell in each region over the forecast months would cut the error only from {lvl['wape']:.1%} to "
    f"{lvl['oracle']:.1%}.",
    f"About {lvl['wape']:.0%} error (WAPE) is close to the floor for this data: most of what remains is month-to-month "
    "noise that no forecast can know. Single months will miss; totals and ranges hold.",
    "Plan with the P10–P90 range, not the single number; review the parts on the exception list instead of chasing "
    "last month's number.",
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
            marker=dict(size=5, color=T.HISTORY, opacity=0.25),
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
        showgrid=False,
        showline=False,
    )
    fig.add_annotation(
        x=np.log(1.9),
        y=np.log(2.2),
        text=f"correlation {ns['corr']:+.2f}",
        showarrow=False,
        font=dict(size=12, color=T.INK),
        bgcolor=T.rgba(T.PAPER, 0.9),  # readable over the dots
    )
    fig.update_layout(
        title="A surprise does not carry into the next month",
        height=380,
        hovermode="closest",
        xaxis={**axis, "title": "this month against its usual level"},
        yaxis={**axis, "title": "next month", "scaleanchor": "x"},
        margin=dict(t=44),
    )
    ui.chart(fig)
with c2:
    effect(
        "Chasing last month's number would add error, so the forecast estimates the level and structure of every SKU "
        "in every region "
        "(cycle, calendar, lifecycle) and leaves the noise alone. As a yardstick, setting each monthly buyer's "
        f"month to the median of the six months either side, which takes hindsight, misses by {ns['bench_wape']:.1%} "
        f"(WAPE). On the same backtest months the forecast, made 1 to {metrics_h} months ahead, misses by "
        f"{ns['forecast_wape']:.1%}."
    )
    st.page_link("views/forecast_accuracy.py", label="Forecast & accuracy", icon=":material/target:")
ui.method(
    "WAPE (weighted absolute percentage error) = the sum of absolute errors ÷ the sum of actual demand, the "
    "competition's metric. For the size of the noise, a month's usual level is the median of the six months before "
    "and the six after it, without the month itself. For the correlation, this month is measured against the six "
    "months before it and the next month against the six after it (on logs): the two never share a month, so pure "
    "noise would show a correlation of zero. "
    f"Monthly buyers since {E['since']}, shutdown months left out; the chart shows a random sample of "
    f"{len(E['noise']):,} pairs. The yardstick and the forecast are scored on the same {ns['bench_n']:,} backtest "
    "rows: monthly buyers, months with demand, no shutdown. On every series and every month, zeros included, the "
    f"forecast scores {wape['ensemble']:.1%}. Level: each series' backtest forecast rescaled so its total over the "
    f"scored months equals the actual total; the series-total error has a spread of ±{lvl['level_sd']:.0%} (log sd)."
)
