"""Key findings for planners, computed from pipeline outputs for any selection of series.

Each finding is one headline figure plus one sentence and the dashboard page holding the
evidence. A finding that does not apply to the selection (no EV parts, no customer event,
no backtest history) is left out rather than shown as zero.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..evaluation.backtest import wape
from ..features.drivers import PRICE_INCREASE
from ..planning.window import Window

KEY = ["SKU_ID", "Region"]


@dataclass(frozen=True)
class Finding:
    figure: str  # bold claim, e.g. '182k fewer units of error a year'
    text: str  # the clause that completes the sentence (starts lower-case or with punctuation)
    page: str  # dashboard page (url path) with the evidence


def _k(x: float) -> str:
    a = abs(x)
    return (
        f"{x / 1e6:.2f}M"
        if a >= 1e6
        else f"{x / 1e3:.0f}k"
        if a >= 1e4
        else f"{x / 1e3:.1f}k"
        if a >= 1e3
        else f"{x:,.0f}"
    )


def error_avoided(bt: pd.DataFrame) -> Finding | None:
    """Units of forecast error avoided per year versus the seasonal-naive benchmark. Reported in
    units only: forecast error is not lost revenue, so it is not priced."""
    if bt.empty:
        return None
    e = bt.assign(ours=(bt["truth"] - bt["pred"]).abs(), naive=(bt["truth"] - bt["pred_seasonal_naive"]).abs())
    m = e.groupby(["origin", "Date"])[["ours", "naive"]].sum().mean()
    saved = (m["naive"] - m["ours"]) * 12
    if saved <= 0:
        return None
    return Finding(
        f"{_k(saved)} fewer units of error a year",
        f"than repeating last year's orders (backtest WAPE {wape(bt['truth'], bt['pred']):.1%} against "
        f"{wape(bt['truth'], bt['pred_seasonal_naive']):.1%}).",
        "forecast_accuracy",
    )


def prebuy(prebuy_log_per_pct: dict, w: Window) -> Finding | None:
    """Order swing around the first January price increase in the window."""
    jan = next((m for m in pd.period_range(w.start, w.end, freq="M") if m.month == 1), None)
    if jan is None or jan.year not in PRICE_INCREASE:
        return None
    pct = PRICE_INCREASE[jan.year]
    dec, jn = (np.exp(prebuy_log_per_pct[m] * pct) - 1 for m in ("Dec", "Jan"))
    return Finding(
        f"{jn:+.0%} January {jan.year} orders",
        f" against no price increase: customers pre-buy {dec:+.0%} in December ahead of the {pct:.1f}% "
        "increase, so plan for the swing.",
        "what_if",
    )


def ev_shift(history: pd.DataFrame, forecast: pd.DataFrame, w: Window) -> Finding | None:
    lo, hi = w.recent(12)
    h = history[history["Date"].between(lo, hi)].groupby("Powertrain")["Demand"].sum() / 12
    f = forecast.groupby("Powertrain")["P50"].sum() / w.months
    if "EV" not in h.index or "EV" not in f.index or h["EV"] <= 0:
        return None
    ev = f["EV"] / h["EV"] - 1
    ice = f" (ICE {f['ICE'] / h['ICE'] - 1:+.0%})" if "ICE" in h.index and h["ICE"] > 0 else ""
    return Finding(
        f"{ev:+.0%} EV parts{ice}",
        "in monthly demand against the last 12 months; growth slows as EV adoption levels off.",
        "drivers",
    )


def customer_events(forecast: pd.DataFrame, events: pd.DataFrame) -> Finding | None:
    """Largest customer event in the window: forecast in event months vs the same series' other months."""
    ev = forecast[forecast["customer_event"]]
    if ev.empty:
        return None
    keys = ev.set_index(KEY).index.unique()
    s = forecast.set_index(KEY).loc[keys].reset_index()
    normal = s[~s["customer_event"]].groupby(KEY)["P50"].mean()
    during = s[s["customer_event"]].groupby(KEY)["P50"].mean()
    n = int(s.loc[s["customer_event"], "Date"].nunique())
    change = (during.sum() / normal.reindex(during.index).sum()) - 1
    lost_units = (normal.reindex(during.index) - during).sum() * n
    cust, region = ev["Customer_Name"].iloc[0], ev["Region"].iloc[0]
    months = sorted(ev["Date"].unique())
    when = pd.Period(months[0], "M").strftime("%b") + (
        f"–{pd.Period(months[-1], 'M').strftime('%b %Y')}"
        if len(months) > 1
        else pd.Period(months[0], "M").strftime(" %Y")
    )
    desc = events[events["Scope_Value"].astype(str).str.startswith(cust)]["Description"]
    what = desc.iloc[0] if len(desc) else f"customer event at {cust} ({region})"
    return Finding(
        f"{change:+.0%} {cust.split()[0]}, {when}",
        f": {what[0].lower() + what[1:]}, about {_k(lost_units)} fewer units across {len(during)} series.",
        "exceptions",
    )


def hidden_demand(stockouts: pd.DataFrame) -> Finding | None:
    if stockouts.empty or stockouts["Lost_Units"].sum() <= 0:
        return None
    asked = stockouts["Requested_Units"].sum() + stockouts["Carried_In_Units"].sum()
    lost = stockouts["Lost_Units"].sum()
    top = stockouts.groupby("Reason")["Lost_Units"].sum().idxmax()
    return Finding(
        f"{_k(lost)} units",
        f"asked for but never shipped ({lost / asked:.0%} of requests in stockout months, mostly "
        f"{top.lower()}); the forecast learns from requests.",
        "stockouts",
    )


def review_list(n_series: int, n_total: int, at_stake: float) -> Finding | None:
    if n_series == 0:
        return None
    return Finding(
        f"{n_series} of {n_total:,} series to review",
        f": they rest on a judgement or move sharply, about {_k(at_stake)} units at stake.",
        "exceptions",
    )
