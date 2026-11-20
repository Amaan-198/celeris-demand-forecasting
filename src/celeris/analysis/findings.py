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
    figure: str  # headline figure, e.g. '182k units'
    text: str  # one sentence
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


def error_avoided(bt: pd.DataFrame, price: float) -> Finding | None:
    """Units of forecast error avoided per year versus the seasonal-naive benchmark."""
    if bt.empty:
        return None
    e = bt.assign(ours=(bt["truth"] - bt["pred"]).abs(), naive=(bt["truth"] - bt["pred_seasonal_naive"]).abs())
    m = e.groupby(["origin", "Date"])[["ours", "naive"]].sum().mean()
    saved = (m["naive"] - m["ours"]) * 12
    if saved <= 0:
        return None
    value = f", worth about ${saved * price / 1e6:,.0f}M at list price" if price > 0 else ""
    return Finding(
        f"{_k(saved)} units a year",
        f"Less forecast error than repeating last year's orders{value} (backtest WAPE "
        f"{wape(bt['truth'], bt['pred']):.1%} against {wape(bt['truth'], bt['pred_seasonal_naive']):.1%}).",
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
        f"{jn:+.0%} in January {jan.year}",
        f"Orders drop after the {pct:.1f}% price increase on 1 January, once customers have bought "
        f"ahead in December ({dec:+.0%}). Plan supply for the swing, not the average.",
        "what_if",
    )


def ev_shift(history: pd.DataFrame, forecast: pd.DataFrame, w: Window) -> Finding | None:
    lo, hi = w.recent(12)
    h = history[history["Date"].between(lo, hi)].groupby("Powertrain")["Demand"].sum() / 12
    f = forecast.groupby("Powertrain")["P50"].sum() / w.months
    if "EV" not in h.index or "EV" not in f.index or h["EV"] <= 0:
        return None
    ev = f["EV"] / h["EV"] - 1
    ice = f", ICE parts {f['ICE'] / h['ICE'] - 1:+.0%}" if "ICE" in h.index and h["ICE"] > 0 else ""
    return Finding(
        f"{ev:+.0%} EV parts",
        f"Monthly demand for EV-only parts against the last 12 months{ice}. Growth tracks the EV "
        "adoption index, which levels off in the forecast window, so it slows.",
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
    what = desc.iloc[0] if len(desc) else f"Customer event at {cust} ({region})"
    return Finding(
        f"{change:+.0%} {cust.split()[0]}, {when}",
        f"{what}: about {_k(lost_units)} fewer units across {len(during)} series, scaled by how past "
        "customer events played out.",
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
        f"Asked for but never shipped ({lost / asked:.0%} of requests in stockout months), mostly "
        f"during {top.lower()}. The forecast is trained on requests, not shipments.",
        "stockouts",
    )


def review_list(n_series: int, n_total: int, at_stake: float) -> Finding | None:
    if n_series == 0:
        return None
    return Finding(
        f"{n_series} series to review",
        f"Of {n_total:,}, these rest on a judgement or move sharply against recent demand (lost "
        f"accounts, launches, end of life, events): about {_k(at_stake)} units at stake.",
        "exceptions",
    )
