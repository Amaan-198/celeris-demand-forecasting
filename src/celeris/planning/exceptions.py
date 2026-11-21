"""Planner exception list: series whose forecast departs from recent history or rests on a
judgement a planner should confirm (lost account, launch, end of life, customer event, ...)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .window import Window

KEY = ["SKU_ID", "Region"]

# rule label -> plain-language reason (order = display order)
LOST = "Lost account, forecast set to zero"
NEW = "New launch without history"
EOL = "End of life in the window"
EVENT = "Customer event in the window"
CYCLE = "Ordering cycle changed in the last 6 months"
SWITCH = "Customer changed in the last 12 months"
ONE_OFF = "One-off order in the last 12 months"
UP = "Forecast at least 30% above recent demand"
DOWN = "Forecast at least 30% below recent demand"
RULES = [LOST, NEW, EOL, EVENT, CYCLE, SWITCH, ONE_OFF, UP, DOWN]
TAG = {  # short reason tags for tables
    LOST: "lost account",
    NEW: "launch",
    EOL: "end of life",
    EVENT: "customer event",
    CYCLE: "cycle change",
    SWITCH: "new customer",
    ONE_OFF: "one-off order",
    UP: "up ≥30%",
    DOWN: "down ≥30%",
}


def series_view(history: pd.DataFrame, forecast: pd.DataFrame, w: Window) -> pd.DataFrame:
    """One row per series: recent monthly demand, forecast monthly demand and forecast flags."""
    lo, hi = w.recent(12)
    recent = history[history["Date"].between(lo, hi)]
    run = recent.groupby(KEY)["Demand"].mean()  # over months on record (launches have fewer)
    x = forecast.groupby(KEY).agg(
        fc=("P50", "sum"),
        customer=("Customer_Name", "first"),
        channel=("Sales_Channel", "first"),
        family=("Product_Family", "first"),
        lost=("lost_account", "any"),
        new=("new_series", "any"),
        eol=("after_eol", "any"),
        event=("customer_event", "any"),
    )
    x["fc_month"] = x["fc"] / w.months
    x = x.join(run.rename("run_rate"))
    x["change"] = x["fc_month"] / x["run_rate"] - 1
    x["at_stake"] = (x["fc"] - x["run_rate"].fillna(0) * w.months).abs()
    return x


def flags(x: pd.DataFrame, register: pd.DataFrame, w: Window, move: float = 0.3) -> pd.DataFrame:
    """Boolean rule matrix (series x RULES)."""

    def recent_events(kind: str, months: int) -> pd.Index:
        r = register[(register["type"] == kind) & (register["Date_From"] >= w.shift(-months))]
        return r.set_index(KEY).index

    rules = {
        LOST: x["lost"],
        NEW: x["new"],
        EOL: x["eol"],
        EVENT: x["event"],
        CYCLE: x.index.isin(recent_events("ordering_cycle_change", 6)),
        SWITCH: x.index.isin(recent_events("customer_switch", 12)),
        ONE_OFF: x.index.isin(recent_events("one_off_order", 12)),
        UP: (x["change"] >= move) & ~x["new"],
        DOWN: (x["change"] <= -move) & ~x["lost"] & ~x["eol"],
    }
    return pd.DataFrame({k: np.asarray(v, bool) for k, v in rules.items()}, index=x.index)[RULES]


def exception_list(
    history: pd.DataFrame, forecast: pd.DataFrame, register: pd.DataFrame, w: Window, move: float = 0.3
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(all series with their flags, flagged series sorted by units at stake with reasons)."""
    x = series_view(history, forecast, w)
    f = flags(x, register, w, move)
    x["reasons"] = f.apply(lambda r: "; ".join(c for c in RULES if r[c]), axis=1)
    x["tags"] = f.apply(lambda r: ", ".join(TAG[c] for c in RULES if r[c]), axis=1)
    ex = x[f.any(axis=1)].sort_values("at_stake", ascending=False)
    return x.join(f), ex
