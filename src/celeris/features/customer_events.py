"""Customer-level events from the events calendar.

* Temporary events (``Scope_Type == "Customer"`` with an end date: strikes, retooling
  shutdowns) scale the demand of every series of that customer x region during the event.
  The factor is learned from past events (before the origin) as a difference-in-differences:
  event-months / previous-6-months for the customer, relative to the same ratio for the
  other customers in the region.  Historical example: Nexon Motor Group Europe strike
  (2023-10..11) -> demand ~0.14x.
* Permanent events (no end date: e.g. a new assembly line) are level breaks: the series
  level is estimated from data after the break only.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..data import panel as P


@dataclass
class CustomerEvent:
    customer: str
    region: str
    t_start: int
    t_end: int | None          # None = permanent
    description: str


def parse(events: pd.DataFrame) -> list[CustomerEvent]:
    out = []
    ev = events[events["Scope_Type"] == "Customer"]
    for _, e in ev.iterrows():
        cust, reg = [x.strip() for x in str(e["Scope_Value"]).split("|")]
        t1 = None if pd.isna(e["End_Month"]) else int(P.month_index([e["End_Month"]])[0])
        out.append(CustomerEvent(cust, reg, int(P.month_index([e["Start_Month"]])[0]), t1,
                                 str(e["Description"])))
    return out


def fit_temporary_factor(hist: pd.DataFrame, evs: list[CustomerEvent], t0: int,
                         pre: int = 6) -> float | None:
    """Pooled log demand factor of past temporary customer events (None if none)."""
    y = hist["Requested_Units"].where(hist["stockout"], hist["y"])
    h = hist.assign(tr=y)
    h = h[h["regime"] == "M"]          # lumpy series would blur the event months
    logs = []
    for e in evs:
        if e.t_end is None or e.t_end > t0:
            continue
        reg = h[h["Region"] == e.region]
        is_c = reg["Customer_Name"] == e.customer
        ev_m = reg["t"].between(e.t_start, e.t_end)
        pre_m = reg["t"].between(e.t_start - pre, e.t_start - 1)
        def ratio(m):
            a, b = reg.loc[m & ev_m, "tr"].mean(), reg.loc[m & pre_m, "tr"].mean()
            return a / b if b and b > 0 else np.nan
        r = ratio(is_c) / ratio(~is_c)
        if np.isfinite(r) and r > 0:
            logs.append(np.log(r))
    return float(np.mean(logs)) if logs else None
