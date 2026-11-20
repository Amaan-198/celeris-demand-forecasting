"""Regional holiday effects from the events calendar.

Holidays (events with ``Event_Type == "Holiday"``) reduce demand in their region:

    LNY     Lunar New Year, Asia Pacific (moving, ~10 days, Jan or Feb)
    RAM     Ramadan, Middle East & Africa (moving, ~30 days, drifts ~11 days/year)
    NA_SUM  North American summer retooling weeks (July)
    EU_SUM  European summer plant shutdowns (August)

The feature for a (region, month) is the share of the month's days inside the holiday,
plus the same share lagged one month (post-holiday catch-up). Effects are estimated on
log demand of monthly-ordering series with a two-way fixed-effects design::

    log y[s,t] = a[s] + tau[family, t] + sum_h beta_h * x_h(region(s), t) + e

Because each holiday affects only one region, ``tau`` is identified by the other regions.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..data import panel as P

KINDS = ["LNY", "RAM", "NA_SUM", "EU_SUM"]
LAGS = (0, 1)


def _kind(desc: str) -> str:
    d = desc.lower()
    if "lunar" in d:
        return "LNY"
    if "ramadan" in d:
        return "RAM"
    if "retool" in d:
        return "NA_SUM"
    return "EU_SUM"


def holiday_table(events: pd.DataFrame) -> pd.DataFrame:
    """Rows (Region, kind, t, frac): share of month ``t`` covered by the holiday."""
    ev = events[events["Event_Type"] == "Holiday"]
    rows = []
    for _, e in ev.iterrows():
        start, end = str(e["Start_Date"]), str(e["End_Date"])
        s = pd.Timestamp(start if len(start) > 7 else start + "-01")
        en = pd.Timestamp(end) if len(end) > 7 else pd.Timestamp(end + "-01") + pd.offsets.MonthEnd(0)
        for d in pd.date_range(s, en):
            rows.append((e["Scope_Value"], _kind(e["Description"]), d.strftime("%Y-%m")))
    h = pd.DataFrame(rows, columns=["Region", "kind", "Date"])
    h = h.groupby(["Region", "kind", "Date"]).size().rename("days").reset_index()
    h["frac"] = h["days"] / pd.PeriodIndex(h["Date"], freq="M").days_in_month
    h["t"] = P.month_index(h["Date"])
    return h[["Region", "kind", "t", "frac"]]


def features(table: pd.DataFrame, region: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Design matrix (n, len(KINDS) * len(LAGS)) for the given region/month pairs."""
    region = np.asarray(region)
    t = np.asarray(t, dtype=int)
    cols = []
    for k in KINDS:
        sub = table[table["kind"] == k]
        for lag in LAGS:
            m = {(r, tt + lag): f for r, tt, f in zip(sub["Region"], sub["t"], sub["frac"])}
            cols.append(np.array([m.get((r, tt), 0.0) for r, tt in zip(region, t)]))
    return np.column_stack(cols)


class HolidayModel:
    def __init__(self, table: pd.DataFrame, regional_season: bool = False):
        self.table = table
        self.regional_season = regional_season
        self.regions: list[str] = sorted(table["Region"].unique())
        self.beta = np.zeros(len(self.names))
        self.dense: dict = {}

    @property
    def names(self) -> list[str]:
        n = [f"{k}_lag{l}" for k in KINDS for l in LAGS]
        if self.regional_season:
            n += [f"{r}_m{m + 1}" for r in self.regions for m in range(12)]
        return n

    def design(self, region: np.ndarray, t: np.ndarray) -> np.ndarray:
        X = features(self.table, region, t)
        if self.regional_season:
            region, t = np.asarray(region), np.asarray(t, dtype=int)
            S = [((region == r) & (t % 12 == m)).astype(float)
                 for r in self.regions for m in range(12)]
            X = np.column_stack([X, *S])
        return X

    def fit(self, hist: pd.DataFrame, t0: int, start: int = 24, iters: int = 10) -> "HolidayModel":
        """Estimate effects from monthly-ordering series in (start, t0] (default: 2021+)."""
        d = hist[(hist["regime"] == "M") & (hist["t"] >= start) & (hist["t"] <= t0)]
        y = d["Requested_Units"].where(d["stockout"], d["y"])
        d = d[y > 0].assign(ly=np.log(y[y > 0]))
        X = pd.DataFrame(self.design(d["Region"].to_numpy(), d["t"].to_numpy()), index=d.index)
        keep = X.abs().sum(0) > 0
        s = d["SKU_ID"] + "|" + d["Region"]
        grp = [d["Product_Family"], d["t"]]
        Xc = (X - X.groupby(grp).transform("mean")).loc[:, keep].to_numpy()
        b = np.zeros(X.shape[1])
        for _ in range(iters):
            a = (d["ly"] - X.to_numpy() @ b).groupby(s).transform("mean")
            r = d["ly"] - a
            yc = r - r.groupby(grp).transform("mean")
            b[keep.to_numpy()] = np.linalg.lstsq(Xc, yc.to_numpy(), rcond=None)[0]
        self.beta = b
        self._dense()
        return self

    def _dense(self, horizon: int = 240) -> None:
        t = np.arange(horizon)
        self.dense = {r: self.design(np.full(horizon, r), t) @ self.beta for r in self.regions}

    def log_effect(self, region: str, t: np.ndarray) -> np.ndarray:
        t = np.asarray(t, dtype=int)
        if region not in self.dense:
            return np.zeros(len(t))
        return self.dense[region][t]
