"""Structural "de-lump -> model latent demand -> re-render" forecaster.

  1. Order calendar per series: ordering regime (cycle + phase), customer shutdown
     months, lost accounts.
  2. De-lump orders into latent monthly demand (shutdown months carry ``carry``).
  3. Driver model (``drivers.py``): season, pre-buy, family macro drivers, EV adoption.
  4. Series level by a ratio estimator over a recent window, net of drivers.
  5. Render latent demand back into orders with the series' calendar.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import panel as P
from .drivers import DriverConfig, DriverModel, macro_table

KEY = ["SKU_ID", "Region"]


@dataclass
class Params:
    window: int = 48            # months of history used for the level
    carry: float = 0.3          # share of a shutdown month's demand added to the next order
    lost_after: int = 4         # consecutive zero on-months (non-shutdown) => lost account
    shrink: float = 1.0         # global multiplier (median adjustment for WAPE)
    clip_mult: float = 3.0      # clip latent > clip_mult x series median (0 = off); one-offs
    half_life: float = 12.0     # exponential recency weighting of the level (months, 0 = off)


# --------------------------------------------------------------------------- calendar
def calendars(hist: pd.DataFrame, p: Params) -> pd.DataFrame:
    """Order-calendar facts per series at the end of ``hist``."""
    t_end = int(hist["t"].max())
    rec = []
    for k, sub in hist.sort_values("t").groupby(KEY, sort=False):
        t = sub["t"].to_numpy()
        y = sub["y"].to_numpy()
        on = sub["on"].to_numpy()
        moy = t % 12
        recent = t > t_end - 24
        shut = []
        for m in range(12):
            sel = (moy == m) & on & ~np.isnan(y) & recent
            if sel.any() and (y[sel] == 0).all():
                shut.append(m)
        cand = np.where(on & ~np.isnan(y) & ~np.isin(moy, shut))[0]
        lost = len(cand) >= p.lost_after and (y[cand[-p.lost_after:]] == 0).all()
        rec.append((*k, sub["regime"].iloc[-1], tuple(shut), lost, int(t[0])))
    return pd.DataFrame(rec, columns=[*KEY, "regime", "shut", "lost", "t_first"]).set_index(KEY)


# --------------------------------------------------------------------------- de-lumping
def delump(hist: pd.DataFrame, cal: pd.DataFrame, carry: float) -> pd.DataFrame:
    """Spread every order over the months it covers -> latent monthly demand.

    A month is collected by the next order month (on-cycle, not a shutdown); shutdown
    months count ``carry`` effective months. Groups whose order row is missing are dropped.
    """
    h = hist[[*KEY, "t", "y", "on", "Requested_Units", "stockout"]].sort_values([*KEY, "t"]).copy()
    h["truth"] = h["Requested_Units"].where(h["stockout"], h["y"])
    shut = h.join(cal["shut"], on=KEY)["shut"]
    h["shut"] = np.array([(tt % 12) in s for tt, s in zip(h["t"], shut)]) & h["on"].to_numpy()
    h["order"] = h["on"] & ~h["shut"]
    h["w"] = np.where(h["shut"], carry, 1.0)
    # reverse cumulative count of order months -> group id (prev order, order]
    h["grp"] = h.iloc[::-1].groupby(KEY)["order"].cumsum().iloc[::-1]
    h = h[h["grp"] > 0]
    gk = [*KEY, "grp"]
    order_y = h["truth"].where(h["order"]).groupby([h[c] for c in gk]).transform("max")
    has_row = h["truth"].where(h["order"]).notna().groupby([h[c] for c in gk]).transform("max")
    sw = h.groupby(gk)["w"].transform("sum")
    h["latent"] = order_y / sw
    h["k"] = h.groupby(gk)["t"].transform("size")
    h["order_t"] = h["t"].where(h["order"]).groupby([h[c] for c in gk]).transform("max")
    return h[has_row.astype(bool)][[*KEY, "t", "latent", "w", "k", "order_t", "shut"]].reset_index(drop=True)


# --------------------------------------------------------------------------- rendering
def render(t_future: np.ndarray, D: np.ndarray, regime: str, shut: tuple, carry: float,
           t_origin: int, D_origin: float) -> np.ndarray:
    """Turn latent monthly demand into orders under the series' calendar."""
    t_all = np.arange(t_origin + 1, int(t_future.max()) + 1)
    D_all = np.interp(t_all, t_future, D)
    on = P.on_mask(regime, t_all)
    sh = np.isin(t_all % 12, shut) & on
    out = np.zeros(len(t_all))
    # demand accrued since the last order at/before the origin (partial cycle)
    t_prev = t_origin
    while not P.on_mask(regime, np.array([t_prev]))[0] or (t_prev % 12 in shut):
        t_prev -= 1
        if t_origin - t_prev > 12:
            break
    acc = D_origin * (t_origin - t_prev)
    for i in range(len(t_all)):
        acc += D_all[i] * (carry if sh[i] else 1.0)
        if on[i] and not sh[i]:
            out[i] = acc
            acc = 0.0
    pos = np.searchsorted(t_all, t_future)
    return out[pos]


# --------------------------------------------------------------------------- forecaster
def make_forecaster(p: Params = Params(), dcfg: DriverConfig | None = None,
                    macro: pd.DataFrame | None = None):
    """Structural forecaster: calendar + de-lump + driver model + ratio level + render."""
    dcfg = dcfg or DriverConfig()

    def fn(hist: pd.DataFrame, keys: pd.DataFrame) -> np.ndarray:
        t0 = int(hist["t"].max())
        cal = calendars(hist, p)
        L = delump(hist, cal, p.carry)
        attrs = hist.groupby("SKU_ID")[["Product_Family", "Powertrain_Application"]].first()
        dm = DriverModel(dcfg, macro_table(macro)).fit(L, attrs, t0)
        Lw = L[L["t"] > t0 - p.window]
        pred = np.zeros(len(keys))
        lw_groups = Lw.groupby(KEY)
        for k, idx in keys.groupby(KEY).indices.items():
            if k not in cal.index or cal.at[k, "lost"]:
                continue
            try:
                sub = lw_groups.get_group(k)
            except KeyError:
                continue
            fam, pt = attrs.loc[k[0]]
            g_hist = np.exp(dm.log_effect(fam, pt, sub["t"].to_numpy()))
            lat = sub["latent"].to_numpy()
            if p.clip_mult > 0:
                med = np.median(lat[lat > 0]) if (lat > 0).any() else 0.0
                lat = np.minimum(lat, p.clip_mult * med)
            w = sub["w"].to_numpy()
            if p.half_life > 0:
                w = w * 0.5 ** ((t0 - sub["t"].to_numpy()) / p.half_life)
            base = (lat * w).sum() / (w * g_hist).sum()
            tf = keys["t"].to_numpy()[idx]
            o = np.argsort(tf)
            D = base * np.exp(dm.log_effect(fam, pt, tf[o])) * p.shrink
            D_origin = base * np.exp(dm.log_effect(fam, pt, np.array([t0])))[0] * p.shrink
            pred[idx[o]] = render(tf[o], D, cal.at[k, "regime"], cal.at[k, "shut"], p.carry,
                                  t0, D_origin)
        fn.last_model = dm
        return pred
    return fn
