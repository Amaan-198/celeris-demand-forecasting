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
from . import customer_events as CE
from .holidays import HolidayModel, holiday_table

KEY = ["SKU_ID", "Region"]


@dataclass
class Params:
    window: int = 48            # months of history used for the level
    carry: float = 0.3          # share of a shutdown month's demand added to the next order
    dead_months: int = 9        # no orders at all in this many months => lost account
    lost_after: int = 4         # consecutive zero on-months (non-shutdown) => lost account
    shrink: float = 1.0         # global multiplier (median adjustment for WAPE)
    clip_mult: float = 3.0      # clip latent > clip_mult x series median (0 = off); one-offs
    half_life: float = 12.0     # exponential recency weighting of the level (months, 0 = off)
    holidays: bool = True       # regional holiday effects from the events calendar
    regional_season: bool = False  # region x month-of-year seasonal deviations
    customer_events: bool = True  # customer strikes/shutdowns (learned factor) + level breaks
    break_min_months: int = 6   # months after a permanent break needed to re-estimate the level
    fade_months: int = 6        # phase-out profile length before EOL (0 = off)
    cold_start: bool = True     # forecast series without history (new launches)
    cold_scale: float = 0.6     # calibration of the cold-start level prior (backtested)
    ramp_months: int = 12       # launch ramp-up profile length (months since launch, 0 = off)


# --------------------------------------------------------------------------- launch ramp
def fit_ramp(L: pd.DataFrame, attrs: pd.DataFrame, dm: DriverModel, launch_t: pd.Series,
             t0: int, months: int, bucket: int = 3) -> np.ndarray:
    """Log demand of a young SKU relative to its mature level, by months since launch.

    For series observed from launch through age 12..35 months, the deviation of
    driver-adjusted log latent demand from the series' mature level (mean over age
    12..35) is averaged (median) per ``bucket``-month age band. 2020 (COVID) is excluded.
    Returns an array of length ``months`` (0 for ages without enough data).
    """
    d = L[(L["latent"] > 0) & (L["t"] <= t0) & ~L["t"].between(12, 23)]
    d = d[d["SKU_ID"].isin(launch_t.index)].copy()
    d["age"] = d["t"] - d["SKU_ID"].map(launch_t)
    d = d[d["age"] >= 0]
    eff = np.zeros(len(d))
    tt = d["t"].to_numpy()
    for (fam, pt), idx in d.join(attrs, on="SKU_ID").groupby(
            ["Product_Family", "Powertrain_Application"]).indices.items():
        eff[idx] = dm.log_effect(fam, pt, tt[idx])
    d["r"] = np.log(d["latent"].to_numpy()) - eff
    mature = d[d["age"].between(12, 35)].groupby(KEY)["r"].agg(["mean", "size"])
    mature = mature[mature["size"] >= 12]["mean"].rename("lvl")
    y = d[d["age"] < months].join(mature, on=KEY).dropna(subset=["lvl"])
    out = np.zeros(months)
    if len(y) < 200:
        return out
    dev = (y["r"] - y["lvl"]).groupby(y["age"] // bucket).median()
    n = y.groupby(y["age"] // bucket).size()
    for b, v in dev.items():
        if n[b] >= 50:
            out[int(b) * bucket:(int(b) + 1) * bucket] = min(v, 0.0)
    return out


def fit_fade(L: pd.DataFrame, attrs: pd.DataFrame, dm: DriverModel, eol_t: pd.Series,
             t0: int, months: int) -> np.ndarray:
    """Log demand in the last ``months`` months up to EOL (index 0 = EOL month) relative
    to the series' level 7..18 months before EOL, from SKUs already discontinued."""
    out = np.zeros(months)
    done = eol_t[eol_t <= t0]
    d = L[(L["latent"] > 0) & L["SKU_ID"].isin(done.index)].copy()
    if d.empty:
        return out
    d["m"] = d["SKU_ID"].map(done) - d["t"]
    eff = np.zeros(len(d))
    tt = d["t"].to_numpy()
    for (fam, pt), idx in d.join(attrs, on="SKU_ID").groupby(
            ["Product_Family", "Powertrain_Application"]).indices.items():
        eff[idx] = dm.log_effect(fam, pt, tt[idx])
    d["r"] = np.log(d["latent"].to_numpy()) - eff
    lvl = d[d["m"].between(7, 18)].groupby(KEY)["r"].mean().rename("lvl")
    y = d[d["m"].between(0, months - 1)].join(lvl, on=KEY).dropna(subset=["lvl"])
    dev = (y["r"] - y["lvl"]).groupby(y["m"]).median()
    for m, v in dev.items():
        out[int(m)] = min(v, 0.0)
    return out


def ramp_effect(ramp: np.ndarray, age: np.ndarray) -> np.ndarray:
    age = np.asarray(age)
    ok = (age >= 0) & (age < len(ramp))
    return np.where(ok, ramp[np.clip(age, 0, len(ramp) - 1)], 0.0)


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
        # an account with no orders for longer than any cycle + shutdown is lost too (the shutdown
        # detection above would otherwise mark every month of a dead series as a "shutdown")
        last = ~np.isnan(y) & (t > t_end - p.dead_months)
        if last.sum() >= 6 and (y[last] == 0).all():
            lost = True
        rec.append((*k, sub["regime"].iloc[-1], tuple(shut), lost, int(t[0])))
    return pd.DataFrame(rec, columns=[*KEY, "regime", "shut", "lost", "t_first"]).set_index(KEY)


# --------------------------------------------------------------------------- de-lumping
def delump(hist: pd.DataFrame, cal: pd.DataFrame, carry: float,
           hol: HolidayModel | None = None) -> pd.DataFrame:
    """Spread every order over the months it covers -> latent monthly demand.

    A month is collected by the next order month (on-cycle, not a shutdown); shutdown
    months count ``carry`` effective months and holiday months count ``exp(holiday effect)``
    months, so ``latent`` is the holiday-free monthly demand rate. Groups whose order row
    is missing are dropped.
    """
    h = hist[[*KEY, "t", "y", "on", "Requested_Units", "stockout"]].sort_values([*KEY, "t"]).copy()
    h["truth"] = h["Requested_Units"].where(h["stockout"], h["y"])
    shut = h.join(cal["shut"], on=KEY)["shut"]
    h["shut"] = np.array([(tt % 12) in s for tt, s in zip(h["t"], shut)]) & h["on"].to_numpy()
    h["order"] = h["on"] & ~h["shut"]
    hf = np.ones(len(h))
    if hol is not None:
        for r, idx in h.groupby("Region").indices.items():
            hf[idx] = np.exp(hol.log_effect(r, h["t"].to_numpy()[idx]))
    h["w"] = np.where(h["shut"], carry, hf)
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
           t_origin: int, D_origin: float, hfac=None) -> np.ndarray:
    """Turn latent monthly demand into orders under the series' calendar.

    ``hfac(t)`` gives the holiday demand multiplier for months ``t`` (None = 1).
    """
    t_all = np.arange(t_origin + 1, int(t_future.max()) + 1)
    hf = np.ones(len(t_all)) if hfac is None else hfac(t_all)
    D_all = np.interp(t_all, t_future, D)
    on = P.on_mask(regime, t_all)
    sh = np.isin(t_all % 12, shut) & on
    out = np.zeros(len(t_all))
    # demand accrued since the last order at/before the origin (partial cycle)
    t_prev = t_origin
    while not P.on_mask(regime, np.array([t_prev]))[0] or (t_prev % 12 in shut):
        t_prev -= 1
        if t_origin - t_prev >= 3:          # never carry in more than one cycle
            break
    acc = D_origin * (t_origin - t_prev)
    for i in range(len(t_all)):
        acc += D_all[i] * (carry if sh[i] else hf[i])
        if on[i] and not sh[i]:
            out[i] = acc
            acc = 0.0
    pos = np.searchsorted(t_all, t_future)
    return out[pos]


# --------------------------------------------------------------------------- forecaster
def make_forecaster(p: Params = Params(), dcfg: DriverConfig | None = None,
                    macro: pd.DataFrame | None = None, events: pd.DataFrame | None = None,
                    sku: pd.DataFrame | None = None):
    """Structural forecaster: calendar + de-lump + driver model + ratio level + render.

    ``sku`` (SKU master, indexed by SKU_ID) enables the lifecycle rules: launch ramp for
    brand-new series (cold start), phase-out fade before EOL and zero demand after EOL.
    """
    dcfg = dcfg or DriverConfig()

    def fn(hist: pd.DataFrame, keys: pd.DataFrame) -> np.ndarray:
        t0 = int(hist["t"].max())
        cal = calendars(hist, p)
        hol = None
        if p.holidays and events is not None:
            hol = HolidayModel(holiday_table(events), p.regional_season).fit(hist, t0)
        fn.holidays = hol
        L = delump(hist, cal, p.carry, hol)
        attrs = hist.groupby("SKU_ID")[["Product_Family", "Powertrain_Application"]].first()
        dm = DriverModel(dcfg, macro_table(macro)).fit(L, attrs, t0)
        meta = sku if sku is not None else hist.groupby("SKU_ID")[["Launch_Date"]].first()
        if sku is not None:
            attrs = pd.concat([attrs, sku.loc[~sku.index.isin(attrs.index),
                                              ["Product_Family", "Powertrain_Application"]]])
        launch = meta["Launch_Date"].dropna()
        launch_t = pd.Series(P.month_index(launch.to_numpy()), index=launch.index)
        # master data can be wrong (e.g. sales before Launch_Date): trust first sale
        first_sale = hist[hist["y"] > 0].groupby("SKU_ID")["t"].min()
        launch_t = launch_t.combine(first_sale.reindex(launch_t.index),
                                    lambda a, b: a if pd.isna(b) else min(a, b)).astype(int)
        eol = meta["EOL_Date"].dropna() if "EOL_Date" in meta else pd.Series(dtype=str)
        eol_t = pd.Series(P.month_index(eol.to_numpy()), index=eol.index) if len(eol) else             pd.Series(dtype=int)
        ramp = fit_ramp(L, attrs, dm, launch_t, t0, p.ramp_months) if p.ramp_months else None
        fade = fit_fade(L, attrs, dm, eol_t, t0, p.fade_months) if p.fade_months else None
        fn.ramp, fn.fade = ramp, fade

        # customer events: temporary (factor learned from past events) and permanent breaks
        cevs = CE.parse(events) if (p.customer_events and events is not None) else []
        ev_factor = CE.fit_temporary_factor(hist, cevs, t0) if cevs else None
        fn.event_factor = ev_factor
        cust = hist.dropna(subset=["Customer_Name"]).groupby(KEY)["Customer_Name"].last()
        if "Customer_Name" in keys:
            cust = keys.dropna(subset=["Customer_Name"]).groupby(KEY)["Customer_Name"].last()                 .combine_first(cust)
        temp = {}
        breaks = {}
        for e in cevs:
            if e.t_end is None:
                breaks[(e.customer, e.region)] = e.t_start
            elif ev_factor is not None:
                temp.setdefault((e.customer, e.region), []).append((e.t_start, e.t_end))

        def effect(sku_id, fam, pt, t, k=None):
            e = dm.log_effect(fam, pt, t)
            if k is not None and temp and k in cust.index:
                for a_, b_ in temp.get((cust[k], k[1]), []):
                    e = e + np.where((t >= a_) & (t <= b_), ev_factor, 0.0)
            if ramp is not None and sku_id in launch_t.index:
                e = e + ramp_effect(ramp, t - launch_t[sku_id])
            if fade is not None and sku_id in eol_t.index:
                e = e + ramp_effect(fade, eol_t[sku_id] - t)
            return e

        Lw = L[L["t"] > t0 - p.window]
        pred = np.zeros(len(keys))
        lw_groups = Lw.groupby(KEY)
        # pass 1: per-series level
        fits = {}
        for k, idx in keys.groupby(KEY).indices.items():
            if k not in cal.index or cal.at[k, "lost"]:
                continue
            try:
                sub = lw_groups.get_group(k)
            except KeyError:
                continue
            fam, pt = attrs.loc[k[0]]
            tb = breaks.get((cust.get(k), k[1]))
            if tb is not None and tb <= t0 and t0 - tb + 1 >= p.break_min_months:
                sub = sub[sub["t"] >= tb]
            th = sub["t"].to_numpy()
            g_hist = np.exp(effect(k[0], fam, pt, th, k))
            lat = sub["latent"].to_numpy()
            if p.clip_mult > 0:
                med = np.median(lat[lat > 0]) if (lat > 0).any() else 0.0
                lat = np.minimum(lat, p.clip_mult * med)
            w = sub["w"].to_numpy()
            if p.half_life > 0:
                w = w * 0.5 ** ((t0 - th) / p.half_life)
            base = (lat * w).sum() / (w * g_hist).sum()
            fits[k] = (idx, fam, pt, base)
        # cold start: series with no history -> regional median mature level of young SKUs
        if p.cold_start:
            young = L[L["SKU_ID"].isin(launch_t.index)].copy()
            young["age"] = young["t"] - young["SKU_ID"].map(launch_t)
            young = young[young["age"].between(12, 23) & (young["latent"] > 0)
                          & (young["SKU_ID"].map(launch_t) > t0 - 96)]
            lv = {}
            for k, sub in young.groupby(KEY):
                fam, pt = attrs.loc[k[0]]
                g = np.exp(effect(k[0], fam, pt, sub["t"].to_numpy()))
                # level expressed as mature demand at the origin month (comparable across
                # powertrains, whose driver effects are not centred)
                lv[k] = np.log((sub["latent"] / g).mean()) + dm.log_effect(fam, pt, np.array([t0]))[0]
            lv = pd.Series(lv)
            prior = lv.groupby(level=1).median() if len(lv) else pd.Series(dtype=float)
            for k, idx in keys.groupby(KEY).indices.items():
                if k in fits or k in cal.index or k[0] not in launch_t.index                         or k[1] not in prior.index:
                    continue
                fam, pt = attrs.loc[k[0]]
                base = p.cold_scale * np.exp(prior[k[1]] - dm.log_effect(fam, pt, np.array([t0]))[0])
                fits[k] = (idx, fam, pt, float(base))
        fn.cold_prior = prior if p.cold_start else None
        fn.cold_lv = lv if p.cold_start else None
        # pass 2: project and render
        for k, (idx, fam, pt, base) in fits.items():
            tf = keys["t"].to_numpy()[idx]
            o = np.argsort(tf)

            def lvl(t):
                return base * p.shrink * np.exp(effect(k[0], fam, pt, t, k))
            D = lvl(tf[o])
            if k[0] in eol_t.index:
                D = np.where(tf[o] > eol_t[k[0]], 0.0, D)
            known = k in cal.index
            D_origin = lvl(np.array([t0]))[0] if known else 0.0
            pred[idx[o]] = render(tf[o], D, cal.at[k, "regime"] if known else "M",
                                  cal.at[k, "shut"] if known else (), p.carry, t0, D_origin,
                                  None if hol is None else (lambda t, r=k[1]: np.exp(hol.log_effect(r, t))))
            if k[0] in eol_t.index:
                pred[idx[o[tf[o] > eol_t[k[0]]]]] = 0.0
        fn.last_model = dm
        # diagnostics for reporting / dashboard
        fn.calendar = cal
        fn.levels = pd.Series({k: f[3] for k, f in fits.items()}, name="level")
        fn.customers = cust
        fn.event_windows = {"temporary": temp, "breaks": breaks}
        return pred
    return fn
