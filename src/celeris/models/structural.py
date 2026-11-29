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

from ..data import panel as P
from ..features import customer_events as CE
from ..features.drivers import DriverConfig, DriverModel, macro_table
from ..features.holidays import HolidayModel, holiday_table
from .base import Forecaster

KEY = ["SKU_ID", "Region"]


@dataclass
class Params:
    window: int = 48  # months of history used for the level
    carry: float = 0.3  # share of a shutdown month's demand added to the next order
    dead_months: int = 9  # no orders at all in this many months => lost account
    lost_after: int = 4  # consecutive zero on-months (non-shutdown) => lost account
    shrink: float = 1.0  # global multiplier (median adjustment for WAPE)
    clip_mult: float = 3.0  # clip latent > clip_mult x series median (0 = off); one-offs
    half_life: float = 12.0  # exponential recency weighting of the level (months, 0 = off)
    holidays: bool = True  # regional holiday effects from the events calendar
    regional_season: bool = False  # region x month-of-year seasonal deviations
    customer_events: bool = True  # customer strikes/shutdowns (learned factor) + level breaks
    break_min_months: int = 6  # months after a permanent break needed to re-estimate the level
    fade_months: int = 6  # phase-out profile length before EOL (0 = off)
    fade_monotone: bool = False  # phase-out may only fall towards EOL (pooled where noise reverses it)
    cold_start: bool = True  # forecast series without history (new launches)
    cold_scale: float = 0.6  # calibration of the cold-start level prior (backtested)
    ramp_months: int = 12  # launch ramp-up profile length (months since launch, 0 = off)
    entry_ramp: bool = False  # a series also ramps up from its region's market entry (events calendar)
    # SKU path (option, off): an SKU's demand drifts on a path shared by all its regions that persists for months
    # (autocorrelation ~0.5 at 1 month, ~0.2 at 12, ~0 by 18-24), while a series' own deviation from it
    # is close to white noise. The recent SKU deviation from the series levels is pooled over regions
    # and fades towards the long-run level by ``sku_decay`` per month ahead.
    sku_half_life: float = 0.0  # recency weighting of the pooled SKU deviation (months, 0 = SKU path off)
    sku_decay: float = 1.0  # monthly persistence of the SKU deviation in the forecast (1 = no fading)
    sku_shrink: float = 0.0  # credibility: deviation x W / (W + sku_shrink), W = recency-weighted months pooled
    # Joint level x SKU path (option, off): latent[s,t] = A[s] x P[sku](t) x drivers(t), fitted together over the
    # window. A[s] is a fixed series offset (ratio estimator net of the path, weights ``half_life``), P a
    # smooth SKU path pooled over the SKU's regions (penalised first differences, ``path_lambda`` in
    # series-months). The forecast carries the path's end value, fading by ``sku_decay`` per month.
    path_lambda: float = 0.0  # smoothness of the joint SKU path (0 = joint fit off)
    path_iters: int = 6  # alternating updates of A and P


# --------------------------------------------------------------------------- launch ramp
def market_entries(events: pd.DataFrame) -> dict[str, int]:
    """Month index of each region's market entry ("Market Entry" events of scope Region)."""
    ev = events[(events["Event_Type"] == "Market Entry") & (events["Scope_Type"] == "Region")]
    return {str(r): int(P.month_index([m])[0]) for r, m in zip(ev["Scope_Value"], ev["Start_Month"])}


def series_start(sku_id: np.ndarray, region: np.ndarray, launch_t: pd.Series, entry_t: dict) -> np.ndarray:
    """First month a series could sell: the later of the SKU launch and the region's market entry
    (NaN when neither is known)."""
    a = pd.Series(sku_id).map(launch_t).to_numpy(float)
    b = pd.Series(region).map(entry_t).to_numpy(float) if entry_t else np.full(len(a), np.nan)
    return np.fmax(a, b)


def fit_ramp(
    L: pd.DataFrame,
    attrs: pd.DataFrame,
    dm: DriverModel,
    launch_t: pd.Series,
    t0: int,
    months: int,
    bucket: int = 3,
    entry_t: dict | None = None,
) -> np.ndarray:
    """Log demand of a young series relative to its mature level, by months since it started.

    A series starts at its SKU's launch, or at its region's market entry if that is later
    (``entry_t``; None = launches only). For series observed from the start through age 12..35
    months, the deviation of driver-adjusted log latent demand from the series' mature level
    (mean over age 12..35) is averaged (median) per ``bucket``-month age band. 2020 (COVID) is
    excluded. Returns an array of length ``months`` (0 for ages without enough data).
    """
    d = L[(L["latent"] > 0) & (L["t"] <= t0) & ~L["t"].between(12, 23)].copy()
    d["age"] = d["t"] - series_start(d["SKU_ID"].to_numpy(), d["Region"].to_numpy(), launch_t, entry_t or {})
    d = d.dropna(subset=["age"])
    d = d[d["age"] >= 0]
    eff = np.zeros(len(d))
    tt = d["t"].to_numpy()
    for (fam, pt), idx in (
        d.join(attrs, on="SKU_ID").groupby(["Product_Family", "Powertrain_Application"]).indices.items()
    ):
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
            out[int(b) * bucket : (int(b) + 1) * bucket] = min(v, 0.0)
    return out


def pool_adjacent(v: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Weighted least-squares fit of ``v`` that is non-decreasing in index order (pool adjacent violators)."""
    blocks: list[list[float]] = []  # [mean, weight, length]
    for x, wt in zip(v, w):
        blocks.append([float(x), float(wt), 1])
        while len(blocks) > 1 and blocks[-2][0] > blocks[-1][0]:
            m2, w2, n2 = blocks.pop()
            m1, w1, n1 = blocks.pop()
            blocks.append([(m1 * w1 + m2 * w2) / (w1 + w2), w1 + w2, n1 + n2])
    return np.concatenate([np.full(n, m) for m, _, n in blocks])


def fit_fade(
    L: pd.DataFrame,
    attrs: pd.DataFrame,
    dm: DriverModel,
    eol_t: pd.Series,
    t0: int,
    months: int,
    monotone: bool = False,
) -> np.ndarray:
    """Log demand in the last ``months`` months up to EOL (index 0 = EOL month) relative
    to the series' level 7..18 months before EOL, from SKUs already discontinued. With ``monotone``
    the profile may only fall towards EOL: months where noise reverses it are pooled (weighted by
    the number of observations)."""
    out = np.zeros(months)
    done = eol_t[eol_t <= t0]
    d = L[(L["latent"] > 0) & L["SKU_ID"].isin(done.index)].copy()
    if d.empty:
        return out
    d["m"] = d["SKU_ID"].map(done) - d["t"]
    eff = np.zeros(len(d))
    tt = d["t"].to_numpy()
    for (fam, pt), idx in (
        d.join(attrs, on="SKU_ID").groupby(["Product_Family", "Powertrain_Application"]).indices.items()
    ):
        eff[idx] = dm.log_effect(fam, pt, tt[idx])
    d["r"] = np.log(d["latent"].to_numpy()) - eff
    lvl = d[d["m"].between(7, 18)].groupby(KEY)["r"].mean().rename("lvl")
    y = d[d["m"].between(0, months - 1)].join(lvl, on=KEY).dropna(subset=["lvl"])
    dev = (y["r"] - y["lvl"]).groupby(y["m"]).median()
    for m, v in dev.items():
        out[int(m)] = min(v, 0.0)
    if monotone and len(dev):
        n = y.groupby("m").size().reindex(range(months), fill_value=0).to_numpy(float)
        out = np.minimum(pool_adjacent(out, np.maximum(n, 1.0)), 0.0)
    return out


def smooth_path(raw: np.ndarray, weight: np.ndarray, lam: float) -> np.ndarray:
    """Weighted penalised smoother: argmin_x sum w (raw - x)^2 + lam * sum (x[i] - x[i-1])^2.
    Months with weight 0 are filled by the penalty; the result has weighted mean 0."""
    n = len(raw)
    w = np.where(np.isfinite(raw), weight, 0.0)
    if w.sum() <= 0:
        return np.zeros(n)
    D = np.diff(np.eye(n), axis=0)
    x = np.linalg.solve(np.diag(w) + lam * D.T @ D + 1e-9 * np.eye(n), w * np.nan_to_num(raw))
    return x - (w * x).sum() / w.sum()


def joint_level_path(series: list, t0: int, window: int, lam: float, iters: int) -> tuple[dict, dict, dict]:
    """Fit latent[s,t] = A[s] x P[sku](t) x g[s,t] jointly over the window.

    ``series``: per series (key, months, latent, month weight, level weight, driver multiplier g).
    Alternates (1) A[s] = sum(wl * latent) / sum(wl * P * g) and (2) per SKU and month the pooled
    log ratio log(sum_s w * latent / sum_s w * A[s] * g), smoothed over months with weight = number
    of series observed that month (``smooth_path``). Returns (A per series key, end value of log P per
    SKU, log P path per SKU over the window)."""
    start = t0 - window + 1
    by_sku: dict = {}
    for j, (k, th, *_rest) in enumerate(series):
        by_sku.setdefault(k[0], []).append(j)
    m_idx = [np.asarray(s[1]) - start for s in series]
    logp = {sku: np.zeros(window) for sku in by_sku}
    A = np.ones(len(series))
    for _ in range(max(1, iters)):
        for j, (k, th, lat, w0, wl, g) in enumerate(series):
            pth = np.exp(logp[k[0]][m_idx[j]])
            den = (wl * pth * g).sum()
            A[j] = (wl * lat).sum() / den if den > 0 else 0.0
        for sku, js in by_sku.items():
            num, den, cnt = np.zeros(window), np.zeros(window), np.zeros(window)
            for j in js:
                _, _, lat, w0, _, g = series[j]
                np.add.at(num, m_idx[j], w0 * lat)
                np.add.at(den, m_idx[j], w0 * A[j] * g)
                np.add.at(cnt, m_idx[j], (w0 > 0).astype(float))
            with np.errstate(divide="ignore", invalid="ignore"):
                raw = np.where((num > 0) & (den > 0), np.log(num / den), np.nan)
            logp[sku] = smooth_path(raw, cnt, lam)
    levels = {series[j][0]: float(A[j]) for j in range(len(series))}
    return levels, {sku: float(v[-1]) for sku, v in logp.items()}, logp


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
        lost = len(cand) >= p.lost_after and (y[cand[-p.lost_after :]] == 0).all()
        # an account with no orders for longer than any cycle + shutdown is lost too (the shutdown
        # detection above would otherwise mark every month of a dead series as a "shutdown")
        last = ~np.isnan(y) & (t > t_end - p.dead_months)
        if last.sum() >= 6 and (y[last] == 0).all():
            lost = True
        rec.append((*k, sub["regime"].iloc[-1], tuple(shut), lost, int(t[0])))
    return pd.DataFrame(rec, columns=[*KEY, "regime", "shut", "lost", "t_first"]).set_index(KEY)


# --------------------------------------------------------------------------- de-lumping
def delump(hist: pd.DataFrame, cal: pd.DataFrame, carry: float, hol: HolidayModel | None = None) -> pd.DataFrame:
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
def render(
    t_future: np.ndarray,
    D: np.ndarray,
    regime: str,
    shut: tuple,
    carry: float,
    t_origin: int,
    D_origin: float,
    hfac=None,
) -> np.ndarray:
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
        if t_origin - t_prev >= 3:  # never carry in more than one cycle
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
class StructuralForecaster(Forecaster):
    """Calendar + de-lump + driver model + recency-weighted level + render.

    ``fit`` learns everything that does not depend on the rows requested (ordering calendars,
    holiday and driver effects, launch ramp, EOL fade, customer-event factor, cold-start prior);
    ``predict`` estimates each requested series' level and renders orders. Lifecycle rules use the
    SKU master from the context: launch ramp / cold start, phase-out before EOL, zero after EOL.
    """

    name = "structural"

    def __init__(self, params: Params | None = None, drivers: DriverConfig | None = None):
        self.p = params or Params()
        self.dcfg = drivers or DriverConfig()

    # ------------------------------------------------------------------ fit
    def fit(self, hist: pd.DataFrame, ctx) -> "StructuralForecaster":
        p = self.p
        self.t0 = t0 = int(hist["t"].max())
        self.calendar = cal = calendars(hist, p)
        self.holidays = hol = (
            HolidayModel(holiday_table(ctx.events), p.regional_season).fit(hist, t0) if p.holidays else None
        )
        self.latent = L = delump(hist, cal, p.carry, hol)
        attrs = hist.groupby("SKU_ID")[["Product_Family", "Powertrain_Application"]].first()
        self.drivers = dm = DriverModel(self.dcfg, macro_table(ctx.macro)).fit(L, attrs, t0)
        sku = ctx.sku
        self.attrs = attrs = pd.concat(
            [attrs, sku.loc[~sku.index.isin(attrs.index), ["Product_Family", "Powertrain_Application"]]]
        )
        launch = sku["Launch_Date"].dropna()
        launch_t = pd.Series(P.month_index(launch.to_numpy()), index=launch.index)
        # master data can be wrong (e.g. sales before Launch_Date): trust the first sale
        first_sale = hist[hist["y"] > 0].groupby("SKU_ID")["t"].min()
        self.launch_t = launch_t.combine(
            first_sale.reindex(launch_t.index), lambda a, b: a if pd.isna(b) else min(a, b)
        ).astype(int)
        eol = sku["EOL_Date"].dropna()
        self.eol_t = pd.Series(P.month_index(eol.to_numpy()), index=eol.index) if len(eol) else pd.Series(dtype=int)
        self.entry_t = market_entries(ctx.events) if p.entry_ramp else {}
        self.ramp = (
            fit_ramp(L, attrs, dm, self.launch_t, t0, p.ramp_months, entry_t=self.entry_t) if p.ramp_months else None
        )
        self.fade = fit_fade(L, attrs, dm, self.eol_t, t0, p.fade_months, p.fade_monotone) if p.fade_months else None
        # customer events: temporary (factor learned from past events) and permanent breaks
        cevs = CE.parse(ctx.events) if p.customer_events else []
        self.event_factor = CE.fit_temporary_factor(hist, cevs, t0) if cevs else None
        self.temp, self.breaks = {}, {}
        for e in cevs:
            if e.t_end is None:
                self.breaks[(e.customer, e.region)] = e.t_start
            elif self.event_factor is not None:
                self.temp.setdefault((e.customer, e.region), []).append((e.t_start, e.t_end))
        self.hist_customers = hist.dropna(subset=["Customer_Name"]).groupby(KEY)["Customer_Name"].last()
        self.cold_prior = self._cold_prior() if p.cold_start else None
        return self

    def _effect(self, sku_id, fam, pt, t, k=None, cust=None) -> np.ndarray:
        e = self.drivers.log_effect(fam, pt, t)
        if k is not None and self.temp and cust is not None and k in cust.index:
            for a_, b_ in self.temp.get((cust[k], k[1]), []):
                e = e + np.where((t >= a_) & (t <= b_), self.event_factor, 0.0)
        if self.ramp is not None:
            region = k[1] if k is not None else None
            start = max(self.launch_t.get(sku_id, -np.inf), self.entry_t.get(region, -np.inf))
            if np.isfinite(start):
                e = e + ramp_effect(self.ramp, t - int(start))
        if self.fade is not None and sku_id in self.eol_t.index:
            e = e + ramp_effect(self.fade, self.eol_t[sku_id] - t)
        return e

    def _cold_prior(self) -> pd.Series:
        """Regional median mature level of SKUs launched in the last 8 years (age 12-23 months),
        expressed as demand at the origin month so powertrains are comparable."""
        L, t0, lt = self.latent, self.t0, self.launch_t
        young = L[L["SKU_ID"].isin(lt.index)].copy()
        young["age"] = young["t"] - young["SKU_ID"].map(lt)
        young = young[young["age"].between(12, 23) & (young["latent"] > 0) & (young["SKU_ID"].map(lt) > t0 - 96)]
        lv = {}
        for k, sub in young.groupby(KEY):
            fam, pt = self.attrs.loc[k[0]]
            g = np.exp(self._effect(k[0], fam, pt, sub["t"].to_numpy(), k))
            lv[k] = np.log((sub["latent"] / g).mean()) + self.drivers.log_effect(fam, pt, np.array([t0]))[0]
        lv = pd.Series(lv, dtype=float)
        return lv.groupby(level=1).median() if len(lv) else pd.Series(dtype=float)

    # ------------------------------------------------------------------ predict
    def predict(self, keys: pd.DataFrame) -> np.ndarray:
        p, t0, cal, hol = self.p, self.t0, self.calendar, self.holidays
        cust = self.hist_customers
        if "Customer_Name" in keys:  # the test file names the customer of every series
            cust = keys.dropna(subset=["Customer_Name"]).groupby(KEY)["Customer_Name"].last().combine_first(cust)
        self.customers = cust
        L = self.latent
        lw_groups = L[L["t"] > t0 - p.window].groupby(KEY)
        tk = keys["t"].to_numpy()
        pred = np.zeros(len(keys))
        latent = np.zeros(len(keys))  # monthly demand before rendering (for explanation)
        known_future = np.zeros(len(keys), dtype=bool)
        # pass 1: per-series level
        fits = {}
        pooled = []  # per fitted series: (SKU, age of each month, actual, level-implied, month weight)
        series_data = []  # per fitted series: (key, months, latent, month weight, level weight, drivers)
        for k, idx in keys.groupby(KEY).indices.items():
            if k not in cal.index or cal.at[k, "lost"]:
                known_future[idx] = k in cal.index  # lost account: zero by rule
                continue
            try:
                sub = lw_groups.get_group(k)
            except KeyError:
                continue
            fam, pt = self.attrs.loc[k[0]]
            tb = self.breaks.get((cust.get(k), k[1]))
            if tb is not None and tb <= t0 and t0 - tb + 1 >= p.break_min_months:
                sub = sub[sub["t"] >= tb]
            th = sub["t"].to_numpy()
            g_hist = np.exp(self._effect(k[0], fam, pt, th, k, cust))
            lat = sub["latent"].to_numpy()
            if p.clip_mult > 0:
                med = np.median(lat[lat > 0]) if (lat > 0).any() else 0.0
                lat = np.minimum(lat, p.clip_mult * med)
            w0 = sub["w"].to_numpy()
            w = w0 * 0.5 ** ((t0 - th) / p.half_life) if p.half_life > 0 else w0
            fits[k] = (idx, fam, pt, (lat * w).sum() / (w * g_hist).sum())
            pooled.append((k[0], t0 - th, lat * w0, fits[k][3] * g_hist * w0, w0))
            series_data.append((k, th, lat, w0, w, g_hist))
        self.sku_path = {}
        if p.path_lambda > 0:
            levels, self.sku_dev, self.sku_path = joint_level_path(
                series_data, t0, p.window, p.path_lambda, p.path_iters
            )
            fits = {k: (f[0], f[1], f[2], levels[k]) for k, f in fits.items()}
        else:
            self.sku_dev = self._sku_deviation(pooled) if p.sku_half_life > 0 else {}
        # cold start: series without history get the regional prior x learned ramp
        prior = self.cold_prior
        if prior is not None:
            for k, idx in keys.groupby(KEY).indices.items():
                if k in fits or k in cal.index or k[0] not in self.launch_t.index or k[1] not in prior.index:
                    continue
                fam, pt = self.attrs.loc[k[0]]
                base = p.cold_scale * np.exp(prior[k[1]] - self.drivers.log_effect(fam, pt, np.array([t0]))[0])
                fits[k] = (idx, fam, pt, float(base))
                known_future[idx] = True
        # pass 2: project and render
        for k, (idx, fam, pt, base) in fits.items():
            tf = tk[idx]
            o = np.argsort(tf)
            # cold-start series have no level of their own to correct: no SKU path for them
            dev = self.sku_dev.get(k[0], 0.0) if k in cal.index else 0.0

            def lvl(t, dev=dev):
                path = dev * p.sku_decay ** np.maximum(t - t0, 0) if dev else 0.0
                return base * p.shrink * np.exp(self._effect(k[0], fam, pt, t, k, cust) + path)

            D = lvl(tf[o])
            eol = self.eol_t.get(k[0])
            if eol is not None:
                D = np.where(tf[o] > eol, 0.0, D)
                known_future[idx[eol - tf < p.fade_months]] = True  # phase-out window and after
            for a_, b_ in self.temp.get((cust.get(k), k[1]), []):
                known_future[idx[(tf >= a_) & (tf <= b_)]] = True
            latent[idx[o]] = D
            known = k in cal.index
            D_origin = lvl(np.array([t0]))[0] if known else 0.0
            pred[idx[o]] = render(
                tf[o],
                D,
                cal.at[k, "regime"] if known else "M",
                cal.at[k, "shut"] if known else (),
                p.carry,
                t0,
                D_origin,
                None if hol is None else (lambda t, r=k[1]: np.exp(hol.log_effect(r, t))),
            )
            if eol is not None:
                pred[idx[o[tf[o] > eol]]] = 0.0
        self.levels = pd.Series({k: f[3] for k, f in fits.items()}, name="level", dtype=float)
        self.latent_forecast = latent
        self._known_future = known_future
        return pred

    def _sku_deviation(self, pooled: list) -> dict:
        """Log deviation of each SKU's recent demand from what its series levels imply, pooled over
        the SKU's regions with recency weights (half-life ``sku_half_life``) and shrunk by credibility.

        ``pooled`` holds, per fitted series, (SKU, months before the origin, actual latent x month
        weight, level-implied latent x month weight, month weight). The ratio of sums weights each
        region by its volume, like the WAPE does."""
        p = self.p
        acc: dict = {}  # SKU -> [actual, implied, months]
        for sku_id, age, actual, implied, w0 in pooled:
            r = 0.5 ** (age / p.sku_half_life)
            a = acc.setdefault(sku_id, [0.0, 0.0, 0.0])
            a[0] += float((actual * r).sum())
            a[1] += float((implied * r).sum())
            a[2] += float((w0 * r).sum())
        out = {}
        for sku_id, (actual, implied, months) in acc.items():
            if actual <= 0 or implied <= 0:
                continue
            z = months / (months + p.sku_shrink) if p.sku_shrink > 0 else 1.0
            out[sku_id] = z * float(np.log(actual / implied))
        return out

    def knowledge_mask(self, keys: pd.DataFrame) -> np.ndarray:
        """Rows forecast with known-future information (customer events in the window, launches
        without history, phase-out / after end of life, lost accounts). Valid after ``predict``."""
        return self._known_future

    def info(self) -> dict:
        dm, hol = self.drivers, self.holidays
        prior = self.cold_prior if self.cold_prior is not None else pd.Series(dtype=float)
        return {
            "season_log": dict(zip(range(1, 13), map(float, dm.season))),
            "prebuy_log_per_pct": dict(zip(["Nov", "Dec", "Jan", "Feb"], map(float, dm.prebuy))),
            "prebuy_min_pct": float(dm.cfg.prebuy_min_pct),
            "ev_coef_per_EVI_point": dm.ev_coef,
            "holiday_log_effects": dict(zip(hol.names, map(float, hol.beta))) if hol else {},
            "launch_ramp_log": list(map(float, self.ramp)) if self.ramp is not None else [],
            "eol_fade_log": list(map(float, self.fade)) if self.fade is not None else [],
            "customer_event_factor_log": self.event_factor,
            "cold_start_prior_units": {r: float(np.exp(v)) for r, v in prior.items()},
        }
