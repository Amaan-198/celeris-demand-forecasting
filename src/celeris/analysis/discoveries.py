"""What the sales history hides: the evidence behind each discovery on the dashboard page
*What the data hides*, computed from pipeline outputs (the views only draw these tables).

Each measure is chosen so that it does not depend on the model it motivates:

* order lumps are compared with each series' plain average month, not with the de-lumped demand;
* shutdowns with a rolling median of the region's own demand;
* pre-buying with the autumn before each January, on series that order every month;
* the noise test with each series' own rolling median.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from ..data import panel as P
from .insights import LEVEL_IND

KEY = ["SKU_ID", "Region"]


def demand(panel: pd.DataFrame) -> pd.Series:
    """Unconstrained demand: requested units in a listed stockout month, units sold otherwise."""
    return panel["Requested_Units"].where(panel["stockout"], panel["y"])


# ---------------------------------------------------------------- 1 orders are not demand
def order_lumps(
    panel: pd.DataFrame,
    since: str,
    min_months: int = 36,
    min_level: float = 5.0,
    max_gap: int = 3,
    bin_width: float = 0.1,
    x_max: float = 5.0,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Size of each order against the series' average month, by months since its previous order.

    If an order is the demand accumulated since the last one, an order placed after a gap of
    ``g`` months is about ``g`` average months. The average month includes the months without
    an order, so it is the series' demand rate and does not depend on any model.

    Returns ``summary`` (gap, orders, share, median) and ``hist`` (gap, x, density): the
    distribution of the ratio per gap on bins of ``bin_width`` (ratios above ``x_max`` in the last bin).
    """
    p = panel[(panel["Date"] >= since)].assign(d=demand(panel)).dropna(subset=["d"])
    lvl = p.groupby(KEY)["d"].agg(["mean", "count"])
    lvl = lvl[(lvl["count"] >= min_months) & (lvl["mean"] >= min_level)]["mean"].rename("level")
    o = p[p["d"] > 0].join(lvl, on=KEY, how="inner").sort_values([*KEY, "t"])
    o["gap"] = o.groupby(KEY)["t"].diff()
    o = o[o["gap"].between(1, max_gap)]
    o["ratio"] = o["d"] / o["level"]
    o["gap"] = o["gap"].astype(int)
    summary = o.groupby("gap")["ratio"].agg(orders="size", median="median").reset_index()
    summary["share"] = summary["orders"] / summary["orders"].sum()
    edges = np.arange(0, x_max + bin_width / 2, bin_width)
    rows = []
    for g, d in o.groupby("gap"):
        n, _ = np.histogram(d["ratio"].clip(upper=x_max - 1e-9), bins=edges)
        rows.append(pd.DataFrame({"gap": g, "x": edges[:-1] + bin_width / 2, "density": n / n.sum() / bin_width}))
    return summary, pd.concat(rows, ignore_index=True)


ZERO_CAUSES = ["lost account", "off-cycle month", "plant shutdown", "no order (unexplained)"]


def zero_month_causes(panel: pd.DataFrame, latent: pd.DataFrame, register: pd.DataFrame) -> pd.DataFrame:
    """Every month with zero demand and why: after a lost account's last order, a month outside the
    customer's ordering cycle, a plant-shutdown month, or none of these. Missing rows are not zeros
    and are not counted."""
    z = panel.assign(d=demand(panel))
    z = z[z["d"] == 0].join(latent.set_index([*KEY, "t"])["shut"], on=[*KEY, "t"])
    lost = register[register["type"] == "lost_account"].groupby(KEY)["Date_From"].min().rename("last_order")
    z = z.join(lost, on=KEY)
    after_lost = (z["last_order"].notna() & (z["Date"] > z["last_order"])).to_numpy()
    shut = z["shut"].fillna(False).astype(bool).to_numpy()
    z["cause"] = np.select([after_lost, ~z["on"].to_numpy(dtype=bool), shut], ZERO_CAUSES[:3], ZERO_CAUSES[3])
    cols = [c for c in ("Customer_Name", "Sales_Channel", "Product_Family") if c in z.columns]
    return z[[*KEY, "Date", "cause", *cols]].reset_index(drop=True)


# ---------------------------------------------------------------- 2 shutdown calendar
def calendar_index(
    history: pd.DataFrame,
    forecast: pd.DataFrame | None = None,
    by: str = "Region",
    window: int = 13,
    min_periods: int = 7,
) -> pd.DataFrame:
    """Each month's demand against a normal month for the same group (a centred rolling median).

    ``history`` and ``forecast`` hold one row per series-month with columns Date, ``by`` and
    ``value``. The average per reporting series is used (not the total), so months with missing
    rows (e.g. a system migration) and series that start or end do not show up as dips.
    """
    parts = [history.assign(forecast=False)]
    if forecast is not None and len(forecast):
        parts.append(forecast.assign(forecast=True))
    d = pd.concat(parts, ignore_index=True)
    m = d.groupby([by, "Date"]).agg(value=("value", "mean"), forecast=("forecast", "all")).reset_index()
    m = m.sort_values([by, "Date"])
    m["normal"] = m.groupby(by)["value"].transform(
        lambda s: s.rolling(window, center=True, min_periods=min_periods).median()
    )
    m["index"] = m["value"] / m["normal"].where(m["normal"] > 0)
    per = pd.PeriodIndex(m["Date"], freq="M")
    m["year"], m["month"] = per.year, per.month
    return m.dropna(subset=["index"]).reset_index(drop=True)


def region_calendar(panel: pd.DataFrame, forecast: pd.DataFrame, events: pd.DataFrame, settle: int = 6) -> pd.DataFrame:
    """Calendar index per region, history and forecast, with the calendar event (if any) behind
    each region-month. The first ``settle`` months after a region opens (market entry) are left
    out: they show the ramp-up, not a calendar effect."""
    h = panel.assign(value=demand(panel)).dropna(subset=["value"])[["Date", "Region", "value"]]
    f = forecast.rename(columns={"P50": "value"})[["Date", "Region", "value"]]
    c = calendar_index(h, f)
    for e in events[(events["Event_Type"] == "Market Entry") & (events["Scope_Type"] == "Region")].itertuples():
        end = str(pd.Period(e.Start_Month, "M") + settle - 1)
        c = c[~((c["Region"] == e.Scope_Value) & (c["Date"] <= end))]
    notes = _region_events(events)
    c["event"] = [notes.get(k, "") for k in zip(c["Region"], c["Date"])]
    return c.reset_index(drop=True)


def _region_events(events: pd.DataFrame) -> dict:
    """(region, month) -> event description, for region-scoped holidays, disruptions and system events."""
    ev = events[
        (events["Scope_Type"] == "Region") & events["Event_Type"].isin(["Holiday", "Disruption", "System"])
    ].dropna(subset=["Start_Month"])
    out: dict = {}
    for e in ev.itertuples():
        end = e.End_Month if isinstance(e.End_Month, str) else e.Start_Month
        for m in pd.period_range(e.Start_Month, end, freq="M").astype(str):
            out[(e.Scope_Value, m)] = "; ".join(filter(None, [out.get((e.Scope_Value, m)), e.Description]))
    return out


def deepest_months(cal: pd.DataFrame, years: int = 4, by: str = "Region") -> pd.DataFrame:
    """Per group, the calendar month with the lowest median index over the last ``years`` years
    of history (a recurring dip, not a one-off)."""
    h = cal[~cal["forecast"]]
    h = h[h["year"] > h["year"].max() - years]
    med = h.groupby([by, "month"])["index"].median().reset_index()
    return med.loc[med.groupby(by)["index"].idxmin()].sort_values("index").reset_index(drop=True)


def dips_in_forecast(cal: pd.DataFrame, years: int = 4, by: str = "Region") -> pd.DataFrame:
    """Each group's deepest recurring month (``deepest_months``) with its typical value in history and
    its median value in the forecast window: does the forecast carry the dip?"""
    deep = deepest_months(cal, years, by)
    fc = cal[cal["forecast"]].groupby([by, "month"])["index"].median().rename("forecast")
    return deep.rename(columns={"index": "history"}).join(fc, on=[by, "month"])


# ---------------------------------------------------------------- 3 pre-buying
def winters(panel: pd.DataFrame, forecast: pd.DataFrame, increases: dict) -> pd.DataFrame:
    """December and January demand of monthly buyers against the October-November level before
    them, for every winter with a 1-January price increase (history and forecast).

    Each winter compares the same series in all four months: monthly buyers with a value in
    October, November, December and January (so ordering cycles do not move units between
    months, and series that start or stop, such as a region opening in January, do not count
    as a swing). The forecast is used for months after the last actual. ``dec_nov`` and ``jan_nov`` measure
    the same months against November alone: for the first forecast winter, whose October is the last
    actual month, they compare the forecast with itself."""
    h = panel.assign(v=demand(panel)).dropna(subset=["v"])[[*KEY, "Date", "v", "regime"]]
    f = forecast.rename(columns={"P50": "v"})[[*KEY, "Date", "v", "regime"]]
    d = pd.concat([h, f[f["Date"] > h["Date"].max()]], ignore_index=True)
    d = d[d["regime"] == "M"]
    wide = d.pivot_table(index=KEY, columns="Date", values="v", aggfunc="sum")
    first_fc = f["Date"].min() if len(f) else None
    rows = []
    for year, pct in sorted(increases.items()):
        jan = pd.Period(f"{year}-01", "M")
        oct_, nov, dec = (str(jan - k) for k in (3, 2, 1))
        cols = [oct_, nov, dec, str(jan)]
        if not all(c in wide.columns for c in cols):
            continue
        s = wide[cols].dropna().sum()
        autumn = (s[oct_] + s[nov]) / 2
        rows.append(
            dict(
                year=year,
                winter=f"{year - 1}/{str(year)[2:]}",
                increase=pct,
                dec=s[dec] / autumn,
                jan=s[str(jan)] / autumn,
                oct_nov=s[oct_] / s[nov],
                dec_nov=s[dec] / s[nov],
                jan_nov=s[str(jan)] / s[nov],
                series=int(wide[cols].dropna().shape[0]),
                forecast=first_fc is not None and dec >= first_fc,
            )
        )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- 5 EV shift
def powertrain_shift(latent: pd.DataFrame, panel: pd.DataFrame, forecast: pd.DataFrame, since: str) -> pd.DataFrame:
    """Monthly demand of EV and ICE parts relative to Universal parts (each series against its own
    average, so launches of new SKUs do not count as growth), history and forecast.

    Same measure as ``insights.ev_index``, extended into the window with the forecast's monthly
    demand (before it is re-collected into order months) for series that have history."""
    pt = panel.groupby("SKU_ID")["Powertrain_Application"].first()
    h = latent[latent["latent"] > 0].assign(Date=lambda d: P.index_to_month(d["t"].to_numpy()), v=lambda d: d["latent"])
    mean = np.log(h["v"]).groupby([h["SKU_ID"], h["Region"]]).mean().rename("mu")
    f = forecast[forecast["latent_demand"] > 0].assign(v=lambda d: d["latent_demand"])
    rows = []
    for part, d in [(False, h), (True, f)]:
        d = d[["SKU_ID", "Region", "Date", "v"]].join(mean, on=KEY, how="inner")
        d = d.assign(r=np.log(d["v"]) - d["mu"], pt=d["SKU_ID"].map(pt))
        idx = d.groupby(["Date", "pt"])["r"].mean().unstack()
        out = pd.DataFrame({"EV": idx["EV"] - idx["Universal"], "ICE": idx["ICE"] - idx["Universal"]})
        rows.append(out.assign(forecast=part))
    out = pd.concat(rows).reset_index()
    return out[out["Date"] >= since].sort_values("Date").reset_index(drop=True)


# ---------------------------------------------------------------- 6 macro links
def unstable_pair(stability: pd.DataFrame, indicators: list[str]) -> tuple[str, str] | None:
    """The family x indicator pair (among ``indicators``) whose link reverses most clearly between
    the two periods of ``leadlag_stability``: opposite signs, largest smaller |correlation|."""
    p = stability.pivot_table(index=["Product_Family", "indicator"], columns="period", values="corr")
    if p.shape[1] != 2:
        return None
    a, b = p.iloc[:, 0], p.iloc[:, 1]
    flip = (np.sign(a) != np.sign(b)) & p.index.get_level_values("indicator").isin(indicators)
    if not flip.any():
        return None
    strength = np.minimum(a.abs(), b.abs())[flip]
    return strength.idxmax()


def pair_changes(
    family_index: pd.DataFrame, macro: pd.DataFrame, family: str, indicator: str, lead: int
) -> pd.DataFrame:
    """12-month change of a family's demand and of an indicator ``lead`` months earlier, both
    scaled to mean 0 and standard deviation 1 so they share one axis (the measure behind the
    lead/lag correlations)."""
    y = family_index[family] - family_index[family].shift(12)
    m = macro.set_index("Date")[indicator]
    x = m - m.shift(12) if indicator in LEVEL_IND else np.log(m).diff(12)
    x = x.shift(lead).reindex(y.index)
    d = pd.DataFrame({"demand": y, "indicator": x}).dropna()
    d = (d - d.mean()) / d.std()
    return d.rename_axis("Date").reset_index()


def period_corr(d: pd.DataFrame, periods: dict[str, tuple[str, str]]) -> dict[str, float]:
    """Correlation of the two columns of ``pair_changes`` within each period."""
    out = {}
    for name, (a, b) in periods.items():
        x = d[d["Date"].between(a, b)]
        out[name] = float(np.corrcoef(x["demand"], x["indicator"])[0, 1]) if len(x) > 2 else float("nan")
    return out


# ---------------------------------------------------------------- 7 noise
def month_to_month(
    panel: pd.DataFrame,
    latent: pd.DataFrame,
    since: str,
    sample: int = 2500,
    seed: int = 0,
    window: int = 6,
    rows: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, dict]:
    """How far a monthly buyer's month is from its usual level, against the same for the next month.

    This month is measured against the median of the ``window`` months before it and the next month
    against the median of the ``window`` months after it (logs). The two measures share no data, so
    for pure noise their correlation is zero; a baseline that included the neighbouring month would
    push it below zero, and a shared baseline above.

    The size of the noise is measured against each month's usual level with hindsight: the median of
    the ``window`` months on each side, without the month itself. ``median_abs_pct`` is how far a typical
    month is from it, ``level_wape`` the error (WAPE) of using that hindsight median as the forecast. The
    median is itself estimated from twelve noisy months, so it is a benchmark, not a perfect forecast.

    ``rows`` (backtest rows: key, ``t``, ``truth``, ``pred``) adds a like-for-like comparison: on the backtest
    rows of the same months (monthly buyers, demand > 0, no shutdown, a hindsight level exists),
    ``bench_wape`` is the hindsight benchmark's WAPE and ``forecast_wape`` the forecast's, ``bench_n`` the rows.

    Shutdown months are left out (calendar effects, not surprises). Returns a random sample of pairs
    for plotting and the statistics: correlation of the pairs, their standard deviation (log), and the
    two hindsight measures."""
    shut = latent.set_index([*KEY, "t"])["shut"]
    p = panel[(panel["regime"] == "M") & (panel["Date"] >= since)].assign(d=demand(panel))
    p = p.join(shut, on=[*KEY, "t"])
    p = p[(p["d"] > 0) & ~p["shut"].fillna(False).astype(bool)]
    ly = np.log(p.set_index([*KEY, "t"])["d"].unstack("t").sort_index(axis=1))
    ly = ly.reindex(columns=range(int(ly.columns.min()), int(ly.columns.max()) + 1))  # months as columns

    def median_of(shifts, need: int) -> np.ndarray:
        a = np.stack([ly.shift(k, axis=1).to_numpy() for k in shifts])
        with warnings.catch_warnings():  # windows with too few months are masked below
            warnings.simplefilter("ignore", RuntimeWarning)
            m = np.nanmedian(a, axis=0)
        return np.where(np.isfinite(a).sum(axis=0) >= need, m, np.nan)

    before = median_of(range(1, window + 1), window - 2)  # months t-1 .. t-window
    after_next = median_of(range(-2, -window - 2, -1), window - 2)  # months t+2 .. t+window+1
    usual = median_of([*range(1, window + 1), *range(-1, -window - 1, -1)], 2 * window - 4)  # both sides
    ok = np.isfinite(usual) & np.isfinite(ly.to_numpy())
    y, level = np.exp(ly.to_numpy()[ok]), np.exp(usual[ok])
    this = pd.DataFrame(ly.to_numpy() - before, index=ly.index, columns=ly.columns)
    nxt = pd.DataFrame(ly.shift(-1, axis=1).to_numpy() - after_next, index=ly.index, columns=ly.columns)
    pairs = pd.concat([this.stack().rename("r"), nxt.stack().rename("next")], axis=1).dropna().reset_index()
    pairs["Date"] = P.index_to_month(pairs["t"].to_numpy())
    pairs = pairs[[*KEY, "Date", "r", "next"]]
    stats = dict(
        n=len(pairs),
        corr=float(np.corrcoef(pairs["r"], pairs["next"])[0, 1]),
        sd=float(pairs["r"].std()),
        median_abs_pct=float(np.median(np.abs(y / level - 1))),
        level_wape=float(np.abs(y - level).sum() / y.sum()),
    )
    if rows is not None:
        lvl = pd.DataFrame(np.exp(usual), index=ly.index, columns=ly.columns).stack().dropna().rename("level")
        m = rows.join(lvl, on=[*KEY, "t"], how="inner")
        m = m[m["truth"] > 0]
        stats.update(
            bench_n=len(m),
            bench_wape=float((m["truth"] - m["level"]).abs().sum() / m["truth"].sum()),
            forecast_wape=float((m["truth"] - m["pred"]).abs().sum() / m["truth"].sum()),
        )
    return pairs.sample(min(sample, len(pairs)), random_state=seed).reset_index(drop=True), stats
