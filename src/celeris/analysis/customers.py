"""Evidence for the v2 findings about customers, products, seasons and the stockout file.

Companion to ``discoveries.py`` (v1 findings): each function measures one finding from the pipeline
outputs, so the dashboard shows computed figures, never typed-in ones. Measures avoid the model they
inform: they use plain demand (requested units in a listed stockout month, units sold otherwise) and
compare a group with its peers in the same months, so that market-wide moves cancel out.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from ..data import panel as P
from .discoveries import demand, winters

KEY = ["SKU_ID", "Region"]


def _actuals(panel: pd.DataFrame) -> pd.DataFrame:
    """Panel rows with a known demand value, with the demand in column ``d``."""
    return panel.assign(d=demand(panel)).dropna(subset=["d"])


# ---------------------------------------------------------------- lost accounts
def account_losses(panel: pd.DataFrame, lost_keys: list[tuple[str, str]], gone_after: int = 9) -> dict:
    """How accounts are lost, and how early the warning shows.

    ``lost_keys`` are the series the model treats as lost (anomaly register). For them: demand in the
    last 12 and last 3 months before the final order against the same months a year earlier (pooled),
    and the months of the final orders.

    ``warning`` (one row per k): for monthly buyers (cycle ``M`` in the month before the gap), every run of
    zero months is followed until the series orders again or the data ends. Of the runs that reached k
    missed months, the share that never ordered again. A run still open at the end of the data counts
    as gone only once it has lasted ``gone_after`` months (the model's rule); shorter open runs are left
    out because their outcome is not known yet.
    """
    a = _actuals(panel).sort_values([*KEY, "t"])
    lost = set(map(tuple, lost_keys))
    rows, runs = [], []
    t_end = int(a["t"].max())
    for k, s in a.groupby(KEY, sort=False):
        t, d, rg = s["t"].to_numpy(), s["d"].to_numpy(), s["regime"].to_numpy()
        if k in lost and (d > 0).any():
            last = t[d > 0].max()
            win = lambda lo, hi: d[(t > last - lo) & (t <= last - hi)].sum()  # noqa: E731  months (last-lo, last-hi]
            rows.append(
                dict(
                    SKU_ID=k[0],
                    Region=k[1],
                    last=int(last),
                    y12=win(12, 0),
                    p12=win(24, 12),
                    y3=win(3, 0),
                    p3=win(15, 12),
                )
            )
        i, n = 1, len(d)
        while i < n:
            if d[i] == 0 and d[i - 1] > 0 and rg[i - 1] == "M" and t[i] == t[i - 1] + 1:
                j = i
                while j < n and d[j] == 0:
                    j += 1
                length = (t[j] if j < n else t_end + 1) - t[i]
                open_ = j >= n
                if not open_ or length >= gone_after:
                    runs.append(dict(length=int(length), gone=open_))
                i = j
            else:
                i += 1
    acc = pd.DataFrame(rows)
    r = pd.DataFrame(runs, columns=["length", "gone"])
    warning = pd.DataFrame(
        [
            dict(missed=m, runs=int((r["length"] >= m).sum()), gone=int(r.loc[r["length"] >= m, "gone"].sum()))
            for m in range(1, 7)
        ]
    )
    warning["share"] = warning["gone"] / warning["runs"].where(warning["runs"] > 0)
    last_months = P.index_to_month(acc["last"].to_numpy()) if len(acc) else []
    return dict(
        accounts=len(acc),
        level12=float(acc["y12"].sum() / acc["p12"].sum()) if len(acc) else np.nan,
        level3=float(acc["y3"].sum() / acc["p3"].sum()) if len(acc) else np.nan,
        first_loss=min(last_months) if len(acc) else None,
        last_loss=max(last_months) if len(acc) else None,
        warning=warning,
    )


def loss_profile(panel: pd.DataFrame, lost_keys: list[tuple[str, str]], months: int = 24) -> pd.DataFrame:
    """Pooled demand of the lost accounts by month relative to their final order (0 = final order
    month), as a share of their average month in the year before (months -23..-12)."""
    a = _actuals(panel)
    a = a[pd.MultiIndex.from_frame(a[KEY]).isin(pd.MultiIndex.from_tuples(list(map(tuple, lost_keys)), names=KEY))]
    last = a[a["d"] > 0].groupby(KEY)["t"].max().rename("last")
    a = a.join(last, on=KEY)
    a["rel"] = a["t"] - a["last"]
    a = a[a["rel"].between(-months + 1, 6)]
    g = a.groupby("rel")["d"].sum()
    base = g[g.index.isin(range(-months + 1, -11))].mean()
    return (g / base).rename("index").reset_index()


# ---------------------------------------------------------------- pre-buying by channel
def prebuy_by_channel(panel: pd.DataFrame, increases: dict) -> pd.DataFrame:
    """``discoveries.winters`` (December and January of monthly buyers against their autumn) per sales
    channel, history only. ``dec_vs_normal`` / ``jan_vs_normal`` compare each winter with the channel's
    median of the other winters (a normal winter for that channel)."""
    out = []
    for ch, p in panel.groupby("Sales_Channel"):
        w = winters(p, p.iloc[:0].assign(P50=[]), increases)
        if w.empty:
            continue
        for i in w.index:
            rest = w.drop(i)
            w.loc[i, "dec_vs_normal"] = w.at[i, "dec"] / rest["dec"].median()
            w.loc[i, "jan_vs_normal"] = w.at[i, "jan"] / rest["jan"].median()
        out.append(w.assign(channel=ch))
    return pd.concat(out, ignore_index=True)


# ---------------------------------------------------------------- customer events
def _peer_ratio(a: pd.DataFrame, mask: pd.Series, base: tuple[int, int]) -> pd.DataFrame:
    """Monthly demand of the rows in ``mask`` against the other rows of the same frame (peers), each
    against its own average over the base months ``base`` (t from, t to inclusive)."""
    g = a.assign(grp=np.where(mask, "x", "peers")).groupby(["t", "grp"])["d"].sum().unstack()
    g = g / g.loc[base[0] : base[1]].mean()
    out = (g["x"] / g["peers"]).rename("ratio").reset_index()
    out["Date"] = P.index_to_month(out["t"].to_numpy())
    return out


def customer_event_effect(
    panel: pd.DataFrame, customer: str, region: str, start: str, end: str, after: int = 6
) -> dict:
    """A customer's demand during and after an event, against the other customers in the region
    (each against its own year before the event). ``lost`` = months of demand missing during the event,
    ``made_up`` = months of demand above normal in the ``after`` months that follow."""
    a = _actuals(panel[panel["Region"] == region])
    t0, t1 = P.month_index(pd.Series([start, end])).tolist()
    r = _peer_ratio(a, a["Customer_Name"] == customer, (t0 - 12, t0 - 1))
    during = r[r["t"].between(t0, t1)]
    post = r[r["t"].between(t1 + 1, t1 + after)]
    return dict(
        ratio=r,
        during=during["ratio"].tolist(),
        lost=float((1 - during["ratio"]).sum()),
        made_up=float((post["ratio"] - 1).sum()),
        after=after,
    )


def capacity_step(panel: pd.DataFrame, customer: str, region: str, start: str) -> dict:
    """A permanent capacity change at a customer: its demand against the other customers in the
    region, each against its own year before the change. ``first`` = the first month, ``since`` = the
    average since, ``before`` = the average of the year before (1 by construction of the base)."""
    a = _actuals(panel[panel["Region"] == region])
    t0 = int(P.month_index(pd.Series([start]))[0])
    r = _peer_ratio(a, a["Customer_Name"] == customer, (t0 - 12, t0 - 1))
    since = r[r["t"] >= t0]
    return dict(
        ratio=r,
        first=float(since["ratio"].iloc[0]),
        since=float(since["ratio"].mean()),
        months=len(since),
        before=float(r[r["t"].between(t0 - 12, t0 - 1)]["ratio"].mean()),
    )


# ---------------------------------------------------------------- successors
def successions(panel: pd.DataFrame, sku_master: pd.DataFrame, last_actual: str) -> pd.DataFrame:
    """Every historical SKU succession (successor launched before ``last_actual`` with a year of sales):
    technology of both SKUs, how many of the predecessor's region series continue with the same customer
    in the same region, combined old + new demand one year after the launch against the predecessor's
    level in the year before it, and months from the launch to the predecessor's last order."""
    a = _actuals(panel)
    sk = sku_master.set_index("SKU_ID")
    rows = []
    for new, r in sk[sk["Replaces_SKU"].notna()].iterrows():
        old = r["Replaces_SKU"]
        if not isinstance(r["Launch_Date"], str) or r["Launch_Date"] > last_actual:
            continue
        tl = int(P.month_index(pd.Series([r["Launch_Date"]]))[0])
        if tl + 12 > int(P.month_index(pd.Series([last_actual]))[0]):
            continue
        o, n = a[a["SKU_ID"] == old], a[a["SKU_ID"] == new]
        before = o[o["t"].between(tl - 12, tl - 1)]["d"].sum()
        year_after = o[o["t"].between(tl + 12, tl + 23)]["d"].sum() + n[n["t"].between(tl + 12, tl + 23)]["d"].sum()
        pairs_o = set(zip(o.loc[o["t"] < tl, "Region"], o.loc[o["t"] < tl, "Customer_Name"]))
        pairs_n = set(zip(n["Region"], n["Customer_Name"]))
        last_old = o.loc[o["d"] > 0, "t"].max()
        rows.append(
            dict(
                old=old,
                new=new,
                launch=r["Launch_Date"],
                old_tech=sk.at[old, "Powertrain_Application"],
                new_tech=r["Powertrain_Application"],
                old_series=len({p[0] for p in pairs_o}),
                kept=len(pairs_o & pairs_n),
                combined=year_after / before if before > 0 else np.nan,
                handover=int(last_old - tl) if pd.notna(last_old) else None,
            )
        )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- regional seasons
def region_month_deviation(panel: pd.DataFrame, since_year: int = 2021, until: str | None = None) -> pd.DataFrame:
    """Each region's demand in each month against the other regions in the same month, both against
    their own centred 12-month average (log). One row per region x year x month."""
    a = _actuals(panel)
    if until:
        a = a[a["Date"] <= until]
    g = a.groupby(["Region", "t"])["d"].sum().unstack("Region").sort_index()
    rel = np.log(g / g.rolling(12, center=True, min_periods=12).mean())
    out = []
    for reg in g.columns:
        others = np.log(g.drop(columns=reg).sum(axis=1))
        o_rel = others - np.log(np.exp(others).rolling(12, center=True, min_periods=12).mean())
        out.append(pd.DataFrame({"Region": reg, "t": g.index, "dev": (rel[reg] - o_rel).to_numpy()}))
    d = pd.concat(out).dropna()
    per = pd.PeriodIndex(P.index_to_month(d["t"].to_numpy()), freq="M")
    d["year"], d["month"] = per.year, per.month
    return d[d["year"] >= since_year].reset_index(drop=True)


def region_month_bias(rows: pd.DataFrame, col: str = "pred") -> pd.DataFrame:
    """Backtest bias by region x calendar month, minus the region's overall bias (backtest rows with
    Region, Date, truth and a forecast column)."""
    r = rows.assign(month=rows["Date"].str[5:].astype(int))
    g = r.groupby(["Region", "month"])[["truth", col]].sum()
    tot = r.groupby("Region")[["truth", col]].sum()
    b = (g[col] - g["truth"]) / g["truth"]
    overall = (tot[col] - tot["truth"]) / tot["truth"]
    return (b - b.index.get_level_values("Region").map(overall).to_numpy()).rename("bias").reset_index()


# ---------------------------------------------------------------- stockout aftermath
def stockout_aftermath(
    panel: pd.DataFrame, quiet: int = 7, seed: int = 0, windows: tuple = ((1, 1), (2, 7))
) -> pd.DataFrame:
    """Does a stockout cost more than the units lost? Isolated stockout months of monthly buyers (no
    other stockout within ``quiet`` months either side) are compared with a placebo: the same series in
    a random quiet month. For each, demand (requested units during the stockout) against the series' own
    median of the 12 months before (log), minus the same for the other series of its SKU family and
    region in the same months. Returns the mean for the stockout month and each ``windows`` span after,
    for real episodes and placebos."""
    a = _actuals(panel)
    a = a[a["d"] > 0]
    a["ld"] = np.log(a["d"])
    wide = a.pivot_table(index=KEY, columns="t", values="ld")
    so = panel.pivot_table(index=KEY, columns="t", values="stockout", aggfunc="any").reindex(
        index=wide.index, columns=wide.columns
    )
    so = so.fillna(False).astype(bool)
    regime = panel.pivot_table(index=KEY, columns="t", values="regime", aggfunc="first").reindex(
        index=wide.index, columns=wide.columns
    )
    base = wide.T.rolling(12, min_periods=8).median().shift(1).T  # own median of the 12 months before
    dev = wide - base
    fam = panel.groupby(KEY)["Product_Family"].first().reindex(wide.index)
    grp = pd.Series(list(zip(fam, wide.index.get_level_values("Region"))), index=wide.index)
    any_so = so.T.rolling(2 * quiet + 1, center=True, min_periods=1).sum().T  # stockouts within +-quiet
    rng = np.random.default_rng(seed)
    cols = list(wide.columns)
    rows = []
    for kind in ("stockout", "placebo"):
        if kind == "stockout":
            cand = so & (any_so == 1) & (regime == "M")
        else:
            cand = ~so & (any_so == 0) & (regime == "M") & dev.notna()
        idx = np.argwhere(cand.to_numpy())
        if kind == "placebo" and len(idx) > 4000:
            idx = idx[rng.choice(len(idx), 4000, replace=False)]
        for i, j in idx:
            if j - 12 < 0 or j + max(w[1] for w in windows) >= len(cols):
                continue
            peers = (grp == grp.iloc[i]).to_numpy() & (np.arange(len(grp)) != i) & ~so.iloc[:, j].to_numpy()
            if peers.sum() < 3:
                continue
            row = dict(kind=kind)
            for name, (lo, hi) in [("during", (0, 0)), *[(f"{w[0]}-{w[1]}", w) for w in windows]]:
                with warnings.catch_warnings():  # a window without any value gives NaN, dropped by the mean
                    warnings.simplefilter("ignore", RuntimeWarning)
                    own = np.nanmean(dev.iloc[i, j + lo : j + hi + 1].to_numpy())
                    peer = np.nanmean(dev.iloc[peers, j + lo : j + hi + 1].to_numpy())
                row[name] = own - peer
            rows.append(row)
    d = pd.DataFrame(rows)
    out = d.groupby("kind").mean()
    out["episodes"] = d.groupby("kind").size()
    return out


# ---------------------------------------------------------------- data findings
def unrecoverable_rows(panel: pd.DataFrame) -> pd.DataFrame:
    """Rows whose units were missing in the extract and could not be recovered, by region, channel and
    month."""
    m = panel[panel["y"].isna() & panel["dq_flags"].fillna("").str.contains("units_missing")]
    return m.groupby(["Region", "Sales_Channel", "Date"]).size().rename("rows").reset_index()


def backorder_double_count(panel: pd.DataFrame, stockouts: pd.DataFrame) -> dict:
    """The stockout file's backorders: units back-ordered in a listed month are shipped the next month.
    When that month is listed too, they appear as carried-in units; when it is not, the next month's
    orders include them, so requested(t) + orders(t+1) counts them twice (at most the next month's
    orders). Also checks the file's own identity: requested + carried in = shipped + back-ordered + lost."""
    s = stockouts.copy()
    s["t"] = P.month_index(s["Date"])
    listed = set(zip(s["SKU_ID"], s["Region"], s["t"]))
    nxt = [(a, b, t + 1) in listed for a, b, t in zip(s["SKU_ID"], s["Region"], s["t"])]
    y = panel.set_index([*KEY, "t"])["y"]
    y_next = np.array([y.get((a, b, t + 1), np.nan) for a, b, t in zip(s["SKU_ID"], s["Region"], s["t"])])
    unl = ~np.array(nxt) & (s["Backordered_Units"].to_numpy() > 0)
    twice = np.minimum(s["Backordered_Units"].to_numpy()[unl], np.nan_to_num(y_next[unl])).sum()
    ident = (
        s["Requested_Units"] + s["Carried_In_Units"] == s["Shipped_Units"] + s["Backordered_Units"] + s["Lost_Units"]
    )
    return dict(
        identity_rows=int(ident.sum()),
        rows=len(s),
        unlisted_next=int(unl.sum()),
        twice=float(twice),
        share=float(twice / demand(panel).sum()),
    )


# ---------------------------------------------------------------- what is left
def level_vs_shape(rows: pd.DataFrame, col: str = "pred") -> dict:
    """How much of the backtest error is each series' level: WAPE as scored, and WAPE if each series'
    forecast were rescaled to its true total over the scored months (an oracle that fixes the level and
    keeps the monthly shape). Also the spread (sd) of the series-total log error."""
    g = rows.groupby(["origin", *KEY])
    tot = g[["truth", col]].transform("sum")
    scale = (tot["truth"] / tot[col]).where(tot[col] > 0, 1.0)
    w = float((rows["truth"] - rows[col]).abs().sum() / rows["truth"].sum())
    oracle = float((rows["truth"] - rows[col] * scale).abs().sum() / rows["truth"].sum())
    t = g[["truth", col]].sum()
    t = t[(t["truth"] > 0) & (t[col] > 0)]
    return dict(wape=w, oracle=oracle, level_sd=float(np.log(t[col] / t["truth"]).std()))
