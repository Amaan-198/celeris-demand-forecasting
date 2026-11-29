"""Key findings for planners, computed from pipeline outputs for any selection of series.

Each finding is one headline figure plus one sentence and the dashboard page holding the
evidence. A finding that does not apply to the selection (no EV parts, no customer event,
no backtest history) is left out rather than shown as zero.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from ..data.panel import regime_name
from ..evaluation.backtest import wape
from ..planning.window import Window
from . import discoveries as X

KEY = ["SKU_ID", "Region"]


@dataclass(frozen=True)
class Finding:
    figure: str  # bold claim, e.g. '182k fewer units of error a year'
    text: str  # the clause that completes the sentence (starts lower-case or with punctuation)
    page: str  # dashboard page (url path) with the evidence


def units_text(x: float) -> str:
    """Units for a sentence: 182k, 5.6k, 940 (the same rounding on every page that quotes a finding)."""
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
        f"{units_text(saved)} fewer units of error a year",
        f"than repeating last year's orders (backtest WAPE {wape(bt['truth'], bt['pred']):.1%} against "
        f"{wape(bt['truth'], bt['pred_seasonal_naive']):.1%}).",
        "forecast_accuracy",
    )


def powertrain_change(history: pd.DataFrame, forecast: pd.DataFrame, w: Window) -> dict[str, float]:
    """Change in average monthly demand per powertrain: forecast window against the last 12 months."""
    lo, hi = w.recent(12)
    h = history[history["Date"].between(lo, hi)].groupby("Powertrain")["Demand"].sum() / 12
    f = forecast.groupby("Powertrain")["P50"].sum() / w.months
    return {k: float(f[k] / h[k] - 1) for k in f.index if k in h.index and h[k] > 0}


def ev_shift(history: pd.DataFrame, forecast: pd.DataFrame, w: Window) -> Finding | None:
    c = powertrain_change(history, forecast, w)
    if "EV" not in c:
        return None
    ice = f" (ICE {signed_pct(c['ICE'])})" if "ICE" in c else ""
    return Finding(
        f"{signed_pct(c['EV'])} EV parts{ice}",
        "in monthly demand against the last 12 months; growth slows as EV adoption levels off.",
        "discoveries",
    )


def ordering_cycles(history: pd.DataFrame) -> Finding | None:
    """Share of series whose current ordering cycle is not monthly."""
    if history.empty:
        return None
    cyc = history.sort_values("Date").groupby(KEY)["regime"].last().dropna()
    lumpy = cyc[cyc != "M"]
    if cyc.empty or lumpy.empty:
        return None
    kinds = lumpy.map(regime_name).value_counts()
    return Finding(
        f"{len(lumpy) / len(cyc):.0%} of SKU-region pairs order in lumps",
        f" ({', '.join(kinds.index[:3])}): each order carries the demand of every month since the last one, so "
        "the forecast is made on the demand behind the orders, not on the orders.",
        "discoveries",
    )


def signed_pct(x: float) -> str:
    """Signed whole percent with a true minus sign (−6%, +16%), as the charts print it."""
    return f"{x:+.0%}".replace("-", "−")


NUMBER_WORDS = ["no", "one", "two", "three", "four", "five", "six"]


def number_word(n: int) -> str:
    return NUMBER_WORDS[n] if 0 <= n < len(NUMBER_WORDS) else f"{n}"


def moving_holidays(events: pd.DataFrame) -> list[str]:
    """Regional holidays whose start month changes from year to year (e.g. Lunar New Year), by name."""
    hol = events[(events["Event_Type"] == "Holiday") & (events["Scope_Type"] == "Region")]
    months = hol.groupby("Description")["Start_Month"].agg(lambda s: s.str[5:].nunique())
    return [d.replace(" holiday period", "") for d in months.index[months > 1]]


def holiday_in_window(events: pd.DataFrame, name: str, w: Window) -> list[str]:
    """Months covered by a named regional holiday inside the forecast window, e.g. ['Feb 2027', 'Jan–Feb 2028']."""
    e = events[(events["Event_Type"] == "Holiday") & events["Description"].str.startswith(name)]
    e = e[(e["Start_Month"] >= w.start) & (e["Start_Month"] <= w.end)].sort_values("Start_Month")
    out = []
    for r in e.itertuples():
        a, b = (
            pd.Period(r.Start_Month, "M"),
            pd.Period(r.End_Month if isinstance(r.End_Month, str) else r.Start_Month, "M"),
        )
        out.append(a.strftime("%b %Y") if a == b else f"{a.strftime('%b')}–{b.strftime('%b %Y')}")
    return out


def holiday_drift_days(events: pd.DataFrame, name: str) -> float | None:
    """Average shift in days of a holiday's start date from one year to the next (negative = earlier)."""
    e = events[(events["Event_Type"] == "Holiday") & events["Description"].str.startswith(name)]
    d = pd.to_datetime(e["Start_Date"], errors="coerce", format="%Y-%m-%d").dropna().sort_values()
    if len(d) < 2:
        return None
    gaps = (d.diff().dt.days.dropna() - 365.25) / (d.dt.year.diff().dropna())
    return float(gaps.mean())


def calendar_dips(cal: pd.DataFrame, years: int = 4) -> pd.DataFrame:
    """Per region, the calendar month with the lowest typical demand (see discoveries.deepest_months)."""
    return X.deepest_months(cal, years)


def shutdowns(history: pd.DataFrame, events: pd.DataFrame, min_monthly: float = 200.0) -> Finding | None:
    """The deepest recurring calendar dip in the selection's regions, and how many move every year.
    Left out for a selection too small to show a calendar (under ``min_monthly`` units a month)."""
    h = history.rename(columns={"Demand": "value"})[["Date", "Region", "value"]].dropna()
    if h.empty or h.groupby("Date")["value"].sum().mean() < min_monthly:
        return None
    dips = calendar_dips(X.calendar_index(h))
    if dips.empty or dips["index"].iloc[0] > 0.85:
        return None
    top = dips.iloc[0]
    month = pd.Timestamp(2000, int(top["month"]), 1).strftime("%B")
    regions = set(h["Region"])
    moving = moving_holidays(events[events["Scope_Value"].isin(regions)])
    tail = (
        f"; {number_word(len(moving))} ({', '.join(moving)}) move{'s' if len(moving) == 1 else ''} every year"
        if moving
        else ""
    )
    return Finding(
        f"{top['Region']} at {top['index']:.1f}× a normal month every {month}",
        f": each region has its own shutdown months{tail}, and the forecast puts each one in its month.",
        "discoveries",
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
        f"{signed_pct(change)} {cust.split()[0]}, {when}",
        f": {what[0].lower() + what[1:]}, about {units_text(lost_units)} fewer units across {len(during)} SKU-region "
        "pairs.",
        "exceptions",
    )


def hidden_demand(stockouts: pd.DataFrame) -> Finding | None:
    if stockouts.empty or stockouts["Lost_Units"].sum() <= 0:
        return None
    asked = stockouts["Requested_Units"].sum() + stockouts["Carried_In_Units"].sum()
    lost = stockouts["Lost_Units"].sum()
    top = stockouts.groupby("Reason")["Lost_Units"].sum().idxmax()
    return Finding(
        f"{units_text(lost)} units",
        f"asked for but never shipped ({lost / asked:.0%} of requests in stockout months, mostly "
        f"{top.lower()}); the forecast learns from requests.",
        "stockouts",
    )


def review_list(n_series: int, n_total: int, at_stake: float) -> Finding | None:
    if n_series == 0:
        return None
    return Finding(
        f"{n_series} of {n_total:,} SKU-region pairs to review",
        f": they rest on a judgement or move sharply, about {units_text(at_stake)} units at stake.",
        "exceptions",
    )


def biggest_mover(
    history: pd.DataFrame, forecast: pd.DataFrame, dims: list[str], min_share: float = 0.05
) -> tuple[str, float] | None:
    """The category (across ``dims``) whose average monthly demand changes most between ``history``
    (e.g. the last 12 months) and the forecast, among categories with at least ``min_share`` of the
    forecast units."""
    n_h, n_f = history["Date"].nunique(), forecast["Date"].nunique()
    if not n_h or not n_f:
        return None
    best = None
    for d in dims:
        b = forecast.groupby(d)["P50"].sum() / n_f
        a = (history.groupby(d)["Demand"].sum() / n_h).reindex(b.index)
        ok = (a > 0) & (b / b.sum() >= min_share)
        if b.index[ok].size < 2:  # one category is the whole selection, not a mover
            continue
        chg = (b[ok] / a[ok] - 1).dropna()
        k = chg.abs().idxmax()
        if best is None or abs(chg[k]) > abs(best[1]):
            best = (f"{k} parts" if d == "Powertrain" else str(k), float(chg[k]))
    return best


def lost_accounts(forecast: pd.DataFrame, warning: pd.DataFrame | None = None) -> Finding | None:
    """Lost accounts in the selection (forecast set to zero) and, from ``customers.account_losses``, how
    often two missed months in a row were the end for a monthly buyer."""
    n = int(forecast.loc[forecast["lost_account"], KEY].drop_duplicates().shape[0]) if len(forecast) else 0
    if n == 0:
        return None
    tail = ""
    if warning is not None and 2 in set(warning["missed"]):
        r = warning.set_index("missed").loc[2]
        tail = (
            f"; the warning is a missed order: a monthly buyer that misses two months running never comes back "
            f"in {int(r['gone'])} of {int(r['runs'])} cases"
        )
    return Finding(
        f"{n} lost account{'s' if n > 1 else ''}",
        f"stopped at full volume, with no decline before{tail}.",
        "discoveries",
    )
