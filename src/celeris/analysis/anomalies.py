"""Anomaly register: one row per detected anomaly, separating data errors from real events.

Columns
-------
anomaly_id, category (data_error | real_event | master_data | statistical), type,
file, Date_From, Date_To, SKU_ID, Region, Customer_Name, observed, expected,
rows_affected, reason, action

Sources
-------
* data errors   : row-level ``dq_flags`` from the cleaning stage (fixed there).
* real events   : listed stockouts, suspected unlisted stockouts, one-off orders, ordering-
                  cycle changes, customer switches, lost accounts, customer events / level
                  breaks, market entry, holiday shutdown months, pre-buying, COVID.
* master data   : sales before launch / after EOL, SKUs without transactions.
* statistical   : robust outliers (|log ratio to rolling median| > 3.5 MAD-sigma) on
                  monthly-ordering series that no other register entry explains.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..data import panel as P

KEY = ["SKU_ID", "Region"]

FLAG_INFO = {  # code -> (type, reason, action)
    "date_format": ("date_format", "Date not in YYYY-MM (7 formats seen)", "parsed to YYYY-MM"),
    "date_year_typo": ("date_typo", "Year 2062 typed for 2026 (Year/Load_Timestamp confirm)", "corrected to 2026"),
    "year_month_mismatch": (
        "year_month_mismatch",
        "Year/Month columns disagree with Date",
        "Date trusted (business rule 1)",
    ),
    "label_region": (
        "label_variant",
        "Region spelling variant (APAC, EU, N. America, ...)",
        "mapped to canonical region",
    ),
    "label_sales_channel": ("label_variant", "Sales channel variant", "mapped to canonical channel"),
    "label_sku_id": ("label_variant", "SKU_ID case / separator / padding variant", "normalised to FFF-NNN"),
    "label_customer_name": ("label_variant", "Customer name variant or typo", "fuzzy-mapped to one of 12 customers"),
    "region_inferred": ("missing_value", "Region missing", "inferred from SKU x customer history"),
    "missing_product_family": ("missing_value", "Product_Family missing", "filled from SKU master"),
    "missing_sku_description": ("missing_value", "SKU_Description missing", "filled from SKU master"),
    "master_conflict_business_unit": ("master_conflict", "Business_Unit contradicts SKU master", "SKU master trusted"),
    "units_comma": ("units_format", "Units with thousands separator", "parsed as number"),
    "units_negative": ("units_sign", "Negative units (sign error)", "absolute value used"),
    "units_recovered": (
        "units_missing",
        "Units missing/placeholder but revenue and price known",
        "recovered as revenue / price",
    ),
    "units_missing": ("units_missing", "Units missing and not recoverable", "treated as missing row (not zero)"),
    "units_scale_error": (
        "units_scale",
        "Units x10 (does not reconcile with revenue / price)",
        "rescaled using revenue / price",
    ),
    "revenue_scale_error": ("revenue_scale", "Revenue off by a power of ten", "recomputed as units x price"),
    "revenue_mismatch": (
        "revenue_mismatch",
        "Revenue does not reconcile with units x price",
        "recomputed as units x price",
    ),
    "price_error": (
        "price_error",
        "Price far from SKU-year list price (currency/unit error)",
        "replaced by SKU-year list price",
    ),
    "price_missing": ("price_error", "Zero price with positive units", "replaced by list price"),
}


def _rows(**kw) -> dict:
    base = dict(
        category=None,
        type=None,
        file="train.csv",
        Date_From=None,
        Date_To=None,
        SKU_ID=None,
        Region=None,
        Customer_Name=None,
        observed=np.nan,
        expected=np.nan,
        rows_affected=1,
        reason="",
        action="",
    )
    base.update(kw)
    return base


def data_errors(train: pd.DataFrame) -> pd.DataFrame:
    f = train[["Date", "SKU_ID", "Region", "Customer_Name", "Units_Sold", "dq_flags"]].copy()
    f["code"] = f["dq_flags"].str.strip(";").str.split(";")
    f = f.explode("code")
    f = f[f["code"].isin(FLAG_INFO)]
    info = pd.DataFrame(FLAG_INFO, index=["type", "reason", "action"]).T
    f = f.join(info, on="code")
    return pd.DataFrame(
        {
            "category": "data_error",
            "type": f["type"],
            "file": "train.csv",
            "Date_From": f["Date"],
            "Date_To": f["Date"],
            "SKU_ID": f["SKU_ID"],
            "Region": f["Region"],
            "Customer_Name": f["Customer_Name"],
            "observed": f["Units_Sold"],
            "expected": np.nan,
            "rows_affected": 1,
            "reason": f["reason"],
            "action": f["action"],
        }
    )


def _truth(panel: pd.DataFrame) -> pd.Series:
    return panel["Requested_Units"].where(panel["stockout"], panel["y"])


def real_events(
    panel: pd.DataFrame, cal: pd.DataFrame, latent: pd.DataFrame, events: pd.DataFrame, clip_mult: float = 3.0
) -> list[dict]:
    out: list[dict] = []
    cust = panel.dropna(subset=["Customer_Name"]).groupby(KEY)["Customer_Name"].last()

    # listed stockouts
    st = panel[panel["stockout"]]
    for r in st.itertuples():
        out.append(
            _rows(
                category="real_event",
                type="stockout_listed",
                file="inventory_stockouts.csv",
                Date_From=r.Date,
                Date_To=r.Date,
                SKU_ID=r.SKU_ID,
                Region=r.Region,
                Customer_Name=r.Customer_Name,
                observed=r.y,
                expected=r.Requested_Units,
                reason="Supply-constrained month: shipped < requested",
                action="Requested_Units used as unconstrained demand",
            )
        )

    # one-off orders: latent demand far above the series median (clipped in the level)
    lat = latent[latent["latent"] > 0].copy()
    lat["med"] = lat.groupby(KEY)["latent"].transform("median")
    big = lat[lat["latent"] > clip_mult * lat["med"]]
    big = big[big["t"] == big["order_t"]]  # report at the order month
    for r in big.itertuples():
        out.append(
            _rows(
                category="real_event",
                type="one_off_order",
                Date_From=P.index_to_month(r.t),
                Date_To=P.index_to_month(r.t),
                SKU_ID=r.SKU_ID,
                Region=r.Region,
                Customer_Name=cust.get((r.SKU_ID, r.Region)),
                observed=r.latent * r.k,
                expected=r.med * r.k,
                reason=f"Order {r.latent / r.med:.1f}x the series' usual monthly demand",
                action=f"kept in history; capped at {clip_mult:g}x median for the level",
            )
        )

    # ordering-cycle changes (Viterbi regime transitions)
    p = panel.sort_values([*KEY, "t"])
    chg = p[p.groupby(KEY)["regime"].shift() != p["regime"]]
    first = p.groupby(KEY)["t"].transform("min")
    chg = chg[chg["t"] != first.loc[chg.index]]
    prev = p.groupby(KEY)["regime"].shift().loc[chg.index]
    for r, pr in zip(chg.itertuples(), prev):
        out.append(
            _rows(
                category="real_event",
                type="ordering_cycle_change",
                Date_From=r.Date,
                Date_To=r.Date,
                SKU_ID=r.SKU_ID,
                Region=r.Region,
                Customer_Name=r.Customer_Name,
                reason=(
                    f"Ordering cycle changed: {P.regime_name(pr)} → {P.regime_name(r.regime)}"
                    if P.regime_name(pr) != P.regime_name(r.regime)
                    else f"Order months shifted within a {P.regime_name(pr)} cycle"
                ),
                action="de-lumping and forecast use the cycle in force at each date",
            )
        )

    # customer switches
    tr = panel.dropna(subset=["y"]).sort_values([*KEY, "t"])
    sw = tr[
        tr.groupby(KEY)["Customer_Name"].shift().notna()
        & (tr.groupby(KEY)["Customer_Name"].shift() != tr["Customer_Name"])
    ]
    prevc = tr.groupby(KEY)["Customer_Name"].shift().loc[sw.index]
    for r, pc in zip(sw.itertuples(), prevc):
        out.append(
            _rows(
                category="real_event",
                type="customer_switch",
                Date_From=r.Date,
                Date_To=r.Date,
                SKU_ID=r.SKU_ID,
                Region=r.Region,
                Customer_Name=r.Customer_Name,
                reason=f"Account moved from {pc} to {r.Customer_Name} (not a name typo: names are fuzzy-matched first)",
                action="series continues under the new customer",
            )
        )

    # lost accounts
    t_end = int(panel["t"].max())
    for k in cal.index[cal["lost"]]:
        s = tr[(tr["SKU_ID"] == k[0]) & (tr["Region"] == k[1]) & (tr["y"] > 0)]
        last = s["Date"].max() if len(s) else None
        out.append(
            _rows(
                category="real_event",
                type="lost_account",
                Date_From=last,
                Date_To=P.index_to_month(t_end),
                SKU_ID=k[0],
                Region=k[1],
                Customer_Name=cust.get(k),
                # the rule (structural.calendars): the last 4 expected order months empty, or no order at
                # all for 9 months; state the gap that was actually observed
                reason=(
                    f"No order since {last} ({t_end - int(P.month_index(pd.Series([last]))[0])} months)"
                    if last
                    else "No order in the history"
                ),
                action="forecast = 0",
            )
        )

    # holiday shutdown months per series (customer never orders in that calendar month)
    for k, sh in cal["shut"].items():
        for m in sh:
            out.append(
                _rows(
                    category="real_event",
                    type="holiday_shutdown",
                    Date_From=None,
                    Date_To=None,
                    SKU_ID=k[0],
                    Region=k[1],
                    Customer_Name=cust.get(k),
                    observed=0.0,
                    reason=f"Zero orders every {pd.Timestamp(2000, m + 1, 1):%B} in the last 2 years (plant shutdown)",
                    action="month forecast as 0; part of its demand carried to next order",
                )
            )

    # calendar-listed events with demand impact (aggregate level)
    ev = events[
        events["Event_Type"].isin(
            ["Disruption", "Supply Constraint", "Customer Event", "Market Entry", "System", "Logistics", "Price Change"]
        )
    ]
    act = {
        "Disruption": "excluded from driver fits (2020); level uses recent window",
        "Supply Constraint": "stockout months use Requested_Units; unlisted months flagged",
        "Customer Event": "temporary: learned demand factor; permanent: level re-estimated after the break",
        "Market Entry": "young MEA series handled by recency-weighted level",
        "System": "missing rows treated as missing, not zero",
        "Logistics": "kept (orders recorded by requested month)",
        "Price Change": "pre-buy (Nov-Dec) / dip (Jan-Feb) modelled for large increases only (2023: 9 %)",
    }
    for r in ev.itertuples():
        out.append(
            _rows(
                category="real_event",
                type=f"event_{r.Event_Type.lower().replace(' ', '_')}",
                file="events_calendar.csv",
                Date_From=r.Start_Month,
                Date_To=r.End_Month,
                SKU_ID=None,
                Region=r.Scope_Value if r.Scope_Type == "Region" else None,
                Customer_Name=r.Scope_Value.split("|")[0].strip() if r.Scope_Type == "Customer" else None,
                rows_affected=0,
                reason=f"{r.Event_ID}: {r.Description}",
                action=act.get(r.Event_Type, ""),
            )
        )
    return out


def suspected_stockouts(panel: pd.DataFrame, events: pd.DataFrame) -> list[dict]:
    """Unlisted months inside a supply-constraint window with a shortfall followed by a
    catch-up (backorder signature): y < 0.6 x rolling median and next month > 1.3 x."""
    out = []
    sc = events[events["Event_Type"] == "Supply Constraint"]
    p = panel[panel["regime"] == "M"].sort_values([*KEY, "t"]).copy()
    p["med"] = p.groupby(KEY)["y"].transform(lambda s: s.rolling(13, center=True, min_periods=6).median())
    p["nxt"] = p.groupby(KEY)["y"].shift(-1)
    for e in sc.itertuples():
        fam = e.Scope_Value
        m = (
            (p["Product_Family"] == fam)
            & p["Date"].between(e.Start_Month, e.End_Month)
            & ~p["stockout"]
            & (p["y"] < 0.6 * p["med"])
            & (p["nxt"] > 1.3 * p["med"])
        )
        for r in p[m].itertuples():
            out.append(
                _rows(
                    category="real_event",
                    type="stockout_suspected",
                    Date_From=r.Date,
                    Date_To=r.Date,
                    SKU_ID=r.SKU_ID,
                    Region=r.Region,
                    Customer_Name=r.Customer_Name,
                    observed=r.y,
                    expected=r.med,
                    reason=f"Shortfall, then a catch-up the next month, during {e.Event_ID}; not in the stockout file",
                    action="flagged; one-month shortfall/backorder nets out in the level",
                )
            )
    return out


def master_data(train: pd.DataFrame, sku: pd.DataFrame) -> list[dict]:
    out = []
    t = train.join(sku[["Launch_Date", "EOL_Date"]], on="SKU_ID")
    pre = t[(t["Date"] < t["Launch_Date"]) & (t["Units_Sold"] > 0)]
    for (s, lch), g in pre.groupby(["SKU_ID", "Launch_Date"]):
        out.append(
            _rows(
                category="master_data",
                type="sales_before_launch",
                file="sku_master.csv",
                Date_From=g["Date"].min(),
                Date_To=g["Date"].max(),
                SKU_ID=s,
                rows_affected=len(g),
                observed=float(g["Units_Sold"].sum()),
                reason=f"{len(g)} sales rows before master Launch_Date {lch}",
                action="transactions trusted: effective launch = first sale",
            )
        )
    post = t[t["EOL_Date"].notna() & (t["Date"] > t["EOL_Date"]) & (t["Units_Sold"] > 0)]
    for s, g in post.groupby("SKU_ID"):
        out.append(
            _rows(
                category="master_data",
                type="sales_after_eol",
                file="sku_master.csv",
                Date_From=g["Date"].min(),
                Date_To=g["Date"].max(),
                SKU_ID=s,
                rows_affected=len(g),
                reason="sales after EOL_Date",
                action="forecast zero after EOL (business rule 5)",
            )
        )
    for s in sorted(set(sku.index) - set(train["SKU_ID"])):
        out.append(
            _rows(
                category="master_data",
                type="sku_without_history",
                file="sku_master.csv",
                SKU_ID=s,
                rows_affected=0,
                reason=f"In master ({sku.at[s, 'Lifecycle_Status']}, launch "
                f"{sku.at[s, 'Launch_Date']}, replaces {sku.at[s, 'Replaces_SKU']}) "
                "but no transactions",
                action="cold-start forecast: regional prior x learned launch ramp",
            )
        )
    return out


def event_cells(events: pd.DataFrame) -> set:
    """(scope value, month) cells covered by a calendar event (incl. the month after a
    holiday for catch-up, and Nov-Feb around a price increase for pre-buy / dip)."""
    cells = set()
    for e in events.itertuples():
        t0 = int(P.month_index([e.Start_Month])[0])
        t1 = int(P.month_index([e.End_Month])[0]) if isinstance(e.End_Month, str) else t0
        scope = e.Scope_Value.split("|")[-1].strip() if e.Scope_Type == "Customer" else e.Scope_Value
        if e.Event_Type == "Holiday":
            t1 += 1
        if e.Event_Type == "Price Change" and e.Description.startswith("Annual"):
            t0, t1 = t0 - 2, t0 + 1
        for t in range(t0, t1 + 1):
            cells.add((scope, P.index_to_month(t)))
    return cells


def statistical_outliers(
    panel: pd.DataFrame, explained: pd.DataFrame, events: pd.DataFrame, z: float = 3.5
) -> list[dict]:
    event_cells_ = event_cells(events)
    p = panel[(panel["regime"] == "M")].sort_values([*KEY, "t"]).copy()
    p["tr"] = _truth(p)
    p = p[p["tr"] > 0]
    p["ly"] = np.log(p["tr"])
    p["med"] = p.groupby(KEY)["ly"].transform(lambda s: s.rolling(13, center=True, min_periods=6).median())
    p["dev"] = p["ly"] - p["med"]
    mad = p.groupby(KEY)["dev"].transform(lambda s: 1.4826 * s.abs().median())
    p["zs"] = p["dev"] / mad.replace(0, np.nan)
    o = p[p["zs"].abs() > z]
    seen = set(zip(explained["SKU_ID"], explained["Region"], explained["Date_From"]))
    out = []
    for r in o.itertuples():
        if (
            (r.SKU_ID, r.Region, r.Date) in seen
            or (r.Region, r.Date) in event_cells_
            or (r.Product_Family, r.Date) in event_cells_
            or ("All", r.Date) in event_cells_
        ):
            continue
        out.append(
            _rows(
                category="statistical",
                type="outlier_high" if r.zs > 0 else "outlier_low",
                Date_From=r.Date,
                Date_To=r.Date,
                SKU_ID=r.SKU_ID,
                Region=r.Region,
                Customer_Name=r.Customer_Name,
                observed=r.tr,
                expected=float(np.exp(r.med)),
                reason=f"robust z = {r.zs:+.1f} vs 13-month rolling median; no calendar event explains it",
                action="kept (no error evidence); level estimator is robust (capped)",
            )
        )
    return out


def file_level(dq_issues: list[dict]) -> list[dict]:
    """Issues whose rows were removed or that live outside train rows (duplicates, macro)."""
    keep = (
        "duplicate",
        "reloaded",
        "macro_indicators.csv",
        "inventory_stockouts.csv",
        "sku_master.csv",
        "placeholder",
        "zero revenue",
        "missing Region",
    )
    out = []
    for i in dq_issues:
        if i["severity"] == "info" and "reloaded" not in i["issue"] and "placeholder" not in i["issue"]:
            continue
        if not any(k in i["issue"] or k == i["file"] for k in keep):
            continue
        out.append(
            _rows(
                category="data_error",
                type="file_level",
                file=i["file"],
                rows_affected=i["rows"],
                reason=i["issue"],
                action=i["action"],
            )
        )
    return out


def build_register(
    train: pd.DataFrame,
    panel: pd.DataFrame,
    cal: pd.DataFrame,
    latent: pd.DataFrame,
    sku: pd.DataFrame,
    events: pd.DataFrame,
    dq_issues: list[dict] | None = None,
) -> pd.DataFrame:
    parts = [
        pd.DataFrame(file_level(dq_issues or [])),
        data_errors(train),
        pd.DataFrame(real_events(panel, cal, latent, events)),
        pd.DataFrame(suspected_stockouts(panel, events)),
        pd.DataFrame(master_data(train, sku)),
    ]
    reg = pd.concat([x for x in parts if len(x)], ignore_index=True)
    reg = pd.concat([reg, pd.DataFrame(statistical_outliers(panel, reg, events))], ignore_index=True)
    reg.insert(0, "anomaly_id", [f"AN-{i:06d}" for i in range(1, len(reg) + 1)])
    return reg


# How each kind of register entry was recognised and what was done, in plain words, for the
# dashboard (matches the rules above; data errors are summarised in one row, detailed on Data health).
EVIDENCE: dict[str, tuple[str, str, str]] = {  # type -> (kind, how it was recognised, what was done)
    "stockout_listed": (
        "Stockout (listed)",
        "In the stockout file: less was shipped than requested",
        "requested units used as demand",
    ),
    "stockout_suspected": (
        "Stockout (not listed)",
        "During a supply constraint, units fell below 0.6× the usual level and the next month caught up above 1.3×",
        "flagged; shortfall and catch-up net out in the level",
    ),
    "holiday_shutdown": (
        "Plant shutdown month",
        "No order in the same calendar month in each of the last two years",
        "that month forecast as zero; its demand carried to the next order",
    ),
    "one_off_order": (
        "One-off order",
        "The demand behind an order is over 3× the series' median month",
        "kept in history; capped at 3× when estimating the level",
    ),
    "ordering_cycle_change": (
        "Ordering-cycle change",
        "The detected cycle (monthly, every 2nd month, quarterly, 2 of 3) or its order months change; "
        "switching is penalised, so a single odd month does not count",
        "each period de-lumped with the cycle in force",
    ),
    "customer_switch": (
        "Customer switch",
        "The account moves to another customer after name typos are matched, so it is not a spelling variant",
        "series continues under the new customer",
    ),
    "lost_account": (
        "Lost account",
        "No order in the last four months the cycle expected one, or none for nine months",
        "forecast set to zero",
    ),
    "calendar_event": (
        "Calendar event",
        "Listed in the events calendar: price changes, disruptions, customer events, a market entry, system issues",
        "modelled by type (pre-buying, learned event factors, excluded from fits)",
    ),
    "outlier_high": (
        "Unusually high month",
        "Over 3.5 robust standard deviations above the series' rolling median, and nothing on the calendar explains it",
        "kept: no evidence of an error; the level estimate is robust to it",
    ),
    "outlier_low": (
        "Unusually low month",
        "Over 3.5 robust standard deviations below the series' rolling median, and nothing on the calendar explains it",
        "kept: no evidence of an error; the level estimate is robust to it",
    ),
    "sales_before_launch": (
        "Sale before launch date",
        "Transactions dated before the SKU master's launch date",
        "transactions trusted: launch taken as the first sale",
    ),
    "sales_after_eol": (
        "Sale after end of life",
        "Transactions dated after the SKU master's end-of-life date",
        "forecast zero after end of life",
    ),
    "sku_without_history": (
        "SKU without sales",
        "In the SKU master but never sold (planned launches)",
        "cold-start forecast from the regional launch level",
    ),
}
DATA_ERRORS = (
    "Data error",
    "Failed a rule: date and label formats, duplicates, units × price ≠ revenue, scale and sign checks",
    "fixed in cleaning (see Data health)",
)


def evidence_table(register: pd.DataFrame) -> pd.DataFrame:
    """One row per kind of entry: category, number of entries, how it was recognised, what was done.
    Data errors are one row; calendar events are grouped."""
    r = register.assign(type=register["type"].where(~register["type"].str.startswith("event_"), "calendar_event"))
    n = r.groupby(["category", "type"]).size().rename("entries").reset_index()
    errors = n[n["category"] == "data_error"]
    rows = [(*DATA_ERRORS, "data_error", int(errors["entries"].sum()))] if len(errors) else []
    for t in n[n["category"] != "data_error"].itertuples():
        kind, how, act = EVIDENCE.get(t.type, (t.type.replace("_", " ").capitalize(), "", ""))
        rows.append((kind, how, act, t.category, int(t.entries)))
    out = pd.DataFrame(rows, columns=["kind", "how", "action", "category", "entries"])
    order = {"real_event": 0, "statistical": 1, "master_data": 2, "data_error": 3}
    return (
        out.assign(o=out["category"].map(order))
        .sort_values(["o", "entries"], ascending=[True, False])
        .drop(columns="o")
        .reset_index(drop=True)
    )


def correction_rank(register: pd.DataFrame) -> pd.DataFrame:
    """Series ranked by how much cleaning they needed: most different kinds of fixed data error, then most
    kinds of fix to the units (the ones that change the line), then most unit fixes. Counting kinds rather
    than entries keeps one repeated issue (e.g. a master-data conflict on every row) from dominating."""
    e = register[(register["category"] == "data_error")].dropna(subset=["SKU_ID", "Region", "Date_From"])
    if e.empty:
        return pd.DataFrame(columns=["kinds", "unit_kinds", "unit_fixes", "fixes"])
    units = e["type"].str.startswith("units")
    g = e.groupby(["SKU_ID", "Region"]).agg(kinds=("type", "nunique"), fixes=("type", "size"))
    u = e[units].groupby(["SKU_ID", "Region"]).agg(unit_kinds=("type", "nunique"), unit_fixes=("type", "size"))
    g = g.join(u).fillna(0).astype(int)
    return g.sort_values(["kinds", "unit_kinds", "unit_fixes", "fixes"], ascending=False)
