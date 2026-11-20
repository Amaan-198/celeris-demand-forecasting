"""Cleaning of the raw ERP extract and reference files.

Every correction is logged twice:
  * row level   -> ``dq_flags`` column (semicolon-separated codes) on the cleaned rows
  * file level  -> ``DQLog`` entries, written to ``reports/data_quality.json``
"""

from __future__ import annotations

import difflib
import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .. import config as C

_MONTHS = {
    m: i for i, m in enumerate(["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"], 1)
}


# --------------------------------------------------------------------------- logging
@dataclass
class DQLog:
    entries: list[dict] = field(default_factory=list)

    def add(self, file: str, issue: str, rows: int, action: str, severity: str = "error") -> None:
        if rows:
            self.entries.append(dict(file=file, issue=issue, rows=int(rows), action=action, severity=severity))

    def frame(self) -> pd.DataFrame:
        return pd.DataFrame(self.entries, columns=["file", "issue", "rows", "action", "severity"])


FLAG_TEXT = {
    "date_format": "date parsed from a non-standard format",
    "date_year_typo": "year digits swapped (e.g. 2062), confirmed by the load timestamp",
    "year_month_mismatch": "Year/Month re-derived from the date",
    "label_region": "region spelling standardised",
    "region_inferred": "missing region inferred from SKU and customer",
    "units_comma": "thousands separator removed",
    "units_negative": "sign error corrected",
    "units_recovered": "missing units recovered as revenue ÷ list price",
    "units_missing": "units missing and not recoverable: treated as missing, not zero",
    "units_scale_error": "units off by a power of ten, corrected from revenue",
    "revenue_scale_error": "revenue off by a power of ten, recomputed",
    "revenue_mismatch": "revenue did not reconcile with units × price, recomputed",
    "price_error": "price in cents, wrong currency or ×10: set to the SKU-year list price",
    "price_missing": "zero or missing price on a sale: set to the SKU-year list price",
}


def describe_flag(code: str) -> str:
    """Plain-language description of a ``dq_flags`` code."""
    if code in FLAG_TEXT:
        return FLAG_TEXT[code]
    for prefix, text in [
        ("label_", "{} label standardised"),
        ("missing_", "missing {} filled from the SKU master"),
        ("master_conflict_", "{} replaced by the SKU master value"),
    ]:
        if code.startswith(prefix):
            col = code[len(prefix) :]
            return text.format(
                {"sku_id": "SKU ID", "sku_description": "SKU description"}.get(col, col.replace("_", " "))
            )
    return code.replace("_", " ")


def _flag(df: pd.DataFrame, mask: pd.Series, code: str) -> None:
    mask = mask.fillna(False).to_numpy()
    df.loc[mask, "dq_flags"] = df.loc[mask, "dq_flags"] + code + ";"


# --------------------------------------------------------------------------- parsers
def parse_month(value: object) -> str | None:
    """Parse the many month formats in the extract to ``YYYY-MM``."""
    if not isinstance(value, str):
        return None
    s = value.strip()
    if m := re.match(r"^(\d{4})[-/](\d{1,2})(?:[-/]\d{1,2})?$", s):
        y, mo = int(m[1]), int(m[2])
    elif m := re.match(r"^(\d{1,2})[-/](\d{4})$", s):
        y, mo = int(m[2]), int(m[1])
    elif m := re.match(r"^([A-Za-z]{3})[a-z]*[ \-](\d{4})$", s):
        y, mo = int(m[2]), _MONTHS.get(m[1].lower())
        if mo is None:
            return None
    else:
        return None
    if not 1 <= mo <= 12:
        return None
    return f"{y:04d}-{mo:02d}"


def normalize_sku(value: object) -> str | None:
    if not isinstance(value, str):
        return None
    s = value.strip().upper().replace("_", "-").replace(" ", "")
    m = re.match(r"^([A-Z]{3})-?(\d{1,3})$", s)
    return f"{m[1]}-{int(m[2]):03d}" if m else None


def normalize_region(value: object) -> str | None:
    if not isinstance(value, str):
        return None
    return C.REGION_ALIASES.get(re.sub(r"\s+", " ", value.strip().lower()))


def normalize_channel(value: object) -> str | None:
    if not isinstance(value, str):
        return None
    return C.CHANNEL_ALIASES.get(re.sub(r"[^a-z0-9]", "", value.lower()))


def _cust_key(s: str) -> str:
    s = s.lower().replace(" inc.", "").replace(" inc", "")
    return re.sub(r"[^a-z]", "", s)


_CUST_KEYS = {_cust_key(c): c for c in C.CUSTOMERS}


def normalize_customer(value: object) -> str | None:
    """Map case/spacing/suffix variants and typos onto the 12 canonical customers."""
    if not isinstance(value, str):
        return None
    key = _cust_key(value)
    if key in _CUST_KEYS:
        return _CUST_KEYS[key]
    match = difflib.get_close_matches(key, list(_CUST_KEYS), n=1, cutoff=0.8)
    return _CUST_KEYS[match[0]] if match else None


def _parse_units(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s.astype("string").str.replace(",", "", regex=False).str.strip(), errors="coerce")


# --------------------------------------------------------------------------- train
def clean_train(raw: pd.DataFrame, sku_master: pd.DataFrame, log: DQLog) -> pd.DataFrame:
    F = "train.csv"
    df = raw.copy()
    df["dq_flags"] = ""
    log.add(F, "raw rows", len(df), "profiled", "info")

    # ---- dates: Date is authoritative; repair the 2062 year typo using Load_Timestamp
    parsed = df["Date"].map(parse_month)
    nonstd = ~df["Date"].astype(str).str.match(r"^\d{4}-\d{2}$")
    log.add(F, "non-standard Date format", nonstd.sum(), "parsed to YYYY-MM")
    _flag(df, nonstd, "date_format")
    load = pd.to_datetime(df["Load_Timestamp"], errors="coerce")
    year = parsed.str[:4].astype(float)
    bad_year = (year > load.dt.year) | (year < 2019)
    swapped = parsed.str[:2] + parsed.str[3] + parsed.str[2] + parsed.str[4:]
    fix = bad_year & (swapped.str[:4].astype(float) <= load.dt.year)
    parsed = parsed.where(~fix, swapped)
    log.add(
        F, "Date year digit-swap typo (e.g. 2062 for 2026)", fix.sum(), "swapped digits; confirmed by Load_Timestamp"
    )
    _flag(df, fix, "date_year_typo")
    if parsed.isna().any():
        raise ValueError(f"unparseable dates: {df.loc[parsed.isna(), 'Date'].unique()[:5]}")
    df["Date"] = parsed
    ym_bad = (df["Year"].astype(str) != df["Date"].str[:4]) | (
        pd.to_numeric(df["Month"], errors="coerce") != df["Date"].str[5:].astype(int)
    )
    log.add(F, "Year/Month disagree with Date", ym_bad.sum(), "re-derived from Date")
    _flag(df, ym_bad, "year_month_mismatch")
    df["Year"] = df["Date"].str[:4].astype(int)
    df["Month"] = df["Date"].str[5:].astype(int)

    # ---- duplicate loads: keep the latest Load_Timestamp per Record_ID
    df["_load"] = load
    dup = df["Record_ID"].duplicated(keep=False)
    n_groups = df.loc[dup, "Record_ID"].nunique()
    changed = df[dup].groupby("Record_ID")["Units_Sold"].nunique(dropna=False).gt(1).sum()
    df = df.sort_values(["Record_ID", "_load"]).drop_duplicates("Record_ID", keep="last")
    log.add(F, "duplicate Record_ID (reloaded rows)", int(dup.sum() - n_groups), "kept latest Load_Timestamp")
    log.add(F, "reloaded rows with revised Units_Sold", changed, "latest load wins", "info")

    # ---- keys and labels
    for col, fn, name in [
        ("SKU_ID", normalize_sku, "SKU_ID"),
        ("Sales_Channel", normalize_channel, "Sales_Channel"),
        ("Customer_Name", normalize_customer, "Customer_Name"),
    ]:
        new = df[col].map(fn)
        if new.isna().any():
            raise ValueError(f"unmapped {name}: {df.loc[new.isna(), col].unique()[:10]}")
        changed = new != df[col]
        log.add(F, f"inconsistent {name} label", changed.sum(), "standardised")
        _flag(df, changed, f"label_{name.lower()}")
        df[col] = new

    region = df["Region"].map(normalize_region)
    variant = df["Region"].notna() & (region != df["Region"])
    log.add(F, "inconsistent Region label", variant.sum(), "standardised")
    _flag(df, variant, "label_region")
    df["Region"] = region
    df = _infer_missing_region(df, log)

    # ---- master attributes: product family / BU / description come from the master
    m = sku_master.set_index("SKU_ID")
    for col in ["Product_Family", "Business_Unit", "SKU_Description"]:
        ref = df["SKU_ID"].map(m[col])
        missing = df[col].isna()
        conflict = df[col].notna() & (df[col] != ref)
        log.add(F, f"missing {col}", missing.sum(), "filled from sku_master")
        log.add(F, f"{col} contradicts sku_master", conflict.sum(), "replaced by sku_master value")
        _flag(df, missing, f"missing_{col.lower()}")
        _flag(df, conflict, f"master_conflict_{col.lower()}")
        df[col] = ref

    df = _reconcile_money(df, log)

    # ---- one row per Date x SKU x Region
    key = ["Date", "SKU_ID", "Region"]
    dupkey = df.duplicated(key, keep=False)
    if dupkey.any():
        log.add(F, "multiple rows per Date-SKU-Region", dupkey.sum(), "summed units/revenue")
        agg = {c: "first" for c in df.columns if c not in key}
        agg.update(Units_Sold="sum", Revenue_USD="sum")
        df = df.groupby(key, as_index=False).agg(agg)

    cols = [
        "Record_ID",
        "Date",
        "Year",
        "Month",
        "Product_Family",
        "Business_Unit",
        "SKU_ID",
        "SKU_Description",
        "Customer_Name",
        "Sales_Channel",
        "Region",
        "Units_Sold",
        "Unit_Price_USD",
        "Revenue_USD",
        "Load_Timestamp",
        "dq_flags",
    ]
    out = df[cols].sort_values(key).reset_index(drop=True)
    log.add(F, "clean rows", len(out), "one row per Date-SKU-Region", "info")
    return out


def _infer_missing_region(df: pd.DataFrame, log: DQLog) -> pd.DataFrame:
    """Region is missing on ~950 rows. A (SKU, customer) pair usually maps to one region;
    among candidate regions, drop those already having a row for that month."""
    F = "train.csv"
    miss = df["Region"].isna()
    known = df[~miss]
    cand = known.groupby(["SKU_ID", "Customer_Name"])["Region"].agg(lambda x: sorted(set(x)))
    occupied = set(zip(known["Date"], known["SKU_ID"], known["Region"]))
    fills = {}
    for idx, r in df[miss].iterrows():
        regions = cand.get((r["SKU_ID"], r["Customer_Name"]), [])
        free = [g for g in regions if (r["Date"], r["SKU_ID"], g) not in occupied]
        if len(free) == 1:
            fills[idx] = free[0]
            occupied.add((r["Date"], r["SKU_ID"], free[0]))
    df.loc[list(fills), "Region"] = pd.Series(fills)
    filled = df.index.isin(list(fills))
    _flag(df, pd.Series(filled, index=df.index), "region_inferred")
    log.add(F, "missing Region", int(miss.sum()), f"inferred for {len(fills)} rows from SKU+customer; rest dropped")
    return df[df["Region"].notna()].copy()


def _reconcile_money(df: pd.DataFrame, log: DQLog) -> pd.DataFrame:
    """Reconcile Units x Price = Revenue.

    Price is per SKU and calendar year (same in every region) with a 6% surcharge
    in Jul-Dec 2022, so the expected price is known almost exactly. Units and
    revenue are then two noisy readings of the same quantity: when they disagree by
    a power of ten the one closer to the series' typical level wins.
    """
    F = "train.csv"
    units = _parse_units(df["Units_Sold"])
    price = pd.to_numeric(df["Unit_Price_USD"], errors="coerce")
    rev = pd.to_numeric(df["Revenue_USD"], errors="coerce")

    placeholder = df["Units_Sold"].astype("string").str.strip().isin(["-", ""])
    commas = df["Units_Sold"].astype("string").str.contains(",", na=False)
    log.add(F, "Units_Sold thousands separator", commas.sum(), "parsed")
    _flag(df, commas, "units_comma")

    sur = (df["Date"] >= C.SURCHARGE["start"]) & (df["Date"] <= C.SURCHARGE["end"])
    base = price / np.where(sur, C.SURCHARGE["factor"], 1.0)
    pkey = df["SKU_ID"] + "|" + df["Year"].astype(str)
    valid = base > 0
    ref = (base[valid].round(2).groupby(pkey[valid]).agg(lambda x: x.value_counts().index[0])).rename("ref")
    ref_price = pkey.map(ref)
    # SKU-years without any valid price: nearest year scaled by 3.5%/yr
    if ref_price.isna().any():
        sku_year = ref.rename_axis("k").reset_index()
        sku_year[["sku", "yr"]] = sku_year["k"].str.split("|", expand=True)
        sku_year["yr"] = sku_year["yr"].astype(int)
        for idx in ref_price[ref_price.isna()].index:
            s, y = df.at[idx, "SKU_ID"], df.at[idx, "Year"]
            opts = sku_year[sku_year["sku"] == s]
            if len(opts):
                o = opts.iloc[(opts["yr"] - y).abs().argmin()]
                ref_price[idx] = o["ref"] * 1.035 ** (y - o["yr"])
    exp_price = ref_price * np.where(sur, C.SURCHARGE["factor"], 1.0)

    ratio = price / exp_price
    p_ok = (ratio - 1).abs() < 0.005
    p_zero = price.fillna(0) <= 0
    p_bad = ~p_ok & ~p_zero
    kinds = {"x100 (cents)": (ratio - 100).abs() < 1, "x10": (ratio - 10).abs() < 0.1}
    for name, mk in kinds.items():
        log.add(F, f"Unit_Price_USD {name} unit error", (p_bad & mk).sum(), "set to SKU-year list price")
    other = p_bad & ~kinds["x100 (cents)"] & ~kinds["x10"]
    log.add(F, "Unit_Price_USD in wrong currency / off list price", other.sum(), "set to SKU-year list price")
    _flag(df, p_bad, "price_error")
    zero_with_units = p_zero & (units.fillna(0) != 0)
    log.add(F, "Unit_Price_USD zero/missing on a non-zero sale", zero_with_units.sum(), "set to SKU-year list price")
    _flag(df, zero_with_units, "price_missing")

    # ---- units vs revenue
    neg = units < 0
    log.add(F, "negative Units_Sold (sign error; revenue also negative)", neg.sum(), "absolute value")
    _flag(df, neg, "units_negative")
    units = units.abs()
    rev = rev.abs()
    implied = rev / exp_price  # units implied by revenue at the true price

    # series typical level from rows where units and revenue agree at a sane price
    agree = ((implied / units - 1).abs() < 0.02) | ((rev / (units * price) - 1).abs() < 0.02)
    series = df["SKU_ID"] + "|" + df["Region"]
    level = units.where(agree & (units > 0)).groupby(series).transform("median")

    k = implied / units

    def near(x, v, tol=0.03):
        return (x / v - 1).abs() < tol

    # units recovered from revenue when Units_Sold is missing
    rec = units.isna() & implied.notna()
    rec_zero = rec & (rev == 0)
    log.add(F, "Units_Sold placeholder '-'", placeholder.sum(), "treated as missing", "info")
    units = units.where(~rec, implied.round())
    log.add(
        F, "missing Units_Sold recovered from Revenue / price", (rec & ~rec_zero).sum(), "units = revenue / list price"
    )
    log.add(F, "missing Units_Sold with zero revenue", rec_zero.sum(), "set to 0 (no order)")
    _flag(df, rec, "units_recovered")
    still = units.isna()
    log.add(F, "missing Units_Sold, not recoverable", still.sum(), "row treated as missing")
    _flag(df, still, "units_missing")

    # power-of-ten disagreements
    pow_mask = pd.Series(False, index=df.index)
    for f in (10.0, 100.0, 1000.0):
        for kk in (f, 1 / f):
            pow_mask |= near(k, kk)
    use_rev = pd.Series(False, index=df.index)
    lvl = level.fillna(units.where(units > 0).groupby(series).transform("median"))
    d_units = (np.log((units + 1) / (lvl + 1))).abs()
    d_rev = (np.log((implied + 1) / (lvl + 1))).abs()
    use_rev = pow_mask & (d_rev < d_units)
    rev_wrong = pow_mask & ~use_rev
    log.add(
        F,
        "Units_Sold power-of-ten error (revenue consistent with list price)",
        use_rev.sum(),
        "units = revenue / list price",
    )
    log.add(F, "Revenue_USD power-of-ten error", rev_wrong.sum(), "revenue recomputed")
    _flag(df, use_rev, "units_scale_error")
    _flag(df, rev_wrong, "revenue_scale_error")
    units = units.where(~use_rev, implied.round())

    # remaining revenue mismatches (non power-of-ten) -> recompute revenue
    other_rev = ~pow_mask & units.notna() & rev.notna() & (units > 0) & ~near(k, 1, 0.02)
    log.add(F, "Revenue_USD does not reconcile (other)", other_rev.sum(), "revenue recomputed")
    _flag(df, other_rev, "revenue_mismatch")
    log.add(F, "missing Revenue_USD", (rev.isna() & units.notna()).sum(), "recomputed")

    df["Units_Sold"] = units
    df["Unit_Price_USD"] = exp_price.round(2)
    df["Revenue_USD"] = (units * df["Unit_Price_USD"]).round(2)
    return df


# --------------------------------------------------------------------------- reference files
def clean_macro(raw: pd.DataFrame, log: DQLog) -> pd.DataFrame:
    F = "macro_indicators.csv"
    df = raw.copy()
    df["Date"] = df["Date"].map(parse_month)
    ind = [c for c in df.columns if c not in ("Date", "Year", "Month")]
    dup = df["Date"].duplicated(keep=False)
    log.add(F, "duplicate month", int(dup.sum() - df.loc[dup, "Date"].nunique()), "averaged")
    df = df.groupby("Date", as_index=False)[ind].mean()
    # unit errors: a value off by ~x10/x100 from the local (neighbour) level
    for c in ind:
        s = df[c].copy()
        local = s.rolling(5, center=True, min_periods=2).median()
        for f in (10.0, 100.0):
            for kk in (f, 1 / f):
                cand = s * kk
                hit = ((cand - local).abs() < (s - local).abs() / 4) & (
                    (cand - local).abs() <= local.abs().clip(lower=0.5) * 0.25
                )
                if hit.any():
                    log.add(F, f"{c} scale error (x{1 / kk:g})", hit.sum(), "rescaled")
                    s = s.where(~hit, cand)
        df[c] = s
    # 2019 Auto_Production_YoY_Pct stored as fraction (|x|<0.1 while 2020+ are percents)
    c = "Auto_Production_YoY_Pct"
    frac = (df["Date"] < "2020-01") & (df[c].abs() < 0.2)
    log.add(F, f"{c} stored as fraction", frac.sum(), "x100 to percent")
    df.loc[frac, c] = df.loc[frac, c] * 100
    n_missing = int(df[ind].isna().sum().sum())
    log.add(F, "missing indicator values", n_missing, "linear interpolation")
    df[ind] = df[ind].interpolate(limit_direction="both")
    full = pd.period_range(df["Date"].min(), df["Date"].max(), freq="M").astype(str)
    gap = len(full) - len(df)
    log.add(F, "missing months", gap, "interpolated")
    df = df.set_index("Date").reindex(full).interpolate(limit_direction="both").rename_axis("Date").reset_index()
    df["Year"] = df["Date"].str[:4].astype(int)
    df["Month"] = df["Date"].str[5:].astype(int)
    return df[["Date", "Year", "Month", *ind]]


def clean_stockouts(raw: pd.DataFrame, log: DQLog) -> pd.DataFrame:
    F = "inventory_stockouts.csv"
    df = raw.copy()
    df["Date"] = df["Date"].map(parse_month)
    df["SKU_ID"] = df["SKU_ID"].map(normalize_sku)
    df["Region"] = df["Region"].map(lambda r: normalize_region(r) or r)
    d = df.duplicated(["Date", "SKU_ID", "Region"])
    log.add(F, "duplicate Date-SKU-Region", d.sum(), "kept first")
    df = df[~d]
    lost = df["Requested_Units"] + df["Carried_In_Units"] - df["Shipped_Units"] - df["Backordered_Units"]
    bad = (lost - df["Lost_Units"]).abs() > 1
    log.add(F, "Lost_Units does not reconcile", bad.sum(), "recomputed", "warning")
    df["Lost_Units"] = lost
    return df.reset_index(drop=True)


def clean_sku_master(raw: pd.DataFrame, log: DQLog) -> pd.DataFrame:
    F = "sku_master.csv"
    df = raw.copy()
    df["SKU_ID"] = df["SKU_ID"].map(normalize_sku)
    for c in ("Launch_Date", "EOL_Date"):
        df[c] = df[c].map(parse_month)
    df["Replaces_SKU"] = df["Replaces_SKU"].map(normalize_sku)
    d = df["SKU_ID"].duplicated()
    log.add(F, "duplicate SKU_ID", d.sum(), "kept first")
    return df[~d].reset_index(drop=True)


def clean_events(raw: pd.DataFrame) -> pd.DataFrame:
    df = raw.copy()
    df["Start_Month"] = df["Start_Date"].map(parse_month)
    df["End_Month"] = df["End_Date"].map(parse_month)
    return df
