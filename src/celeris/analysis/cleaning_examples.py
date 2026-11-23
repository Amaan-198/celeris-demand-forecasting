"""Raw -> clean, one real example per kind of data error.

For each fix code (``dq_flags`` in the clean extract) the gallery shows the field it corrects, one
record where the raw value visibly differs from the clean one, and how many rows had the error.
Numbers are compared by value (``156`` and ``156.0`` are the same), text exactly (a stray space
is a real fix).
"""

from __future__ import annotations

import pandas as pd

# fix code, what was wrong, field shown
KINDS = [
    ("date_format", "Date in a non-standard format", "Date"),
    ("date_year_typo", "Year typed as 2062", "Date"),
    ("year_month_mismatch", "Year/Month columns disagree with the date", "Month"),
    ("label_region", "Region spelled differently", "Region"),
    ("region_inferred", "Region missing", "Region"),
    ("label_sku_id", "SKU ID in a non-standard form", "SKU_ID"),
    ("label_customer_name", "Customer name misspelled", "Customer_Name"),
    ("label_sales_channel", "Sales channel spelled differently", "Sales_Channel"),
    ("missing_product_family", "Product family missing", "Product_Family"),
    ("missing_sku_description", "SKU description missing", "SKU_Description"),
    ("master_conflict_business_unit", "Business unit contradicts the SKU master", "Business_Unit"),
    ("units_recovered", "Units missing, recovered from revenue", "Units_Sold"),
    ("units_scale_error", "Units off by a power of ten", "Units_Sold"),
    ("units_negative", "Units with the wrong sign", "Units_Sold"),
    ("units_comma", "Units with a thousands separator", "Units_Sold"),
    ("price_error", "Price in cents, wrong currency or ×10", "Unit_Price_USD"),
    ("price_missing", "Price zero on a sale", "Unit_Price_USD"),
    ("revenue_mismatch", "Revenue does not match units × price", "Revenue_USD"),
    ("revenue_scale_error", "Revenue off by a power of ten", "Revenue_USD"),
]

FIELD_NAME = {"SKU_ID": "SKU", "Unit_Price_USD": "Unit price (USD)", "Revenue_USD": "Revenue (USD)"}


def _norm(s: pd.Series) -> pd.Series:
    """Comparable text: blanks -> '', numbers by value, other text unchanged (whitespace kept)."""
    t = s.astype("string").fillna("")
    t = t.where(~t.str.strip().isin(["", "nan", "None", "<NA>"]), "")
    num = pd.to_numeric(t, errors="coerce")
    return t.where(num.isna(), num.map(lambda v: f"{v:.6g}"))


def show(v: object, field: str, raw: bool) -> str:
    """Display text: raw values as delivered (stray spaces made visible), clean values formatted."""
    if v is None or (not isinstance(v, str) and pd.isna(v)) or str(v).strip() in ("", "nan"):
        return "(blank)"
    if raw:
        s = str(v)
        return f"'{s}'" if s != s.strip() or "  " in s else s
    if field in ("Units_Sold", "Year", "Month"):
        return f"{int(v)}"
    if field in ("Unit_Price_USD", "Revenue_USD"):
        return f"{float(v):,.2f}"
    return str(v)


def gallery(raw: pd.DataFrame, clean: pd.DataFrame) -> pd.DataFrame:
    """One row per kind of error found in ``clean``: rows affected and one raw -> clean example.

    ``raw`` is the extract as text, ``clean`` the cleaned rows; both carry Record_ID. Examples come
    from records loaded once (so the raw row is unambiguous) whose shown field visibly changed.
    Sorted by rows affected, largest first.
    """
    flags = clean["dq_flags"].fillna("")
    once = raw["Record_ID"].value_counts().loc[lambda c: c == 1].index
    ok = clean["Record_ID"].isin(once) & ~clean["Record_ID"].duplicated(keep=False)
    r1 = raw[raw["Record_ID"].isin(once)].set_index("Record_ID")
    out = []
    for code, what, field in KINDS:
        has = flags.str.contains(f"(?:^|;){code};", regex=True)
        if not has.any():
            continue
        c = clean[has & ok].set_index("Record_ID")
        rv = r1[field].reindex(c.index)
        diff = _norm(rv) != _norm(c[field])
        if code == "units_recovered":
            diff &= c["Units_Sold"].fillna(0) > 0  # recovered as 0 (no revenue either) shows little
        if code == "year_month_mismatch":
            diff |= _norm(r1["Year"].reindex(c.index)) != _norm(c["Year"])
        if code == "label_customer_name":  # the typo is the interesting case, not case or an "Inc." suffix
            s = rv.astype("string").str.lower().str.split().str.join(" ").str.replace(r" inc\.?$", "", regex=True)
            diff &= s != c[field].str.lower()
        ex = c[diff.fillna(False)].sort_index()
        if ex.empty:
            continue
        # prefer records where no other fix touched the same field, so the change is this error alone
        same = [k for k, _, f in KINDS if f == field and k != code]
        alone = ex[~ex["dq_flags"].str.contains("|".join(same))] if same else ex
        ex = alone if len(alone) else ex
        rid = ex.index[len(ex) // 2]  # a middle record, not the oldest one
        if code == "year_month_mismatch":
            rr, cr = r1.loc[rid], ex.loc[rid]
            before = f"{rr['Year']} / {rr['Month']}  (date {rr['Date']})"
            after, fname = f"{int(cr['Year'])} / {int(cr['Month'])}", "Year / Month"
        else:
            before, after = show(r1.at[rid, field], field, True), show(ex.at[rid, field], field, False)
            fname = FIELD_NAME.get(field, field.replace("_", " "))
        out.append(dict(error=what, rows=int(has.sum()), field=fname, raw=before, clean=after, record=rid))
    cols = ["error", "rows", "field", "raw", "clean", "record"]
    return pd.DataFrame(out, columns=cols).sort_values("rows", ascending=False, ignore_index=True)


def raw_values(
    raw: pd.DataFrame, clean: pd.DataFrame, field: str = "Units_Sold", flags: str = "units_"
) -> pd.DataFrame:
    """The value of ``field`` as delivered, for every clean row with a fix whose code starts with
    ``flags``: Date, SKU_ID, Region, raw (text as in the extract). Rows are matched on Record_ID and
    Load_Timestamp, i.e. the load that was kept."""
    c = clean[clean["dq_flags"].fillna("").str.contains(flags, regex=False)]
    r = raw[["Record_ID", "Load_Timestamp", field]].rename(columns={field: "raw"})
    m = c[["Record_ID", "Load_Timestamp", "Date", "SKU_ID", "Region"]].merge(r, on=["Record_ID", "Load_Timestamp"])
    m["raw"] = [show(v, field, raw=True) for v in m["raw"]]
    return m.drop(columns=["Record_ID", "Load_Timestamp"]).drop_duplicates(["Date", "SKU_ID", "Region"])


UNIT_FIXES = ["units_scale_error", "units_negative", "units_comma", "units_recovered", "units_missing"]


def unit_fix_series(clean: pd.DataFrame, raw_units: pd.DataFrame, max_ratio: float = 12.0) -> pd.Series:
    """Series (SKU_ID, Region) with fixed units, ranked by the number of different kinds of unit fix,
    then by the number of fixed rows; series whose raw values reach beyond ``max_ratio`` times their
    median are ranked last (one huge spike flattens the rest of a linear chart)."""
    f = clean["dq_flags"].fillna("")
    rows = clean.assign(**{k: f.str.contains(k, regex=False) for k in UNIT_FIXES})
    g = rows.groupby(["SKU_ID", "Region"])[UNIT_FIXES].sum()
    g = g[g.sum(axis=1) > 0]
    med = clean.groupby(["SKU_ID", "Region"])["Units_Sold"].median().reindex(g.index)
    rv = pd.to_numeric(raw_units["raw"].str.replace(",", "").str.strip("' "), errors="coerce").abs()
    peak = rv.groupby([raw_units["SKU_ID"], raw_units["Region"]]).max().reindex(g.index)
    readable = ~(peak > max_ratio * med.where(med > 0))
    score = readable * 100_000 + (g > 0).sum(axis=1) * 1000 + g.sum(axis=1)
    return score.sort_values(ascending=False)


def as_delivered(clean_series: pd.DataFrame, raw: pd.DataFrame) -> pd.Series:
    """Units per month of one series as the extract delivered them: the clean value where nothing was
    fixed, the raw text read as a number where it was (thousands separators removed; a blank or a
    placeholder is missing)."""
    s = clean_series.set_index("Date")["Units_Sold"].astype(float)
    r = raw.set_index("Date")["raw"].str.replace(",", "").str.strip("' ")
    s.loc[r.index.intersection(s.index)] = pd.to_numeric(r, errors="coerce").reindex(s.index).dropna()
    missing = r.index[pd.to_numeric(r, errors="coerce").isna()].intersection(s.index)
    s.loc[missing] = float("nan")
    return s
