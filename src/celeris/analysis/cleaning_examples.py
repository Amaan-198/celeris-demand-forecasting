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
