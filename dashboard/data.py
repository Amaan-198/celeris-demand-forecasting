"""Cached loaders for pipeline outputs + the shared filter bar.

Everything shown in the dashboard is read from files written by
``python -m celeris.pipeline`` - nothing is typed in by hand.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
PROC, INTERIM, OUT, REPORTS = ROOT / "data/processed", ROOT / "data/interim", ROOT / "outputs", \
    ROOT / "reports"
FILTERS = ["Product_Family", "SKU_ID", "Region", "Sales_Channel", "Customer_Name"]
LABELS = {"Product_Family": "Family", "SKU_ID": "SKU", "Region": "Region",
          "Sales_Channel": "Channel", "Customer_Name": "Customer"}


def missing_outputs() -> list[str]:
    need = [INTERIM / "panel.parquet", PROC / "train_clean.parquet",
            OUT / "forecasts/forecast_detailed.csv", OUT / "backtest/rows.parquet",
            OUT / "anomalies/anomaly_register.csv", OUT / "insights/leadlag.csv"]
    return [str(p.relative_to(ROOT)) for p in need if not p.exists()]


@st.cache_data(show_spinner=False)
def sku_master() -> pd.DataFrame:
    return pd.read_parquet(PROC / "sku_master.parquet")


@st.cache_data(show_spinner="Loading history ...")
def history() -> pd.DataFrame:
    """Clean history, one row per Date x SKU x Region (missing rows excluded)."""
    p = pd.read_parquet(INTERIM / "panel.parquet")
    p = p[p["y"].notna() | p["stockout"]]
    tr = pd.read_parquet(PROC / "train_clean.parquet",
                         columns=["Date", "SKU_ID", "Region", "Revenue_USD", "Unit_Price_USD"])
    h = p.merge(tr, on=["Date", "SKU_ID", "Region"], how="left")
    h["Units_Sold"] = h["y"]
    h["Demand"] = h["Requested_Units"].where(h["stockout"], h["y"])
    h["Lost_Sales"] = (h["Demand"] - h["Units_Sold"]).clip(lower=0).where(h["stockout"], 0)
    h["Powertrain"] = h["Powertrain_Application"]
    keep = ["Date", "SKU_ID", "Region", "Customer_Name", "Sales_Channel", "Product_Family",
            "Powertrain", "Units_Sold", "Demand", "Lost_Sales", "stockout", "Revenue_USD",
            "Unit_Price_USD", "regime", "Launch_Date", "EOL_Date"]
    return h[keep].reset_index(drop=True)


@st.cache_data(show_spinner=False)
def forecast() -> pd.DataFrame:
    return pd.read_csv(OUT / "forecasts/forecast_detailed.csv")


@st.cache_data(show_spinner=False)
def model_card() -> dict:
    return json.loads((OUT / "forecasts/model_card.json").read_text())


@st.cache_data(show_spinner=False)
def backtest() -> tuple[pd.DataFrame, dict]:
    rows = pd.read_parquet(OUT / "backtest/rows.parquet")
    meta = history().drop_duplicates(["SKU_ID", "Region"], keep="last") \
        .set_index(["SKU_ID", "Region"])[["Customer_Name", "Sales_Channel"]]
    rows = rows.join(meta, on=["SKU_ID", "Region"])
    return rows, json.loads((OUT / "backtest/metrics.json").read_text())


@st.cache_data(show_spinner=False)
def register() -> pd.DataFrame:
    r = pd.read_csv(OUT / "anomalies/anomaly_register.csv")
    fam = sku_master().set_index("SKU_ID")["Product_Family"]
    r["Product_Family"] = r["SKU_ID"].map(fam)
    ch = history().drop_duplicates(["SKU_ID", "Region"], keep="last") \
        .set_index(["SKU_ID", "Region"])["Sales_Channel"]
    r["Sales_Channel"] = r.set_index(["SKU_ID", "Region"]).index.map(ch)
    return r


@st.cache_data(show_spinner=False)
def dq_report() -> dict:
    return json.loads((REPORTS / "data_quality.json").read_text())


@st.cache_data(show_spinner=False)
def raw_train_profile() -> dict:
    """Before-cleaning profile of the raw extract (label variants, formats, dups)."""
    raw = pd.read_csv(ROOT / "data/raw/train.csv", dtype=str)
    out = {"rows": len(raw), "columns": {}}
    for c in ["Region", "Sales_Channel", "Customer_Name", "SKU_ID", "Date"]:
        out["columns"][c] = {"distinct": int(raw[c].nunique()), "missing": int(raw[c].isna().sum())}
    out["dup_record_ids"] = int(raw["Record_ID"].duplicated().sum())
    out["units_missing"] = int(raw["Units_Sold"].isna().sum())
    return out


@st.cache_data(show_spinner=False)
def insights(name: str) -> pd.DataFrame:
    p = OUT / "insights" / name
    return pd.read_csv(p) if p.suffix == ".csv" else pd.read_parquet(p)


@st.cache_data(show_spinner=False)
def elasticities() -> dict:
    return json.loads((OUT / "insights/elasticities.json").read_text())


@st.cache_data(show_spinner=False)
def macro() -> pd.DataFrame:
    return pd.read_parquet(PROC / "macro_clean.parquet")


@st.cache_data(show_spinner=False)
def events() -> pd.DataFrame:
    return pd.read_parquet(PROC / "events.parquet")


@st.cache_data(show_spinner=False)
def stockouts() -> pd.DataFrame:
    return pd.read_parquet(PROC / "stockouts_clean.parquet")


# ------------------------------------------------------------------ shared filters
def _options(col: str) -> list[str]:
    h, f = history(), forecast()
    base = pd.concat([h[FILTERS], f[FILTERS]])
    for c in FILTERS:                         # cascade: earlier filters narrow later ones
        if c == col:
            break
        sel = st.session_state.get(f"f_{c}") or []
        if sel:
            base = base[base[c].isin(sel)]
    return sorted(base[col].dropna().unique())


PLACEHOLDER = {"Product_Family": "All families", "SKU_ID": "All SKUs", "Region": "All regions",
               "Sales_Channel": "All channels", "Customer_Name": "All customers"}


def filter_bar() -> None:
    """One row of cascading filters shared by every page (state lives in session_state)."""
    cols = st.columns([1.25, 1, 1, 1, 1.15, 0.42], vertical_alignment="bottom")
    for col, c in zip(cols, FILTERS):
        key = f"f_{c}"
        opts = _options(c)
        if key in st.session_state:
            st.session_state[key] = [v for v in st.session_state[key] if v in opts]
        col.multiselect(LABELS[c], opts, key=key, placeholder=PLACEHOLDER[c])
    if cols[-1].button("Reset", width="stretch", disabled=not any(active_filters().values())):
        for c in FILTERS:
            st.session_state[f"f_{c}"] = []
        st.rerun()


def active_filters() -> dict:
    return {c: st.session_state.get(f"f_{c}") or [] for c in FILTERS}


def apply(df: pd.DataFrame) -> pd.DataFrame:
    m = pd.Series(True, index=df.index)
    for c, sel in active_filters().items():
        if sel and c in df.columns:
            m &= df[c].isin(sel)
    return df[m]


def filter_caption() -> str:
    act = {LABELS[c]: v for c, v in active_filters().items() if v}
    if not act:
        return "All series"
    return " · ".join(f"{k}: {', '.join(v[:3])}{' +' + str(len(v) - 3) if len(v) > 3 else ''}"
                      for k, v in act.items())
