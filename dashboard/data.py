"""Cached loaders for pipeline outputs + the shared filter bar.

Everything shown in the dashboard is read from files written by
``python -m celeris.pipeline`` - nothing is typed in by hand.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

from celeris import artifacts as A
from celeris.analysis import cleaning_examples as cleaning_examples_mod
from celeris.planning.window import Window

ROOT = Path(__file__).resolve().parents[1]
KEY = ["SKU_ID", "Region"]
FILTERS = ["Product_Family", "SKU_ID", "Region", "Sales_Channel", "Customer_Name"]
LABELS = {
    "Product_Family": "Family",
    "SKU_ID": "SKU",
    "Region": "Region",
    "Sales_Channel": "Channel",
    "Customer_Name": "Customer",
}
NEEDED = ["panel", "train_clean", "forecast_detailed", "backtest_rows", "anomaly_register", "leadlag"]


def missing_outputs() -> list[str]:
    return [A.get(n).rel for n in NEEDED if not A.exists(n)]


def load(name: str):
    """Any pipeline artifact by its registry name (see celeris/artifacts.py). Cached per file
    version, so re-running a pipeline stage shows up without restarting the dashboard."""
    p = A.path(name)
    return _load(name, p.stat().st_mtime_ns if p.exists() else 0)


@st.cache_data(show_spinner=False, max_entries=64)
def _load(name: str, version: int):
    return A.load(name)


def version(*names: str) -> tuple:
    """Cache key for values derived from several artifacts."""
    return tuple(A.path(n).stat().st_mtime_ns if A.path(n).exists() else 0 for n in names)


def sku_master() -> pd.DataFrame:
    return load("sku_master")


def history() -> pd.DataFrame:
    """Clean history, one row per Date x SKU x Region (missing rows excluded)."""
    return _history(version("panel", "train_clean"))


@st.cache_data(show_spinner="Loading history ...", max_entries=2)
def _history(version: tuple) -> pd.DataFrame:
    p = load("panel")
    p = p[p["y"].notna() | p["stockout"]]
    tr = load("train_clean")[["Date", "SKU_ID", "Region", "Revenue_USD", "Unit_Price_USD"]]
    h = p.merge(tr, on=["Date", "SKU_ID", "Region"], how="left")
    h["Units_Sold"] = h["y"]
    h["Demand"] = h["Requested_Units"].where(h["stockout"], h["y"])
    h["Lost_Sales"] = (h["Demand"] - h["Units_Sold"]).clip(lower=0).where(h["stockout"], 0)
    h["Powertrain"] = h["Powertrain_Application"]
    keep = [
        "Date",
        "SKU_ID",
        "Region",
        "Customer_Name",
        "Sales_Channel",
        "Product_Family",
        "Powertrain",
        "Units_Sold",
        "Demand",
        "Lost_Sales",
        "stockout",
        "Revenue_USD",
        "Unit_Price_USD",
        "regime",
        "Launch_Date",
        "EOL_Date",
    ]
    return h[keep].reset_index(drop=True)


def forecast() -> pd.DataFrame:
    return load("forecast_detailed")


def window() -> Window:
    """The forecast window (first to last forecast month), from the forecast itself."""
    f = forecast()
    return Window(f["Date"].min(), f["Date"].max())


def model_card() -> dict:
    return load("model_card")


def backtest() -> tuple[pd.DataFrame, dict]:
    return _backtest(version("backtest_rows", "backtest_metrics", "panel", "train_clean"))


@st.cache_data(show_spinner=False, max_entries=2)
def _backtest(version: tuple) -> tuple[pd.DataFrame, dict]:
    rows = load("backtest_rows")
    meta = (
        history()
        .drop_duplicates(["SKU_ID", "Region"], keep="last")
        .set_index(["SKU_ID", "Region"])[["Customer_Name", "Sales_Channel"]]
    )
    return rows.join(meta, on=["SKU_ID", "Region"]), load("backtest_metrics")


def register() -> pd.DataFrame:
    return _register(version("anomaly_register", "sku_master", "panel", "train_clean"))


@st.cache_data(show_spinner=False, max_entries=2)
def _register(version: tuple) -> pd.DataFrame:
    r = load("anomaly_register").copy()
    r["Product_Family"] = r["SKU_ID"].map(sku_master().set_index("SKU_ID")["Product_Family"])
    ch = history().drop_duplicates(["SKU_ID", "Region"], keep="last").set_index(["SKU_ID", "Region"])["Sales_Channel"]
    r["Sales_Channel"] = r.set_index(["SKU_ID", "Region"]).index.map(ch)
    return r


def dq_report() -> dict:
    return load("dq_report")


def raw_train() -> pd.DataFrame:
    """The raw extract as delivered (all columns as text)."""
    return _raw_train(version("train_raw"))


@st.cache_data(show_spinner=False, max_entries=1)
def _raw_train(version: tuple) -> pd.DataFrame:
    return pd.read_csv(A.path("train_raw"), dtype=str)


def cleaning_gallery() -> pd.DataFrame:
    """One raw -> clean example per kind of data error, for the active filters; see
    celeris/analysis/cleaning_examples.py."""
    key = tuple((c, tuple(v)) for c, v in active_filters().items())
    return _cleaning_gallery(version("train_raw", "train_clean"), key)


@st.cache_data(show_spinner=False, max_entries=16)
def _cleaning_gallery(version: tuple, filters: tuple) -> pd.DataFrame:
    return cleaning_examples_mod.gallery(raw_train(), apply(load("train_clean")))


def raw_units() -> pd.DataFrame:
    """Units as delivered for every clean row whose units were fixed (Date, SKU_ID, Region, raw)."""
    return _raw_units(version("train_raw", "train_clean"))


@st.cache_data(show_spinner=False, max_entries=1)
def _raw_units(version: tuple) -> pd.DataFrame:
    return cleaning_examples_mod.raw_values(raw_train(), load("train_clean"))


def raw_train_profile() -> dict:
    """Before-cleaning profile of the raw extract (label variants, formats, dups)."""
    raw = raw_train()
    out = {"rows": len(raw), "columns": {}}
    for c in ["Region", "Sales_Channel", "Customer_Name", "SKU_ID", "Date"]:
        out["columns"][c] = {"distinct": int(raw[c].nunique()), "missing": int(raw[c].isna().sum())}
    out["dup_record_ids"] = int(raw["Record_ID"].duplicated().sum())
    out["units_missing"] = int(raw["Units_Sold"].isna().sum())
    return out


DISCOVERY_INPUTS = (
    "panel",
    "forecast_detailed",
    "latent_demand",
    "events",
    "macro_clean",
    "family_index",
    "leadlag",
    "leadlag_stability",
    "backtest_rows",
)


def discoveries() -> dict:
    """Evidence for the *What the data hides* page (whole data set, no filters); computed by
    celeris/analysis/discoveries.py, cached until a pipeline stage rewrites an input."""
    return _discoveries(version(*DISCOVERY_INPUTS))


@st.cache_data(show_spinner="Measuring the patterns in the history ...", max_entries=1)
def _discoveries(version: tuple) -> dict:
    from celeris.analysis import discoveries as X
    from celeris.analysis.insights import MAX_LEAD, PERIODS
    from celeris.features.drivers import PRICE_INCREASE

    panel, fc, lat = load("panel"), forecast(), load("latent_demand")
    w = window()
    since = w.shift(-48)  # the last four years: after the 2020-21 swing
    lumps, lump_hist = X.order_lumps(panel, since, bin_width=0.2)
    out = dict(
        since=since,
        lumps=lumps,
        lump_hist=lump_hist,
        calendar=X.region_calendar(panel, fc, events()),
        winters=X.winters(panel, fc, PRICE_INCREASE),
        powertrain=X.powertrain_shift(lat, panel, fc, w.shift(-70)),
    )
    noise, out["noise_stats"] = X.month_to_month(panel, lat, since, rows=load("backtest_rows"))
    out["noise"] = noise
    stab = load("leadlag_stability")
    pair = X.unstable_pair(stab, ["ISM_Manufacturing_PMI", "New_Vehicle_Orders_Index", "Auto_Production_YoY_Pct"])
    if pair is not None:
        ll = load("leadlag")
        best = ll[(ll["Product_Family"] == pair[0]) & (ll["indicator"] == pair[1]) & (ll["lag"] <= MAX_LEAD)]
        lead = int(best.loc[best["corr"].abs().idxmax(), "lag"])
        fi = load("family_index")
        fi = fi.set_index(fi.columns[0])  # first column: month
        pc = X.pair_changes(fi, macro(), pair[0], pair[1], lead)
        out.update(pair=pair, pair_lead=lead, pair_changes=pc, pair_corr=X.period_corr(pc, PERIODS))
    return out


STORY_INPUTS = ("panel", "anomaly_register", "sku_master", "stockouts_clean", "backtest_rows", "events")


def story() -> dict:
    """Evidence for the v2 findings on *What the data hides* (whole data set, no filters), computed by
    celeris/analysis/customers.py and cached until a pipeline stage rewrites an input."""
    return _story(version(*STORY_INPUTS), window().last_actual)


@st.cache_data(show_spinner="Measuring how customers behave ...", max_entries=1)
def _story(version: tuple, last_actual: str) -> dict:
    from celeris.analysis import customers as C
    from celeris.features.drivers import PRICE_INCREASE

    panel = load("panel")
    panel = panel[panel["Date"] <= last_actual]
    reg = load("anomaly_register")
    ev = events()
    lost = list(reg.loc[reg["type"] == "lost_account", ["SKU_ID", "Region"]].itertuples(index=False, name=None))

    def customer_event(kind: str):
        """The customer event of a kind ('temporary': has an end month; 'permanent': no end month)."""
        e = ev[ev["Event_Type"] == "Customer Event"]
        e = e[e["End_Month"].notna() == (kind == "temporary")]
        e = e[e["Start_Month"] <= last_actual].sort_values("Start_Month")
        if e.empty:
            return None
        r = e.iloc[-1]
        cust, region = [x.strip() for x in r["Scope_Value"].split("|")]
        return dict(customer=cust, region=region, start=r["Start_Month"], end=r["End_Month"], what=r["Description"])

    out = dict(
        losses=C.account_losses(panel, lost),
        loss_profile=C.loss_profile(panel, lost),
        prebuy=C.prebuy_by_channel(panel, PRICE_INCREASE),
        successions=C.successions(panel, sku_master(), last_actual),
        region_bias=C.region_month_bias(load("backtest_rows")),
        aftermath=C.stockout_aftermath(panel),
        unrecoverable=C.unrecoverable_rows(panel),
        backorders=C.backorder_double_count(panel, stockouts()),
        level=C.level_vs_shape(load("backtest_rows")),
    )
    strike, step = customer_event("temporary"), customer_event("permanent")
    if strike:
        out["strike"] = {
            **strike,
            **C.customer_event_effect(panel, strike["customer"], strike["region"], strike["start"], strike["end"]),
        }
    if step:
        out["step"] = {**step, **C.capacity_step(panel, step["customer"], step["region"], step["start"])}
    return out


def zero_months() -> pd.DataFrame:
    """Zero-demand months with their cause and the filter columns (celeris/analysis/discoveries.py)."""
    return _zero_months(version("panel", "latent_demand", "anomaly_register", "train_clean"))


@st.cache_data(show_spinner=False, max_entries=1)
def _zero_months(version: tuple) -> pd.DataFrame:
    from celeris.analysis import discoveries as X

    z = X.zero_month_causes(load("panel"), load("latent_demand"), load("anomaly_register"))
    meta = history().drop_duplicates(KEY, keep="last").set_index(KEY)  # rows without a customer: series' latest
    for c in ("Customer_Name", "Sales_Channel", "Product_Family"):
        z[c] = z[c].fillna(pd.Series(z.set_index(KEY).index.map(meta[c]), index=z.index))
    return z


def insights(name: str) -> pd.DataFrame:
    """Insight tables by file name (e.g. 'leadlag.csv') or registry name."""
    return load(name.split(".")[0])


def elasticities() -> dict:
    return load("elasticities")


def macro() -> pd.DataFrame:
    return load("macro_clean")


def events() -> pd.DataFrame:
    return load("events")


def stockouts() -> pd.DataFrame:
    return load("stockouts_clean")


def stockouts_with_meta() -> pd.DataFrame:
    """Stockout records with family, customer and channel, so the shared filters apply."""
    s = stockouts().copy()
    s["Product_Family"] = s["SKU_ID"].map(sku_master().set_index("SKU_ID")["Product_Family"])
    meta = history().drop_duplicates(KEY, keep="last").set_index(KEY)[["Customer_Name", "Sales_Channel"]]
    return s.join(meta, on=KEY)


# ------------------------------------------------------------------ shared filters
@st.cache_data(show_spinner=False, max_entries=1)
def _filter_values(version: tuple) -> pd.DataFrame:
    """Only the distinct relationships needed by the cascading filters.

    Loading full history and forecast copies for each of five controls causes needless allocation on
    every page visit. Keep the same historical/customer relationships in a small cached projection.
    """
    return pd.concat([history()[FILTERS], forecast()[FILTERS]], ignore_index=True).drop_duplicates()


def _options(col: str) -> list[str]:
    base = _filter_values(version("panel", "train_clean", "forecast_detailed"))
    for c in FILTERS:  # cascade: earlier filters narrow later ones
        if c == col:
            break
        sel = st.session_state.get(f"f_{c}") or []
        if sel:
            base = base[base[c].isin(sel)]
    return sorted(base[col].dropna().unique())


PLACEHOLDER = {
    "Product_Family": "All families",
    "SKU_ID": "All SKUs",
    "Region": "All regions",
    "Sales_Channel": "All channels",
    "Customer_Name": "All customers",
}


def filter_bar() -> None:
    """One row of cascading filters shared by every page (state lives in session_state)."""
    cols = st.columns([1.25, 1, 1, 1, 1.15, 0.6], vertical_alignment="bottom")  # Reset fits at 150 % zoom
    for col, c in zip(cols, FILTERS):
        key = f"f_{c}"
        opts = _options(c)
        if key in st.session_state:
            st.session_state[key] = [v for v in st.session_state[key] if v in opts]
        col.multiselect(LABELS[c], opts, key=key, placeholder=PLACEHOLDER[c])
    # cleared in a callback: it runs before the next run draws the filters (a widget's value cannot be
    # changed after the widget is drawn in the same run)
    cols[-1].button("Reset", width="stretch", disabled=not any(active_filters().values()), on_click=reset_filters)


def reset_filters() -> None:
    for c in FILTERS:
        st.session_state[f"f_{c}"] = []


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
        return "All SKUs and regions"
    return " · ".join(f"{k}: {', '.join(v[:3])}{' +' + str(len(v) - 3) if len(v) > 3 else ''}" for k, v in act.items())
