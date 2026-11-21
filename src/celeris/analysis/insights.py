"""Features & drivers workstream: feature table, intermittency, macro lead/lag, stability, EV.

Outputs (``outputs/insights``)
------------------------------
feature_table.parquet   per series-month: calendar, lags, rolling stats, cycle, class
intermittency.csv       per series: ADI, CV^2, Syntetos-Boylan class, ordering regime
family_index.csv        monthly demand index per product family (log, deseasonalised)
leadlag.csv             corr(family index YoY change, indicator YoY change lagged L), L=0..12
leadlag_mom.csv         same with month-over-month changes, 2022+ (post-COVID, stricter)
leadlag_stability.csv   best lag / corr per family x indicator in 2019-22 vs 2023-26
ev_shift.csv            demand share and index by powertrain per year
ev_index.csv            monthly EV / ICE demand relative to Universal vs the EV adoption index
elasticities.json       per-family response to each indicator at its best 0-6 month lead,
                        full history and each half (what-if ranges)

Why year-over-year changes: demand and most indicators trend; correlating levels finds
spurious relationships. 12-month log changes remove both trend and seasonality.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from ..data import panel as P
from ..models import baselines as BL

KEY = ["SKU_ID", "Region"]
INDICATORS = [
    "ISM_Manufacturing_PMI",
    "Auto_Production_YoY_Pct",
    "Vehicle_Inventory_Days",
    "Raw_Material_Cost_Index",
    "New_Vehicle_Orders_Index",
    "Industrial_Util_Rate_Pct",
    "Fuel_Price_Index",
    "EV_Adoption_Index",
]
LEVEL_IND = {"Auto_Production_YoY_Pct"}  # already a growth rate: use 12-month difference
PERIODS = {"2019-2022": ("2019-01", "2022-12"), "2023-2026": ("2023-01", "2026-10")}
# Leads considered a real link. On 12-month changes a lag near 12 mirrors last year's change
# (base effect, e.g. the 2020 collapse echoing in 2021), so the best-lag search stops at 6.
MAX_LEAD = 6


def feature_table(panel: pd.DataFrame) -> pd.DataFrame:
    p = panel.sort_values([*KEY, "t"]).copy()
    p["demand"] = p["Requested_Units"].where(p["stockout"], p["y"])
    g = p.groupby(KEY)["demand"]
    p["month"] = p["t"] % 12 + 1
    p["quarter"] = (p["month"] - 1) // 3 + 1
    p["year"] = 2019 + p["t"] // 12
    for lag in (1, 2, 3, 12):
        p[f"lag_{lag}"] = g.shift(lag)
    for w in (3, 6, 12):
        p[f"roll_mean_{w}"] = g.transform(lambda s: s.shift(1).rolling(w, min_periods=1).mean())
    p["roll_std_12"] = g.transform(lambda s: s.shift(1).rolling(12, min_periods=3).std())
    p["zero_share_12"] = (
        (p["demand"] == 0)
        .astype(float)
        .where(p["demand"].notna())
        .groupby([p["SKU_ID"], p["Region"]])
        .transform(lambda s: s.shift(1).rolling(12, min_periods=3).mean())
    )
    p["months_since_order"] = p.groupby(KEY)["demand"].transform(
        lambda s: s.gt(0).cumsum().pipe(lambda c: c.groupby(c).cumcount())
    )
    cols = [
        "Date",
        *KEY,
        "Customer_Name",
        "Sales_Channel",
        "Product_Family",
        "demand",
        "y",
        "stockout",
        "regime",
        "on",
        "month",
        "quarter",
        "year",
        "lag_1",
        "lag_2",
        "lag_3",
        "lag_12",
        "roll_mean_3",
        "roll_mean_6",
        "roll_mean_12",
        "roll_std_12",
        "zero_share_12",
        "months_since_order",
    ]
    return p[cols]


def intermittency(panel: pd.DataFrame) -> pd.DataFrame:
    p = panel[panel["t"] > panel["t"].max() - 36]
    y = p["Requested_Units"].where(p["stockout"], p["y"])
    rows = []
    for k, v in y.groupby([p["SKU_ID"], p["Region"]]):
        a = v.to_numpy(dtype=float)
        a = a[~np.isnan(a)]
        nz = a[a > 0]
        adi = len(a) / len(nz) if len(nz) else np.inf
        cv2 = (nz.std() / nz.mean()) ** 2 if len(nz) > 1 else np.nan
        rows.append((*k, adi, cv2, BL.intermittency_class(a)))
    out = pd.DataFrame(rows, columns=[*KEY, "ADI", "CV2", "sbc_class"])
    reg = panel[panel["t"] == panel["t"].max()].set_index(KEY)["regime"]
    return out.join(reg, on=KEY)


def family_index(latent: pd.DataFrame, panel: pd.DataFrame) -> pd.DataFrame:
    """log latent demand relative to each series' mean, averaged by family x month,
    month-of-year effect removed (pre-2020 and 2020 included; COVID visible)."""
    fam = panel.groupby("SKU_ID")["Product_Family"].first()
    d = latent[latent["latent"] > 0].copy()
    d["Product_Family"] = d["SKU_ID"].map(fam)
    d["ly"] = np.log(d["latent"])
    d["r"] = d["ly"] - d.groupby(KEY)["ly"].transform("mean")
    idx = d.groupby(["Product_Family", "t"])["r"].mean().unstack(0)
    idx = idx - idx.groupby(idx.index % 12).transform("mean")
    idx.index = P.index_to_month(idx.index.to_numpy())
    return idx


def leadlag(
    idx: pd.DataFrame, macro: pd.DataFrame, max_lag: int = 12, period: tuple[str, str] | None = None, mode: str = "yoy"
) -> pd.DataFrame:
    """mode 'yoy': 12-month changes (captures the big cycles, COVID-dominated);
    mode 'mom': 1-month changes (tests month-to-month lead/lag; stricter)."""
    m = macro.set_index("Date")[INDICATORS]
    d = 12 if mode == "yoy" else 1
    rows = []
    for fam in idx.columns:
        y = idx[fam] - idx[fam].shift(d)  # index is already in logs
        for ind in INDICATORS:
            x = m[ind] - m[ind].shift(d) if ind in LEVEL_IND else np.log(m[ind]).diff(d)
            for lag in range(max_lag + 1):
                xl = x.shift(lag).reindex(y.index)
                ok = y.notna() & xl.notna()
                if period:
                    ok &= (y.index >= period[0]) & (y.index <= period[1])
                if ok.sum() < 18:
                    continue
                c = np.corrcoef(y[ok], xl[ok])[0, 1]
                b = np.polyfit(xl[ok], y[ok], 1)[0]
                rows.append((fam, ind, lag, c, b, int(ok.sum())))
    return pd.DataFrame(rows, columns=["Product_Family", "indicator", "lag", "corr", "slope", "n"])


def best_lags(ll: pd.DataFrame, max_lag: int = MAX_LEAD) -> pd.DataFrame:
    ll = ll[ll["lag"] <= max_lag]
    i = ll.groupby(["Product_Family", "indicator"])["corr"].apply(lambda s: s.abs().idxmax())
    return ll.loc[i.values].reset_index(drop=True)


def ev_shift(panel: pd.DataFrame, macro: pd.DataFrame) -> pd.DataFrame:
    p = panel.assign(demand=panel["Requested_Units"].where(panel["stockout"], panel["y"]), year=2019 + panel["t"] // 12)
    a = p.groupby(["year", "Powertrain_Application"])["demand"].sum().unstack()
    share = a.div(a.sum(1), axis=0).add_suffix("_share")
    evi = macro.assign(year=macro["Year"]).groupby("year")["EV_Adoption_Index"].mean()
    return pd.concat([a.add_suffix("_units"), share, evi], axis=1).reset_index()


def ev_index(latent: pd.DataFrame, panel: pd.DataFrame, macro: pd.DataFrame) -> pd.DataFrame:
    """Monthly log demand index of EV and ICE parts relative to Universal parts (series levels
    removed), next to the EV adoption index. 2021+ (after the COVID swing)."""
    pt = panel.groupby("SKU_ID")["Powertrain_Application"].first()
    d = latent[latent["latent"] > 0].copy()
    d["pt"] = d["SKU_ID"].map(pt)
    d["ly"] = np.log(d["latent"])
    d["r"] = d["ly"] - d.groupby(KEY)["ly"].transform("mean")
    idx = d.groupby(["pt", "t"])["r"].mean().unstack(0)
    out = pd.DataFrame(
        {"EV_vs_Universal": idx["EV"] - idx["Universal"], "ICE_vs_Universal": idx["ICE"] - idx["Universal"]}
    )
    out = out[out.index >= 24]
    out["Date"] = P.index_to_month(out.index.to_numpy())
    return out.merge(macro[["Date", "EV_Adoption_Index"]], on="Date")


def build(panel: pd.DataFrame, latent: pd.DataFrame, macro: pd.DataFrame, out_dir) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    feature_table(panel).to_parquet(out_dir / "feature_table.parquet", index=False)
    ic = intermittency(panel)
    ic.to_csv(out_dir / "intermittency.csv", index=False)
    idx = family_index(latent, panel)
    idx.to_csv(out_dir / "family_index.csv")
    ll = leadlag(idx, macro)
    ll.to_csv(out_dir / "leadlag.csv", index=False)
    mom = leadlag(idx, macro, max_lag=9, period=("2022-01", "2026-10"), mode="mom")
    mom.to_csv(out_dir / "leadlag_mom.csv", index=False)
    stab = []
    for name, per in PERIODS.items():
        stab.append(best_lags(leadlag(idx, macro, period=per)).assign(period=name))  # leads 0-6
    stab = pd.concat(stab)
    stab.to_csv(out_dir / "leadlag_stability.csv", index=False)
    ev = ev_shift(panel, macro)
    ev.to_csv(out_dir / "ev_shift.csv", index=False)
    ev_index(latent, panel, macro).to_csv(out_dir / "ev_index.csv", index=False)

    # scenario elasticities: leads of 0-6 months only. On 12-month changes, lags near 12 mirror
    # the previous year (base effect) and produce spurious negative links. Estimated on the full
    # history and on each half, because the halves disagree (the 2020-21 swing dominates the
    # first): scenarios report the two halves as a range rather than one number.
    def elastic(lagged: pd.DataFrame) -> dict:
        b = best_lags(lagged)
        return {
            f: {
                r.indicator: {"lag": int(r.lag), "corr": float(r.corr), "slope": float(r.slope)} for r in g.itertuples()
            }
            for f, g in b.groupby("Product_Family")
        }

    el = {"full": elastic(ll)}
    for name, per in PERIODS.items():
        el[name] = elastic(leadlag(idx, macro, period=per))
    (out_dir / "elasticities.json").write_text(json.dumps(el, indent=2))
    bl = best_lags(ll)
    piv = stab.pivot_table(index=["Product_Family", "indicator"], columns="period", values=["lag", "corr"])
    return {"classes": ic["sbc_class"].value_counts().to_dict(), "best": bl, "stability": piv}
