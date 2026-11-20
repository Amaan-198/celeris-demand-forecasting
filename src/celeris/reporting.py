"""Turn a fitted model's forecast into the delivered files.

* ``validate_submission``   - the competition contract: one non-negative integer per test row.
* ``detailed_forecast``     - P10/P50/P90, revenue and the flags that explain each row.
* ``model_card``            - fitted effects, ensemble weights, interval calibration.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .features.drivers import PRICE_INCREASE
from .models.base import Forecaster
from .models.ensemble import Ensemble
from .models.structural import StructuralForecaster


def structural_part(model: Forecaster) -> StructuralForecaster | None:
    """The structural model inside ``model`` (itself, or an ensemble member) - for explanations."""
    if isinstance(model, StructuralForecaster):
        return model
    if isinstance(model, Ensemble):
        return next((m for m in model.members if isinstance(m, StructuralForecaster)), None)
    return None


def validate_submission(sub: pd.DataFrame, test: pd.DataFrame) -> None:
    """Raise if the submission breaks the competition contract."""
    problems = []
    if list(sub.columns) != ["Date", "SKU_ID", "Region", "Units_Sold_Forecast"]:
        problems.append(f"columns {list(sub.columns)}")
    if len(sub) != len(test):
        problems.append(f"{len(sub)} rows, test.csv has {len(test)}")
    if (
        not sub[["Date", "SKU_ID", "Region"]]
        .reset_index(drop=True)
        .equals(test[["Date", "SKU_ID", "Region"]].reset_index(drop=True))
    ):
        problems.append("keys are not the test rows in the same order")
    v = sub["Units_Sold_Forecast"]
    if v.isna().any() or (v < 0).any() or not pd.api.types.is_integer_dtype(v):
        problems.append("forecast must be non-negative integers without blanks")
    if problems:
        raise ValueError("submission invalid: " + "; ".join(problems))


def list_prices(train_clean: pd.DataFrame, sku: pd.DataFrame, dates: pd.Series, skus: pd.Series) -> np.ndarray:
    """Latest list price per SKU, raised by the announced 1-January increases; launches without
    history take the price of the SKU they replace."""
    tr = train_clean[["Date", "SKU_ID", "Unit_Price_USD"]].dropna()
    last_year = tr.groupby("SKU_ID")["Date"].max().str[:4].astype(int)
    price = (
        tr[tr["Date"].str[:4].astype(int) == tr["SKU_ID"].map(last_year)].groupby("SKU_ID")["Unit_Price_USD"].median()
    )
    yr = dates.str[:4].astype(int).to_numpy()
    base = skus.map(last_year)
    base = base.fillna(skus.map(sku["Replaces_SKU"]).map(last_year)).fillna(yr.min()).astype(int).to_numpy()
    factor = np.ones(len(yr))
    for y in range(int(base.min()) + 1, int(yr.max()) + 1):
        factor *= np.where((y > base) & (y <= yr), 1 + PRICE_INCREASE.get(y, 0.0) / 100, 1.0)
    p = skus.map(price).fillna(skus.map(sku["Replaces_SKU"]).map(price))
    return (p.to_numpy() * factor).round(2)


def detailed_forecast(
    test: pd.DataFrame,
    keys: pd.DataFrame,
    pred: np.ndarray,
    model: Forecaster,
    intervals,
    ctx,
    train_clean: pd.DataFrame,
) -> pd.DataFrame:
    sku = ctx.sku
    det = (
        test[["Date", "SKU_ID", "Region", "Customer_Name", "Sales_Channel", "Product_Family", "Business_Unit"]]
        .copy()
        .reset_index(drop=True)
    )
    det["Powertrain"] = det["SKU_ID"].map(sku["Powertrain_Application"])
    iv = intervals.apply(pred)
    det[["P10", "P50", "P90"]] = iv[["P10", "P50", "P90"]].round(1).to_numpy()
    det["Units_Sold_Forecast"] = np.round(pred).astype(int)
    det["Unit_Price_USD"] = list_prices(train_clean, sku, det["Date"], det["SKU_ID"])
    det["Revenue_Forecast_USD"] = (det["Unit_Price_USD"] * pred).round(0)

    st = structural_part(model)
    k = pd.MultiIndex.from_frame(keys[["SKU_ID", "Region"]])
    eol = det["SKU_ID"].map(sku["EOL_Date"])
    det["after_eol"] = (eol.notna() & (det["Date"] > eol)).to_numpy()
    if st is not None:
        cal = st.calendar
        det["regime"] = cal["regime"].reindex(k).fillna("new").to_numpy()
        det["lost_account"] = cal["lost"].reindex(k).fillna(False).astype(bool).to_numpy()
        det["new_series"] = ~k.isin(cal.index)
        hol = st.holidays
        det["holiday_effect"] = (
            [float(np.exp(hol.log_effect(r, np.array([t]))[0])) for r, t in zip(keys["Region"], keys["t"])]
            if hol
            else 1.0
        )
        det["customer_event"] = [
            any(a <= t <= b for a, b in st.temp.get((c, r), []))
            for c, r, t in zip(keys["Customer_Name"], keys["Region"], keys["t"])
        ]
        det["latent_demand"] = np.round(st.latent_forecast, 1)  # monthly demand before re-rendering
    for name, p in model.member_predictions().items():
        det[name] = np.round(p, 1)
    mask = model.knowledge_mask(keys)
    if mask is not None:
        det["structural_only"] = mask
    return det


def model_card(model: Forecaster, intervals, coverage: dict, settings) -> dict:
    st = structural_part(model)
    card = dict(st.info()) if st is not None else {}
    card["model"] = model.name
    card["model_info"] = model.info()
    card["intervals"] = intervals.table().to_dict(orient="records")
    card["interval_coverage_out_of_sample"] = coverage
    card["settings_overrides"] = settings.overrides
    return card
