"""What-if scenarios on the point forecast.

Indicator shocks use each family's year-over-year sensitivity at its strongest 0-6 month lead.
Those sensitivities are not stable (the 2019-22 half is dominated by the 2020-21 swing), so a
shock is evaluated with the estimates from each half of history and reported as a range.
A link whose sign contradicts economics (e.g. demand rising as PMI falls) is a spurious
correlation within a short sample and counts as no effect.
The EV adoption index and price increases use the forecast model's own fitted effects.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

LEVEL = {"Auto_Production_YoY_Pct"}  # growth rates: the shock is a difference, not a ratio
MIN_CORR = 0.3  # weaker links are treated as no effect
# Economically expected direction of the demand response. Indicators without a clear prior
# (raw material cost, fuel price) accept either sign.
EXPECTED_SIGN = {
    "ISM_Manufacturing_PMI": 1,
    "Auto_Production_YoY_Pct": 1,
    "New_Vehicle_Orders_Index": 1,
    "Industrial_Util_Rate_Pct": 1,
    "Vehicle_Inventory_Days": -1,  # full dealer lots: OEMs cut production and parts orders
}


def implausible(el: dict, indicator: str) -> list[str]:
    """Families whose link to ``indicator`` (strong enough to count) has the wrong sign."""
    sign = EXPECTED_SIGN.get(indicator)
    out = []
    for fam, d in el.items():
        c = d.get(indicator, {}).get("corr", 0.0)
        if sign and abs(c) >= MIN_CORR and np.sign(c) != sign:
            out.append(fam)
    return sorted(out)


def weak(el: dict, indicator: str) -> list[str]:
    """Families whose link to ``indicator`` is too weak to count (|r| below ``MIN_CORR``)."""
    return sorted(f for f, d in el.items() if abs(d.get(indicator, {}).get("corr", 0.0)) < MIN_CORR)


def indicator_log_effect(
    forecast: pd.DataFrame, el: dict, indicator: str, shock: float, base_level: float, start: str
) -> np.ndarray:
    """Log multiplier per forecast row for ``indicator`` moving by ``shock`` from ``start``,
    with one family-level elasticity table ``el`` ({family: {indicator: {lag, corr, slope}}})."""
    dx = shock if indicator in LEVEL else np.log((base_level + shock) / base_level)
    get = lambda fam, k, d: el.get(fam, {}).get(indicator, {}).get(k, d)  # noqa: E731
    fam = forecast["Product_Family"]
    slope = fam.map(lambda f: get(f, "slope", 0.0)).to_numpy(float)
    corr = fam.map(lambda f: get(f, "corr", 0.0)).to_numpy(float)
    lag = fam.map(lambda f: get(f, "lag", 0)).to_numpy(int)
    since = (pd.PeriodIndex(forecast["Date"], freq="M") - pd.Period(start, "M")).map(lambda x: x.n).to_numpy()
    sign = EXPECTED_SIGN.get(indicator)
    plausible = np.ones(len(corr), bool) if sign is None else np.sign(corr) == sign
    return np.where((since >= lag) & (np.abs(corr) >= MIN_CORR) & plausible, slope * dx, 0.0)


def ev_log_effect(forecast: pd.DataFrame, coef: dict, shock: float, start: str) -> np.ndarray:
    """EV adoption index shock with the model's per-point coefficients by powertrain."""
    since = (pd.PeriodIndex(forecast["Date"], freq="M") - pd.Period(start, "M")).map(lambda x: x.n).to_numpy()
    eff = forecast["Powertrain"].map(lambda p: coef.get(p, 0.0) * shock).to_numpy(float)
    return np.where(since >= 0, eff, 0.0)


def price_log_effect(
    forecast: pd.DataFrame, prebuy: dict, increase: float, announced: float, january: str, min_pct: float = 0.0
) -> np.ndarray:
    """Pre-buying around a 1-January price increase of ``increase`` % instead of ``announced`` %.
    ``prebuy`` holds the learned log effect per percentage point for Nov, Dec, Jan, Feb; increases below
    ``min_pct`` trigger no pre-buying (the model's own rule), so only the part above it counts."""
    jan = pd.Period(january, "M")
    months = {str(jan - 2): "Nov", str(jan - 1): "Dec", str(jan): "Jan", str(jan + 1): "Feb"}

    def size(x: float) -> float:
        return x if x >= min_pct else 0.0

    d = size(increase) - size(announced)
    return forecast["Date"].map(lambda m: prebuy[months[m]] * d if m in months else 0.0).to_numpy(float)
