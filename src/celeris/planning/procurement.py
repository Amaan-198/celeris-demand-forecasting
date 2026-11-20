"""Procurement plan: how many units to buy per SKU and month to a chosen service level, and
when to release the order given a supplier lead time.

Regions and customers are pooled per SKU (one purchase), so the buffer comes from the error
of SKU x month forecasts in the backtest, not from summing row-level P90s (far too wide).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

LEVELS = (0.5, 0.8, 0.9, 0.95)


def ratio_quantiles(bt: pd.DataFrame, levels=LEVELS, n_bins: int = 5) -> pd.DataFrame:
    """Quantiles of actual / forecast at SKU x month level by forecast size bin.
    Column ``upper`` is the largest forecast in each bin."""
    a = bt.groupby(["origin", "Date", "SKU_ID"])[["truth", "pred"]].sum()
    a = a[a["pred"] > 0.5]
    a["bin"] = pd.qcut(a["pred"], n_bins, labels=False, duplicates="drop")
    q = (a["truth"] / a["pred"]).groupby(a["bin"]).quantile(list(levels)).unstack()
    q["upper"] = a.groupby("bin")["pred"].max()
    return q


def plan(forecast: pd.DataFrame, q: pd.DataFrame, level: float, lead: int) -> pd.DataFrame:
    """Per SKU x delivery month: expected demand, planned units, buffer, release month, value."""
    s = (
        forecast.groupby(["SKU_ID", "Product_Family", "Date"])
        .agg(P50=("P50", "sum"), revenue=("Revenue_Forecast_USD", "sum"))
        .reset_index()
    )
    b = np.searchsorted(q["upper"].to_numpy()[:-1], s["P50"].to_numpy())
    s["plan"] = np.where(s["P50"] > 0.5, s["P50"] * q[level].to_numpy()[b], 0.0)
    s["buffer"] = s["plan"] - s["P50"]
    s["release"] = (pd.PeriodIndex(s["Date"], freq="M") - lead).astype(str)
    price = (s["revenue"] / s["P50"].where(s["P50"] > 0)).groupby(s["SKU_ID"]).transform("median")
    s["plan_value"] = s["plan"] * price.fillna(0)
    return s


def multiplier_text(q: pd.DataFrame, level: float) -> str:
    """'up to 131 units: x1.53, ..., larger: x1.28' for the chosen level."""
    parts = [f"up to {u:,.0f} units: ×{v:.2f}" for u, v in zip(q["upper"][:-1], q[level][:-1])]
    return ", ".join(parts + [f"larger: ×{q[level].iloc[-1]:.2f}"])
