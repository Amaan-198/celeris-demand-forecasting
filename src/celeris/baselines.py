"""Simple benchmark forecasters (backtest-compatible)."""
from __future__ import annotations

import numpy as np
import pandas as pd


def seasonal_naive(hist: pd.DataFrame, keys: pd.DataFrame) -> np.ndarray:
    """Value of the same calendar month in the last 12 months (keeps cycle phase,
    because every ordering period divides 12)."""
    t0 = hist["t"].max()
    last = hist[hist["t"] > t0 - 12][["SKU_ID", "Region", "t", "y"]].copy()
    last["moy"] = last["t"] % 12
    last = last.groupby(["SKU_ID", "Region", "moy"])["y"].mean()
    k = keys.assign(moy=keys["t"] % 12)
    f = k.join(last.rename("f"), on=["SKU_ID", "Region", "moy"])["f"]
    mean12 = hist[hist["t"] > t0 - 12].groupby(["SKU_ID", "Region"])["y"].mean()
    fb = keys.join(mean12.rename("fb"), on=["SKU_ID", "Region"])["fb"]
    return f.fillna(fb).fillna(0).to_numpy()


def flat_mean(window: int = 12):
    def fn(hist: pd.DataFrame, keys: pd.DataFrame) -> np.ndarray:
        t0 = hist["t"].max()
        m = hist[hist["t"] > t0 - window].groupby(["SKU_ID", "Region"])["y"].mean()
        return keys.join(m.rename("f"), on=["SKU_ID", "Region"])["f"].fillna(0).to_numpy()
    fn.__name__ = f"flat_mean_{window}"
    return fn
