"""Rolling-origin backtest with the test set's shape.

Origins sit in October (like the real forecast origin, 2026-10) and forecast the next
19 months. The truth is unconstrained demand: ``Requested_Units`` where a stockout is
listed, otherwise the cleaned order quantity. Missing rows are not scored.

A forecaster is ``fn(history: pd.DataFrame, keys: pd.DataFrame) -> np.ndarray`` where
``history`` is the panel cut at the origin and ``keys`` holds ``SKU_ID, Region, Date, t``
rows to predict (aligned with the returned array).
"""
from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd

from . import panel as P

ORIGINS = ["2022-10", "2023-10", "2024-10", "2025-10"]
HORIZON = 19

Forecaster = Callable[[pd.DataFrame, pd.DataFrame], np.ndarray]


def wape(y: np.ndarray, f: np.ndarray) -> float:
    return float(np.abs(y - f).sum() / max(np.abs(y).sum(), 1e-9))


def bias(y: np.ndarray, f: np.ndarray) -> float:
    return float((f - y).sum() / max(np.abs(y).sum(), 1e-9))


def truth(panel: pd.DataFrame) -> pd.Series:
    return panel["Requested_Units"].where(panel["stockout"], panel["y"])


def make_fold(panel: pd.DataFrame, origin: str, horizon: int = HORIZON):
    t0 = int(P.month_index([origin])[0])
    # regimes must be re-estimated on the truncated history (Viterbi looks ahead)
    hist = P.assign_regimes(panel[panel["t"] <= t0].sort_values(["SKU_ID", "Region", "t"]))
    # stockout information is only known up to the origin as well
    alive = hist.groupby(["SKU_ID", "Region"])["t"].max()
    alive = alive[alive == t0].index
    fut = panel[(panel["t"] > t0) & (panel["t"] <= t0 + horizon)]
    fut = fut.set_index(["SKU_ID", "Region"]).loc[lambda d: d.index.isin(alive)].reset_index()
    fut = fut.assign(truth=truth(fut)).dropna(subset=["truth"])
    fut["h"] = fut["t"] - t0
    return hist, fut


def run(fn: Forecaster, panel: pd.DataFrame, origins=ORIGINS, name: str = "model",
        verbose: bool = True) -> pd.DataFrame:
    """Return row-level predictions for all folds (columns: origin, keys, truth, pred)."""
    out = []
    for o in origins:
        hist, fut = make_fold(panel, o)
        keys = fut[["SKU_ID", "Region", "Date", "t"]].reset_index(drop=True)
        pred = np.clip(np.asarray(fn(hist, keys), dtype=float), 0, None)
        res = fut[["SKU_ID", "Region", "Date", "t", "h", "Product_Family", "truth"]].copy()
        res["pred"] = pred
        res["origin"] = o
        out.append(res)
        if verbose:
            print(f"  {name} @ {o}: WAPE {wape(res.truth.values, pred):.4f}  "
                  f"bias {bias(res.truth.values, pred):+.4f}  rows {len(res)}")
    res = pd.concat(out, ignore_index=True)
    if verbose:
        print(f"  {name} overall WAPE {wape(res.truth.values, res.pred.values):.4f}")
    return res


def summary(res: pd.DataFrame, by: str | list[str]) -> pd.DataFrame:
    g = res.groupby(by)
    return pd.DataFrame({
        "wape": g.apply(lambda d: wape(d.truth.values, d.pred.values)),
        "bias": g.apply(lambda d: bias(d.truth.values, d.pred.values)),
        "volume": g["truth"].sum(),
    })
