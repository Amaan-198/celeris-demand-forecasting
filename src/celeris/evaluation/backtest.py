"""Rolling-origin backtest with the test set's shape.

Origins sit in October (like the real forecast origin, 2026-10) and forecast the next 19 months.
Only information available at the origin is used: the panel is cut at the origin and the ordering
cycles are re-estimated on that cut (Viterbi is a smoother and would otherwise look ahead). The
truth is unconstrained demand: ``Requested_Units`` where a stockout is listed, otherwise the
cleaned order quantity. Missing rows are not scored.

A model is anything implementing ``models.base.Forecaster``; ``make_model`` must return a fresh,
unfitted instance (it is called once per origin).

Tuning protocol (``[backtest]`` in the settings): one origin is *locked* and scored only for the final
result. Experiments run on the *tuning* origins, whose scored months stop at ``tune_truth_end`` (the
locked origin), so no tuning decision ever sees a month of the locked origin's future.
"""

from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd

from ..data import panel as P

ORIGINS = ["2022-10", "2023-10", "2024-10", "2025-10"]
HORIZON = 19


def wape(y: np.ndarray, f: np.ndarray) -> float:
    return float(np.abs(np.asarray(y) - np.asarray(f)).sum() / max(np.abs(np.asarray(y)).sum(), 1e-9))


def bias(y: np.ndarray, f: np.ndarray) -> float:
    return float((np.asarray(f) - np.asarray(y)).sum() / max(np.abs(np.asarray(y)).sum(), 1e-9))


def truth(panel: pd.DataFrame) -> pd.Series:
    return panel["Requested_Units"].where(panel["stockout"], panel["y"])


def make_fold(panel: pd.DataFrame, origin: str, horizon: int = HORIZON, truth_end: str | None = None):
    """History cut at ``origin`` and the scored future rows. ``truth_end`` (YYYY-MM) caps the
    scored months, so tuning folds never score a month that belongs to the locked origin."""
    t0 = int(P.month_index([origin])[0])
    t_last = t0 + horizon
    if truth_end:
        t_last = min(t_last, int(P.month_index([truth_end])[0]))
        if t_last <= t0:
            raise ValueError(f"origin {origin} has no scored months before truth_end {truth_end}")
    # ordering cycles must be re-estimated on the truncated history (Viterbi looks ahead)
    hist = P.assign_regimes(panel[panel["t"] <= t0].sort_values(["SKU_ID", "Region", "t"]))
    alive = hist.groupby(["SKU_ID", "Region"])["t"].max()
    alive = alive[alive == t0].index
    fut = panel[(panel["t"] > t0) & (panel["t"] <= t_last)]
    fut = fut.set_index(["SKU_ID", "Region"]).loc[lambda d: d.index.isin(alive)].reset_index()
    fut = fut.assign(truth=truth(fut)).dropna(subset=["truth"])
    fut["h"] = fut["t"] - t0
    return hist, fut


def run(
    make_model: Callable,
    panel: pd.DataFrame,
    ctx,
    origins=ORIGINS,
    horizon: int = HORIZON,
    name: str = "model",
    verbose: bool = True,
    truth_end: str | None = None,
) -> pd.DataFrame:
    """Row-level results for all folds: origin, keys, truth, pred (+ pred_<member> for ensembles)."""
    out = []
    for o in origins:
        hist, fut = make_fold(panel, o, horizon, truth_end)
        keys = fut[["SKU_ID", "Region", "Date", "t"]].reset_index(drop=True)
        model = make_model().fit(hist, ctx)
        pred = np.clip(np.asarray(model.predict(keys), dtype=float), 0, None)
        res = fut[["SKU_ID", "Region", "Date", "t", "h", "Product_Family", "truth"]].copy()
        res["pred"] = pred
        for member, p in model.member_predictions().items():
            res[f"pred_{member}"] = p
        res["origin"] = o
        out.append(res)
        if verbose:
            print(
                f"  {name} @ {o}: WAPE {wape(res.truth, pred):.4f}  bias {bias(res.truth, pred):+.4f}  rows {len(res)}"
            )
    res = pd.concat(out, ignore_index=True)
    if verbose:
        print(f"  {name} overall WAPE {wape(res.truth, res.pred):.4f}")
    return res


def metrics(res: pd.DataFrame, col: str = "pred") -> dict:
    y, f = res["truth"].to_numpy(), res[col].to_numpy()
    return {
        "wape": wape(y, f),
        "bias": bias(y, f),
        "rows": int(len(res)),
        "by_origin": {
            o: {"wape": wape(d.truth, d[col]), "bias": bias(d.truth, d[col])} for o, d in res.groupby("origin")
        },
    }


def summary(res: pd.DataFrame, by: str | list[str], col: str = "pred") -> pd.DataFrame:
    g = res.groupby(by)
    return pd.DataFrame(
        {
            "wape": g.apply(lambda d: wape(d.truth, d[col])),
            "bias": g.apply(lambda d: bias(d.truth, d[col])),
            "volume": g["truth"].sum(),
        }
    )
