"""Prediction intervals (P10 / P50 / P90) from rolling-origin backtest errors.

The point forecast is optimised for WAPE (an approximate median). Interval bounds scale the
point forecast by empirical quantiles of ``truth / forecast`` measured in the backtest,
binned by forecast size (small forecasts are relatively noisier and more right-skewed;
the horizon barely matters). Rows forecast as zero (off-cycle, shutdown, lost, after EOL)
get a zero interval: in the backtest only ~2% of them had any demand.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

QUANTILES = (0.1, 0.5, 0.9)


@dataclass
class IntervalModel:
    edges: np.ndarray            # forecast-size bin edges (inner)
    q: np.ndarray                # (n_bins, 3) ratio quantiles

    @classmethod
    def fit(cls, bt: pd.DataFrame, n_bins: int = 5) -> "IntervalModel":
        b = bt[bt["pred"] > 0.5]
        ratio = (b["truth"] / b["pred"]).to_numpy()
        edges = np.quantile(b["pred"], np.linspace(0, 1, n_bins + 1)[1:-1])
        bins = np.searchsorted(edges, b["pred"].to_numpy())
        q = np.array([np.quantile(ratio[bins == i], QUANTILES) for i in range(n_bins)])
        return cls(edges, q)

    def apply(self, pred: np.ndarray) -> pd.DataFrame:
        pred = np.asarray(pred, dtype=float)
        r = self.q[np.searchsorted(self.edges, pred)]
        pos = pred > 0.5
        return pd.DataFrame({"P10": np.where(pos, pred * r[:, 0], 0.0),
                             "P50": pred,
                             "P90": np.where(pos, pred * r[:, 2], 0.0)})

    def coverage(self, bt: pd.DataFrame) -> dict:
        iv = self.apply(bt["pred"].to_numpy())
        y = bt["truth"].to_numpy()
        return {"below_P10": float((y < iv["P10"]).mean()),
                "above_P90": float((y > iv["P90"]).mean()),
                "inside_P10_P90": float(((y >= iv["P10"]) & (y <= iv["P90"])).mean())}

    def table(self) -> pd.DataFrame:
        lo = np.r_[0, self.edges]
        hi = np.r_[self.edges, np.inf]
        return pd.DataFrame({"pred_from": lo, "pred_to": hi, "q10": self.q[:, 0],
                             "q50": self.q[:, 1], "q90": self.q[:, 2]})
