"""Weighted blend of member models.

Where the first (anchor) member reports known-future information for a row - a customer event in
the window, a launch without history, a phase-out, a lost account - the anchor's forecast is kept,
because the other members cannot see those events. The same rule runs in the backtest and in the
final forecast.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .base import Forecaster


class Ensemble(Forecaster):
    name = "ensemble"

    def __init__(self, members: list[Forecaster], weights: list[float],
                 keep_anchor_where_known: bool = True):
        if len(members) != len(weights):
            raise ValueError("ensemble: one weight per member")
        total = float(sum(weights))
        self.members, self.weights = members, [w / total for w in weights]
        self.keep = keep_anchor_where_known

    def fit(self, hist: pd.DataFrame, ctx) -> "Ensemble":
        for m in self.members:
            m.fit(hist, ctx)
        return self

    def predict(self, keys: pd.DataFrame) -> np.ndarray:
        self._preds = {m.name: np.clip(m.predict(keys), 0, None) for m in self.members}
        out = sum(w * self._preds[m.name] for m, w in zip(self.members, self.weights))
        anchor = self.members[0]
        mask = anchor.knowledge_mask(keys) if self.keep else None
        self._mask = mask
        if mask is not None:
            out = np.where(mask, self._preds[anchor.name], out)
        return out

    def knowledge_mask(self, keys: pd.DataFrame) -> np.ndarray | None:
        return self._mask

    def member_predictions(self) -> dict[str, np.ndarray]:
        return dict(self._preds)

    def info(self) -> dict:
        return {"weights": {m.name: w for m, w in zip(self.members, self.weights)},
                "keep_anchor_where_known": self.keep,
                "members": {m.name: m.info() for m in self.members}}
