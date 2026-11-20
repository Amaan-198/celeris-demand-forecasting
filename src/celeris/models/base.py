"""The interface every forecasting model implements.

    model.fit(history, context)      # history = panel cut at the forecast origin
    model.predict(keys)              # keys: SKU_ID, Region, Date, t [, Customer_Name] -> np.ndarray
    model.info()                     # fitted effects for the model card (optional)
    model.knowledge_mask(keys)       # rows that used known-future information (optional)
    model.member_predictions()       # sub-model forecasts, for ensembles (optional)

The backtest, the final forecast and the ensemble only talk to this interface, so a new model is
one class plus one line in ``models/registry.py``.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Callable

import numpy as np
import pandas as pd


class Forecaster(ABC):
    name: str = "model"

    @abstractmethod
    def fit(self, hist: pd.DataFrame, ctx) -> "Forecaster":
        ...

    @abstractmethod
    def predict(self, keys: pd.DataFrame) -> np.ndarray:
        ...

    def info(self) -> dict:
        return {}

    def knowledge_mask(self, keys: pd.DataFrame) -> np.ndarray | None:
        return None

    def member_predictions(self) -> dict[str, np.ndarray]:
        return {}


class FunctionForecaster(Forecaster):
    """Adapter for simple benchmark functions ``fn(history, keys) -> np.ndarray``."""

    def __init__(self, name: str, fn: Callable[[pd.DataFrame, pd.DataFrame], np.ndarray]):
        self.name, self.fn = name, fn

    def fit(self, hist: pd.DataFrame, ctx) -> "FunctionForecaster":
        self.hist = hist
        return self

    def predict(self, keys: pd.DataFrame) -> np.ndarray:
        return np.asarray(self.fn(self.hist, keys), dtype=float)
