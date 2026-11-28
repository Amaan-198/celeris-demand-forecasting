"""Model names -> constructors. Adding a model = one entry here (and its class).

from celeris.models.registry import build
model = build("ensemble", settings)       # a fresh, unfitted Forecaster
"""

from __future__ import annotations

from typing import Callable

from . import baselines as BL
from .base import Forecaster, FunctionForecaster
from .ensemble import Ensemble
from .ml import LGBMForecaster
from .stack import StackForecaster
from .structural import StructuralForecaster


def _ensemble(s) -> Forecaster:
    e = s.section("ensemble")
    return Ensemble([build(m, s) for m in e["members"]], e["weights"], e.get("keep_structural_where_known", True))


BUILDERS: dict[str, Callable] = {
    "structural": lambda s: StructuralForecaster(s.structural_params(), s.driver_config()),
    "lgbm": lambda s: LGBMForecaster(horizon=s.horizon, **s.section("lgbm")),
    "stack": lambda s: StackForecaster(
        make_structural=lambda: StructuralForecaster(s.structural_params(), s.driver_config()),
        horizon=s.horizon,
        **s.section("stack"),
    ),
    "ensemble": _ensemble,
    "seasonal_naive": lambda s: FunctionForecaster("seasonal_naive", BL.seasonal_naive),
    "flat_mean_12": lambda s: FunctionForecaster("flat_mean_12", BL.flat_mean(12)),
    "croston": lambda s: FunctionForecaster("croston", BL.croston("croston")),
    "sba": lambda s: FunctionForecaster("sba", BL.croston("sba")),
    "tsb": lambda s: FunctionForecaster("tsb", BL.croston("tsb")),
}


def build(name: str, settings) -> Forecaster:
    if name not in BUILDERS:
        raise KeyError(f"unknown model '{name}'. Available: {', '.join(BUILDERS)}")
    m = BUILDERS[name](settings)
    m.name = name
    return m
