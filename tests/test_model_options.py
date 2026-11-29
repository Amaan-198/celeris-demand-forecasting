"""Model options: locked-origin protocol, market-entry ramp, SKU path pooling."""

import numpy as np
import pandas as pd
import pytest

from celeris import settings as SETTINGS
from celeris.data import panel as P
from celeris.evaluation import backtest as B
from celeris.models import structural as S


# --------------------------------------------------------------------------- protocol
def test_tuning_protocol_never_reaches_the_locked_window():
    origins, truth_end = SETTINGS.load().tuning_protocol()
    locked = SETTINGS.load().raw["backtest"]["locked_origin"]
    assert locked not in origins and truth_end <= locked
    assert all(o < truth_end for o in origins)


@pytest.mark.parametrize(
    "override",
    [
        'backtest.tune_origins=["2024-10", "2025-10"]',  # locked origin used for tuning
        'backtest.tune_truth_end="2026-10"',  # scoring past the locked origin
        'backtest.tune_origins=["2025-11"]',  # tuning origin inside the locked window
    ],
)
def test_tuning_protocol_rejects_leaks(override):
    with pytest.raises(ValueError, match="leaks"):
        SETTINGS.load(overrides=[override]).tuning_protocol()


def _toy_panel(n_months=30):
    rows = []
    for sku, reg in [("A-001", "Europe"), ("B-002", "India")]:
        for t in range(n_months):
            rows.append((sku, reg, t, 10.0 + t, False, np.nan))
    g = pd.DataFrame(rows, columns=["SKU_ID", "Region", "t", "y", "stockout", "Requested_Units"])
    g["Date"] = P.index_to_month(g["t"].to_numpy())
    return g


def test_make_fold_caps_scored_months():
    panel = _toy_panel()
    origin = P.index_to_month(20)
    _, fut = B.make_fold(panel, origin, horizon=19, truth_end=P.index_to_month(24))
    assert fut["t"].max() == 24 and fut["t"].min() == 21
    _, full = B.make_fold(panel, origin, horizon=19)
    assert full["t"].max() == 29  # end of the toy panel
    with pytest.raises(ValueError):
        B.make_fold(panel, origin, horizon=19, truth_end=origin)


# --------------------------------------------------------------------------- market entry
def test_market_entries_and_series_start():
    ev = pd.DataFrame(
        {
            "Event_Type": ["Market Entry", "Holiday"],
            "Scope_Type": ["Region", "Region"],
            "Scope_Value": ["Middle East & Africa", "Europe"],
            "Start_Month": ["2022-01", "2024-08"],
        }
    )
    entry = S.market_entries(ev)
    assert entry == {"Middle East & Africa": 36}
    launch = pd.Series({"OLD-001": -60, "NEW-001": 50})
    start = S.series_start(
        np.array(["OLD-001", "OLD-001", "NEW-001", "NEW-001", "UNK-001"]),
        np.array(["Middle East & Africa", "Europe", "Middle East & Africa", "Europe", "Europe"]),
        launch,
        entry,
    )
    # old SKU: MEA series starts at the market entry; elsewhere at its launch. New SKU: its launch.
    assert list(start[:4]) == [36, -60, 50, 50] and np.isnan(start[4])


# --------------------------------------------------------------------------- SKU path
def _with_params(**kw):
    m = S.StructuralForecaster(S.Params(**kw))
    return m


def test_sku_deviation_pools_regions_by_volume():
    m = _with_params(sku_half_life=3.0)
    age = np.array([0, 1, 2])
    w = np.ones(3)
    # region 1 sells 20% above its level, region 2 exactly at its level and twice the volume
    pooled = [("A", age, 1.2 * 100 * w, 100 * w, w), ("A", age, 200 * w, 200 * w, w)]
    dev = m._sku_deviation(pooled)
    assert np.isclose(dev["A"], np.log((120 + 200) / (100 + 200)))


def test_sku_deviation_recency_and_shrinkage():
    age = np.array([0, 12])
    w = np.ones(2)
    actual, implied = np.array([150.0, 50.0]), np.array([100.0, 100.0])
    recent = _with_params(sku_half_life=1.0)._sku_deviation([("A", age, actual, implied, w)])["A"]
    flat = _with_params(sku_half_life=1e9)._sku_deviation([("A", age, actual, implied, w)])["A"]
    assert recent > 0.3 and np.isclose(flat, 0.0, atol=1e-6)  # recent months dominate with a short half-life
    shrunk = _with_params(sku_half_life=1.0, sku_shrink=10.0)._sku_deviation([("A", age, actual, implied, w)])["A"]
    assert 0 < shrunk < recent


def test_model_options_default_off():
    p = S.Params()
    assert p.sku_half_life == 0.0 and p.sku_decay == 1.0 and p.sku_shrink == 0.0 and p.entry_ramp is False
