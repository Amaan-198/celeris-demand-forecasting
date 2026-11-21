import numpy as np
import pandas as pd

from celeris.evaluation.intervals import IntervalModel, aggregate_band


def _bt(n: int = 400, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    pred = rng.uniform(1, 200, n)
    return pd.DataFrame({"pred": pred, "truth": pred * np.exp(rng.normal(0, 0.3, n)), "origin": "o", "Date": "d"})


def test_band_is_ordered_for_every_forecast_size():
    m = IntervalModel.fit(_bt())
    iv = m.apply(np.array([0.0, 0.1, 0.5, 0.6, 3.0, 50.0, 500.0]))
    assert (iv["P10"] <= iv["P50"]).all() and (iv["P50"] <= iv["P90"]).all()
    assert iv.loc[0, ["P10", "P50", "P90"]].tolist() == [0.0, 0.0, 0.0]  # zero forecast, zero band


def test_coverage_near_nominal_on_its_own_data():
    bt = _bt(4000)
    cov = IntervalModel.fit(bt).coverage(bt)
    assert 0.75 < cov["inside_P10_P90"] < 0.85


def test_aggregate_band_falls_back_without_history():
    out = aggregate_band(pd.DataFrame(columns=["origin", "Date", "truth", "pred"]), pd.DataFrame({"P50": [10.0]}))
    assert out["band_method"].iloc[0] == "sum of row quantiles"
