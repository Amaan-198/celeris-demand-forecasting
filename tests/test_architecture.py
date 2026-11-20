import tomllib

import numpy as np
import pandas as pd
import pytest

from celeris import artifacts as A
from celeris import reporting as R
from celeris import settings as SETTINGS
from celeris.models.base import Forecaster
from celeris.models.ensemble import Ensemble
from celeris.models.registry import BUILDERS, build


def test_settings_override_and_snapshot_roundtrip():
    s = SETTINGS.load(overrides=["structural.half_life=10", "forecast.model=structural",
                                 "ensemble.weights=[0.5, 0.5]"])
    assert s.structural_params().half_life == 10
    assert s.raw["forecast"]["model"] == "structural"
    assert s.raw["ensemble"]["weights"] == [0.5, 0.5]
    assert tomllib.loads(s.snapshot()) == s.raw


def test_settings_reject_unknown_key():
    with pytest.raises(KeyError, match="half_lif"):
        SETTINGS.load(overrides=["structural.half_lif=10"])


def test_registry_builds_every_model():
    s = SETTINGS.load()
    for name in BUILDERS:
        m = build(name, s)
        assert isinstance(m, Forecaster) and m.name == name


class _Const(Forecaster):
    def __init__(self, name, value, mask=None):
        self.name, self.value, self.mask = name, value, mask

    def fit(self, hist, ctx):
        return self

    def predict(self, keys):
        return np.full(len(keys), self.value, dtype=float)

    def knowledge_mask(self, keys):
        return self.mask


def test_ensemble_keeps_anchor_where_known():
    keys = pd.DataFrame({"t": range(4)})
    anchor = _Const("structural", 10.0, mask=np.array([False, True, False, True]))
    e = Ensemble([anchor, _Const("lgbm", 20.0)], [0.7, 0.3]).fit(None, None)
    out = e.predict(keys)
    assert np.allclose(out, [13.0, 10.0, 13.0, 10.0])
    assert set(e.member_predictions()) == {"structural", "lgbm"}


def test_validate_submission():
    test = pd.DataFrame({"Date": ["2026-11", "2026-12"], "SKU_ID": ["A-001"] * 2, "Region": ["Europe"] * 2})
    ok = test.assign(Units_Sold_Forecast=np.array([1, 0]))
    R.validate_submission(ok, test)
    with pytest.raises(ValueError, match="non-negative"):
        R.validate_submission(test.assign(Units_Sold_Forecast=[1.5, -1.0]), test)
    with pytest.raises(ValueError, match="rows"):
        R.validate_submission(ok.head(1), test)


def test_artifact_registry_names_and_errors():
    assert A.path("submission").name == "submission.csv"
    with pytest.raises(KeyError, match="unknown artifact"):
        A.get("no_such_thing")
