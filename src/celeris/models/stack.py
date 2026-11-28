"""Stacked forecaster (v2): global LightGBM that corrects the structural forecast.

The structural model and the plain global LightGBM make highly correlated errors (~0.93), so a fixed
blend gains little. Here the trees do not forecast demand from scratch: they learn the ratio between
what happened and what the structural model expected, from the situation at the forecast origin.

Training data (all from the history passed to ``fit``, so nothing after the origin is used):
for pseudo-origins o' (every ``stride`` months from ``first_origin``), the structural model is fitted
on the history cut at o' (ordering cycles re-estimated on that cut, as in the backtest) and forecasts
the following months up to the origin. Each row is (features at o', structural forecast, truth).

Target and loss: y / D, where D is the structural model's monthly demand (before rendering into
orders), with an L1 objective weighted by D, i.e. it minimises sum |y - D * f| = absolute error.
The features are those of the plain LightGBM (``ml.py``) plus the structural forecast itself:
the rendered order relative to D (months of demand the order collects: 0 off-cycle) and D relative
to the recent demand level.

Rows where the structural model used known-future information (customer events in the window,
launches without history, phase-out / after end of life, lost accounts) keep the structural forecast,
exactly as in the ensemble; they are also left out of training.
"""

from __future__ import annotations

from typing import Callable

import lightgbm as lgb
import numpy as np
import pandas as pd

from ..data import panel as P
from .base import Forecaster
from .ml import CATS, KEY, LGBMForecaster

STRUCT_FEATURES = ["s_order_ratio", "s_level_ratio", "s_log_demand"]


class StackForecaster(LGBMForecaster):
    name = "stack"

    def __init__(self, make_structural: Callable[[], Forecaster], min_targets: int = 3, **lgbm_kwargs):
        super().__init__(**lgbm_kwargs)
        self.make_structural = make_structural
        self.min_targets = min_targets  # pseudo-origins need at least this many target months

    # ------------------------------------------------------------------ helpers
    def _structural_rows(self, hist: pd.DataFrame, ctx, o: int, t_last: int, sids: np.ndarray):
        """Structural forecast at pseudo-origin ``o`` for series ``sids`` and months o+1..t_last."""
        cut = P.assign_regimes(hist[hist["t"] <= o].sort_values([*KEY, "t"]))
        model = self.make_structural().fit(cut, ctx)
        ser = self.M["ser"].iloc[sids]
        months = np.arange(o + 1, t_last + 1)
        keys = pd.DataFrame(
            {
                "SKU_ID": np.repeat(ser["SKU_ID"].to_numpy(), len(months)),
                "Region": np.repeat(ser["Region"].to_numpy(), len(months)),
                "t": np.tile(months, len(ser)),
            }
        )
        keys["Date"] = P.index_to_month(keys["t"].to_numpy())
        s_pred = np.clip(np.asarray(model.predict(keys), dtype=float), 0, None)
        d_pred = np.asarray(model.latent_forecast, dtype=float)
        known = np.asarray(model.knowledge_mask(keys), dtype=bool)
        return np.repeat(sids, len(months)), keys["t"].to_numpy(), s_pred, d_pred, known

    def _struct_features(self, s_idx, o, s_pred, d_pred) -> pd.DataFrame:
        lvl = self.M["lvl"][s_idx, o]
        with np.errstate(divide="ignore", invalid="ignore"):
            return pd.DataFrame(
                {
                    "s_order_ratio": np.where(d_pred > 0, s_pred / d_pred, np.nan),
                    "s_level_ratio": np.where(lvl > 0, d_pred / lvl, np.nan),
                    "s_log_demand": np.log(np.where(d_pred > 0, d_pred, np.nan)),
                }
            )

    # ------------------------------------------------------------------ fit / predict
    def fit(self, hist: pd.DataFrame, ctx) -> "StackForecaster":
        self.events, self.sku = ctx.events, ctx.sku
        self.macro = ctx.macro.assign(t=P.month_index(ctx.macro["Date"])).set_index("t")
        self.M = M = self._prepare(hist)
        t0 = M["t0"]
        self.categories = {c: sorted(M["ser"][c].dropna().unique()) for c in CATS if c != "regime"}
        parts = []
        for o in range(self.first_origin, t0 - self.min_targets + 1, self.stride):
            alive = ~np.isnan(M["lvl"][:, o]) & (M["lvl"][:, o] > 0) & (M["reg"][:, o] >= 0)
            sids = np.flatnonzero(alive)
            if not len(sids):
                continue
            s_idx, tt, s_pred, d_pred, known = self._structural_rows(hist, ctx, o, min(o + self.horizon, t0), sids)
            y = M["tru"][s_idx, tt]
            ok = ~np.isnan(y) & ~known & (d_pred > 0)
            oo = np.full(ok.sum(), o)
            X = self._features(M, s_idx[ok], oo, tt[ok])
            X = pd.concat([X, self._struct_features(s_idx[ok], oo, s_pred[ok], d_pred[ok])], axis=1)
            parts.append((X, y[ok], d_pred[ok]))
        X = pd.concat([p[0] for p in parts], ignore_index=True)
        y = np.concatenate([p[1] for p in parts])
        d = np.concatenate([p[2] for p in parts])
        ds = lgb.Dataset(X, label=y / d, weight=d, categorical_feature=CATS, free_raw_data=False)
        seed0 = self.params["seed"]
        self.models = [
            lgb.train({**self.params, "seed": seed0 + i}, ds, num_boost_round=self.num_rounds)
            for i in range(self.n_seeds)
        ]
        self.model = self.models[0]
        self.n_train = len(y)
        # the structural model on the full history: the base forecast at the real origin
        self.structural = self.make_structural().fit(hist, ctx)
        return self

    def predict(self, keys: pd.DataFrame) -> np.ndarray:
        M, t0 = self.M, self.M["t0"]
        s_pred = np.clip(np.asarray(self.structural.predict(keys), dtype=float), 0, None)
        d_pred = np.asarray(self.structural.latent_forecast, dtype=float)
        known = np.asarray(self.structural.knowledge_mask(keys), dtype=bool)
        self._known = known
        pred = s_pred.copy()
        k_idx = M["sid"].reindex(pd.MultiIndex.from_frame(keys[KEY])).to_numpy()
        lv = np.full(len(keys), np.nan)
        has = ~np.isnan(k_idx)
        lv[has] = M["lvl"][k_idx[has].astype(int), t0]
        reg = np.full(len(keys), -1)
        reg[has] = M["reg"][k_idx[has].astype(int), t0]
        use = has & ~known & (d_pred > 0) & (lv > 0) & (reg >= 0)
        if use.any():
            si = k_idx[use].astype(int)
            oo = np.full(use.sum(), t0)
            X = self._features(M, si, oo, keys["t"].to_numpy()[use])
            X = pd.concat([X, self._struct_features(si, oo, s_pred[use], d_pred[use])], axis=1)
            f = np.clip(np.mean([m.predict(X) for m in self.models], axis=0), 0, None)
            pred[use] = d_pred[use] * f
        self._s_pred = s_pred
        return pred

    def knowledge_mask(self, keys: pd.DataFrame) -> np.ndarray:
        return self._known

    def member_predictions(self) -> dict[str, np.ndarray]:
        return {"structural": self._s_pred}

    def info(self) -> dict:
        out = super().info()
        out["structural"] = self.structural.info()
        return out
