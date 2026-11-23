"""Global gradient-boosting forecaster (LightGBM), direct multi-horizon.

One model for all series and horizons. Training examples come from pseudo-origins o'
(every ``stride`` months from 2021-01 up to the fold origin) with targets o'+h <= origin,
so no information after the origin is used.

Target and loss
---------------
y = demand(o'+h) / level(o'), where level is the recency-weighted (half-life 12) mean of
de-lumped latent demand up to o'.  The model is trained with an L1 objective weighted by
level, i.e. it minimises sum |demand - level * prediction| = absolute error -> WAPE.

Features (all known at o')
--------------------------
level ratios (3/6/12/24-month means vs level), zero share and log-volatility (12m),
horizon, target month-of-year, ordering regime at o' and its projection to the target
month (on-cycle flag, months accumulated since the previous order, shutdown month),
holiday and pre-buy effects at the target month, EV adoption index (target and change),
product age / months to EOL, family, region, channel, customer, powertrain.
"""

from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd

from ..data import panel as P
from ..features.drivers import EVI, prebuy_features
from ..features.holidays import HolidayModel, holiday_table
from . import structural as S
from .base import Forecaster

KEY = ["SKU_ID", "Region"]
CATS = ["Product_Family", "Region", "Sales_Channel", "Customer_Name", "Powertrain_Application", "regime"]


def _rolling_mean(X: np.ndarray, w: int) -> np.ndarray:
    """Trailing mean over the last ``w`` columns ignoring NaN (NaN if none)."""
    v = np.nan_to_num(X)
    c = (~np.isnan(X)).astype(float)
    cs = np.cumsum(v, 1)
    cc = np.cumsum(c, 1)
    cs = np.concatenate([np.zeros((len(X), w)), cs], 1)
    cc = np.concatenate([np.zeros((len(X), w)), cc], 1)
    s = cs[:, w:] - cs[:, :-w]
    n = cc[:, w:] - cc[:, :-w]
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(n > 0, s / n, np.nan)


def _ewm_level(X: np.ndarray, half_life: float) -> np.ndarray:
    d = 0.5 ** (1 / half_life)
    num = np.zeros(len(X))
    den = np.zeros(len(X))
    out = np.full(X.shape, np.nan)
    for t in range(X.shape[1]):
        ok = ~np.isnan(X[:, t])
        num = d * num + np.where(ok, X[:, t], 0.0)
        den = d * den + ok
        with np.errstate(invalid="ignore", divide="ignore"):
            out[:, t] = np.where(den > 0, num / den, np.nan)
    return out


class LGBMForecaster(Forecaster):
    name = "lgbm"

    def __init__(
        self,
        stride: int = 2,
        first_origin: int = 24,
        horizon: int = 19,
        params: dict | None = None,
        num_rounds: int = 600,
        seed: int = 0,
        n_seeds: int = 1,
    ):
        self.stride, self.first_origin, self.horizon = stride, first_origin, horizon
        self.params = {
            "objective": "l1",
            "learning_rate": 0.04,
            "num_leaves": 63,
            "min_data_in_leaf": 300,
            "feature_fraction": 0.8,
            "bagging_fraction": 0.8,
            "bagging_freq": 1,
            "lambda_l2": 1.0,
            "verbose": -1,
            "num_threads": 0,
            "seed": seed,
            **(params or {}),
        }
        self.num_rounds = num_rounds
        self.n_seeds = max(1, int(n_seeds))  # models averaged (bagging/feature sampling differ by seed)

    # ------------------------------------------------------------------ matrices
    def _prepare(self, hist: pd.DataFrame):
        t0 = int(hist["t"].max())
        prm = S.Params()
        cal = S.calendars(hist, prm)
        hol = HolidayModel(holiday_table(self.events)).fit(hist, t0)
        L = S.delump(hist, cal, prm.carry, hol)
        ser = (
            hist.groupby(KEY, sort=True)
            .agg(
                t_first=("t", "min"),
                Customer_Name=("Customer_Name", "last"),
                Sales_Channel=("Sales_Channel", "last"),
                Product_Family=("Product_Family", "first"),
                Powertrain_Application=("Powertrain_Application", "first"),
            )
            .reset_index()
        )
        sid = pd.Series(np.arange(len(ser)), index=pd.MultiIndex.from_frame(ser[KEY]))
        N, T = len(ser), t0 + 1
        lat = np.full((N, T), np.nan)
        i = sid.reindex(pd.MultiIndex.from_frame(L[KEY])).to_numpy()
        lat[i, L["t"].to_numpy()] = L["latent"].to_numpy()
        tru = np.full((N, T), np.nan)
        i = sid.reindex(pd.MultiIndex.from_frame(hist[KEY])).to_numpy()
        tru[i, hist["t"].to_numpy()] = (hist["Requested_Units"].where(hist["stockout"], hist["y"])).to_numpy()
        reg = np.full((N, T), -1, dtype=np.int8)
        reg[i, hist["t"].to_numpy()] = pd.Categorical(hist["regime"], categories=P.STATES).codes
        lvl = _ewm_level(lat, 12)
        means = {w: _rolling_mean(lat, w) for w in (3, 6, 12, 24)}
        zero12 = _rolling_mean(np.where(np.isnan(tru), np.nan, (tru == 0).astype(float)), 12)
        llat = np.where(lat > 0, np.log(np.where(lat > 0, lat, 1)), np.nan)
        m1, m2 = _rolling_mean(llat, 12), _rolling_mean(llat**2, 12)
        vol12 = np.sqrt(np.clip(m2 - m1**2, 0, None))
        shut = np.zeros((N, 12), dtype=bool)
        for k, sh in cal["shut"].items():
            if k in sid.index:
                shut[sid[k], list(sh)] = True
        lost = cal["lost"].reindex(pd.MultiIndex.from_frame(ser[KEY])).fillna(False).to_numpy()
        launch = P.month_index(ser["SKU_ID"].map(self.sku["Launch_Date"]).fillna("2015-01"))
        eol = ser["SKU_ID"].map(self.sku["EOL_Date"])
        eol_t = np.where(eol.notna(), P.month_index(eol.fillna("2100-01")), 10_000)
        hol_tab = hol.dense
        return dict(
            t0=t0,
            ser=ser,
            sid=sid,
            lat=lat,
            tru=tru,
            reg=reg,
            lvl=lvl,
            means=means,
            zero12=zero12,
            vol12=vol12,
            shut=shut,
            lost=lost,
            launch=launch,
            eol_t=eol_t,
            hol=hol_tab,
        )

    def _features(self, M: dict, s_idx: np.ndarray, o: np.ndarray, Tt: np.ndarray) -> pd.DataFrame:
        ser = M["ser"].iloc[s_idx]
        lvl = M["lvl"][s_idx, o]
        st = M["reg"][s_idx, o]
        on_tab = P._on_table(int(Tt.max()) + 4)
        st0 = np.where(st < 0, 0, st)
        on_T = on_tab[st0, Tt]
        k = np.ones(len(Tt), dtype=int)
        for j in (1, 2, 3):
            prev_on = on_tab[st0, np.clip(Tt - j, 0, None)]
            k = np.where((k == j) & ~prev_on, j + 1, k)
        moy = Tt % 12
        f = {
            "h": Tt - o,
            "moy": moy,
            "log_level": np.log(lvl),
            "r3": M["means"][3][s_idx, o] / lvl,
            "r6": M["means"][6][s_idx, o] / lvl,
            "r12": M["means"][12][s_idx, o] / lvl,
            "r24": M["means"][24][s_idx, o] / lvl,
            "zero12": M["zero12"][s_idx, o],
            "vol12": M["vol12"][s_idx, o],
            "on_T": on_T.astype(int),
            "acc_T": k,
            "shut_T": M["shut"][s_idx, moy].astype(int),
            "hol_T": np.array([M["hol"][r][t] if r in M["hol"] else 0.0 for r, t in zip(ser["Region"], Tt)]),
            "evi_T": self.macro[EVI].reindex(Tt).to_numpy(),
            "evi_d": self.macro[EVI].reindex(Tt).to_numpy() - self.macro[EVI].reindex(o).to_numpy(),
            "age_T": Tt - M["launch"][s_idx],
            "to_eol": np.minimum(M["eol_t"][s_idx] - Tt, 60),
            "series_age": o - ser["t_first"].to_numpy(),
        }
        # every increase with its size: the trees learn the shape of the response (only large ones moved orders)
        pb = prebuy_features(Tt)
        for j, n in enumerate(["pb_nov", "pb_dec", "pb_jan", "pb_feb"]):
            f[n] = pb[:, j]
        df = pd.DataFrame(f)
        for c in CATS:
            if c == "regime":
                df[c] = pd.Categorical(np.array(P.STATES)[st0], categories=P.STATES)
            else:
                df[c] = pd.Categorical(ser[c].to_numpy(), categories=self.categories[c])
        return df

    # ------------------------------------------------------------------ fit / predict
    def fit(self, hist: pd.DataFrame, ctx) -> "LGBMForecaster":
        self.events, self.sku = ctx.events, ctx.sku
        self.macro = ctx.macro.assign(t=P.month_index(ctx.macro["Date"])).set_index("t")
        self.M = M = self._prepare(hist)
        t0 = M["t0"]
        self.categories = {c: sorted(M["ser"][c].dropna().unique()) for c in CATS if c != "regime"}
        rows = []
        for o in range(self.first_origin, t0, self.stride):
            alive = ~np.isnan(M["lvl"][:, o]) & (M["lvl"][:, o] > 0) & (M["reg"][:, o] >= 0)
            s_idx = np.flatnonzero(alive)
            for h in range(1, min(self.horizon, t0 - o) + 1):
                y = M["tru"][s_idx, o + h]
                ok = ~np.isnan(y)
                rows.append((s_idx[ok], np.full(ok.sum(), o), np.full(ok.sum(), o + h), y[ok]))
        s_idx = np.concatenate([r[0] for r in rows])
        o = np.concatenate([r[1] for r in rows])
        Tt = np.concatenate([r[2] for r in rows])
        y = np.concatenate([r[3] for r in rows])
        X = self._features(M, s_idx, o, Tt)
        lvl = M["lvl"][s_idx, o]
        ds = lgb.Dataset(X, label=y / lvl, weight=lvl, categorical_feature=CATS, free_raw_data=False)
        seed0 = self.params["seed"]
        self.models = [
            lgb.train({**self.params, "seed": seed0 + i}, ds, num_boost_round=self.num_rounds)
            for i in range(self.n_seeds)
        ]
        self.model = self.models[0]
        self.n_train = len(y)
        return self

    def predict(self, keys: pd.DataFrame) -> np.ndarray:
        M, t0 = self.M, self.M["t0"]
        pred = np.zeros(len(keys))
        k_idx = M["sid"].reindex(pd.MultiIndex.from_frame(keys[KEY])).to_numpy()
        ok = ~np.isnan(k_idx)
        si = k_idx[ok].astype(int)
        lv = M["lvl"][si, t0]
        good = ~np.isnan(lv) & (lv > 0) & (M["reg"][si, t0] >= 0) & ~M["lost"][si]
        Tk = keys["t"].to_numpy()[ok][good]
        Xp = self._features(M, si[good], np.full(good.sum(), t0), Tk)
        p = np.clip(np.mean([m.predict(Xp) for m in self.models], axis=0), 0, None) * lv[good]
        eol = M["eol_t"][si[good]]
        p = np.where(Tk > eol, 0.0, p)
        tmp = np.zeros(ok.sum())
        tmp[good] = p
        pred[ok] = tmp
        return pred

    def info(self) -> dict:
        imp = pd.Series(self.model.feature_importance("gain"), self.model.feature_name())
        return {
            "training_rows": int(self.n_train),
            "num_rounds": self.num_rounds,
            "n_seeds": self.n_seeds,
            "feature_importance_gain_share": (imp / imp.sum()).round(4).sort_values(ascending=False).to_dict(),
        }
