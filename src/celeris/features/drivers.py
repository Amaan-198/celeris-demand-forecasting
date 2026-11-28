"""Macro / calendar driver model for latent demand.

    log D[s,t] = a[s] + season[moy] + prebuy(t) + sum_k c[fam,k] * X_k(t - lag[fam,k])
                 + e[powertrain] * EV_Adoption_Index(t) + noise

* ``a[s]``: series fixed effect (re-estimated later by a ratio estimator).
* season / prebuy: shared across families; prebuy scales with the size of the
  1-January list-price increase.
* family drivers: forward stepwise selection of (indicator, lag) pairs on the
  family's monthly demand index, using only data up to the origin.
* EV / ICE: relative demand moves linearly with the EV adoption index.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from ..data import panel as P

KEY = ["SKU_ID", "Region"]
PRICE_INCREASE = {
    2019: 2.0,
    2020: 2.0,
    2021: 2.5,
    2022: 5.0,
    2023: 9.0,
    2024: 4.5,
    2025: 3.7,
    2026: 3.7,
    2027: 4.5,
    2028: 4.0,
}
EVI = "EV_Adoption_Index"


def prebuy_features(t: np.ndarray, min_pct: float = 0.0) -> np.ndarray:
    """Columns [Nov, Dec, Jan, Feb] x size (pct) of the relevant 1-January price increase.
    Increases smaller than ``min_pct`` count as zero (no pre-buying expected)."""
    t = np.asarray(t, dtype=int)
    year = 2019 + t // 12
    moy = t % 12 + 1

    def size(y: int) -> float:
        v = PRICE_INCREASE.get(y, 0.0)
        return v if v >= min_pct else 0.0

    nxt = np.array([size(y + 1) for y in year])
    cur = np.array([size(y) for y in year])
    return np.column_stack(
        [
            np.where(moy == 11, nxt, 0),
            np.where(moy == 12, nxt, 0),
            np.where(moy == 1, cur, 0),
            np.where(moy == 2, cur, 0),
        ]
    )


def macro_table(macro: pd.DataFrame) -> pd.DataFrame:
    m = macro.copy()
    m["t"] = P.month_index(m["Date"])
    return m.set_index("t").drop(columns=["Date", "Year", "Month"])


@dataclass
class DriverConfig:
    fit_window: int = 72  # months of history used for fitting
    exclude_years: tuple = (2020,)
    max_vars: int = 3
    max_lag: int = 6
    min_gain: float = 0.02  # stop adding drivers if SSE improves < 2%
    season: bool = True
    prebuy: bool = True
    prebuy_min_pct: float = 0.0  # increases below this size get no pre-buy effect
    macro: bool = True
    ev: bool = True
    candidates: tuple | None = None  # restrict indicators (None = all except EVI)
    macro_scope: str = "family"  # "family": drivers selected and fitted per family; "common": one shared fit


@dataclass
class DriverModel:
    cfg: DriverConfig
    macro: pd.DataFrame
    season: np.ndarray = field(default_factory=lambda: np.zeros(12))
    prebuy: np.ndarray = field(default_factory=lambda: np.zeros(4))
    fam_terms: dict = field(default_factory=dict)  # fam -> (intercept, [(ind, lag, coef)])
    ev_coef: dict = field(default_factory=dict)  # powertrain -> coef on EVI
    fam_index: pd.DataFrame | None = None  # diagnostics

    # ---------------------------------------------------------------- prediction
    def log_effect(self, fam: str, powertrain: str, t: np.ndarray) -> np.ndarray:
        t = np.asarray(t, dtype=int)
        out = np.zeros(len(t))
        if self.cfg.season:
            out += self.season[t % 12]
        if self.cfg.prebuy:
            out += prebuy_features(t, self.cfg.prebuy_min_pct) @ self.prebuy
        if self.cfg.macro and fam in self.fam_terms:
            _, terms = self.fam_terms[fam]
            for ind, lag, c in terms:
                out += c * self.macro[ind].reindex(t - lag).to_numpy()
        if self.cfg.ev and powertrain in self.ev_coef:
            out += self.ev_coef[powertrain] * self.macro[EVI].reindex(t).to_numpy()
        return np.nan_to_num(out)

    # ---------------------------------------------------------------- fitting
    def _select(self, y: np.ndarray, T: np.ndarray, base: np.ndarray) -> list:
        cfg = self.cfg
        inds = cfg.candidates or [c for c in self.macro.columns if c != EVI]
        cands = [(c, lag) for c in inds for lag in range(cfg.max_lag + 1)]
        cols = {c: self.macro[c[0]].reindex(T - c[1]).to_numpy() for c in cands}

        def sse(sel):
            X = np.column_stack([base] + [cols[c] for c in sel])
            ok = ~np.isnan(X).any(1) & ~np.isnan(y)
            b = np.linalg.lstsq(X[ok], y[ok], rcond=None)[0]
            return ((y[ok] - X[ok] @ b) ** 2).sum()

        sel, cur = [], sse([])
        for _ in range(cfg.max_vars):
            used = {s[0] for s in sel}
            best = min(((sse(sel + [c]), c) for c in cands if c[0] not in used), default=None)
            if best is None or best[0] > cur * (1 - cfg.min_gain):
                break
            sel.append(best[1])
            cur = best[0]
        return sel

    def fit(self, L: pd.DataFrame, attrs: pd.DataFrame, t0: int) -> "DriverModel":
        cfg = self.cfg
        d = L[(L["latent"] > 0) & (L["t"] > t0 - cfg.fit_window) & (L["t"] <= t0)].copy()
        d = d.join(attrs, on="SKU_ID")
        d = d[~np.isin(2019 + d["t"] // 12, cfg.exclude_years)]
        d["ly"] = np.log(d["latent"])
        s = d["SKU_ID"] + "|" + d["Region"]
        evi = self.macro[EVI].reindex(d["t"]).to_numpy()
        pt = d["Powertrain_Application"].to_numpy()
        h = np.zeros(len(d))
        e = np.zeros(len(d))
        selected = None
        for it in range(6):
            a = (d["ly"] - h - e).groupby(s).transform("mean")
            # EV / ICE slopes on the adoption index (within-series variation)
            if cfg.ev:
                r = d["ly"] - a - h
                x = pd.Series(evi, index=d.index)
                xc = x - x.groupby(s).transform("mean")
                rc = r - r.groupby(s).transform("mean")
                self.ev_coef = {}
                for g in ("EV", "ICE"):
                    m = pt == g
                    if m.sum() > 50:
                        self.ev_coef[g] = float((xc[m] * rc[m]).sum() / (xc[m] ** 2).sum())
                e = np.array([self.ev_coef.get(g, 0.0) for g in pt]) * evi
            # family indices
            r = d["ly"] - a - e
            idx = r.groupby([d["Product_Family"], d["t"]]).mean().unstack(0)
            T = idx.index.to_numpy()
            seas = np.eye(12)[T % 12] if cfg.season else np.zeros((len(T), 0))
            pre = prebuy_features(T, cfg.prebuy_min_pct) if cfg.prebuy else np.zeros((len(T), 0))
            # shared season + prebuy from the all-family mean (with its own drivers)
            allm = idx.mean(axis=1).to_numpy()
            base = (
                np.column_stack([seas, pre, np.ones(len(T))]) if cfg.season else np.column_stack([pre, np.ones(len(T))])
            )
            if selected is None:
                sel_all = self._select(allm, T, base) if cfg.macro else []
            Xa = np.column_stack([base] + [self.macro[c].reindex(T - lag).to_numpy() for c, lag in sel_all])
            ok = ~np.isnan(Xa).any(1)
            ba = np.linalg.lstsq(Xa[ok], allm[ok], rcond=None)[0]
            ns = seas.shape[1]
            self.season = (ba[:12] - ba[:12].mean()) if cfg.season else np.zeros(12)
            self.prebuy = ba[ns : ns + 4] if cfg.prebuy else np.zeros(4)
            pb = prebuy_features(T, cfg.prebuy_min_pct) @ self.prebuy if cfg.prebuy else 0
            cal = (self.season[T % 12] if cfg.season else 0) + pb
            # per-family drivers on the calendar-adjusted index
            if selected is None:
                selected = {}
            self.fam_terms = {}
            common_scope = cfg.macro and cfg.macro_scope == "common"
            if common_scope:
                # one macro response shared by every family: the macro coefficients of the all-family fit
                # (the last columns of ``Xa``), no per-family selection
                common = [(c, lag, float(bb)) for (c, lag), bb in zip(sel_all, ba[len(ba) - len(sel_all) :])]
                self.fam_terms = {fam: (0.0, common) for fam in idx.columns}
            for fam in [] if common_scope else idx.columns:
                y = idx[fam].to_numpy() - cal
                b0 = np.ones((len(T), 1))
                if fam not in selected:
                    selected[fam] = self._select(y, T, b0) if cfg.macro else []
                sel = selected[fam]
                X = np.column_stack([b0] + [self.macro[c].reindex(T - lag).to_numpy() for c, lag in sel])
                ok = ~np.isnan(X).any(1) & ~np.isnan(y)
                b = np.linalg.lstsq(X[ok], y[ok], rcond=None)[0]
                self.fam_terms[fam] = (b[0], [(c, lag, float(bb)) for (c, lag), bb in zip(sel, b[1:])])
            # calendar + family drivers (EV term handled separately via ``e``)
            h = np.zeros(len(d))
            for fam, gidx in d.groupby("Product_Family").indices.items():
                h[gidx] = self.log_effect(fam, "Universal", d["t"].to_numpy()[gidx])
        self.fam_index = idx
        return self
